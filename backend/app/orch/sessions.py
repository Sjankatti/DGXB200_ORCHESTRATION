"""Session lifecycle: request -> queue -> allocate -> provision -> run -> stop -> release -> meter."""
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import (ContainerInstance, DgxMachine, Environment, GpuSession, InferenceJob, JobStatus, Project, ProjectMember,
                      Role, TrainingJob, User, UserQuota)
from ..security import DEFAULT_SESSION_QUOTAS, ROLE_PRIORITY
from . import idle as I
from . import metering, scheduler
from . import settings as S
from .notify import notify
from .provision import create_instance, mark_running

ACTIVE = ("pending", "allocated", "provisioning", "running", "stopping")
WORKLOADS = list(scheduler.WORKLOAD_HINTS)


def utcnow():
    return datetime.now(timezone.utc)


def aware(t):
    return t if t is None or t.tzinfo else t.replace(tzinfo=timezone.utc)


def quota_of(db: Session, user: User) -> UserQuota:
    q = db.get(UserQuota, user.id)
    if not q:
        a, g, h, kinds = DEFAULT_SESSION_QUOTAS.get(user.role, (1, 1, 8, ["mig", "cpu"]))
        q = UserQuota(user_id=user.id, max_active_sessions=a, max_gpus_per_session=g, max_session_hours=h, allowed_allocations=kinds)
        db.add(q)
        db.commit()
    return q


def month_gpu_hours(db: Session, user_id: int) -> float:
    from ..models import UsageRecord
    start = utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return float(db.scalar(select(func.coalesce(func.sum(UsageRecord.weighted_units), 0.0)).where(
        UsageRecord.user_id == user_id, UsageRecord.ended_at >= start)) or 0.0)


def validate_request(db: Session, user: User, body: dict) -> tuple[Environment, Project | None]:
    kind = body["allocation_type"]
    if kind not in scheduler.KINDS:
        raise HTTPException(422, f"Allocation type must be one of {', '.join(scheduler.KINDS)}.")
    q = quota_of(db, user)
    if kind not in (q.allowed_allocations or []):
        raise HTTPException(403, f"Your quota does not allow '{kind}' allocations.")
    n = int(body.get("gpu_count") or 1) if kind in ("multi", "distributed") else (0 if kind == "cpu" else 1)
    if kind in ("multi", "distributed") and n < 2:
        raise HTTPException(422, "Multiple GPUs means 2 or more.")
    if n > q.max_gpus_per_session:
        raise HTTPException(403, f"Your quota allows at most {q.max_gpus_per_session} GPU(s) per session.")
    hours = float(body.get("duration_hours") or 4)
    if hours <= 0 or hours > q.max_session_hours:
        raise HTTPException(403, f"Sessions may last at most {q.max_session_hours:g} hours for you.")
    active = db.scalar(select(func.count()).select_from(GpuSession).where(GpuSession.user_id == user.id, GpuSession.status.in_(ACTIVE)))
    if active >= q.max_active_sessions:
        raise HTTPException(409, f"You already have {active} active session(s); your limit is {q.max_active_sessions}.")
    if kind != "cpu" and (user.gpu_hours_used or 0) >= user.gpu_quota_hours:
        raise HTTPException(403, "Your GPU-hour quota is used up. Ask your faculty member or an administrator.")
    if q.monthly_gpu_hours is not None and kind != "cpu" and month_gpu_hours(db, user.id) >= q.monthly_gpu_hours:
        raise HTTPException(403, "Your GPU hours for this month are used up.")
    env = db.get(Environment, int(body["environment_id"]))
    if not env or not env.enabled or not env.approved:
        raise HTTPException(422, "Choose an approved, enabled environment.")
    proj = None
    if body.get("project_id"):
        proj = db.get(Project, int(body["project_id"]))
        if not proj:
            raise HTTPException(404, "Project not found.")
        member = proj.owner_id == user.id or db.scalar(select(ProjectMember).where(
            ProjectMember.project_id == proj.id, ProjectMember.user_id == user.id))
        if not member and user.role not in (Role.super_admin, Role.factory_admin):
            raise HTTPException(403, "You are not a member of that project.")
    return env, proj


def create_request(db: Session, user: User, body: dict) -> GpuSession:
    env, proj = validate_request(db, user, body)
    kind = body["allocation_type"]
    n = int(body.get("gpu_count") or 1) if kind in ("multi", "distributed") else (0 if kind == "cpu" else 1)
    nxt = (db.scalar(select(func.max(GpuSession.id))) or 0) + 1
    s = GpuSession(code=f"DSU-GPU-{nxt:04d}", user_id=user.id, project_id=proj.id if proj else None, environment_id=env.id,
                   workload_type=body.get("workload_type") or "Deep Learning", allocation_type=kind, gpu_count=n,
                   mig_profile=body.get("mig_profile") or None, min_memory_gb=body.get("min_memory_gb"),
                   request={k: body.get(k) for k in ("duration_hours", "gpu_model", "compute", "notes")},
                   status="pending", priority=int(body.get("priority") or 0), message="Queued.")
    db.add(s)
    db.commit()
    return s


def start_provisioning(db: Session, sess: GpuSession):
    create_instance(db, sess)


def instance_of(db: Session, sess: GpuSession) -> ContainerInstance | None:
    return db.scalar(select(ContainerInstance).where(ContainerInstance.session_id == sess.id).order_by(ContainerInstance.id.desc()))


def request_stop(db: Session, sess: GpuSession, reason: str, by: str = "user"):
    if sess.status in ("stopped", "failed", "rejected"):
        return
    if sess.status == "pending":
        sess.status, sess.stop_reason, sess.ended_at, sess.message = "stopped", reason, utcnow(), "Cancelled before allocation."
        db.commit()
        return
    sess.status, sess.stop_reason = "stopping", reason
    ci = instance_of(db, sess)
    db.commit()
    if not ci or ci.backend == "simulation" or ci.state in ("requested", "failed", "stopped"):
        if ci:
            ci.desired, ci.state = "stopped", "stopped"
        finalize(db, sess)
        return
    ci.desired = "stopped"
    ci.updated_at = utcnow()
    db.commit()


def finalize(db: Session, sess: GpuSession):
    """Container confirmed gone: release devices, write the usage record, tell the user."""
    if sess.status in ("stopped", "failed"):
        return
    sess.ended_at = utcnow()
    final = "failed" if sess.stop_reason.startswith("failed") else "stopped"
    scheduler.release(db, sess.id)
    sess.status = final
    db.commit()
    rec = metering.close(db, sess)
    if sess.stop_reason in ("idle", "expired"):
        notify(db, sess.user_id, "shutdown", f"{sess.code} was stopped ({'idle for too long' if sess.stop_reason == 'idle' else 'time limit reached'})",
               "Your files in /workspace are kept.", sess.id, commit=False)
    notify(db, sess.user_id, "released", f"{sess.code}: GPU released",
           f"Used {rec.gpu_hours:.2f} GPU-hours ({rec.credits:.2f} credits)." if rec else "No usage recorded.", sess.id, commit=False)
    db.commit()


def restart(db: Session, sess: GpuSession):
    ci = instance_of(db, sess)
    if sess.status != "running" or not ci:
        raise HTTPException(409, "Only a running session can be restarted.")
    if ci.backend == "simulation":
        ci.message = "Simulation mode: restarted (nothing to restart)."
    else:
        ci.desired, ci.state = "restart", "restarting"
    ci.updated_at = utcnow()
    sess.idle_since = sess.idle_warned_at = sess.stop_at = None
    db.commit()


def extend(db: Session, sess: GpuSession, user: User, hours: float):
    if sess.status != "running":
        raise HTTPException(409, "Only a running session can be extended.")
    q = quota_of(db, db.get(User, sess.user_id))
    new_exp = aware(sess.expires_at) + timedelta(hours=hours)
    limit = aware(sess.started_at) + timedelta(hours=q.max_session_hours)
    if hours <= 0 or new_exp > limit:
        raise HTTPException(403, f"Sessions may run at most {q.max_session_hours:g} hours in total.")
    sess.expires_at = new_exp
    sess.stop_at = sess.idle_warned_at = None
    db.commit()


def signals_for(db: Session, sess: GpuSession, policy: dict) -> I.Signals:
    ci = instance_of(db, sess)
    sig = (ci.signals if ci else {}) or {}
    now = utcnow()
    jobs = db.scalar(select(func.count()).select_from(TrainingJob).where(TrainingJob.session_id == sess.id,
                                                                         TrainingJob.status == JobStatus.running)) or 0
    hb = now - timedelta(minutes=policy["job_heartbeat_min"])
    inf = now - timedelta(minutes=policy["inference_window_min"])
    for j in db.scalars(select(InferenceJob).where(InferenceJob.session_id == sess.id, InferenceJob.status == "running")):
        last = aware(j.last_request_at) or aware(j.created_at)
        if (j.kind == "training" and last >= hb) or (j.kind != "training" and last >= inf):
            jobs += 1
    inter = [t for t in (aware(sess.last_activity_at), I.aware(sig.get("jupyter_last_activity"))) if t]
    return I.Signals(gpu_util=sig.get("gpu_util"), gpu_procs=int(sig.get("gpu_procs") or 0), active_jobs=jobs,
                     kernels_busy=bool(sig.get("kernels_busy")), last_kernel_activity=I.aware(sig.get("kernel_last_activity")),
                     last_interaction=max(inter) if inter else None, reported_at=I.aware(sig.get("reported_at")))


def idle_tick(db: Session, now: datetime | None = None) -> list[dict]:
    """Run once a minute by the idle service. Returns what it did, for logs and tests."""
    policy = S.get(db, "idle")
    infra = S.get(db, "infra")
    now = now or utcnow()
    out = []
    for sess in db.scalars(select(GpuSession).where(GpuSession.status == "running")).all():
        # session time limit
        exp = aware(sess.expires_at)
        if exp and now >= exp:
            request_stop(db, sess, "expired", "system")
            out.append({"session": sess.code, "action": "expired"})
            continue
        warn_at = exp - timedelta(minutes=infra["session_expiry_warning_min"]) if exp else None
        if warn_at and now >= warn_at and not (sess.request or {}).get("expiry_warned"):
            sess.request = {**(sess.request or {}), "expiry_warned": True}
            notify(db, sess.user_id, "expiry_warning", f"{sess.code} reaches its time limit at {exp:%H:%M} UTC",
                   "Extend the session from your dashboard to keep it.", sess.id)
        if not policy["enabled"]:
            continue
        d = I.evaluate(now, signals_for(db, sess, policy), I.State(sess.idle_since, sess.idle_warned_at, sess.stop_at), policy,
                       sess.idle_exempt)
        prev = aware(sess.idle_since)
        if d.action == "active" and prev:
            sess.idle_seconds = (sess.idle_seconds or 0) + (now - prev).total_seconds()
        sess.idle_since, sess.idle_warned_at, sess.stop_at = d.state.idle_since, d.state.warned_at, d.state.stop_at
        if d.action == "warn":
            notify(db, sess.user_id, "idle_warning", f"{sess.code} will stop in {policy['grace_min']:g} minutes",
                   f"No GPU work, running job, notebook execution or activity for {policy['timeout_min']:g} minutes. "
                   "Open the session or run something to keep it.", sess.id, commit=False)
        if d.action == "stop":
            if prev:
                sess.idle_seconds = (sess.idle_seconds or 0) + (now - prev).total_seconds()
            sess.idle_since = None
            db.commit()
            request_stop(db, sess, "idle", "system")
        db.commit()
        out.append({"session": sess.code, "action": d.action, "because": d.active_because, "idle_min": round(d.idle_minutes, 1)})
    return out


def on_allocated(db: Session, sess: GpuSession):
    start_provisioning(db, sess)


def priority_for(user: User) -> int:
    return ROLE_PRIORITY.get(user.role, 0)
