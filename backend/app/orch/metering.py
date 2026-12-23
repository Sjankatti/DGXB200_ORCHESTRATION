"""GPU metering engine.

Model A (gpu_hours): whole GPUs x hours; a MIG instance counts as profile-hours.
Model B (weighted_units): administrator-defined share of a GPU x hours (MIG profile weight; 1.0 for a
whole GPU). GPU utilisation is recorded for information only and never scales the allocated capacity.
Credits = units x the matching billing rate. Records are denormalised so history outlives sessions.
"""
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import (BillingRate, DgxMachine, Environment, GpuAllocation, GpuDevice, GpuMetric, GpuSession, MigInstance,
                      MigProfile, Project, UsageRecord, User)


def aware(t):
    return t if t is None or t.tzinfo else t.replace(tzinfo=timezone.utc)


def rate_for(db: Session, kind: str, model: str, profile: str, role: str) -> float:
    rows = db.scalars(select(BillingRate).where(BillingRate.kind == kind, BillingRate.active.is_(True))).all()

    def score(r):
        return (r.gpu_model in (model, "*"), r.mig_profile in (profile, ""), r.role in (role, "*"),
                r.gpu_model == model, r.mig_profile == profile, r.role == role)
    ok = [r for r in rows if r.gpu_model in (model, "*") and r.mig_profile in (profile, "") and r.role in (role, "*")]
    if ok:
        return max(ok, key=score).credits_per_hour
    if kind == "mig":  # no explicit MIG rate: the exclusive rate times the profile weight (applied by caller)
        return rate_for(db, "exclusive", model, "", role)
    return 0.0


def units(db: Session, sess: GpuSession, hours: float) -> dict:
    allocs = db.scalars(select(GpuAllocation).where(GpuAllocation.session_id == sess.id)).all()
    gpu_hours = weighted = credits = 0.0
    uuids, model, profile, count = [], "", "", 0
    user = db.get(User, sess.user_id)
    role = user.role.value if user else "*"
    for a in allocs:
        if a.kind == "cpu":
            credits += hours * rate_for(db, "cpu", "*", "", role)
            continue
        g = db.get(GpuDevice, a.gpu_device_id) if a.gpu_device_id else None
        model = g.name if g else model
        count += 1
        if a.kind == "mig" and a.mig_instance_id:
            i = db.get(MigInstance, a.mig_instance_id)
            profile = i.profile if i else ""
            uuids.append(i.uuid if i else "")
            prof = db.scalar(select(MigProfile).where(MigProfile.gpu_model == model, MigProfile.name == profile))
            w = prof.weight if prof and prof.weight else 0.0
            gpu_hours += hours                      # profile-hours
            weighted += w * hours
            explicit = db.scalar(select(BillingRate).where(BillingRate.kind == "mig", BillingRate.mig_profile == profile,
                                                           BillingRate.active.is_(True)))
            credits += hours * (explicit.credits_per_hour if explicit else w * rate_for(db, "exclusive", model, "", role))
        else:
            uuids.append(a.lock_key.split(":", 1)[1] if a.lock_key else "")
            gpu_hours += hours
            weighted += hours
            credits += hours * rate_for(db, "exclusive", model, "", role)
    return {"gpu_hours": round(gpu_hours, 4), "weighted_units": round(weighted, 4), "credits": round(credits, 4),
            "uuids": uuids, "model": model, "profile": profile, "count": count}


def close(db: Session, sess: GpuSession) -> UsageRecord | None:
    start = aware(sess.started_at)
    end = aware(sess.ended_at) or datetime.now(timezone.utc)
    if not start:
        return None
    hours = max(0.0, (end - start).total_seconds() / 3600)
    u = units(db, sess, hours)
    user = db.get(User, sess.user_id)
    proj = db.get(Project, sess.project_id) if sess.project_id else None
    m = db.get(DgxMachine, sess.machine_id) if sess.machine_id else None
    env = db.get(Environment, sess.environment_id)
    util = mem = None
    if u["uuids"]:
        rows = db.execute(select(GpuMetric.utilization, GpuMetric.memory_used_mb).where(
            GpuMetric.gpu_uuid.in_(u["uuids"]), GpuMetric.time >= start, GpuMetric.time <= end)).all()
        vals = [r[0] for r in rows if r[0] is not None]
        util = round(sum(vals) / len(vals), 1) if vals else None
        mems = [r[1] for r in rows if r[1] is not None]
        mem = max(mems) if mems else None
    rec = UsageRecord(session_id=sess.id, session_code=sess.code, user_id=user.id, user_email=user.email, role=user.role.value,
                      department=user.department or "Unassigned", project_id=proj.id if proj else None,
                      project_name=proj.name if proj else "", machine=m.hostname if m else "", gpu_uuids=u["uuids"],
                      gpu_model=u["model"], allocation_type=sess.allocation_type, mig_profile=u["profile"],
                      environment=env.name if env else "", gpu_count=u["count"], started_at=start, ended_at=end,
                      hours=round(hours, 4), gpu_hours=u["gpu_hours"], weighted_units=u["weighted_units"],
                      idle_hours=round(sess.idle_seconds / 3600, 4), avg_gpu_util=util, peak_memory_mb=mem,
                      rate=round(u["credits"] / hours, 4) if hours else 0.0, credits=u["credits"], stop_reason=sess.stop_reason)
    db.add(rec)
    user.gpu_hours_used = (user.gpu_hours_used or 0) + u["weighted_units"]
    db.commit()
    return rec


def live_estimate(db: Session, sess: GpuSession) -> dict:
    start = aware(sess.started_at)
    if not start:
        return {"hours": 0, "gpu_hours": 0, "weighted_units": 0, "credits": 0}
    hours = (datetime.now(timezone.utc) - start).total_seconds() / 3600
    u = units(db, sess, hours)
    return {"hours": round(hours, 3), **{k: u[k] for k in ("gpu_hours", "weighted_units", "credits")}}
