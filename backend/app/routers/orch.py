"""GPU orchestration API: availability, requests, sessions, environments, usage, monitoring, admin, agents."""
import asyncio
from pathlib import Path
import csv
import hashlib
import io
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..audit import audit
from ..config import settings
from ..db import SessionLocal, get_db
from ..deps import current_user, require
from ..models import (BillingRate, ContainerInstance, DgxMachine, Environment, FrameworkVersion, GpuAllocation, GpuDevice,
                      GpuMetric, GpuSession, InferenceJob, MigConfigRequest, MigInstance, MigProfile, Notification, Project,
                      ProjectMember, Role, RoleDef, ServiceStatus, UsageRecord, User, UserQuota)
from ..orch import metering, scheduler, sessions as SS, settings as OS
from ..orch.discovery import ingest
from ..orch.seed import load_roles
from ..orch.sim import validate_layout
from ..security import can, read_token

router = APIRouter(tags=["gpu orchestration"])


def utcnow():
    return datetime.now(timezone.utc)


def aware(t):
    return t if t is None or t.tzinfo else t.replace(tzinfo=timezone.utc)


def iso(t):
    t = aware(t)
    return t.isoformat() if t else None


# ============================================================ users
@router.get("/api/users/profile")
def profile(user: User = Depends(current_user)):
    return {"id": user.id, "email": user.email, "full_name": user.full_name, "department": user.department, "role": user.role.value}


@router.get("/api/users/quota")
def my_quota(user: User = Depends(current_user), db: Session = Depends(get_db)):
    q = SS.quota_of(db, user)
    active = db.scalar(select(func.count()).select_from(GpuSession).where(GpuSession.user_id == user.id, GpuSession.status.in_(SS.ACTIVE)))
    return {"gpu_hours_quota": user.gpu_quota_hours, "gpu_hours_used": round(user.gpu_hours_used or 0, 3),
            "gpu_hours_remaining": round(max(0.0, user.gpu_quota_hours - (user.gpu_hours_used or 0)), 3),
            "month_gpu_hours": round(SS.month_gpu_hours(db, user.id), 3), "monthly_gpu_hours": q.monthly_gpu_hours,
            "max_active_sessions": q.max_active_sessions, "active_sessions": active, "max_gpus_per_session": q.max_gpus_per_session,
            "max_session_hours": q.max_session_hours, "allowed_allocations": q.allowed_allocations}


# ============================================================ GPUs and availability
def _owner_map(db):
    rows = db.execute(select(GpuAllocation.lock_key, GpuSession.code, User.email).join(GpuSession, GpuSession.id == GpuAllocation.session_id)
                      .join(User, User.id == GpuSession.user_id).where(GpuAllocation.ended_at.is_(None))).all()
    train = db.execute(select(GpuAllocation.gpu_index, User.email).join(User, User.id == GpuAllocation.user_id)
                       .where(GpuAllocation.ended_at.is_(None), GpuAllocation.job_kind == "training")).all()
    return {k: (c, e) for k, c, e in rows if k}, train


@router.get("/api/gpus")
def list_gpus(user: User = Depends(current_user), db: Session = Depends(get_db)):
    admin = can(user.role, "sessions.all")
    owners, _ = _owner_map(db)
    machines = {m.id: m for m in db.scalars(select(DgxMachine))}
    out = []
    for g in db.scalars(select(GpuDevice).where(GpuDevice.machine_id.is_not(None)).order_by(GpuDevice.machine_id, GpuDevice.index)):
        m = machines[g.machine_id]
        insts = []
        for i in db.scalars(select(MigInstance).where(MigInstance.gpu_device_id == g.id, MigInstance.present.is_(True)).order_by(MigInstance.gi_id)):
            o = owners.get(f"mig:{i.uuid}")
            insts.append({"id": i.id, "uuid": i.uuid if admin else None, "profile": i.profile, "memory_mb": i.memory_mb,
                          "utilization": i.utilization, "allocated": bool(o), "session": o[0] if (o and admin) else None,
                          "user": o[1] if (o and admin) else None})
        o = owners.get(f"gpu:{g.uuid}")
        out.append({"id": g.id, "machine": m.hostname, "machine_id": m.id, "simulated": m.simulated, "index": g.index, "name": g.name,
                    "uuid": g.uuid if admin else None, "memory_total_mb": g.memory_total_mb, "memory_used_mb": g.memory_used_mb,
                    "utilization": g.utilization, "temperature_c": g.temperature_c, "power_w": g.power_w, "status": g.status,
                    "mig_capable": g.mig_capable, "mig_enabled": g.mig_enabled, "supported_profiles": g.supported_profiles,
                    "allocated": bool(o) or any(x["allocated"] for x in insts), "exclusive_session": o[0] if (o and admin) else None,
                    "exclusive_user": o[1] if (o and admin) else None, "processes": len(g.processes or []) if admin else None,
                    "mig_instances": insts, "last_seen": iso(g.last_seen)})
    return out


@router.get("/api/gpus/availability")
def availability(user: User = Depends(current_user), db: Session = Depends(get_db)):
    snap = scheduler.snapshot(db)
    rows = []
    for mid, m in snap["machines"].items():
        gs = [g for g in snap["gpus"] if g["machine_id"] == mid]
        whole = [g for g in gs if not g["mig_enabled"]]
        free_whole = [g for g in whole if f"gpu:{g['uuid']}" not in snap["busy"] and g["status"] == "available"]
        migs = [i for i in snap["migs"] if any(i["gpu_device_id"] == g["id"] for g in gs)]
        prof = {}
        for i in migs:
            p = prof.setdefault(i["profile"], {"profile": i["profile"], "memory_mb": i["memory_mb"], "total": 0, "free": 0})
            p["total"] += 1
            p["free"] += 0 if f"mig:{i['uuid']}" in snap["busy"] else 1
        free = len(free_whole) + sum(p["free"] for p in prof.values())
        total = len(whole) + sum(p["total"] for p in prof.values())
        mm = db.get(DgxMachine, mid)
        status = "Offline" if not m["online"] else "Draining" if not m["schedulable"] else \
            "Fully occupied" if free == 0 else "Available" if free == total else "Partially occupied"
        rows.append({"machine_id": mid, "machine": m["hostname"], "simulated": mm.simulated, "backend": m["backend"],
                     "gpu_model": ", ".join(sorted({g["name"] for g in gs})) or "-", "gpu_memory_mb": max([g["memory_mb"] for g in gs] or [0]),
                     "gpus": len(gs), "exclusive_free": len(free_whole), "exclusive_total": len(whole),
                     "mig_profiles": sorted(prof.values(), key=lambda p: p["memory_mb"]), "status": status})
    return rows


@router.get("/api/gpus/mig-profiles")
def mig_profiles(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return [{"id": p.id, "gpu_model": p.gpu_model, "name": p.name, "slices": p.slices, "memory_mb": p.memory_mb,
             "max_instances": p.max_instances, "weight": p.weight}
            for p in db.scalars(select(MigProfile).order_by(MigProfile.gpu_model, MigProfile.memory_mb))]


@router.get("/api/gpus/recommend")
def recommend(workload: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return scheduler.recommend(db, workload)


@router.get("/api/gpus/workloads")
def workloads(user: User = Depends(current_user)):
    return SS.WORKLOADS


# ============================================================ requests and sessions
class GpuRequestIn(BaseModel):
    workload_type: str = "Deep Learning"
    allocation_type: str = Field(pattern="^(mig|exclusive|multi|distributed|cpu)$")
    gpu_count: int = Field(1, ge=0, le=64)
    mig_profile: str | None = None
    min_memory_gb: float | None = Field(None, ge=0, le=4096)
    gpu_model: str | None = None
    duration_hours: float = Field(4, gt=0, le=720)
    environment_id: int
    project_id: int | None = None
    notes: str = ""


def session_out(db, s: GpuSession, me: User) -> dict:
    env = db.get(Environment, s.environment_id)
    m = db.get(DgxMachine, s.machine_id) if s.machine_id else None
    ci = SS.instance_of(db, s)
    allocs = db.scalars(select(GpuAllocation).where(GpuAllocation.session_id == s.id)).all()
    devs = []
    for a in allocs:
        g = db.get(GpuDevice, a.gpu_device_id) if a.gpu_device_id else None
        i = db.get(MigInstance, a.mig_instance_id) if a.mig_instance_id else None
        devs.append({"kind": a.kind, "gpu_index": a.gpu_index, "gpu": g.name if g else None, "mig_profile": i.profile if i else None,
                     "memory_mb": (i.memory_mb if i else g.memory_total_mb if g else None), "released": a.ended_at is not None,
                     "utilization": (i.utilization if i else g.utilization if g else None)})
    owner = db.get(User, s.user_id)
    live = metering.live_estimate(db, s) if s.status == "running" else None
    running = s.status == "running" and ci and ci.state == "running"
    base = f"/session/{s.code}/"
    return {"id": s.id, "code": s.code, "status": s.status, "message": s.message, "user": owner.email, "user_name": owner.full_name,
            "mine": s.user_id == me.id, "workload_type": s.workload_type, "allocation_type": s.allocation_type,
            "gpu_count": s.gpu_count, "mig_profile": s.mig_profile, "environment": env.name, "environment_id": env.id,
            "image": env.image, "machine": m.hostname if m else None, "simulated": bool(m and m.simulated),
            "backend": m.backend if m else None, "devices": devs, "project_id": s.project_id,
            "created_at": iso(s.created_at), "started_at": iso(s.started_at), "expires_at": iso(s.expires_at), "ended_at": iso(s.ended_at),
            "idle_since": iso(s.idle_since), "stop_at": iso(s.stop_at), "idle_exempt": s.idle_exempt, "stop_reason": s.stop_reason,
            "container_state": ci.state if ci else None, "container_message": ci.message if ci else "",
            "links": ({"jupyter": base + "lab", "terminal": base + "lab/terminals/1",
                       "vscode": base + "vscode/" if (env.jupyter or {}).get("vscode") else None} if running and s.user_id == me.id else None),
            "usage": live}


def get_session(db, ident: str | int, user: User, write=False) -> GpuSession:
    s = db.scalar(select(GpuSession).where(GpuSession.code == ident)) if isinstance(ident, str) and not str(ident).isdigit() \
        else db.get(GpuSession, int(ident))
    if not s:
        raise HTTPException(404, "Session not found.")
    if s.user_id == user.id or can(user.role, "sessions.all"):
        return s
    if not write and can(user.role, "usage.project") and s.project_id:
        p = db.get(Project, s.project_id)
        if p and p.owner_id == user.id:
            return s
    raise HTTPException(403, "This is not your session.")


@router.post("/api/gpu/request", status_code=201)
@router.post("/api/instances/create", status_code=201)
def request_gpu(body: GpuRequestIn, request: Request, user: User = Depends(require("gpu.request")), db: Session = Depends(get_db)):
    s = SS.create_request(db, user, body.model_dump())
    audit(db, request, user.id, "gpu.request", "gpu_session", s.code, allocation=s.allocation_type, gpus=s.gpu_count,
          profile=s.mig_profile, environment=body.environment_id)
    scheduler.process_queue(db, SS.on_allocated)
    db.refresh(s)
    return session_out(db, s, user)


@router.get("/api/gpu/sessions")
def my_sessions(all: bool = False, active: bool = False, user: User = Depends(current_user), db: Session = Depends(get_db)):
    q = select(GpuSession).order_by(GpuSession.id.desc()).limit(300)
    if not (all and can(user.role, "sessions.all")):
        q = q.where(GpuSession.user_id == user.id)
    if active:
        q = q.where(GpuSession.status.in_(SS.ACTIVE))
    return [session_out(db, s, user) for s in db.scalars(q)]


@router.get("/api/gpu/session/{ident}")
@router.get("/api/instances/{ident}")
def one_session(ident: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return session_out(db, get_session(db, ident, user), user)


class SessionRef(BaseModel):
    session_id: int | str
    hours: float | None = None


@router.post("/api/gpu/release")
@router.post("/api/instances/stop")
def stop_session(body: SessionRef, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    s = get_session(db, body.session_id, user, write=True)
    by_admin = s.user_id != user.id
    SS.request_stop(db, s, "admin_terminated" if by_admin else "user_stopped", user.email)
    audit(db, request, user.id, "gpu.stop", "gpu_session", s.code, by_admin=by_admin)
    db.refresh(s)
    return session_out(db, s, user)


@router.post("/api/instances/restart")
def restart_session(body: SessionRef, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    s = get_session(db, body.session_id, user, write=True)
    SS.restart(db, s)
    audit(db, request, user.id, "gpu.restart", "gpu_session", s.code)
    return session_out(db, s, user)


@router.post("/api/instances/extend")
def extend_session(body: SessionRef, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    s = get_session(db, body.session_id, user, write=True)
    SS.extend(db, s, user, float(body.hours or 1))
    audit(db, request, user.id, "gpu.extend", "gpu_session", s.code, hours=body.hours)
    return session_out(db, s, user)


@router.get("/api/gpu/session/{ident}/metrics")
def session_metrics(ident: str, minutes: int = 60, user: User = Depends(current_user), db: Session = Depends(get_db)):
    s = get_session(db, ident, user)
    uuids = []
    for a in db.scalars(select(GpuAllocation).where(GpuAllocation.session_id == s.id)):
        if a.lock_key:
            uuids.append(a.lock_key.split(":", 1)[1])
    since = utcnow() - timedelta(minutes=min(minutes, 24 * 60))
    rows = db.scalars(select(GpuMetric).where(GpuMetric.gpu_uuid.in_(uuids), GpuMetric.time >= since).order_by(GpuMetric.time)).all() if uuids else []
    return [{"time": iso(r.time), "device": uuids.index(r.gpu_uuid), "utilization": r.utilization, "memory_used_mb": r.memory_used_mb,
             "power_w": r.power_w, "temperature_c": r.temperature_c} for r in rows]


# ---- jobs registered from inside a session (keeps the idle engine away, TEST 6)
class JobIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    kind: str = Field("training", pattern="^(training|inference)$")


def _session_by_token(db, code: str, token: str) -> GpuSession:
    s = db.scalar(select(GpuSession).where(GpuSession.code == code))
    ci = SS.instance_of(db, s) if s else None
    if not s or not ci or not token or not secrets.compare_digest(ci.token, token):
        raise HTTPException(403, "Invalid session token.")
    return s


@router.post("/api/gpu/session/{code}/jobs", status_code=201)
def register_job(code: str, body: JobIn, x_aif_session_token: str = Header(default=""), db: Session = Depends(get_db)):
    s = _session_by_token(db, code, x_aif_session_token)
    j = InferenceJob(kind=body.kind, user_id=s.user_id, session_id=s.id, name=body.name, status="running", last_request_at=utcnow())
    db.add(j)
    db.commit()
    return {"id": j.id, "status": j.status}


@router.post("/api/gpu/session/{code}/jobs/{jid}")
def update_job(code: str, jid: int, status: str = "running", x_aif_session_token: str = Header(default=""), db: Session = Depends(get_db)):
    s = _session_by_token(db, code, x_aif_session_token)
    j = db.get(InferenceJob, jid)
    if not j or j.session_id != s.id:
        raise HTTPException(404, "Job not found.")
    if status not in ("running", "finished", "failed"):
        raise HTTPException(422, "status must be running, finished or failed")
    j.status, j.last_request_at = status, utcnow()
    db.commit()
    return {"id": j.id, "status": j.status}


# ============================================================ environments
class EnvIn(BaseModel):
    key: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,58}$")
    name: str
    image: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/:@-]{2,299}$")
    description: str = ""
    framework_version: str = ""
    cuda_compat: str = ""
    gpu_compat: str = ""
    packages: list[str] = []
    storage_gb: int = 50
    jupyter: dict = {"port": 8888, "vscode": False}
    limits: dict = {"cpu": 16, "memory_gb": 128, "shm_gb": 16}
    workloads: list[str] = []
    enabled: bool = True


def env_out(e: Environment, versions=None):
    return {"id": e.id, "key": e.key, "name": e.name, "image": e.image, "description": e.description,
            "framework_version": e.framework_version, "cuda_compat": e.cuda_compat, "gpu_compat": e.gpu_compat,
            "packages": e.packages, "storage_gb": e.storage_gb, "jupyter": e.jupyter, "limits": e.limits,
            "workloads": e.workloads, "custom": e.custom, "approved": e.approved, "enabled": e.enabled,
            "versions": versions}


@router.get("/api/environments")
def environments(all: bool = False, user: User = Depends(current_user), db: Session = Depends(get_db)):
    q = select(Environment).order_by(Environment.id)
    if not (all and can(user.role, "environments.manage")):
        q = q.where(Environment.enabled.is_(True), Environment.approved.is_(True))
    return [env_out(e) for e in db.scalars(q)]


@router.get("/api/environments/{eid}")
def environment(eid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    e = db.get(Environment, eid)
    if not e:
        raise HTTPException(404, "Environment not found.")
    vs = [{"framework": v.framework, "version": v.version, "image_tag": v.image_tag, "min_driver": v.min_driver, "notes": v.notes}
          for v in db.scalars(select(FrameworkVersion).where(FrameworkVersion.environment_id == e.id))]
    return env_out(e, vs)


@router.post("/api/environments", status_code=201)
@router.post("/api/admin/environment/register", status_code=201)
def register_environment(body: EnvIn, request: Request, user: User = Depends(require("environments.manage")), db: Session = Depends(get_db)):
    if db.scalar(select(Environment).where(Environment.key == body.key)):
        raise HTTPException(409, "An environment with that key exists.")
    e = Environment(**body.model_dump(), custom=True, approved=True, created_by=user.id)
    db.add(e)
    db.commit()
    db.add(FrameworkVersion(environment_id=e.id, framework=e.name, version=e.framework_version, image_tag=e.image.split(":")[-1]))
    db.commit()
    audit(db, request, user.id, "environment.register", "environment", e.key, image=e.image)
    return env_out(e)


@router.patch("/api/environments/{eid}")
def update_environment(eid: int, body: dict, request: Request, user: User = Depends(require("environments.manage")), db: Session = Depends(get_db)):
    e = db.get(Environment, eid)
    if not e:
        raise HTTPException(404, "Environment not found.")
    allowed = {"name", "image", "description", "framework_version", "cuda_compat", "gpu_compat", "packages", "limits", "jupyter",
               "workloads", "enabled", "approved", "storage_gb"}
    for k, v in body.items():
        if k in allowed:
            if k == "image":
                EnvIn.model_validate({"key": "x-x", "name": "x", "image": v})
            setattr(e, k, v)
    db.commit()
    audit(db, request, user.id, "environment.update", "environment", e.key, fields=sorted(set(body) & allowed))
    return env_out(e)


# ============================================================ usage and billing
GROUPS = {"user": UsageRecord.user_email, "project": UsageRecord.project_name, "department": UsageRecord.department,
          "gpu_model": UsageRecord.gpu_model, "environment": UsageRecord.environment, "allocation": UsageRecord.allocation_type,
          "role": UsageRecord.role, "machine": UsageRecord.machine}


def usage_rows(db, where, start=None, end=None):
    q = select(UsageRecord).where(*where).order_by(UsageRecord.ended_at.desc())
    if start:
        q = q.where(UsageRecord.ended_at >= start)
    if end:
        q = q.where(UsageRecord.ended_at < end)
    return db.scalars(q.limit(20000)).all()


def summarize(rows, group: str | None):
    tot = {"sessions": len(rows), "hours": 0.0, "gpu_hours": 0.0, "weighted_units": 0.0, "idle_hours": 0.0, "credits": 0.0}
    groups = {}
    for r in rows:
        key = (r.ended_at.strftime("%Y-%m") if group == "month" else getattr(r, GROUPS[group].key) if group else None) or "Unassigned"
        g = groups.setdefault(key, {"key": key, "sessions": 0, "hours": 0.0, "gpu_hours": 0.0, "weighted_units": 0.0, "idle_hours": 0.0, "credits": 0.0})
        for d in (tot, g):
            d["hours"] += r.hours
            d["gpu_hours"] += r.gpu_hours
            d["weighted_units"] += r.weighted_units
            d["idle_hours"] += r.idle_hours
            d["credits"] += r.credits
        g["sessions"] += 1
    rnd = lambda d: {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}
    tot["active_hours"] = tot["hours"] - tot["idle_hours"]
    return {"totals": rnd(tot), "groups": [rnd(g) for g in sorted(groups.values(), key=lambda g: -g["weighted_units"])] if group else []}


def rec_out(r):
    return {"session": r.session_code, "user": r.user_email, "role": r.role, "department": r.department, "project": r.project_name,
            "machine": r.machine, "gpu_model": r.gpu_model, "allocation": r.allocation_type, "mig_profile": r.mig_profile,
            "environment": r.environment, "gpus": r.gpu_count, "started_at": iso(r.started_at), "ended_at": iso(r.ended_at),
            "hours": round(r.hours, 3), "gpu_hours": round(r.gpu_hours, 3), "weighted_units": round(r.weighted_units, 3),
            "idle_hours": round(r.idle_hours, 3), "avg_gpu_util": r.avg_gpu_util, "credits": round(r.credits, 3), "stop_reason": r.stop_reason}


def export(rows, fmt, name):
    data = [rec_out(r) for r in rows]
    cols = list(data[0].keys()) if data else list(rec_out(UsageRecord(started_at=utcnow(), ended_at=utcnow(), hours=0, gpu_hours=0,
                                                                         weighted_units=0, idle_hours=0, credits=0)).keys())
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        w.writerows(data)
        return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "usage"
    ws.append(cols)
    for d in data:
        ws.append([d[c] for c in cols])
    out = io.BytesIO()
    wb.save(out)
    return Response(out.getvalue(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{name}.xlsx"'})


def _month_range(month: str | None):
    if not month:
        return None, None
    y, m = map(int, month.split("-"))
    start = datetime(y, m, 1, tzinfo=timezone.utc)
    end = datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=timezone.utc)
    return start, end


def _respond(db, rows, group, fmt, name, extra=None):
    if fmt in ("csv", "xlsx"):
        return export(rows, fmt, name)
    return {**summarize(rows, group), "records": [rec_out(r) for r in rows[:500]], **(extra or {})}


@router.get("/api/usage/me")
def usage_me(month: str | None = None, group_by: str | None = Query(None, pattern="^(month|project|environment|allocation|gpu_model)$"),
             format: str = "json", user: User = Depends(current_user), db: Session = Depends(get_db)):
    s, e = _month_range(month)
    rows = usage_rows(db, [UsageRecord.user_id == user.id], s, e)
    live = [{"session": x.code, **metering.live_estimate(db, x)} for x in db.scalars(select(GpuSession).where(
        GpuSession.user_id == user.id, GpuSession.status == "running"))]
    return _respond(db, rows, group_by, format, "my-gpu-usage", {"running": live})


@router.get("/api/usage/project/{pid}")
def usage_project(pid: int, month: str | None = None, group_by: str | None = "user", format: str = "json",
                  user: User = Depends(current_user), db: Session = Depends(get_db)):
    p = db.get(Project, pid)
    if not p:
        raise HTTPException(404, "Project not found.")
    ok = can(user.role, "usage.all") or (can(user.role, "usage.project") and (p.owner_id == user.id or db.scalar(select(ProjectMember).where(
        ProjectMember.project_id == pid, ProjectMember.user_id == user.id, ProjectMember.access == "owner"))))
    if not ok:
        raise HTTPException(403, "Only the project's faculty owner or an administrator can see project usage.")
    s, e = _month_range(month)
    return _respond(db, usage_rows(db, [UsageRecord.project_id == pid], s, e), group_by, format, f"project-{pid}-usage", {"project": p.name})


@router.get("/api/usage/department/{dept}")
def usage_department(dept: str, month: str | None = None, group_by: str | None = "user", format: str = "json",
                     user: User = Depends(require("usage.all")), db: Session = Depends(get_db)):
    s, e = _month_range(month)
    return _respond(db, usage_rows(db, [UsageRecord.department == dept], s, e), group_by, format, f"department-usage")


@router.get("/api/usage/admin")
def usage_admin(month: str | None = None, group_by: str | None = Query("user", pattern="^(user|project|department|gpu_model|environment|allocation|role|machine|month)$"),
                format: str = "json", user: User = Depends(require("usage.all")), db: Session = Depends(get_db)):
    s, e = _month_range(month)
    rows = usage_rows(db, [], s, e)
    daily = {}
    for r in rows:
        d = aware(r.ended_at).date().isoformat()
        daily[d] = round(daily.get(d, 0) + r.gpu_hours, 3)
    return _respond(db, rows, group_by, format, f"gpu-usage-{month or 'all'}-{group_by}",
                    {"daily_gpu_hours": [{"date": k, "gpu_hours": v} for k, v in sorted(daily.items())]})


# ============================================================ monitoring
def monitoring_snapshot(db) -> dict:
    snap = scheduler.snapshot(db)
    machines = db.scalars(select(DgxMachine)).all()
    gpus = db.scalars(select(GpuDevice).where(GpuDevice.machine_id.is_not(None))).all()
    migs = db.scalars(select(MigInstance).where(MigInstance.present.is_(True))).all()
    allocs = db.scalars(select(GpuAllocation).where(GpuAllocation.ended_at.is_(None), GpuAllocation.job_kind == "session")).all()
    active_users = db.scalar(select(func.count(func.distinct(GpuSession.user_id))).where(GpuSession.status.in_(SS.ACTIVE)))
    whole = [g for g in gpus if not g.mig_enabled]
    return {
        "time": utcnow().isoformat(),
        "overview": {"machines": len(machines), "machines_online": sum(1 for m in snap["machines"].values() if m["online"]),
                     "gpus": len(gpus), "gpus_offline": sum(1 for g in gpus if g.status == "offline"),
                     "gpus_mig_mode": sum(1 for g in gpus if g.mig_enabled), "mig_instances": len(migs),
                     "mig_allocated": sum(1 for a in allocs if a.kind == "mig"), "exclusive_allocated": sum(1 for a in allocs if a.kind == "exclusive"),
                     "gpus_available": sum(1 for g in whole if g.status == "available" and f"gpu:{g.uuid}" not in snap["busy"]),
                     "active_sessions": db.scalar(select(func.count()).select_from(GpuSession).where(GpuSession.status.in_(SS.ACTIVE))),
                     "pending_requests": db.scalar(select(func.count()).select_from(GpuSession).where(GpuSession.status == "pending")),
                     "active_users": active_users, "simulated": any(m.simulated for m in machines)},
        "gpus": [{"machine": next(m.hostname for m in machines if m.id == g.machine_id), "index": g.index, "utilization": g.utilization,
                  "memory_used_mb": g.memory_used_mb, "memory_total_mb": g.memory_total_mb, "temperature_c": g.temperature_c,
                  "power_w": g.power_w, "status": g.status, "mig": g.mig_enabled} for g in gpus],
    }


@router.get("/api/monitoring/gpus")
def mon_gpus(user: User = Depends(require("sessions.all")), db: Session = Depends(get_db)):
    return monitoring_snapshot(db)


@router.get("/api/monitoring/sessions")
def mon_sessions(user: User = Depends(require("sessions.all")), db: Session = Depends(get_db)):
    return [session_out(db, s, user) for s in db.scalars(select(GpuSession).where(GpuSession.status.in_(SS.ACTIVE)).order_by(GpuSession.id))]


@router.get("/api/monitoring/dgx")
def mon_dgx(user: User = Depends(require("sessions.all")), db: Session = Depends(get_db)):
    infra = OS.get(db, "infra")
    out = []
    for m in db.scalars(select(DgxMachine).order_by(DgxMachine.hostname)):
        hb = aware(m.last_heartbeat)
        out.append({"id": m.id, "hostname": m.hostname, "model": m.model, "backend": m.backend, "simulated": m.simulated,
                    "status": m.status, "schedulable": m.schedulable, "last_heartbeat": iso(hb),
                    "stale": hb is None or (utcnow() - hb).total_seconds() > infra["heartbeat_timeout_s"],
                    "agent_version": m.agent_version, "driver": (m.info or {}).get("driver"), "cuda": (m.info or {}).get("cuda"),
                    "containers": (m.info or {}).get("containers", []),
                    "gpus": db.scalar(select(func.count()).select_from(GpuDevice).where(GpuDevice.machine_id == m.id))})
    return out


@router.get("/api/monitoring/history")
def mon_history(minutes: int = 60, user: User = Depends(require("sessions.all")), db: Session = Depends(get_db)):
    since = utcnow() - timedelta(minutes=min(minutes, 7 * 24 * 60))
    rows = db.execute(select(GpuMetric.time, func.avg(GpuMetric.utilization), func.sum(GpuMetric.power_w))
                      .where(GpuMetric.time >= since, GpuMetric.gpu_uuid.like("GPU-%")).group_by(GpuMetric.time).order_by(GpuMetric.time)).all()
    return [{"time": iso(t), "avg_util": round(u or 0, 1), "power_w": round(p or 0, 1)} for t, u, p in rows]


@router.websocket("/api/ws/monitoring")
async def ws_monitoring(ws: WebSocket):
    """Live fleet snapshot every 3 s. Authenticate with ?token=<JWT> (admins) or the session cookie."""
    tok = ws.query_params.get("token") or ws.cookies.get("aif_token", "")
    try:
        data = read_token(tok)
    except jwt.PyJWTError:
        await ws.close(code=4401)
        return
    with SessionLocal() as db:
        u = db.get(User, int(data["sub"]))
        if not u or not u.is_active or not can(u.role, "sessions.all"):
            await ws.close(code=4403)
            return
    await ws.accept()
    try:
        while True:
            with SessionLocal() as db:
                await ws.send_json(monitoring_snapshot(db))
            await asyncio.sleep(3)
    except (WebSocketDisconnect, RuntimeError):
        return


@router.get("/metrics", include_in_schema=False)
def prometheus(authorization: str = Header(default=""), db: Session = Depends(get_db)):
    if settings.metrics_token and authorization != f"Bearer {settings.metrics_token}":
        raise HTTPException(401, "metrics token required")
    snap = monitoring_snapshot(db)
    o = snap["overview"]
    lines = ["# HELP aif_gpus Total GPUs discovered", "# TYPE aif_gpus gauge", f"aif_gpus {o['gpus']}",
             "# TYPE aif_gpus_available gauge", f"aif_gpus_available {o['gpus_available']}",
             "# TYPE aif_gpus_offline gauge", f"aif_gpus_offline {o['gpus_offline']}",
             "# TYPE aif_mig_instances gauge", f"aif_mig_instances {o['mig_instances']}",
             "# TYPE aif_allocations gauge", f'aif_allocations{{kind="mig"}} {o["mig_allocated"]}',
             f'aif_allocations{{kind="exclusive"}} {o["exclusive_allocated"]}',
             "# TYPE aif_sessions gauge", f'aif_sessions{{state="active"}} {o["active_sessions"]}',
             f'aif_sessions{{state="pending"}} {o["pending_requests"]}', "# TYPE aif_active_users gauge", f"aif_active_users {o['active_users']}",
             "# TYPE aif_machines_online gauge", f"aif_machines_online {o['machines_online']}"]
    lines.append("# TYPE aif_gpu_utilization gauge")
    for g in snap["gpus"]:
        if g["utilization"] is not None:
            lines.append(f'aif_gpu_utilization{{machine="{g["machine"]}",gpu="{g["index"]}"}} {g["utilization"]}')
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


# ============================================================ notifications
@router.get("/api/notifications")
def notifications(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return [{"id": n.id, "kind": n.kind, "title": n.title, "body": n.body, "read": n.read, "created_at": iso(n.created_at)}
            for n in db.scalars(select(Notification).where(Notification.user_id == user.id).order_by(Notification.id.desc()).limit(50))]


@router.post("/api/notifications/read")
def notifications_read(user: User = Depends(current_user), db: Session = Depends(get_db)):
    for n in db.scalars(select(Notification).where(Notification.user_id == user.id, Notification.read.is_(False))):
        n.read = True
    db.commit()
    return {"ok": True}


# ============================================================ administration
class MigIn(BaseModel):
    gpu_device_id: int
    action: str = Field(pattern="^(enable|disable|layout)$")
    layout: list[str] = []


@router.post("/api/admin/mig/configure", status_code=202)
def mig_configure(body: MigIn, request: Request, user: User = Depends(require("infra.manage")), db: Session = Depends(get_db)):
    g = db.scalars(select(GpuDevice).where(GpuDevice.id == body.gpu_device_id).with_for_update()).first()
    if not g:
        raise HTTPException(404, "GPU not found.")
    if not g.mig_capable:
        raise HTTPException(422, f"{g.name} does not support MIG.")
    if g.status != "available":
        raise HTTPException(409, f"GPU is {g.status}; wait for it to become available.")
    active = db.scalar(select(func.count()).select_from(GpuAllocation).where(
        GpuAllocation.gpu_device_id == g.id, GpuAllocation.ended_at.is_(None)))
    if active:
        raise HTTPException(409, f"GPU {g.index} has {active} active allocation(s). MIG layouts change only on an idle GPU.")
    if body.action != "disable":
        if g.supported_profiles:
            bad = [p for p in body.layout if p not in g.supported_profiles]
            if bad:
                raise HTTPException(422, f"Not supported on this GPU: {', '.join(bad)}. Supported: {', '.join(g.supported_profiles)}.")
        m = db.get(DgxMachine, g.machine_id)
        if m.simulated:
            why = validate_layout(g.name, body.layout or ["1g.23gb"] * 7)
            if why:
                raise HTTPException(422, why)
    g.status = "reconfiguring"
    r = MigConfigRequest(gpu_device_id=g.id, action=body.action, layout=body.layout, requested_by=user.id)
    db.add(r)
    db.commit()
    audit(db, request, user.id, "mig.configure", "gpu", g.uuid, mig_action=body.action, layout=body.layout)
    return {"id": r.id, "status": r.status, "message": "Queued: the node agent applies it while the GPU stays unallocated."}


@router.get("/api/admin/mig/requests")
def mig_requests(user: User = Depends(require("infra.manage")), db: Session = Depends(get_db)):
    return [{"id": r.id, "gpu_device_id": r.gpu_device_id, "action": r.action, "layout": r.layout, "status": r.status,
             "message": r.message, "created_at": iso(r.created_at)} for r in db.scalars(select(MigConfigRequest).order_by(MigConfigRequest.id.desc()).limit(50))]


class QuotaIn(BaseModel):
    user_id: int
    gpu_quota_hours: float | None = Field(None, ge=0)
    max_active_sessions: int | None = Field(None, ge=0, le=64)
    max_gpus_per_session: int | None = Field(None, ge=0, le=64)
    max_session_hours: float | None = Field(None, gt=0, le=720)
    allowed_allocations: list[str] | None = None
    monthly_gpu_hours: float | None = Field(None, ge=0)


@router.post("/api/admin/quotas")
def set_quota(body: QuotaIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    target = db.get(User, body.user_id)
    if not target:
        raise HTTPException(404, "User not found.")
    if not can(user.role, "quotas.manage"):
        # Faculty may set quotas only for students in projects they own, and not above their own limits.
        if not can(user.role, "quotas.allocate") or target.role != Role.student:
            raise HTTPException(403, "You may not change this user's quota.")
        mine = [p.id for p in db.scalars(select(Project).where(Project.owner_id == user.id))]
        member = db.scalar(select(ProjectMember).where(ProjectMember.project_id.in_(mine or [-1]), ProjectMember.user_id == target.id))
        if not member:
            raise HTTPException(403, "That student is not in any of your projects.")
        fq = SS.quota_of(db, user)
        if (body.max_gpus_per_session or 0) > fq.max_gpus_per_session or (body.max_session_hours or 0) > fq.max_session_hours \
                or (body.gpu_quota_hours or 0) > user.gpu_quota_hours:
            raise HTTPException(403, "You cannot grant more than your own quota.")
        if body.allowed_allocations and not set(body.allowed_allocations) <= set(fq.allowed_allocations):
            raise HTTPException(403, "You cannot grant allocation types you do not have.")
    q = SS.quota_of(db, target)
    for k in ("max_active_sessions", "max_gpus_per_session", "max_session_hours", "allowed_allocations", "monthly_gpu_hours"):
        v = getattr(body, k)
        if v is not None:
            if k == "allowed_allocations" and not set(v) <= set(scheduler.KINDS):
                raise HTTPException(422, "Unknown allocation type.")
            setattr(q, k, v)
    if body.gpu_quota_hours is not None:
        target.gpu_quota_hours = body.gpu_quota_hours
    q.granted_by, q.updated_at = user.id, utcnow()
    db.commit()
    audit(db, request, user.id, "quota.set", "user", target.id, values=body.model_dump(exclude_none=True))
    return {"ok": True, "quota": {k: getattr(q, k) for k in ("max_active_sessions", "max_gpus_per_session", "max_session_hours",
                                                            "allowed_allocations", "monthly_gpu_hours")}, "gpu_quota_hours": target.gpu_quota_hours}


@router.get("/api/admin/policies")
def get_policies(user: User = Depends(require("policies.manage")), db: Session = Depends(get_db)):
    return {k: OS.get(db, k) for k in OS.DEFAULTS}


def _put_policy(db, key, body, user, request):
    try:
        val = OS.put(db, key, body)
    except (KeyError, ValueError) as e:
        raise HTTPException(422, str(e))
    audit(db, request, user.id, f"policy.{key}", "policy", key, values=body)
    return val


@router.post("/api/admin/idle-policy")
def idle_policy(body: dict, request: Request, user: User = Depends(require("policies.manage")), db: Session = Depends(get_db)):
    return _put_policy(db, "idle", body, user, request)


@router.post("/api/admin/scheduling-policy")
def scheduling_policy(body: dict, request: Request, user: User = Depends(require("policies.manage")), db: Session = Depends(get_db)):
    if "queue_order" in body and body["queue_order"] not in ("fcfs", "priority", "faculty_priority", "research_priority"):
        raise HTTPException(422, "queue_order must be fcfs, priority, faculty_priority or research_priority")
    if "placement" in body and body["placement"] not in ("best_fit", "availability"):
        raise HTTPException(422, "placement must be best_fit or availability")
    return _put_policy(db, "scheduling", body, user, request)


@router.post("/api/admin/infra-policy")
def infra_policy(body: dict, request: Request, user: User = Depends(require("policies.manage")), db: Session = Depends(get_db)):
    return _put_policy(db, "infra", body, user, request)


@router.post("/api/admin/sessions/{ident}/exempt")
def exempt(ident: str, exempt: bool = True, request: Request = None, user: User = Depends(require("policies.manage")), db: Session = Depends(get_db)):
    s = get_session(db, ident, user)
    s.idle_exempt = exempt
    s.idle_since = s.idle_warned_at = s.stop_at = None
    db.commit()
    audit(db, request, user.id, "session.idle_exempt", "gpu_session", s.code, exempt=exempt)
    return session_out(db, s, user)


@router.post("/api/admin/machines/{mid}")
def machine_update(mid: int, schedulable: bool, request: Request, user: User = Depends(require("infra.manage")), db: Session = Depends(get_db)):
    m = db.get(DgxMachine, mid)
    if not m:
        raise HTTPException(404, "Machine not found.")
    m.schedulable = schedulable
    if not schedulable and m.status == "online":
        m.status = "draining"
    elif schedulable and m.status == "draining":
        m.status = "online"
    db.commit()
    audit(db, request, user.id, "machine.drain" if not schedulable else "machine.undrain", "machine", m.hostname)
    return {"id": m.id, "hostname": m.hostname, "status": m.status, "schedulable": m.schedulable}


@router.get("/api/admin/roles")
def roles(user: User = Depends(require("users.manage")), db: Session = Depends(get_db)):
    return [{"name": r.name, "label": r.label, "permissions": r.permissions, "priority": r.priority} for r in db.scalars(select(RoleDef))]


@router.post("/api/admin/roles/{name}")
def set_role(name: str, body: dict, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if user.role != Role.super_admin:
        raise HTTPException(403, "Only a Super Administrator can change role permissions.")
    r = db.get(RoleDef, name)
    if not r or name == "super_admin":
        raise HTTPException(404, "Role not found or not editable.")
    if "permissions" in body:
        r.permissions = sorted({str(p) for p in body["permissions"]} - {"*"})
    if "priority" in body:
        r.priority = int(body["priority"])
    db.commit()
    load_roles(db)
    audit(db, request, user.id, "role.update", "role", name, permissions=r.permissions)
    return {"name": r.name, "permissions": r.permissions, "priority": r.priority}


@router.get("/api/admin/billing-rates")
def rates(user: User = Depends(require("usage.all")), db: Session = Depends(get_db)):
    return [{"id": r.id, "kind": r.kind, "gpu_model": r.gpu_model, "mig_profile": r.mig_profile, "role": r.role,
             "credits_per_hour": r.credits_per_hour, "currency": r.currency, "active": r.active} for r in db.scalars(select(BillingRate))]


class RateIn(BaseModel):
    kind: str = Field(pattern="^(exclusive|mig|cpu)$")
    gpu_model: str = "*"
    mig_profile: str = ""
    role: str = "*"
    credits_per_hour: float = Field(ge=0)
    currency: str = "credits"


@router.post("/api/admin/billing-rates", status_code=201)
def add_rate(body: RateIn, request: Request, user: User = Depends(require("policies.manage")), db: Session = Depends(get_db)):
    r = db.scalar(select(BillingRate).where(BillingRate.kind == body.kind, BillingRate.gpu_model == body.gpu_model,
                                           BillingRate.mig_profile == body.mig_profile, BillingRate.role == body.role))
    if r:
        r.credits_per_hour, r.currency, r.active = body.credits_per_hour, body.currency, True
    else:
        r = BillingRate(**body.model_dump())
        db.add(r)
    db.commit()
    audit(db, request, user.id, "billing.rate", "billing_rate", r.id, values=body.model_dump())
    return {"id": r.id}


@router.post("/api/admin/mig-profiles/{pid}")
def set_weight(pid: int, weight: float, request: Request, user: User = Depends(require("policies.manage")), db: Session = Depends(get_db)):
    p = db.get(MigProfile, pid)
    if not p or not 0 < weight <= 1:
        raise HTTPException(422, "Weight must be between 0 and 1 for an existing profile.")
    p.weight = weight
    db.commit()
    audit(db, request, user.id, "mig.weight", "mig_profile", p.name, weight=weight)
    return {"id": p.id, "weight": p.weight}


@router.get("/api/admin/services")
def services(user: User = Depends(require("infra.manage")), db: Session = Depends(get_db)):
    return [{"name": s.name, "host": s.host, "ok": s.ok, "detail": s.detail, "beat_at": iso(s.beat_at),
             "stale": (utcnow() - aware(s.beat_at)).total_seconds() > 120} for s in db.scalars(select(ServiceStatus).order_by(ServiceStatus.name))]


@router.post("/api/admin/sim/sessions/{code}/activity")
def sim_activity(code: str, body: dict, user: User = Depends(require("infra.manage")), db: Session = Depends(get_db)):
    """Simulation mode only: set the activity a simulated container reports (to demonstrate idle shutdown)."""
    s = db.scalar(select(GpuSession).where(GpuSession.code == code))
    ci = SS.instance_of(db, s) if s else None
    if not ci or ci.backend != "simulation":
        raise HTTPException(404, "No simulated session with that code.")
    sim = {k: body[k] for k in ("gpu_util", "gpu_procs", "kernels_busy") if k in body}
    ci.signals = {**(ci.signals or {}), "sim": {**(ci.signals or {}).get("sim", {}), **sim}, **sim, "reported_at": utcnow().isoformat()}
    db.commit()
    return ci.signals


# ============================================================ node agents
def _agent_machine(db, authorization: str) -> DgxMachine:
    tok = authorization[7:] if authorization.lower().startswith("bearer ") else ""
    h = hashlib.sha256(tok.encode()).hexdigest()
    m = db.scalar(select(DgxMachine).where(DgxMachine.agent_token_hash == h)) if tok else None
    if not m:
        raise HTTPException(401, "Unknown agent token.")
    return m


class AgentRegisterIn(BaseModel):
    hostname: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.-]{0,199}$")
    backend: str = Field("docker", pattern="^(docker|kubernetes)$")
    address: str = ""
    model: str = ""


@router.post("/api/agents/register")
def agent_register(body: AgentRegisterIn, request: Request, x_aif_bootstrap: str = Header(default=""), db: Session = Depends(get_db)):
    if not settings.agent_bootstrap_token or not secrets.compare_digest(x_aif_bootstrap, settings.agent_bootstrap_token):
        raise HTTPException(401, "Bootstrap token missing or wrong.")
    tok = "aifnode_" + secrets.token_urlsafe(32)
    m = db.scalar(select(DgxMachine).where(DgxMachine.hostname == body.hostname))
    if not m:
        m = DgxMachine(hostname=body.hostname)
        db.add(m)
    m.backend, m.address, m.model, m.simulated = body.backend, body.address or body.hostname, body.model or m.model, False
    m.agent_token_hash = hashlib.sha256(tok.encode()).hexdigest()
    db.commit()
    audit(db, request, None, "agent.register", "machine", m.hostname, backend=m.backend)
    return {"machine_id": m.id, "token": tok}


@router.post("/api/agents/heartbeat")
def agent_heartbeat(body: dict, authorization: str = Header(default=""), db: Session = Depends(get_db)):
    m = _agent_machine(db, authorization)
    ingest(db, m, body)
    return {"ok": True, "status": m.status}


@router.get("/api/agents/work")
def agent_work(authorization: str = Header(default=""), db: Session = Depends(get_db)):
    m = _agent_machine(db, authorization)
    cis = db.scalars(select(ContainerInstance).where(ContainerInstance.machine_id == m.id, ContainerInstance.backend == "docker",
                                                     ContainerInstance.state.not_in(["stopped", "failed"]))).all()
    migs = []
    for r in db.scalars(select(MigConfigRequest).where(MigConfigRequest.status == "pending")):
        g = db.get(GpuDevice, r.gpu_device_id)
        if g.machine_id == m.id:
            migs.append({"id": r.id, "gpu_index": g.index, "action": r.action, "layout": r.layout})
    return {"containers": [{"id": c.id, "desired": c.desired, "state": c.state, "spec": c.spec, "token": c.token,
                            "external_id": c.external_id} for c in cis], "mig": migs,
            "policy": {"checkpoint_timeout_s": OS.get(db, "idle")["checkpoint_timeout_s"]}}


class AgentReportIn(BaseModel):
    containers: list[dict] = []
    mig: list[dict] = []


@router.post("/api/agents/report")
def agent_report(body: AgentReportIn, authorization: str = Header(default=""), db: Session = Depends(get_db)):
    m = _agent_machine(db, authorization)
    for r in body.containers:
        ci = db.get(ContainerInstance, int(r["id"]))
        if not ci or ci.machine_id != m.id:
            continue
        ci.state = r.get("state", ci.state)
        ci.external_id = r.get("external_id", ci.external_id)
        ci.upstream = r.get("upstream", ci.upstream)
        ci.message = r.get("message", ci.message)[:2000]
        if r.get("signals"):
            ci.signals = {**r["signals"], "reported_at": utcnow().isoformat()}
        ci.updated_at = utcnow()
        sess = db.get(GpuSession, ci.session_id)
        db.commit()
        if ci.state == "running" and sess.status in ("provisioning", "allocated"):
            from ..orch.provision import mark_running
            mark_running(db, sess)
        elif ci.state == "running" and ci.desired == "running" and sess.status == "running":
            pass
        elif ci.state in ("stopped", "failed"):
            if ci.state == "failed" and sess.status in ("provisioning", "allocated", "running"):
                sess.stop_reason = "failed: " + (ci.message or "container failed")[:50]
                sess.message = ci.message
            if sess.status == "running":
                sess.stop_reason = sess.stop_reason or "container exited"
            SS.finalize(db, sess)
    for r in body.mig:
        req = db.get(MigConfigRequest, int(r["id"]))
        if req:
            req.status, req.message, req.finished_at = r.get("status", "done"), r.get("message", "")[:2000], utcnow()
            g = db.get(GpuDevice, req.gpu_device_id)
            g.status = "available" if req.status in ("done", "failed") else g.status
    db.commit()
    return {"ok": True}


# ============================================================ session proxy (nginx auth_request) and simulation page
def _cookie_user(db, request: Request) -> User | None:
    tok = request.cookies.get("aif_token", "")
    try:
        data = read_token(tok)
    except jwt.PyJWTError:
        return None
    u = db.get(User, int(data["sub"]))
    return u if u and u.is_active else None


@router.get("/api/sessions/proxy-auth", include_in_schema=False)
def proxy_auth(request: Request, x_original_uri: str = Header(default=""), db: Session = Depends(get_db)):
    """nginx asks this before forwarding /session/<code>/... Only the session's owner gets through (TEST 10);
    the answer tells nginx where the container is and which Jupyter token to add. The token never reaches the browser."""
    parts = x_original_uri.split("/")
    if len(parts) < 3 or parts[1] != "session":
        raise HTTPException(403, "Bad session path.")
    u = _cookie_user(db, request)
    if not u:
        raise HTTPException(401, "Sign in to AI Factory first.")
    s = db.scalar(select(GpuSession).where(GpuSession.code == parts[2]))
    if not s or s.user_id != u.id:
        audit(db, request, u.id, "session.access_denied", "gpu_session", parts[2])
        raise HTTPException(403, "This session belongs to someone else.")
    ci = SS.instance_of(db, s)
    if s.status != "running" or not ci or ci.state != "running":
        raise HTTPException(409, "The session is not running.")
    s.last_activity_at = utcnow()  # user interaction signal for the idle engine
    db.commit()
    up = settings.sim_upstream if ci.upstream == "simulation" else ci.upstream
    return Response(status_code=200, headers={"X-AIF-Upstream": up, "X-AIF-Token": ci.token})


@router.get("/session/{code}/{path:path}", include_in_schema=False)
def simulated_session(code: str, path: str, request: Request, db: Session = Depends(get_db)):
    u = _cookie_user(db, request)
    s = db.scalar(select(GpuSession).where(GpuSession.code == code))
    if not u or not s or s.user_id != u.id:
        raise HTTPException(403, "This session belongs to someone else, or you are not signed in.")
    ci = SS.instance_of(db, s)
    if not ci or ci.upstream != "simulation":
        return HTMLResponse("<h1>JupyterLab is served through the session proxy</h1><p>Open this link through the AI Factory "
                            "address (NGINX), which forwards it to your container.</p>", status_code=502)
    s.last_activity_at = utcnow()
    db.commit()
    env = db.get(Environment, s.environment_id)
    devs = session_out(db, s, u)["devices"]
    rows = ", ".join(f"{d['kind']}: GPU {d['gpu_index']} {d['gpu'] or ''} {d['mig_profile'] or ''}".strip() for d in devs) or "CPU only"
    lite = (Path(__file__).resolve().parents[2] / "static_lite").is_dir()
    from html import escape
    head = (f"<b>{escape(s.code)}: {escape(env.name)}</b> &middot; Simulation mode: on a real DGX this is JupyterLab in "
            f"<code>{escape(env.image)}</code> on {escape(rows)}.")
    if lite:
        return HTMLResponse(f"""<!doctype html><meta charset=utf-8><title>{escape(s.code)} (simulation)</title>
<style>html,body{{margin:0;height:100%;font-family:system-ui}}#bar{{background:#fdf3d8;border-bottom:1px solid #e9c46a;padding:8px 14px;font-size:14px;color:#14161a}}
iframe{{border:0;width:100%;height:calc(100% - 38px);display:block}}</style>
<div id=bar>{head} Here, Python runs in your browser (JupyterLite): no GPU, files stay in this browser.</div>
<iframe src="/session-lite/lab/index.html?path=first_model_iris.ipynb" title="JupyterLab"></iframe>""")
    return HTMLResponse(f"""<!doctype html><meta charset=utf-8><title>{escape(s.code)} (simulation)</title>
<body style="font-family:system-ui;max-width:760px;margin:48px auto;padding:0 16px;color:#14161a">
<p>{head}</p><p>Nothing is running and no GPU is in use. Requested path: <code>/{escape(path)}</code></p></body>""")
