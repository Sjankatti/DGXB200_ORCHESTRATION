"""GPU scheduler and allocation engine.

plan() is pure: given a snapshot of the fleet and a request it returns placements in order of preference.
allocate() turns the first placement that still holds into gpu_allocations rows inside one transaction.
Every row carries a lock_key ("gpu:<uuid>" or "mig:<uuid>") and the database refuses a second active row
with the same key, so two requests can never be given the same device, whatever the timing (TEST 2).
GPU rows are also locked FOR UPDATE (PostgreSQL) so a MIG reconfiguration cannot start mid-allocation.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models import DgxMachine, GpuAllocation, GpuDevice, GpuSession, MigInstance, MigProfile, Role, User
from ..security import ROLE_PRIORITY
from . import settings as S

KINDS = ("mig", "exclusive", "multi", "distributed", "cpu")

# What each workload usually needs; used for the recommendation shown on the request form.
WORKLOAD_HINTS = {
    "Machine Learning": ("mig", 1, 20), "Deep Learning": ("mig", 1, 40), "Computer Vision": ("mig", 1, 40),
    "NLP": ("mig", 1, 40), "Generative AI": ("exclusive", 1, 80), "LLM Fine-Tuning": ("exclusive", 1, 120),
    "LLM Inference": ("mig", 1, 80), "Scientific Computing": ("exclusive", 1, 40), "CUDA Development": ("mig", 1, 10),
    "TensorRT Optimization": ("mig", 1, 40), "Triton Model Serving": ("mig", 1, 40), "Robotics and Simulation": ("exclusive", 1, 40),
}


def utcnow():
    return datetime.now(timezone.utc)


@dataclass
class Item:
    kind: str
    gpu_device_id: int | None
    gpu_index: int
    uuid: str
    lock_key: str | None
    mig_instance_id: int | None = None
    profile: str = ""
    memory_mb: int = 0
    gpu_model: str = ""


@dataclass
class Placement:
    machine_id: int
    hostname: str
    items: list = field(default_factory=list)
    note: str = ""


@dataclass
class Request:
    allocation_type: str
    gpu_count: int = 1
    mig_profile: str | None = None
    min_memory_gb: float | None = None
    gpu_model: str | None = None


class Unsatisfiable(Exception):
    """The fleet can never satisfy the request (as opposed to: not right now)."""


def snapshot(db: Session) -> dict:
    infra = S.get(db, "infra")
    cutoff = utcnow() - timedelta(seconds=infra["heartbeat_timeout_s"])
    machines = {}
    for m in db.scalars(select(DgxMachine)):
        hb = m.last_heartbeat if (m.last_heartbeat is None or m.last_heartbeat.tzinfo) else m.last_heartbeat.replace(tzinfo=timezone.utc)
        machines[m.id] = {"id": m.id, "hostname": m.hostname, "backend": m.backend,
                          "online": m.status == "online" and hb is not None and hb >= cutoff, "schedulable": m.schedulable}
    gpus = [{"id": g.id, "machine_id": g.machine_id, "index": g.index, "uuid": g.uuid, "name": g.name,
             "memory_mb": g.memory_total_mb, "mig_enabled": g.mig_enabled, "status": g.status}
            for g in db.scalars(select(GpuDevice).where(GpuDevice.machine_id.is_not(None)))]
    migs = [{"id": i.id, "gpu_device_id": i.gpu_device_id, "uuid": i.uuid, "profile": i.profile, "memory_mb": i.memory_mb}
            for i in db.scalars(select(MigInstance).where(MigInstance.present.is_(True)))]
    busy = set(db.scalars(select(GpuAllocation.lock_key).where(GpuAllocation.ended_at.is_(None), GpuAllocation.lock_key.is_not(None))))
    return {"machines": machines, "gpus": gpus, "migs": migs, "busy": busy}


def plan(snap: dict, req: Request, placement: str = "best_fit", multi_node: bool = False) -> list[Placement]:
    M = {k: v for k, v in snap["machines"].items() if v["online"] and v["schedulable"]}
    gpus = [g for g in snap["gpus"] if g["machine_id"] in M and g["status"] == "available"]
    if req.gpu_model:
        gpus = [g for g in gpus if req.gpu_model.lower() in g["name"].lower()]
    need_mb = int((req.min_memory_gb or 0) * 1024)
    busy = snap["busy"]
    spread = placement == "availability"
    out: list[Placement] = []

    if req.allocation_type == "cpu":
        for m in M.values():
            out.append(Placement(m["id"], m["hostname"], [], "CPU only"))
        return out

    if req.allocation_type == "mig":
        by_gpu = {g["id"]: g for g in gpus if g["mig_enabled"]}
        cands = []
        for i in snap["migs"]:
            g = by_gpu.get(i["gpu_device_id"])
            if not g or f"mig:{i['uuid']}" in busy:
                continue
            if req.mig_profile and i["profile"] != req.mig_profile:
                continue
            if i["memory_mb"] < need_mb:
                continue
            free_on_gpu = sum(1 for j in snap["migs"] if j["gpu_device_id"] == g["id"] and f"mig:{j['uuid']}" not in busy)
            cands.append((i, g, free_on_gpu))
        # Smallest instance that fits; then pack onto the busiest GPU (best fit) to keep whole GPUs free,
        # or onto the emptiest one (availability).
        cands.sort(key=lambda c: (c[0]["memory_mb"], -c[2] if spread else c[2], c[1]["machine_id"], c[1]["index"]))
        for i, g, _ in cands:
            m = M[g["machine_id"]]
            out.append(Placement(m["id"], m["hostname"], [Item("mig", g["id"], g["index"], i["uuid"], f"mig:{i['uuid']}", i["id"],
                                                               i["profile"], i["memory_mb"], g["name"])]))
        return out

    # exclusive / multi / distributed: whole GPUs, never one that is in MIG mode
    n = max(1, req.gpu_count if req.allocation_type in ("multi", "distributed") else 1)
    free = [g for g in gpus if not g["mig_enabled"] and f"gpu:{g['uuid']}" not in busy and g["memory_mb"] >= need_mb]
    per_node: dict[int, list] = {}
    for g in free:
        per_node.setdefault(g["machine_id"], []).append(g)
    for lst in per_node.values():
        lst.sort(key=lambda g: g["index"])
    order = sorted(per_node.items(), key=lambda kv: (-len(kv[1]) if spread else len(kv[1]), kv[0]))
    for mid, lst in order:
        if len(lst) >= n:
            m = M[mid]
            out.append(Placement(mid, m["hostname"], [Item("exclusive", g["id"], g["index"], g["uuid"], f"gpu:{g['uuid']}",
                                                           memory_mb=g["memory_mb"], gpu_model=g["name"]) for g in lst[:n]]))
    if not out and req.allocation_type == "distributed" and multi_node:
        chosen, nodes = [], []
        for mid, lst in sorted(per_node.items(), key=lambda kv: -len(kv[1])):
            for g in lst:
                if len(chosen) < n:
                    chosen.append(g)
                    if mid not in nodes:
                        nodes.append(mid)
        if len(chosen) == n:
            first = M[nodes[0]]
            out.append(Placement(first["id"], first["hostname"],
                                 [Item("exclusive", g["id"], g["index"], g["uuid"], f"gpu:{g['uuid']}", memory_mb=g["memory_mb"],
                                       gpu_model=g["name"]) for g in chosen], note="spans " + ", ".join(M[x]["hostname"] for x in nodes)))
    return out


def feasible_ever(snap: dict, req: Request, multi_node: bool) -> str | None:
    """None if the fleet could satisfy the request once resources free up; else why it never can."""
    gpus = [g for g in snap["gpus"] if g["status"] != "offline"]
    if req.allocation_type == "cpu":
        return None if snap["machines"] else "No DGX machine is registered."
    need_mb = int((req.min_memory_gb or 0) * 1024)
    if req.allocation_type == "mig":
        ok = [i for i in snap["migs"] if (not req.mig_profile or i["profile"] == req.mig_profile) and i["memory_mb"] >= need_mb]
        if not ok:
            return ("No GPU offers that MIG profile" if req.mig_profile else "No MIG instance has that much memory") + \
                   ". Ask an administrator to change a MIG layout, or request an exclusive GPU."
        return None
    whole = [g for g in gpus if not g["mig_enabled"] and g["memory_mb"] >= need_mb]
    n = req.gpu_count if req.allocation_type in ("multi", "distributed") else 1
    per = {}
    for g in whole:
        per[g["machine_id"]] = per.get(g["machine_id"], 0) + 1
    if req.allocation_type == "distributed":
        if not multi_node and max(per.values() or [0]) < n:
            return "Multi-node distributed training is turned off, and no single machine has that many GPUs."
        if sum(per.values()) < n:
            return f"The fleet has only {sum(per.values())} GPUs outside MIG mode."
        return None
    if max(per.values() or [0]) < n:
        return f"No machine has {n} GPUs outside MIG mode."
    return None


def allocate(db: Session, sess: GpuSession, req: Request) -> Placement | None:
    sch = S.get(db, "scheduling")
    snap = snapshot(db)
    for p in plan(snap, req, sch["placement"], sch["multi_node_enabled"]):
        try:
            if p.items:
                ids = [it.gpu_device_id for it in p.items]
                rows = db.scalars(select(GpuDevice).where(GpuDevice.id.in_(ids)).with_for_update()).all()
                if any(r.status != "available" for r in rows):
                    db.rollback()
                    continue
            for it in p.items:
                db.add(GpuAllocation(gpu_index=it.gpu_index, user_id=sess.user_id, job_kind="session", job_id=sess.id,
                                     session_id=sess.id, machine_id=p.machine_id, gpu_device_id=it.gpu_device_id,
                                     mig_instance_id=it.mig_instance_id, kind=it.kind, lock_key=it.lock_key))
            if not p.items:  # CPU-only still records a row for history
                db.add(GpuAllocation(gpu_index=-1, user_id=sess.user_id, job_kind="session", job_id=sess.id, session_id=sess.id,
                                     machine_id=p.machine_id, kind="cpu", lock_key=None))
            sess.machine_id = p.machine_id
            sess.status = "allocated"
            sess.message = f"Allocated on {p.hostname}: " + (", ".join(
                f"GPU {it.gpu_index}" + (f" MIG {it.profile}" if it.kind == "mig" else "") for it in p.items) or "CPU only") + \
                (f" ({p.note})" if p.note and p.items else "")
            db.commit()
            return p
        except IntegrityError:
            db.rollback()  # someone else took that device a moment ago: try the next placement
            continue
    return None


def release(db: Session, session_id: int):
    t = utcnow()
    for a in db.scalars(select(GpuAllocation).where(GpuAllocation.session_id == session_id, GpuAllocation.ended_at.is_(None))):
        a.ended_at = t
    db.commit()


def priority_of(db: Session, sess: GpuSession, user: User, sch: dict) -> float:
    order = sch["queue_order"]
    base = 0.0
    if order in ("priority", "faculty_priority", "research_priority"):
        base = ROLE_PRIORITY.get(user.role, 0)
        if order == "faculty_priority" and user.role == Role.faculty:
            base += 100
        if order == "research_priority":
            base += float((sch.get("project_priority") or {}).get(str(sess.project_id), 0))
            if user.role in (Role.research_scholar, Role.faculty):
                base += 20
    return base + sess.priority


def request_of(sess: GpuSession) -> Request:
    return Request(sess.allocation_type, sess.gpu_count, sess.mig_profile, sess.min_memory_gb, (sess.request or {}).get("gpu_model"))


def process_queue(db: Session, on_allocated=None) -> dict:
    """Try every pending session in policy order. Returns counts. on_allocated(session) starts provisioning."""
    sch = S.get(db, "scheduling")
    pend = db.scalars(select(GpuSession).where(GpuSession.status == "pending")).all()
    users = {u.id: u for u in db.scalars(select(User).where(User.id.in_([p.user_id for p in pend])))} if pend else {}

    def created(s):
        return s.created_at if s.created_at.tzinfo else s.created_at.replace(tzinfo=timezone.utc)
    pend.sort(key=lambda s: (-priority_of(db, s, users[s.user_id], sch), created(s)))
    snap = snapshot(db)
    stats = {"allocated": 0, "waiting": 0, "rejected": 0}
    for s in pend:
        req = request_of(s)
        why = feasible_ever(snap, req, sch["multi_node_enabled"])
        if why:
            s.status, s.message, s.ended_at = "rejected", why, utcnow()
            db.commit()
            stats["rejected"] += 1
            continue
        if utcnow() - created(s) > timedelta(minutes=sch["max_wait_min"]):
            s.status, s.message, s.ended_at = "rejected", "No resources became free within the waiting limit.", utcnow()
            db.commit()
            stats["rejected"] += 1
            continue
        p = allocate(db, s, req)
        if p:
            stats["allocated"] += 1
            if on_allocated:
                on_allocated(db, s)
        else:
            s.message = "Waiting in the queue: no matching resource is free yet."
            db.commit()
            stats["waiting"] += 1
    return stats


def recommend(db: Session, workload: str) -> dict:
    kind, n, mem = WORKLOAD_HINTS.get(workload, ("exclusive", 1, 40))
    snap = snapshot(db)
    sch = S.get(db, "scheduling")
    req = Request(kind, n, None, mem)
    avail = plan(snap, req, sch["placement"])
    if kind == "mig" and not avail:
        alt = plan(snap, Request("exclusive", 1, None, mem), sch["placement"])
        if alt:
            return {"allocation_type": "exclusive", "gpu_count": 1, "min_memory_gb": mem, "available_now": True,
                    "reason": f"No free MIG instance with {mem} GB; a whole GPU is free."}
    best = avail[0] if avail else None
    return {"allocation_type": kind, "gpu_count": n, "min_memory_gb": mem, "available_now": bool(best),
            "mig_profile": best.items[0].profile if best and best.items and kind == "mig" else None,
            "reason": f"{workload} usually needs about {mem} GB of GPU memory."}
