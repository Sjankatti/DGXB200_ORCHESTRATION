"""Simulation mode, clearly labelled everywhere it shows.

Used where no DGX is reachable (laptops, CI, demos). Simulated machines are rows with simulated=True and
backend="simulation"; the UI badges them. Their heartbeats are generated here, their MIG profiles follow
NVIDIA's published B200 profile names, their "containers" are a stand-in page, and no GPU is ever used.
"""
import hashlib
import math
import time
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import ContainerInstance, DgxMachine, GpuDevice, GpuSession, MigConfigRequest
from .discovery import ingest

# B200 GPU-instance profiles (name, slices, memory MB, max instances). Simulated values for the demo fleet;
# on real hardware the profiles come from NVML on each GPU.
B200_PROFILES = [("1g.23gb", 1, 23552, 7), ("1g.45gb", 1, 46080, 4), ("2g.45gb", 2, 46080, 3), ("3g.90gb", 3, 92160, 2),
                 ("4g.90gb", 4, 92160, 1), ("7g.180gb", 7, 184320, 1)]
PROF = {p[0]: p for p in B200_PROFILES}
DEFAULT_LAYOUTS = {0: ["1g.23gb"] * 7, 1: ["3g.90gb", "2g.45gb", "2g.45gb"]}


def _uuid(*parts):
    h = hashlib.sha1("/".join(map(str, parts)).encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def ensure_fleet(db: Session, n_machines: int = 2, gpus: int = 8):
    for k in range(1, n_machines + 1):
        host = f"dgx-sim-{k:02d}"
        m = db.scalar(select(DgxMachine).where(DgxMachine.hostname == host))
        if not m:
            m = DgxMachine(hostname=host, model="DGX B200 (simulated)", backend="simulation", simulated=True,
                           address="simulation", info={"sim": {"gpus": gpus, "layouts": DEFAULT_LAYOUTS if k == 1 else {}}})
            db.add(m)
    db.commit()


def heartbeat_for(m: DgxMachine, busy_uuids: set, t: float | None = None) -> dict:
    t = t or time.time()
    cfg = (m.info or {}).get("sim", {})
    layouts = {int(k): v for k, v in (cfg.get("layouts") or {}).items()}
    gpus = []
    for i in range(cfg.get("gpus", 8)):
        uuid = "GPU-" + _uuid(m.hostname, i)
        lay = layouts.get(i)
        insts = []
        if lay:
            for j, p in enumerate(lay):
                iu = "MIG-" + _uuid(m.hostname, i, j, p)
                insts.append({"uuid": iu, "profile": p, "memory_mb": PROF[p][2], "gi_id": j, "ci_id": 0,
                              "utilization": _load(iu, t) if iu in busy_uuids else 0.0,
                              "memory_used_mb": int(PROF[p][2] * 0.4) if iu in busy_uuids else 0, "processes": []})
        u = _load(uuid, t) if uuid in busy_uuids else (max(i["utilization"] or 0 for i in insts) if insts else 0.0)
        gpus.append({"index": i, "uuid": uuid, "name": "NVIDIA B200", "memory_total_mb": 184320,
                     "memory_used_mb": int(184320 * (0.55 if uuid in busy_uuids else 0.003)), "utilization": u,
                     "temperature_c": 31 + u / 3, "power_w": round(150 + u * 8, 1), "processes": [],
                     "mig": {"capable": True, "enabled": bool(lay), "pending": bool(lay)},
                     "profiles": [{"name": n, "profile_id": pid, "slices": s, "memory_mb": mb, "max_instances": mx}
                                  for pid, (n, s, mb, mx) in enumerate(B200_PROFILES)],
                     "instances": insts})
    return {"hostname": m.hostname, "model": m.model, "address": "simulation", "agent_version": "simulator",
            "info": {"driver": "simulated", "cuda": "simulated", "simulated": True}, "gpus": gpus}


def _load(uuid: str, t: float) -> float:
    ph = int(hashlib.md5(uuid.encode()).hexdigest()[:4], 16) / 6553.6
    return round(70 + 20 * math.sin(t / 30 + ph), 1)


def tick(db: Session):
    """One simulator step: apply queued MIG layout changes, send heartbeats, report container activity."""
    from ..models import GpuAllocation
    busy = set()
    for key in db.scalars(select(GpuAllocation.lock_key).where(GpuAllocation.ended_at.is_(None), GpuAllocation.lock_key.is_not(None))):
        busy.add(key.split(":", 1)[1])
    for r in db.scalars(select(MigConfigRequest).where(MigConfigRequest.status == "pending")).all():
        g = db.get(GpuDevice, r.gpu_device_id)
        m = db.get(DgxMachine, g.machine_id)
        if not m.simulated:
            continue
        cfg = dict((m.info or {}).get("sim", {}))
        lay = {str(k): v for k, v in (cfg.get("layouts") or {}).items()}
        if r.action == "disable":
            lay.pop(str(g.index), None)
        else:
            lay[str(g.index)] = r.layout or ["1g.23gb"] * 7
        cfg["layouts"] = lay
        m.info = {**m.info, "sim": cfg}
        r.status, r.finished_at, r.message = "done", datetime.now(timezone.utc), "Applied (simulation)."
        g.status = "available"
        db.commit()
    for m in db.scalars(select(DgxMachine).where(DgxMachine.simulated.is_(True))).all():
        ingest(db, m, heartbeat_for(m, busy))
    now = datetime.now(timezone.utc).isoformat()
    for ci in db.scalars(select(ContainerInstance).where(ContainerInstance.backend == "simulation",
                                                         ContainerInstance.state == "running")).all():
        sim = (ci.signals or {}).get("sim", {})
        ci.signals = {**(ci.signals or {}), "reported_at": now, "gpu_util": sim.get("gpu_util", 0.0),
                      "gpu_procs": sim.get("gpu_procs", 0), "kernels_busy": sim.get("kernels_busy", False)}
    db.commit()


def validate_layout(model: str, layout: list[str]) -> str | None:
    """Simulated GPUs only: check a layout against the B200 profile table (slices add up to 7 at most)."""
    if not layout:
        return "Give at least one profile."
    unknown = [p for p in layout if p not in PROF]
    if unknown:
        return f"Unknown profile(s): {', '.join(unknown)}."
    if sum(PROF[p][1] for p in layout) > 7:
        return "The profiles need more than the GPU's 7 compute slices."
    for p in set(layout):
        if layout.count(p) > PROF[p][3]:
            return f"At most {PROF[p][3]} x {p} fit on one GPU."
    return None
