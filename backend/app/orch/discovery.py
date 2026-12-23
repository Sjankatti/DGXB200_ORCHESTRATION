"""Hardware discovery.

collect_local() runs on a DGX node (inside the agent) and reads NVML: GPUs, UUIDs, memory, utilisation,
temperature, power, compute processes, MIG mode, supported MIG profiles and existing MIG instances.
ingest() runs in the API and turns an agent heartbeat into rows. Nothing is hard-coded: machines, GPUs,
profiles and instances exist only because an agent (or the labelled simulator) reported them.
"""
import socket
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import DgxMachine, GpuDevice, GpuMetric, MigInstance, MigProfile


def utcnow():
    return datetime.now(timezone.utc)


def aware(t):
    return t if t is None or t.tzinfo else t.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------- node side (NVML)
def collect_local() -> dict:
    import pynvml as N
    N.nvmlInit()
    try:
        drv = N.nvmlSystemGetDriverVersion()
        drv = drv.decode() if isinstance(drv, bytes) else drv
        try:
            cv = N.nvmlSystemGetCudaDriverVersion_v2()
            cuda = f"{cv // 1000}.{(cv % 1000) // 10}"
        except Exception:
            cuda = ""
        gpus = []
        for i in range(N.nvmlDeviceGetCount()):
            h = N.nvmlDeviceGetHandleByIndex(i)
            gpus.append(_gpu(N, h, i))
        return {"hostname": socket.gethostname(), "info": {"driver": drv, "cuda": cuda}, "gpus": gpus}
    finally:
        try:
            N.nvmlShutdown()
        except Exception:
            pass


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def _safe(fn, *a, default=None):
    try:
        return fn(*a)
    except Exception:
        return default


def _procs(N, h):
    out = []
    for p in _safe(N.nvmlDeviceGetComputeRunningProcesses, h, default=[]) or []:
        out.append({"pid": p.pid, "used_mb": (p.usedGpuMemory or 0) // 2**20 if p.usedGpuMemory else None})
    return out


def _gpu(N, h, i) -> dict:
    mem = N.nvmlDeviceGetMemoryInfo(h)
    util = _safe(N.nvmlDeviceGetUtilizationRates, h)
    power = _safe(N.nvmlDeviceGetPowerUsage, h)
    g = {"index": i, "uuid": _s(N.nvmlDeviceGetUUID(h)), "name": _s(N.nvmlDeviceGetName(h)),
         "memory_total_mb": mem.total // 2**20, "memory_used_mb": mem.used // 2**20,
         "utilization": util.gpu if util else None,
         "temperature_c": _safe(N.nvmlDeviceGetTemperature, h, N.NVML_TEMPERATURE_GPU),
         "power_w": round(power / 1000, 1) if power else None, "processes": _procs(N, h),
         "mig": {"capable": False, "enabled": False, "pending": None}, "profiles": [], "instances": []}
    mode = _safe(N.nvmlDeviceGetMigMode, h)
    if mode is None:
        return g
    cur, pend = mode
    g["mig"] = {"capable": True, "enabled": cur == N.NVML_DEVICE_MIG_ENABLE, "pending": pend == N.NVML_DEVICE_MIG_ENABLE}
    # Supported GPU-instance profiles, as this GPU reports them (they differ between GPU models).
    for name in dir(N):
        if not name.startswith("NVML_GPU_INSTANCE_PROFILE_") or name.endswith("_COUNT"):
            continue
        pid = getattr(N, name)
        info = _safe(N.nvmlDeviceGetGpuInstanceProfileInfo, h, pid)
        if not info or not getattr(info, "instanceCount", 0):
            continue
        mem_gb = round(info.memorySizeMB / 1024)
        suffix = "+me" if "_REV1" in name else ""
        g["profiles"].append({"name": f"{info.sliceCount}g.{mem_gb}gb{suffix}", "profile_id": info.id,
                              "slices": info.sliceCount, "memory_mb": info.memorySizeMB, "max_instances": info.instanceCount})
    if g["mig"]["enabled"]:
        for k in range(_safe(N.nvmlDeviceGetMaxMigDeviceCount, h, default=0) or 0):
            mh = _safe(N.nvmlDeviceGetMigDeviceHandleByIndex, h, k)
            if not mh:
                continue
            mm = _safe(N.nvmlDeviceGetMemoryInfo, mh)
            nm = _s(_safe(N.nvmlDeviceGetName, mh, default="")) or ""
            prof = nm.split("MIG")[-1].strip() if "MIG" in nm else ""
            g["instances"].append({"uuid": _s(N.nvmlDeviceGetUUID(mh)), "profile": prof,
                                   "memory_mb": mm.total // 2**20 if mm else 0, "memory_used_mb": mm.used // 2**20 if mm else None,
                                   "gi_id": _safe(N.nvmlDeviceGetGpuInstanceId, mh), "ci_id": _safe(N.nvmlDeviceGetComputeInstanceId, mh),
                                   "utilization": None, "processes": _procs(N, mh)})
    return g


# ---------------------------------------------------------------- API side
def ingest(db: Session, m: DgxMachine, hb: dict, store_metrics: bool = True):
    t = utcnow()
    m.last_heartbeat = t
    if m.status != "draining":
        m.status = "online"
    m.model = hb.get("model") or m.model
    m.address = hb.get("address") or m.address
    m.agent_version = hb.get("agent_version", m.agent_version)
    m.info = {**(m.info or {}), **hb.get("info", {})}
    seen = set()
    by_index = {g.index: g for g in db.scalars(select(GpuDevice).where(GpuDevice.machine_id == m.id))}
    for gd in hb.get("gpus", []):
        g = by_index.get(gd["index"])
        if not g:
            g = GpuDevice(machine_id=m.id, index=gd["index"], name=gd.get("name", "GPU"))
            db.add(g)
            db.flush()
        seen.add(g.index)
        mig = gd.get("mig", {})
        g.name, g.uuid = gd.get("name", g.name), gd.get("uuid", g.uuid)
        g.memory_total_mb = gd.get("memory_total_mb") or g.memory_total_mb
        g.memory_used_mb, g.utilization = gd.get("memory_used_mb"), gd.get("utilization")
        g.temperature_c, g.power_w = gd.get("temperature_c"), gd.get("power_w")
        g.processes = gd.get("processes", [])
        g.driver, g.cuda = m.info.get("driver", ""), m.info.get("cuda", "")
        g.mig_capable, g.mig_enabled, g.mig_pending = bool(mig.get("capable")), bool(mig.get("enabled")), mig.get("pending")
        g.supported_profiles = [p["name"] for p in gd.get("profiles", [])]
        g.last_seen = t
        if g.status in ("offline", "error"):
            g.status = "available"
        _profiles(db, g.name, gd.get("profiles", []))
        _instances(db, g, gd.get("instances", []), t)
        if store_metrics:
            db.add(GpuMetric(machine_id=m.id, gpu_uuid=g.uuid, time=t, utilization=g.utilization, memory_used_mb=g.memory_used_mb,
                             temperature_c=g.temperature_c, power_w=g.power_w, sm_active=gd.get("sm_active"),
                             processes=len(g.processes or [])))
    for idx, g in by_index.items():
        if idx not in seen:
            g.status = "offline"
    db.commit()


def _profiles(db, model, profiles):
    if not profiles:
        return
    full = max(p["slices"] for p in profiles) or 7
    for p in profiles:
        row = db.scalar(select(MigProfile).where(MigProfile.gpu_model == model, MigProfile.name == p["name"]))
        if not row:
            # Default metering weight = compute slices / full GPU; administrators may change it.
            db.add(MigProfile(gpu_model=model, name=p["name"], profile_id=p.get("profile_id"), slices=p["slices"],
                              memory_mb=p["memory_mb"], max_instances=p.get("max_instances", 1), weight=round(p["slices"] / full, 4)))
        else:
            row.profile_id, row.slices, row.memory_mb = p.get("profile_id"), p["slices"], p["memory_mb"]
            row.max_instances = p.get("max_instances", row.max_instances)
    db.flush()


def _instances(db, g, instances, t):
    existing = {i.uuid: i for i in db.scalars(select(MigInstance).where(MigInstance.gpu_device_id == g.id))}
    seen = set()
    for d in instances:
        i = existing.get(d["uuid"])
        if not i:
            i = MigInstance(gpu_device_id=g.id, uuid=d["uuid"], profile=d.get("profile", ""))
            db.add(i)
        seen.add(d["uuid"])
        i.profile, i.memory_mb = d.get("profile", i.profile), d.get("memory_mb", i.memory_mb)
        i.gi_id, i.ci_id = d.get("gi_id"), d.get("ci_id")
        i.utilization, i.memory_used_mb = d.get("utilization"), d.get("memory_used_mb")
        i.present, i.last_seen = True, t
        if d.get("utilization") is not None or d.get("memory_used_mb") is not None:
            db.add(GpuMetric(machine_id=g.machine_id, gpu_uuid=d["uuid"], time=t, utilization=d.get("utilization"),
                             memory_used_mb=d.get("memory_used_mb"), processes=len(d.get("processes", []))))
    for u, i in existing.items():
        if u not in seen:
            i.present = False


def mark_offline(db: Session, timeout_s: int) -> list[str]:
    """Machines whose agent stopped reporting become offline, and their GPUs with them (TEST 9)."""
    cutoff = utcnow() - timedelta(seconds=timeout_s)
    gone = []
    for m in db.scalars(select(DgxMachine).where(DgxMachine.status != "offline")):
        if m.last_heartbeat is None or aware(m.last_heartbeat) < cutoff:
            m.status = "offline"
            for g in db.scalars(select(GpuDevice).where(GpuDevice.machine_id == m.id)):
                g.status = "offline"
            gone.append(m.hostname)
    db.commit()
    return gone
