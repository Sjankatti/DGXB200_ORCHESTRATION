"""Administrator-controlled orchestration settings, stored in the orch_settings table."""
from copy import deepcopy

from sqlalchemy.orm import Session

from ..models import OrchSetting

DEFAULTS = {
    "idle": {
        "timeout_min": 30,              # continuous idle minutes before shutdown starts
        "gpu_util_threshold": 5.0,      # % below which the GPU counts as idle
        "grace_min": 5,                 # warning period before the container is stopped
        "interaction_window_min": 2,    # proxy traffic or notebook activity this recent counts as "active now"
        "inference_window_min": 10,     # an inference job that served a request within this window is active
        "job_heartbeat_min": 60,        # a registered training job that has not pinged for this long is considered finished
        "check_kernels": True,
        "check_interaction": True,
        "checkpoint_timeout_s": 60,     # SIGTERM grace for workloads that checkpoint on shutdown
        "enabled": True,
    },
    "scheduling": {
        "queue_order": "fcfs",          # fcfs | priority | faculty_priority | research_priority
        "placement": "best_fit",        # best_fit | availability
        "multi_node_enabled": False,    # distributed training across nodes (needs RDMA/NCCL networking)
        "max_wait_min": 240,            # pending requests older than this are rejected
        "project_priority": {},         # project id -> extra priority (research project priority)
    },
    "infra": {
        "heartbeat_timeout_s": 60,
        "metrics_retention_days": 14,
        "session_expiry_warning_min": 5,
    },
}


def get(db: Session, key: str) -> dict:
    row = db.get(OrchSetting, key)
    val = deepcopy(DEFAULTS.get(key, {}))
    if row and isinstance(row.value, dict):
        val.update(row.value)
    return val


def put(db: Session, key: str, value: dict) -> dict:
    if key not in DEFAULTS:
        raise KeyError(key)
    allowed = {k: v for k, v in value.items() if k in DEFAULTS[key]}
    for k, v in allowed.items():
        d = DEFAULTS[key][k]
        if isinstance(d, bool):
            allowed[k] = bool(v)
        elif isinstance(d, (int, float)) and not isinstance(d, bool):
            v = float(v)
            if v < 0:
                raise ValueError(f"{k} must be 0 or more")
            allowed[k] = int(v) if isinstance(d, int) else v
    row = db.get(OrchSetting, key)
    merged = {**(row.value if row else {}), **allowed}
    if row:
        row.value = merged
    else:
        db.add(OrchSetting(key=key, value=merged))
    db.commit()
    return get(db, key)
