"""Composite idle detection (never GPU utilisation alone).

A session counts as idle only while ALL of these hold:
  1. GPU utilisation of every allocated device is below the threshold,
  2. no compute process runs on its devices,
  3. no registered training or inference job is active,
  4. no notebook kernel is executing (or did so within the interaction window),
  5. no user traffic through the session proxy within the interaction window.
After idle has held for `timeout_min` continuous minutes the user is warned, and if it still holds after
`grace_min` the container is stopped (with a SIGTERM grace for checkpointing) and the GPU released.
Any activity at any point resets the clock. Exempt sessions are never stopped for idleness.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone


def aware(t):
    if t is None:
        return None
    if isinstance(t, str):
        t = datetime.fromisoformat(t.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


@dataclass
class Signals:
    gpu_util: float | None = None          # max over the session's devices, %
    gpu_procs: int = 0                     # compute processes on its devices
    active_jobs: int = 0                   # registered jobs still active
    kernels_busy: bool = False
    last_kernel_activity: datetime | None = None
    last_interaction: datetime | None = None
    reported_at: datetime | None = None


@dataclass
class State:
    idle_since: datetime | None = None
    warned_at: datetime | None = None
    stop_at: datetime | None = None


@dataclass
class Decision:
    action: str            # active | idle | warn | wait | stop | exempt | unknown
    state: State
    active_because: list = field(default_factory=list)
    idle_minutes: float = 0.0


def evaluate(now: datetime, sig: Signals, st: State, policy: dict, exempt: bool = False) -> Decision:
    if exempt:
        return Decision("exempt", State(), ["idle exemption granted"])
    win = timedelta(minutes=policy["interaction_window_min"])
    why = []
    if sig.reported_at is None:
        # No report from the node yet: never stop on missing data.
        return Decision("unknown", st, ["no activity report yet"])
    if sig.gpu_util is not None and sig.gpu_util >= policy["gpu_util_threshold"]:
        why.append(f"GPU utilisation {sig.gpu_util:.0f}%")
    if sig.gpu_procs > 0:
        why.append(f"{sig.gpu_procs} GPU compute process(es)")
    if sig.active_jobs > 0:
        why.append(f"{sig.active_jobs} registered job(s) running")
    if policy.get("check_kernels", True):
        if sig.kernels_busy:
            why.append("a notebook kernel is executing")
        elif sig.last_kernel_activity and now - aware(sig.last_kernel_activity) < win:
            why.append("a notebook kernel ran recently")
    if policy.get("check_interaction", True) and sig.last_interaction and now - aware(sig.last_interaction) < win:
        why.append("the user is active in the session")
    if why:
        return Decision("active", State(), why)
    since = aware(st.idle_since) or now
    mins = (now - since).total_seconds() / 60
    new = State(since, aware(st.warned_at), aware(st.stop_at))
    if new.stop_at:
        return Decision("stop" if now >= new.stop_at else "wait", new, [], mins)
    if mins >= policy["timeout_min"]:
        new.warned_at = now
        new.stop_at = now + timedelta(minutes=policy["grace_min"])
        return Decision("stop" if policy["grace_min"] <= 0 else "warn", new, [], mins)
    return Decision("idle", new, [], mins)
