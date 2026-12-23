"""Background services. Each runs as its own process (or all in one with `all`), logs JSON lines, records a
heartbeat in service_status and answers GET /healthz on its own port.

    python -m app.orch.services all            # scheduler, provisioner, idle, metering, notifications, monitoring (+sim)
    python -m app.orch.services scheduler      # one service
Ports: AIF_HEALTH_PORT (default 8090; `all` uses that one port for every service).
"""
import json
import logging
import os
import socket
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

from sqlalchemy import delete, select

from ..config import settings
from ..db import SessionLocal
from ..models import ContainerInstance, DgxMachine, GpuMetric, GpuSession, ServiceStatus
from . import scheduler
from . import sessions as SS
from . import settings as OS
from .discovery import mark_offline
from .notify import deliver_pending

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("aif.services")
STATE = {}


def jlog(service, event, **kw):
    log.info(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "service": service, "event": event, **kw}, default=str))


def beat(db, name, ok=True, **detail):
    row = db.get(ServiceStatus, name)
    if not row:
        row = ServiceStatus(name=name)
        db.add(row)
    row.host, row.ok, row.detail, row.beat_at = socket.gethostname(), ok, detail, datetime.now(timezone.utc)
    db.commit()
    STATE[name] = {"ok": ok, "at": time.time(), **detail}


# ------------------------------------------------------------------ the services
def svc_scheduler(db):
    """GPU scheduler + allocation engine: works through the pending queue in policy order."""
    return scheduler.process_queue(db, SS.on_allocated)


_k8s = None


def svc_provisioner(db):
    """Kubernetes container provisioning (Docker nodes are handled by their agents, simulation in-process)."""
    global _k8s
    todo = db.scalars(select(ContainerInstance).where(ContainerInstance.backend == "kubernetes",
                                                      ContainerInstance.state.not_in(["stopped", "failed"]))).all()
    if not todo:
        return {"kubernetes": 0}
    if _k8s is None:
        from .provision import KubernetesBackend
        _k8s = KubernetesBackend()
    done = 0
    for ci in todo:
        sess = db.get(GpuSession, ci.session_id)
        m = db.get(DgxMachine, ci.machine_id)
        try:
            if ci.desired == "running" and ci.state == "requested":
                ci.upstream, ci.state = _k8s.create(ci, m.hostname), "starting"
            elif ci.desired == "running" and ci.state == "starting":
                ph = _k8s.phase(ci)
                if ph == "Running":
                    ci.state = "running"
                    from .provision import mark_running
                    mark_running(db, sess)
                elif ph in ("Failed", "Gone"):
                    ci.state, ci.message = "failed", f"Pod {ph}"
            elif ci.desired == "running" and ci.state == "running":
                ph = _k8s.phase(ci)
                if ph in ("Failed", "Succeeded", "Gone"):
                    ci.state, ci.message = "failed", f"Pod {ph}"
                else:
                    ci.signals = {**_k8s.signals(ci), "reported_at": datetime.now(timezone.utc).isoformat()}
            elif ci.desired == "restart":
                _k8s.delete(ci, OS.get(db, "idle")["checkpoint_timeout_s"])
                ci.state, ci.desired = "requested", "running"
            elif ci.desired == "stopped":
                _k8s.delete(ci, OS.get(db, "idle")["checkpoint_timeout_s"])
                ci.state = "stopped"
            ci.updated_at = datetime.now(timezone.utc)
            db.commit()
            if ci.state in ("stopped", "failed"):
                if ci.state == "failed":
                    sess.stop_reason = "failed: " + ci.message[:50]
                SS.finalize(db, sess)
            done += 1
        except Exception as e:
            db.rollback()
            ci.message = f"Kubernetes error: {e}"[:2000]
            db.commit()
    return {"kubernetes": done}


def svc_idle(db):
    acts = SS.idle_tick(db)
    return {"checked": len(acts), "stopping": sum(1 for a in acts if a["action"] in ("stop", "expired")),
            "warned": sum(1 for a in acts if a["action"] == "warn")}


def svc_metering(db):
    """Closes sessions whose container is confirmed gone but were not finalised (e.g. API restart mid-stop)."""
    n = 0
    for s in db.scalars(select(GpuSession).where(GpuSession.status == "stopping")):
        ci = SS.instance_of(db, s)
        if not ci or ci.state in ("stopped", "failed"):
            SS.finalize(db, s)
            n += 1
    return {"finalised": n}


def svc_notifications(db):
    return {"emailed": deliver_pending(db)}


def svc_monitoring(db):
    infra = OS.get(db, "infra")
    gone = mark_offline(db, infra["heartbeat_timeout_s"])
    cutoff = datetime.now(timezone.utc) - timedelta(days=infra["metrics_retention_days"])
    db.execute(delete(GpuMetric).where(GpuMetric.time < cutoff))
    db.commit()
    if gone:
        jlog("monitoring", "machines_offline", machines=gone)
    return {"offline": gone}


def svc_sim(db):
    from .sim import ensure_fleet, tick
    ensure_fleet(db, settings.sim_machines)
    tick(db)
    return {"simulated_machines": settings.sim_machines}


SERVICES = {"scheduler": (svc_scheduler, 3), "provisioner": (svc_provisioner, 5), "idle": (svc_idle, 30),
            "metering": (svc_metering, 30), "notifications": (svc_notifications, 30), "monitoring": (svc_monitoring, 15),
            "sim": (svc_sim, 10)}


def loop(name, stop: threading.Event):
    fn, every = SERVICES[name]
    jlog(name, "started", every_s=every)
    while not stop.is_set():
        db = SessionLocal()
        try:
            out = fn(db)
            beat(db, name, True, **(out or {}))
        except Exception as e:
            db.rollback()
            jlog(name, "error", error=str(e), trace=traceback.format_exc(limit=3))
            try:
                beat(db, name, False, error=str(e)[:300])
            except Exception:
                pass
        finally:
            db.close()
        stop.wait(every)


class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        now = time.time()
        ok = bool(STATE) and all(v["ok"] and now - v["at"] < 300 for v in STATE.values())
        body = json.dumps({"ok": ok, "services": STATE}, default=str).encode()
        self.send_response(200 if ok else 503)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main(argv):
    which = argv[1] if len(argv) > 1 else "all"
    names = [n for n in SERVICES if n != "sim" or settings.simulate] if which == "all" else [which]
    from .seed import seed
    with SessionLocal() as db:
        seed(db)
    stop = threading.Event()
    threads = [threading.Thread(target=loop, args=(n, stop), daemon=True, name=n) for n in names]
    for t in threads:
        t.start()
    srv = HTTPServer(("0.0.0.0", int(os.environ.get("AIF_HEALTH_PORT", "8090"))), Health)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        stop.set()


if __name__ == "__main__":
    main(sys.argv)
