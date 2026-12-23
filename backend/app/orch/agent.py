"""DSU AI Factory node agent. Runs on every DGX machine (systemd service or Kubernetes DaemonSet).

Every few seconds it
  1. discovers the GPUs through NVML (GPUs, UUIDs, memory, utilisation, temperature, power, MIG mode,
     supported MIG profiles, MIG instances, compute processes) and sends a heartbeat,
  2. fetches its work: containers to start, stop or restart (Docker backend) and MIG layout changes,
  3. carries the work out with the Docker SDK and nvidia-smi, and
  4. reports container state and activity signals (GPU use of the container's devices, compute processes,
     JupyterLab kernel and user activity) that the idle engine needs.

Security: containers get only their allocated GPU/MIG device UUIDs, run as UID 1000 with all capabilities
dropped and no-new-privileges, never see the Docker socket, sit on an isolated bridge network with
inter-container traffic disabled, and publish JupyterLab only on the node's internal address.

    AIF_API=https://ai-factory.dsu.edu.in AIF_AGENT_BOOTSTRAP=... python -m app.orch.agent
"""
import json
import logging
import os
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

import httpx

from .discovery import collect_local

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("aif.agent")
VERSION = "1.0.0"
API = os.environ.get("AIF_API", "http://localhost:8000").rstrip("/")
STATE_FILE = os.environ.get("AIF_AGENT_STATE", "/var/lib/aif-agent/token")
BIND_IP = os.environ.get("AIF_AGENT_BIND_IP", "")          # node address reachable from the proxy
NETWORK = os.environ.get("AIF_AGENT_NETWORK", "aif-sessions")
INTERVAL = float(os.environ.get("AIF_AGENT_INTERVAL", "10"))
VERIFY = os.environ.get("AIF_AGENT_CA", True)
BACKEND = os.environ.get("AIF_AGENT_BACKEND", "docker")   # docker | kubernetes (pods are then created by the provisioner)


def jlog(event, **kw):
    log.info(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "agent": socket.gethostname(), "event": event, **kw}, default=str))


def node_ip():
    if BIND_IP:
        return BIND_IP
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    finally:
        s.close()


class Agent:
    def __init__(self):
        self.http = httpx.Client(base_url=API, timeout=20, verify=VERIFY)
        self.token = self._token()
        self.docker = None
        if BACKEND == "docker":
            import docker
            self.docker = docker.from_env()
            self._network()

    def _token(self) -> str:
        if os.environ.get("AIF_AGENT_TOKEN"):
            return os.environ["AIF_AGENT_TOKEN"]
        try:
            return open(STATE_FILE).read().strip()
        except OSError:
            pass
        r = self.http.post("/api/agents/register", headers={"X-AIF-Bootstrap": os.environ["AIF_AGENT_BOOTSTRAP"]},
                           json={"hostname": os.environ.get("AIF_NODE_NAME") or socket.gethostname(), "backend": BACKEND, "address": node_ip(),
                                 "model": os.environ.get("AIF_NODE_MODEL", "NVIDIA DGX")})
        r.raise_for_status()
        tok = r.json()["token"]
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        with open(os.open(STATE_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            f.write(tok)
        return tok

    @property
    def h(self):
        return {"Authorization": f"Bearer {self.token}"}

    def _network(self):
        if not self.docker.networks.list(names=[NETWORK]):
            self.docker.networks.create(NETWORK, driver="bridge", options={"com.docker.network.bridge.enable_icc": "false"})

    # -------------------------------------------------------------- heartbeat
    def heartbeat(self):
        hb = collect_local()
        hb.update(address=node_ip(), agent_version=VERSION, model=os.environ.get("AIF_NODE_MODEL", "NVIDIA DGX"))
        if os.environ.get("AIF_NODE_NAME"):
            hb["hostname"] = os.environ["AIF_NODE_NAME"]
        hb["info"]["containers"] = [{"name": c.name, "status": c.status, "session": c.labels.get("aif.session")}
                                    for c in self.docker.containers.list(all=True, filters={"label": "aif.session"})] if self.docker else []
        self.http.post("/api/agents/heartbeat", headers=self.h, json=hb).raise_for_status()
        self._last = hb
        return hb

    # -------------------------------------------------------------- containers
    def run(self, spec: dict, token: str):
        from docker.types import DeviceRequest
        for m in spec["mounts"]:
            os.makedirs(m["host"], exist_ok=True)
            os.chown(m["host"], spec["uid"], spec["gid"])
        lim = spec["limits"]
        dev = [DeviceRequest(device_ids=spec["devices"], capabilities=[["gpu"]])] if spec["devices"] else []
        c = self.docker.containers.run(
            spec["image"], spec["command"], name=spec["name"], detach=True, labels=spec["labels"],
            environment={**spec["env"], spec["token_env"]: token, **({"NVIDIA_VISIBLE_DEVICES": "void"} if not dev else {})},
            device_requests=dev, user=f"{spec['uid']}:{spec['gid']}",
            volumes={m["host"]: {"bind": m["container"], "mode": m["mode"]} for m in spec["mounts"]},
            ports={f"{spec['port']}/tcp": (node_ip(), None)}, network=NETWORK,
            mem_limit=f"{lim['memory_gb']}g", nano_cpus=int(lim["cpu"] * 1e9), shm_size=f"{lim['shm_gb']}g", pids_limit=8192,
            cap_drop=["ALL"], security_opt=["no-new-privileges:true"], privileged=False, ipc_mode="private")
        c.reload()
        port = c.attrs["NetworkSettings"]["Ports"][f"{spec['port']}/tcp"][0]["HostPort"]
        return c.id, f"{node_ip()}:{port}"

    def container(self, ext):
        try:
            return self.docker.containers.get(ext)
        except Exception:
            return None

    def signals(self, c, spec, token, upstream):
        """Activity of one session: its devices' use, compute processes, Jupyter kernels and last activity."""
        out = {}
        dev = set(spec["devices"])
        gu, procs = [], 0
        for g in (getattr(self, "_last", {}) or {}).get("gpus", []):
            if g["uuid"] in dev:
                gu.append(g.get("utilization") or 0)
                procs += len(g.get("processes", []))
            for i in g.get("instances", []):
                if i["uuid"] in dev:
                    procs += len(i.get("processes", []))
                    if i.get("utilization") is not None:
                        gu.append(i["utilization"])
        out["gpu_util"] = max(gu) if gu else None
        out["gpu_procs"] = procs
        base = f"http://{upstream}/session/{spec['session']}"
        try:
            req = urllib.request.Request(base + "/api/kernels", headers={"Authorization": f"token {token}"})
            ks = json.loads(urllib.request.urlopen(req, timeout=5).read())
            out["kernels_busy"] = any(k.get("execution_state") == "busy" for k in ks)
            acts = [k.get("last_activity") for k in ks if k.get("last_activity")]
            out["kernel_last_activity"] = max(acts) if acts else None
            req = urllib.request.Request(base + "/api/status", headers={"Authorization": f"token {token}"})
            out["jupyter_last_activity"] = json.loads(urllib.request.urlopen(req, timeout=5).read()).get("last_activity")
        except Exception as e:
            out["jupyter_error"] = str(e)[:200]
        return out

    def reconcile(self, work):
        reports = []
        grace = int(work.get("policy", {}).get("checkpoint_timeout_s", 60))
        for w in work["containers"]:
            spec, rep = w["spec"], {"id": w["id"]}
            c = self.container(w["external_id"]) if w["external_id"] else None
            try:
                if w["desired"] == "running" and not c:
                    ext, up = self.run(spec, w["token"])
                    rep.update(state="starting", external_id=ext, upstream=up, message="Container created.")
                elif w["desired"] == "running" and c:
                    c.reload()
                    if c.status == "running":
                        up = c.attrs["NetworkSettings"]["Ports"][f"{spec['port']}/tcp"][0]["HostPort"]
                        upstream = f"{node_ip()}:{up}"
                        sig = self.signals(c, spec, w["token"], upstream)
                        ready = "jupyter_error" not in sig
                        rep.update(state="running" if ready else "starting", upstream=upstream, signals=sig)
                    elif c.status in ("exited", "dead"):
                        logs = c.logs(tail=20).decode(errors="replace")
                        rep.update(state="failed", message=f"Container exited ({c.attrs['State'].get('ExitCode')}): {logs[-1500:]}")
                elif w["desired"] == "restart" and c:
                    c.restart(timeout=grace)
                    rep.update(state="starting", message="Restarted.")
                    self.http.post("/api/agents/report", headers=self.h, json={"containers": [rep]})
                    continue
                elif w["desired"] == "stopped":
                    if c:
                        c.stop(timeout=grace)     # SIGTERM first: workloads can checkpoint within the grace period
                        c.remove()
                    rep.update(state="stopped", message="Stopped and removed; GPU free.")
            except Exception as e:
                rep.update(state="failed", message=f"Agent error: {e}")
            reports.append(rep)
        return reports

    # -------------------------------------------------------------- MIG (administrator-controlled)
    def apply_mig(self, req) -> dict:
        i = str(req["gpu_index"])

        def run(*args):
            p = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=120)
            if p.returncode:
                raise RuntimeError((p.stdout + p.stderr).strip()[-800:])
            return p.stdout
        try:
            if req["action"] == "disable":
                run("mig", "-i", i, "-dci")
                run("mig", "-i", i, "-dgi")
                run("-i", i, "-mig", "0")
            else:
                run("-i", i, "-mig", "1")
                subprocess.run(["nvidia-smi", "mig", "-i", i, "-dci"], capture_output=True)
                subprocess.run(["nvidia-smi", "mig", "-i", i, "-dgi"], capture_output=True)
                if req["layout"]:
                    run("mig", "-i", i, "-cgi", ",".join(req["layout"]), "-C")
            return {"id": req["id"], "status": "done", "message": "Applied. A GPU reset may be needed if NVML reports a pending mode."}
        except Exception as e:
            return {"id": req["id"], "status": "failed", "message": str(e)}

    def step(self):
        self.heartbeat()
        work = self.http.get("/api/agents/work", headers=self.h).json()
        reports = self.reconcile(work) if self.docker else []
        mig = [self.apply_mig(r) for r in work.get("mig", [])]
        if reports or mig:
            self.http.post("/api/agents/report", headers=self.h, json={"containers": reports, "mig": mig}).raise_for_status()


def main():
    a = Agent()
    jlog("started", api=API, version=VERSION)
    while True:
        try:
            a.step()
        except Exception as e:
            jlog("error", error=str(e))
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
