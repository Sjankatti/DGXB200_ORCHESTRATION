"""Container provisioning engine.

A ContainerInstance row is the desired state of one user environment. Who makes it real depends on the
machine's backend:
  docker      the node agent on that DGX polls /api/agents/work and runs the container (agent.py)
  kubernetes  this module creates a Pod, Service, Secret and per-user namespace through the Kubernetes API
  simulation  nothing is started; a labelled stand-in page is served instead of JupyterLab
Every container gets only its allocated GPU or MIG device, runs as UID 1000 without privileges or added
capabilities, never sees the Docker socket, and is reached only through the authenticated /session/ proxy.
"""
import os
import secrets
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import ContainerInstance, DgxMachine, Environment, GpuAllocation, GpuSession, MigInstance, Project, User

STORAGE_ROOT = os.environ.get("AIF_NODE_STORAGE", "/data/aif")       # on each DGX (or a shared mount)
PROXY_PREFIX = "/session"


def utcnow():
    return datetime.now(timezone.utc)


def build_spec(db: Session, sess: GpuSession, token: str) -> dict:
    env = db.get(Environment, sess.environment_id)
    user = db.get(User, sess.user_id)
    allocs = db.scalars(select(GpuAllocation).where(GpuAllocation.session_id == sess.id, GpuAllocation.ended_at.is_(None))).all()
    devices, k8s_resources = [], {}
    for a in allocs:
        if a.kind == "mig" and a.mig_instance_id:
            i = db.get(MigInstance, a.mig_instance_id)
            devices.append(i.uuid)
            key = f"nvidia.com/mig-{i.profile}"
            k8s_resources[key] = k8s_resources.get(key, 0) + 1
        elif a.kind == "exclusive" and a.lock_key:
            devices.append(a.lock_key.split(":", 1)[1])
            k8s_resources["nvidia.com/gpu"] = k8s_resources.get("nvidia.com/gpu", 0) + 1
    base = f"{PROXY_PREFIX}/{sess.code}/"
    j = env.jupyter or {}
    install = "pip install --user --quiet jupyterlab && export PATH=$HOME/.local/bin:$PATH && " if j.get("install") else ""
    cmd = (f"{install}exec jupyter lab --ip=0.0.0.0 --port={j.get('port', 8888)} --no-browser "
           f"--ServerApp.base_url={base} --IdentityProvider.token=\"$AIF_JUPYTER_TOKEN\" "
           f"--ServerApp.root_dir=/workspace --ServerApp.allow_remote_access=True --ServerApp.terminals_enabled=True")
    lim = {**{"cpu": 16, "memory_gb": 128, "shm_gb": 16}, **(env.limits or {})}
    project = db.get(Project, sess.project_id) if sess.project_id else None
    return {
        "name": f"aif-{sess.code.lower()}", "session": sess.code, "image": env.image, "command": ["bash", "-lc", cmd],
        "port": j.get("port", 8888), "vscode": bool(j.get("vscode")), "devices": devices, "k8s_resources": k8s_resources,
        "env": {"AIF_SESSION": sess.code, "AIF_USER": user.email, "HOME": "/workspace", "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
                "JUPYTER_CONFIG_DIR": "/workspace/.jupyter"},
        "token_env": "AIF_JUPYTER_TOKEN",
        "mounts": [{"host": f"{STORAGE_ROOT}/users/{user.id}", "container": "/workspace", "mode": "rw"}] +
                  ([{"host": f"{STORAGE_ROOT}/projects/{project.id}", "container": "/workspace/project", "mode": "rw"}] if project else []),
        "limits": lim, "uid": 1000, "gid": 1000, "user_id": user.id, "cpu_only": not devices and sess.allocation_type == "cpu",
        "labels": {"aif.session": sess.code, "aif.user": str(user.id)},
    }


def create_instance(db: Session, sess: GpuSession) -> ContainerInstance:
    m = db.get(DgxMachine, sess.machine_id)
    token = secrets.token_urlsafe(32)
    ci = ContainerInstance(session_id=sess.id, machine_id=m.id, backend=m.backend, desired="running", state="requested",
                           spec=build_spec(db, sess, token), token=token)
    db.add(ci)
    sess.status = "provisioning"
    db.commit()
    if m.backend == "simulation":
        simulate_start(db, ci, sess)
    return ci


def simulate_start(db: Session, ci: ContainerInstance, sess: GpuSession):
    ci.state, ci.upstream, ci.external_id = "running", "simulation", f"sim-{sess.code.lower()}"
    ci.message = "Simulation mode: no container was started and no GPU is used."
    ci.updated_at = utcnow()
    mark_running(db, sess)


def mark_running(db: Session, sess: GpuSession):
    if sess.status in ("provisioning", "allocated"):
        sess.status = "running"
        sess.started_at = sess.started_at or utcnow()
        hours = float((sess.request or {}).get("duration_hours") or 4)
        from datetime import timedelta
        sess.expires_at = sess.started_at + timedelta(hours=hours)
        sess.last_activity_at = utcnow()
    db.commit()


# ---------------------------------------------------------------- Kubernetes backend
class KubernetesBackend:
    """Used by the provisioner service when the cluster API is reachable (in-cluster or KUBECONFIG)."""

    def __init__(self):
        from kubernetes import client, config
        try:
            config.load_incluster_config()
        except Exception:
            config.load_kube_config()
        self.core, self.net = client.CoreV1Api(), client.NetworkingV1Api()
        self.c = client
        self.proxy_ns_label = os.environ.get("AIF_PROXY_NAMESPACE_LABEL", "aif-proxy")

    def ns(self, uid):
        return f"aif-u{uid}"

    def ensure_namespace(self, uid):
        c, name = self.c, self.ns(uid)
        try:
            self.core.read_namespace(name)
            return name
        except c.exceptions.ApiException as e:
            if e.status != 404:
                raise
        self.core.create_namespace(c.V1Namespace(metadata=c.V1ObjectMeta(name=name, labels={"aif.user": str(uid), "aif.managed": "true"})))
        # Only the session proxy may reach pods; pods may reach DNS and the internet, not other namespaces.
        self.net.create_namespaced_network_policy(name, {
            "apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy", "metadata": {"name": "aif-isolation"},
            "spec": {"podSelector": {}, "policyTypes": ["Ingress", "Egress"],
                     "ingress": [{"from": [{"namespaceSelector": {"matchLabels": {"aif.role": self.proxy_ns_label}}}]}],
                     "egress": [{"to": [{"namespaceSelector": {}, "podSelector": {"matchLabels": {"k8s-app": "kube-dns"}}}],
                                 "ports": [{"protocol": "UDP", "port": 53}, {"protocol": "TCP", "port": 53}]},
                                {"to": [{"ipBlock": {"cidr": "0.0.0.0/0", "except": os.environ.get("AIF_CLUSTER_CIDRS", "10.0.0.0/8").split(",")}}]}]}})
        self.core.create_namespaced_persistent_volume_claim(name, {
            "apiVersion": "v1", "kind": "PersistentVolumeClaim", "metadata": {"name": "workspace"},
            "spec": {"accessModes": ["ReadWriteOnce"], "resources": {"requests": {"storage": os.environ.get("AIF_USER_STORAGE", "100Gi")}},
                     **({"storageClassName": os.environ["AIF_STORAGE_CLASS"]} if os.environ.get("AIF_STORAGE_CLASS") else {})}})
        return name

    def create(self, ci: ContainerInstance, hostname: str) -> str:
        sp, c = ci.spec, self.c
        ns = self.ensure_namespace(sp["user_id"])
        name = sp["name"]
        self.core.create_namespaced_secret(ns, c.V1Secret(metadata=c.V1ObjectMeta(name=name), string_data={"token": ci.token}))
        lim = sp["limits"]
        resources = {"cpu": str(lim["cpu"]), "memory": f"{lim['memory_gb']}Gi", **{k: str(v) for k, v in sp["k8s_resources"].items()}}
        pod = {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": name, "labels": {"app": name, **sp["labels"]}},
               "spec": {"nodeSelector": {"kubernetes.io/hostname": hostname}, "restartPolicy": "Never",
                        "automountServiceAccountToken": False, "enableServiceLinks": False,
                        "securityContext": {"runAsUser": sp["uid"], "runAsGroup": sp["gid"], "fsGroup": sp["gid"], "runAsNonRoot": True,
                                            "seccompProfile": {"type": "RuntimeDefault"}},
                        "containers": [{"name": "env", "image": sp["image"], "command": sp["command"],
                                        "env": [{"name": k, "value": v} for k, v in sp["env"].items()] +
                                               [{"name": sp["token_env"], "valueFrom": {"secretKeyRef": {"name": name, "key": "token"}}}],
                                        "ports": [{"containerPort": sp["port"]}],
                                        "resources": {"limits": resources, "requests": {"cpu": "1", "memory": "4Gi"}},
                                        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                                        "volumeMounts": [{"name": "workspace", "mountPath": "/workspace"}, {"name": "shm", "mountPath": "/dev/shm"}]}],
                        "volumes": [{"name": "workspace", "persistentVolumeClaim": {"claimName": "workspace"}},
                                    {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": f"{lim['shm_gb']}Gi"}}]}}
        if sp["cpu_only"]:
            pod["spec"]["containers"][0]["env"].append({"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"})
        self.core.create_namespaced_pod(ns, pod)
        self.core.create_namespaced_service(ns, {"apiVersion": "v1", "kind": "Service", "metadata": {"name": name},
                                                 "spec": {"selector": {"app": name}, "ports": [{"port": sp["port"], "targetPort": sp["port"]}]}})
        return f"{name}.{ns}.svc.cluster.local:{sp['port']}"

    def phase(self, ci: ContainerInstance) -> str:
        try:
            p = self.core.read_namespaced_pod(ci.spec["name"], self.ns(ci.spec["user_id"]))
            return p.status.phase or "Unknown"
        except self.c.exceptions.ApiException as e:
            return "Gone" if e.status == 404 else "Unknown"

    def signals(self, ci: ContainerInstance) -> dict:
        """Activity of a pod: JupyterLab kernels and last activity through its Service, GPU use from the
        DCGM exporter (which labels metrics with pod and namespace) when AIF_PROMETHEUS_URL is set."""
        import httpx
        out = {}
        base = f"http://{ci.upstream}/session/{ci.spec['session']}"
        h = {"Authorization": f"token {ci.token}"}
        try:
            ks = httpx.get(base + "/api/kernels", headers=h, timeout=5).json()
            out["kernels_busy"] = any(k.get("execution_state") == "busy" for k in ks)
            acts = [k.get("last_activity") for k in ks if k.get("last_activity")]
            out["kernel_last_activity"] = max(acts) if acts else None
            out["jupyter_last_activity"] = httpx.get(base + "/api/status", headers=h, timeout=5).json().get("last_activity")
        except Exception as e:
            out["jupyter_error"] = str(e)[:200]
        prom = os.environ.get("AIF_PROMETHEUS_URL")
        if prom:
            sel = f'pod="{ci.spec["name"]}",namespace="{self.ns(ci.spec["user_id"])}"'
            try:
                r = httpx.get(f"{prom}/api/v1/query", params={"query": f"max(DCGM_FI_DEV_GPU_UTIL{{{sel}}})"}, timeout=5).json()
                v = r["data"]["result"]
                out["gpu_util"] = float(v[0]["value"][1]) if v else 0.0
                r = httpx.get(f"{prom}/api/v1/query", params={"query": f"count(DCGM_FI_DEV_FB_USED{{{sel}}} > 512)"}, timeout=5).json()
                v = r["data"]["result"]
                out["gpu_procs"] = int(float(v[0]["value"][1])) if v else 0
            except Exception as e:
                out["prometheus_error"] = str(e)[:200]
        return out

    def delete(self, ci: ContainerInstance, grace_s: int = 60):
        ns, name = self.ns(ci.spec["user_id"]), ci.spec["name"]
        for fn in (lambda: self.core.delete_namespaced_pod(name, ns, grace_period_seconds=grace_s),
                   lambda: self.core.delete_namespaced_service(name, ns), lambda: self.core.delete_namespaced_secret(name, ns)):
            try:
                fn()
            except self.c.exceptions.ApiException as e:
                if e.status != 404:
                    raise
