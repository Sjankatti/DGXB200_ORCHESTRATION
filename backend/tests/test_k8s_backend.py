"""Kubernetes backend: the pod it would create, checked with a fake API client."""
from app.orch.provision import KubernetesBackend


class Rec:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def f(*a, **k):
            self.calls.append((name, a, k))
            if name == "read_namespace":
                return {}
        return f


class FakeC:
    class exceptions:
        class ApiException(Exception):
            status = 404

    V1Secret = V1ObjectMeta = V1Namespace = staticmethod(lambda **k: k)


def test_pod_spec_is_isolated_and_requests_the_mig_resource():
    b = KubernetesBackend.__new__(KubernetesBackend)
    b.core, b.net, b.c, b.proxy_ns_label = Rec(), Rec(), FakeC, "aif-proxy"
    spec = {"name": "aif-dsu-gpu-0007", "session": "DSU-GPU-0007", "image": "nvcr.io/nvidia/pytorch:26.11-py3", "command": ["bash", "-lc", "jupyter lab"],
            "port": 8888, "devices": ["MIG-x"], "k8s_resources": {"nvidia.com/mig-1g.23gb": 1}, "env": {"HOME": "/workspace"},
            "token_env": "AIF_JUPYTER_TOKEN", "limits": {"cpu": 8, "memory_gb": 64, "shm_gb": 8}, "uid": 1000, "gid": 1000,
            "user_id": 42, "cpu_only": False, "labels": {"aif.session": "DSU-GPU-0007", "aif.user": "42"}, "mounts": []}
    ci = type("CI", (), {"spec": spec, "token": "t0k"})()
    up = b.create(ci, "dgx-01")
    assert up == "aif-dsu-gpu-0007.aif-u42.svc.cluster.local:8888"
    pod = next(a[1] for n, a, k in b.core.calls if n == "create_namespaced_pod")
    c = pod["spec"]["containers"][0]
    assert pod["spec"]["nodeSelector"] == {"kubernetes.io/hostname": "dgx-01"}
    assert c["resources"]["limits"]["nvidia.com/mig-1g.23gb"] == "1" and "nvidia.com/gpu" not in c["resources"]["limits"]
    assert pod["spec"]["securityContext"]["runAsNonRoot"] and c["securityContext"] == {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
    assert pod["spec"]["automountServiceAccountToken"] is False
    assert not any("docker.sock" in str(v) for v in pod["spec"]["volumes"])
    assert {"name": "AIF_JUPYTER_TOKEN", "valueFrom": {"secretKeyRef": {"name": "aif-dsu-gpu-0007", "key": "token"}}} in c["env"]
