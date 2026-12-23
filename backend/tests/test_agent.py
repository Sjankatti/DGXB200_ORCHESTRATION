"""The node agent's protocol against the real API, with NVML and Docker replaced by fakes."""
import os

import pytest
from sqlalchemy import select

from app.config import settings
from app.db import SessionLocal
from app.models import ContainerInstance, Environment
from app.orch import agent as A
from conftest import auth

FAKE_GPUS = [{"index": i, "uuid": f"GPU-fake-{i}", "name": "NVIDIA H100 80GB HBM3", "memory_total_mb": 81559, "memory_used_mb": 1,
              "utilization": 0, "temperature_c": 30, "power_w": 70.0, "processes": [],
              "mig": {"capable": True, "enabled": False, "pending": False}, "profiles": [], "instances": []} for i in range(2)]


class FakeContainer:
    def __init__(self, spec, kw):
        self.id, self.name, self.status, self.labels, self.kw = "c0ffee", spec["name"], "running", spec["labels"], kw
        self.attrs = {"NetworkSettings": {"Ports": {"8888/tcp": [{"HostPort": "49001"}]}}, "State": {"ExitCode": 0}}
        self.stopped = False

    def reload(self):
        pass

    def stop(self, timeout):
        self.stopped, self.status = timeout, "exited"

    def remove(self):
        FakeDocker.c = None


class FakeDocker:
    c = None

    class containers:
        @staticmethod
        def run(image, command, **kw):
            FakeDocker.c = FakeContainer({"name": kw["name"], "labels": kw["labels"]}, {"image": image, **kw})
            return FakeDocker.c

        @staticmethod
        def get(ext):
            if not FakeDocker.c:
                raise KeyError(ext)
            return FakeDocker.c

        @staticmethod
        def list(**kw):
            return [FakeDocker.c] if FakeDocker.c else []

    class networks:
        @staticmethod
        def list(names):
            return ["x"]


@pytest.fixture()
def agent(client, monkeypatch, tmp_path):
    settings.agent_bootstrap_token = "boot-secret"
    monkeypatch.setenv("AIF_AGENT_BOOTSTRAP", "boot-secret")
    monkeypatch.setattr(A, "STATE_FILE", str(tmp_path / "token"))
    monkeypatch.setattr(A, "node_ip", lambda: "10.0.0.7")
    monkeypatch.setattr(A, "collect_local", lambda: {"hostname": "dgx-test-01", "info": {"driver": "580", "cuda": "13.0"},
                                                       "gpus": [dict(g) for g in FAKE_GPUS]})
    monkeypatch.setattr(A.socket, "gethostname", lambda: "dgx-test-01")
    monkeypatch.setattr(A.os, "makedirs", lambda *a, **k: None)
    monkeypatch.setattr(A.os, "chown", lambda *a, **k: None)
    import docker
    monkeypatch.setattr(docker, "from_env", lambda: FakeDocker)
    ag = A.Agent.__new__(A.Agent)
    ag.http = client
    os.makedirs(tmp_path, exist_ok=True)
    ag.token = ag._token()
    ag.docker = FakeDocker
    monkeypatch.setattr(ag, "signals", lambda c, spec, tok, up: {"gpu_util": 3, "gpu_procs": 0, "kernels_busy": False})
    yield ag
    from app.models import DgxMachine
    with SessionLocal() as db:  # leave the fleet as the other tests expect it
        m = db.scalar(select(DgxMachine).where(DgxMachine.hostname == "dgx-test-01"))
        if m:
            db.delete(m)
            db.commit()


def test_agent_registration_requires_bootstrap(client):
    settings.agent_bootstrap_token = "boot-secret"
    assert client.post("/api/agents/register", json={"hostname": "x"}, headers={"X-AIF-Bootstrap": "nope"}).status_code == 401
    assert client.post("/api/agents/heartbeat", json={}, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_agent_runs_and_stops_a_docker_session(client, admin, agent):
    agent.step()  # register + heartbeat: the machine and its two GPUs appear
    gpus = [g for g in client.get("/api/gpus", headers=admin).json() if g["machine"] == "dgx-test-01"]
    assert len(gpus) == 2 and not gpus[0]["simulated"]
    h = auth(client, "agent.user@dsu.test")
    with SessionLocal() as db:
        env = db.scalar(select(Environment).where(Environment.key == "pytorch")).id
    s = client.post("/api/gpu/request", headers=h, json={"allocation_type": "exclusive", "environment_id": env, "gpu_model": "H100",
                                                         "duration_hours": 1}).json()
    assert s["status"] == "provisioning" and s["machine"] == "dgx-test-01"
    agent.step()  # creates the container
    kw = FakeDocker.c.kw
    assert kw["device_requests"][0].device_ids == [f"GPU-fake-{s['devices'][0]['gpu_index']}"]
    assert kw["cap_drop"] == ["ALL"] and kw["privileged"] is False and "no-new-privileges:true" in kw["security_opt"]
    assert not any("docker.sock" in v for v in kw["volumes"]) and kw["user"] == "1000:1000"
    assert kw["environment"]["AIF_JUPYTER_TOKEN"] and kw["ports"] == {"8888/tcp": ("10.0.0.7", None)}
    agent.step()  # container is up and Jupyter answers -> running
    s2 = client.get(f"/api/gpu/session/{s['id']}", headers=h).json()
    assert s2["status"] == "running" and s2["links"]["jupyter"]
    with SessionLocal() as db:
        ci = db.scalar(select(ContainerInstance).where(ContainerInstance.session_id == s["id"]))
        assert ci.upstream == "10.0.0.7:49001" and ci.signals["gpu_util"] == 3
    client.post("/api/instances/stop", headers=h, json={"session_id": s["id"]})
    assert client.get(f"/api/gpu/session/{s['id']}", headers=h).json()["status"] == "stopping"
    c = FakeDocker.c
    agent.step()  # agent stops it with the checkpoint grace and reports
    assert c.stopped == 60
    done = client.get(f"/api/gpu/session/{s['id']}", headers=h).json()
    assert done["status"] == "stopped" and all(d["released"] for d in done["devices"])
