"""GPU orchestration against the labelled simulated fleet: the 10 acceptance tests and more."""
import threading
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import func, select

from app.db import SessionLocal
from app.models import (ContainerInstance, DgxMachine, Environment, GpuAllocation, GpuDevice, GpuSession, MigInstance, Notification,
                        UsageRecord, User)
from app.orch import idle as I, scheduler, sessions as SS
from app.orch.sim import ensure_fleet, tick
from conftest import auth


def now():
    return datetime.now(timezone.utc)


@pytest.fixture(scope="module")
def fleet(client):
    with SessionLocal() as db:
        ensure_fleet(db, 2)
        tick(db)
        env = db.scalar(select(Environment).where(Environment.key == "pytorch"))
        return {"env": env.id}


@pytest.fixture(scope="module")
def people(client, admin, fleet):
    a = auth(client, "stu.a@dsu.test", name="Student A")
    b = auth(client, "stu.b@dsu.test", name="Student B")
    r = client.post("/api/users", headers=admin, json={"email": "fac@dsu.test", "full_name": "Faculty F", "department": "CSE",
                                                        "password": "Password!123", "role": "faculty"})
    assert r.status_code in (200, 201), r.text
    f = auth(client, "fac@dsu.test", register=False)
    return {"a": a, "b": b, "f": f}


def req(client, h, fleet, **kw):
    body = {"workload_type": "Deep Learning", "allocation_type": "mig", "environment_id": fleet["env"], "duration_hours": 2, **kw}
    return client.post("/api/gpu/request", headers=h, json=body)


def stop(client, h, sid):
    return client.post("/api/instances/stop", headers=h, json={"session_id": sid})


def active_keys():
    with SessionLocal() as db:
        return list(db.scalars(select(GpuAllocation.lock_key).where(GpuAllocation.ended_at.is_(None), GpuAllocation.lock_key.is_not(None))))


def test_discovery_and_availability(client, admin, people, fleet):
    gpus = client.get("/api/gpus", headers=admin).json()
    assert len(gpus) == 16 and all(g["simulated"] for g in gpus)
    g0 = next(g for g in gpus if g["machine"] == "dgx-sim-01" and g["index"] == 0)
    assert g0["mig_enabled"] and len(g0["mig_instances"]) == 7 and "3g.90gb" in g0["supported_profiles"]
    av = client.get("/api/gpus/availability", headers=people["a"]).json()
    m1 = next(r for r in av if r["machine"] == "dgx-sim-01")
    assert m1["exclusive_total"] == 6 and {p["profile"] for p in m1["mig_profiles"]} == {"1g.23gb", "2g.45gb", "3g.90gb"}
    assert client.get("/api/gpus", headers=people["a"]).json()[0]["uuid"] is None  # students do not see UUIDs
    rec = client.get("/api/gpus/recommend", params={"workload": "LLM Fine-Tuning"}, headers=people["a"]).json()
    assert rec["allocation_type"] == "exclusive" and rec["available_now"]


def test_1_student_gets_gpu_and_jupyter(client, people, fleet):
    r = req(client, people["a"], fleet, mig_profile="1g.23gb")
    assert r.status_code == 201, r.text
    s = r.json()
    assert s["status"] == "running" and s["simulated"] and s["links"]["jupyter"].startswith(f"/session/{s['code']}/")
    assert s["devices"][0]["kind"] == "mig" and s["devices"][0]["mig_profile"] == "1g.23gb"
    assert stop(client, people["a"], s["id"]).json()["status"] == "stopped"


def test_2_no_double_allocation_under_concurrency(client, fleet):
    """20 threads race for seven 1g.23gb instances: each instance goes to exactly one session."""
    with SessionLocal() as db:
        uid = db.scalar(select(User.id).where(User.email == "root@test.local"))
        sess = []
        for k in range(20):
            s = GpuSession(code=f"RACE-{k}", user_id=uid, environment_id=fleet["env"], allocation_type="mig", gpu_count=1,
                           mig_profile="1g.23gb", status="pending")
            db.add(s)
        db.commit()
        ids = [s.id for s in db.scalars(select(GpuSession).where(GpuSession.code.like("RACE-%")))]
    got = []

    def go(i):
        with SessionLocal() as db:
            s = db.get(GpuSession, i)
            if scheduler.allocate(db, s, scheduler.request_of(s)):
                got.append(i)
    ts = [threading.Thread(target=go, args=(i,)) for i in ids]
    [t.start() for t in ts]
    [t.join() for t in ts]
    keys = [k for k in active_keys() if k.startswith("mig:")]
    assert len(got) == 7 and len(keys) == len(set(keys))
    with SessionLocal() as db:
        for i in ids:
            scheduler.release(db, i)
            db.get(GpuSession, i).status = "stopped"
        db.commit()


def test_3_exclusive_gpu_is_reserved(client, people, fleet):
    a = req(client, people["a"], fleet, allocation_type="exclusive").json()
    assert a["status"] == "running" and a["devices"][0]["kind"] == "exclusive"
    with SessionLocal() as db:
        ci = db.scalar(select(ContainerInstance).where(ContainerInstance.session_id == a["id"]))
        assert len(ci.spec["devices"]) == 1 and ci.spec["devices"][0].startswith("GPU-")
        mine = ci.spec["devices"][0]
    b = req(client, people["b"], fleet, allocation_type="exclusive").json()
    with SessionLocal() as db:
        cb = db.scalar(select(ContainerInstance).where(ContainerInstance.session_id == b["id"]))
        assert cb.spec["devices"][0] != mine
    stop(client, people["a"], a["id"])
    stop(client, people["b"], b["id"])


def test_4_mig_slice_exposes_only_that_device(client, people, fleet):
    s = req(client, people["a"], fleet, min_memory_gb=40).json()  # smallest profile with >= 40 GB
    assert s["devices"][0]["mig_profile"] == "2g.45gb"
    with SessionLocal() as db:
        ci = db.scalar(select(ContainerInstance).where(ContainerInstance.session_id == s["id"]))
        assert ci.spec["devices"] == [db.get(MigInstance, db.scalar(select(GpuAllocation.mig_instance_id).where(
            GpuAllocation.session_id == s["id"]))).uuid]
        assert ci.spec["devices"][0].startswith("MIG-") and ci.spec["k8s_resources"] == {"nvidia.com/mig-2g.45gb": 1}
    stop(client, people["a"], s["id"])


def _idle_signals(code):
    with SessionLocal() as db:
        s = db.scalar(select(GpuSession).where(GpuSession.code == code))
        ci = SS.instance_of(db, s)
        ci.signals = {"reported_at": now().isoformat(), "gpu_util": 0.5, "gpu_procs": 0, "kernels_busy": False}
        s.last_activity_at = now() - timedelta(hours=2)
        db.commit()


def test_5_idle_for_30_minutes_is_warned_then_stopped(client, people, fleet):
    s = req(client, people["a"], fleet).json()
    _idle_signals(s["code"])
    t0 = now()
    with SessionLocal() as db:
        acts = {a["session"]: a for a in SS.idle_tick(db, t0)}
        assert acts[s["code"]]["action"] == "idle"
        acts = {a["session"]: a for a in SS.idle_tick(db, t0 + timedelta(minutes=31))}
        assert acts[s["code"]]["action"] == "warn"
        acts = {a["session"]: a for a in SS.idle_tick(db, t0 + timedelta(minutes=33))}
        assert acts[s["code"]]["action"] == "wait"
        SS.idle_tick(db, t0 + timedelta(minutes=37))
    got = client.get(f"/api/gpu/session/{s['code']}", headers=people["a"]).json()
    assert got["status"] == "stopped" and got["stop_reason"] == "idle"
    assert not any(d["released"] is False for d in got["devices"])
    with SessionLocal() as db:
        kinds = [n.kind for n in db.scalars(select(Notification).where(Notification.session_id == s["id"]))]
        assert {"idle_warning", "shutdown", "released"} <= set(kinds)
        rec = db.scalar(select(UsageRecord).where(UsageRecord.session_code == s["code"]))
        assert rec.stop_reason == "idle" and rec.idle_hours > 0.5


def test_6_registered_training_job_is_never_idle(client, people, fleet):
    s = req(client, people["a"], fleet).json()
    _idle_signals(s["code"])
    with SessionLocal() as db:
        tok = SS.instance_of(db, db.get(GpuSession, s["id"])).token
    assert client.post(f"/api/gpu/session/{s['code']}/jobs", json={"name": "train"}, headers={"X-AIF-Session-Token": "wrong"}).status_code == 403
    assert client.post(f"/api/gpu/session/{s['code']}/jobs", json={"name": "train"}, headers={"X-AIF-Session-Token": tok}).status_code == 201
    t0 = now()
    with SessionLocal() as db:
        for m in (0, 31, 40):
            acts = {a["session"]: a for a in SS.idle_tick(db, t0 + timedelta(minutes=m))}
            assert acts[s["code"]]["action"] == "active" and "registered job" in acts[s["code"]]["because"][0]
    stop(client, people["a"], s["id"])


def test_idle_rules_pure():
    pol = {"timeout_min": 30, "gpu_util_threshold": 5, "grace_min": 5, "interaction_window_min": 2, "check_kernels": True, "check_interaction": True}
    t = now()
    sig = I.Signals(gpu_util=1, reported_at=t)
    assert I.evaluate(t, I.Signals(), I.State(), pol).action == "unknown"          # no report: never stop
    assert I.evaluate(t, I.Signals(gpu_util=50, reported_at=t), I.State(t - timedelta(hours=1)), pol).action == "active"
    assert I.evaluate(t, I.Signals(gpu_util=1, kernels_busy=True, reported_at=t), I.State(t - timedelta(hours=1)), pol).action == "active"
    assert I.evaluate(t, sig, I.State(t - timedelta(minutes=29)), pol).action == "idle"
    assert I.evaluate(t, sig, I.State(t - timedelta(minutes=30)), pol).action == "warn"
    assert I.evaluate(t, sig, I.State(t - timedelta(hours=2)), pol, exempt=True).action == "exempt"


def test_7_and_8_usage_reports(client, admin, people, fleet):
    pid = client.post("/api/projects", headers=people["f"], json={"name": "Vision lab", "description": ""}).json()["id"]
    assert client.post(f"/api/projects/{pid}/members", headers=people["f"], json={"email": "stu.a@dsu.test", "access": "editor"}).status_code in (200, 201)
    s = req(client, people["a"], fleet, allocation_type="exclusive", project_id=pid).json()
    with SessionLocal() as db:  # pretend it ran for two hours
        x = db.get(GpuSession, s["id"])
        x.started_at = now() - timedelta(hours=2)
        db.commit()
    stop(client, people["a"], s["id"])
    rep = client.get(f"/api/usage/project/{pid}", headers=people["f"]).json()
    assert rep["totals"]["sessions"] == 1 and 1.9 < rep["totals"]["gpu_hours"] < 2.1
    assert rep["groups"][0]["key"] == "stu.a@dsu.test" and 1.9 < rep["totals"]["credits"] < 2.1
    assert client.get(f"/api/usage/project/{pid}", headers=people["b"]).status_code == 403
    month = now().strftime("%Y-%m")
    for g in ("user", "project", "department"):
        r = client.get("/api/usage/admin", headers=admin, params={"month": month, "group_by": g}).json()
        assert r["totals"]["sessions"] >= 1 and r["groups"]
    assert client.get("/api/usage/admin", headers=admin, params={"format": "csv"}).text.startswith("session,user")
    x = client.get("/api/usage/admin", headers=admin, params={"format": "xlsx"})
    assert x.status_code == 200 and x.content[:2] == b"PK"
    assert client.get("/api/usage/admin", headers=people["f"]).status_code == 403


def test_mig_profile_metering_uses_weights(client, people, fleet):
    s = req(client, people["b"], fleet, mig_profile="1g.23gb").json()
    with SessionLocal() as db:
        x = db.get(GpuSession, s["id"])
        x.started_at = now() - timedelta(hours=7)
        db.commit()
    stop(client, people["b"], s["id"])
    with SessionLocal() as db:
        rec = db.scalar(select(UsageRecord).where(UsageRecord.session_code == s["code"]))
        assert abs(rec.gpu_hours - 7) < 0.05 and abs(rec.weighted_units - 1.0) < 0.02 and abs(rec.credits - 1.0) < 0.02


def test_9_offline_and_drained_machines_are_skipped(client, admin, people, fleet):
    with SessionLocal() as db:
        m2 = db.scalar(select(DgxMachine).where(DgxMachine.hostname == "dgx-sim-02"))
        m2.last_heartbeat = now() - timedelta(minutes=10)
        db.commit()
        from app.orch.discovery import mark_offline
        assert "dgx-sim-02" in mark_offline(db, 60)
        snap = scheduler.snapshot(db)
        plans = scheduler.plan(snap, scheduler.Request("multi", 6))
        assert plans and all(p.hostname == "dgx-sim-01" for p in plans)
        assert scheduler.plan(snap, scheduler.Request("multi", 7)) == []
        tick(db)  # heartbeat returns
        m1 = db.scalar(select(DgxMachine).where(DgxMachine.hostname == "dgx-sim-01"))
    assert client.post(f"/api/admin/machines/{m1.id}", headers=admin, params={"schedulable": False}).json()["status"] == "draining"
    with SessionLocal() as db:
        assert all(p.hostname == "dgx-sim-02" for p in scheduler.plan(scheduler.snapshot(db), scheduler.Request("exclusive")))
    client.post(f"/api/admin/machines/{m1.id}", headers=admin, params={"schedulable": True})


def test_10_other_users_notebook_is_denied(client, people, fleet):
    s = req(client, people["a"], fleet).json()
    tok_a = people["a"]["Authorization"][7:]
    tok_b = people["b"]["Authorization"][7:]
    client.cookies.clear()
    uri = {"X-Original-URI": f"/session/{s['code']}/lab"}
    r = client.get("/api/sessions/proxy-auth", headers={**uri, "Cookie": f"aif_token={tok_b}"})
    assert r.status_code == 403
    assert client.get("/api/sessions/proxy-auth", headers=uri).status_code == 401
    r = client.get("/api/sessions/proxy-auth", headers={**uri, "Cookie": f"aif_token={tok_a}"})
    assert r.status_code == 200 and r.headers["X-AIF-Upstream"] and r.headers["X-AIF-Token"]
    assert client.get(f"/session/{s['code']}/lab", headers={"Cookie": f"aif_token={tok_b}"}).status_code == 403
    assert "Simulation mode" in client.get(f"/session/{s['code']}/lab", headers={"Cookie": f"aif_token={tok_a}"}).text
    assert client.post("/api/instances/stop", headers=people["b"], json={"session_id": s["id"]}).status_code == 403
    stop(client, people["a"], s["id"])


def test_quota_and_policy_limits(client, admin, people, fleet):
    assert req(client, people["a"], fleet, allocation_type="multi", gpu_count=2).status_code == 403   # students: 1 GPU
    assert req(client, people["a"], fleet, duration_hours=100).status_code == 403
    s = req(client, people["a"], fleet).json()
    assert req(client, people["a"], fleet).status_code == 409                                         # one active session
    stop(client, people["a"], s["id"])
    # faculty: distributed across nodes is off by default, and no node has 12 whole GPUs
    f = req(client, people["f"], fleet, allocation_type="distributed", gpu_count=4).json()
    assert f["status"] == "running" and len(f["devices"]) == 4 and len({d["gpu_index"] for d in f["devices"]}) == 4
    stop(client, people["f"], f["id"])
    uid = client.get("/api/auth/me", headers=people["a"]).json()["id"]
    assert client.post("/api/admin/quotas", headers=people["b"], json={"user_id": uid, "max_gpus_per_session": 4}).status_code == 403
    assert client.post("/api/admin/quotas", headers=people["f"], json={"user_id": uid, "max_gpus_per_session": 2,
                                                                       "allowed_allocations": ["mig", "exclusive", "multi"]}).status_code == 200
    assert client.post("/api/admin/quotas", headers=people["f"], json={"user_id": uid, "max_gpus_per_session": 8}).status_code == 403
    assert client.post("/api/admin/idle-policy", headers=people["a"], json={"timeout_min": 1}).status_code == 403
    r = client.post("/api/admin/idle-policy", headers=admin, json={"timeout_min": 45, "bogus": 1}).json()
    assert r["timeout_min"] == 45 and "bogus" not in r
    client.post("/api/admin/idle-policy", headers=admin, json={"timeout_min": 30})
    assert client.post("/api/admin/scheduling-policy", headers=admin, json={"queue_order": "nonsense"}).status_code == 422


def test_mig_reconfigure_is_admin_controlled(client, admin, people, fleet):
    s = req(client, people["a"], fleet, mig_profile="1g.23gb").json()
    with SessionLocal() as db:
        gid = db.scalar(select(GpuAllocation.gpu_device_id).where(GpuAllocation.session_id == s["id"]))
        free = db.scalar(select(GpuDevice).join(DgxMachine).where(DgxMachine.hostname == "dgx-sim-02", GpuDevice.index == 7))
        free_id = free.id
    r = client.post("/api/admin/mig/configure", headers=admin, json={"gpu_device_id": gid, "action": "layout", "layout": ["7g.180gb"]})
    assert r.status_code == 409   # instances are allocated
    assert client.post("/api/admin/mig/configure", headers=people["a"], json={"gpu_device_id": free_id, "action": "enable"}).status_code == 403
    bad = client.post("/api/admin/mig/configure", headers=admin, json={"gpu_device_id": free_id, "action": "layout", "layout": ["4g.90gb", "4g.90gb"]})
    assert bad.status_code == 422
    ok = client.post("/api/admin/mig/configure", headers=admin, json={"gpu_device_id": free_id, "action": "layout", "layout": ["3g.90gb", "4g.90gb"]})
    assert ok.status_code == 202
    with SessionLocal() as db:
        assert db.get(GpuDevice, free_id).status == "reconfiguring"
        snap = scheduler.snapshot(db)
        assert not any(it.gpu_device_id == free_id for p in scheduler.plan(snap, scheduler.Request("exclusive")) for it in p.items)
        tick(db)
        g = db.get(GpuDevice, free_id)
        assert g.status == "available" and g.mig_enabled
        assert sorted(i.profile for i in db.scalars(select(MigInstance).where(MigInstance.gpu_device_id == free_id, MigInstance.present.is_(True)))) == ["3g.90gb", "4g.90gb"]
    big = req(client, people["b"], fleet, mig_profile="4g.90gb").json()
    assert big["status"] == "running" and big["devices"][0]["mig_profile"] == "4g.90gb"
    stop(client, people["b"], big["id"])
    stop(client, people["a"], s["id"])


def test_queue_waits_then_allocates(client, admin, people, fleet):
    """When nothing fits the request waits, and the scheduler service allocates it once a device frees."""
    hold = []
    with SessionLocal() as db:
        n = len([i for i in db.scalars(select(MigInstance).where(MigInstance.present.is_(True), MigInstance.profile == "3g.90gb"))])
    for k in range(n):
        hold.append(req(client, admin, fleet, mig_profile="3g.90gb").json())
    client.post("/api/admin/quotas", headers=admin, json={"user_id": client.get("/api/auth/me", headers=admin).json()["id"], "max_active_sessions": 16})
    w = req(client, people["b"], fleet, mig_profile="3g.90gb").json()
    assert w["status"] == "pending" and "Waiting" in w["message"]
    stop(client, admin, hold[0]["id"])
    with SessionLocal() as db:
        scheduler.process_queue(db, SS.on_allocated)
    assert client.get(f"/api/gpu/session/{w['id']}", headers=people["b"]).json()["status"] == "running"
    for h in hold[1:]:
        stop(client, admin, h["id"])
    stop(client, people["b"], w["id"])


def test_monitoring_and_metrics(client, admin, people, fleet):
    snap = client.get("/api/monitoring/gpus", headers=admin).json()
    assert snap["overview"]["gpus"] == 16 and snap["overview"]["simulated"]
    assert client.get("/api/monitoring/gpus", headers=people["a"]).status_code == 403
    assert "aif_gpus 16" in client.get("/metrics").text
    assert any(m["hostname"] == "dgx-sim-01" for m in client.get("/api/monitoring/dgx", headers=admin).json())
    with client.websocket_connect(f"/api/ws/monitoring?token={admin['Authorization'][7:]}") as ws:
        assert ws.receive_json()["overview"]["gpus"] == 16
