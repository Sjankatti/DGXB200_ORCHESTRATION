"""Model pipeline: ONNX export + validation, TensorRT gating, Triton deployment and inference (with a stand-in Triton)."""
import importlib.util
import json

import httpx
import numpy as np
import pytest

from conftest import SAMPLES, auth
from test_datasets import project, upload

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None


def trained(client, h, file, task, target, arch, **hp):
    from app.worker import run_job
    pid = project(client, h)
    vid = upload(client, h, pid, SAMPLES / file, task, target).json()["versions"][0]["id"]
    body = {"project_id": pid, "dataset_version_id": vid, "name": f"{arch}-model", "architecture": arch, **hp}
    if target:
        body["target_column"] = target
    j = client.post("/api/training/start", headers=h, json=body).json()
    run_job(j["id"])
    models = client.get(f"/api/models?project_id={pid}", headers=h).json()
    return models[0]["versions"][0]["id"]


def export(client, h, mvid):
    from app.worker import run_pipeline
    e = client.post(f"/api/models/versions/{mvid}/onnx", headers=h, json={}).json()
    run_pipeline("onnx", e["id"])
    p = client.get(f"/api/models/versions/{mvid}/pipeline", headers=h).json()
    return next(x for x in p["exports"] if x["id"] == e["id"])


class FakeTriton:
    """Answers the Triton v2 HTTP API by running the repository's model.onnx with ONNX Runtime."""

    def __init__(self, repo):
        self.repo, self.loaded = repo, set()

    def __call__(self, req: httpx.Request):
        import onnxruntime as ort
        p = req.url.path
        if p == "/v2/health/ready":
            return httpx.Response(200)
        if p == "/v2":
            return httpx.Response(200, json={"name": "triton", "version": "fake"})
        if p.endswith("/load"):
            name = p.split("/")[-2]
            assert (self.repo / name / "config.pbtxt").exists() and (self.repo / name / "1" / "model.onnx").exists()
            self.loaded.add(name)
            return httpx.Response(200)
        if p.endswith("/unload"):
            self.loaded.discard(p.split("/")[-2])
            return httpx.Response(200)
        if p.endswith("/infer"):
            name = p.split("/")[-2]
            body = json.loads(req.content)
            i = body["inputs"][0]
            x = np.array(i["data"], dtype=object if i["datatype"] == "BYTES" else np.float32).reshape(i["shape"])
            s = ort.InferenceSession(str(self.repo / name / "1" / "model.onnx"), providers=["CPUExecutionProvider"])
            outs = s.run(None, {i["name"]: x})
            return httpx.Response(200, json={"outputs": [{"name": o.name, "shape": list(v.shape), "data": np.asarray(v).reshape(-1).tolist()}
                                                         for o, v in zip(s.get_outputs(), outs)]})
        return httpx.Response(404)


@pytest.fixture
def fake_triton(monkeypatch, tmp_path):
    from app.config import settings
    from app.pipeline import triton
    fake = FakeTriton(tmp_path)
    monkeypatch.setattr(settings, "triton_url", "http://triton.test:8000")
    monkeypatch.setattr(settings, "triton_repo", str(tmp_path))
    monkeypatch.setattr(triton, "_client", lambda: httpx.Client(base_url="http://triton.test:8000", transport=httpx.MockTransport(fake)))
    return fake


def test_sklearn_onnx_export_is_validated_and_trt_refused(client):
    h = auth(client, "pipe1@test.local")
    mvid = trained(client, h, "iris.csv", "tabular_classification", "species", "random_forest")
    e = export(client, h, mvid)
    assert e["status"] == "succeeded", e["log"]
    assert e["valid"] and e["max_abs_diff"] < 1e-4 and e["label_agreement"] == 1.0
    assert e["graph"]["inputs"][0]["dims"] == [-1, 4] and {o["name"] for o in e["graph"]["outputs"]} == {"label", "probabilities"}
    assert client.get(f"/api/onnx/{e['id']}/download", headers=h).status_code == 200
    r = client.post(f"/api/onnx/{e['id']}/tensorrt", headers=h, json={"precision": "fp16"})
    assert r.status_code == 400 and "ai.onnx.ml" in r.json()["detail"]


def test_deploy_needs_triton_and_infer_through_triton(client, monkeypatch, fake_triton):
    h = auth(client, "pipe2@test.local")
    mvid = trained(client, h, "iris.csv", "tabular_classification", "species", "logistic_regression")
    e = export(client, h, mvid)
    from app.config import settings
    with monkeypatch.context() as m:
        m.setattr(settings, "triton_url", "")
        r = client.post("/api/deployments", headers=h, json={"onnx_export_id": e["id"]})
        assert r.status_code == 409 and "Triton" in r.json()["detail"]
    d = client.post("/api/deployments", headers=h, json={"onnx_export_id": e["id"]}).json()
    assert d["status"] == "ready" and d["backend"] == "onnxruntime" and d["triton_name"] in fake_triton.loaded
    cfg = (fake_triton.repo / d["triton_name"] / "config.pbtxt").read_text()
    assert 'platform: "onnxruntime_onnx"' in cfg and "KIND_CPU" in cfg and "dims: [ -1, 4 ]" in cfg
    row = {"sepal length (cm)": 6.3, "sepal width (cm)": 3.3, "petal length (cm)": 6.0, "petal width (cm)": 2.5}
    import pandas as pd
    cols = pd.read_csv(SAMPLES / "iris.csv").columns.tolist()
    row = dict(zip([c for c in cols if c != "species"], [6.3, 3.3, 6.0, 2.5]))
    r = client.post(f"/api/deployments/{d['id']}/infer", headers=h, json={"rows": [row]}).json()
    assert r["predictions"][0]["label"] == "virginica" and r["predictions"][0]["score"] > 0.5
    other = auth(client, "pipe2b@test.local")
    assert client.post(f"/api/deployments/{d['id']}/infer", headers=other, json={"rows": [row]}).status_code == 403
    assert client.delete(f"/api/deployments/{d['id']}", headers=h).json()["status"] == "stopped"


def test_text_tfidf_onnx_and_triton(client, fake_triton):
    h = auth(client, "pipe3@test.local")
    mvid = trained(client, h, "course_feedback_sentiment.csv", "text_classification", "label", "tfidf_logreg")
    e = export(client, h, mvid)
    assert e["valid"], e["log"]
    assert e["graph"]["inputs"][0]["data_type"] == "TYPE_STRING"
    d = client.post("/api/deployments", headers=h, json={"onnx_export_id": e["id"]}).json()
    r = client.post(f"/api/deployments/{d['id']}/infer", headers=h, json={"texts": ["The workshop was excellent and useful."]}).json()
    assert r["predictions"][0]["label"] in ("positive", "negative", "neutral")


def test_tensorrt_without_gpu_fails_with_reason(client):
    pytest.importorskip("torch")
    h = auth(client, "pipe4@test.local")
    mvid = trained(client, h, "iris.csv", "tabular_classification", "species", "mlp", epochs=2, batch_size=16)
    e = export(client, h, mvid)
    assert e["valid"], e["log"]
    g = client.post(f"/api/onnx/{e['id']}/tensorrt", headers=h, json={"precision": "fp16"}).json()
    from app.worker import Scheduler
    s = Scheduler()
    s.gpus = lambda: []
    s.tick()
    p = client.get(f"/api/models/versions/{mvid}/pipeline", headers=h).json()
    eng = next(x for x in p["engines"] if x["id"] == g["id"])
    assert eng["status"] == "failed" and "NVIDIA GPU" in eng["log"]


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_image_cnn_onnx_and_triton_image_upload(client, fake_triton):
    import io
    import zipfile
    h = auth(client, "pipe5@test.local")
    mvid = trained(client, h, "shapes_images.zip", "image_classification", None, "simple_cnn", epochs=1, batch_size=16, image_size=32)
    e = export(client, h, mvid)
    assert e["valid"], e["log"]
    assert e["graph"]["inputs"][0]["dims"] == [-1, 3, 32, 32]
    d = client.post("/api/deployments", headers=h, json={"onnx_export_id": e["id"]}).json()
    assert "KIND_GPU" in (fake_triton.repo / d["triton_name"] / "config.pbtxt").read_text()
    with zipfile.ZipFile(SAMPLES / "shapes_images.zip") as z:
        name = next(n for n in z.namelist() if n.lower().endswith((".png", ".jpg")))
        img = z.read(name)
    r = client.post(f"/api/deployments/{d['id']}/infer-image", headers=h, files={"file": ("x.png", io.BytesIO(img))}).json()
    assert r["predictions"][0]["label"] and abs(sum(r["predictions"][0]["scores"].values()) - 1) < 0.01


def test_capabilities_and_llm_status(client):
    h = auth(client, "pipe6@test.local")
    c = client.get("/api/pipeline/capabilities", headers=h).json()
    assert c["onnx"] is True and c["triton"]["configured"] is False
    s = client.get("/api/llm/status", headers=h).json()
    assert s["server"]["configured"] is False and len(s["browser_models"]) >= 2
    assert client.post("/api/llm/chat", headers=h, json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 409


def test_demo_runs_whole_pipeline_with_real_local_inference(client):
    from app.worker import run_job, run_pipeline
    h = auth(client, "demo1@test.local")
    samples = {s["key"]: s for s in client.get("/api/demo/samples", headers=h).json()}
    assert {"iris", "students", "feedback"} <= set(samples)
    for key, expect in (("iris", ["setosa", "versicolor", "virginica"]), ("students", None), ("feedback", None)):
        r = client.post("/api/demo/start", headers=h, json={"sample": key}).json()
        run_job(r["job_id"])
        job = client.get(f"/api/training/{r['job_id']}", headers=h).json()
        assert job["status"] == "succeeded", job["message"]
        mv = next(v["id"] for m in client.get(f"/api/models?project_id={r['project_id']}", headers=h).json()
                  for v in m["versions"] if m["name"] == job["name"])
        e = client.post(f"/api/models/versions/{mv}/onnx", headers=h, json={}).json()
        run_pipeline("onnx", e["id"])
        d = client.post("/api/deployments", headers=h, json={"onnx_export_id": e["id"], "target": "local"})
        assert d.status_code == 201, d.text
        d = d.json()
        assert d["backend"] == "onnxruntime_local" and d["status"] == "ready"
        res = client.post(f"/api/deployments/{d['id']}/infer", headers=h, json=samples[key]["examples"]).json()
        labels = [p["label"] for p in res["predictions"]]
        if expect:
            assert labels == expect
        assert all(0 <= p["score"] <= 1 for p in res["predictions"])
        b = client.post(f"/api/deployments/{d['id']}/benchmark", headers=h, json={"requests": 10, "batch": 4}).json()
        assert b["p95_ms"] >= b["p50_ms"] > 0 and b["items_per_s"] > 0
    # the second run reuses the same demo project
    assert len([p for p in client.get("/api/projects", headers=h).json() if p["name"] == "Pipeline demo"]) == 1
    assert client.post("/api/demo/start", headers=h, json={"sample": "nope"}).status_code == 404
