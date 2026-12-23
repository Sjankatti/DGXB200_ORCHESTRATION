import importlib.util
import os
import time
from pathlib import Path

import pytest

from conftest import SAMPLES, auth
from test_datasets import project, upload

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None


def start(client, h, pid, vid, arch, **kw):
    body = {"project_id": pid, "dataset_version_id": vid, "name": kw.pop("name", arch), "architecture": arch, **kw}
    return client.post("/api/training/start", headers=h, json=body)


def run_inline(job_id):
    from app.worker import run_job
    run_job(job_id)


def setup_ds(client, h, file, task, target=None):
    pid = project(client, h)
    d = upload(client, h, pid, SAMPLES / file, task, target).json()
    return pid, d["versions"][0]["id"], d


def test_architecture_catalogue(client):
    h = auth(client, "cat@test.local")
    r = client.get("/api/training/architectures?task=image_classification", headers=h).json()
    ids = {o["id"] for o in r["options"]}
    assert {"simple_cnn", "resnet18", "efficientnet_b0", "vit_b_16", "custom:tiny_resnet"} <= ids
    assert client.get("/api/training/architectures?task=object_detection", headers=h).json()["later"]


def test_start_validation(client):
    h = auth(client, "val@test.local")
    pid, vid, _ = setup_ds(client, h, "iris.csv", "tabular_classification")
    assert start(client, h, pid, vid, "resnet18").status_code == 400            # wrong task
    assert start(client, h, pid, vid, "random_forest").status_code == 400       # no target
    assert start(client, h, pid, vid, "random_forest", target_column="species", gpu_index=0).status_code == 400  # no GPU here
    other = auth(client, "val2@test.local")
    assert start(client, other, pid, vid, "random_forest", target_column="species").status_code == 403


def test_sklearn_classification_end_to_end(client):
    h = auth(client, "rf@test.local")
    pid, vid, _ = setup_ds(client, h, "iris.csv", "tabular_classification", "species")
    j = start(client, h, pid, vid, "random_forest", name="iris-rf").json()
    run_inline(j["id"])
    d = client.get(f"/api/training/{j['id']}", headers=h).json()
    assert d["status"] == "succeeded", d["message"]
    m = d["final_metrics"]
    assert m["accuracy"] > 0.85 and len(m["confusion_matrix"]) == 3 and m["classes"] == ["setosa", "versicolor", "virginica"]
    models = client.get(f"/api/models?project_id={pid}", headers=h).json()
    assert models[0]["name"] == "iris-rf" and models[0]["versions"][0]["format"] == "sklearn"
    dl = client.get(f"/api/models/versions/{models[0]['versions'][0]['id']}/download", headers=h)
    assert dl.status_code == 200 and len(dl.content) > 1000


def test_sklearn_regression(client):
    h = auth(client, "reg@test.local")
    pid, vid, d = setup_ds(client, h, "student_performance.csv", "tabular_regression")
    j = start(client, h, pid, vid, "gradient_boosting", target_column="final_score").json()
    run_inline(j["id"])
    m = client.get(f"/api/training/{j['id']}", headers=h).json()
    assert m["status"] == "succeeded", m["message"]
    assert m["final_metrics"]["r2"] > 0.6 and m["final_metrics"]["mae"] < 10


def test_text_tfidf(client):
    h = auth(client, "txt@test.local")
    pid, vid, _ = setup_ds(client, h, "course_feedback_sentiment.csv", "text_classification", "label")
    j = start(client, h, pid, vid, "tfidf_logreg").json()
    run_inline(j["id"])
    m = client.get(f"/api/training/{j['id']}", headers=h).json()
    assert m["status"] == "succeeded" and m["final_metrics"]["accuracy"] > 0.95


def test_cancel_queued_and_dashboard(client, admin):
    h = auth(client, "cx@test.local")
    pid, vid, _ = setup_ds(client, h, "iris.csv", "tabular_classification", "species")
    j = start(client, h, pid, vid, "logistic_regression").json()
    r = client.post(f"/api/training/{j['id']}/cancel", headers=h).json()
    assert r["status"] == "cancelled"
    dash = client.get("/api/dashboard", headers=admin).json()
    assert dash["cards"]["total_users"] >= 5 and dash["cards"]["trained_models"] >= 2
    assert len(dash["training_jobs"]) == 14 and dash["gpu_mode"] in ("gpu", "cpu")
    assert "gpus" in client.get("/api/gpu/status", headers=h).json()


def test_scheduler_runs_job_in_subprocess(client):
    """The real worker path: scheduler launches `python -m app.worker run <id>` and reaps it."""
    from app.worker import Scheduler
    h = auth(client, "sched@test.local")
    pid, vid, _ = setup_ds(client, h, "iris.csv", "tabular_classification", "species")
    j = start(client, h, pid, vid, "logistic_regression").json()
    s = Scheduler()
    cwd = os.getcwd()
    os.chdir(Path(__file__).resolve().parents[1])
    try:
        s.tick()
        deadline = time.time() + 120
        while s.running and time.time() < deadline:
            time.sleep(0.5)
            s.tick()
    finally:
        os.chdir(cwd)
    d = client.get(f"/api/training/{j['id']}", headers=h).json()
    log = client.get(f"/api/training/{j['id']}/log", headers=h).text
    assert d["status"] == "succeeded", d["message"] + "\n" + log[-1500:]


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_torch_mlp_tabular(client):
    h = auth(client, "mlp@test.local")
    pid, vid, _ = setup_ds(client, h, "iris.csv", "tabular_classification", "species")
    j = start(client, h, pid, vid, "mlp", epochs=40, batch_size=16, learning_rate=0.01, early_stopping_patience=0).json()
    run_inline(j["id"])
    d = client.get(f"/api/training/{j['id']}", headers=h).json()
    assert d["status"] == "succeeded", d["message"]
    assert d["final_metrics"]["accuracy"] > 0.85 and len(d["metrics"]) == 40 and d["metrics"][-1]["train_loss"] < d["metrics"][0]["train_loss"]


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
@pytest.mark.parametrize("arch", ["simple_cnn", "custom:tiny_resnet"])
def test_torch_image_cnn(client, arch):
    h = auth(client, f"cnn{arch[-3:]}@test.local")
    pid, vid, _ = setup_ds(client, h, "shapes_images.zip", "image_classification")
    j = start(client, h, pid, vid, arch, epochs=8, batch_size=32, image_size=64, learning_rate=0.003,
              early_stopping_patience=0).json()
    os.environ["AIF_TEST_WORKERS"] = "0"
    from app.ml import trainers  # noqa
    run_inline(j["id"])
    d = client.get(f"/api/training/{j['id']}", headers=h).json()
    assert d["status"] == "succeeded", d["message"]
    assert d["final_metrics"]["accuracy"] > 0.5 and d["checkpoint_path"].endswith("best.pt")


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
@pytest.mark.parametrize("arch", ["lstm", "transformer"])
def test_torch_text(client, arch):
    h = auth(client, f"t{arch}@test.local")
    pid, vid, _ = setup_ds(client, h, "course_feedback_sentiment.csv", "text_classification", "label")
    j = start(client, h, pid, vid, arch, epochs=6, batch_size=32, learning_rate=0.003, early_stopping_patience=0).json()
    run_inline(j["id"])
    d = client.get(f"/api/training/{j['id']}", headers=h).json()
    assert d["status"] == "succeeded", d["message"]
    assert d["final_metrics"]["accuracy"] > 0.9
