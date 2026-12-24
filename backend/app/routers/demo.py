"""Pipeline demo: one request sets up a sample dataset and starts training; the web page then drives the
real pipeline (ONNX export, TensorRT where a GPU exists, deployment, inference) step by step."""
import importlib.util
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..services import datasets as ds
from ..config import settings
from ..db import get_db
from ..deps import current_user, require
from ..models import Dataset, Project, ProjectMember, TaskType, User
from ..schemas import TrainIn
from . import training
from .datasets import _new_version, ds_root

router = APIRouter(prefix="/api/demo", tags=["demo"])

IRIS_ROWS = [
    {"sepal length (cm)": 5.1, "sepal width (cm)": 3.5, "petal length (cm)": 1.4, "petal width (cm)": 0.2},
    {"sepal length (cm)": 6.0, "sepal width (cm)": 2.7, "petal length (cm)": 4.2, "petal width (cm)": 1.3},
    {"sepal length (cm)": 6.7, "sepal width (cm)": 3.1, "petal length (cm)": 5.8, "petal width (cm)": 2.2},
]
SAMPLES = {
    "iris": {"file": "iris.csv", "title": "Iris flowers", "task": "tabular_classification", "target": "species",
             "about": "150 flowers, 4 measurements in cm. Predict the species: setosa, versicolor or virginica.",
             "architectures": [["random_forest", "Random forest (scikit-learn)"], ["logistic_regression", "Logistic regression (scikit-learn)"],
                               ["mlp", "Neural network MLP (PyTorch, needs PyTorch on the worker)"]],
             "examples": {"rows": IRIS_ROWS}, "example_labels": ["setosa", "versicolor", "virginica"]},
    "students": {"file": "student_performance.csv", "title": "Student results", "task": "tabular_classification", "target": "result",
                 "about": "Study hours, attendance, previous score and department. Predict pass or fail.",
                 "architectures": [["gradient_boosting", "Gradient boosting (scikit-learn)"], ["random_forest", "Random forest (scikit-learn)"]],
                 "examples": {"rows": [
                     {"study_hours": 9, "attendance_pct": 92, "previous_score": 81, "department": "CSE"},
                     {"study_hours": 2, "attendance_pct": 48, "previous_score": 39, "department": "ME"}]},
                 "drop": ["final_score"]},
    "feedback": {"file": "course_feedback_sentiment.csv", "title": "Course feedback sentiment", "task": "text_classification",
                 "target": "label", "about": "Short feedback comments labelled positive, negative or neutral.",
                 "architectures": [["tfidf_logreg", "TF-IDF + logistic regression (scikit-learn)"]],
                 "examples": {"texts": ["The lab sessions were excellent and the instructor explained everything clearly.",
                                        "The lectures were confusing and far too fast.", "The course covered the syllabus."]}},
}


def _torch() -> bool:
    return importlib.util.find_spec("torch") is not None


@router.get("/samples")
def samples(user: User = Depends(current_user)):
    out = []
    for key, s in SAMPLES.items():
        if not (Path(settings.samples_dir) / s["file"]).is_file():
            continue
        archs = [a for a in s["architectures"] if a[0] != "mlp" or _torch()]
        out.append({"key": key, "title": s["title"], "about": s["about"], "task": s["task"], "target": s["target"],
                    "architectures": archs, "examples": s["examples"]})
    return out


class StartIn(BaseModel):
    sample: str
    architecture: str | None = None


@router.post("/start", status_code=201)
def start(body: StartIn, request: Request, user: User = Depends(require("training.run")), db: Session = Depends(get_db)):
    s = SAMPLES.get(body.sample)
    src = Path(settings.samples_dir) / s["file"] if s else None
    if not s or not src.is_file():
        raise HTTPException(404, "Unknown sample dataset.")
    arch = body.architecture or s["architectures"][0][0]
    if arch not in [a[0] for a in s["architectures"]]:
        raise HTTPException(400, "That model type is not offered for this sample.")
    name = "Pipeline demo"
    p = db.scalar(select(Project).where(Project.owner_id == user.id, Project.name == name))
    if not p:
        p = Project(name=name, description="Created by the Pipeline demo page.", owner_id=user.id)
        db.add(p)
        db.flush()
        db.add(ProjectMember(project_id=p.id, user_id=user.id, access="owner"))
    d = Dataset(project_id=p.id, name=s["title"], task=TaskType(s["task"]), kind="pending", created_by=user.id)
    db.add(d)
    db.flush()
    tmp = Path(settings.storage_dir) / "tmp" / f"demo_{uuid.uuid4().hex}_{s['file']}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    if s.get("drop"):  # e.g. the final score would give the pass/fail answer away
        import pandas as pd
        pd.read_csv(src).drop(columns=s["drop"], errors="ignore").to_csv(tmp, index=False)
    else:
        shutil.copyfile(src, tmp)
    try:
        kind, path = ds.ingest(tmp, ds_root(d.id) / "incoming")
        d.kind = kind
        v = _new_version(db, d, user, kind, path, ds_root(d.id) / "incoming", f"Sample {s['file']}", None, s["target"])
    finally:
        tmp.unlink(missing_ok=True)
    hp = {"epochs": 40, "batch_size": 16} if arch == "mlp" else {}
    job = training.start(TrainIn(project_id=p.id, dataset_version_id=v.id, name=f"demo-{body.sample}-{arch}",
                                 architecture=arch, target_column=s["target"], **hp), request, user, db)
    return {"project_id": p.id, "dataset_id": d.id, "dataset_version_id": v.id, "job_id": job.id, "architecture": arch}
