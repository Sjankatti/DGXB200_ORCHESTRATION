"""Model pipeline API: ONNX export, TensorRT engines, Triton deployments and inference."""
import time

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..audit import audit
from ..db import get_db
from ..deps import current_user, project_access, require
from ..models import (Deployment, InferenceLog, JobStatus, ModelVersion, OnnxExport, OrchSetting, RegisteredModel, TensorRTEngine,
                      User)
from ..pipeline import common, triton

router = APIRouter(prefix="/api", tags=["pipeline"])


def _version(db, user, vid: int, write=False):
    v = db.get(ModelVersion, vid)
    if not v:
        raise HTTPException(404, "Model version not found.")
    m = db.get(RegisteredModel, v.model_id)
    project_access(db, user, m.project_id, write=write)
    return v, m


def _exp_out(e: OnnxExport):
    return {"id": e.id, "status": e.status.value, "opset": e.opset, "valid": e.valid, "max_abs_diff": e.max_abs_diff,
            "label_agreement": e.label_agreement, "ort_ms": e.ort_ms, "size_bytes": e.size_bytes, "graph": e.graph,
            "log": e.log, "created_at": e.created_at, "finished_at": e.finished_at}


def _eng_out(e: TensorRTEngine):
    return {"id": e.id, "onnx_export_id": e.onnx_export_id, "status": e.status.value, "precision": e.precision,
            "max_batch": e.max_batch, "gpu_index": e.gpu_index, "gpu_name": e.gpu_name, "trt_version": e.trt_version,
            "profile": e.profile, "benchmark": e.benchmark, "log": e.log, "created_at": e.created_at, "finished_at": e.finished_at}


def _dep_out(d: Deployment):
    return {"id": d.id, "triton_name": d.triton_name, "backend": d.backend, "status": d.status, "config": d.config,
            "message": d.message, "model_version_id": d.model_version_id, "onnx_export_id": d.onnx_export_id,
            "engine_id": d.engine_id, "created_at": d.created_at,
            "endpoint": f"/v2/models/{d.triton_name}/infer"}


@router.get("/pipeline/capabilities")
def capabilities(user: User = Depends(current_user), db: Session = Depends(get_db)):
    from ..config import settings
    caps = (db.get(OrchSetting, "worker_caps").value if db.get(OrchSetting, "worker_caps") else
            {"tensorrt": False, "reason": "The training worker has not reported yet."})
    return {"onnx": True, "tensorrt": caps, "triton": triton.server_status(),
            "llm_server": {"configured": bool(settings.llm_url)}, "simulate": settings.simulate}


@router.get("/models/versions/{vid}/pipeline")
def pipeline(vid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    v, m = _version(db, user, vid)
    exps = db.scalars(select(OnnxExport).where(OnnxExport.model_version_id == v.id).order_by(OnnxExport.id.desc())).all()
    engs = db.scalars(select(TensorRTEngine).where(TensorRTEngine.onnx_export_id.in_([e.id for e in exps] or [0]))
                      .order_by(TensorRTEngine.id.desc())).all()
    deps = db.scalars(select(Deployment).where(Deployment.model_version_id == v.id).order_by(Deployment.id.desc())).all()
    return {"model": {"id": m.id, "name": m.name, "task": m.task.value, "architecture": m.architecture, "project_id": m.project_id},
            "version": {"id": v.id, "version": v.version, "format": v.framework_format, "metrics": v.metrics, "io": v.io_spec,
                        "size_bytes": v.size_bytes, "job_id": v.training_job_id, "created_at": v.created_at},
            "exports": [_exp_out(e) for e in exps], "engines": [_eng_out(e) for e in engs],
            "deployments": [_dep_out(d) for d in deps]}


class OnnxIn(BaseModel):
    opset: int = Field(17, ge=13, le=21)


@router.post("/models/versions/{vid}/onnx", status_code=201)
def start_onnx(vid: int, body: OnnxIn, request: Request, user: User = Depends(require("training.run")),
               db: Session = Depends(get_db)):
    v, m = _version(db, user, vid, write=True)
    if v.framework_format == "pytorch":
        arch = m.architecture
        if arch in common.ONNX_NOT_SUPPORTED:
            raise HTTPException(400, common.ONNX_NOT_SUPPORTED[arch])
    e = OnnxExport(model_version_id=v.id, opset=body.opset, user_id=user.id, dynamic_batch=True)
    db.add(e)
    db.commit()
    audit(db, request, user.id, "onnx.export", "onnx_export", e.id, model_version=v.id)
    return _exp_out(e)


class TrtIn(BaseModel):
    precision: str = Field("fp16", pattern="^(fp32|tf32|fp16|bf16)$")
    max_batch: int = Field(64, ge=1, le=1024)
    gpu_index: int | None = None


@router.post("/onnx/{eid}/tensorrt", status_code=201)
def start_trt(eid: int, body: TrtIn, request: Request, user: User = Depends(require("training.run")),
              db: Session = Depends(get_db)):
    e = db.get(OnnxExport, eid)
    if not e:
        raise HTTPException(404, "ONNX export not found.")
    _version(db, user, e.model_version_id, write=True)
    if e.status != JobStatus.succeeded or not e.valid:
        raise HTTPException(400, "Export a valid ONNX model first.")
    from ..pipeline import tensorrt_build
    try:
        tensorrt_build.check_supported(e.path)
    except ValueError as err:
        raise HTTPException(400, str(err))
    g = TensorRTEngine(onnx_export_id=e.id, precision=body.precision, max_batch=body.max_batch, gpu_index=body.gpu_index,
                       user_id=user.id)
    db.add(g)
    db.commit()
    audit(db, request, user.id, "tensorrt.build", "tensorrt_engine", g.id, precision=body.precision)
    return _eng_out(g)


class DeployIn(BaseModel):
    onnx_export_id: int | None = None
    engine_id: int | None = None
    instances: int = Field(1, ge=1, le=8)
    target: str = Field("triton", pattern="^(triton|local)$")  # local = ONNX Runtime inside AI Factory (CPU)


@router.post("/deployments", status_code=201)
def deploy(body: DeployIn, request: Request, user: User = Depends(require("training.run")), db: Session = Depends(get_db)):
    if bool(body.onnx_export_id) == bool(body.engine_id):
        raise HTTPException(400, "Choose either an ONNX export or a TensorRT engine to deploy.")
    if body.engine_id:
        g = db.get(TensorRTEngine, body.engine_id)
        if not g or g.status != JobStatus.succeeded:
            raise HTTPException(400, "That TensorRT engine is not built.")
        e, backend, artifact, gpu = db.get(OnnxExport, g.onnx_export_id), "tensorrt", g.path, True
    else:
        e = db.get(OnnxExport, body.onnx_export_id)
        if not e or e.status != JobStatus.succeeded or not e.valid:
            raise HTTPException(400, "That ONNX export is not valid.")
        backend, artifact = "onnxruntime", e.path
    v, m = _version(db, user, e.model_version_id, write=True)
    if body.target == "local":
        return _deploy_local(db, request, user, v, m, e, body)
    if backend == "onnxruntime":
        gpu = v.framework_format == "pytorch"  # scikit-learn graphs run on CPU in Triton's ONNX Runtime backend
    st = triton.server_status()
    if not st.get("ready"):
        raise HTTPException(409, "Triton Inference Server is not available here: " + st.get("reason", "not ready")
                            + " Deploy from AI Factory on the DGX, where Triton runs on the B200 GPUs.")
    name = triton.model_name(m.name, v.version, backend)
    d = db.scalar(select(Deployment).where(Deployment.triton_name == name))
    if not d:
        d = Deployment(model_version_id=v.id, triton_name=name, backend=backend, created_by=user.id)
        db.add(d)
    d.onnx_export_id, d.engine_id = e.id, (body.engine_id or None)
    d.config = {"instances": body.instances, "kind": "KIND_GPU" if gpu else "KIND_CPU", "graph": e.graph,
                "io": v.io_spec, "framework": v.framework_format}
    try:
        triton.write_repo_entry(name, backend, artifact, e.graph, (v.io_spec or {}).get("kind", ""), gpu, body.instances)
        triton.load(name)
        d.status, d.message = "ready", f"Loaded in Triton {st.get('version') or ''}".strip()
    except Exception as err:
        d.status, d.message = "failed", str(err)[:2000]
    db.commit()
    audit(db, request, user.id, "triton.deploy", "deployment", d.id, backend=backend, status=d.status)
    if d.status == "failed":
        raise HTTPException(502, d.message)
    return _dep_out(d)


def _deploy_local(db, request, user, v, m, e, body):
    from ..config import settings
    if body.engine_id:
        raise HTTPException(400, "TensorRT engines are served by Triton on the GPU; serve the ONNX model here instead.")
    if not settings.local_serving:
        raise HTTPException(403, "Serving inside AI Factory is switched off on this server; deploy to Triton.")
    name = triton.model_name(m.name, v.version, "onnxruntime") + "_local"
    d = db.scalar(select(Deployment).where(Deployment.triton_name == name))
    if not d:
        d = Deployment(model_version_id=v.id, triton_name=name, backend="onnxruntime_local", created_by=user.id)
        db.add(d)
    d.onnx_export_id, d.engine_id = e.id, None
    d.config = {"instances": 1, "kind": "CPU (AI Factory)", "graph": e.graph, "io": v.io_spec, "framework": v.framework_format,
                "path": e.path}
    try:
        from ..pipeline import local_serving
        local_serving.evict(e.path)
        local_serving.infer(e.path, common.sample_inputs(v, None, v.io_spec or {}, v.framework_format, n=2))  # warm up
        d.status, d.message = "ready", "Serving with ONNX Runtime on CPU inside AI Factory (no Triton on this server)."
    except Exception as err:
        d.status, d.message = "failed", f"Could not load the ONNX model: {err}"[:2000]
    db.commit()
    audit(db, request, user.id, "model.serve_local", "deployment", d.id, status=d.status)
    if d.status == "failed":
        raise HTTPException(502, d.message)
    return _dep_out(d)


@router.get("/deployments")
def list_deployments(user: User = Depends(current_user), db: Session = Depends(get_db)):
    out = []
    for d in db.scalars(select(Deployment).order_by(Deployment.id.desc())).all():
        v = db.get(ModelVersion, d.model_version_id)
        m = db.get(RegisteredModel, v.model_id) if v else None
        try:
            if m:
                project_access(db, user, m.project_id)
        except HTTPException:
            continue
        out.append(_dep_out(d) | {"model": m.name if m else "", "version": v.version if v else None})
    return out


@router.delete("/deployments/{did}")
def undeploy(did: int, request: Request, user: User = Depends(require("training.run")), db: Session = Depends(get_db)):
    d = db.get(Deployment, did)
    if not d:
        raise HTTPException(404, "Deployment not found.")
    _version(db, user, d.model_version_id, write=True)
    try:
        if d.backend == "onnxruntime_local":
            from ..pipeline import local_serving
            local_serving.evict((d.config or {}).get("path", ""))
        else:
            triton.unload(d.triton_name)
    except Exception:
        pass
    d.status = "stopped"
    db.commit()
    audit(db, request, user.id, "triton.undeploy", "deployment", d.id)
    return _dep_out(d)


def _run(d: Deployment, x):
    if d.backend == "onnxruntime_local":
        from ..pipeline import local_serving
        return local_serving.infer(d.config["path"], x)
    return triton.infer(d.triton_name, d.config["graph"], x)


def _infer(db, user, d: Deployment, payload: dict, image: bytes | None):
    if d.status != "ready":
        raise HTTPException(409, "This deployment is not running.")
    cfg = d.config or {}
    t0 = time.perf_counter()
    try:
        x = common.preprocess(cfg.get("io", {}), cfg.get("framework", ""), payload, image)
        outs = _run(d, x)
        ok = True
    except (ValueError, KeyError) as err:
        raise HTTPException(400, str(err))
    except triton.TritonUnavailable as err:
        raise HTTPException(409, str(err))
    except Exception as err:
        db.add(InferenceLog(deployment_id=d.id, user_id=user.id, latency_ms=(time.perf_counter() - t0) * 1000, ok=False))
        db.commit()
        raise HTTPException(502, str(err)[:1000])
    ms = (time.perf_counter() - t0) * 1000
    db.add(InferenceLog(deployment_id=d.id, user_id=user.id, latency_ms=ms, ok=ok))
    db.commit()
    return {"predictions": common.postprocess(cfg.get("io", {}), outs), "latency_ms": round(ms, 2), "model": d.triton_name,
            "backend": d.backend, "batch": int(x.shape[0])}


@router.post("/deployments/{did}/infer")
def infer(did: int, payload: dict, user: User = Depends(current_user), db: Session = Depends(get_db)):
    d = db.get(Deployment, did)
    if not d:
        raise HTTPException(404, "Deployment not found.")
    _version(db, user, d.model_version_id)
    return _infer(db, user, d, payload, None)


class BenchIn(BaseModel):
    requests: int = Field(50, ge=5, le=300)
    batch: int = Field(1, ge=1, le=64)


@router.post("/deployments/{did}/benchmark")
def benchmark(did: int, body: BenchIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Send N requests of one batch each to the deployed model; latency percentiles and throughput."""
    d = db.get(Deployment, did)
    if not d:
        raise HTTPException(404, "Deployment not found.")
    v, _m = _version(db, user, d.model_version_id)
    if d.status != "ready":
        raise HTTPException(409, "This deployment is not running.")
    from ..models import DatasetVersion, TrainingJob
    job = db.get(TrainingJob, v.training_job_id) if v.training_job_id else None
    ds = db.get(DatasetVersion, job.dataset_version_id) if job else None
    cfg = d.config or {}
    x = common.sample_inputs(v, ds.path if ds else None, cfg.get("io", {}), cfg.get("framework", ""), n=body.batch)
    if len(x) < body.batch:
        x = x[(list(range(len(x))) * body.batch)[:body.batch]]
    try:
        _run(d, x)  # warm-up
        times = []
        t_all = time.perf_counter()
        for _ in range(body.requests):
            t0 = time.perf_counter()
            _run(d, x)
            times.append((time.perf_counter() - t0) * 1000)
        total = time.perf_counter() - t_all
    except triton.TritonUnavailable as err:
        raise HTTPException(409, str(err))
    import numpy as np
    t = np.array(times)
    return {"requests": body.requests, "batch": body.batch, "backend": d.backend,
            "p50_ms": round(float(np.percentile(t, 50)), 3), "p95_ms": round(float(np.percentile(t, 95)), 3),
            "max_ms": round(float(t.max()), 3), "items_per_s": round(body.requests * body.batch / total, 1)}


@router.post("/deployments/{did}/infer-image")
async def infer_image(did: int, file: UploadFile = File(...), user: User = Depends(current_user), db: Session = Depends(get_db)):
    d = db.get(Deployment, did)
    if not d:
        raise HTTPException(404, "Deployment not found.")
    _version(db, user, d.model_version_id)
    data = await file.read(20 * 2**20 + 1)
    if len(data) > 20 * 2**20:
        raise HTTPException(413, "Images up to 20 MB.")
    return _infer(db, user, d, {}, data)


@router.get("/onnx/{eid}/download")
def download_onnx(eid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    e = db.get(OnnxExport, eid)
    if not e or e.status != JobStatus.succeeded:
        raise HTTPException(404, "ONNX export not found.")
    _v, m = _version(db, user, e.model_version_id)
    return FileResponse(e.path, filename=f"{m.name}_v{_v.version}.onnx")


@router.get("/tensorrt/{gid}/download")
def download_engine(gid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    g = db.get(TensorRTEngine, gid)
    if not g or g.status != JobStatus.succeeded:
        raise HTTPException(404, "Engine not found.")
    e = db.get(OnnxExport, g.onnx_export_id)
    _v, m = _version(db, user, e.model_version_id)
    return FileResponse(g.path, filename=f"{m.name}_v{_v.version}_{g.precision}.plan")
