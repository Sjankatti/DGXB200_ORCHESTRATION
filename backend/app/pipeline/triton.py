"""Triton Inference Server: write the model repository entry and talk to the server's HTTP (KServe v2) API.

The API writes <repo>/<name>/config.pbtxt and <repo>/<name>/1/model.onnx|model.plan to a volume that the
Triton container also mounts, then asks Triton to load it (model-control-mode=explicit).
"""
import re
import shutil
from pathlib import Path

import httpx
import numpy as np

from ..config import settings


class TritonUnavailable(RuntimeError):
    pass


def repo() -> Path:
    p = Path(settings.triton_repo or (Path(settings.storage_dir) / "triton_models"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def model_name(model_name: str, version: int, backend: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", model_name.lower()).strip("_")[:60] or "model"
    return f"{s}_v{version}_{'trt' if backend == 'tensorrt' else 'onnx'}"


def config_text(name: str, backend: str, graph: dict, kind: str, gpu: bool, instances: int = 1) -> str:
    """config.pbtxt with explicit shapes (-1 = any), so Triton needs no auto-complete."""
    platform = "tensorrt_plan" if backend == "tensorrt" else "onnxruntime_onnx"

    def io(items):
        return ",\n".join(f'  {{ name: "{t["name"]}" data_type: {t["data_type"]} dims: [ {", ".join(str(d) for d in t["dims"])} ] }}'
                          for t in items)
    group = f"instance_group [ {{ count: {instances} kind: {'KIND_GPU' if gpu else 'KIND_CPU'} }} ]"
    return (f'name: "{name}"\nplatform: "{platform}"\nmax_batch_size: 0\n'
            f"input [\n{io(graph['inputs'])}\n]\noutput [\n{io(graph['outputs'])}\n]\n{group}\n"
            f'parameters {{ key: "aif_kind" value: {{ string_value: "{kind}" }} }}\n')


def write_repo_entry(name: str, backend: str, artifact: str, graph: dict, kind: str, gpu: bool, instances: int = 1) -> Path:
    d = repo() / name
    (d / "1").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(artifact, d / "1" / ("model.plan" if backend == "tensorrt" else "model.onnx"))
    (d / "config.pbtxt").write_text(config_text(name, backend, graph, kind, gpu, instances))
    return d


def _client():
    if not settings.triton_url:
        raise TritonUnavailable("No Triton Inference Server is configured (AIF_TRITON_URL). Triton runs on the DGX "
                                "(docker compose --profile triton); the demo server has no GPU.")
    return httpx.Client(base_url=settings.triton_url.rstrip("/"), timeout=60)


def server_status() -> dict:
    if not settings.triton_url:
        return {"configured": False, "ready": False, "reason": "AIF_TRITON_URL is not set (no Triton on this server)."}
    try:
        with _client() as c:
            ready = c.get("/v2/health/ready").status_code == 200
            meta = c.get("/v2").json() if ready else {}
        return {"configured": True, "ready": ready, "version": meta.get("version"), "url": settings.triton_url}
    except Exception as e:
        return {"configured": True, "ready": False, "reason": f"Triton is not reachable: {e.__class__.__name__}"}


def load(name: str):
    with _client() as c:
        r = c.post(f"/v2/repository/models/{name}/load")
        if r.status_code != 200:
            raise RuntimeError(f"Triton could not load {name}: {r.text[:500]}")


def unload(name: str):
    with _client() as c:
        c.post(f"/v2/repository/models/{name}/unload")


def ready(name: str) -> bool:
    with _client() as c:
        return c.get(f"/v2/models/{name}/ready").status_code == 200


DT = {"TYPE_FP32": "FP32", "TYPE_FP16": "FP16", "TYPE_INT64": "INT64", "TYPE_INT32": "INT32", "TYPE_STRING": "BYTES",
      "TYPE_FP64": "FP64", "TYPE_BOOL": "BOOL", "TYPE_UINT8": "UINT8"}


def infer(name: str, graph: dict, x: np.ndarray) -> dict:
    """One request in the KServe v2 JSON protocol; returns {output name: numpy array}."""
    inp = graph["inputs"][0]
    data = x.reshape(-1).tolist() if inp["data_type"] != "TYPE_STRING" else [str(v) for v in x.reshape(-1)]
    body = {"inputs": [{"name": inp["name"], "shape": list(x.shape), "datatype": DT.get(inp["data_type"], "FP32"), "data": data}],
            "outputs": [{"name": o["name"]} for o in graph["outputs"]]}
    with _client() as c:
        r = c.post(f"/v2/models/{name}/infer", json=body)
    if r.status_code != 200:
        raise RuntimeError(f"Triton inference failed: {r.text[:500]}")
    return {o["name"]: np.array(o["data"]).reshape(o["shape"]) for o in r.json()["outputs"]}
