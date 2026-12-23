"""Export a trained model to ONNX and check it against the original with ONNX Runtime."""
import time
from pathlib import Path

import numpy as np

from ..config import settings
from . import common


def export(version, dataset_path: str | None, opset: int = 17, log=print) -> dict:
    """Returns {path, valid, max_abs_diff, label_agreement, inputs, outputs, ort_ms}."""
    framework, model, io = common.load_checkpoint(version)
    out_dir = Path(settings.storage_dir) / "onnx" / f"v{version.id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.onnx"
    sample = common.sample_inputs(version, dataset_path, io, framework)
    log(f"Exporting {framework} model ({io.get('kind')}) to ONNX opset {opset}.")
    t0 = time.time()
    if framework == "sklearn":
        ref = _export_sklearn(model, io, sample, path, opset)
    else:
        ref = _export_torch(model, io, sample, path, opset)
    log(f"Exported in {time.time() - t0:.1f} s: {path.stat().st_size / 1e6:.2f} MB.")
    import onnx
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    graph = describe(m)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[0].name: sample}
    t1 = time.time()
    outs = sess.run(None, feed)
    ort_ms = (time.time() - t1) * 1000
    got = dict(zip([o.name for o in sess.get_outputs()], outs))
    diff, agree = compare(ref, got, io)
    valid = diff is not None and diff < 1e-3 and (agree is None or agree >= 0.99)
    log(f"ONNX Runtime check on {len(sample)} inputs: max difference {diff:.2e}"
        + (f", same predicted class for {agree * 100:.0f}%" if agree is not None else "") + (" -> valid." if valid else " -> NOT valid."))
    return {"path": str(path), "valid": bool(valid), "max_abs_diff": float(diff), "label_agreement": agree,
            "graph": graph, "ort_ms": ort_ms, "batch": int(len(sample)), "framework": framework}


def _export_sklearn(model, io, sample, path, opset):
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType
    if io.get("kind") == "text":
        init = [("text", StringTensorType([None, 1]))]
        ref_in = sample.reshape(-1).tolist()
    else:
        init = [("features", FloatTensorType([None, sample.shape[1]]))]
        ref_in = sample
    is_clf = hasattr(model, "predict_proba")
    options = {id(model): {"zipmap": False}} if is_clf else {}
    for step in getattr(model, "steps", []):  # TF-IDF: lower-casing without depending on an installed en_US locale
        if type(step[1]).__name__ in ("TfidfVectorizer", "CountVectorizer"):
            options[id(step[1])] = {"locale": "C.UTF-8"}
    options = options or None
    onx = to_onnx(model, initial_types=init, target_opset={"": opset, "ai.onnx.ml": 3}, options=options)
    path.write_bytes(onx.SerializeToString())
    if is_clf:
        return {"probabilities": np.asarray(model.predict_proba(ref_in), dtype="float64"), "label": np.asarray(model.predict(ref_in))}
    return {"variable": np.asarray(model.predict(ref_in), dtype="float64").reshape(-1, 1)}


def _export_torch(model, io, sample, path, opset):
    import torch
    x = torch.from_numpy(sample)
    with torch.no_grad():
        ref = model(x).numpy()
    kw = dict(input_names=["input"], output_names=["output"], opset_version=opset,
              dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
    try:
        torch.onnx.export(model, (x,), str(path), dynamo=False, **kw)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(model, (x,), str(path), **kw)
    return {"output": ref.astype("float64")}


def compare(ref: dict, got: dict, io: dict):
    """Largest absolute difference over the numeric outputs, and how often the predicted class matches."""
    diffs, agree = [], None
    for k, r in ref.items():
        if k == "label":
            continue
        g = got.get(k)
        if g is None and len(got) == 1:
            g = next(iter(got.values()))
        if g is None:
            continue
        g = np.asarray(g, dtype="float64").reshape(np.asarray(r).shape)
        diffs.append(float(np.max(np.abs(g - r))) if np.asarray(r).size else 0.0)
        if io.get("classes") and np.asarray(r).ndim == 2 and np.asarray(r).shape[1] > 1:
            agree = float(np.mean(np.asarray(r).argmax(1) == g.argmax(1)))
    return (max(diffs) if diffs else None), agree


TYPES = {1: "TYPE_FP32", 2: "TYPE_UINT8", 3: "TYPE_INT8", 6: "TYPE_INT32", 7: "TYPE_INT64", 8: "TYPE_STRING", 9: "TYPE_BOOL",
         10: "TYPE_FP16", 11: "TYPE_FP64", 16: "TYPE_BF16"}


def describe(m) -> dict:
    """Input and output names, Triton data types and shapes (-1 for dynamic dimensions)."""
    inits = {i.name for i in m.graph.initializer}

    def one(v):
        t = v.type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else -1 for d in t.shape.dim]
        return {"name": v.name, "data_type": TYPES.get(t.elem_type, "TYPE_FP32"), "dims": dims}
    return {"inputs": [one(v) for v in m.graph.input if v.name not in inits], "outputs": [one(v) for v in m.graph.output]}
