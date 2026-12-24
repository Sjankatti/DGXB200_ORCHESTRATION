"""Serve an ONNX model with ONNX Runtime inside AI Factory (CPU).

Used where no Triton Inference Server is available, e.g. the public demo: inference is real, on the same
ONNX file Triton would serve, but it runs in the API process on CPU and without Triton's batching.
"""
import threading

import numpy as np

_cache: dict[str, tuple[float, object]] = {}
_lock = threading.Lock()
MAX_MODELS = 8


def _session(path: str):
    import os

    import onnxruntime as ort
    mt = os.path.getmtime(path)
    with _lock:
        hit = _cache.get(path)
        if hit and hit[0] == mt:
            return hit[1]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        s = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        if len(_cache) >= MAX_MODELS:
            _cache.pop(next(iter(_cache)))
        _cache[path] = (mt, s)
        return s


def evict(path: str):
    with _lock:
        _cache.pop(path, None)


def infer(path: str, x: np.ndarray) -> dict:
    s = _session(path)
    i = s.get_inputs()[0]
    feed = x.astype(object) if "string" in i.type else x.astype(np.float32)
    outs = s.run(None, {i.name: feed})
    return {o.name: np.asarray(v) for o, v in zip(s.get_outputs(), outs)}
