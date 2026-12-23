"""Shared helpers: load a trained model, build sample inputs, preprocess user input for inference."""
from pathlib import Path

import numpy as np
import pandas as pd

ONNX_NOT_SUPPORTED = {
    "bert": "BERT models are exported with Hugging Face Optimum (optimum-cli export onnx); not handled here yet.",
    "lstm": "Recurrent text models are not exported here yet.",
    "gru": "Recurrent text models are not exported here yet.",
    "transformer": "The small text Transformer is not exported here yet.",
}


def load_checkpoint(version):
    """Returns (framework, model, io). Torch models are rebuilt from their architecture and weights."""
    io = dict(version.io_spec or {})
    if version.framework_format == "sklearn":
        import joblib
        blob = joblib.load(version.path)
        return "sklearn", blob["model"], blob.get("io", io)
    if version.framework_format == "pytorch":
        import torch
        ck = torch.load(version.path, map_location="cpu", weights_only=False)
        arch, io = ck.get("arch"), ck.get("io", io)
        model = rebuild_torch(arch, io)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        return "pytorch", model, io
    raise ValueError(f"No exporter for {version.framework_format} models.")


def rebuild_torch(arch: str, io: dict):
    import torch.nn as nn
    kind = io.get("kind")
    if kind == "tabular" and arch == "mlp":
        n_in, n_out = len(io["features"]), (len(io["classes"]) if io.get("classes") else 1)
        return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU(),
                             nn.Dropout(0.2), nn.Linear(128, n_out))
    if kind == "image":
        from ..ml.trainers import build_image_model

        class _Ctx:
            def log(self, *_):
                pass
        return build_image_model(_Ctx(), arch, len(io["classes"]), False)
    raise ValueError(ONNX_NOT_SUPPORTED.get(arch, f"ONNX export is not available for the '{arch}' architecture yet."))


def tabular_frame(df: pd.DataFrame, io: dict) -> pd.DataFrame:
    """The same one-hot encoding the trainer used, aligned to the trained feature columns."""
    X = df.drop(columns=[c for c in [io.get("target")] if c in df.columns])
    X = pd.get_dummies(X, dummy_na=False).astype("float32")
    X = X.reindex(columns=io["features"], fill_value=0.0)
    return X.fillna(X.median(numeric_only=True)).fillna(0).astype("float32")


def sample_inputs(version, dataset_path: str | None, io: dict, framework: str, n: int = 32):
    """A small batch of real (tabular/text) or random (image) inputs, already preprocessed for the model."""
    kind = io.get("kind")
    if kind == "tabular":
        if dataset_path and Path(dataset_path).is_file():
            X = tabular_frame(pd.read_csv(dataset_path).head(n), io).to_numpy(dtype="float32")
        else:
            X = np.random.default_rng(0).normal(size=(n, len(io["features"]))).astype("float32")
        if framework == "pytorch":
            X = ((X - np.array(io["mean"], dtype="float32")) / np.array(io["std"], dtype="float32")).astype("float32")
        return X
    if kind == "text":
        df = pd.read_csv(dataset_path).head(n) if dataset_path and Path(dataset_path).is_file() else None
        texts = df[io["text_column"]].astype(str).tolist() if df is not None else ["a short example sentence"] * 4
        return np.array(texts, dtype=object).reshape(-1, 1)
    if kind == "image":
        c, h, w = io["input_shape"]
        return np.random.default_rng(0).normal(size=(4, c, h, w)).astype("float32")
    raise ValueError(f"Unknown model kind {kind}")


def preprocess(io: dict, framework: str, payload: dict, image_bytes: bytes | None = None) -> np.ndarray:
    """User input -> model input. Tabular: {"rows": [{col: value}]}; text: {"texts": [...]}; image: an uploaded file."""
    kind = io.get("kind")
    if kind == "tabular":
        rows = payload.get("rows") or ([payload["row"]] if payload.get("row") else None)
        if not rows:
            raise ValueError("Send rows: a list of {column: value} objects.")
        X = tabular_frame(pd.DataFrame(rows), io).to_numpy(dtype="float32")
        if framework == "pytorch":
            X = ((X - np.array(io["mean"], dtype="float32")) / np.array(io["std"], dtype="float32")).astype("float32")
        return X
    if kind == "text":
        texts = payload.get("texts") or ([payload["text"]] if payload.get("text") else None)
        if not texts:
            raise ValueError("Send texts: a list of strings.")
        return np.array([str(t) for t in texts], dtype=object).reshape(-1, 1)
    if kind == "image":
        if not image_bytes:
            raise ValueError("Upload an image.")
        import io as _io
        from PIL import Image
        c, h, w = io["input_shape"]
        with Image.open(_io.BytesIO(image_bytes)) as im:
            im = im.convert("RGB")
            # same as evaluation: resize the short side to 1.14x, centre crop
            s = int(h * 1.14)
            r = s / min(im.size)
            im = im.resize((max(s, round(im.size[0] * r)), max(s, round(im.size[1] * r))))
            L, T = (im.size[0] - w) // 2, (im.size[1] - h) // 2
            im = im.crop((L, T, L + w, T + h))
            a = np.asarray(im, dtype="float32") / 255.0
        a = (a - np.array(io["mean"], dtype="float32")) / np.array(io["std"], dtype="float32")
        return a.transpose(2, 0, 1)[None].astype("float32")
    raise ValueError(f"Unknown model kind {kind}")


def postprocess(io: dict, outputs: dict) -> list[dict]:
    """Model outputs -> [{label, score, scores}] (classification) or [{value}] (regression)."""
    classes = io.get("classes")
    probs = next((outputs[k] for k in ("probabilities", "output_probability") if k in outputs), None)
    if probs is None:
        logits = next((v for k, v in outputs.items() if k not in ("label", "output_label", "variable")), None)
        if logits is None:
            logits = outputs.get("variable")
        logits = np.asarray(logits, dtype="float64")
        if not classes:
            return [{"value": float(v)} for v in logits.reshape(-1)]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
    probs = np.asarray(probs, dtype="float64")
    if not classes:
        lab = next((outputs[k] for k in ("variable", "label") if k in outputs), probs)
        return [{"value": float(v)} for v in np.asarray(lab).reshape(-1)]
    out = []
    for row in probs:
        i = int(row.argmax())
        out.append({"label": str(classes[i]) if i < len(classes) else str(i), "score": float(row[i]),
                    "scores": {str(c): round(float(p), 4) for c, p in zip(classes, row)}})
    return out
