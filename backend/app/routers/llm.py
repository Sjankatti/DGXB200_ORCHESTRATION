"""LLM chat: proxies to an OpenAI-compatible LLM server on the DGX (vLLM, TensorRT-LLM or Triton's OpenAI frontend).

Without a GPU server (AIF_LLM_URL unset) the web page runs a small open model in the visitor's browser instead;
this API then only lists those browser models.
"""
import json
import time

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import current_user, require
from ..models import InferenceLog, LLMModel, User

router = APIRouter(prefix="/api/llm", tags=["llm"])

# Small instruction-tuned models with ONNX weights that transformers.js can run in a browser (WebGPU or WASM).
BROWSER_MODELS = [
    {"id": "HuggingFaceTB/SmolLM2-360M-Instruct", "name": "SmolLM2 360M Instruct", "params_b": 0.36, "dtype": "q4f16", "licence": "Apache-2.0"},
    {"id": "HuggingFaceTB/SmolLM2-135M-Instruct", "name": "SmolLM2 135M Instruct (fastest)", "params_b": 0.135, "dtype": "q4f16", "licence": "Apache-2.0"},
    {"id": "onnx-community/Qwen2.5-0.5B-Instruct", "name": "Qwen2.5 0.5B Instruct", "params_b": 0.5, "dtype": "q4f16", "licence": "Apache-2.0"},
]


def _headers():
    return {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}


def server_status() -> dict:
    if not settings.llm_url:
        return {"configured": False, "ready": False,
                "reason": "No GPU LLM server is configured (AIF_LLM_URL). On the DGX, start one with docker compose --profile llm."}
    try:
        r = httpx.get(settings.llm_url.rstrip("/") + "/models", headers=_headers(), timeout=10)
        models = [m["id"] for m in r.json().get("data", [])] if r.status_code == 200 else []
        return {"configured": True, "ready": r.status_code == 200, "models": models, "url": settings.llm_url}
    except Exception as e:
        return {"configured": True, "ready": False, "reason": f"LLM server not reachable: {e.__class__.__name__}"}


@router.get("/status")
def status(user: User = Depends(current_user), db: Session = Depends(get_db)):
    reg = [{"id": m.id, "name": m.name, "hf_repo": m.hf_repo, "params_b": m.params_b, "engine": m.engine, "status": m.status,
            "quantization": m.quantization, "max_context": m.max_context}
           for m in db.scalars(select(LLMModel).order_by(LLMModel.id)).all()]
    return {"server": server_status(), "browser_models": BROWSER_MODELS, "registered": reg}


class ModelIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    hf_repo: str = Field(min_length=3, max_length=200)
    params_b: float = 0
    engine: str = Field("vllm", pattern="^(vllm|tensorrt_llm|triton|nim|transformers)$")
    quantization: str = "none"
    max_context: int = 8192
    licence: str = ""


@router.post("/models", status_code=201)
def register(body: ModelIn, user: User = Depends(require("gpu.manage")), db: Session = Depends(get_db)):
    m = LLMModel(**body.model_dump(), status="registered")
    db.add(m)
    db.commit()
    return {"id": m.id}


class ChatIn(BaseModel):
    messages: list[dict] = Field(min_length=1, max_length=100)
    model: str | None = None
    max_tokens: int = Field(512, ge=1, le=8192)
    temperature: float = Field(0.7, ge=0, le=2)
    stream: bool = True


@router.post("/chat")
def chat(body: ChatIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    st = server_status()
    if not st["ready"]:
        raise HTTPException(409, st.get("reason") or "The LLM server is not ready.")
    model = body.model or (st["models"][0] if st.get("models") else None)
    req = {"model": model, "messages": [{"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in body.messages],
           "max_tokens": body.max_tokens, "temperature": body.temperature, "stream": body.stream}
    url = settings.llm_url.rstrip("/") + "/chat/completions"
    t0 = time.perf_counter()
    uid = user.id
    if not body.stream:
        r = httpx.post(url, json=req, headers=_headers(), timeout=300)
        if r.status_code != 200:
            raise HTTPException(502, r.text[:1000])
        j = r.json()
        u = j.get("usage", {})
        db.add(InferenceLog(user_id=uid, latency_ms=(time.perf_counter() - t0) * 1000, tokens_in=u.get("prompt_tokens", 0),
                            tokens_out=u.get("completion_tokens", 0)))
        db.commit()
        return j

    def gen():
        n = 0
        with httpx.stream("POST", url, json=req, headers=_headers(), timeout=300) as r:
            if r.status_code != 200:
                yield f"data: {json.dumps({'error': r.read().decode(errors='replace')[:500]})}\n\n"
                return
            for line in r.iter_lines():
                if line.startswith("data:"):
                    if '"content"' in line:
                        n += 1
                    yield line + "\n\n"
        from ..db import SessionLocal
        with SessionLocal() as s:
            s.add(InferenceLog(user_id=uid, latency_ms=(time.perf_counter() - t0) * 1000, tokens_out=n))
            s.commit()
    return StreamingResponse(gen(), media_type="text/event-stream")
