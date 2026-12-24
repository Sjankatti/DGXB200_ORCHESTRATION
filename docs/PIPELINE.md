# Model pipeline and LLM serving

AI Factory takes a trained model to a production endpoint in five steps, all from the browser
(**ONNX · TensorRT pipeline** in the menu, or **Pipeline** next to a version in the Model Registry):

| Step | What happens | Where it runs |
|---|---|---|
| 1. Trained model | scikit-learn or PyTorch model from Model Training | worker (GPU or CPU) |
| 2. ONNX export | skl2onnx / torch.onnx export, `onnx.checker`, then the same inputs through the original model and ONNX Runtime; valid when outputs match (max difference < 1e-3, same class for 99%+) | worker, CPU is enough |
| 3. TensorRT engine | TensorRT builder (FP16/BF16/TF32/FP32, dynamic batch 1..N with an optimisation profile), then a benchmark: TensorRT vs ONNX Runtime latency and throughput at batch 1 and the optimal batch, plus output difference | worker on a DGX GPU (TensorRT ships in the NGC PyTorch image) |
| 4. Triton deployment | writes `<repo>/<name>/config.pbtxt` and `1/model.onnx` or `1/model.plan`, then `POST /v2/repository/models/<name>/load` | Triton container on the DGX (`--profile triton`) |
| 5. Inference | `/api/deployments/{id}/infer` (JSON rows or texts) and `/infer-image` (upload): preprocessing as in training, Triton KServe v2 request, labels and scores back, latency logged | API → Triton |

scikit-learn graphs use `ai.onnx.ml` operators (trees, linear classifiers, TF-IDF) that TensorRT does not
support: they skip step 3 and run in Triton's ONNX Runtime backend on CPU. Neural networks (MLP, CNN,
ResNet, EfficientNet, ViT) go through TensorRT and run on the GPU. BERT and recurrent text models are not
exported yet.

Without a GPU (the public demo), steps 1, 2 and 5's preprocessing work; steps 3 and 4 say plainly that they
need an NVIDIA GPU. Nothing is simulated.

## Pipeline demo page

**Pipeline demo** (second item in the menu) runs everything with one click on a sample dataset (Iris
flowers, Student results, Course feedback sentiment): upload, training, ONNX export and validation,
TensorRT (on a GPU server), deployment, and real predictions, then lets you type your own inputs and
measure speed. Where Triton is not available (the public demo) the same ONNX file is served by ONNX
Runtime inside AI Factory on CPU, labelled as such (`"target": "local"` on `POST /api/deployments`;
switch off with `AIF_LOCAL_SERVING=false`).

## On the DGX

```bash
# .env
AIF_TRITON_URL=http://triton:8000
TRITON_GPU_IDS=0
docker compose --profile triton up -d
```
The `triton` service mounts the same `storage` volume as the API (`/data/triton_models`) and starts with
`--model-control-mode=explicit`, so models load only when someone deploys them.

## LLM chat and hosting

**LLM chat & hosting** has two modes:

- **DGX GPU server**: chat with a large model served by vLLM (OpenAI-compatible) on the B200s.
  `.env`: `AIF_LLM_URL=http://llm:8000/v1`, `LLM_MODEL=Qwen/Qwen2.5-7B-Instruct` (any model its licence
  allows; `HF_TOKEN` for gated ones), `LLM_GPU_IDS=1`, then `docker compose --profile llm up -d`.
  The API proxies `/api/llm/chat` (streaming) and logs tokens per user.
- **Small model in this browser**: SmolLM2 135M/360M or Qwen2.5 0.5B run in the visitor's browser with
  transformers.js (WebGPU when available, else WebAssembly). Used on the demo, where there is no GPU.

Image tags (`nvcr.io/nvidia/tritonserver`, `nvcr.io/nvidia/vllm`) follow `NGC_TAG`; confirm the month on NGC.
