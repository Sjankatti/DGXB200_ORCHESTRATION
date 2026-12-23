"""Build a TensorRT engine from an ONNX model on an NVIDIA GPU, and benchmark it against ONNX Runtime.

Runs inside the training worker on a DGX (the NGC PyTorch image ships TensorRT). Without a GPU or
without TensorRT it raises NeedsGpu with a plain explanation; nothing is simulated.
"""
import time
from pathlib import Path

import numpy as np

from ..config import settings


class NeedsGpu(RuntimeError):
    pass


ML_OPS = "ai.onnx.ml"


def available() -> dict:
    """What this machine can do: TensorRT version and GPU name, or why not."""
    try:
        import tensorrt as trt
    except Exception:
        return {"tensorrt": False, "reason": "TensorRT is not installed here (it ships in the NGC PyTorch and TensorRT images)."}
    try:
        import torch
        if not torch.cuda.is_available():
            return {"tensorrt": False, "trt_version": trt.__version__, "reason": "No NVIDIA GPU is visible."}
        return {"tensorrt": True, "trt_version": trt.__version__, "gpu": torch.cuda.get_device_name(0)}
    except Exception as e:
        return {"tensorrt": False, "trt_version": trt.__version__, "reason": f"CUDA is not usable: {e}"}


def check_supported(onnx_path: str):
    import onnx
    m = onnx.load(onnx_path, load_external_data=False)
    if any(n.domain == ML_OPS for n in m.graph.node):
        raise ValueError("This is a scikit-learn model: its ONNX graph uses ai.onnx.ml operators (trees, linear classifiers, "
                         "TF-IDF) that TensorRT does not support. Deploy the ONNX model to Triton's ONNX Runtime backend instead; "
                         "TensorRT is for neural networks (MLP, CNN, ResNet, ViT...).")


def build(onnx_path: str, engine_id: int, precision: str = "fp16", max_batch: int = 64, opt_batch: int = 8, log=print) -> dict:
    check_supported(onnx_path)
    cap = available()
    if not cap["tensorrt"]:
        raise NeedsGpu("TensorRT engines are built on an NVIDIA GPU. " + cap["reason"]
                       + " Run this step on a DGX B200 (the demo server has no GPU).")
    import tensorrt as trt
    import torch
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0 if int(trt.__version__.split(".")[0]) >= 10 else 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise ValueError(f"TensorRT could not parse the ONNX model: {errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "bf16" and hasattr(trt.BuilderFlag, "BF16"):
        config.set_flag(trt.BuilderFlag.BF16)
    elif precision not in ("fp32", "tf32"):
        raise ValueError(f"Precision {precision} is not supported here; use fp32, tf32, fp16 or bf16.")
    profile = builder.create_optimization_profile()
    shapes = {}
    for i in range(network.num_inputs):
        t = network.get_input(i)
        dims = list(t.shape)
        rest = [d if d > 0 else 1 for d in dims[1:]]
        mn, op, mx = [1] + rest, [opt_batch] + rest, [max_batch] + rest
        profile.set_shape(t.name, mn, op, mx)
        shapes[t.name] = {"min": mn, "opt": op, "max": mx}
    config.add_optimization_profile(profile)
    log(f"Building TensorRT {trt.__version__} engine ({precision}, batch 1-{max_batch}) on {cap['gpu']}...")
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise ValueError("TensorRT failed to build the engine; see the log above.")
    out = Path(settings.storage_dir) / "tensorrt" / f"e{engine_id}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.plan"
    path.write_bytes(bytes(plan))
    log(f"Engine built in {time.time() - t0:.0f} s: {path.stat().st_size / 1e6:.1f} MB.")
    bench = benchmark(str(path), onnx_path, shapes, log)
    return {"path": str(path), "gpu_name": cap["gpu"], "trt_version": trt.__version__, "profile": shapes, "benchmark": bench}


def _run_trt(engine, ctx, inputs: dict, stream):
    import torch
    import tensorrt as trt
    outs = {}
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
            ctx.set_input_shape(n, tuple(inputs[n].shape))
            ctx.set_tensor_address(n, inputs[n].data_ptr())
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
            dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64,
                  trt.int32: torch.int32}.get(engine.get_tensor_dtype(n), torch.float32)
            outs[n] = torch.empty(tuple(ctx.get_tensor_shape(n)), dtype=dt, device="cuda")
            ctx.set_tensor_address(n, outs[n].data_ptr())
    ctx.execute_async_v3(stream.cuda_stream)
    return outs


def benchmark(plan_path: str, onnx_path: str, shapes: dict, log=print, iters: int = 100) -> dict:
    """Latency (ms) and throughput for batch 1 and the optimal batch: TensorRT on the GPU vs ONNX Runtime."""
    import onnxruntime as ort
    import tensorrt as trt
    import torch
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(plan_path).read_bytes())
    ctx = engine.create_execution_context()
    stream = torch.cuda.Stream()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    rows, max_diff = [], 0.0
    for batch in sorted({1, shapes[next(iter(shapes))]["opt"][0]}):
        feeds = {n: np.random.default_rng(0).normal(size=[batch] + s["opt"][1:]).astype("float32") for n, s in shapes.items()}
        tin = {n: torch.from_numpy(a).cuda() for n, a in feeds.items()}
        with torch.cuda.stream(stream):
            for _ in range(10):
                o = _run_trt(engine, ctx, tin, stream)
            stream.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                o = _run_trt(engine, ctx, tin, stream)
            stream.synchronize()
        trt_ms = (time.perf_counter() - t0) * 1000 / iters
        ref = sess.run(None, feeds)
        for t in range(3):
            sess.run(None, feeds)
        t0 = time.perf_counter()
        n_ort = max(5, iters // 5)
        for _ in range(n_ort):
            sess.run(None, feeds)
        ort_ms = (time.perf_counter() - t0) * 1000 / n_ort
        got = next(iter(o.values())).float().cpu().numpy()
        max_diff = max(max_diff, float(np.max(np.abs(got.reshape(ref[0].shape) - ref[0]))))
        rows.append({"batch": batch, "tensorrt_ms": round(trt_ms, 3), "onnxruntime_ms": round(ort_ms, 3),
                     "onnxruntime_provider": providers[0], "speedup": round(ort_ms / trt_ms, 1) if trt_ms else None,
                     "tensorrt_items_per_s": round(batch * 1000 / trt_ms, 1) if trt_ms else None})
        log(f"batch {batch}: TensorRT {trt_ms:.3f} ms vs ONNX Runtime ({providers[0]}) {ort_ms:.3f} ms")
    mem = torch.cuda.max_memory_allocated() / 2**20
    return {"rows": rows, "max_abs_diff_vs_onnx": max_diff, "gpu_memory_mb": round(mem, 1)}
