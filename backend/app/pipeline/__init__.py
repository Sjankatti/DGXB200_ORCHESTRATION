"""Model pipeline: trained model -> ONNX -> TensorRT engine -> Triton deployment -> inference.

ONNX export and ONNX Runtime validation run anywhere (CPU is enough). TensorRT engine builds and the
Triton Inference Server need an NVIDIA GPU, so on a server without one those steps say so instead of
pretending. The worker runs exports and engine builds as jobs; deployments talk to Triton over HTTP.
"""
