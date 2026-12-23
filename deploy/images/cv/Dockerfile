ARG NGC_TAG=26.11
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}-py3
# PyTorch, TensorRT and ONNX already ship in the NGC image; add the vision stack.
RUN pip install --no-cache-dir opencv-python-headless ultralytics onnx onnxruntime-gpu
