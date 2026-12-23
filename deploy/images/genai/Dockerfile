ARG NGC_TAG=26.11
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}-py3
# Keep NGC's torch; pin these to versions tested with it in your registry build.
RUN pip install --no-cache-dir transformers datasets accelerate peft trl bitsandbytes \
 && pip install --no-cache-dir vllm || echo "vLLM wheel not available for this torch; use the NGC vLLM container instead"
