#!/bin/sh
# Public demo on Render: website + API, the orchestration services and a CPU training worker
# in one container, in simulation mode (two labelled simulated DGX B200 machines, no real GPUs).
# Training runs on CPU with scikit-learn models (PyTorch is not installed in this image).
set -e
mkdir -p /data/storage
alembic upgrade head
python -m app.orch.services all &
AIF_CPU_SLOTS="${AIF_CPU_SLOTS:-1}" python -m app.worker &
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-10000}" --proxy-headers --forwarded-allow-ips='*'
