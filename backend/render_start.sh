#!/bin/sh
# Public demo on Render: website + API and the orchestration services in one container,
# in simulation mode (two labelled simulated DGX B200 machines, no real GPUs).
set -e
mkdir -p /data/storage
alembic upgrade head
python -m app.orch.services all &
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-10000}" --proxy-headers --forwarded-allow-ips='*'
