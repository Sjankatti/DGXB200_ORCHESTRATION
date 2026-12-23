#!/usr/bin/env bash
# Install the AI Factory node agent on this DGX (Docker backend).
#   sudo AIF_API=https://ai-factory.dsu.edu.in AIF_AGENT_BOOTSTRAP=<token> ./install-agent.sh
set -euo pipefail
: "${AIF_API:?set AIF_API}" "${AIF_AGENT_BOOTSTRAP:?set AIF_AGENT_BOOTSTRAP}"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: install the NVIDIA driver first"; exit 1; }
docker info --format '{{json .Runtimes}}' | grep -q nvidia || { echo "NVIDIA Container Toolkit not configured: run nvidia-ctk runtime configure --runtime=docker"; exit 1; }
nvidia-smi -L
mkdir -p /var/lib/aif-agent /raid/aif/users /raid/aif/projects
chmod 700 /var/lib/aif-agent
cd "$(dirname "$0")"
AIF_API="$AIF_API" AIF_AGENT_BOOTSTRAP="$AIF_AGENT_BOOTSTRAP" docker compose -f docker-compose.agent.yml up -d --build
sleep 15
docker compose -f docker-compose.agent.yml logs --tail 5 agent
echo "Agent started. The machine appears under GPU infrastructure within a minute."
