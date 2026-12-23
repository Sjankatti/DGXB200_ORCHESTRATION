# Mandatory deliverables: status after Phase 1

| # | Deliverable | Status | Where |
|---|---|---|---|
| 1 | Complete frontend source code | Phase 1 pages done; Phase 2–5 pages are placeholders that describe what comes | `frontend/` |
| 2 | Complete backend source code | Phase 1 done | `backend/app/` |
| 3 | Database schema and migrations | Done for all phases | `backend/alembic/`, `docs/schema_postgresql.sql` |
| 4 | Dockerfiles | Done (API, GPU worker, CPU worker) | `backend/Dockerfile.*` |
| 5 | Docker Compose configuration | Done (GPU and CPU variants, NGINX, PostgreSQL, optional MLflow) | `docker-compose*.yml` |
| 6 | NVIDIA GPU configuration | Done: NGC base image, GPU reservation, `NVIDIA_VISIBLE_DEVICES`, per-job `CUDA_VISIBLE_DEVICES`, NVML monitoring | compose, `worker.py`, `services/gpu.py` |
| 7 | ONNX conversion | Phase 2 | ROADMAP |
| 8 | TensorRT optimisation | Phase 2 | ROADMAP |
| 9 | Triton model repository generation | Phase 3 (a working example exists in the NVIDIA_B200_Triton_ONNX_NGC repo) | ROADMAP |
| 10 | LLM hosting | Phase 4 | ROADMAP |
| 11 | LLM fine-tuning | Phase 5 | ROADMAP |
| 12 | API documentation | Done: OpenAPI at `/api/docs`; examples in the user manual | running app |
| 13 | Sample datasets | Done: tabular ×2, images, text | `samples/datasets/` |
| 14 | Sample PyTorch models | Done: built-in catalogue plus an example custom model | `app/ml/`, `custom_models/` |
| 15 | Unit and integration tests | Done for Phase 1: 24 pytest tests; browser end-to-end run | `backend/tests/` |
| 16 | Installation guide | Done | `docs/INSTALL.md` |
| 17 | User manual | Done for Phase 1 | `docs/USER_MANUAL.md` |
| 18 | Administrator manual | Done for Phase 1 | `docs/ADMIN_MANUAL.md` |

## What was verified in this build environment

- `pytest`: 24 passed on CPU with PyTorch: auth and RBAC, quotas, datasets and ZIP safety, scikit-learn classification and regression, TF-IDF text, the scheduler running a job in a child process, cancel, PyTorch MLP, Simple CNN, the custom Tiny ResNet, LSTM and Transformer text models. Through the API: random forest and MLP on the student dataset.
- Not covered by a test yet: ResNet/VGG/Inception/EfficientNet/ViT and BERT (they share the tested image/text training loop but need pre-trained weights from the internet).
- Browser run against the built frontend: sign in, create project, upload image ZIP and CSV, statistics, cleaning into v2, preview thumbnails, train Simple CNN, live curves and confusion matrix, model registry, GPU page, users, audit, API keys; no console errors.
- Alembic migration applied on SQLite; PostgreSQL DDL generated from it.
- `docker compose config` valid for both GPU and CPU files.

## Not verified here (needs the DGX)

- Building the Docker images (the build environment cannot pull from Docker Hub or nvcr.io).
- Running on B200 GPUs: GPU job placement, BF16 training, NVML readings and GPU-hour accounting were tested only through CPU mode and code paths. Run INSTALL.md §4 on the DGX to confirm.
- Downloading ImageNet / BERT pre-trained weights (needs internet from the worker).

# GPU orchestration (DSU AI Factory GPU cloud): deliverables

| # | Deliverable | Status | Where |
|---|---|---|---|
| 1 | Frontend | Done: Request GPU, My GPU sessions, Usage & billing, GPU infrastructure (live WebSocket), GPU policies | `frontend/src/pages/{GpuRequest,Sessions,Usage,Infra,Policies}.tsx` |
| 2 | Backend | Done | `backend/app/orch/`, `backend/app/routers/orch.py` |
| 3 | GPU discovery agents | Done (NVML, MIG, processes, containers) | `app/orch/agent.py`, `app/orch/discovery.py` |
| 4 | Kubernetes deployment | Done (manifests + kustomize) | `deploy/k8s/` |
| 5 | GPU Operator integration | Values file (mixed MIG strategy, MIG manager, DCGM exporter); pods request `nvidia.com/mig-*` | `deploy/k8s/gpu-operator-values.yaml`, `provision.py` |
| 6 | MIG management | Done: discovery, admin-only layout changes on idle GPUs, profile-based allocation | `discovery.py`, `agent.apply_mig`, `/api/admin/mig/configure` |
| 7 | Allocation engine | Done: transactional, lock keys, row locks | `scheduler.py` |
| 8 | Container provisioning | Done: Docker (agent), Kubernetes, simulation | `provision.py`, `agent.py` |
| 9 | JupyterLab integration | Done: launch, base URL, token, NGINX auth proxy, websockets | `provision.build_spec`, `deploy/nginx/nginx.conf` |
| 10 | Environment registry | Done: 10 environments + custom registration | `seed.py`, `/api/environments` |
| 11 | Monitoring dashboard | Done: Infrastructure page, Grafana dashboard | `Infra.tsx`, `deploy/monitoring/` |
| 12 | Idle detection service | Done: composite, warn, grace, checkpoint, release | `idle.py`, `sessions.idle_tick` |
| 13 | Metering engine | Done: two models, credits, reports | `metering.py`, `/api/usage/*` |
| 14 | PostgreSQL schema | Done: migration 0002 | `backend/alembic/versions/0002_gpu_orchestration.py` |
| 15 | Authentication and RBAC | Done (8 roles, editable permissions); SSO not yet | `security.py`, `roles` table |
| 16 | API documentation | Done | `docs/openapi.json`, `/api/docs`, `docs/ORCHESTRATION.md` |
| 17 | Dockerfiles | Done: API, agent, three custom environments | `backend/Dockerfile.*`, `deploy/images/` |
| 18 | Kubernetes manifests | Done | `deploy/k8s/` |
| 19 | Prometheus and Grafana | Done | `deploy/monitoring/`, compose profile `monitoring` |
| 20 | Installation and deployment docs | Done | `docs/INSTALL.md` §7 |
| 21 | Administrator guide | Done | `docs/ADMIN_MANUAL.md` §8 |
| 22 | Student user guide | Done | `docs/STUDENT_GUIDE.md` |
| 23 | Automated tests | Done: 19 orchestration tests incl. the 10 acceptance tests; 43 in total | `backend/tests/test_orch.py`, `test_agent.py`, `test_k8s_backend.py` |

Architecture diagram and ER diagram: `docs/ORCHESTRATION.md` §1 and §7. Installation script: `deploy/agent/install-agent.sh`.

Not yet: institutional SSO (Keycloak/OIDC), multi-node distributed launch beyond reserving the GPUs (the NCCL job launch itself is the user's), high availability of the scheduler (single replica), and every hardware path, which needs a run on the DGX.
