# AI Factory

An end-to-end platform for **training, optimising, fine-tuning and serving AI models** on NVIDIA GPUs, and the **GPU cloud** for the DGX B200 systems at Dayananda Sagar University (AI First University).

**New: GPU orchestration.** Users request a GPU or MIG slice in the browser; AI Factory picks a DGX, starts an isolated NGC environment with JupyterLab, meters the GPU-hours, and stops idle sessions after 30 minutes. See [docs/ORCHESTRATION.md](docs/ORCHESTRATION.md), the [student guide](docs/STUDENT_GUIDE.md) and INSTALL §7. Try it without hardware: `AIF_SIMULATE=true` adds two clearly labelled simulated DGX machines.

Users sign in, upload datasets, train models on a GPU they choose, compare results and download models. Later phases add ONNX export, TensorRT optimisation, Triton deployment, local LLM hosting and LLM fine-tuning, all through one web interface.

| Phase | Scope | Status |
|---|---|---|
| 1 | Users, roles, projects, datasets, model training, GPU monitoring, dashboard | **Built and tested (this release)** |
| 2 | ONNX conversion, TensorRT engines, benchmarking | Designed; tables and UI pages reserved |
| 3 | Triton deployment and inference API | Designed |
| 4 | Local LLM hosting and chat | Designed |
| 5 | LLM fine-tuning (LoRA, QLoRA, full) | Designed |
| 6 | Hardening, monitoring, multi-node, research mode | Designed |

See [docs/ROADMAP.md](docs/ROADMAP.md) for Phases 2–6 and [docs/DELIVERABLES.md](docs/DELIVERABLES.md) for the status of all 18 required deliverables.

## What works in Phase 1

- **Accounts and roles**: Super Admin, Factory Admin, Faculty, Research Scholar, Student, Developer. JWT sign-in, bcrypt passwords, API keys, per-user GPU-hour, job and storage quotas, audit log.
- **Projects** with members; every dataset, job and model belongs to a project.
- **Datasets**: CSV, TSV, Excel, JSON, JSONL, or a ZIP of images, audio or text (one folder per class). Versioning, statistics, missing-value and duplicate detection, preview with thumbnails, cleaning into a new version, stratified train/validation/test split. ZIPs are checked for path traversal, links, file count and size.
- **Training studio**: tabular (logistic/linear regression, random forest, gradient boosting, SVM, MLP), images (simple CNN, ResNet-18/50, VGG-11, Inception v3, EfficientNet-B0, ViT-B/16, admin-installed custom models), text (TF-IDF + logistic regression, LSTM, GRU, Transformer, BERT). Epochs, batch size, learning rate, optimiser, loss, image size, pre-trained weights, early stopping, checkpoints, mixed precision (BF16) on GPU.
- **Results**: accuracy, precision, recall, F1 or R²/MAE/RMSE, loss and metric curves per epoch, confusion matrix, training time, GPU utilisation and memory.
- **Scheduler**: one job per GPU, the user picks the GPU, queueing, quotas, per-job time limit, cancel, recovery after restart, GPU-hour accounting by user and department.
- **GPU monitoring** through NVML; **dashboard** with all platform counters and charts.
- **Model registry** with download.
- **CPU mode**: with no GPU visible, everything runs on CPU and the interface says so.

## Model pipeline and LLM

Trained model → ONNX export (validated with ONNX Runtime) → TensorRT engine and benchmark on a B200 → Triton Inference Server deployment → inference from the browser or the API. LLM chat with a large model served on the DGX (vLLM), or a small open model in the browser. See [docs/PIPELINE.md](docs/PIPELINE.md).

## Public demo on Render

`render.yaml` deploys a simulation-mode demo (two labelled simulated DGX B200 machines) as one free web service: open https://dashboard.render.com/blueprint/new?repo=https://github.com/Sjankatti/DGXB200_ORCHESTRATION, enter an admin password, Apply. The demo database lives in the container and resets on every deploy or restart; the free service sleeps when unused. Model training runs on CPU with scikit-learn models (Random Forest, Logistic Regression, Gradient Boosting, SVM, TF-IDF text); PyTorch models need the GPU worker.

## Quick start with Docker (DGX or any NVIDIA server)

Requirements: Docker 24+, Docker Compose v2, NVIDIA driver and NVIDIA Container Toolkit, access to `nvcr.io` (free NGC account; `docker login nvcr.io`).

```bash
cp .env.example .env
nano .env                       # set POSTGRES_PASSWORD, AIF_JWT_SECRET, AIF_ADMIN_PASSWORD, GPU_IDS
docker compose up -d --build
docker compose logs -f worker   # should print: AI Factory worker started; GPUs: [0, 1, ...]
```

Open `http://<server>:8080`, sign in with `AIF_ADMIN_EMAIL` / `AIF_ADMIN_PASSWORD`, and change the password.

No GPU (laptop, CI): `docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build`.
Experiment tracking: `docker compose --profile mlflow up -d` and set `AIF_MLFLOW_TRACKING_URI=http://mlflow:5000`.

## Local development (no Docker)

```bash
# backend (Python 3.11+)
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install torch torchvision          # CPU build is fine for development
export AIF_JWT_SECRET=dev-secret-at-least-32-characters-long AIF_ADMIN_PASSWORD='Admin!2345'
uvicorn app.main:app --reload --port 8000      # terminal 1 (SQLite file aifactory.db)
python -m app.worker                           # terminal 2 (training worker)

# frontend
cd ../frontend && npm install && npm run dev   # http://localhost:5173, proxies /api to :8000
```

Tests: `cd backend && pytest -q` (49 tests: auth and RBAC, datasets and ZIP safety, training, and GPU orchestration including the 10 acceptance tests).

Run the orchestration services next to the API in development: `AIF_SIMULATE=true python -m app.orch.services all`.

## Try it in five minutes

Sample data is in `samples/datasets`:

| File | Task | Target |
|---|---|---|
| `iris.csv` | Tabular classification | `species` |
| `student_performance.csv` | Tabular classification or regression; has missing values and duplicates for the cleaning demo | `result` or `final_score` |
| `shapes_images.zip` | Image classification, 3 classes × 80 images | folders |
| `course_feedback_sentiment.csv` | Text classification (synthetic) | `label` |

1. Projects → create "Demo".  2. Datasets → upload `shapes_images.zip` as Image classification.  3. Open it → **Train a model** → Simple CNN, 10 epochs → Start.  4. Watch the curves and confusion matrix fill in.  5. Model Registry → Download.

## Repository layout

```
backend/            FastAPI API, SQLAlchemy models, Alembic migrations, training worker, tests
  app/routers/      auth, users (+audit, API keys), projects, datasets, training (+models), dashboard (+GPU)
  app/services/     dataset ingest/statistics/cleaning/split, GPU status
  app/ml/           architecture catalogue and trainers
  app/worker.py     GPU scheduler and job runner
frontend/           React 18 + TypeScript + Tailwind + Recharts single-page app
deploy/nginx/       reverse proxy config
custom_models/      admin-installed model code mounted read-only into the worker
samples/            sample datasets and an example custom model
docs/               architecture, install, user and admin manuals, roadmap, SQL schema
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): components, data flow, schema, security model
- [Installation](docs/INSTALL.md): DGX B200 install, PostgreSQL, upgrades, backups
- [User manual](docs/USER_MANUAL.md)
- [Administrator manual](docs/ADMIN_MANUAL.md)
- [Roadmap, Phases 2–6](docs/ROADMAP.md)
- [Deliverables status](docs/DELIVERABLES.md)
- API reference: `http://<server>:8080/api/docs` (interactive OpenAPI)
