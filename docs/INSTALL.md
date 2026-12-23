# Installation guide

## 1. Hardware and software

| Item | Minimum | DSU DGX B200 |
|---|---|---|
| GPU | any NVIDIA GPU with a current driver, or none (CPU mode) | 8 × B200, 180 GB each |
| Driver | R570+ for Blackwell | as shipped with DGX OS |
| OS | Ubuntu 22.04/24.04 | DGX OS |
| Docker | 24+ with Compose v2 | preinstalled |
| NVIDIA Container Toolkit | 1.15+ | preinstalled |
| Disk for `/data` | 100 GB | put the Docker volume on the RAID (`/raid`) |

Check the GPU path before installing:

```bash
nvidia-smi
docker run --rm --gpus all nvcr.io/nvidia/pytorch:26.11-py3 nvidia-smi -L
```

Choose the NGC tag that supports your driver (NGC release notes list the minimum driver). Set it as `NGC_TAG` in `.env`.

## 2. Get the code and configure

```bash
git clone <your repo URL> ai-factory && cd ai-factory
cp .env.example .env
python3 -c "import secrets;print(secrets.token_urlsafe(48))"   # paste as AIF_JWT_SECRET
nano .env
```

| Variable | Meaning |
|---|---|
| `POSTGRES_PASSWORD` | database password |
| `AIF_JWT_SECRET` | 32+ random characters; the API refuses to start with a weak one |
| `AIF_ADMIN_EMAIL`, `AIF_ADMIN_PASSWORD` | first Super Admin, created on first start only |
| `AIF_ALLOW_SELF_REGISTRATION` | `true` lets people create Student accounts themselves |
| `GPU_IDS` | GPUs the worker may use, e.g. `0,1,2,3` to keep 4–7 for other work |
| `NGC_TAG` | NGC PyTorch container tag for the worker |
| `WORKER_CPUS`, `WORKER_MEMORY` | limits for the whole worker container |
| `HTTP_PORT` | port NGINX listens on (default 8080) |
| `AIF_MAX_JOB_HOURS` | (optional, worker) wall-clock limit per job, default 72 |
| `AIF_CPU_SLOTS` | (optional, worker) CPU jobs that may run at once, default 2 |
| `AIF_MAX_UPLOAD_MB` | (optional) largest upload, default 2048; keep `client_max_body_size` in nginx.conf in step |

To keep data on the RAID, add to `docker-compose.yml` under `volumes:` → `storage: { driver: local, driver_opts: { type: none, o: bind, device: /raid/aifactory } }` after `mkdir -p /raid/aifactory && chown 10001 /raid/aifactory`.

## 3. Start

```bash
docker login nvcr.io            # username $oauthtoken, password: your NGC API key
docker compose up -d --build
docker compose ps               # db, api, worker, nginx should be running / healthy
docker compose logs worker | head   # "AI Factory worker started; GPUs: [0, 1, ...]"
```

The API container runs `alembic upgrade head` on every start, so the schema is created on first start and upgraded later.

Open `http://<server>:8080` and sign in as the admin. For HTTPS, put the university reverse proxy or a TLS-terminating NGINX in front of port 8080.

### Without GPUs

```bash
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build
```

### Without Docker

See "Local development" in the README. SQLite is used when `AIF_DATABASE_URL` is not set; for PostgreSQL set `AIF_DATABASE_URL=postgresql+psycopg://user:pass@host/db` and run `alembic upgrade head` in `backend/`. If you cannot run Alembic, `docs/schema_postgresql.sql` creates the same schema.

## 4. Verify

```bash
curl -s localhost:8080/api/health            # {"ok":true,...}
docker compose exec api pytest -q            # needs requirements-dev (install in the container first: pip install pytest httpx)
```

Then follow "Try it in five minutes" in the README with `samples/datasets/shapes_images.zip` and pick GPU 0. The job page should show `cuda:0 (NVIDIA B200)` as the device and GPU utilisation per epoch.

## 5. Upgrade, backup, restore

```bash
git pull && docker compose up -d --build                         # migrations run automatically
docker compose exec db pg_dump -U aif aifactory | gzip > aifactory_$(date +%F).sql.gz
docker run --rm -v ai-factory_storage:/data -v $PWD:/b alpine tar czf /b/storage_$(date +%F).tgz -C /data .
# restore
gunzip -c aifactory_2026-12-23.sql.gz | docker compose exec -T db psql -U aif aifactory
```

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| Worker says `GPUs: none (CPU mode)` on a DGX | `--gpus` not reaching the container: check `nvidia-ctk runtime configure --runtime=docker && systemctl restart docker`, and that `GPU_IDS` is valid |
| `RuntimeError: Set AIF_JWT_SECRET...` | the secret in `.env` is shorter than 32 characters |
| Upload fails at ~1 MB | NGINX in front of NGINX: raise `client_max_body_size` on the outer proxy too |
| Pre-trained image models fail to start | the worker needs internet once to download torchvision weights, or copy them into `~/.cache/torch` in the worker image |
| `DataLoader worker ... shared memory` | keep `ipc: host` for the worker |

## 7. GPU orchestration

### Central services (Docker Compose)
`docker compose up -d --build` now also starts the **orchestrator** container (scheduler, Kubernetes provisioner, idle shutdown, metering, notifications, monitoring). Set in `.env`:

| Variable | Meaning |
|---|---|
| `AIF_AGENT_BOOTSTRAP_TOKEN` | shared secret DGX agents use to register (each then gets its own token) |
| `AIF_SIMULATE` | `true` adds two labelled simulated DGX machines for demos; leave `false` in production |
| `AIF_COOKIE_SECURE` | `true` once served over HTTPS |
| `AIF_SMTP_*` | e-mail notifications (optional) |

### Node agent on each DGX (Docker backend)
```bash
git clone <repo> && cd ai-factory/deploy/agent
sudo AIF_API=https://ai-factory.dsu.edu.in AIF_AGENT_BOOTSTRAP=<token> ./install-agent.sh
```
The script checks the driver and the NVIDIA Container Toolkit, creates `/raid/aif` for user storage and starts the agent. The node's internal address must be reachable from the NGINX host (JupyterLab ports are published only there). Pull the NGC images once on each node (`docker login nvcr.io` then `docker pull nvcr.io/nvidia/pytorch:26.11-py3`) so the first session starts quickly.

### Kubernetes backend
```bash
helm install gpu-operator nvidia/gpu-operator -n gpu-operator --create-namespace -f deploy/k8s/gpu-operator-values.yaml
kubectl apply -f deploy/k8s/namespace.yaml
kubectl -n aif-system create secret generic aif-secrets --from-env-file=.env
# build and push backend/Dockerfile.api and backend/Dockerfile.agent, set the names in deploy/k8s/kustomization.yaml
kubectl apply -k deploy/k8s
```
User pods go to `aif-u<user id>` namespaces with a NetworkPolicy, a PVC and only `nvidia.com/gpu` or `nvidia.com/mig-<profile>` resources. Set `AIF_PROMETHEUS_URL` on the orchestrator so idle detection reads GPU use from the DCGM exporter.

### Session origin
For production, give sessions their own host name (`sessions.ai-factory.dsu.edu.in`, same NGINX, same certificate), so notebook pages never share an origin with the main application.

### Monitoring
`docker compose --profile monitoring up -d`; on each DGX run the DCGM exporter (`docker run -d --gpus all --cap-add SYS_ADMIN -p 9400:9400 nvcr.io/nvidia/k8s/dcgm-exporter:<tag>`) and list the nodes in `deploy/monitoring/dcgm-targets.yml`.

### Check
1. GPU infrastructure lists every DGX and GPU with the real driver version, and every MIG instance.
2. Request a MIG slice as a test student; the session reaches *running* and **Open JupyterLab** opens a notebook; `nvidia-smi -L` inside shows a single MIG device.
3. Stop it; the slice shows free again and **Usage & billing** has the record.
