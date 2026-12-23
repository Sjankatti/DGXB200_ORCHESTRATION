# Administrator manual

For the Super Admin and Factory Admins who run AI Factory on the DGX.

## 1. First steps

1. Sign in with `AIF_ADMIN_EMAIL` / `AIF_ADMIN_PASSWORD` from `.env`.
2. **User Management → Create an account** for a second admin (Factory Admin) so you are not the only one.
3. Decide on self-registration (`AIF_ALLOW_SELF_REGISTRATION`). With it on, anyone who can reach the site gets a Student account; keep the site on the campus network or VPN.

## 2. Users, roles and quotas

**User Management** lists every account. Change the role from the drop-down; edit quotas in place (saved when you leave the field):

| Quota | Default (Student / Scholar / Faculty / Developer) | Effect |
|---|---|---|
| GPU hours | 10 / 100 / 200 / 50 | jobs are refused when used up, and a running job is stopped when it crosses the limit |
| Concurrent jobs | 1 / 2 / 4 / 2 | extra jobs wait in the queue |
| Storage MB | 2 048 / 50 000 / 100 000 / 20 000 | uploads beyond it are refused |

Untick **Active** to lock an account without deleting its work. Only a Super Admin can create or change Super Admins. To reset someone's GPU hours at the start of a semester, set their quota higher or use SQL: `UPDATE users SET gpu_hours_used = 0;`.

## 3. Allocating GPUs

- The worker uses the GPUs in `GPU_IDS` (`.env`). Keep some GPUs for other DSU work by listing only part of them, then `docker compose up -d worker`.
- Each job holds one whole GPU. Users pick the GPU; the scheduler starts a job only when that GPU is free.
- CPU jobs (scikit-learn models and anything run on "CPU") run up to `AIF_CPU_SLOTS` at once.
- `AIF_MAX_JOB_HOURS` (default 72) stops runaway jobs.
- GPU-hours per user and per department are on the Dashboard; the `gpu_allocations` table has every allocation with start and end times for billing (see the DGX monetisation model).

## 4. Custom model architectures

Users cannot upload code. To offer a new image architecture, put a Python file in `custom_models/` on the server (mounted read-only into the API and the worker). It appears in the list as "Custom: <file name>" (files starting with `_` are skipped). The file must define:

```python
def build_model(num_classes: int) -> torch.nn.Module:
    ...   # takes [N, 3, H, W] images, returns [N, num_classes] logits
```

See `custom_models/tiny_resnet.py`. The worker imports the file only when a job uses it. Review any file before installing it: it runs with the worker's rights.

## 5. Audit log

**Administration → Audit log** shows the last 500 events: sign-ins and failed sign-ins, account changes, uploads, cleaning, splits, job start and cancel, deletions, API keys. Older events stay in the `audit_logs` table.

## 6. Monitoring and operations

| Task | Command |
|---|---|
| Status | `docker compose ps` |
| Logs | `docker compose logs -f api` / `worker` |
| One job's log | in the UI, or `/data/checkpoints/job_<id>.log` in the worker |
| Restart after a config change | `docker compose up -d` |
| Stop everything | `docker compose down` (data stays in volumes) |
| Backup / restore | see INSTALL.md §5 |
| Disk use | `docker system df -v`; datasets live in `/data/datasets/<dataset id>/` |

If the worker restarts, jobs that were running are marked failed with "Interrupted: the worker restarted"; users can start them again.

## 7. Security checklist

- Strong `AIF_JWT_SECRET`, `POSTGRES_PASSWORD` and admin password; `.env` readable by root only (`chmod 600 .env`).
- HTTPS in front of port 8080; do not expose 5432 or 5000.
- Self-registration off, or the site reachable only from campus/VPN.
- Review `custom_models/` changes like any code deployment.
- Keep the NGC image and the OS patched; rebuild with `docker compose build --pull`.
- Review the audit log for repeated `user.login_failed`.

## 8. GPU orchestration

### Add DGX machines
Each DGX runs the node agent (`deploy/agent/install-agent.sh`, or the DaemonSet on Kubernetes) with `AIF_AGENT_BOOTSTRAP` equal to the server's `AIF_AGENT_BOOTSTRAP_TOKEN`. The machine, its GPUs, MIG profiles and instances appear on **GPU infrastructure** within a minute. Nothing about the fleet is configured by hand.

### Daily operations (GPU infrastructure page)
- **Live overview** (WebSocket): machines online, GPUs, free GPUs, MIG slices allocated, exclusive allocations, offline GPUs, active users and waiting requests.
- **Drain / Resume** a machine before maintenance: running sessions continue, new ones go elsewhere. A machine whose agent stops reporting for 60 s is marked offline automatically and receives no work.
- **Allocation map**: every GPU, its slices and who holds them. **Enable MIG / Change MIG layout** on a GPU with no allocation; the agent applies it and the new slices appear on the next report.
- **Active sessions**: stop (terminate) any session, or exempt it from idle shutdown.
- **Background services**: health of the scheduler, provisioner, idle engine, metering, notifications and monitoring.

### Policies (GPU policies page)
- **Quotas** per user: total and monthly GPU-hours, active sessions, GPUs and hours per session, allowed allocation kinds. Faculty can set quotas for students in their own projects, up to their own limits.
- **Idle shutdown**: timeout (30 min), GPU threshold (5 %), grace (5 min), activity windows, checkpoint grace, on/off.
- **Scheduling**: queue order, placement, multi-node, maximum wait.
- **Environment registry**: change an image tag, disable an environment, register an approved custom image. Build the three custom images with `deploy/images/build.sh`.
- **Billing rates and MIG weights**: credits per hour by allocation kind, GPU model, MIG profile and role; the share of a GPU each MIG profile counts as.

### Reports
**Usage & billing → All usage**: month, grouping (user, project, department, GPU model, environment, allocation, role, machine, month), daily GPU-hours, idle versus active hours, CSV and Excel export.

### Roles
The Super Administrator can edit each role's permissions and scheduling priority (`POST /api/admin/roles/{name}`). Permissions: `gpu.request`, `sessions.own`, `sessions.all`, `usage.own`, `usage.project`, `usage.all`, `quotas.allocate`, `quotas.manage`, `infra.manage`, `environments.manage`, `policies.manage`, plus the training-platform ones.

### Monitoring stack
`docker compose --profile monitoring up -d` starts Prometheus (scraping `/metrics` and the DCGM exporters listed in `dcgm-targets.yml`) and Grafana with the *AI Factory GPU fleet* dashboard (localhost:3000).
