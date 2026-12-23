# DSU AI Factory: GPU orchestration, provisioning, metering

AI Factory now works as the university's own GPU cloud on its NVIDIA DGX machines, in the spirit of NVIDIA Brev but on DSU hardware. A student, researcher or industry partner asks for a GPU in the browser; the platform finds a free GPU or MIG slice on some DGX, starts an isolated NGC environment with JupyterLab, meters the time, and stops and releases it when it sits idle. Nobody needs to know which machine, which GPU, Docker or CUDA.

Status: **built and tested in simulation; not yet run on DGX hardware.** Every function below is real code connected to NVML, Docker and the Kubernetes API, and runs end to end against a clearly labelled simulated fleet (see "What was verified").

## 1. Architecture

```mermaid
flowchart TB
  subgraph Users
    B[Browser: React app]
    NB[JupyterLab / VS Code / terminal tab]
  end
  B -->|HTTPS| PX[NGINX proxy]
  NB -->|/session/CODE/...| PX
  PX -->|/api| API[FastAPI API]
  PX -.->|auth_request: owner?| API
  PX -->|JupyterLab + websockets, token added| C1
  API --> DB[(PostgreSQL)]
  ORCH[Orchestrator services<br/>scheduler · provisioner · idle · metering · notifications · monitoring] --> DB
  ORCH -->|Pods, Services, Secrets, NetworkPolicies| K8S[Kubernetes API]
  subgraph DGX1[DGX machine 1..N]
    AG[Node agent<br/>NVML · Docker SDK · nvidia-smi] -->|heartbeat, reports| API
    AG -->|run / stop| C1[User container<br/>NGC image + JupyterLab<br/>only its GPU or MIG device]
    DCGM[DCGM exporter]
  end
  K8S --> C2[User pod<br/>nvidia.com/gpu or nvidia.com/mig-PROFILE]
  PROM[Prometheus] --> DCGM
  PROM --> API
  GRAF[Grafana] --> PROM
```

| Component | Where | What it does |
|---|---|---|
| Node agent (`app/orch/agent.py`) | every DGX (container or systemd; DaemonSet on Kubernetes) | Discovers hardware through NVML every 10 s; runs, restarts and stops user containers (Docker backend); applies MIG layouts with `nvidia-smi`; reports kernel and GPU activity per session |
| API (`app/routers/orch.py`) | central | Availability, requests, sessions, environments, usage, monitoring, admin, agent endpoints, nginx auth for `/session/` |
| Scheduler + allocation engine (`scheduler.py`) | orchestrator | Policy-ordered queue, best-fit placement, transactional reservation |
| Provisioner (`provision.py`) | orchestrator / agent | Builds the container spec; Kubernetes pods, Docker containers via the agent, or simulation |
| Idle engine (`idle.py`, `sessions.idle_tick`) | orchestrator | Composite idle detection, warning, grace period, stop, release |
| Metering (`metering.py`) | orchestrator | Usage records with two metering models and credits |
| Notifications (`notify.py`) | orchestrator | In-app, and e-mail when SMTP is set |
| Monitoring | orchestrator + API | Offline detection, metrics retention, `/metrics`, WebSocket live view, DCGM via Prometheus |
| Environment registry | API + DB | 10 approved environments seeded; admins register more |

Every service logs JSON lines, records a heartbeat in `service_status` (shown on the Infrastructure page) and answers `GET /` on its health port.

## 2. Request to JupyterLab

```mermaid
sequenceDiagram
  participant U as Student
  participant API
  participant S as Scheduler
  participant DB
  participant A as Node agent (DGX)
  U->>API: POST /api/gpu/request (workload, MIG 1g / exclusive / n GPUs, environment, hours)
  API->>API: role permission, quota (sessions, GPUs, hours, GPU-hours, month), environment approved
  API->>S: process queue
  S->>DB: snapshot: online + schedulable machines, available GPUs, MIG instances, active lock keys
  S->>S: plan(): smallest fitting MIG instance on the busiest GPU (best fit) or whole GPUs on one node
  S->>DB: BEGIN; lock GPU rows; INSERT gpu_allocations(lock_key=mig:UUID); COMMIT
  Note over DB: unique index on lock_key where ended_at IS NULL: a second holder is impossible
  S->>DB: container_instances (desired=running, spec, Jupyter token)
  A->>API: GET /api/agents/work
  A->>A: docker run image, device_requests=[MIG-UUID], uid 1000, cap_drop ALL, no-new-privileges, isolated network
  A->>API: report: running, upstream 10.x.x.x:port
  U->>API: Open JupyterLab (/session/DSU-GPU-0042/lab)
  API-->>U: via NGINX: owner check, token added, websockets proxied
```

## 3. MIG

- Discovery reads each GPU's MIG mode, its supported GPU-instance profiles (name, slices, memory, max count) and the MIG devices that exist, from NVML on that GPU. Nothing assumes that all GPUs offer the same profiles.
- A GPU in MIG mode offers only its MIG instances; a GPU outside MIG mode offers only the whole GPU. So a MIG slice and an exclusive allocation can never overlap.
- Layouts change only through **GPU infrastructure → Change MIG layout** (`POST /api/admin/mig/configure`). The request is refused while any instance on that GPU is allocated, the GPU is marked `reconfiguring` (the scheduler skips it), and the node agent applies it with `nvidia-smi mig` (or, on Kubernetes, the GPU Operator's MIG manager label). When the next heartbeat shows the new instances, the GPU is available again.
- Sizes are never arbitrary percentages: users choose a profile the hardware reports, or a minimum memory, and get the smallest reported instance that fits.
- On Kubernetes the pod requests `nvidia.com/mig-<profile>: 1` (GPU Operator, mixed strategy); the device plugin chooses the physical instance, and AI Factory's registry reserves capacity per profile.

## 4. Scheduling policies (GPU policies → Scheduling)

| Setting | Options |
|---|---|
| Queue order | `fcfs`, `priority` (role priority), `faculty_priority`, `research_priority` (research roles and per-project priority) |
| Placement | `best_fit` packs work onto busy GPUs and nodes so whole GPUs stay free and MIG does not fragment; `availability` spreads it |
| Multi-node | Distributed requests use several nodes only when `multi_node_enabled` is on (needs RDMA/NCCL networking); otherwise all GPUs come from one DGX |
| Waiting | Requests that cannot ever be met are rejected at once with the reason; others wait in the queue up to `max_wait_min` |

Offline machines (no heartbeat for `heartbeat_timeout_s`) and drained machines are never chosen. Training jobs from the Model Training Studio take the same `gpu:<UUID>` locks when their worker runs on a registered DGX, so a training job and a GPU session never share a GPU.

## 5. Idle shutdown

A session is idle only when **all** of these hold, continuously, for 30 minutes (configurable):

1. GPU utilisation of its devices below 5 %,
2. no compute process on its devices,
3. no registered training or inference job active,
4. no notebook kernel executing or recently active,
5. no user traffic through its session proxy recently.

Then the user is warned ("stops in 5 minutes"); if it is still idle after the grace period the container receives SIGTERM with a 60 s checkpoint grace, is removed, the GPU or MIG slice is released, the usage record is written, and the user is told the GPU was released. Any activity at any point resets the clock. Missing activity reports never count as idle. Administrators can exempt long-running sessions. Jobs register from inside the session:

```python
import os, requests
API = os.environ.get("AIF_API_URL", "https://ai-factory.dsu.edu.in")
code, tok = os.environ["AIF_SESSION"], os.environ["AIF_JUPYTER_TOKEN"]
h = {"X-AIF-Session-Token": tok}
job = requests.post(f"{API}/api/gpu/session/{code}/jobs", json={"name": "resnet50 run", "kind": "training"}, headers=h).json()
# ... every few minutes while training:  requests.post(f"{API}/api/gpu/session/{code}/jobs/{job['id']}", headers=h)
requests.post(f"{API}/api/gpu/session/{code}/jobs/{job['id']}?status=finished", headers=h)
```

## 6. Metering

| Model | Formula | Notes |
|---|---|---|
| A: allocation time | GPU-hours = allocated GPUs × hours; a MIG slice = profile-hours | what the user held, idle or not |
| B: weighted | units = share of a GPU × hours | MIG share = administrator-defined profile weight (default slices/7), 1.0 for a whole GPU |
| Credits | units × rate | rates per kind, GPU model, MIG profile and role; without a MIG rate, exclusive rate × weight |

Utilisation is stored for information (average and peak per session) and never scales the bill. Records are denormalised and kept after sessions or users are deleted. Reports group by user, project, department, GPU model, environment, allocation type, role, machine or month, and download as CSV or Excel. It is an internal chargeback/showback system, not a payment gateway.

## 7. Database (orchestration tables)

```mermaid
erDiagram
  users ||--o{ gpu_sessions : requests
  users ||--|| user_quotas : has
  roles ||--o{ users : "permissions by name"
  departments ||--o{ users : "by name"
  projects ||--o{ gpu_sessions : "charged to"
  dgx_machines ||--o{ gpu_devices : has
  gpu_devices ||--o{ mig_instances : "split into"
  mig_profiles ||--o{ mig_instances : "by gpu_model + name"
  gpu_sessions ||--o{ gpu_allocations : holds
  gpu_devices ||--o{ gpu_allocations : "exclusive"
  mig_instances ||--o{ gpu_allocations : "MIG"
  gpu_sessions ||--o{ container_instances : runs
  environments ||--o{ gpu_sessions : uses
  environments ||--o{ framework_versions : lists
  gpu_sessions ||--o{ inference_jobs : "registered jobs"
  gpu_sessions ||--o| usage_records : "metered as"
  billing_rates }o--o{ usage_records : prices
  gpu_devices ||--o{ gpu_metrics : samples
  users ||--o{ notifications : receives
  users ||--o{ audit_logs : "acts"
  gpu_devices ||--o{ mig_config_requests : "layout changes"
```

The 20 tables the specification names all exist (`training_jobs` and `audit_logs` were already there), plus `orch_settings`, `service_status` and `mig_config_requests`. Migration `0002_gpu_orchestration` adds them to an existing AI Factory database and rebuilds the unused single-node `gpu_devices` table; it was tested up, down and up again on SQLite with existing rows.

## 8. Security and multi-tenancy

| Requirement | How |
|---|---|
| Authentication, RBAC | JWT/API keys; 8 roles with permissions editable by the Super Administrator (`roles` table); every route checks a permission |
| SSO | Not built yet: put Keycloak or the university IdP in front (OIDC) is the next step; accounts are local today |
| GPU access isolation | Containers get only their device UUIDs (Docker `device_requests`) or the MIG resource (Kubernetes); CPU-only sessions get `NVIDIA_VISIBLE_DEVICES=void` |
| Container isolation | UID 1000, all capabilities dropped, `no-new-privileges`, never privileged, no host Docker socket, PID and memory limits, `/dev/shm` sized; Kubernetes: runAsNonRoot, seccomp RuntimeDefault, no service-account token |
| Network | Docker: dedicated bridge with inter-container traffic off, Jupyter published only on the node's internal address. Kubernetes: per-user namespace, NetworkPolicy admitting only the proxy namespace and blocking cluster CIDRs |
| Notebook access | `/session/<code>/` is proxied only after the API confirms the signed-in owner; the Jupyter token is injected by NGINX and never sent to the browser; the AI Factory cookie is stripped before the container (TEST 10) |
| Storage | `/workspace` per user (node path or per-namespace PVC); project folders only for project members |
| Approved images | Users choose only enabled, approved environments; only administrators register images |
| Host | Users never reach the DGX OS; only the node agent (privileged, administrators' component) talks to Docker and `nvidia-smi` |
| Audit | GPU requests, stops, restarts, extensions, quota and policy changes, MIG changes, role edits, access denials, agent registrations |
| Double booking | unique active `lock_key` index + row locks (TEST 2) |

Production advice: serve sessions from a separate host name (for example `sessions.ai-factory.dsu.edu.in`) so notebook pages never share an origin with the main app.

## 9. Simulation mode

`AIF_SIMULATE=true` adds `dgx-sim-01` and `dgx-sim-02` (8 × B200 each; GPU 0 as 7 × 1g.23gb, GPU 1 as 3g.90gb + 2 × 2g.45gb). They are `simulated` everywhere: badges in the UI, `"simulated": true` in the API, `driver: simulated`. Their "containers" start nothing; opening JupyterLab shows a page that says so. Administrators can set a simulated session's activity (`POST /api/admin/sim/sessions/{code}/activity`) to demonstrate idle shutdown.

## 10. What was verified

| Acceptance test | Automated test | Result |
|---|---|---|
| 1 Student requests a GPU, gets JupyterLab | `test_1_student_gets_gpu_and_jupyter` + browser run | pass (simulation) |
| 2 Simultaneous requests, no double allocation | `test_2_no_double_allocation_under_concurrency` (20 threads, 7 slices) | pass |
| 3 Exclusive GPU reserved | `test_3_exclusive_gpu_is_reserved` | pass |
| 4 MIG slice, only that device exposed | `test_4_mig_slice_exposes_only_that_device` | pass |
| 5 Idle 30 min: warn, stop, release | `test_5_idle_for_30_minutes_is_warned_then_stopped` | pass |
| 6 Low-utilisation training job not stopped | `test_6_registered_training_job_is_never_idle` | pass |
| 7 Faculty sees project usage | `test_7_and_8_usage_reports` | pass |
| 8 Monthly user/project/department reports | `test_7_and_8_usage_reports` (JSON, CSV, Excel) | pass |
| 9 Unavailable DGX is skipped | `test_9_offline_and_drained_machines_are_skipped` | pass |
| 10 Another user's notebook denied | `test_10_other_users_notebook_is_denied` | pass |

Also tested: queueing then allocation when a slice frees, quota and faculty-delegation limits, admin-only MIG changes refused on allocated GPUs, metering weights, monitoring/Prometheus/WebSocket, the node agent's full protocol (register, heartbeat, run, report, stop with checkpoint grace) with Docker and NVML faked, and the Kubernetes pod spec with a fake API client. 43 tests pass in total.

**Not verified here (needs the DGX):** real NVML/MIG readings on B200, `nvidia-smi mig` layout changes, real containers and JupyterLab through NGINX, the Kubernetes cluster path, DCGM. Image tags of the seeded environments are defaults to confirm on NGC.
