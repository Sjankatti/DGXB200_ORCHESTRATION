# API reference

The full, interactive reference is at `/api/docs` on any running AI Factory (OpenAPI 3, generated from the code); the same schema is saved in [openapi.json](openapi.json). Authenticate with `Authorization: Bearer <token from /api/auth/login>` or `X-API-Key`.

## GPU orchestration endpoints

| Method and path | Who | Purpose |
|---|---|---|
| POST /api/auth/login | anyone | token (and the HttpOnly cookie the session proxy uses) |
| GET /api/users/profile, /api/users/quota | signed in | profile; quota and what is left |
| GET /api/gpus | signed in | every GPU and MIG slice (UUIDs and holders for administrators only) |
| GET /api/gpus/availability | signed in | per-machine free whole GPUs and MIG slices, status |
| GET /api/gpus/mig-profiles | signed in | profiles discovered per GPU model, with metering weights |
| GET /api/gpus/recommend?workload= | signed in | suggested allocation for a workload, and whether it is free now |
| POST /api/gpu/request (= /api/instances/create) | gpu.request | request; queues, allocates and provisions |
| GET /api/gpu/sessions, /api/gpu/session/{id or code} (= /api/instances/{id}) | owner, admins, project faculty | session with devices, links, live usage |
| POST /api/gpu/release (= /api/instances/stop), /api/instances/restart, /api/instances/extend | owner, admins | lifecycle |
| GET /api/gpu/session/{code}/metrics | owner, admins | GPU readings for the session's devices |
| POST /api/gpu/session/{code}/jobs[/{id}] | the session (X-AIF-Session-Token) | register, ping or finish a job so idle shutdown leaves it alone |
| GET/POST /api/environments, GET/PATCH /api/environments/{id}, POST /api/admin/environment/register | read: all; write: environments.manage | registry |
| GET /api/usage/me, /api/usage/project/{id}, /api/usage/department/{name}, /api/usage/admin | own / project faculty / usage.all | reports; `month`, `group_by`, `format=csv|xlsx` |
| GET /api/monitoring/gpus, /sessions, /dgx, /history; WS /api/ws/monitoring | sessions.all | live monitoring |
| GET /metrics | Prometheus (optional bearer `AIF_METRICS_TOKEN`) | fleet gauges |
| POST /api/admin/mig/configure, GET /api/admin/mig/requests | infra.manage | MIG layouts (idle GPUs only) |
| POST /api/admin/quotas | quotas.manage; faculty for their students | quotas |
| GET /api/admin/policies; POST /api/admin/idle-policy, /scheduling-policy, /infra-policy | policies.manage | settings |
| POST /api/admin/machines/{id}?schedulable= | infra.manage | drain or resume a machine |
| POST /api/admin/sessions/{code}/exempt | policies.manage | idle exemption |
| GET/POST /api/admin/billing-rates, POST /api/admin/mig-profiles/{id}?weight= | usage.all / policies.manage | rates and weights |
| GET/POST /api/admin/roles[/{name}] | users.manage / Super Administrator | role permissions |
| GET /api/admin/services | infra.manage | background service health |
| GET /api/notifications, POST /api/notifications/read | signed in | notifications |
| POST /api/agents/register, /heartbeat, /report; GET /api/agents/work | node agents (bootstrap, then node token) | agent protocol |
| GET /api/sessions/proxy-auth | NGINX only | owner check for /session/ |
