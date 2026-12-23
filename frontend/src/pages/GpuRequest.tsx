import { FormEvent, useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ALLOC, api, gb, post, Project } from "../api";
import { Card, ErrorBox, Field, SimBadge, StatusPill, useAsync } from "../components/ui";

export function Availability({ compact = false }: { compact?: boolean }) {
  const { data, error } = useAsync(() => api<any[]>("/api/gpus/availability"), []);
  return (
    <Card title="GPU availability" right={<span className="muted">Live from the DGX nodes</span>}>
      <ErrorBox error={error} />
      <div className="overflow-x-auto"><table className="table"><thead><tr><th>DGX machine</th><th>GPU model</th><th>GPU memory</th>
        <th>Whole GPUs free</th>{!compact && <th>MIG slices free</th>}<th>Status</th></tr></thead><tbody>
        {data?.map(r => <tr key={r.machine_id}><td className="font-medium">{r.machine} {r.simulated && <SimBadge />}</td><td>{r.gpu_model}</td>
          <td>{gb(r.gpu_memory_mb)}</td><td>{r.exclusive_free} / {r.exclusive_total}</td>
          {!compact && <td className="text-xs">{r.mig_profiles.length ? r.mig_profiles.map((p: any) => `${p.profile}: ${p.free}/${p.total}`).join(" · ") : "–"}</td>}
          <td><StatusPill s={r.status === "Available" ? "available" : r.status === "Offline" ? "offline" : r.status === "Draining" ? "draining" : "provisioning"} /> <span className="text-xs">{r.status}</span></td></tr>)}
        {data?.length === 0 && <tr><td colSpan={6} className="muted">No DGX machine has reported yet. Start the node agent (see the installation guide).</td></tr>}
      </tbody></table></div>
    </Card>
  );
}

export default function GpuRequest() {
  const nav = useNavigate();
  const workloads = useAsync(() => api<string[]>("/api/gpus/workloads"), []);
  const envs = useAsync(() => api<any[]>("/api/environments"), []);
  const quota = useAsync(() => api("/api/users/quota"), []);
  const avail = useAsync(() => api<any[]>("/api/gpus/availability"), []);
  const projects = useAsync(() => api<Project[]>("/api/projects"), []);
  const [f, setF] = useState<any>({ workload_type: "Deep Learning", allocation_type: "mig", gpu_count: 2, mig_profile: "", min_memory_gb: "",
    gpu_model: "", duration_hours: 4, environment_id: "", project_id: "", notes: "" });
  const [rec, setRec] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (k: string) => (e: any) => setF({ ...f, [k]: e.target.value });
  useEffect(() => { api(`/api/gpus/recommend?workload=${encodeURIComponent(f.workload_type)}`).then(r => { setRec(r);
    setF((x: any) => ({ ...x, allocation_type: quota.data?.allowed_allocations?.includes(r.allocation_type) ? r.allocation_type : x.allocation_type,
      min_memory_gb: r.allocation_type === "mig" ? r.min_memory_gb : "" })); }).catch(() => {}); }, [f.workload_type, quota.data]); // eslint-disable-line
  useEffect(() => { if (envs.data?.length && !f.environment_id) {
    const e = envs.data.find(e => e.workloads.includes(f.workload_type)) || envs.data[0]; setF((x: any) => ({ ...x, environment_id: String(e.id) })); } }, [envs.data]); // eslint-disable-line
  const profiles = useMemo(() => {
    const m: Record<string, { profile: string; memory_mb: number; free: number }> = {};
    avail.data?.forEach(r => r.mig_profiles.forEach((p: any) => { m[p.profile] = { profile: p.profile, memory_mb: p.memory_mb, free: (m[p.profile]?.free || 0) + p.free }; }));
    return Object.values(m).sort((a, b) => a.memory_mb - b.memory_mb);
  }, [avail.data]);
  const models = useMemo(() => Array.from(new Set((avail.data || []).flatMap(r => r.gpu_model.split(", ")).filter((x: string) => x && x !== "-"))), [avail.data]);
  const allowed: string[] = quota.data?.allowed_allocations || [];
  const env = envs.data?.find(e => String(e.id) === String(f.environment_id));
  async function submit(e: FormEvent) {
    e.preventDefault(); setErr(null); setBusy(true);
    try {
      const body: any = { ...f, environment_id: +f.environment_id, project_id: f.project_id ? +f.project_id : null, duration_hours: +f.duration_hours,
        gpu_count: ["multi", "distributed"].includes(f.allocation_type) ? +f.gpu_count : 1,
        mig_profile: f.allocation_type === "mig" && f.mig_profile ? f.mig_profile : null,
        min_memory_gb: f.min_memory_gb === "" ? null : +f.min_memory_gb, gpu_model: f.gpu_model || null };
      const s = await post("/api/gpu/request", body);
      nav(`/sessions?new=${s.code}`);
    } catch (x: any) { setErr(x.message); } finally { setBusy(false); }
  }
  return (
    <div className="space-y-6">
      <div><h1 className="h1">Request a GPU</h1><p className="muted">Pick what you want to do; AI Factory finds a free GPU or MIG slice on a DGX, starts your environment and gives you JupyterLab.</p></div>
      <Availability />
      <form onSubmit={submit} className="grid xl:grid-cols-3 gap-4">
        <Card title="1. Workload" className="xl:col-span-1">
          <Field label="What will you run?" htmlFor="wt"><select id="wt" className="input" value={f.workload_type} onChange={set("workload_type")}>
            {workloads.data?.map(w => <option key={w}>{w}</option>)}</select></Field>
          {rec && <p className="text-sm mt-3 rounded-lg bg-brand-soft p-3">Recommended: <b>{ALLOC[rec.allocation_type]}</b>{rec.mig_profile ? ` (${rec.mig_profile})` : ""} with about {rec.min_memory_gb} GB. {rec.reason} {rec.available_now ? "Available now." : "Nothing matching is free right now; your request will wait in the queue."}</p>}
          <div className="mt-4 space-y-2"><Field label="Environment" htmlFor="en"><select id="en" className="input" value={f.environment_id} onChange={set("environment_id")} required>
            {envs.data?.map(e => <option key={e.id} value={e.id}>{e.name}</option>)}</select></Field>
            {env && <div className="text-xs text-gray-600 space-y-1"><div>{env.description}</div><div className="font-mono break-all">{env.image}</div>
              <div>{env.packages.join(" · ")}</div><div>GPUs: {env.gpu_compat} · CUDA: {env.cuda_compat}</div></div>}</div>
        </Card>
        <Card title="2. GPU allocation" className="xl:col-span-2">
          <div className="grid md:grid-cols-5 gap-2 mb-4" role="radiogroup" aria-label="Allocation type">
            {Object.entries(ALLOC).map(([k, v]) => <button type="button" key={k} disabled={!allowed.includes(k)} role="radio" aria-checked={f.allocation_type === k}
              onClick={() => setF({ ...f, allocation_type: k })} className={`btn text-left h-auto py-3 ${f.allocation_type === k ? "border-brand bg-brand-soft" : ""} ${!allowed.includes(k) ? "opacity-40" : ""}`}>
              <span className="text-sm font-medium">{v}</span></button>)}
          </div>
          <div className="grid md:grid-cols-3 gap-3">
            {f.allocation_type === "mig" && <Field label="MIG profile" htmlFor="mp"><select id="mp" className="input" value={f.mig_profile} onChange={set("mig_profile")}>
              <option value="">Smallest that fits the memory below</option>{profiles.map(p => <option key={p.profile} value={p.profile}>{p.profile} ({gb(p.memory_mb)}) · {p.free} free</option>)}</select></Field>}
            {["multi", "distributed"].includes(f.allocation_type) && <Field label="Number of GPUs" htmlFor="gc"><input id="gc" className="input" type="number" min={2} max={quota.data?.max_gpus_per_session || 8} value={f.gpu_count} onChange={set("gpu_count")} /></Field>}
            {f.allocation_type !== "cpu" && <Field label="Minimum GPU memory (GB)" htmlFor="mm"><input id="mm" className="input" type="number" min={0} step="any" value={f.min_memory_gb} onChange={set("min_memory_gb")} placeholder="Any" /></Field>}
            {f.allocation_type !== "cpu" && <Field label="GPU model" htmlFor="gm"><select id="gm" className="input" value={f.gpu_model} onChange={set("gpu_model")}><option value="">Any</option>{models.map(m => <option key={m}>{m}</option>)}</select></Field>}
            <Field label="Session length (hours)" htmlFor="du"><input id="du" className="input" type="number" min={0.5} step={0.5} max={quota.data?.max_session_hours || 8} value={f.duration_hours} onChange={set("duration_hours")} /></Field>
            <Field label="Project (for usage reports)" htmlFor="pj"><select id="pj" className="input" value={f.project_id} onChange={set("project_id")}><option value="">None</option>{projects.data?.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></Field>
          </div>
          {f.allocation_type === "distributed" && <p className="muted mt-2">Spans nodes only if an administrator has enabled multi-node training (RDMA networking); otherwise all GPUs come from one DGX.</p>}
          {quota.data && <p className="muted mt-3">Your quota: {quota.data.gpu_hours_remaining.toFixed(1)} GPU-hours left of {quota.data.gpu_hours_quota}, up to {quota.data.max_gpus_per_session} GPU(s) and {quota.data.max_session_hours} h per session, {quota.data.active_sessions}/{quota.data.max_active_sessions} sessions active. Idle sessions stop after 30 minutes without GPU work, a running job, notebook execution or your activity.</p>}
          <ErrorBox error={err} />
          <button className="btn-primary mt-3" disabled={busy || !allowed.length}>{busy ? "Requesting…" : "Request GPU and start environment"}</button>
        </Card>
      </form>
    </div>
  );
}
