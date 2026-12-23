import { FormEvent, useState } from "react";
import { api, isAdmin, patch, post, User } from "../api";
import { Card, ErrorBox, Field, useAsync } from "../components/ui";
import { useAuth } from "../main";

function PolicyForm({ k, title, help, value, onSaved }: { k: string; title: string; help: Record<string, string>; value: any; onSaved: () => void }) {
  const [v, setV] = useState<any>(value);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const path = { idle: "/api/admin/idle-policy", scheduling: "/api/admin/scheduling-policy", infra: "/api/admin/infra-policy" }[k]!;
  const save = (e: FormEvent) => { e.preventDefault(); post(path, v).then(() => { setMsg("Saved."); setErr(null); onSaved(); }).catch(x => setErr(x.message)); };
  return <Card title={title}><form onSubmit={save} className="grid sm:grid-cols-2 gap-3">
    {Object.entries(v).filter(([, x]) => typeof x !== "object").map(([name, x]) => <Field key={name} label={help[name] || name} htmlFor={`${k}-${name}`}>
      {typeof x === "boolean" ? <input id={`${k}-${name}`} type="checkbox" checked={x as boolean} onChange={e => setV({ ...v, [name]: e.target.checked })} />
        : name === "queue_order" ? <select id={`${k}-${name}`} className="input" value={x as string} onChange={e => setV({ ...v, [name]: e.target.value })}>
          {["fcfs", "priority", "faculty_priority", "research_priority"].map(o => <option key={o}>{o}</option>)}</select>
        : name === "placement" ? <select id={`${k}-${name}`} className="input" value={x as string} onChange={e => setV({ ...v, [name]: e.target.value })}>
          {["best_fit", "availability"].map(o => <option key={o}>{o}</option>)}</select>
        : <input id={`${k}-${name}`} className="input" type="number" step="any" min={0} value={x as number} onChange={e => setV({ ...v, [name]: +e.target.value })} />}
    </Field>)}
    <div className="sm:col-span-2"><ErrorBox error={err} />{msg && <span className="text-sm text-green-700 mr-3">{msg}</span>}<button className="btn-primary">Save</button></div>
  </form></Card>;
}

const IDLE_HELP: Record<string, string> = { timeout_min: "Idle minutes before shutdown starts", gpu_util_threshold: "GPU % below which a GPU counts as idle",
  grace_min: "Warning period before the stop (minutes)", interaction_window_min: "User or kernel activity counts as current for (minutes)",
  inference_window_min: "An inference job is active if it served a request within (minutes)", job_heartbeat_min: "A registered training job must ping within (minutes)",
  check_kernels: "Running notebook kernels keep a session alive", check_interaction: "User activity keeps a session alive",
  checkpoint_timeout_s: "Shutdown grace for checkpointing (seconds)", enabled: "Idle shutdown enabled" };
const SCH_HELP: Record<string, string> = { queue_order: "Queue order", placement: "Placement (best fit packs, availability spreads)",
  multi_node_enabled: "Allow distributed training across DGX nodes (needs RDMA/NCCL)", max_wait_min: "Reject requests waiting longer than (minutes)" };
const INFRA_HELP: Record<string, string> = { heartbeat_timeout_s: "Machine counts as offline after (seconds without a report)",
  metrics_retention_days: "Keep GPU metrics for (days)", session_expiry_warning_min: "Warn before a session's time limit (minutes)" };

function Quotas() {
  const users = useAsync(() => api<User[]>("/api/users"), []);
  const [f, setF] = useState<any>({ user_id: "", gpu_quota_hours: "", max_active_sessions: "", max_gpus_per_session: "", max_session_hours: "", monthly_gpu_hours: "", allowed: [] as string[] });
  const [err, setErr] = useState<string | null>(null);
  const [ok, setOk] = useState<string | null>(null);
  const submit = (e: FormEvent) => { e.preventDefault(); const b: any = { user_id: +f.user_id };
    for (const k of ["gpu_quota_hours", "max_active_sessions", "max_gpus_per_session", "max_session_hours", "monthly_gpu_hours"]) if (f[k] !== "") b[k] = +f[k];
    if (f.allowed.length) b.allowed_allocations = f.allowed;
    post("/api/admin/quotas", b).then(r => { setOk(`Saved: ${JSON.stringify(r.quota)}`); setErr(null); }).catch(x => { setErr(x.message); setOk(null); }); };
  return <Card title="GPU quotas"><p className="muted mb-3">Administrators set any user's quota. Faculty can grant students in their own projects up to their own limits.</p>
    <form onSubmit={submit} className="grid sm:grid-cols-3 gap-3">
      <Field label="User" htmlFor="qu"><select id="qu" className="input" required value={f.user_id} onChange={e => setF({ ...f, user_id: e.target.value })}><option value="">Choose…</option>
        {users.data?.map(u => <option key={u.id} value={u.id}>{u.full_name} ({u.email})</option>)}</select></Field>
      {[["gpu_quota_hours", "Total GPU-hours"], ["monthly_gpu_hours", "GPU-hours per month"], ["max_active_sessions", "Active sessions"], ["max_gpus_per_session", "GPUs per session"], ["max_session_hours", "Hours per session"]].map(([k, l]) =>
        <Field key={k} label={l} htmlFor={`q${k}`}><input id={`q${k}`} className="input" type="number" min={0} step="any" value={f[k]} onChange={e => setF({ ...f, [k]: e.target.value })} placeholder="unchanged" /></Field>)}
      <fieldset className="sm:col-span-3"><legend className="label">Allowed allocations (leave all unticked to keep)</legend><div className="flex flex-wrap gap-3 text-sm">
        {["mig", "exclusive", "multi", "distributed", "cpu"].map(k => <label key={k} className="flex gap-1"><input type="checkbox" checked={f.allowed.includes(k)}
          onChange={e => setF({ ...f, allowed: e.target.checked ? [...f.allowed, k] : f.allowed.filter((x: string) => x !== k) })} />{k}</label>)}</div></fieldset>
      <div className="sm:col-span-3"><ErrorBox error={err} />{ok && <p className="text-sm text-green-700">{ok}</p>}<button className="btn-primary">Save quota</button></div>
    </form></Card>;
}

function Environments() {
  const envs = useAsync(() => api<any[]>("/api/environments?all=true"), []);
  const [f, setF] = useState<any>({ key: "", name: "", image: "", description: "", packages: "" });
  const [err, setErr] = useState<string | null>(null);
  const add = (e: FormEvent) => { e.preventDefault(); post("/api/admin/environment/register", { ...f, packages: f.packages.split(",").map((s: string) => s.trim()).filter(Boolean) })
    .then(() => { envs.reload(); setF({ key: "", name: "", image: "", description: "", packages: "" }); setErr(null); }).catch(x => setErr(x.message)); };
  return <Card title="Environment registry"><div className="overflow-x-auto"><table className="table"><thead><tr><th>Environment</th><th>Image</th><th>Framework</th><th>Enabled</th></tr></thead><tbody>
    {envs.data?.map(e => <tr key={e.id}><td><b>{e.name}</b>{e.custom && <span className="pill bg-gray-100 ml-1">custom</span>}<div className="muted text-xs">{e.packages.join(", ")}</div></td>
      <td><input className="input font-mono text-xs" defaultValue={e.image} onBlur={ev => ev.target.value !== e.image && patch(`/api/environments/${e.id}`, { image: ev.target.value }).then(envs.reload).catch(x => setErr(x.message))} aria-label={`${e.name} image`} /></td>
      <td className="text-xs">{e.framework_version}<div className="muted">{e.cuda_compat}</div></td>
      <td><input type="checkbox" checked={e.enabled} onChange={ev => patch(`/api/environments/${e.id}`, { enabled: ev.target.checked }).then(envs.reload)} aria-label={`${e.name} enabled`} /></td></tr>)}
  </tbody></table></div>
    <form onSubmit={add} className="grid sm:grid-cols-5 gap-2 mt-4"><input className="input" placeholder="key (my-env)" required value={f.key} onChange={e => setF({ ...f, key: e.target.value })} />
      <input className="input" placeholder="Name" required value={f.name} onChange={e => setF({ ...f, name: e.target.value })} />
      <input className="input font-mono" placeholder="registry/image:tag" required value={f.image} onChange={e => setF({ ...f, image: e.target.value })} />
      <input className="input" placeholder="Packages, comma-separated" value={f.packages} onChange={e => setF({ ...f, packages: e.target.value })} />
      <button className="btn-primary">Register approved image</button></form><ErrorBox error={err} /></Card>;
}

function Rates() {
  const rates = useAsync(() => api<any[]>("/api/admin/billing-rates"), []);
  const profiles = useAsync(() => api<any[]>("/api/gpus/mig-profiles"), []);
  const [f, setF] = useState<any>({ kind: "exclusive", gpu_model: "*", mig_profile: "", role: "*", credits_per_hour: 1 });
  const [err, setErr] = useState<string | null>(null);
  return <Card title="Billing rates and MIG weights"><p className="muted mb-2">Credits per allocated hour. Without a MIG rate, a slice costs the exclusive rate times its weight.</p>
    <table className="table"><thead><tr><th>Kind</th><th>GPU model</th><th>MIG profile</th><th>Role</th><th>Credits / hour</th></tr></thead><tbody>
      {rates.data?.map(r => <tr key={r.id}><td>{r.kind}</td><td>{r.gpu_model}</td><td>{r.mig_profile || "–"}</td><td>{r.role}</td><td>{r.credits_per_hour}</td></tr>)}</tbody></table>
    <form className="flex flex-wrap gap-2 mt-3" onSubmit={e => { e.preventDefault(); post("/api/admin/billing-rates", { ...f, credits_per_hour: +f.credits_per_hour }).then(() => { rates.reload(); setErr(null); }).catch(x => setErr(x.message)); }}>
      <select className="input w-36" value={f.kind} onChange={e => setF({ ...f, kind: e.target.value })} aria-label="Kind">{["exclusive", "mig", "cpu"].map(k => <option key={k}>{k}</option>)}</select>
      <input className="input w-40" value={f.gpu_model} onChange={e => setF({ ...f, gpu_model: e.target.value })} aria-label="GPU model" />
      <input className="input w-32" placeholder="profile" value={f.mig_profile} onChange={e => setF({ ...f, mig_profile: e.target.value })} aria-label="MIG profile" />
      <input className="input w-32" value={f.role} onChange={e => setF({ ...f, role: e.target.value })} aria-label="Role" />
      <input className="input w-28" type="number" step="any" min={0} value={f.credits_per_hour} onChange={e => setF({ ...f, credits_per_hour: e.target.value })} aria-label="Credits per hour" />
      <button className="btn-primary">Save rate</button></form><ErrorBox error={err} />
    <h3 className="font-semibold mt-5 mb-2">MIG profile weights (share of a whole GPU)</h3>
    <table className="table"><thead><tr><th>GPU model</th><th>Profile</th><th>Slices</th><th>Memory</th><th>Weight</th></tr></thead><tbody>
      {profiles.data?.map(p => <tr key={p.id}><td>{p.gpu_model}</td><td>{p.name}</td><td>{p.slices}</td><td>{Math.round(p.memory_mb / 1024)} GB</td>
        <td><input className="input w-24" type="number" step="0.0001" min={0.0001} max={1} defaultValue={p.weight} aria-label={`${p.name} weight`}
          onBlur={e => +e.target.value !== p.weight && post(`/api/admin/mig-profiles/${p.id}?weight=${e.target.value}`).then(profiles.reload).catch(x => setErr(x.message))} /></td></tr>)}</tbody></table>
  </Card>;
}

export default function Policies() {
  const { user } = useAuth();
  const admin = isAdmin(user);
  const pol = useAsync(() => admin ? api("/api/admin/policies") : Promise.resolve(null), []);
  return <div className="space-y-6">
    <div><h1 className="h1">GPU policies</h1><p className="muted">Quotas, idle shutdown, scheduling, environments and rates.</p></div>
    <Quotas />
    {admin && pol.data && <div className="grid xl:grid-cols-2 gap-4">
      <PolicyForm k="idle" title="Idle shutdown" help={IDLE_HELP} value={pol.data.idle} onSaved={pol.reload} />
      <div className="space-y-4"><PolicyForm k="scheduling" title="Scheduling" help={SCH_HELP} value={pol.data.scheduling} onSaved={pol.reload} />
        <PolicyForm k="infra" title="Infrastructure" help={INFRA_HELP} value={pol.data.infra} onSaved={pol.reload} /></div></div>}
    {admin && <Environments />}
    {admin && <Rates />}
  </div>;
}
