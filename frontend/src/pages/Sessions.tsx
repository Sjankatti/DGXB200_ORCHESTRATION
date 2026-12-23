import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ALLOC, api, fmtDate, gb, post } from "../api";
import { Card, Empty, ErrorBox, SimBadge, Stat, StatusPill, useAsync, usePoll } from "../components/ui";

function Metrics({ code }: { code: string }) {
  const { data } = useAsync(() => api<any[]>(`/api/gpu/session/${code}/metrics?minutes=60`), [code]);
  if (!data?.length) return <p className="muted">No GPU readings yet.</p>;
  const rows = data.filter(d => d.device === 0).map(d => ({ ...d, t: new Date(d.time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) }));
  return <ResponsiveContainer width="100%" height={160}><LineChart data={rows}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="t" minTickGap={30} />
    <YAxis domain={[0, 100]} unit="%" /><Tooltip /><Line dataKey="utilization" name="GPU %" stroke="#76b900" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer>;
}

export function SessionCard({ s, onChange, admin = false }: { s: any; onChange: () => void; admin?: boolean }) {
  const [err, setErr] = useState<string | null>(null);
  const [show, setShow] = useState(false);
  const act = (path: string, body: any = {}) => post(path, { session_id: s.id, ...body }).then(onChange).catch(e => setErr(e.message));
  const live = s.status === "running";
  return (
    <Card title={<span>{s.code} <StatusPill s={s.status} /> {s.simulated && <SimBadge />}</span>}
      right={<span className="muted">{s.machine || "waiting for a GPU"}</span>}>
      <dl className="grid sm:grid-cols-2 lg:grid-cols-4 gap-x-6 gap-y-2 text-sm">
        <div><dt className="muted">GPU</dt><dd>{s.devices.length ? s.devices.map((d: any, i: number) => <div key={i}>{d.kind === "cpu" ? "CPU only" : `${d.gpu} #${d.gpu_index}${d.mig_profile ? ` · MIG ${d.mig_profile}` : ""} · ${gb(d.memory_mb)}`}</div>) : "–"}</dd></div>
        <div><dt className="muted">Allocation</dt><dd>{ALLOC[s.allocation_type]}</dd></div>
        <div><dt className="muted">Environment</dt><dd>{s.environment}</dd></div>
        <div><dt className="muted">{admin ? "User" : "Workload"}</dt><dd>{admin ? s.user : s.workload_type}</dd></div>
        <div><dt className="muted">Started</dt><dd>{fmtDate(s.started_at)}</dd></div>
        <div><dt className="muted">Expires</dt><dd>{fmtDate(s.expires_at)}</dd></div>
        <div><dt className="muted">GPU now</dt><dd>{s.devices.map((d: any) => d.utilization == null ? "–" : `${Math.round(d.utilization)}%`).join(", ") || "–"}</dd></div>
        <div><dt className="muted">Usage so far</dt><dd>{s.usage ? `${s.usage.gpu_hours.toFixed(2)} GPU-h · ${s.usage.credits.toFixed(2)} credits` : "–"}</dd></div>
      </dl>
      <p className="text-sm mt-2">{s.message}{s.container_message ? ` ${s.container_message}` : ""}</p>
      {s.stop_at && <p className="text-sm text-amber-800 bg-amber-50 rounded p-2 mt-2">Idle: stops at {fmtDate(s.stop_at)} unless you use it.</p>}
      {s.links && <p className="text-sm mt-2">JupyterLab: <a className="underline font-mono" href={s.links.jupyter} target="_blank" rel="noreferrer">{location.origin}{s.links.jupyter}</a></p>}
      <ErrorBox error={err} />
      <div className="flex flex-wrap gap-2 mt-3">
        {s.links && <a className="btn-primary" href={s.links.jupyter} target="_blank" rel="noreferrer">Open JupyterLab</a>}
        {s.links && (s.links.vscode ? <a className="btn" href={s.links.vscode} target="_blank" rel="noreferrer">Open VS Code</a> :
          <button className="btn opacity-50" disabled title="This environment has no VS Code server; choose PyTorch + VS Code">Open VS Code</button>)}
        {s.links && <a className="btn" href={s.links.terminal} target="_blank" rel="noreferrer">Open Terminal</a>}
        {live && <button className="btn" onClick={() => act("/api/instances/restart")}>Restart</button>}
        {live && <button className="btn" onClick={() => act("/api/instances/extend", { hours: 1 })}>Extend 1 hour</button>}
        {live && <button className="btn" onClick={() => setShow(!show)}>{show ? "Hide" : "View"} GPU metrics</button>}
        {["pending", "allocated", "provisioning", "running"].includes(s.status) &&
          <button className="btn-danger" onClick={() => confirm(`Stop ${s.code} and release its GPU? Files in /workspace are kept.`) && act("/api/instances/stop")}>{s.status === "pending" ? "Cancel request" : "Stop and release GPU"}</button>}
        {admin && live && <button className="btn" onClick={() => post(`/api/admin/sessions/${s.code}/exempt?exempt=${!s.idle_exempt}`).then(onChange)}>{s.idle_exempt ? "Remove idle exemption" : "Exempt from idle shutdown"}</button>}
      </div>
      {show && <div className="mt-3"><Metrics code={s.code} /></div>}
    </Card>
  );
}

export default function Sessions() {
  const [q] = useSearchParams();
  const [list, setList] = useState<any[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = () => api<any[]>("/api/gpu/sessions").then(setList).catch(e => setErr(e.message));
  usePoll(load, 4000, []);
  const quota = useAsync(() => api("/api/users/quota"), [list?.length]);
  const notes = useAsync(() => api<any[]>("/api/notifications"), [list?.map(s => s.status).join()]);
  const active = list?.filter(s => ["pending", "allocated", "provisioning", "running", "stopping"].includes(s.status)) || [];
  const past = list?.filter(s => !active.includes(s)) || [];
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3"><div><h1 className="h1">My GPU sessions</h1>
        <p className="muted">Your environments, their GPUs and what they have used.{q.get("new") ? ` Request ${q.get("new")} submitted.` : ""}</p></div>
        <Link to="/gpu/request" className="btn-primary">Request GPU</Link></div>
      {quota.data && <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <Stat label="GPU-hours left" value={quota.data.gpu_hours_remaining.toFixed(1)} hint={`of ${quota.data.gpu_hours_quota}`} accent />
        <Stat label="This month" value={`${quota.data.month_gpu_hours.toFixed(2)} h`} hint={quota.data.monthly_gpu_hours ? `limit ${quota.data.monthly_gpu_hours} h` : "no monthly limit"} />
        <Stat label="Active sessions" value={`${quota.data.active_sessions} / ${quota.data.max_active_sessions}`} />
        <Stat label="Per session" value={`${quota.data.max_gpus_per_session} GPU · ${quota.data.max_session_hours} h`} /></div>}
      <ErrorBox error={err} />
      {active.length ? active.map(s => <SessionCard key={s.id} s={s} onChange={load} />) : list && <Card><Empty>No active session. <Link className="underline" to="/gpu/request">Request a GPU</Link>.</Empty></Card>}
      <div className="grid xl:grid-cols-3 gap-4">
        <Card title="Previous sessions" className="xl:col-span-2">{past.length ? <div className="overflow-x-auto"><table className="table"><thead><tr><th>Session</th><th>GPU</th><th>Environment</th><th>Ran</th><th>Ended</th><th>Reason</th></tr></thead><tbody>
          {past.map(s => <tr key={s.id}><td>{s.code} <StatusPill s={s.status} /></td><td className="text-xs">{s.devices.map((d: any) => d.kind === "cpu" ? "CPU" : `${d.mig_profile || "GPU"} #${d.gpu_index}`).join(", ") || "–"}</td>
            <td>{s.environment}</td><td>{s.started_at && s.ended_at ? `${((new Date(s.ended_at).getTime() - new Date(s.started_at).getTime()) / 36e5).toFixed(2)} h` : "–"}</td><td className="text-xs">{fmtDate(s.ended_at)}</td><td className="text-xs">{s.stop_reason || s.message}</td></tr>)}
        </tbody></table></div> : <Empty>None yet.</Empty>}</Card>
        <Card title="Notifications" right={<button className="btn" onClick={() => post("/api/notifications/read").then(notes.reload)}>Mark read</button>}>
          {notes.data?.length ? <ul className="space-y-2">{notes.data.map(n => <li key={n.id} className={`text-sm rounded p-2 ${n.read ? "bg-gray-50" : "bg-brand-soft"}`}>
            <b>{n.title}</b><div>{n.body}</div><div className="muted">{fmtDate(n.created_at)}</div></li>)}</ul> : <Empty>Nothing yet.</Empty>}</Card>
      </div>
    </div>
  );
}
