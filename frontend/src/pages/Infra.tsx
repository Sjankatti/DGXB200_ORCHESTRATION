import { useEffect, useState } from "react";
import { api, fmtDate, gb, post, token } from "../api";
import { Card, ErrorBox, SimBadge, Stat, StatusPill, useAsync, usePoll } from "../components/ui";
import { SessionCard } from "./Sessions";

function useLive() {
  const [snap, setSnap] = useState<any>(null);
  const [mode, setMode] = useState("connecting");
  useEffect(() => {
    let ws: WebSocket | null = null, stop = false, t: any;
    const open = () => {
      ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/ws/monitoring?token=${encodeURIComponent(token.get())}`);
      ws.onopen = () => setMode("live");
      ws.onmessage = e => setSnap(JSON.parse(e.data));
      ws.onclose = () => { setMode("reconnecting"); if (!stop) t = setTimeout(open, 3000); };
    };
    open();
    return () => { stop = true; clearTimeout(t); ws?.close(); };
  }, []);
  return { snap, mode };
}

function MigDialog({ g, onDone }: { g: any; onDone: () => void }) {
  const [layout, setLayout] = useState<string>(g.mig_instances.map((i: any) => i.profile).join(", ") || (g.supported_profiles[0] ? Array(1).fill(g.supported_profiles[0]).join(", ") : ""));
  const [err, setErr] = useState<string | null>(null);
  const send = (action: string) => post("/api/admin/mig/configure", { gpu_device_id: g.id, action, layout: action === "disable" ? [] : layout.split(",").map(s => s.trim()).filter(Boolean) })
    .then(onDone).catch(e => setErr(e.message));
  return <div className="mt-2 p-3 rounded-lg bg-gray-50 border text-sm space-y-2">
    <div>Supported here: <span className="font-mono">{g.supported_profiles.join(", ") || "none reported"}</span></div>
    <label className="label" htmlFor={`lay${g.id}`}>MIG layout (comma-separated profiles)</label>
    <input id={`lay${g.id}`} className="input font-mono" value={layout} onChange={e => setLayout(e.target.value)} />
    <ErrorBox error={err} />
    <div className="flex gap-2"><button className="btn-primary" onClick={() => send("layout")}>Apply layout</button>
      {g.mig_enabled && <button className="btn" onClick={() => send("disable")}>Disable MIG (whole GPU)</button>}</div>
    <p className="muted">Changes only on a GPU with no allocation; the node agent applies it and new slices appear on its next report.</p>
  </div>;
}

export default function Infra() {
  const { snap, mode } = useLive();
  const gpus = useAsync(() => api<any[]>("/api/gpus"), []);
  const dgx = useAsync(() => api<any[]>("/api/monitoring/dgx"), []);
  const services = useAsync(() => api<any[]>("/api/admin/services"), []);
  const sessions = useAsync(() => api<any[]>("/api/monitoring/sessions"), []);
  usePoll(() => { gpus.reload(); dgx.reload(); sessions.reload(); services.reload(); }, 8000, []);
  const [open, setOpen] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const o = snap?.overview;
  const byMachine: Record<string, any[]> = {};
  gpus.data?.forEach(g => (byMachine[g.machine] ||= []).push(g));
  return (
    <div className="space-y-6">
      <div><h1 className="h1">GPU infrastructure</h1><p className="muted">Every DGX, GPU and MIG slice that the node agents report. Live: <b>{mode}</b>.{o?.simulated && <> Some machines are <SimBadge />.</>}</p></div>
      {o && <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-8 gap-3">
        <Stat label="DGX machines" value={`${o.machines_online}/${o.machines}`} hint="online" /><Stat label="GPUs" value={o.gpus} />
        <Stat label="Whole GPUs free" value={o.gpus_available} accent /><Stat label="GPUs in MIG mode" value={o.gpus_mig_mode} />
        <Stat label="MIG slices allocated" value={`${o.mig_allocated}/${o.mig_instances}`} /><Stat label="Exclusive allocations" value={o.exclusive_allocated} />
        <Stat label="Offline GPUs" value={o.gpus_offline} /><Stat label="Active users" value={o.active_users} hint={`${o.active_sessions} sessions, ${o.pending_requests} waiting`} /></div>}
      <ErrorBox error={err} />
      <Card title="DGX machines"><div className="overflow-x-auto"><table className="table"><thead><tr><th>Machine</th><th>Backend</th><th>Status</th><th>GPUs</th><th>Driver / CUDA</th><th>Containers</th><th>Last report</th><th /></tr></thead><tbody>
        {dgx.data?.map(m => <tr key={m.id}><td className="font-medium">{m.hostname} {m.simulated && <SimBadge />}<div className="muted">{m.model}</div></td><td>{m.backend}</td>
          <td><StatusPill s={m.stale && m.status !== "offline" ? "offline" : m.status} /></td><td>{m.gpus}</td><td className="text-xs">{m.driver} / {m.cuda}</td>
          <td className="text-xs">{m.containers?.length || 0}</td><td className="text-xs">{fmtDate(m.last_heartbeat)}</td>
          <td><button className="btn" onClick={() => post(`/api/admin/machines/${m.id}?schedulable=${!m.schedulable}`, {}).then(dgx.reload).catch(e => setErr(e.message))}>{m.schedulable ? "Drain" : "Resume"}</button></td></tr>)}
      </tbody></table></div></Card>
      <Card title="GPU allocation map" right={<span className="muted">green: free · blue: allocated · grey: offline or reconfiguring</span>}>
        {Object.entries(byMachine).map(([host, list]) => <div key={host} className="mb-5"><div className="font-medium mb-2">{host}</div>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">{list.map(g => {
            const off = g.status !== "available";
            return <div key={g.id} className={`rounded-lg border p-3 text-sm ${off ? "bg-gray-100" : ""}`}>
              <div className="flex justify-between"><b>GPU {g.index}</b><span className="muted">{g.utilization ?? "–"}% · {g.temperature_c ? Math.round(g.temperature_c) + " °C" : ""} · {g.power_w ?? "–"} W</span></div>
              <div className="muted">{g.name} · {gb(g.memory_used_mb)} / {gb(g.memory_total_mb)} · {g.status}</div>
              {g.mig_enabled ? <div className="flex flex-wrap gap-1 mt-2">{g.mig_instances.map((i: any) => <span key={i.id} title={i.user || "free"}
                className={`pill ${i.allocated ? "bg-blue-100 text-blue-800" : "bg-green-100 text-green-800"}`}>{i.profile}{i.user ? ` · ${i.user}` : ""}</span>)}</div>
                : <div className="mt-2"><span className={`pill ${g.allocated ? "bg-blue-100 text-blue-800" : off ? "bg-gray-200" : "bg-green-100 text-green-800"}`}>{g.allocated ? `Exclusive · ${g.exclusive_user || "training job"}` : off ? g.status : "Whole GPU free"}</span></div>}
              {g.mig_capable && !g.allocated && !off && <button className="btn mt-2" onClick={() => setOpen(open === g.id ? null : g.id)}>{g.mig_enabled ? "Change MIG layout" : "Enable MIG"}</button>}
              {open === g.id && <MigDialog g={g} onDone={() => { setOpen(null); gpus.reload(); }} />}
            </div>; })}</div></div>)}
      </Card>
      <Card title="Active sessions">{sessions.data?.length ? <div className="space-y-3">{sessions.data.map(s => <SessionCard key={s.id} s={s} admin onChange={sessions.reload} />)}</div> : <p className="muted">None.</p>}</Card>
      <Card title="Background services"><table className="table"><thead><tr><th>Service</th><th>Host</th><th>Health</th><th>Last run</th><th>Detail</th></tr></thead><tbody>
        {services.data?.map(s => <tr key={s.name}><td>{s.name}</td><td className="text-xs">{s.host}</td><td><StatusPill s={s.ok && !s.stale ? "online" : "offline"} /></td>
          <td className="text-xs">{fmtDate(s.beat_at)}</td><td className="text-xs font-mono">{JSON.stringify(s.detail)}</td></tr>)}
        {services.data?.length === 0 && <tr><td colSpan={5} className="muted">No service has reported. Start the orchestrator container.</td></tr>}
      </tbody></table></Card>
    </div>
  );
}
