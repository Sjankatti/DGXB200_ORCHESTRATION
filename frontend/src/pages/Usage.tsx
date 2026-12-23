import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, download, fmtDate, isAdmin, Project } from "../api";
import { Card, ErrorBox, Stat, useAsync } from "../components/ui";
import { useAuth } from "../main";

const GROUPS = ["user", "project", "department", "gpu_model", "environment", "allocation", "role", "machine", "month"];

function Report({ path, groups, name }: { path: string; groups: string[]; name: string }) {
  const [month, setMonth] = useState(new Date().toISOString().slice(0, 7));
  const [group, setGroup] = useState(groups[0]);
  const [err, setErr] = useState<string | null>(null);
  const qs = `month=${month}${group ? `&group_by=${group}` : ""}`;
  const { data, error } = useAsync(() => api(`${path}?${qs}`), [path, qs]);
  const t = data?.totals;
  return <div className="space-y-4">
    <div className="flex flex-wrap gap-2 items-end">
      <div><label className="label" htmlFor="m">Month</label><input id="m" type="month" className="input" value={month} onChange={e => setMonth(e.target.value)} /></div>
      {groups.length > 0 && <div><label className="label" htmlFor="g">Group by</label><select id="g" className="input" value={group} onChange={e => setGroup(e.target.value)}>{groups.map(g => <option key={g} value={g}>{g.replace("_", " ")}</option>)}</select></div>}
      <button className="btn" onClick={() => download(`${path}?${qs}&format=csv`, `${name}-${month}.csv`).catch(e => setErr(e.message))}>Download CSV</button>
      <button className="btn" onClick={() => download(`${path}?${qs}&format=xlsx`, `${name}-${month}.xlsx`).catch(e => setErr(e.message))}>Download Excel</button>
    </div>
    <ErrorBox error={error || err} />
    {t && <div className="grid grid-cols-2 md:grid-cols-6 gap-3">
      <Stat label="Sessions" value={t.sessions} /><Stat label="GPU-hours (allocation)" value={t.gpu_hours.toFixed(2)} accent />
      <Stat label="Weighted GPU units" value={t.weighted_units.toFixed(2)} hint="MIG counted by profile weight" />
      <Stat label="Active hours" value={t.active_hours.toFixed(2)} /><Stat label="Idle hours" value={t.idle_hours.toFixed(2)} />
      <Stat label="Credits" value={t.credits.toFixed(2)} /></div>}
    {data?.groups?.length > 0 && <Card title={`Weighted GPU units by ${group.replace("_", " ")}`}><ResponsiveContainer width="100%" height={260}>
      <BarChart data={data.groups.slice(0, 20)}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="key" interval={0} angle={-20} textAnchor="end" height={60} tick={{ fontSize: 11 }} />
        <YAxis /><Tooltip /><Bar dataKey="weighted_units" fill="#76b900" name="GPU units" /><Bar dataKey="idle_hours" fill="#94a3b8" name="idle hours" /></BarChart></ResponsiveContainer></Card>}
    {data?.daily_gpu_hours?.length > 0 && <Card title="Daily GPU-hours"><ResponsiveContainer width="100%" height={200}><LineChart data={data.daily_gpu_hours}>
      <CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="date" /><YAxis /><Tooltip /><Line dataKey="gpu_hours" stroke="#76b900" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></Card>}
    {data?.running?.length > 0 && <Card title="Running now">{data.running.map((r: any) => <div key={r.session} className="text-sm">{r.session}: {r.hours.toFixed(2)} h so far, {r.gpu_hours.toFixed(2)} GPU-h, {r.credits.toFixed(2)} credits</div>)}</Card>}
    <Card title="Sessions"><div className="overflow-x-auto max-h-[480px]"><table className="table"><thead><tr><th>Session</th><th>User</th><th>Project</th><th>GPU</th><th>Allocation</th><th>Hours</th><th>GPU-h</th><th>Units</th><th>Idle h</th><th>Avg GPU %</th><th>Credits</th><th>Ended</th><th>Reason</th></tr></thead><tbody>
      {data?.records?.map((r: any) => <tr key={r.session + r.ended_at}><td>{r.session}</td><td className="text-xs">{r.user}</td><td className="text-xs">{r.project}</td><td className="text-xs">{r.gpu_model} {r.mig_profile}</td>
        <td>{r.allocation}</td><td>{r.hours}</td><td>{r.gpu_hours}</td><td>{r.weighted_units}</td><td>{r.idle_hours}</td><td>{r.avg_gpu_util ?? "–"}</td><td>{r.credits}</td><td className="text-xs">{fmtDate(r.ended_at)}</td><td className="text-xs">{r.stop_reason}</td></tr>)}
    </tbody></table></div></Card>
  </div>;
}

export default function Usage() {
  const { user } = useAuth();
  const projects = useAsync(() => api<Project[]>("/api/projects"), []);
  const mine = projects.data?.filter(p => p.owner_id === user?.id) || [];
  const [tab, setTab] = useState(isAdmin(user) ? "admin" : "me");
  const [pid, setPid] = useState<string>("");
  return <div className="space-y-6">
    <div><h1 className="h1">GPU usage and billing</h1><p className="muted">GPU-hours count allocated time: a whole GPU for an hour is 1 GPU-hour; a MIG slice counts as a profile-hour and, in weighted units, as its share of a GPU. Utilisation never changes the bill. Credits are internal chargeback/showback units.</p></div>
    <div className="flex flex-wrap gap-2">
      <button className={`btn ${tab === "me" ? "border-brand bg-brand-soft" : ""}`} onClick={() => setTab("me")}>My usage</button>
      {mine.length > 0 && <button className={`btn ${tab === "project" ? "border-brand bg-brand-soft" : ""}`} onClick={() => setTab("project")}>My projects</button>}
      {isAdmin(user) && <button className={`btn ${tab === "admin" ? "border-brand bg-brand-soft" : ""}`} onClick={() => setTab("admin")}>All usage</button>}
    </div>
    {tab === "me" && <Report path="/api/usage/me" groups={["month", "project", "environment", "allocation"]} name="my-gpu-usage" />}
    {tab === "project" && <div className="space-y-4"><select className="input w-72" value={pid} onChange={e => setPid(e.target.value)} aria-label="Project"><option value="">Choose a project…</option>{mine.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select>
      {pid && <Report path={`/api/usage/project/${pid}`} groups={["user", "environment", "allocation"]} name={`project-${pid}-usage`} />}</div>}
    {tab === "admin" && <Report path="/api/usage/admin" groups={GROUPS} name="gpu-usage" />}
  </div>;
}
