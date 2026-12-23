// Small typed client for the AI Factory API.
export type User = {
  id: number; email: string; full_name: string; department: string; role: string; is_active: boolean;
  gpu_quota_hours: number; gpu_hours_used: number; max_concurrent_jobs: number; storage_quota_mb: number;
  storage_used_mb: number; created_at: string; last_login_at: string | null;
};
export type Project = { id: number; name: string; description: string; owner_id: number; created_at: string };
export type DatasetVersion = {
  id: number; version: number; size_bytes: number; n_rows: number; target_column: string | null;
  stats: any; split: any; note: string; parent_version: number | null; created_at: string;
};
export type Dataset = {
  id: number; project_id: number; name: string; task: string; kind: string; visibility: string;
  created_by: number; created_at: string; versions: DatasetVersion[];
};
export type Metric = {
  epoch: number; train_loss: number | null; val_loss: number | null; accuracy: number | null; precision: number | null;
  recall: number | null; f1: number | null; gpu_util: number | null; gpu_mem_mb: number | null; seconds: number;
};
export type Job = {
  id: number; project_id: number; dataset_version_id: number; user_id: number; name: string; task: string;
  architecture: string; hyperparams: any; gpu_index: number | null; status: string; progress: number; message: string;
  device: string; final_metrics: any; checkpoint_path: string | null; created_at: string; started_at: string | null;
  finished_at: string | null; metrics?: Metric[];
};

const KEY = "aif.token";
export const token = {
  get: () => { try { return localStorage.getItem(KEY) || ""; } catch { return ""; } },
  set: (t: string) => { try { t ? localStorage.setItem(KEY, t) : localStorage.removeItem(KEY); } catch { /* ignore */ } },
};

export class ApiError extends Error { constructor(public status: number, msg: string) { super(msg); } }

export async function api<T = any>(path: string, opt: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...(opt.headers as any) };
  const t = token.get();
  if (t) headers.Authorization = `Bearer ${t}`;
  if (opt.body && !(opt.body instanceof FormData)) headers["Content-Type"] = "application/json";
  const r = await fetch(path, { ...opt, headers });
  if (r.status === 401 && path !== "/api/auth/login") { token.set(""); window.dispatchEvent(new Event("aif-logout")); }
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) {
    const d = (data as any)?.detail;
    const msg = typeof d === "string" ? d : Array.isArray(d) ? d.map((x: any) => `${x.loc?.slice(-1)[0]}: ${x.msg}`).join("; ") : `Request failed (${r.status})`;
    throw new ApiError(r.status, msg);
  }
  return data as T;
}

export const post = <T = any>(p: string, body?: any) => api<T>(p, { method: "POST", body: body instanceof FormData ? body : JSON.stringify(body ?? {}) });
export const patch = <T = any>(p: string, body: any) => api<T>(p, { method: "PATCH", body: JSON.stringify(body) });
export const del = <T = any>(p: string) => api<T>(p, { method: "DELETE" });

export async function authedBlobUrl(path: string): Promise<string> {
  const r = await fetch(path, { headers: { Authorization: `Bearer ${token.get()}` } });
  if (!r.ok) throw new ApiError(r.status, "Could not load file");
  return URL.createObjectURL(await r.blob());
}

export const TASKS: Record<string, string> = {
  tabular_classification: "Tabular classification", tabular_regression: "Tabular regression",
  image_classification: "Image classification", object_detection: "Object detection", text_classification: "Text classification",
  nlp: "NLP", audio_classification: "Audio classification", time_series_forecasting: "Time-series forecasting",
  llm_instruction: "LLM instruction dataset",
};
export const ROLES: Record<string, string> = {
  super_admin: "Super Administrator", factory_admin: "AI Factory Administrator", faculty: "Faculty",
  research_scholar: "Research Scholar", student: "Student", developer: "Developer",
  industry_partner: "Industry Partner", guest: "Guest User",
};
export const ALLOC: Record<string, string> = {
  mig: "Shared GPU (MIG slice)", exclusive: "Exclusive GPU", multi: "Multiple exclusive GPUs",
  distributed: "Multi-GPU distributed training", cpu: "CPU only",
};
export const isFaculty = (u?: User | null) => !!u && u.role === "faculty";
export const gb = (mb?: number | null) => mb == null ? "–" : `${Math.round(mb / 1024)} GB`;
export async function download(path: string, name: string) {
  const r = await fetch(path, { headers: { Authorization: `Bearer ${token.get()}` } });
  if (!r.ok) throw new Error(`Download failed (${r.status})`);
  const u = URL.createObjectURL(await r.blob());
  const a = document.createElement("a"); a.href = u; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(u), 5000);
}
export const isAdmin = (u?: User | null) => !!u && ["super_admin", "factory_admin"].includes(u.role);
export const fmtBytes = (b: number) => b > 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`;
export const fmtDate = (s?: string | null) => s ? new Date(s).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "–";
export const pct = (x?: number | null) => x == null ? "–" : `${(x * 100).toFixed(1)}%`;
