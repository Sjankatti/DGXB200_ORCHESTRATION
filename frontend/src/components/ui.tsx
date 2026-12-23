import { ReactNode, useEffect, useState } from "react";

export function Card({ title, children, right, className = "" }: { title?: ReactNode; children: ReactNode; right?: ReactNode; className?: string }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && <div className="flex items-center justify-between mb-3 gap-2"><h2 className="font-semibold">{title}</h2>{right}</div>}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint, accent }: { label: string; value: ReactNode; hint?: string; accent?: boolean }) {
  return (
    <div className={`card ${accent ? "border-brand" : ""}`}>
      <div className="text-xs text-gray-500">{label}</div>
      <div className="text-2xl font-semibold mt-1 tabular-nums">{value}</div>
      {hint && <div className="text-xs text-gray-400 mt-1">{hint}</div>}
    </div>
  );
}

const STATUS: Record<string, string> = {
  queued: "bg-gray-100 text-gray-700", running: "bg-blue-100 text-blue-800", succeeded: "bg-green-100 text-green-800",
  failed: "bg-red-100 text-red-800", cancelled: "bg-yellow-100 text-yellow-800",
  pending: "bg-gray-100 text-gray-700", allocated: "bg-indigo-100 text-indigo-800", provisioning: "bg-indigo-100 text-indigo-800",
  stopping: "bg-yellow-100 text-yellow-800", stopped: "bg-gray-100 text-gray-600", rejected: "bg-red-100 text-red-800",
  online: "bg-green-100 text-green-800", offline: "bg-red-100 text-red-800", draining: "bg-yellow-100 text-yellow-800",
  available: "bg-green-100 text-green-800", ready: "bg-green-100 text-green-800", reconfiguring: "bg-yellow-100 text-yellow-800",
};
export const SimBadge = () => <span className="pill bg-amber-100 text-amber-800 border border-amber-300">Simulated</span>;
export const StatusPill = ({ s }: { s: string }) => <span className={`pill ${STATUS[s] || "bg-gray-100"}`}>{s}</span>;

export function ErrorBox({ error }: { error?: string | null }) {
  return error ? <div role="alert" className="rounded-lg border border-red-200 bg-red-50 text-red-800 text-sm px-3 py-2 my-2">{error}</div> : null;
}

export function Field({ label, children, htmlFor }: { label: string; children: ReactNode; htmlFor?: string }) {
  return <div><label className="label" htmlFor={htmlFor}>{label}</label>{children}</div>;
}

export function usePoll(fn: () => void, ms: number, deps: any[] = []) {
  useEffect(() => { fn(); const t = setInterval(fn, ms); return () => clearInterval(t); }, deps); // eslint-disable-line
}

export function useAsync<T>(fn: () => Promise<T>, deps: any[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const reload = () => { setLoading(true); fn().then(d => { setData(d); setError(null); }).catch(e => setError(e.message)).finally(() => setLoading(false)); };
  useEffect(reload, deps); // eslint-disable-line
  return { data, error, loading, reload, setData };
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="text-sm text-gray-500 py-8 text-center">{children}</div>;
}
