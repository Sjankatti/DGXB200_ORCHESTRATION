import { useEffect, useRef, useState } from "react";
import { api, token } from "../api";
import { Card, ErrorBox, Field, useAsync } from "../components/ui";

const TJS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
type Msg = { role: "user" | "assistant" | "system"; content: string };
const SYSTEM: Msg = { role: "system", content: "You are a helpful assistant for students and faculty at Dayananda Sagar University. Answer briefly and clearly." };

export default function Llm() {
  const { data: st, error } = useAsync(() => api<any>("/api/llm/status"), []);
  const server = st?.server?.ready;
  const [mode, setMode] = useState<"browser" | "server">("browser");
  useEffect(() => { if (server) setMode("server"); }, [server]);
  return (
    <div className="space-y-6">
      <div><h1 className="h1">LLM chat and hosting</h1>
        <p className="muted">Chat with an open large language model. On the DGX, AI Factory serves large models on the B200 GPUs; without a GPU server, a small open model runs right here in your browser.</p></div>
      <ErrorBox error={error} />
      <HowItWorks st={st} />
      <div className="flex gap-2" role="tablist">
        <button role="tab" aria-selected={mode === "server"} className={mode === "server" ? "btn-primary" : "btn"} onClick={() => setMode("server")}>DGX GPU server</button>
        <button role="tab" aria-selected={mode === "browser"} className={mode === "browser" ? "btn-primary" : "btn"} onClick={() => setMode("browser")}>Small model in this browser</button>
      </div>
      {mode === "server" ? <ServerChat st={st} /> : <BrowserChat models={st?.browser_models || []} />}
    </div>
  );
}

function HowItWorks({ st }: any) {
  const ready = st?.server?.ready;
  const steps = [
    ["Choose a model", "An open model the licence allows, e.g. Llama 3.1 8B, Qwen2.5 7B, Gemma 2 9B, Mistral 7B."],
    ["Download weights", "From Hugging Face into the shared model cache on the DGX."],
    ["Optimise", "vLLM loads it directly (BF16/FP8); TensorRT-LLM compiles an engine for the B200."],
    ["Serve", "An OpenAI-compatible endpoint (vLLM or Triton's OpenAI frontend) on one or more GPUs."],
    ["Chat and API", "This page and /api/llm/chat stream tokens; usage is logged per user."],
  ];
  return (
    <Card title="How LLM hosting works on the DGX">
      <ol className="grid md:grid-cols-5 gap-2 text-sm">{steps.map(([t, d], i) => <li key={t} className="rounded-lg border border-gray-200 p-3">
        <div className="text-xs text-gray-500">Step {i + 1}</div><div className="font-medium">{t}</div><div className="text-xs text-gray-600 mt-1">{d}</div></li>)}</ol>
      <div className="text-sm mt-3">{ready ? <>GPU LLM server is <b className="text-green-700">ready</b>: {st.server.models?.join(", ")}</>
        : <><b>No GPU LLM server on this site.</b> {st?.server?.reason} The demo has no GPU, so use the small in-browser model below.</>}</div>
    </Card>
  );
}

function ChatView({ msgs, busy, onSend, footer }: { msgs: Msg[]; busy: boolean; onSend: (t: string) => void; footer?: React.ReactNode }) {
  const [t, setT] = useState("");
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => end.current?.scrollIntoView({ block: "end" }), [msgs]);
  return (
    <div>
      <div className="border border-gray-200 rounded-lg p-3 h-[380px] overflow-y-auto space-y-3 bg-gray-50" aria-live="polite">
        {msgs.filter(m => m.role !== "system").map((m, i) => <div key={i} className={m.role === "user" ? "text-right" : ""}>
          <div className={`inline-block max-w-[85%] text-left whitespace-pre-wrap rounded-lg px-3 py-2 text-sm ${m.role === "user" ? "bg-brand text-black" : "bg-white border border-gray-200"}`}>{m.content || "…"}</div></div>)}
        <div ref={end} />
      </div>
      <form className="flex gap-2 mt-2" onSubmit={e => { e.preventDefault(); if (t.trim() && !busy) { onSend(t.trim()); setT(""); } }}>
        <input className="input flex-1" value={t} onChange={e => setT(e.target.value)} placeholder="Ask something, e.g. Explain what TensorRT does in two sentences." aria-label="Message" />
        <button className="btn-primary" disabled={busy || !t.trim()}>{busy ? "Thinking…" : "Send"}</button>
      </form>
      {footer}
    </div>
  );
}

function BrowserChat({ models }: { models: any[] }) {
  const [mid, setMid] = useState("");
  const [gen, setGen] = useState<any>(null);
  const [loading, setLoading] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [msgs, setMsgs] = useState<Msg[]>([SYSTEM]);
  const [busy, setBusy] = useState(false);
  const [speed, setSpeed] = useState<string>("");
  const [device, setDevice] = useState("");
  useEffect(() => { if (!mid && models.length) setMid(models[0].id); }, [models]); // eslint-disable-line
  const info = models.find(m => m.id === mid);

  async function load() {
    setErr(null); setGen(null);
    try {
      setLoading("Loading transformers.js…");
      const T: any = await import(/* @vite-ignore */ TJS);
      const webgpu = !!(navigator as any).gpu && !!(await (navigator as any).gpu.requestAdapter().catch(() => null));
      const dev = webgpu ? "webgpu" : "wasm";
      setDevice(webgpu ? "WebGPU (your graphics card)" : "WebAssembly (your CPU)");
      const files: Record<string, [number, number]> = {};
      const g = await T.pipeline("text-generation", mid, {
        dtype: webgpu ? info?.dtype || "q4f16" : "q4", device: dev,
        progress_callback: (p: any) => {
          if (p.status === "progress" && p.total) { files[p.file] = [p.loaded, p.total];
            const [a, b] = Object.values(files).reduce(([x, y], [l, t]) => [x + l, y + t], [0, 0]);
            setLoading(`Downloading model: ${(a / 1e6).toFixed(0)} / ${(b / 1e6).toFixed(0)} MB`); }
          else if (p.status === "ready") setLoading("Starting…");
        },
      });
      setGen({ g, T }); setLoading(null);
    } catch (e: any) { setLoading(null); setErr(`Could not load the model in this browser: ${e?.message || e}`); }
  }

  async function send(text: string) {
    if (!gen) return;
    const next: Msg[] = [...msgs, { role: "user", content: text }];
    setMsgs([...next, { role: "assistant", content: "" }]); setBusy(true);
    let out = "", n = 0; const t0 = performance.now();
    try {
      const streamer = new gen.T.TextStreamer(gen.g.tokenizer, { skip_prompt: true, skip_special_tokens: true,
        callback_function: (s: string) => { out += s; n++; setMsgs([...next, { role: "assistant", content: out }]); } });
      await gen.g(next, { max_new_tokens: 256, do_sample: false, streamer });
      const sec = (performance.now() - t0) / 1000;
      setSpeed(`${n} chunks in ${sec.toFixed(1)} s (${(n / sec).toFixed(1)}/s) on ${device}`);
    } catch (e: any) { setErr(e?.message || String(e)); }
    setBusy(false);
  }

  return (
    <Card title="Small open model running in your browser">
      <p className="text-sm muted mb-3">The model files (roughly 100–500 MB depending on the model) download from Hugging Face once and are cached by your browser. Nothing is sent to a server: your words stay on this device. Expect short, simple answers from a model this small.</p>
      <div className="flex flex-wrap items-end gap-3 mb-3">
        <Field label="Model" htmlFor="bm"><select id="bm" className="input" value={mid} onChange={e => { setMid(e.target.value); setGen(null); }}>
          {models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</select></Field>
        <button className="btn-primary" onClick={load} disabled={!!loading || !mid}>{gen ? "Reload model" : "Load model"}</button>
        {info && <span className="text-xs muted">{info.params_b * 1000}M parameters · {info.licence}</span>}
      </div>
      {loading && <div className="text-sm mb-2" role="status">{loading}</div>}
      <ErrorBox error={err} />
      {gen ? <ChatView msgs={msgs} busy={busy} onSend={send} footer={<div className="text-xs muted mt-1">{speed || `Running on ${device}`}</div>} />
        : !loading && <div className="text-sm muted">Load a model to start chatting.</div>}
    </Card>
  );
}

function ServerChat({ st }: any) {
  const [msgs, setMsgs] = useState<Msg[]>([SYSTEM]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [model, setModel] = useState("");
  if (!st?.server?.ready) return <Card title="DGX GPU server"><p className="text-sm">No GPU LLM server is running for this site. {st?.server?.reason}</p>
    <p className="text-sm mt-2">On the DGX: <code>docker compose --profile llm up -d</code> (vLLM, OpenAI-compatible) and set <code>AIF_LLM_URL=http://llm:8000/v1</code>. Then this tab chats with the large model on the B200 GPUs.</p></Card>;
  async function send(text: string) {
    const next: Msg[] = [...msgs, { role: "user", content: text }];
    setMsgs([...next, { role: "assistant", content: "" }]); setBusy(true); setErr(null);
    try {
      const r = await fetch("/api/llm/chat", { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${token.get()}` },
        body: JSON.stringify({ messages: next, model: model || undefined, stream: true }) });
      if (!r.ok || !r.body) throw new Error((await r.json().catch(() => ({}))).detail || `Request failed (${r.status})`);
      const rd = r.body.getReader(); const dec = new TextDecoder(); let buf = "", out = "";
      for (;;) {
        const { value, done } = await rd.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n"); buf = parts.pop() || "";
        for (const p of parts) {
          const d = p.replace(/^data:\s*/, "").trim(); if (!d || d === "[DONE]") continue;
          try { const j = JSON.parse(d); if (j.error) throw new Error(j.error); out += j.choices?.[0]?.delta?.content || ""; setMsgs([...next, { role: "assistant", content: out }]); } catch (e: any) { if (e.message && !e.message.startsWith("Unexpected")) throw e; }
        }
      }
    } catch (e: any) { setErr(e.message); }
    setBusy(false);
  }
  return (
    <Card title="Large model on the DGX B200">
      <div className="mb-3"><Field label="Model" htmlFor="sm"><select id="sm" className="input" value={model} onChange={e => setModel(e.target.value)}>
        {(st.server.models || []).map((m: string) => <option key={m} value={m}>{m}</option>)}</select></Field></div>
      <ErrorBox error={err} />
      <ChatView msgs={msgs} busy={busy} onSend={send} />
    </Card>
  );
}
