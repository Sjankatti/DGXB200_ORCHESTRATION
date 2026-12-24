import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, authedBlobUrl, del, fmtBytes, fmtDate, pct, post, TASKS } from "../api";
import { Card, Empty, ErrorBox, Field, StatusPill, useAsync, usePoll } from "../components/ui";

const STEPS = ["Trained model", "ONNX export", "TensorRT engine", "Triton deployment", "Inference"];

async function save(path: string, name: string) {
  const u = await authedBlobUrl(path);
  const a = document.createElement("a"); a.href = u; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(u), 5000);
}

export function PipelineIndex() {
  const { data, error } = useAsync(() => api<any[]>("/api/models"), []);
  return (
    <div className="space-y-6">
      <div><h1 className="h1">Model pipeline</h1>
        <p className="muted">From a trained model to a production endpoint: export to ONNX, optimise with TensorRT on a B200, serve with Triton Inference Server, and send requests. Pick a model version.</p></div>
      <PipelineDiagram />
      <ErrorBox error={error} />
      {data?.length ? <Card title="Trained model versions"><div className="overflow-x-auto"><table className="table"><thead><tr><th>Model</th><th>Version</th><th>Task</th><th>Format</th><th>Score</th><th></th></tr></thead><tbody>
        {data.flatMap(m => m.versions.map((v: any) => <tr key={v.id}><td className="font-medium">{m.name}</td><td>v{v.version}</td><td>{TASKS[m.task]}</td><td>{v.format}</td>
          <td>{v.metrics.accuracy != null ? `accuracy ${pct(v.metrics.accuracy)}` : v.metrics.r2 != null ? `R² ${v.metrics.r2.toFixed(3)}` : "–"}</td>
          <td><Link className="btn-primary" to={`/pipeline/${v.id}`}>Open pipeline</Link></td></tr>))}
      </tbody></table></div></Card> : <Empty>No trained models yet. Train one in Model Training first.</Empty>}
    </div>
  );
}

function PipelineDiagram({ state }: { state?: string[] }) {
  return (
    <ol className="flex flex-wrap items-stretch gap-2" aria-label="Pipeline steps">
      {STEPS.map((s, i) => {
        const st = state?.[i];
        const tone = st === "done" ? "border-green-400 bg-green-50" : st === "running" ? "border-blue-400 bg-blue-50"
          : st === "gpu" ? "border-amber-300 bg-amber-50" : st === "skip" ? "border-gray-200 bg-gray-50 text-gray-500" : "border-gray-200 bg-white";
        return <li key={s} className="flex items-center gap-2">
          <div className={`rounded-lg border px-3 py-2 text-sm min-w-[150px] ${tone}`}>
            <div className="text-xs text-gray-500">Step {i + 1}</div><div className="font-medium">{s}</div>
            {st && <div className="text-xs mt-0.5">{({ done: "done", running: "in progress", gpu: "needs NVIDIA GPU", skip: "not needed", todo: "to do", failed: "failed" } as any)[st]}</div>}
          </div>{i < STEPS.length - 1 && <span aria-hidden className="text-gray-400">→</span>}</li>;
      })}
    </ol>
  );
}

export default function Pipeline() {
  const { vid } = useParams();
  const { data: p, error, reload } = useAsync(() => api<any>(`/api/models/versions/${vid}/pipeline`), [vid]);
  const { data: caps } = useAsync(() => api<any>("/api/pipeline/capabilities"), []);
  const [err, setErr] = useState<string | null>(null);
  const busy = p && ([...p.exports, ...p.engines].some((x: any) => ["queued", "running"].includes(x.status)));
  usePoll(() => { if (busy) reload(); }, 2000, [busy]);
  if (!p) return <ErrorBox error={error} />;
  const sk = p.version.format === "sklearn";
  const exp = p.exports[0];
  const goodExp = p.exports.find((e: any) => e.status === "succeeded" && e.valid);
  const eng = p.engines[0];
  const goodEng = p.engines.find((e: any) => e.status === "succeeded");
  const dep = p.deployments.find((d: any) => d.status === "ready");
  const trtReady = caps?.tensorrt?.tensorrt;
  const tritonReady = caps?.triton?.ready;
  const s = (x: any) => !x ? "todo" : x.status === "succeeded" ? "done" : x.status === "failed" ? "failed" : "running";
  const state = ["done", s(exp), sk ? "skip" : eng ? s(eng) : (trtReady ? "todo" : "gpu"),
    dep ? "done" : "todo", "todo"];
  const act = (f: () => Promise<any>) => { setErr(null); f().then(reload).catch(e => setErr(e.message)); };

  return (
    <div className="space-y-6">
      <div><Link to="/pipeline" className="text-sm text-brand-dark">← All models</Link>
        <h1 className="h1">{p.model.name} v{p.version.version} <span className="muted font-normal text-base">· {TASKS[p.model.task]} · {p.model.architecture}</span></h1></div>
      <PipelineDiagram state={state} />
      <ErrorBox error={err} />

      <Card title="1 · Trained model">
        <div className="text-sm grid md:grid-cols-4 gap-3">
          <div><div className="muted">Framework</div><b>{p.version.format === "sklearn" ? "scikit-learn" : "PyTorch"}</b></div>
          <div><div className="muted">Score</div><b>{p.version.metrics.accuracy != null ? `accuracy ${pct(p.version.metrics.accuracy)}` : p.version.metrics.r2 != null ? `R² ${p.version.metrics.r2.toFixed(3)}` : "–"}</b></div>
          <div><div className="muted">Size</div><b>{fmtBytes(p.version.size_bytes)}</b></div>
          <div><div className="muted">Trained by job</div><Link className="text-brand-dark" to={`/training/${p.version.job_id}`}>#{p.version.job_id}</Link></div>
        </div>
      </Card>

      <Card title="2 · Export to ONNX" right={<button className="btn-primary" disabled={busy} onClick={() => act(() => post(`/api/models/versions/${vid}/onnx`, { opset: 17 }))}>{exp ? "Export again" : "Export to ONNX"}</button>}>
        <p className="muted text-sm mb-3">ONNX is the portable format TensorRT and Triton read. The export is checked by running the same inputs through the original model and through ONNX Runtime; it is valid when the outputs match.</p>
        {exp ? <div className="space-y-3">
          <div className="flex flex-wrap gap-4 text-sm items-center"><StatusPill s={exp.status} />
            {exp.status === "succeeded" && <>
              <span>{exp.valid ? <b className="text-green-700">Valid</b> : <b className="text-red-700">Not valid</b>}</span>
              <span>Largest output difference: <b>{exp.max_abs_diff?.toExponential(1)}</b></span>
              {exp.label_agreement != null && <span>Same predicted class: <b>{pct(exp.label_agreement)}</b></span>}
              <span>ONNX Runtime (CPU): <b>{exp.ort_ms?.toFixed(1)} ms</b> for the test batch</span>
              <span>Size: <b>{fmtBytes(exp.size_bytes)}</b></span>
              <button className="btn" onClick={() => save(`/api/onnx/${exp.id}/download`, `${p.model.name}_v${p.version.version}.onnx`)}>Download .onnx</button></>}
          </div>
          {exp.graph?.inputs && <table className="table text-sm"><thead><tr><th>Tensor</th><th>Name</th><th>Type</th><th>Shape (−1 = any)</th></tr></thead><tbody>
            {[...exp.graph.inputs.map((t: any) => ["input", t]), ...exp.graph.outputs.map((t: any) => ["output", t])].map(([k, t]: any) =>
              <tr key={k + t.name}><td>{k}</td><td className="font-mono text-xs">{t.name}</td><td>{t.data_type.replace("TYPE_", "")}</td><td className="font-mono text-xs">[{t.dims.join(", ")}]</td></tr>)}
          </tbody></table>}
          <details><summary className="text-sm cursor-pointer">Export log</summary><pre className="text-xs bg-gray-50 p-3 rounded whitespace-pre-wrap">{exp.log || "…"}</pre></details>
        </div> : <div className="text-sm muted">Not exported yet.</div>}
      </Card>

      <TrtCard p={p} sk={sk} exp={goodExp} eng={eng} caps={caps} busy={busy} act={act} />

      <Card title="4 · Deploy to Triton Inference Server">
        <p className="muted text-sm mb-3">AI Factory writes the model repository entry (config.pbtxt and the model file) and asks Triton to load it. {sk ? "scikit-learn models run in Triton's ONNX Runtime backend on CPU." : "Neural networks run on the GPU: as ONNX (ONNX Runtime backend) or as a TensorRT engine (fastest)."}</p>
        {!tritonReady && <div className="rounded-lg border border-amber-300 bg-amber-50 text-amber-900 text-sm px-3 py-2 mb-3">
          <b>Triton needs an NVIDIA GPU server.</b> {caps?.triton?.reason || "Triton is not running here."} On the DGX, start it with <code>docker compose --profile triton up -d</code> and set <code>AIF_TRITON_URL</code>. Here you can still serve the same ONNX file with ONNX Runtime inside AI Factory (CPU) and run real predictions.</div>}
        <div className="flex flex-wrap gap-2 mb-3">
          <button className="btn-primary" disabled={!goodExp || !tritonReady} onClick={() => act(() => post("/api/deployments", { onnx_export_id: goodExp.id }))}>Deploy ONNX model</button>
          {!sk && <button className="btn-primary" disabled={!goodEng || !tritonReady} onClick={() => act(() => post("/api/deployments", { engine_id: goodEng.id }))}>Deploy TensorRT engine</button>}
          {!tritonReady && <button className="btn" disabled={!goodExp} onClick={() => act(() => post("/api/deployments", { onnx_export_id: goodExp.id, target: "local" }))}>Serve here with ONNX Runtime (CPU)</button>}
        </div>
        {p.deployments.length ? <table className="table text-sm"><thead><tr><th>Triton model</th><th>Backend</th><th>Status</th><th>Endpoint</th><th></th></tr></thead><tbody>
          {p.deployments.map((d: any) => <tr key={d.id}><td className="font-mono text-xs">{d.triton_name}</td><td>{d.backend}</td><td><StatusPill s={d.status} /> <span className="muted text-xs">{d.message}</span></td>
            <td className="font-mono text-xs">POST {d.endpoint}</td><td>{d.status === "ready" && <button className="btn" onClick={() => act(() => del(`/api/deployments/${d.id}`))}>Stop</button>}</td></tr>)}
        </tbody></table> : <div className="text-sm muted">Nothing deployed yet.</div>}
      </Card>

      <InferCard p={p} dep={dep} />
    </div>
  );
}

function TrtCard({ p, sk, exp, eng, caps, busy, act }: any) {
  const [prec, setPrec] = useState("fp16");
  const [mb, setMb] = useState(64);
  const t = caps?.tensorrt || {};
  return (
    <Card title="3 · Optimise with TensorRT">
      {sk ? <p className="text-sm">Not needed for this model. scikit-learn models (trees, linear models, TF-IDF) use ONNX operators that TensorRT does not support; Triton serves the ONNX file directly. TensorRT is for neural networks such as MLPs, CNNs, ResNet and ViT.</p> : <>
        <p className="muted text-sm mb-3">TensorRT compiles the ONNX graph into an engine tuned for the exact GPU (layer fusion, FP16/BF16 kernels), then it is benchmarked against ONNX Runtime on the same inputs.</p>
        {!t.tensorrt && <div className="rounded-lg border border-amber-300 bg-amber-50 text-amber-900 text-sm px-3 py-2 mb-3">
          <b>Needs an NVIDIA GPU.</b> {t.reason || "No GPU worker has reported."} Engines are built by the training worker on a DGX B200.</div>}
        {t.tensorrt && <div className="text-sm mb-3">Worker GPU: <b>{t.gpu}</b> · TensorRT {t.trt_version}</div>}
        <div className="flex flex-wrap items-end gap-3 mb-3">
          <Field label="Precision" htmlFor="tp"><select id="tp" className="input" value={prec} onChange={e => setPrec(e.target.value)}>
            <option value="fp16">FP16 (recommended)</option><option value="bf16">BF16</option><option value="tf32">TF32</option><option value="fp32">FP32</option></select></Field>
          <Field label="Largest batch" htmlFor="tb"><input id="tb" className="input w-28" type="number" min={1} max={1024} value={mb} onChange={e => setMb(+e.target.value)} /></Field>
          <button className="btn-primary" disabled={!exp || busy} onClick={() => act(() => post(`/api/onnx/${exp.id}/tensorrt`, { precision: prec, max_batch: mb }))}>Build TensorRT engine</button>
          {!exp && <span className="muted text-sm">Export a valid ONNX model first.</span>}
        </div>
        {eng && <div className="space-y-3">
          <div className="flex flex-wrap gap-4 text-sm items-center"><StatusPill s={eng.status} /><span>{eng.precision.toUpperCase()}, batch 1–{eng.max_batch}</span>
            {eng.gpu_name && <span>{eng.gpu_name} · TensorRT {eng.trt_version}</span>}
            {eng.status === "succeeded" && <button className="btn" onClick={() => save(`/api/tensorrt/${eng.id}/download`, `model_${eng.precision}.plan`)}>Download .plan</button>}</div>
          {eng.benchmark?.rows && <table className="table text-sm"><thead><tr><th>Batch</th><th>TensorRT (ms)</th><th>ONNX Runtime (ms)</th><th>Speed-up</th><th>TensorRT items/s</th></tr></thead><tbody>
            {eng.benchmark.rows.map((r: any) => <tr key={r.batch}><td>{r.batch}</td><td>{r.tensorrt_ms}</td><td>{r.onnxruntime_ms} <span className="muted text-xs">{r.onnxruntime_provider.replace("ExecutionProvider", "")}</span></td><td><b>{r.speedup}×</b></td><td>{r.tensorrt_items_per_s}</td></tr>)}
          </tbody></table>}
          {eng.benchmark?.max_abs_diff_vs_onnx != null && <div className="text-sm">Largest difference from ONNX Runtime: {eng.benchmark.max_abs_diff_vs_onnx.toExponential(1)} · GPU memory {eng.benchmark.gpu_memory_mb} MB</div>}
          <details open={eng.status === "failed"}><summary className="text-sm cursor-pointer">Build log</summary><pre className="text-xs bg-gray-50 p-3 rounded whitespace-pre-wrap">{eng.log || "…"}</pre></details>
        </div>}
      </>}
    </Card>
  );
}

function InferCard({ p, dep }: any) {
  const io = p.version.io || {};
  const example = io.kind === "tabular" ? JSON.stringify({ rows: [Object.fromEntries((io.features || []).map((f: string) => [f, 0]))] }, null, 2)
    : io.kind === "text" ? "The workshop was very useful." : "";
  const [txt, setTxt] = useState(example);
  const [file, setFile] = useState<File | null>(null);
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  async function run() {
    setErr(null); setRes(null);
    try {
      if (io.kind === "image") { const f = new FormData(); f.append("file", file!); setRes(await post(`/api/deployments/${dep.id}/infer-image`, f)); }
      else if (io.kind === "text") setRes(await post(`/api/deployments/${dep.id}/infer`, { texts: txt.split("\n").filter(Boolean) }));
      else setRes(await post(`/api/deployments/${dep.id}/infer`, JSON.parse(txt)));
    } catch (e: any) { setErr(e.message); }
  }
  return (
    <Card title="5 · Send inference requests">
      {!dep ? <div className="text-sm muted">Deploy the model to Triton first. Requests then go through AI Factory (sign-in, logging) to Triton's /v2/models/&lt;name&gt;/infer endpoint.</div> : <div className="space-y-3">
        <div className="text-sm">Model <code>{dep.triton_name}</code> {dep.backend === "onnxruntime_local" ? "served by ONNX Runtime inside AI Factory (CPU)" : `on Triton (${dep.backend})`}.</div>
        {io.kind === "image" ? <input type="file" accept="image/*" onChange={e => setFile(e.target.files?.[0] || null)} />
          : <textarea className="input font-mono text-xs h-40" value={txt} onChange={e => setTxt(e.target.value)} aria-label={io.kind === "text" ? "Texts, one per line" : "Rows as JSON"} />}
        <button className="btn-primary" disabled={io.kind === "image" && !file} onClick={run}>Predict</button>
        <ErrorBox error={err} />
        {res && <div className="text-sm space-y-2"><div>Latency through AI Factory and Triton: <b>{res.latency_ms} ms</b> for {res.batch} input(s)</div>
          <table className="table"><thead><tr><th>#</th><th>Prediction</th><th>Confidence</th><th>All scores</th></tr></thead><tbody>
            {res.predictions.map((r: any, i: number) => <tr key={i}><td>{i + 1}</td><td className="font-medium">{r.label ?? r.value?.toFixed(3)}</td><td>{r.score != null ? pct(r.score) : "–"}</td>
              <td className="text-xs">{r.scores ? Object.entries(r.scores).map(([k, v]: any) => `${k} ${pct(v)}`).join(" · ") : ""}</td></tr>)}
          </tbody></table>
          <details><summary className="cursor-pointer">Same request with curl</summary><pre className="text-xs bg-gray-50 p-3 rounded whitespace-pre-wrap">{`curl -X POST ${location.origin}/api/deployments/${dep.id}/infer \\\n  -H "X-API-Key: <your key>" -H "Content-Type: application/json" \\\n  -d '${io.kind === "text" ? JSON.stringify({ texts: txt.split("\n").filter(Boolean) }) : io.kind === "image" ? "(use /infer-image with -F file=@picture.png)" : txt.replace(/\s+/g, " ")}'`}</pre></details>
        </div>}
      </div>}
    </Card>
  );
}

export function Deployments() {
  const { data, error } = useAsync(() => api<any[]>("/api/deployments"), []);
  const { data: caps } = useAsync(() => api<any>("/api/pipeline/capabilities"), []);
  return (
    <div className="space-y-6">
      <div><h1 className="h1">Triton Inference Server</h1><p className="muted">Models deployed from the model pipeline, served by NVIDIA Triton on the DGX GPUs.</p></div>
      <Card title="Server">{caps?.triton?.ready ? <div className="text-sm">Triton {caps.triton.version} is ready at <code>{caps.triton.url}</code>.</div>
        : <div className="text-sm"><b>Not available on this server.</b> {caps?.triton?.reason} Triton needs an NVIDIA GPU server; on the DGX run <code>docker compose --profile triton up -d</code>.</div>}</Card>
      <ErrorBox error={error} />
      {data?.length ? <Card title="Deployments"><table className="table text-sm"><thead><tr><th>Model</th><th>Triton name</th><th>Backend</th><th>Status</th><th>Created</th><th></th></tr></thead><tbody>
        {data.map(d => <tr key={d.id}><td>{d.model} v{d.version}</td><td className="font-mono text-xs">{d.triton_name}</td><td>{d.backend}</td><td><StatusPill s={d.status} /></td><td>{fmtDate(d.created_at)}</td>
          <td><Link className="btn" to={`/pipeline/${d.model_version_id}`}>Open</Link></td></tr>)}
      </tbody></table></Card> : <Empty>No deployments yet. Open a model in the model pipeline to deploy it.</Empty>}
    </div>
  );
}
