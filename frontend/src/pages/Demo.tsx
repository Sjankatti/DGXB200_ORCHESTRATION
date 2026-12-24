import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, pct, post } from "../api";
import { Card, ErrorBox, Field, useAsync } from "../components/ui";

type Step = { key: string; title: string; state: "wait" | "run" | "done" | "skip" | "fail"; detail?: React.ReactNode; ms?: number };
const STEPS: [string, string][] = [["data", "Load the sample dataset"], ["train", "Train the model"], ["onnx", "Export to ONNX and validate"],
  ["trt", "Optimise with TensorRT"], ["deploy", "Deploy for serving"], ["infer", "Live inference"]];
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));
const fresh = (): Step[] => STEPS.map(([key, title]) => ({ key, title, state: "wait" }));

async function until<T>(fn: () => Promise<T>, done: (x: T) => boolean, ms = 1500, max = 400): Promise<T> {
  for (let i = 0; i < max; i++) { const x = await fn(); if (done(x)) return x; await sleep(ms); }
  throw new Error("Timed out waiting for this step.");
}

export default function Demo() {
  const { data: samples, error } = useAsync(() => api<any[]>("/api/demo/samples"), []);
  const { data: caps } = useAsync(() => api<any>("/api/pipeline/capabilities"), []);
  const [key, setKey] = useState("iris");
  const [arch, setArch] = useState("");
  const [steps, setSteps] = useState<Step[]>(fresh());
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [dep, setDep] = useState<any>(null);
  const [mv, setMv] = useState<number | null>(null);
  const sample = samples?.find(s => s.key === key);
  useEffect(() => { if (sample) setArch(sample.architectures[0][0]); }, [key, samples]); // eslint-disable-line
  const stepsRef = useRef(steps);
  const set = (k: string, p: Partial<Step>) => { stepsRef.current = stepsRef.current.map(s => s.key === k ? { ...s, ...p } : s); setSteps(stepsRef.current); };

  async function run() {
    setErr(null); setDep(null); setMv(null); stepsRef.current = fresh(); setSteps(stepsRef.current); setRunning(true);
    let cur = "data"; let t0 = performance.now();
    const begin = (k: string) => { cur = k; t0 = performance.now(); set(k, { state: "run" }); };
    const end = (k: string, detail: React.ReactNode, state: Step["state"] = "done") => set(k, { state, detail, ms: performance.now() - t0 });
    try {
      begin("data");
      const r = await post("/api/demo/start", { sample: key, architecture: arch });
      const d = await api<any>(`/api/datasets/${r.dataset_id}`);
      const v = d.versions[0];
      end("data", <>{sample.title}: <b>{v.n_rows}</b> rows, <b>{v.stats?.columns ?? "?"}</b> columns, target <code>{sample.target}</code>. Saved as dataset #{d.id} in your <i>Pipeline demo</i> project.</>);

      begin("train");
      const job = await until(() => api<any>(`/api/training/${r.job_id}`), j => ["succeeded", "failed", "cancelled"].includes(j.status));
      if (job.status !== "succeeded") throw new Error(`Training ${job.status}: ${job.message}`);
      const fm = job.final_metrics || {};
      end("train", <>{arch.replace(/_/g, " ")} on <b>{job.device || "CPU"}</b>. Test accuracy <b>{pct(fm.accuracy)}</b>{fm.f1 != null && <>, F1 <b>{pct(fm.f1)}</b></>}. <Link className="text-brand-dark" to={`/training/${job.id}`}>Training run #{job.id}</Link></>);

      begin("onnx");
      const models = await api<any[]>(`/api/models?project_id=${r.project_id}`);
      const ver = models.flatMap(m => m.versions).find((x: any) => x.job_id === job.id);
      setMv(ver.id);
      const e0 = await post(`/api/models/versions/${ver.id}/onnx`, { opset: 17 });
      const pl = await until(() => api<any>(`/api/models/versions/${ver.id}/pipeline`), p => ["succeeded", "failed"].includes(p.exports.find((x: any) => x.id === e0.id)?.status));
      const ex = pl.exports.find((x: any) => x.id === e0.id);
      if (ex.status !== "succeeded" || !ex.valid) throw new Error(`ONNX export failed: ${ex.log.split("\n").slice(-1)[0]}`);
      const inp = ex.graph.inputs[0];
      end("onnx", <>Valid ONNX model ({(ex.size_bytes / 1e3).toFixed(0)} KB), input <code>{inp.name}</code> [{inp.dims.join(", ")}]. Same inputs through the original model and ONNX Runtime: largest difference <b>{ex.max_abs_diff.toExponential(1)}</b>{ex.label_agreement != null && <>, same class for <b>{pct(ex.label_agreement)}</b></>}.</>);

      begin("trt");
      let engine: any = null;
      if (ver.format === "sklearn") end("trt", <>Not needed: scikit-learn models use ONNX operators that TensorRT does not support, so they are served as ONNX. TensorRT is for neural networks (choose the MLP model on a GPU server to see it).</>, "skip");
      else if (!caps?.tensorrt?.tensorrt) end("trt", <>Skipped: TensorRT builds an engine on an NVIDIA GPU, and this server has none ({caps?.tensorrt?.reason}). On a DGX B200 this step builds an FP16 engine and benchmarks it.</>, "skip");
      else {
        const g = await post(`/api/onnx/${ex.id}/tensorrt`, { precision: "fp16", max_batch: 64 });
        const p2 = await until(() => api<any>(`/api/models/versions/${ver.id}/pipeline`), p => ["succeeded", "failed"].includes(p.engines.find((x: any) => x.id === g.id)?.status), 2000);
        engine = p2.engines.find((x: any) => x.id === g.id);
        if (engine.status !== "succeeded") end("trt", <>Engine build failed: {engine.log.split("\n").slice(-1)[0]}</>, "fail");
        else end("trt", <>FP16 engine on <b>{engine.gpu_name}</b> (TensorRT {engine.trt_version}). {engine.benchmark.rows.map((b: any) => `batch ${b.batch}: ${b.tensorrt_ms} ms vs ONNX Runtime ${b.onnxruntime_ms} ms (${b.speedup}× faster)`).join("; ")}</>);
      }

      begin("deploy");
      const toTriton = !!caps?.triton?.ready;
      const dd = await post("/api/deployments", toTriton ? (engine?.status === "succeeded" ? { engine_id: engine.id } : { onnx_export_id: ex.id }) : { onnx_export_id: ex.id, target: "local" });
      setDep(dd);
      end("deploy", toTriton ? <>Loaded into <b>Triton Inference Server</b> as <code>{dd.triton_name}</code> ({dd.backend}).</>
        : <>No Triton on this server, so the same ONNX file is served by <b>ONNX Runtime inside AI Factory</b> (CPU) as <code>{dd.triton_name}</code>. On the DGX this step loads it into Triton on the GPUs.</>);

      begin("infer");
      const res = await post(`/api/deployments/${dd.id}/infer`, sample.examples);
      end("infer", <Predictions res={res} sample={sample} />);
    } catch (e: any) { set(cur, { state: "fail", detail: e.message }); setErr(e.message); }
    setRunning(false);
  }

  return (
    <div className="space-y-6">
      <div><h1 className="h1">Pipeline demo</h1>
        <p className="muted">One click runs the whole path a model takes to production: real data, real training, ONNX export, TensorRT where a GPU exists, deployment, and real predictions you can test yourself.</p></div>
      <ErrorBox error={error} />
      <Card title="This server">
        <div className="flex flex-wrap gap-2 text-sm">
          <Badge ok label="Training and ONNX export" />
          <Badge ok={!!caps?.tensorrt?.tensorrt} label={caps?.tensorrt?.tensorrt ? `TensorRT on ${caps.tensorrt.gpu}` : "TensorRT: needs an NVIDIA GPU"} />
          <Badge ok={!!caps?.triton?.ready} label={caps?.triton?.ready ? "Triton Inference Server ready" : "Triton: not on this server"} />
          <Badge ok label={caps?.triton?.ready ? "Serving: Triton" : "Serving: ONNX Runtime in AI Factory (CPU)"} />
        </div>
      </Card>

      <Card title="1. Choose a sample and a model">
        <div className="grid md:grid-cols-3 gap-3" role="radiogroup" aria-label="Sample dataset">
          {samples?.map(s => <button key={s.key} role="radio" aria-checked={key === s.key} disabled={running} onClick={() => setKey(s.key)}
            className={`text-left rounded-lg border p-3 ${key === s.key ? "border-brand bg-brand/5 ring-1 ring-brand" : "border-gray-200 hover:border-gray-300"}`}>
            <div className="font-medium">{s.title}</div><div className="text-xs text-gray-600 mt-1">{s.about}</div></button>)}
        </div>
        {sample && <div className="flex flex-wrap items-end gap-3 mt-4">
          <Field label="Model type" htmlFor="ar"><select id="ar" className="input" value={arch} disabled={running} onChange={e => setArch(e.target.value)}>
            {sample.architectures.map(([k, l]: string[]) => <option key={k} value={k}>{l}</option>)}</select></Field>
          <button className="btn-primary" onClick={run} disabled={running || !arch}>{running ? "Running…" : "Run the whole pipeline"}</button>
          {mv && !running && <Link className="btn" to={`/pipeline/${mv}`}>Open this model's pipeline page</Link>}
        </div>}
      </Card>

      <Card title="2. Pipeline progress">
        <ol className="space-y-3">{steps.map((s, i) => <li key={s.key} className="flex gap-3">
          <StepIcon state={s.state} n={i + 1} />
          <div className="flex-1 min-w-0 pt-0.5">
            <div className="font-medium flex flex-wrap items-baseline gap-2">{s.title}
              <span className="text-xs text-gray-500 font-normal">{({ wait: "", run: "in progress…", done: "done", skip: "skipped", fail: "failed" } as any)[s.state]}{s.ms != null && s.state !== "run" ? ` · ${(s.ms / 1000).toFixed(1)} s` : ""}</span></div>
            {s.detail && <div className="text-sm text-gray-700 mt-1">{s.detail}</div>}
          </div></li>)}</ol>
        <ErrorBox error={err} />
      </Card>

      {dep && sample && <TryIt key={dep.id} dep={dep} sample={sample} />}
    </div>
  );
}

const Badge = ({ ok, label }: { ok: boolean; label: string }) =>
  <span className={`pill border ${ok ? "bg-green-50 text-green-800 border-green-200" : "bg-amber-50 text-amber-900 border-amber-300"}`}>{ok ? "✓" : "–"} {label}</span>;

function StepIcon({ state, n }: { state: Step["state"]; n: number }) {
  const c = { wait: "bg-gray-100 text-gray-500", run: "bg-blue-100 text-blue-800 animate-pulse", done: "bg-green-100 text-green-800",
    skip: "bg-amber-100 text-amber-900", fail: "bg-red-100 text-red-800" }[state];
  return <span aria-hidden className={`shrink-0 w-8 h-8 rounded-full grid place-items-center text-sm font-semibold ${c}`}>{state === "done" ? "✓" : state === "fail" ? "!" : state === "skip" ? "–" : n}</span>;
}

function Predictions({ res, sample }: { res: any; sample: any }) {
  const inputs = sample.examples.rows || sample.examples.texts;
  return (
    <div className="mt-1 space-y-1">
      <div>{res.batch} example inputs sent to <code>{res.model}</code>: processed in <b>{res.latency_ms} ms</b> on the server.</div>
      <div className="overflow-x-auto"><table className="table text-sm"><thead><tr><th>Input</th><th>Prediction</th><th>Confidence</th></tr></thead><tbody>
        {res.predictions.map((p: any, i: number) => <tr key={i}><td className="text-xs max-w-md">{typeof inputs[i] === "string" ? inputs[i] : Object.entries(inputs[i]).map(([k, v]) => `${k}: ${v}`).join(", ")}</td>
          <td className="font-medium">{p.label ?? p.value?.toFixed(3)}</td><td>{p.score != null ? pct(p.score) : "–"}</td></tr>)}
      </tbody></table></div>
    </div>
  );
}

function TryIt({ dep, sample }: { dep: any; sample: any }) {
  const isText = sample.task === "text_classification";
  const first = sample.examples.rows?.[0] || {};
  const [row, setRow] = useState<Record<string, any>>(first);
  const [text, setText] = useState(sample.examples.texts?.[0] || "");
  const [res, setRes] = useState<any>(null);
  const [bench, setBench] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  async function predict() {
    setErr(null);
    try { setRes(await post(`/api/deployments/${dep.id}/infer`, isText ? { texts: [text] } : { rows: [row] })); } catch (e: any) { setErr(e.message); }
  }
  async function benchmark() {
    setErr(null); setBusy(true);
    try { setBench(await post(`/api/deployments/${dep.id}/benchmark`, { requests: 100, batch: 8 })); } catch (e: any) { setErr(e.message); }
    setBusy(false);
  }
  return (
    <Card title="3. Try it yourself">
      <p className="text-sm muted mb-3">Every prediction below is computed now by the deployed model ({dep.backend === "onnxruntime_local" ? "ONNX Runtime in AI Factory" : "Triton"}).</p>
      {isText ? <Field label="Your text" htmlFor="tt"><textarea id="tt" className="input h-20" value={text} onChange={e => setText(e.target.value)} /></Field>
        : <div className="grid sm:grid-cols-2 md:grid-cols-4 gap-3">{Object.keys(first).map(k => <Field key={k} label={k} htmlFor={`f-${k}`}>
          {typeof first[k] === "number" ? <input id={`f-${k}`} className="input" type="number" step="any" value={row[k]} onChange={e => setRow({ ...row, [k]: e.target.value === "" ? "" : +e.target.value })} />
            : <input id={`f-${k}`} className="input" value={row[k]} onChange={e => setRow({ ...row, [k]: e.target.value })} />}</Field>)}</div>}
      <div className="flex flex-wrap gap-2 mt-3">
        <button className="btn-primary" onClick={predict}>Predict</button>
        <button className="btn" onClick={benchmark} disabled={busy}>{busy ? "Measuring…" : "Measure speed (100 requests of 8)"}</button>
      </div>
      <ErrorBox error={err} />
      {res && <div className="mt-3 text-sm rounded-lg border border-green-200 bg-green-50 p-3">
        Prediction: <b className="text-base">{res.predictions[0].label ?? res.predictions[0].value?.toFixed(3)}</b>
        {res.predictions[0].score != null && <> with confidence <b>{pct(res.predictions[0].score)}</b></>} · {res.latency_ms} ms on the server
        {res.predictions[0].scores && <div className="text-xs mt-1">{Object.entries(res.predictions[0].scores).map(([k, v]: any) => `${k} ${pct(v)}`).join(" · ")}</div>}
      </div>}
      {bench && <div className="mt-3 text-sm">Speed of the deployed model: median <b>{bench.p50_ms} ms</b>, 95th percentile <b>{bench.p95_ms} ms</b> per request of {bench.batch}, <b>{bench.items_per_s}</b> predictions per second ({bench.requests} requests on {bench.backend === "onnxruntime_local" ? "the server's CPU" : "Triton"}; measured inside the server, so network time is not included).</div>}
    </Card>
  );
}
