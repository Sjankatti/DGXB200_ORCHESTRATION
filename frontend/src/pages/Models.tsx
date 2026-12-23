import { Link } from "react-router-dom";
import { api, authedBlobUrl, fmtBytes, fmtDate, pct, TASKS } from "../api";
import { Card, Empty, ErrorBox, useAsync } from "../components/ui";

export default function Models() {
  const { data, error } = useAsync(() => api<any[]>("/api/models"), []);
  async function download(v: any, name: string) {
    const u = await authedBlobUrl(`/api/models/versions/${v.id}/download`);
    const a = document.createElement("a"); a.href = u; a.download = `${name}_v${v.version}${v.format === "pytorch" ? ".pt" : ".joblib"}`; a.click();
    setTimeout(() => URL.revokeObjectURL(u), 5000);
  }
  return (
    <div className="space-y-6">
      <div><h1 className="h1">Model Registry</h1><p className="muted">Every successful training job registers a model version here. Open a version's pipeline to export it to ONNX, build a TensorRT engine, deploy it to Triton and test it.</p></div>
      <ErrorBox error={error} />
      {data?.length ? data.map(m => (
        <Card key={m.id} title={<span>{m.name} <span className="muted font-normal">· {TASKS[m.task]} · {m.architecture}</span></span>}>
          <div className="overflow-x-auto"><table className="table"><thead><tr><th>Version</th><th>Format</th><th>Score</th><th>Classes / target</th><th>Size</th><th>Stage</th><th>Created</th><th></th></tr></thead><tbody>
            {m.versions.map((v: any) => <tr key={v.id}><td>v{v.version} <span className="muted">(job #{v.job_id})</span></td><td>{v.format}</td>
              <td>{v.metrics.accuracy != null ? `accuracy ${pct(v.metrics.accuracy)}` : v.metrics.r2 != null ? `R² ${v.metrics.r2.toFixed(3)}` : "–"}</td>
              <td className="text-xs">{v.io.classes ? v.io.classes.join(", ") : v.io.target}</td><td>{fmtBytes(v.size_bytes)}</td><td>{v.stage}</td><td>{fmtDate(v.created_at)}</td>
              <td className="whitespace-nowrap space-x-2"><Link className="btn-primary" to={`/pipeline/${v.id}`}>Pipeline</Link><button className="btn" onClick={() => download(v, m.name)}>Download</button></td></tr>)}
          </tbody></table></div>
        </Card>)) : <Empty>No models yet. Train one in the Model Training Studio.</Empty>}
    </div>
  );
}
