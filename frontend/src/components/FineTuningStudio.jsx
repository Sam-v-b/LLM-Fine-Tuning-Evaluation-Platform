import { useCallback, useEffect, useRef, useState } from "react";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

// ─── Utility helpers ────────────────────────────────────────────────────────
const api = async (path, opts = {}) => {
  const res = await fetch(`${API}${path}`, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail));
  }
  return res.json();
};

const badge = (status) => {
  const map = {
    pending: "bg-yellow-100 text-yellow-800",
    running: "bg-blue-100 text-blue-800",
    completed: "bg-green-100 text-green-800",
    failed: "bg-red-100 text-red-800",
  };
  return `inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${map[status] || "bg-gray-100 text-gray-800"}`;
};

const MetricCard = ({ label, value, delta }) => (
  <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
    <p className="text-xs text-gray-500 uppercase tracking-wide">{label}</p>
    <p className="text-2xl font-bold text-gray-900 mt-1">
      {typeof value === "number" ? value.toFixed(4) : value ?? "—"}
    </p>
    {delta !== undefined && (
      <p className={`text-sm mt-1 font-medium ${delta >= 0 ? "text-green-600" : "text-red-500"}`}>
        {delta >= 0 ? "+" : ""}{delta.toFixed(4)} vs base
      </p>
    )}
  </div>
);

// ─── Dataset Upload Panel ────────────────────────────────────────────────────
function DatasetUpload({ onUploaded }) {
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const inputRef = useRef();

  const handleFile = async (file) => {
    if (!file) return;
    setError("");
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const data = await api("/api/datasets/upload", { method: "POST", body: form });
      setResult(data);
      onUploaded(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setUploading(false);
    }
  };

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    handleFile(file);
  }, []);

  return (
    <section className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
      <h2 className="text-lg font-semibold text-gray-800 mb-4">1 · Upload Dataset</h2>
      <p className="text-sm text-gray-500 mb-4">
        Upload a <code className="bg-gray-100 px-1 rounded">.jsonl</code> file. Each line must be:
        <code className="block bg-gray-100 rounded p-2 mt-1 text-xs">
          {'{"prompt": "...", "completion": "..."}'}
        </code>
      </p>

      <div
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`border-2 border-dashed rounded-lg p-10 text-center cursor-pointer transition-colors
          ${dragging ? "border-blue-400 bg-blue-50" : "border-gray-300 hover:border-blue-300 hover:bg-gray-50"}`}
      >
        <input ref={inputRef} type="file" accept=".jsonl" className="hidden"
          onChange={(e) => handleFile(e.target.files[0])} />
        {uploading ? (
          <p className="text-blue-600 font-medium">Uploading…</p>
        ) : (
          <>
            <p className="text-3xl mb-2">📂</p>
            <p className="text-gray-600 font-medium">Drag & drop JSONL file here</p>
            <p className="text-gray-400 text-sm mt-1">or click to browse</p>
          </>
        )}
      </div>

      {error && (
        <div className="mt-3 p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-700">{error}</div>
      )}

      {result && (
        <div className="mt-4 p-4 bg-green-50 border border-green-200 rounded-lg">
          <p className="text-green-800 font-medium">Dataset uploaded — {result.row_count} rows</p>
          <p className="text-green-600 text-xs mt-1 truncate">{result.dataset_path}</p>
          <details className="mt-2">
            <summary className="text-xs text-green-700 cursor-pointer">Preview first 3 rows</summary>
            <pre className="text-xs mt-2 bg-white border rounded p-2 overflow-x-auto">
              {JSON.stringify(result.preview, null, 2)}
            </pre>
          </details>
        </div>
      )}
    </section>
  );
}

// ─── Fine-Tuning Config Form ─────────────────────────────────────────────────
function FineTuneForm({ datasetPath, onJobStarted }) {
  const [form, setForm] = useState({
    epochs: 3,
    lora_rank: 8,
    lora_alpha: 32,
    learning_rate: 0.0002,
    base_model: "facebook/opt-125m",
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));

  const submit = async () => {
    if (!datasetPath) { setError("Upload a dataset first."); return; }
    setError("");
    setLoading(true);
    try {
      const data = await api("/api/finetune/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_path: datasetPath, ...form }),
      });
      onJobStarted(data.job_id);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const field = (label, key, type = "number", step, min, max) => (
    <div>
      <label className="block text-sm font-medium text-gray-700 mb-1">{label}</label>
      <input
        type={type}
        step={step}
        min={min}
        max={max}
        value={form[key]}
        onChange={set(key)}
        className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-400"
      />
    </div>
  );

  return (
    <section className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
      <h2 className="text-lg font-semibold text-gray-800 mb-4">2 · Configure & Start Fine-Tuning</h2>

      <div className="grid grid-cols-2 gap-4 mb-4">
        {field("Epochs", "epochs", "number", 1, 1, 20)}
        {field("LoRA Rank (r)", "lora_rank", "number", 1, 1, 64)}
        {field("LoRA Alpha", "lora_alpha", "number", 1, 1, 128)}
        {field("Learning Rate", "learning_rate", "number", 0.00001, 0.000001, 1)}
        <div className="col-span-2">
          <label className="block text-sm font-medium text-gray-700 mb-1">Base Model</label>
          <select
            value={form.base_model}
            onChange={set("base_model")}
            className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-400"
          >
            <option value="facebook/opt-125m">facebook/opt-125m (CPU-friendly, 125M params)</option>
            <option value="facebook/opt-350m">facebook/opt-350m (350M params)</option>
            <option value="EleutherAI/gpt-neo-125m">EleutherAI/gpt-neo-125m</option>
          </select>
        </div>
      </div>

      <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 mb-4 text-xs text-blue-700">
        <strong>LoRA tip:</strong> Higher rank (r) = more expressive adapter but more parameters.
        r=8 trains ~0.05% of model params — fast and memory-efficient.
      </div>

      {error && (
        <div className="mb-3 p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-700">{error}</div>
      )}

      <button
        onClick={submit}
        disabled={loading || !datasetPath}
        className="w-full py-2.5 px-4 bg-blue-600 hover:bg-blue-700 disabled:bg-gray-300 text-white font-semibold rounded-lg transition-colors text-sm"
      >
        {loading ? "Starting job…" : "Start Fine-Tuning"}
      </button>
    </section>
  );
}

// ─── Job Status Panel ─────────────────────────────────────────────────────────
function JobStatus({ jobId, onCompleted }) {
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const pollRef = useRef(null);

  const fetchStatus = useCallback(async () => {
    try {
      const data = await api(`/api/finetune/status/${jobId}`);
      setJob(data);
      if (data.status === "completed" || data.status === "failed") {
        clearInterval(pollRef.current);
        if (data.status === "completed") onCompleted(data);
      }
    } catch (e) {
      setError(e.message);
    }
  }, [jobId]);

  useEffect(() => {
    if (!jobId) return;
    fetchStatus();
    pollRef.current = setInterval(fetchStatus, 3000); // poll every 3s
    return () => clearInterval(pollRef.current);
  }, [jobId, fetchStatus]);

  if (!jobId) return null;

  return (
    <section className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-gray-800">3 · Job Status</h2>
        {job && <span className={badge(job.status)}>{job.status}</span>}
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-700">{error}</div>
      )}

      {job && (
        <>
          <div className="text-xs text-gray-500 font-mono mb-4">Job ID: {job.id}</div>

          {/* Progress bar */}
          {job.status === "running" && (
            <div className="mb-4">
              <div className="flex justify-between text-xs text-gray-500 mb-1">
                <span>Training…</span>
                <span>{job.loss_history?.length ?? 0} / {job.epochs} epochs</span>
              </div>
              <div className="w-full bg-gray-200 rounded-full h-2">
                <div
                  className="bg-blue-500 h-2 rounded-full transition-all duration-500"
                  style={{ width: `${((job.loss_history?.length ?? 0) / job.epochs) * 100}%` }}
                />
              </div>
            </div>
          )}

          {/* Live loss chart */}
          {job.loss_history && job.loss_history.length > 0 && (
            <div className="mb-4">
              <p className="text-sm font-medium text-gray-700 mb-2">Training Loss per Epoch</p>
              <div className="flex items-end gap-2 h-16">
                {job.loss_history.map((loss, i) => {
                  const maxLoss = Math.max(...job.loss_history);
                  const height = maxLoss > 0 ? (loss / maxLoss) * 100 : 0;
                  return (
                    <div key={i} className="flex flex-col items-center flex-1">
                      <span className="text-xs text-gray-500 mb-1">{loss.toFixed(3)}</span>
                      <div
                        className="w-full bg-blue-400 rounded-t"
                        style={{ height: `${Math.max(height, 4)}%`, minHeight: "4px" }}
                        title={`Epoch ${i + 1}: ${loss}`}
                      />
                      <span className="text-xs text-gray-400 mt-1">E{i + 1}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {job.status === "completed" && (
            <div className="p-3 bg-green-50 border border-green-200 rounded-lg text-sm text-green-700">
              Training complete! Adapter weights saved. Ready for evaluation.
            </div>
          )}

          {job.status === "failed" && (
            <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-700">
              Job failed. Check backend logs for details.
            </div>
          )}
        </>
      )}
    </section>
  );
}

// ─── Evaluation Panel ─────────────────────────────────────────────────────────
function EvaluationPanel({ jobId }) {
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState("");

  const runEval = async () => {
    setError("");
    setLoading(true);
    try {
      const data = await api(`/api/evaluate/${jobId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_samples: 10 }),
      });
      setResults(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
      <h2 className="text-lg font-semibold text-gray-800 mb-4">4 · Evaluate</h2>

      <button
        onClick={runEval}
        disabled={loading || !jobId}
        className="mb-4 py-2 px-4 bg-purple-600 hover:bg-purple-700 disabled:bg-gray-300 text-white font-semibold rounded-lg text-sm"
      >
        {loading ? "Running evaluation…" : "Run BLEU + ROUGE + LLM Judge"}
      </button>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-700 mb-4">{error}</div>
      )}

      {results && (
        <>
          <p className="text-sm text-gray-500 mb-3">Evaluated on {results.sample_count} samples</p>

          <div className="mb-4">
            <p className="text-sm font-semibold text-gray-700 mb-2">Fine-tuned Model Scores</p>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <MetricCard label="ROUGE-1" value={results.finetuned_model.rouge.rouge1}
                delta={results.improvement_summary.rouge1_delta} />
              <MetricCard label="ROUGE-2" value={results.finetuned_model.rouge.rouge2} />
              <MetricCard label="ROUGE-L" value={results.finetuned_model.rouge.rougeL}
                delta={results.improvement_summary.rougeL_delta} />
              <MetricCard label="BLEU" value={results.finetuned_model.bleu}
                delta={results.improvement_summary.bleu_delta} />
            </div>
          </div>

          {/* LLM Judge Results */}
          {results.llm_judge_results?.length > 0 && (
            <div>
              <p className="text-sm font-semibold text-gray-700 mb-2">LLM-as-Judge Verdicts</p>
              <div className="space-y-2">
                {results.llm_judge_results.map((j, i) => (
                  <div key={i} className="border border-gray-200 rounded-lg p-3">
                    <div className="flex items-center gap-2 mb-1">
                      <span className={`text-xs font-bold px-2 py-0.5 rounded-full ${
                        j.winner === "finetuned" ? "bg-green-100 text-green-800" :
                        j.winner === "base" ? "bg-orange-100 text-orange-800" :
                        "bg-gray-100 text-gray-600"
                      }`}>
                        {j.winner === "finetuned" ? "Fine-tuned wins" :
                         j.winner === "base" ? "Base wins" : "Tie"}
                      </span>
                      <span className="text-xs text-gray-400">confidence: {j.confidence}</span>
                    </div>
                    <p className="text-xs text-gray-600">{j.reasoning}</p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}

// ─── Side-by-Side Comparison ──────────────────────────────────────────────────
function ComparePanel({ jobId }) {
  const [prompt, setPrompt] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const compare = async () => {
    if (!prompt.trim()) { setError("Enter a prompt."); return; }
    setError("");
    setLoading(true);
    try {
      const data = await api("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: jobId, prompt: prompt.trim(), max_tokens: 150 }),
      });
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const JudgeBadge = ({ winner }) => (
    <span className={`inline-flex items-center gap-1 px-3 py-1 rounded-full text-sm font-bold ${
      winner === "finetuned" ? "bg-green-100 text-green-800" :
      winner === "base" ? "bg-orange-100 text-orange-800" :
      "bg-gray-100 text-gray-600"
    }`}>
      {winner === "finetuned" ? "🏆 Fine-tuned wins" :
       winner === "base" ? "🏅 Base model wins" : "🤝 Tie"}
    </span>
  );

  return (
    <section className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
      <h2 className="text-lg font-semibold text-gray-800 mb-4">5 · Side-by-Side Comparison</h2>

      <div className="mb-4">
        <label className="block text-sm font-medium text-gray-700 mb-1">Test Prompt</label>
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={3}
          placeholder="Enter a prompt to compare base vs fine-tuned responses…"
          className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm resize-none focus:outline-none focus:ring-2 focus:ring-blue-400"
        />
      </div>

      <button
        onClick={compare}
        disabled={loading || !jobId}
        className="mb-4 py-2 px-4 bg-indigo-600 hover:bg-indigo-700 disabled:bg-gray-300 text-white font-semibold rounded-lg text-sm"
      >
        {loading ? "Running inference…" : "Compare Responses"}
      </button>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-700 mb-4">{error}</div>
      )}

      {result && (
        <>
          {result.judge && (
            <div className="flex items-start gap-3 mb-4 p-3 bg-gray-50 border border-gray-200 rounded-lg">
              <JudgeBadge winner={result.judge.winner} />
              <p className="text-sm text-gray-600">{result.judge.reasoning}</p>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="border border-gray-200 rounded-lg overflow-hidden">
              <div className="bg-orange-50 px-4 py-2 border-b border-gray-200">
                <p className="text-sm font-semibold text-orange-800">Base Model</p>
                <p className="text-xs text-orange-600">{result.base_model}</p>
              </div>
              <div className="p-4 text-sm text-gray-700 whitespace-pre-wrap min-h-24 bg-white">
                {result.base_response || <span className="text-gray-400 italic">No output</span>}
              </div>
            </div>

            <div className="border border-green-200 rounded-lg overflow-hidden">
              <div className="bg-green-50 px-4 py-2 border-b border-green-200">
                <p className="text-sm font-semibold text-green-800">Fine-Tuned Model</p>
                <p className="text-xs text-green-600">LoRA adapter applied</p>
              </div>
              <div className="p-4 text-sm text-gray-700 whitespace-pre-wrap min-h-24 bg-white">
                {result.finetuned_response || <span className="text-gray-400 italic">No output</span>}
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  );
}

// ─── Job History ──────────────────────────────────────────────────────────────
function JobHistory({ onSelect }) {
  const [jobs, setJobs] = useState([]);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const data = await api("/api/jobs");
      setJobs(data);
    } catch (_) {}
    finally { setLoading(false); }
  };

  useEffect(() => { load(); }, []);

  if (jobs.length === 0) return null;

  return (
    <section className="bg-white rounded-xl border border-gray-200 shadow-sm p-6">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-lg font-semibold text-gray-800">Previous Jobs</h2>
        <button onClick={load} className="text-sm text-blue-600 hover:underline">
          {loading ? "Loading…" : "Refresh"}
        </button>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs text-gray-500 border-b border-gray-200">
              <th className="pb-2 pr-4">Job ID</th>
              <th className="pb-2 pr-4">Model</th>
              <th className="pb-2 pr-4">Status</th>
              <th className="pb-2 pr-4">Epochs</th>
              <th className="pb-2 pr-4">Created</th>
              <th className="pb-2"></th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((j) => (
              <tr key={j.id} className="border-b border-gray-100 hover:bg-gray-50">
                <td className="py-2 pr-4 font-mono text-xs">{j.id.slice(0, 8)}…</td>
                <td className="py-2 pr-4 text-xs">{j.base_model.split("/").pop()}</td>
                <td className="py-2 pr-4"><span className={badge(j.status)}>{j.status}</span></td>
                <td className="py-2 pr-4">{j.epochs}</td>
                <td className="py-2 pr-4 text-xs text-gray-400">
                  {new Date(j.created_at).toLocaleString()}
                </td>
                <td className="py-2">
                  {j.status === "completed" && (
                    <button onClick={() => onSelect(j.id)}
                      className="text-xs text-blue-600 hover:underline">
                      Load
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

// ─── Main Studio Component ────────────────────────────────────────────────────
export default function FineTuningStudio() {
  const [datasetPath, setDatasetPath] = useState("");
  const [jobId, setJobId] = useState("");
  const [jobCompleted, setJobCompleted] = useState(false);

  return (
    <div className="min-h-screen bg-gray-50 py-8 px-4">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-3xl font-bold text-gray-900">LLM Fine-Tuning Studio</h1>
          <p className="text-gray-500 mt-1">
            Upload a dataset → LoRA fine-tune → evaluate → compare base vs fine-tuned
          </p>
        </div>

        <div className="space-y-6">
          <JobHistory onSelect={(id) => { setJobId(id); setJobCompleted(true); }} />

          <DatasetUpload onUploaded={(r) => setDatasetPath(r.dataset_path)} />

          <FineTuneForm
            datasetPath={datasetPath}
            onJobStarted={(id) => { setJobId(id); setJobCompleted(false); }}
          />

          {jobId && (
            <JobStatus
              jobId={jobId}
              onCompleted={() => setJobCompleted(true)}
            />
          )}

          {jobCompleted && jobId && (
            <>
              <EvaluationPanel jobId={jobId} />
              <ComparePanel jobId={jobId} />
            </>
          )}
        </div>
      </div>
    </div>
  );
}
