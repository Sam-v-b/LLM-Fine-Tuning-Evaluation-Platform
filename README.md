# Project 9 — LLM Fine-Tuning & Evaluation Platform

A full-stack web application for dataset-driven LoRA fine-tuning of language models,
with automated evaluation (ROUGE, BLEU, LLM-as-judge) and side-by-side comparison
of base vs fine-tuned model outputs.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Browser (React/Vite)                      │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┐  ┌────────────┐  │
│  │ Dataset  │  │  FineTune    │  │  Eval    │  │  Compare   │  │
│  │ Upload   │  │  Config +    │  │  Panel   │  │  Side-by   │  │
│  │  Panel   │  │  Status      │  │ ROUGE /  │  │  Side      │  │
│  │  drag&   │  │  progress    │  │  BLEU /  │  │  + Judge   │  │
│  │  drop    │  │  loss chart  │  │  Judge   │  │  verdict   │  │
│  └────┬─────┘  └──────┬───────┘  └────┬─────┘  └─────┬──────┘  │
│       │               │               │               │          │
└───────┼───────────────┼───────────────┼───────────────┼──────────┘
        │     REST API  │               │               │
        ▼               ▼               ▼               ▼
┌─────────────────────────────────────────────────────────────────┐
│                   FastAPI Backend (Python)                        │
│                                                                   │
│  POST /api/datasets/upload ────► validates JSONL, stores file    │
│  POST /api/finetune/start  ────► queues background job           │
│  GET  /api/finetune/status ────► polls job + loss history        │
│  POST /api/evaluate/{id}   ────► BLEU + ROUGE + LLM judge       │
│  POST /api/compare         ────► base vs fine-tuned inference    │
│  GET  /api/jobs            ────► job history list                │
│                                                                   │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐    │
│  │  FineTuner  │  │  Evaluator   │  │     Inferencer        │    │
│  │  PEFT+LoRA  │  │ ROUGE, BLEU  │  │  base / adapter load  │    │
│  │  HF Trainer │  │ LLM-as-judge │  │  in-process cache     │    │
│  └──────┬──────┘  └──────────────┘  └──────────────────────┘    │
│         │                                                          │
└─────────┼──────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────┐    ┌───────────────────────┐
│   PostgreSQL 16      │    │   Filesystem Volumes   │
│  FineTuneJob table   │    │  /app/datasets  (JSONL)│
│  (status, loss,      │    │  /app/adapters  (PEFT) │
│   rouge, bleu, …)    │    │  /app/model_cache (HF) │
└─────────────────────┘    └───────────────────────┘
```

---

## Tech Stack

| Layer       | Technology                                  |
|-------------|---------------------------------------------|
| Frontend    | React 18, Vite, Tailwind CSS                |
| Backend     | FastAPI, Uvicorn, Python 3.11               |
| ML          | HuggingFace Transformers, PEFT, Datasets    |
| Training    | PyTorch, Accelerate, LoRA via PEFT          |
| Evaluation  | HF Evaluate, rouge-score, NLTK, OpenAI API  |
| Database    | PostgreSQL 16, SQLAlchemy 2.0               |
| Container   | Docker Compose, nginx (SPA proxy)           |

---

## Key Concept: LoRA (Low-Rank Adaptation)

### The Problem LoRA Solves

Full fine-tuning updates every parameter of a model. For GPT-3 (175B params),
that requires ~350GB of VRAM just to store gradients — completely impractical for
most organizations.

### The LoRA Insight

Pre-trained model weights live in a high-dimensional space, but the updates needed
for a specific task have a much lower *intrinsic rank*. This means the weight delta
ΔW can be approximated as a product of two small matrices:

```
ΔW = A × B

where:
  W ∈ ℝ^(d × d)   — original weight matrix (frozen)
  A ∈ ℝ^(d × r)   — low-rank matrix (trained), initialized randomly
  B ∈ ℝ^(r × d)   — low-rank matrix (trained), initialized to zero

  r << d  (rank is much smaller than dimension)
```

At initialization, B=0 so ΔW=0 — the fine-tuned model starts identical to base.
During training only A and B are updated. At inference, the adapter can be
**merged** into W: W' = W + α/r × A×B (no latency overhead).

### Parameter Count Example (OPT-125m, r=8)

```
A standard attention layer has d=768
LoRA adds: 2 × (768 × 8 + 8 × 768) = 24,576 params per layer
OPT-125m has 12 layers → ~295K trainable params
Total model params: 125M
Trainable fraction: 0.24%
```

This platform targets `q_proj` and `v_proj` — query and value attention projections —
which have been empirically shown to give the best fine-tuning signal per parameter.

### Why It Works

The key paper finding: the weight updates ΔW in full fine-tuning have a very low
effective rank, even on large models. LoRA exploits this by constraining updates
to be exactly low-rank, trading a small amount of expressive power for a 99%+
reduction in trainable parameters.

---

## When to Fine-Tune vs RAG (Key Interview Question)

**Full answer for interviews:**

### Use RAG when:
- Your knowledge is **dynamic** (changes frequently — news, documentation, prices)
- Your data is **proprietary and large** (100K+ documents)
- You need **exact source attribution** (legal, medical compliance)
- You want to **avoid catastrophic forgetting** of general capabilities
- **Latency is acceptable** for retrieval (50-200ms extra)
- No labeled training data is available
- You need to add knowledge **without retraining** (instant updates)

### Use Fine-Tuning when:
- You need the model to learn a specific **style or format** (JSON output, SQL, domain tone)
- You have **high-quality labeled examples** (prompt → ideal completion pairs)
- The task requires **reasoning patterns** not just factual recall
- You want to **distill** a larger model's behavior into a smaller one
- **Inference cost and latency** must be minimized (no retrieval step)
- The domain vocabulary or syntax is highly specialized (medical coding, legal clauses)

### Use Both (RAG + Fine-Tuning) when:
- You need domain-specific style *and* up-to-date external knowledge
- Example: a customer support bot that follows your brand tone (fine-tuned)
  and retrieves from a live knowledge base (RAG)

### Key Tradeoff Summary

| Dimension          | Fine-Tuning          | RAG                     |
|--------------------|----------------------|-------------------------|
| Knowledge update   | Retrain required     | Update vector store      |
| Latency            | Low (no retrieval)   | +50-200ms per query      |
| Data requirement   | Labeled pairs        | Raw documents            |
| Hallucination risk | Still present        | Grounded in retrieved doc|
| Style adaptation   | Excellent            | Poor                     |
| Cost               | Upfront training     | Per-query retrieval       |

---

## Evaluation Metrics Explained

### ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

Measures **recall** — how much of the reference text appears in the prediction.

```
ROUGE-1:  unigram overlap   (single words)
ROUGE-2:  bigram overlap    (word pairs)  
ROUGE-L:  longest common subsequence (captures sentence structure)

F1 = 2 × (precision × recall) / (precision + recall)
```

Best for: summarization, translation, tasks with reference answers.

Weakness: doesn't capture semantic equivalence.
`"the car was red"` vs `"the vehicle was crimson"` → ROUGE ≈ 0 (no shared tokens).

### BLEU (Bilingual Evaluation Understudy)

Measures **precision** — how much of the prediction appears in the reference.
Adds a **brevity penalty** to discourage trivially short outputs.

```
BLEU = BP × exp(Σ wₙ × log(pₙ))

BP = brevity penalty = min(1, exp(1 - r/c))
pₙ = modified n-gram precision (1 to 4)
wₙ = uniform weights (1/4 each)
```

Best for: machine translation (where it was designed).

Weakness: poor correlation with human judgment on open-ended generation.
High BLEU doesn't always mean a good response.

### LLM-as-Judge

Uses a capable LLM (GPT-4o-mini by default) to do **pairwise preference** evaluation.

Advantages:
- Captures semantic quality, coherence, helpfulness
- Works when there is no single "correct" answer
- Correlates better with human preference than n-gram metrics

Implementation here:
- Prompt shows the judge Response A (base) and Response B (fine-tuned)
- Judge outputs: `winner`, `confidence`, `reasoning`
- Uses `response_format: json_object` for structured output
- Temperature=0 for deterministic, reproducible judgments

Weakness: judge bias (prefers verbose responses, position bias toward A or B),
cost, and non-reproducibility across model versions.

---

## Quick Start

### Prerequisites
- Docker & Docker Compose
- 8GB RAM minimum (16GB recommended for faster training)
- GPU optional — CPU fine-tuning works for `facebook/opt-125m`

### 1. Clone and configure

```bash
git clone <repo-url> && cd 9-llm-finetuning-platform
cp .env.example .env
# Edit .env: set OPENAI_API_KEY for LLM-as-judge (optional)
```

### 2. Start all services

```bash
docker compose up --build
```

First run downloads `facebook/opt-125m` (~500MB) — subsequent runs use the cache.

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API docs: http://localhost:8000/docs

### 3. Prepare a sample dataset

```bash
cat > sample.jsonl << 'EOF'
{"prompt": "What is the capital of France?", "completion": "The capital of France is Paris."}
{"prompt": "Explain photosynthesis in one sentence.", "completion": "Photosynthesis is the process by which plants use sunlight, water, and CO2 to produce glucose and oxygen."}
{"prompt": "What does CPU stand for?", "completion": "CPU stands for Central Processing Unit, the primary processor in a computer."}
EOF
```

### 4. Use the UI
1. Open http://localhost:3000
2. Drag & drop `sample.jsonl`
3. Configure epochs/LoRA rank → Start Fine-Tuning
4. Watch live loss chart update every 3 seconds
5. Click "Run Evaluation" when complete
6. Enter a test prompt → compare base vs fine-tuned responses

---

## API Endpoints

### POST /api/datasets/upload
Upload a JSONL dataset file.

```bash
curl -X POST http://localhost:8000/api/datasets/upload \
  -F "file=@sample.jsonl"
```

Response:
```json
{
  "dataset_path": "/app/datasets/abc123_sample.jsonl",
  "filename": "abc123_sample.jsonl",
  "row_count": 3,
  "preview": [{"prompt": "...", "completion": "..."}]
}
```

### POST /api/finetune/start
Start a fine-tuning job (runs in background).

```bash
curl -X POST http://localhost:8000/api/finetune/start \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_path": "/app/datasets/abc123_sample.jsonl",
    "epochs": 3,
    "lora_rank": 8,
    "lora_alpha": 32,
    "learning_rate": 0.0002,
    "base_model": "facebook/opt-125m"
  }'
```

### GET /api/finetune/status/{job_id}
Poll job status and live loss history.

```bash
curl http://localhost:8000/api/finetune/status/JOB_ID
```

### POST /api/evaluate/{job_id}
Run BLEU + ROUGE + LLM-as-judge on completed job.

```bash
curl -X POST http://localhost:8000/api/evaluate/JOB_ID \
  -H "Content-Type: application/json" \
  -d '{"max_samples": 10}'
```

### POST /api/compare
Side-by-side inference comparison.

```bash
curl -X POST http://localhost:8000/api/compare \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "JOB_ID",
    "prompt": "What is machine learning?",
    "max_tokens": 150
  }'
```

### GET /api/jobs
List all fine-tuning jobs.

```bash
curl http://localhost:8000/api/jobs
```

---

## Project Structure

```
9-llm-finetuning-platform/
├── docker-compose.yml
├── README.md
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                  # FastAPI app + routes
│   ├── ml/
│   │   ├── finetuner.py         # LoRA training with PEFT
│   │   ├── evaluator.py         # ROUGE, BLEU, LLM-as-judge
│   │   └── inferencer.py        # Model inference + caching
│   └── models/
│       └── job.py               # SQLAlchemy FineTuneJob model
└── frontend/
    ├── Dockerfile
    ├── nginx.conf
    ├── package.json
    ├── vite.config.js
    ├── tailwind.config.js
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx
        ├── index.css
        └── components/
            └── FineTuningStudio.jsx   # Complete UI
```

---

## Interview Talking Points

### 1. "Walk me through the LoRA implementation"
"We use HuggingFace PEFT to inject LoRA adapters into `q_proj` and `v_proj` of
OPT-125m. We freeze all original weights, initialize B=0 so the model starts
identical to base, then train only A and B matrices. With r=8, we train ~295K
parameters instead of 125M — about 0.24%. After training we call `merge_and_unload()`
to fuse the adapter back into W for zero-latency inference."

### 2. "How do you evaluate fine-tuning quality?"
"Three layers: ROUGE/BLEU for n-gram overlap against reference completions —
these are fast and deterministic. LLM-as-judge for open-ended quality where
there's no single right answer — we send base and fine-tuned responses to
GPT-4o-mini for pairwise preference. And side-by-side human inspection via
the compare endpoint. Each metric has blind spots, so we use all three."

### 3. "Why async for fine-tuning jobs?"
"Training can take minutes to hours. We use FastAPI's `BackgroundTasks` to run
training in a thread pool, immediately returning a job ID. The frontend polls
`/api/finetune/status/{id}` every 3 seconds to get live loss updates. This
pattern avoids HTTP timeouts and keeps the API responsive."

### 4. "How does the model cache work?"
"The `inferencer.py` keeps a FIFO in-process dict keyed by `(model_path, is_adapter)`.
For adapters we call `merge_and_unload()` which fuses LoRA weights into the base
model — subsequent inference is as fast as running the original model with no
adapter overhead. The cache evicts the oldest entry when it exceeds 3 models,
which balances memory vs cold-start latency."

### 5. "What's the tradeoff between LoRA rank and performance?"
"Higher rank r gives the adapter more capacity to represent complex transformations
— better fit on the training data. But it also increases parameter count (2×r×d per
layer) and risks overfitting on small datasets. r=8 is the sweet spot for small
demos. Production fine-tunes on larger models often use r=16 to r=64 with careful
monitoring of train vs eval loss gap."

### 6. "How would you scale this to production?"
"Replace BackgroundTasks with Celery + Redis for distributed training jobs.
Add a GPU worker pool — each worker loads the model once and handles multiple
fine-tunes sequentially. Store adapters in S3/GCS instead of local filesystem.
Add authentication, rate limiting, and job quotas. Use a proper experiment
tracking tool like MLflow or W&B for systematic hyperparameter comparison."
