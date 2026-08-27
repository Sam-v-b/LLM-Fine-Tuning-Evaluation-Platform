# llm-finetuning-platform

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C?logo=pytorch&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-0.11.1-FF6F00)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

End-to-end platform for LoRA fine-tuning causal language models on custom JSONL datasets — without touching the original weights. Upload a `{prompt, completion}` dataset, configure LoRA hyperparameters, watch epoch-by-epoch loss in real time, then evaluate the adapter with ROUGE, BLEU, and an LLM-as-judge pairwise verdict before doing a live side-by-side comparison against the base model. The platform trains only ~0.05% of parameters (≈65K of 125M for OPT-125m at rank 8), saves adapter weights to disk, and caches loaded models in-process for fast repeated inference.

---

## Features

| # | Feature | Detail |
|---|---------|--------|
| 1 | **JSONL Dataset Upload** | Drag-and-drop upload with server-side validation of `prompt`/`completion` keys on first 5 rows; UUID-prefixed file names prevent collisions |
| 2 | **LoRA Fine-Tuning** | PEFT `LoraConfig` targeting `q_proj` + `v_proj` projections; rank, alpha, dropout, LR all configurable; cosine LR schedule with 10% warmup; gradient accumulation × 4; `fp16` when GPU detected |
| 3 | **Live Training Progress** | `EpochLossCallback` writes per-epoch loss to PostgreSQL after each epoch; frontend polls `/api/finetune/status` every 3 s and renders an animated bar chart |
| 4 | **Adapter-Only Storage** | `peft_model.save_pretrained()` saves only LoRA adapter weights (~1 MB) — not the 500 MB base model |
| 5 | **In-Process Model Cache** | `Inferencer` keeps up to 3 `(model, tokenizer)` pairs in a FIFO cache keyed by `(model_path, is_adapter)`; adapter weights are `merge_and_unload()` fused at load time for faster inference |
| 6 | **ROUGE & BLEU Evaluation** | ROUGE-1/2/L (F1, stemmed) and corpus BLEU via HuggingFace `evaluate`; `rouge_score` and NLTK fallbacks when the primary library is unavailable |
| 7 | **LLM-as-Judge** | GPT-4o-mini judges A/B responses (A = base, B = fine-tuned) with `response_format=json_object`; returns `winner`, `confidence`, and `reasoning`; mock result when no API key is set |
| 8 | **Side-by-Side Compare** | `/api/compare` generates base and fine-tuned responses for any prompt and returns both alongside a live judge verdict |
| 9 | **Job History** | `FineTuneJob` ORM stores full lifecycle — hyperparams, loss history (JSONB), ROUGE/BLEU scores (JSONB), error message — with job list panel for re-loading past adapters |

---

## Tech Stack

### Backend & ML

| Layer | Technology | Version |
|-------|-----------|---------|
| API Framework | FastAPI + Uvicorn | 0.111.0 / 0.29.0 |
| LLM Training | HuggingFace Transformers | 4.41.2 |
| Parameter-Efficient FT | PEFT (LoRA) | 0.11.1 |
| Deep Learning | PyTorch | 2.3.1 |
| Datasets | HuggingFace datasets | 2.19.2 |
| Evaluation | HF evaluate + rouge-score + NLTK | 0.4.2 / 0.1.2 / 3.8.1 |
| LLM-as-Judge | OpenAI GPT-4o-mini | openai 1.30.5 |
| Training Acceleration | Accelerate | 0.30.1 |
| ORM | SQLAlchemy | 2.0.30 |
| Database Driver | psycopg2-binary | 2.9.9 |
| Migrations | Alembic | 1.13.1 |

### Infrastructure

| Component | Technology |
|-----------|-----------|
| Database | PostgreSQL 16 |
| Model Cache Volume | Docker named volume (`model_cache`) |
| Adapter Storage | Docker named volume (`adapter_storage`) |
| Dataset Storage | Docker named volume (`dataset_storage`) |
| Frontend Serving | Nginx (React 18 + Vite + Tailwind) |
| Containerisation | Docker Compose 3.9 |

---

## Architecture

```mermaid
graph TD
    U[User Browser] -->|drag-drop JSONL| FE[React 18 Frontend\nFineTuningStudio]
    FE -->|POST /api/datasets/upload| API[FastAPI Backend]
    FE -->|POST /api/finetune/start| API
    FE -->|GET /api/finetune/status/:id every 3s| API
    FE -->|POST /api/evaluate/:id| API
    FE -->|POST /api/compare| API

    API -->|store job row| PG[(PostgreSQL 16\nfinetune_jobs)]
    API -->|BackgroundTask| FT[FineTuner\nPEFT LoRA]
    FT -->|EpochLossCallback\nwrite loss_history| PG
    FT -->|save_pretrained\nadapter weights ~1MB| AV[(adapter_storage\nDocker volume)]

    API -->|run_inference\nbase model| IC[InProcessCache\nmax 3 entries FIFO]
    API -->|run_inference\nLoRA adapter| IC
    IC -->|merge_and_unload| MC[(model_cache\nDocker volume)]

    API -->|compute_rouge\ncompute_bleu| EV[Evaluator]
    API -->|llm_as_judge| OAI[OpenAI GPT-4o-mini]
```

---

## Training Flow

```mermaid
sequenceDiagram
    participant CLI as User / Browser
    participant API as FastAPI
    participant DB as PostgreSQL
    participant FT as FineTuner
    participant HF as HuggingFace Hub

    CLI->>API: POST /api/datasets/upload (JSONL)
    API-->>CLI: {dataset_path, row_count, preview}

    CLI->>API: POST /api/finetune/start {lora_rank=8, epochs=3}
    API->>DB: INSERT finetune_jobs (status=pending)
    API-->>CLI: {job_id}
    API->>FT: BackgroundTask.add_task(run_finetune_job)

    FT->>HF: AutoModelForCausalLM.from_pretrained(opt-125m)
    FT->>FT: apply LoraConfig(q_proj, v_proj, r=8)
    loop Each epoch
        FT->>FT: train step
        FT->>DB: UPDATE loss_history += [epoch_loss]
    end
    FT->>FT: peft_model.save_pretrained(adapter_path)
    FT->>DB: UPDATE status=completed, adapter_path

    loop Poll every 3s
        CLI->>API: GET /api/finetune/status/:id
        API->>DB: SELECT loss_history, status
        API-->>CLI: {status, loss_history[], epochs}
    end
```

---

## Evaluation Flow

```mermaid
flowchart LR
    A[Completed Job] --> B[Load dataset samples\nup to 10]
    B --> C1[Base model inference\nrun_inference opt-125m]
    B --> C2[LoRA adapter inference\nmerge_and_unload]
    C1 --> D[Evaluator]
    C2 --> D
    D --> E1[ROUGE-1/2/L\nhf evaluate + rouge_score fallback]
    D --> E2[Corpus BLEU\nhf evaluate + NLTK fallback]
    D --> E3[LLM-as-Judge\nGPT-4o-mini pairwise A/B]
    E1 --> F[improvement_summary\nrouge1_delta, rougeL_delta, bleu_delta]
    E2 --> F
    E3 --> G[winner + confidence + reasoning]
    F --> H[(Persist rouge_scores JSONB\nbleu_score to DB)]
```

---

## API Reference

### Upload Dataset
```http
POST /api/datasets/upload
Content-Type: multipart/form-data

file: <.jsonl file>
```
```json
{
  "dataset_path": "/app/datasets/abc123_train.jsonl",
  "filename": "abc123_train.jsonl",
  "row_count": 500,
  "preview": [
    {"prompt": "What is LoRA?", "completion": "LoRA is a parameter-efficient fine-tuning method..."}
  ]
}
```

### Start Fine-Tuning Job
```http
POST /api/finetune/start
Content-Type: application/json

{
  "dataset_path": "/app/datasets/abc123_train.jsonl",
  "epochs": 3,
  "lora_rank": 8,
  "lora_alpha": 32,
  "learning_rate": 0.0002,
  "base_model": "facebook/opt-125m"
}
```
```json
{"job_id": "f47ac10b58cc4372", "status": "pending"}
```

### Poll Job Status
```http
GET /api/finetune/status/{job_id}
```
```json
{
  "id": "f47ac10b58cc4372",
  "status": "running",
  "base_model": "facebook/opt-125m",
  "epochs": 3,
  "loss_history": [2.418, 1.832],
  "rouge_scores": null,
  "bleu_score": null,
  "created_at": "2024-07-15T10:00:00Z",
  "completed_at": null
}
```

### Run Evaluation
```http
POST /api/evaluate/{job_id}
Content-Type: application/json

{"max_samples": 10}
```
```json
{
  "job_id": "f47ac10b58cc4372",
  "sample_count": 10,
  "base_model": {"rouge": {"rouge1": 0.21, "rouge2": 0.08, "rougeL": 0.19}, "bleu": 3.42},
  "finetuned_model": {"rouge": {"rouge1": 0.34, "rouge2": 0.15, "rougeL": 0.31}, "bleu": 9.87},
  "llm_judge_results": [
    {"winner": "finetuned", "confidence": "high", "reasoning": "Fine-tuned response is more specific and on-topic.", "judge_model": "gpt-4o-mini"}
  ],
  "improvement_summary": {"rouge1_delta": 0.13, "rougeL_delta": 0.12, "bleu_delta": 6.45}
}
```

### Side-by-Side Compare
```http
POST /api/compare
Content-Type: application/json

{"job_id": "f47ac10b58cc4372", "prompt": "Explain gradient descent", "max_tokens": 150}
```
```json
{
  "prompt": "Explain gradient descent",
  "base_model": "facebook/opt-125m",
  "base_response": "Gradient descent is an optimization...",
  "finetuned_response": "Gradient descent iteratively adjusts model weights by computing...",
  "judge": {"winner": "finetuned", "confidence": "high", "reasoning": "Fine-tuned response is clearer."}
}
```

---

## Project Structure

```
llm-finetuning-platform/
├── backend/
│   ├── ml/
│   │   ├── finetuner.py          # LoRA training: FineTuner + EpochLossCallback
│   │   ├── evaluator.py          # ROUGE, BLEU, LLM-as-judge evaluation
│   │   └── inferencer.py         # In-process model cache + text generation
│   ├── models/
│   │   └── job.py                # FineTuneJob ORM + JobStatus enum
│   ├── main.py                   # FastAPI routes + background training task
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   └── src/
│       └── components/
│           └── FineTuningStudio.jsx  # 5-panel wizard (Upload→Config→Status→Eval→Compare)
├── docker-compose.yml
```

---

## Getting Started

```bash
# 1. Clone and configure
git clone https://github.com/yourusername/llm-finetuning-platform.git
cd llm-finetuning-platform
cp .env.example .env
# Set OPENAI_API_KEY in .env (optional — enables LLM-as-judge)

# 2. Build and start all services
docker compose up --build

# 3. Open the studio
open http://localhost:3000

# 4. Prepare a training dataset (JSONL format)
echo '{"prompt": "What is machine learning?", "completion": "Machine learning is a subset of AI..."}' > train.jsonl

# 5. Use the UI:
#    Upload → Configure LoRA → Start → Watch live loss → Evaluate → Compare
```

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql://finetune:finetune_secret@postgres:5432/finetunedb` | PostgreSQL connection string |
| `BASE_MODEL` | `facebook/opt-125m` | Default HuggingFace model ID |
| `ADAPTER_OUTPUT_DIR` | `/app/adapters` | Where LoRA adapter weights are saved |
| `DATASET_DIR` | `/app/datasets` | Where uploaded JSONL files are stored |
| `MODEL_CACHE_DIR` / `HF_HOME` | `/app/model_cache` | HuggingFace model download cache |
| `OPENAI_API_KEY` | *(empty)* | Required for LLM-as-judge; mock result returned if unset |

---

## Key Engineering Concepts

**LoRA parameter efficiency.** LoRA (Low-Rank Adaptation) freezes every original weight in the model and injects two small matrices — A (d×r) and B (r×d) — alongside selected linear layers. During training only A and B are updated, so for OPT-125m with rank 8 targeting `q_proj` and `v_proj`, the trainable parameter count is approximately 65K out of 125M total — 0.05%. This makes fine-tuning feasible on CPU in minutes for demonstration purposes and keeps the saved artifact to ~1 MB rather than 500 MB.

**Live loss persistence via callback.** Rather than waiting for training to finish, `EpochLossCallback` (a HuggingFace `TrainerCallback`) opens a fresh database session after each epoch and appends the latest loss value to the `loss_history` JSONB column. The frontend polls the status endpoint every three seconds and renders each epoch as a proportional bar, giving the user a real-time view of convergence without any WebSocket infrastructure.

**Adapter fusion for inference.** When a LoRA adapter is loaded for inference, the `Inferencer` calls `PeftModel.merge_and_unload()` immediately after loading. This fuses the low-rank matrices back into the base weight tensors and removes the PEFT wrapper entirely, resulting in a standard `AutoModelForCausalLM` that runs at the same speed as the base model with no adapter overhead on each forward pass. The fused model is stored in the in-process cache and reused for all subsequent requests.

**Dual-library evaluation with fallbacks.** Both ROUGE and BLEU evaluation attempt to use HuggingFace `evaluate` as the primary implementation. If that library is unavailable or raises an error, the `Evaluator` falls back silently — ROUGE to the `rouge_score` library directly, and BLEU to NLTK corpus BLEU with `SmoothingFunction.method4`. This makes the evaluation pipeline robust to environment differences without surfacing library installation issues to the user.

**LLM-as-judge with position-bias mitigation.** N-gram metrics like ROUGE and BLEU are poor proxies for open-ended generation quality because they require a single reference string. The `llm_as_judge` method uses GPT-4o-mini with `temperature=0` and `response_format=json_object` to perform pairwise preference between the base model output (labelled A) and the fine-tuned output (labelled B). The label mapping is transparent — A always corresponds to base, B to fine-tuned — and the judge is instructed to evaluate on accuracy, relevance, coherence, and helpfulness. The verdict is mapped back to `"base"`, `"finetuned"`, or `"tie"` and returned alongside a confidence level and a one-sentence rationale.
