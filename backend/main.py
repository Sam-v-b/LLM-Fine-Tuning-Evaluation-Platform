"""
LLM Fine-Tuning & Evaluation Platform — FastAPI Backend
"""
import asyncio
import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ml.evaluator import Evaluator
from ml.finetuner import FineTuner
from ml.inferencer import run_inference
from models.job import Base, FineTuneJob, JobStatus

# ---------------------------------------------------------------------------
# Config & Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://finetune:finetune_secret@localhost:5432/finetunedb")
DATASET_DIR = Path(os.getenv("DATASET_DIR", "/app/datasets"))
ADAPTER_DIR = Path(os.getenv("ADAPTER_OUTPUT_DIR", "/app/adapters"))
BASE_MODEL = os.getenv("BASE_MODEL", "facebook/opt-125m")

DATASET_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
Base.metadata.create_all(bind=engine)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="LLM Fine-Tuning & Evaluation Platform",
    description="Upload datasets, trigger LoRA fine-tuning, evaluate with metrics, compare base vs fine-tuned.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class FineTuneRequest(BaseModel):
    dataset_path: str
    epochs: int = Field(default=3, ge=1, le=20)
    lora_rank: int = Field(default=8, ge=1, le=64)
    lora_alpha: int = Field(default=32, ge=1, le=128)
    learning_rate: float = Field(default=2e-4, gt=0)
    base_model: str = Field(default="facebook/opt-125m")


class EvaluateRequest(BaseModel):
    sample_prompts: Optional[List[str]] = None
    max_samples: int = Field(default=10, ge=1, le=100)


class CompareRequest(BaseModel):
    job_id: str
    prompt: str
    max_tokens: int = Field(default=200, ge=10, le=1000)


class JobSummary(BaseModel):
    id: str
    status: str
    base_model: str
    dataset_path: str
    epochs: int
    loss_history: Optional[List[float]]
    rouge_scores: Optional[Dict[str, Any]]
    bleu_score: Optional[float]
    created_at: datetime
    completed_at: Optional[datetime]


# ---------------------------------------------------------------------------
# Background fine-tuning task
# ---------------------------------------------------------------------------
def run_finetune_job(job_id: str, request: FineTuneRequest):
    """Executed in a thread pool — long-running."""
    db = SessionLocal()
    try:
        job: FineTuneJob = db.query(FineTuneJob).filter(FineTuneJob.id == job_id).first()
        if not job:
            logger.error(f"Job {job_id} not found in DB")
            return

        job.status = JobStatus.RUNNING
        db.commit()

        adapter_path = str(ADAPTER_DIR / job_id)
        finetuner = FineTuner(
            base_model=request.base_model,
            lora_rank=request.lora_rank,
            lora_alpha=request.lora_alpha,
            learning_rate=request.learning_rate,
        )

        def loss_callback(epoch: int, loss: float):
            """Called after each epoch to persist progress."""
            _db = SessionLocal()
            try:
                _job = _db.query(FineTuneJob).filter(FineTuneJob.id == job_id).first()
                if _job:
                    history = _job.loss_history or []
                    history.append(round(loss, 6))
                    _job.loss_history = history
                    _db.commit()
            finally:
                _db.close()

        finetuner.train(
            dataset_path=request.dataset_path,
            output_dir=adapter_path,
            epochs=request.epochs,
            loss_callback=loss_callback,
        )

        job.status = JobStatus.COMPLETED
        job.adapter_path = adapter_path
        job.completed_at = datetime.utcnow()
        db.commit()
        logger.info(f"Job {job_id} completed. Adapter saved to {adapter_path}")

    except Exception as exc:
        logger.exception(f"Job {job_id} failed: {exc}")
        try:
            job.status = JobStatus.FAILED
            job.error_message = str(exc)
            db.commit()
        except Exception:
            pass
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/api/datasets/upload", summary="Upload a JSONL dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a JSONL file where each line is:
        {"prompt": "...", "completion": "..."}
    Returns the server-side path to reference in fine-tuning.
    """
    if not file.filename.endswith(".jsonl"):
        raise HTTPException(status_code=400, detail="Only .jsonl files are accepted.")

    safe_name = f"{uuid.uuid4().hex}_{file.filename}"
    dest = DATASET_DIR / safe_name

    contents = await file.read()

    # Validate format
    lines = [l.strip() for l in contents.decode("utf-8").splitlines() if l.strip()]
    if not lines:
        raise HTTPException(status_code=400, detail="File is empty.")

    errors = []
    for i, line in enumerate(lines[:5]):  # validate first 5 rows
        try:
            row = json.loads(line)
            if "prompt" not in row or "completion" not in row:
                errors.append(f"Line {i+1}: missing 'prompt' or 'completion' key")
        except json.JSONDecodeError as e:
            errors.append(f"Line {i+1}: invalid JSON — {e}")

    if errors:
        raise HTTPException(status_code=422, detail={"validation_errors": errors})

    dest.write_bytes(contents)
    logger.info(f"Dataset uploaded: {dest} ({len(lines)} rows)")

    return {
        "dataset_path": str(dest),
        "filename": safe_name,
        "row_count": len(lines),
        "preview": [json.loads(l) for l in lines[:3]],
    }


@app.post("/api/finetune/start", summary="Start a LoRA fine-tuning job")
async def start_finetune(request: FineTuneRequest, background_tasks: BackgroundTasks):
    dataset_file = Path(request.dataset_path)
    if not dataset_file.exists():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {request.dataset_path}")

    job_id = uuid.uuid4().hex
    db = SessionLocal()
    try:
        job = FineTuneJob(
            id=job_id,
            dataset_path=request.dataset_path,
            status=JobStatus.PENDING,
            base_model=request.base_model,
            epochs=request.epochs,
            lora_rank=request.lora_rank,
            lora_alpha=request.lora_alpha,
            learning_rate=request.learning_rate,
            loss_history=[],
            created_at=datetime.utcnow(),
        )
        db.add(job)
        db.commit()
    finally:
        db.close()

    background_tasks.add_task(run_finetune_job, job_id, request)
    logger.info(f"Fine-tuning job {job_id} queued.")

    return {"job_id": job_id, "status": "pending"}


@app.get("/api/finetune/status/{job_id}", response_model=JobSummary)
def get_job_status(job_id: str):
    db = SessionLocal()
    try:
        job: FineTuneJob = db.query(FineTuneJob).filter(FineTuneJob.id == job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return _job_to_summary(job)
    finally:
        db.close()


@app.post("/api/evaluate/{job_id}", summary="Run BLEU/ROUGE + LLM-as-judge evaluation")
async def evaluate_job(job_id: str, req: EvaluateRequest):
    db = SessionLocal()
    try:
        job: FineTuneJob = db.query(FineTuneJob).filter(FineTuneJob.id == job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != JobStatus.COMPLETED:
            raise HTTPException(status_code=400, detail=f"Job is not completed (status={job.status})")

        # Load dataset samples
        samples = []
        with open(job.dataset_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))

        samples = samples[: req.max_samples]
        if req.sample_prompts:
            samples = [{"prompt": p, "completion": ""} for p in req.sample_prompts]

        prompts = [s["prompt"] for s in samples]
        references = [s["completion"] for s in samples]

        # Generate from base model and fine-tuned adapter
        base_preds = [run_inference(job.base_model, p, max_tokens=150) for p in prompts]
        ft_preds = [run_inference(job.adapter_path, p, max_tokens=150, is_adapter=True, base_model=job.base_model) for p in prompts]

        evaluator = Evaluator()
        rouge_base = evaluator.compute_rouge(base_preds, references)
        rouge_ft = evaluator.compute_rouge(ft_preds, references)
        bleu_base = evaluator.compute_bleu(base_preds, references)
        bleu_ft = evaluator.compute_bleu(ft_preds, references)

        judge_results = []
        for prompt, base_r, ft_r in zip(prompts[:3], base_preds[:3], ft_preds[:3]):
            verdict = evaluator.llm_as_judge(prompt, base_r, ft_r)
            judge_results.append(verdict)

        result = {
            "job_id": job_id,
            "sample_count": len(samples),
            "base_model": {
                "rouge": rouge_base,
                "bleu": bleu_base,
            },
            "finetuned_model": {
                "rouge": rouge_ft,
                "bleu": bleu_ft,
            },
            "llm_judge_results": judge_results,
            "improvement_summary": {
                "rouge1_delta": round(rouge_ft["rouge1"] - rouge_base["rouge1"], 4),
                "rougeL_delta": round(rouge_ft["rougeL"] - rouge_base["rougeL"], 4),
                "bleu_delta": round(bleu_ft - bleu_base, 4),
            },
        }

        # Persist evaluation scores
        job.rouge_scores = {"base": rouge_base, "finetuned": rouge_ft}
        job.bleu_score = bleu_ft
        db.commit()

        return result
    finally:
        db.close()


@app.post("/api/compare", summary="Side-by-side base vs fine-tuned inference")
def compare_models(req: CompareRequest):
    db = SessionLocal()
    try:
        job: FineTuneJob = db.query(FineTuneJob).filter(FineTuneJob.id == req.job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != JobStatus.COMPLETED:
            raise HTTPException(status_code=400, detail="Job must be completed before comparing")

        base_response = run_inference(job.base_model, req.prompt, max_tokens=req.max_tokens)
        ft_response = run_inference(
            job.adapter_path,
            req.prompt,
            max_tokens=req.max_tokens,
            is_adapter=True,
            base_model=job.base_model,
        )

        evaluator = Evaluator()
        judge = evaluator.llm_as_judge(req.prompt, base_response, ft_response)

        return {
            "prompt": req.prompt,
            "base_model": job.base_model,
            "base_response": base_response,
            "finetuned_response": ft_response,
            "judge": judge,
        }
    finally:
        db.close()


@app.get("/api/jobs", response_model=List[JobSummary], summary="List all fine-tuning jobs")
def list_jobs():
    db = SessionLocal()
    try:
        jobs = db.query(FineTuneJob).order_by(FineTuneJob.created_at.desc()).all()
        return [_job_to_summary(j) for j in jobs]
    finally:
        db.close()


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _job_to_summary(job: FineTuneJob) -> JobSummary:
    return JobSummary(
        id=job.id,
        status=job.status,
        base_model=job.base_model,
        dataset_path=job.dataset_path,
        epochs=job.epochs,
        loss_history=job.loss_history,
        rouge_scores=job.rouge_scores,
        bleu_score=job.bleu_score,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )
