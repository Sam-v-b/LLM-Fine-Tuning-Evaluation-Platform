"""
SQLAlchemy models for the fine-tuning platform.
"""

import enum
from datetime import datetime

from sqlalchemy import Column, DateTime, Enum, Float, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class JobStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class FineTuneJob(Base):
    """
    Tracks the lifecycle of a single LoRA fine-tuning run.

    Columns:
        id             - UUID hex string, primary key.
        dataset_path   - Absolute path to the uploaded JSONL file.
        adapter_path   - Path where LoRA adapter weights are saved (set on completion).
        status         - Current job status (pending → running → completed/failed).
        base_model     - HuggingFace model ID used as the starting point.
        epochs         - Number of training epochs requested.
        lora_rank      - LoRA rank r (controls adapter capacity).
        lora_alpha     - LoRA alpha scaling factor.
        learning_rate  - AdamW learning rate used during training.
        loss_history   - JSON array of per-epoch training losses, appended live.
        rouge_scores   - JSON dict {"base": {...}, "finetuned": {...}} after evaluation.
        bleu_score     - Corpus BLEU score of the fine-tuned model after evaluation.
        error_message  - Populated if status=failed.
        created_at     - UTC timestamp when the job was created.
        completed_at   - UTC timestamp when training finished (success or failure).
    """

    __tablename__ = "finetune_jobs"

    id = Column(String(64), primary_key=True, index=True)
    dataset_path = Column(String(1024), nullable=False)
    adapter_path = Column(String(1024), nullable=True)

    status = Column(
        Enum(JobStatus, name="job_status_enum"),
        nullable=False,
        default=JobStatus.PENDING,
    )

    base_model = Column(String(256), nullable=False, default="facebook/opt-125m")

    # Training hyperparameters
    epochs = Column(Integer, nullable=False, default=3)
    lora_rank = Column(Integer, nullable=False, default=8)
    lora_alpha = Column(Integer, nullable=False, default=32)
    learning_rate = Column(Float, nullable=False, default=2e-4)

    # Live progress & evaluation results (stored as JSON)
    loss_history = Column(JSONB, nullable=True)   # e.g. [2.4, 1.8, 1.3]
    rouge_scores = Column(JSONB, nullable=True)   # e.g. {"base": {...}, "finetuned": {...}}
    bleu_score = Column(Float, nullable=True)

    error_message = Column(String(2048), nullable=True)

    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)

    def __repr__(self):
        return (
            f"<FineTuneJob id={self.id[:8]} status={self.status} "
            f"model={self.base_model} epochs={self.epochs}>"
        )
