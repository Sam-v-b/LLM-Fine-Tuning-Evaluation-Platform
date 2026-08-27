"""
FineTuner — LoRA fine-tuning using PEFT + HuggingFace Transformers.

Design decisions:
- Uses facebook/opt-125m as default: 125M params, runs on CPU in minutes for demos.
- LoRA targets q_proj & v_proj (attention projections): most parameter-efficient entry.
- TrainingArguments configured for CPU-safe settings with optional GPU acceleration.
- Adapter weights only (~1MB) are saved, not the full model (~500MB).
"""

import json
import logging
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
from datasets import Dataset as HFDataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


class EpochLossCallback(TrainerCallback):
    """Custom callback that captures per-epoch training loss."""

    def __init__(self, loss_callback: Optional[Callable[[int, float], None]] = None):
        self.loss_callback = loss_callback
        self.epoch_losses: List[float] = []

    def on_epoch_end(self, args, state, control, **kwargs):
        # The trainer logs loss as training progresses; grab the last logged value.
        if state.log_history:
            recent = [e for e in state.log_history if "loss" in e]
            if recent:
                loss = recent[-1]["loss"]
                epoch = int(state.epoch)
                self.epoch_losses.append(loss)
                logger.info(f"Epoch {epoch} complete — loss: {loss:.6f}")
                if self.loss_callback:
                    self.loss_callback(epoch, loss)


class FineTuner:
    """
    Orchestrates LoRA fine-tuning on a causal language model.

    LoRA recap:
    - Freezes all original weights.
    - Adds low-rank matrices A (d×r) and B (r×d) to selected layers.
    - Only A and B are trained: parameter count = 2 × r × d per layer.
    - For OPT-125m with r=8: ~65K trainable params vs 125M total — 0.05%.
    """

    def __init__(
        self,
        base_model: str = "facebook/opt-125m",
        lora_rank: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        learning_rate: float = 2e-4,
    ):
        self.base_model = base_model
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.learning_rate = learning_rate

    def _load_model_and_tokenizer(self):
        logger.info(f"Loading base model: {self.base_model}")
        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model,
            padding_side="right",
            trust_remote_code=False,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch.float32,   # float32 for CPU stability
            low_cpu_mem_usage=True,
        )
        return model, tokenizer

    def _apply_lora(self, model):
        """Inject LoRA adapters into the model's attention projections."""
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=["q_proj", "v_proj"],  # query + value projections
            bias="none",
            inference_mode=False,
        )
        peft_model = get_peft_model(model, lora_config)
        peft_model.print_trainable_parameters()
        return peft_model

    def _prepare_dataset(self, dataset_path: str, tokenizer, max_length: int = 256) -> HFDataset:
        """
        Reads JSONL with {prompt, completion} pairs.
        Concatenates them as: <prompt>\n\n<completion><eos>
        Tokenizes and pads/truncates to max_length.
        """
        records = []
        with open(dataset_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    text = f"{row['prompt'].strip()}\n\n{row['completion'].strip()}{tokenizer.eos_token}"
                    records.append({"text": text})

        if not records:
            raise ValueError("Dataset is empty.")

        logger.info(f"Loaded {len(records)} training examples from {dataset_path}")

        def tokenize(batch):
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors=None,  # return lists for HF Dataset
            )

        hf_dataset = HFDataset.from_list(records)
        tokenized = hf_dataset.map(tokenize, batched=True, remove_columns=["text"])
        tokenized.set_format(type="torch")
        return tokenized

    def train(
        self,
        dataset_path: str,
        output_dir: str,
        epochs: int = 3,
        loss_callback: Optional[Callable[[int, float], None]] = None,
    ) -> Dict:
        """
        Full training loop.

        Args:
            dataset_path: Path to JSONL training file.
            output_dir: Where to save adapter weights.
            epochs: Number of training epochs.
            loss_callback: Called after each epoch with (epoch_num, loss).

        Returns:
            Dict with training summary including loss history.
        """
        model, tokenizer = self._load_model_and_tokenizer()
        peft_model = self._apply_lora(model)
        dataset = self._prepare_dataset(dataset_path, tokenizer)

        # Split for train/validation (90/10)
        split = dataset.train_test_split(test_size=0.1, seed=42)
        train_ds = split["train"]
        eval_ds = split["test"]

        epoch_callback = EpochLossCallback(loss_callback=loss_callback)

        # Detect device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Training on device: {device}")

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=self.learning_rate,
            weight_decay=0.01,
            warmup_ratio=0.1,
            lr_scheduler_type="cosine",
            logging_steps=5,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            report_to="none",          # disable wandb/tensorboard by default
            fp16=torch.cuda.is_available(),   # only when GPU available
            dataloader_num_workers=0,  # safer for forked processes in Docker
            remove_unused_columns=False,
            no_cuda=(device == "cpu"),
        )

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,  # causal LM, not masked LM
        )

        trainer = Trainer(
            model=peft_model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=data_collator,
            callbacks=[epoch_callback],
        )

        logger.info("Starting LoRA fine-tuning...")
        train_result = trainer.train()

        # Save only the LoRA adapter weights (not the full model)
        logger.info(f"Saving adapter weights to {output_dir}")
        peft_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        summary = {
            "output_dir": output_dir,
            "epochs_trained": epochs,
            "loss_history": epoch_callback.epoch_losses,
            "train_runtime_seconds": round(train_result.metrics.get("train_runtime", 0), 2),
            "samples_per_second": round(train_result.metrics.get("train_samples_per_second", 0), 2),
            "trainable_params": sum(p.numel() for p in peft_model.parameters() if p.requires_grad),
        }

        logger.info(f"Fine-tuning complete: {json.dumps(summary, indent=2)}")
        return summary
