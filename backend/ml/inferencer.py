"""
Inferencer — run text generation with a base model or a LoRA adapter.

Caches loaded models in-process to avoid reloading on every API call.
The cache is keyed by (model_path, is_adapter).
"""

import logging
import os
from typing import Dict, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-process model cache: {cache_key -> (model, tokenizer)}
# ---------------------------------------------------------------------------
_MODEL_CACHE: Dict[str, Tuple] = {}
_MAX_CACHE_ENTRIES = 3  # evict LRU when exceeded (simple FIFO for now)


def _get_or_load(
    model_path: str,
    is_adapter: bool = False,
    base_model: Optional[str] = None,
) -> Tuple:
    """
    Returns (model, tokenizer), loading from disk if not already cached.

    For LoRA adapters:
    - Loads the base model first.
    - Then loads the PEFT adapter on top of it.
    """
    cache_key = f"{model_path}|adapter={is_adapter}"

    if cache_key in _MODEL_CACHE:
        logger.debug(f"Cache hit for model: {cache_key}")
        return _MODEL_CACHE[cache_key]

    logger.info(f"Loading model: {model_path} (adapter={is_adapter})")

    if is_adapter:
        if not base_model:
            # Try reading base_model_name_or_path from the adapter config
            import json
            config_path = os.path.join(model_path, "adapter_config.json")
            if os.path.exists(config_path):
                with open(config_path) as f:
                    config = json.load(f)
                base_model = config.get("base_model_name_or_path", "facebook/opt-125m")
            else:
                base_model = "facebook/opt-125m"
                logger.warning(f"adapter_config.json not found, defaulting base to {base_model}")

        logger.info(f"Loading base model for adapter: {base_model}")
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )

        from peft import PeftModel
        model = PeftModel.from_pretrained(base, model_path)
        model = model.merge_and_unload()  # fuse adapter into weights for faster inference

        tokenizer = AutoTokenizer.from_pretrained(model_path)

    else:
        # Plain base model or HuggingFace Hub model
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()

    # Simple FIFO eviction if cache is full
    if len(_MODEL_CACHE) >= _MAX_CACHE_ENTRIES:
        oldest_key = next(iter(_MODEL_CACHE))
        logger.info(f"Evicting model from cache: {oldest_key}")
        del _MODEL_CACHE[oldest_key]

    _MODEL_CACHE[cache_key] = (model, tokenizer)
    return model, tokenizer


def run_inference(
    model_path: str,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 0.7,
    top_p: float = 0.9,
    is_adapter: bool = False,
    base_model: Optional[str] = None,
) -> str:
    """
    Generate text from a prompt using either a base model or a LoRA adapter.

    Args:
        model_path:  HuggingFace model name (e.g. "facebook/opt-125m")
                     OR path to a saved PEFT adapter directory.
        prompt:      Input text prompt.
        max_tokens:  Maximum new tokens to generate.
        temperature: Sampling temperature (0 = greedy, 1 = random).
        top_p:       Nucleus sampling threshold.
        is_adapter:  True if model_path points to a PEFT adapter directory.
        base_model:  Required when is_adapter=True; the underlying base model name.

    Returns:
        Generated text (prompt-stripped — only the completion).
    """
    model, tokenizer = _get_or_load(model_path, is_adapter=is_adapter, base_model=base_model)

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=(temperature > 0),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )

    # Decode only the newly generated tokens (exclude the prompt)
    prompt_length = input_ids.shape[1]
    generated_ids = output_ids[0][prompt_length:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return generated_text


def clear_model_cache():
    """Evict all cached models to free memory."""
    global _MODEL_CACHE
    _MODEL_CACHE.clear()
    logger.info("Model cache cleared.")
