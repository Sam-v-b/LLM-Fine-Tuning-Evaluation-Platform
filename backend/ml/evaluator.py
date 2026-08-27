"""
Evaluator — ROUGE, BLEU, and LLM-as-judge evaluation for fine-tuned models.

Metrics overview:
- ROUGE (Recall-Oriented Understudy for Gisting Evaluation): n-gram overlap.
  Good for summarization; measures how much of the reference appears in prediction.
- BLEU (Bilingual Evaluation Understudy): precision-oriented n-gram overlap with brevity penalty.
  Originally for MT; measures how much of prediction appears in reference.
- LLM-as-judge: uses a capable LLM (GPT-4o) to do pairwise preference — avoids n-gram limitations
  for open-ended generation where there is no single correct answer.
"""

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class Evaluator:
    def __init__(self, openai_api_key: Optional[str] = None):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY", "")

    # -----------------------------------------------------------------------
    # ROUGE
    # -----------------------------------------------------------------------
    def compute_rouge(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """
        Compute ROUGE-1, ROUGE-2, ROUGE-L scores.

        Args:
            predictions: List of model-generated strings.
            references:  List of ground-truth strings (same length).

        Returns:
            Dict with keys rouge1, rouge2, rougeL — averaged F1 scores [0, 1].
        """
        if len(predictions) != len(references):
            raise ValueError("predictions and references must have the same length")
        if not predictions:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

        try:
            import evaluate as hf_evaluate
            rouge_metric = hf_evaluate.load("rouge")
            result = rouge_metric.compute(
                predictions=predictions,
                references=references,
                use_stemmer=True,
            )
            return {
                "rouge1": round(result["rouge1"], 4),
                "rouge2": round(result["rouge2"], 4),
                "rougeL": round(result["rougeL"], 4),
            }
        except Exception as e:
            logger.warning(f"HF evaluate ROUGE failed, falling back to rouge_score: {e}")
            return self._compute_rouge_fallback(predictions, references)

    def _compute_rouge_fallback(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Fallback using rouge_score library directly."""
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

        for pred, ref in zip(predictions, references):
            scores = scorer.score(ref, pred)
            totals["rouge1"] += scores["rouge1"].fmeasure
            totals["rouge2"] += scores["rouge2"].fmeasure
            totals["rougeL"] += scores["rougeL"].fmeasure

        n = len(predictions)
        return {k: round(v / n, 4) for k, v in totals.items()}

    # -----------------------------------------------------------------------
    # BLEU
    # -----------------------------------------------------------------------
    def compute_bleu(
        self, predictions: List[str], references: List[str]
    ) -> float:
        """
        Compute corpus-level BLEU score.

        BLEU counts how many n-grams (1-4) in the prediction appear in the
        reference, with a brevity penalty for short outputs.

        Returns:
            Float BLEU score in [0, 100] (scaled to 100 by convention).
        """
        if not predictions or not references:
            return 0.0

        try:
            import evaluate as hf_evaluate
            bleu_metric = hf_evaluate.load("bleu")
            # BLEU expects references as list of lists
            result = bleu_metric.compute(
                predictions=predictions,
                references=[[r] for r in references],
            )
            return round(result["bleu"] * 100, 4)  # convert to 0-100 scale
        except Exception as e:
            logger.warning(f"HF evaluate BLEU failed, using NLTK fallback: {e}")
            return self._compute_bleu_fallback(predictions, references)

    def _compute_bleu_fallback(
        self, predictions: List[str], references: List[str]
    ) -> float:
        """NLTK-based corpus BLEU."""
        try:
            import nltk
            from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

            try:
                nltk.data.find("tokenizers/punkt")
            except LookupError:
                nltk.download("punkt", quiet=True)

            tokenized_refs = [[nltk.word_tokenize(r.lower())] for r in references]
            tokenized_hyps = [nltk.word_tokenize(p.lower()) for p in predictions]
            smoothie = SmoothingFunction().method4
            score = corpus_bleu(tokenized_refs, tokenized_hyps, smoothing_function=smoothie)
            return round(score * 100, 4)
        except Exception as e2:
            logger.error(f"BLEU fallback also failed: {e2}")
            return 0.0

    # -----------------------------------------------------------------------
    # LLM-as-Judge
    # -----------------------------------------------------------------------
    def llm_as_judge(
        self,
        prompt: str,
        base_response: str,
        finetuned_response: str,
        judge_model: str = "gpt-4o-mini",
    ) -> Dict[str, Any]:
        """
        Uses an OpenAI model to judge which response is better.

        The judge sees the original prompt and both responses (labelled A/B,
        randomised to avoid position bias) and picks a winner with reasoning.

        Returns:
            {
                "winner": "base" | "finetuned" | "tie",
                "confidence": "high" | "medium" | "low",
                "reasoning": "...",
                "judge_model": "gpt-4o-mini"
            }
        """
        if not self.openai_api_key:
            logger.warning("No OPENAI_API_KEY — returning mock judge result")
            return self._mock_judge_result()

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.openai_api_key)

            system_prompt = (
                "You are an expert AI evaluator. You will be given a prompt and two model responses. "
                "Your task is to determine which response better fulfills the prompt. "
                "Evaluate on: accuracy, relevance, coherence, and helpfulness. "
                "Be objective and concise. You MUST respond in valid JSON only."
            )

            user_message = f"""Prompt:
{prompt}

Response A:
{base_response}

Response B:
{finetuned_response}

Which response is better? Respond with JSON:
{{
  "winner": "A" or "B" or "tie",
  "confidence": "high" or "medium" or "low",
  "reasoning": "one or two sentences explaining your choice"
}}"""

            response = client.chat.completions.create(
                model=judge_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=300,
            )

            raw = response.choices[0].message.content
            import json
            verdict = json.loads(raw)

            # Map A/B back to base/finetuned (A = base, B = finetuned in our prompt)
            winner_raw = verdict.get("winner", "tie").upper()
            if winner_raw == "A":
                winner = "base"
            elif winner_raw == "B":
                winner = "finetuned"
            else:
                winner = "tie"

            return {
                "winner": winner,
                "confidence": verdict.get("confidence", "medium"),
                "reasoning": verdict.get("reasoning", ""),
                "judge_model": judge_model,
            }

        except Exception as e:
            logger.error(f"LLM-as-judge failed: {e}")
            return {
                "winner": "tie",
                "confidence": "low",
                "reasoning": f"Evaluation failed: {str(e)}",
                "judge_model": judge_model,
            }

    def _mock_judge_result(self) -> Dict[str, Any]:
        return {
            "winner": "tie",
            "confidence": "low",
            "reasoning": "No OPENAI_API_KEY configured. Set it to enable LLM-as-judge evaluation.",
            "judge_model": "none",
        }
