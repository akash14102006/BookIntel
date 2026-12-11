import json
import os
from datetime import datetime, timezone
from typing import Dict

from flask import current_app


def _safe_ratio(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return part / total


def _fallback_overlap_score(reference: str, prediction: str) -> Dict[str, float]:
    ref_tokens = reference.lower().split()
    pred_tokens = prediction.lower().split()
    ref_set = set(ref_tokens)
    pred_set = set(pred_tokens)
    overlap = len(ref_set.intersection(pred_set))

    precision = _safe_ratio(overlap, len(pred_set))
    recall = _safe_ratio(overlap, len(ref_set))
    f1 = _safe_ratio(2 * precision * recall, (precision + recall)) if (precision + recall) else 0.0

    return {
        "rouge1_f": round(f1, 4),
        "rougeL_f": round(f1, 4),
    }


def compute_rouge_scores(reference: str, prediction: str) -> Dict[str, float]:
    if not reference or not prediction:
        return {"rouge1_f": 0.0, "rouge2_f": 0.0, "rougeL_f": 0.0}

    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return {
            "rouge1_f": round(scores["rouge1"].fmeasure, 4),
            "rouge2_f": round(scores["rouge2"].fmeasure, 4),
            "rougeL_f": round(scores["rougeL"].fmeasure, 4),
        }
    except Exception:
        fallback = _fallback_overlap_score(reference, prediction)
        fallback["rouge2_f"] = 0.0
        return fallback


def log_rouge_scores(book_id: int, scores_by_type: Dict[str, Dict[str, float]]) -> None:
    log_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "book_id": book_id,
        "scores": scores_by_type,
    }

    instance_path = current_app.config.get("SQLALCHEMY_DATABASE_URI", "")
    base_dir = current_app.instance_path if hasattr(current_app, "instance_path") else os.getcwd()

    # Keep logs in instance directory for local deployments.
    log_dir = os.path.join(base_dir)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "rouge_scores.jsonl")

    with open(log_file, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(log_record, ensure_ascii=True) + "\n")

    current_app.logger.info("ROUGE scores logged for book_id=%s: %s", book_id, scores_by_type)
