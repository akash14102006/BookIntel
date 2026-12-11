import os
import csv
import json
from typing import List
from .canonical_schema import TrainingExample

class HumanReviewManager:
    """Manages review queues and reviewable artifacts for dataset quality assurance."""

    @staticmethod
    def export_review_queue(examples: List[TrainingExample], output_dir: str) -> str:
        """Exports examples that require human verification (tables, comparisons, numeric data) to review.jsonl and review.csv."""
        review_dir = os.path.join(output_dir, "review")
        os.makedirs(review_dir, exist_ok=True)

        jsonl_path = os.path.join(review_dir, "review.jsonl")
        csv_path = os.path.join(review_dir, "review.csv")

        # Prioritize table QA, comparisons, and definition examples for review
        review_items = [
            ex for ex in examples
            if ex.category in ["table_qa", "comparison", "definition"] or ex.needs_review
        ]
        if not review_items:
            review_items = examples[:20]  # Review sample if none flagged

        # Write JSONL
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for item in review_items:
                f.write(json.dumps({
                    "example_id": item.example_id,
                    "category": item.category,
                    "user_question": next((m.content for m in item.messages if m.role == "user"), ""),
                    "assistant_answer": next((m.content for m in item.messages if m.role == "assistant"), ""),
                    "pages": item.provenance.page_numbers,
                    "section": item.provenance.section,
                    "status": "PENDING_REVIEW" # Can be ACCEPT, REJECT, EDIT
                }, ensure_ascii=False) + "\n")

        # Write CSV for human spreadsheet inspection
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["example_id", "category", "pages", "section", "user_question", "assistant_answer", "status"])
            for item in review_items:
                q = next((m.content for m in item.messages if m.role == "user"), "")
                a = next((m.content for m in item.messages if m.role == "assistant"), "")
                pages_str = ",".join(str(p) for p in item.provenance.page_numbers)
                writer.writerow([item.example_id, item.category, pages_str, item.provenance.section or "", q, a, "PENDING_REVIEW"])

        return jsonl_path
