import re
import hashlib
from typing import List, Tuple, Dict, Any, Optional
from .canonical_schema import TrainingExample

class DatasetDeduplicator:
    """
    Three-Level Robust Deduplication System:
    - Level 1 (Exact): Normalized whitespace, punctuation, case matching on BOTH Question and Answer.
    - Level 2 (Near-Exact): Semantic matching on Question AND Answer for the same fact/entity.
    - Level 3 (Semantic): Retains controlled diverse retrieval patterns (up to 2 variants per fact),
      pruning redundant paraphrases without gutting valuable dataset examples.
    """

    def __init__(self, max_variants_per_fact: int = 2):
        self.max_variants_per_fact = max_variants_per_fact

    @staticmethod
    def _normalize_string(s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r'[^\w\s]', '', s)
        return re.sub(r'\s+', ' ', s)

    @staticmethod
    def _extract_numbers(text: str) -> List[str]:
        matches = re.findall(r'\b\d+(?:,\d{3})*(?:\.\d+)?%?\b', text)
        return [m.replace(',', '').rstrip('%') for m in matches if m]

    def deduplicate(self, examples: List[TrainingExample]) -> Tuple[List[TrainingExample], int]:
        unique_examples, report = self.global_deduplicate(examples)
        return unique_examples, report["duplicates_removed"]

    def global_deduplicate(
        self,
        examples: List[TrainingExample]
    ) -> Tuple[List[TrainingExample], Dict[str, Any]]:
        """
        Executes multi-tier global deduplication with explicit distinction between
        Exact duplicates, Near-Exact duplicates, and Semantic duplicates with diversity retention.
        """
        exact_pairs: Dict[str, TrainingExample] = {}
        by_question: Dict[str, List[Dict[str, Any]]] = {}
        fact_variant_counts: Dict[str, int] = {}
        unique_examples: List[TrainingExample] = []
        duplicate_records: List[Dict[str, Any]] = []
        by_document: Dict[str, int] = {}

        exact_count = 0
        near_exact_count = 0
        semantic_dup_count = 0
        retained_variants_count = 0
        cross_doc_count = 0
        intra_doc_count = 0

        for ex in examples:
            doc_id = ex.provenance.document_id or (ex.metadata.get("document_id") if ex.metadata else "unknown_doc")
            doc_name = ex.provenance.source_filename or (ex.metadata.get("source") if ex.metadata else "unknown_file")
            rec_id = str(ex.metadata.get("record_id", "")) if ex.metadata else ""

            user_msg = next((m.content for m in ex.messages if m.role == "user"), "")
            asst_msg = next((m.content for m in ex.messages if m.role == "assistant"), "")

            norm_q = self._normalize_string(user_msg)
            norm_a = self._normalize_string(asst_msg)

            if not norm_q or not norm_a:
                # Malformed empty content
                duplicate_records.append({
                    "duplicate_example_id": ex.example_id,
                    "duplicate_of_id": None,
                    "level": "LEVEL_1_EXACT",
                    "reason": "Empty or non-textual message content",
                    "source_document": doc_name,
                    "source_document_id": doc_id,
                    "duplicate_of_document": None,
                    "question": user_msg,
                    "similarity_score": 1.0
                })
                by_document[doc_name] = by_document.get(doc_name, 0) + 1
                exact_count += 1
                continue

            # LEVEL 1: Exact Duplicate (Normalized Question + Normalized Answer)
            qa_exact_key = f"{norm_q}:::{norm_a}"
            if qa_exact_key in exact_pairs:
                orig_ex = exact_pairs[qa_exact_key]
                is_cross = (orig_ex.provenance.document_id != doc_id)
                if is_cross:
                    cross_doc_count += 1
                else:
                    intra_doc_count += 1

                exact_count += 1
                by_document[doc_name] = by_document.get(doc_name, 0) + 1
                duplicate_records.append({
                    "duplicate_example_id": ex.example_id,
                    "duplicate_of_id": orig_ex.example_id,
                    "level": "LEVEL_1_EXACT",
                    "reason": "Exact normalized question and answer duplicate",
                    "is_cross_document": is_cross,
                    "source_document": doc_name,
                    "source_document_id": doc_id,
                    "duplicate_of_document": orig_ex.provenance.source_filename,
                    "duplicate_of_document_id": orig_ex.provenance.document_id,
                    "question": user_msg,
                    "similarity_score": 1.0
                })
                continue

            # LEVEL 2: Near-Exact Duplicate
            # Check if same question wording targets same answer facts (same numbers & key entities)
            # Indexed O(1) by norm_q so we only inspect candidates with the exact same normalized question.
            found_near_exact = False
            a_nums = self._extract_numbers(norm_a)
            set_a_nums = set(a_nums)
            tokens_a = set(norm_a.split())

            prior_candidates = by_question.get(norm_q, [])
            for prior_info in prior_candidates:
                p_doc_id = prior_info["doc_id"]
                p_rec_id = prior_info["rec_id"]
                set_p_nums = prior_info["set_a_nums"]

                has_numbers = bool(set_a_nums and set_p_nums)
                numbers_match = bool(set_a_nums & set_p_nums) if has_numbers else True
                numbers_conflict = has_numbers and not numbers_match

                # If numbers directly conflict (e.g. 25.99 vs 1410.40), they are distinct facts -> NOT duplicate!
                if numbers_conflict:
                    continue

                same_rec = bool(rec_id and p_rec_id and rec_id == p_rec_id and doc_id == p_doc_id)
                tokens_p = prior_info["tokens_a"]
                overlap_ratio = len(tokens_a & tokens_p) / max(1, len(tokens_a | tokens_p))

                if same_rec or numbers_match or overlap_ratio >= 0.30:
                    prior_ex = prior_info["example"]
                    is_cross = (prior_ex.provenance.document_id != doc_id)
                    if is_cross:
                        cross_doc_count += 1
                    else:
                        intra_doc_count += 1

                    near_exact_count += 1
                    by_document[doc_name] = by_document.get(doc_name, 0) + 1
                    duplicate_records.append({
                        "duplicate_example_id": ex.example_id,
                        "duplicate_of_id": prior_ex.example_id,
                        "level": "LEVEL_2_NEAR_EXACT",
                        "reason": "Near-exact question and answering content duplicate",
                        "is_cross_document": is_cross,
                        "source_document": doc_name,
                        "source_document_id": doc_id,
                        "duplicate_of_document": prior_ex.provenance.source_filename,
                        "duplicate_of_document_id": prior_ex.provenance.document_id,
                        "question": user_msg,
                        "similarity_score": round(max(0.85, overlap_ratio), 2)
                    })
                    found_near_exact = True
                    break

            if found_near_exact:
                continue

            # LEVEL 3: Semantic Similarity & Fact Retention Control
            # Group by atomic fact: (document_id, record_id, category, core_attribute)
            fact_key = f"{doc_id}::rec_{rec_id}::cat_{ex.category}"
            current_variants = fact_variant_counts.get(fact_key, 0)

            if current_variants >= self.max_variants_per_fact:
                # Exceeded allowed diverse variants for this specific fact pattern
                semantic_dup_count += 1
                by_document[doc_name] = by_document.get(doc_name, 0) + 1
                duplicate_records.append({
                    "duplicate_example_id": ex.example_id,
                    "duplicate_of_id": None,
                    "level": "LEVEL_3_SEMANTIC",
                    "reason": f"Semantic redundancy: exceeded max diverse variants ({self.max_variants_per_fact}) for this record fact",
                    "is_cross_document": False,
                    "source_document": doc_name,
                    "source_document_id": doc_id,
                    "duplicate_of_document": doc_name,
                    "duplicate_of_document_id": doc_id,
                    "question": user_msg,
                    "similarity_score": 0.85
                })
                continue
            elif current_variants > 0:
                retained_variants_count += 1

            fact_variant_counts[fact_key] = current_variants + 1
            exact_pairs[qa_exact_key] = ex
            unique_examples.append(ex)
            by_question.setdefault(norm_q, []).append({
                "example": ex,
                "doc_id": doc_id,
                "rec_id": rec_id,
                "norm_a": norm_a,
                "set_a_nums": set_a_nums,
                "tokens_a": tokens_a
            })

        dedup_report = {
            "total_input_examples": len(examples),
            "unique_examples": len(unique_examples),
            "duplicates_removed": len(duplicate_records),
            "exact_duplicates": exact_count,
            "near_duplicates": near_exact_count,
            "semantic_duplicates": semantic_dup_count,
            "retained_diverse_variants": retained_variants_count,
            "cross_document_duplicates": cross_doc_count,
            "intra_document_duplicates": intra_doc_count,
            "duplicates_by_document": by_document,
            "duplicate_items": duplicate_records
        }

        return unique_examples, dedup_report
