import re
from typing import List, Dict, Any, Optional
from .canonical_schema import TrainingExample, CanonicalDocument

class QualityScorer:
    """
    Evaluates measurable quality dimensions for training examples:
    - source_grounding: Provenance and element validation
    - answer_correctness: Numeric grounding and grammar/length
    - question_clarity: Interrogative formulation and context specificity
    - diversity_score: Complexity weighting (multi-hop/multi-field > simple field)
    - domain_value: Presence of specialized coal/mining terminology
    - record_coverage_bonus: Bonus for examples covering sparse records
    """

    MINING_KEYWORDS = {
        "production", "outlay", "expenditure", "subsidence", "strata", "cbm",
        "methane", "ventilation", "opencast", "underground", "beneficiation",
        "washing", "coking", "blasting", "explosives", "dump", "slope",
        "inversion", "prognosis", "reclamation", "safety", "fire", "cmpdi",
        "cimfr", "iit-ism", "dgms", "overburden", "pillar", "longwall", "haulage"
    }

    @staticmethod
    def _extract_numbers(text: str) -> List[str]:
        matches = re.findall(r'\b\d+(?:,\d{3})*(?:\.\d+)?%?\b', text)
        return [m.replace(',', '').rstrip('%') for m in matches if m]

    def score_example(
        self,
        example: TrainingExample,
        source_doc: Optional[CanonicalDocument] = None,
        record_occurrences: int = 1
    ) -> Dict[str, float]:
        user_msg = next((m.content for m in example.messages if m.role == "user"), "")
        asst_msg = next((m.content for m in example.messages if m.role == "assistant"), "")

        # 1. Source Grounding (0 - 1.0)
        prov = example.provenance
        grounding = 0.5
        if prov and prov.document_id and prov.page_numbers:
            grounding = 0.8
            if prov.element_ids:
                grounding = 1.0

        # 2. Answer Correctness & Numerical Grounding (0 - 1.0)
        correctness = 0.9
        ans_nums = self._extract_numbers(asst_msg)
        if ans_nums and source_doc:
            # Check numbers against source
            src_text = ""
            if source_doc.records:
                src_text += " ".join(r.source_text + " " + r.title + " " + (r.approved_outlay or "") for r in source_doc.records)
            for p in source_doc.pages:
                for el in p.elements:
                    src_text += " " + el.text
            src_nums = set(self._extract_numbers(src_text))
            q_nums = set(self._extract_numbers(user_msg))
            valid_nums = src_nums.union(q_nums)
            unmatched = [n for n in ans_nums if n not in valid_nums and n not in ["1", "2"]]
            if unmatched:
                correctness = 0.4
            else:
                correctness = 1.0

        # 3. Question Clarity & Disambiguation (0 - 1.0)
        clarity = 0.7
        q_lower = user_msg.lower().strip()
        if q_lower.endswith("?") and any(q_lower.startswith(w) for w in ["what", "which", "when", "how", "who", "where", "for", "according"]):
            clarity = 0.85
        # Bonus for containing title snippet, project code, or entity context
        if "'" in user_msg or '"' in user_msg or any(e in q_lower for e in ["project", "code", "cmpdi", "report", "table"]):
            clarity = min(1.0, clarity + 0.15)

        # 4. Diversity Score based on Category (0 - 1.0)
        cat_weights = {
            "multi_hop": 1.0,
            "multi_field": 0.95,
            "table_interpretation": 0.9,
            "comparison": 0.9,
            "semantic_domain": 0.85,
            "temporal": 0.8,
            "numerical": 0.8,
            "entity": 0.8,
            "document_understanding": 0.85,
            "field_extraction": 0.7,
            "factual_qa": 0.75,
            "definition": 0.7
        }
        diversity = cat_weights.get(example.category, 0.75)

        # 5. Domain Terminology Value (0 - 1.0)
        combined_text = (user_msg + " " + asst_msg).lower()
        matched_terms = [t for t in self.MINING_KEYWORDS if t in combined_text]
        domain_val = min(1.0, 0.5 + (len(matched_terms) * 0.1))

        # 6. Record Coverage Balance Bonus (0 - 1.0)
        # Sparse records get higher bonus to encourage coverage
        coverage_bonus = max(0.2, 1.0 - (record_occurrences * 0.15))

        # Composite Score Calculation (Weighted)
        composite = (
            0.25 * grounding +
            0.20 * correctness +
            0.15 * clarity +
            0.15 * diversity +
            0.15 * domain_val +
            0.10 * coverage_bonus
        )
        composite = round(min(1.0, max(0.1, composite)), 4)

        scores = {
            "composite": composite,
            "source_grounding": round(grounding, 3),
            "answer_correctness": round(correctness, 3),
            "question_clarity": round(clarity, 3),
            "diversity_score": round(diversity, 3),
            "domain_value": round(domain_val, 3),
            "record_coverage_bonus": round(coverage_bonus, 3)
        }
        return scores

    def score_dataset(
        self,
        examples: List[TrainingExample],
        source_doc: Optional[CanonicalDocument] = None
    ) -> List[TrainingExample]:
        """Calculates quality scores and attaches metrics to metadata for all examples."""
        rec_counts: Dict[str, int] = {}
        for ex in examples:
            r_id = str(ex.metadata.get("record_id", "")) if ex.metadata else ""
            if r_id:
                rec_counts[r_id] = rec_counts.get(r_id, 0) + 1

        for ex in examples:
            r_id = str(ex.metadata.get("record_id", "")) if ex.metadata else ""
            occ = rec_counts.get(r_id, 1)
            scores = self.score_example(ex, source_doc, occ)
            ex.quality_score = scores["composite"]
            if ex.metadata is None:
                ex.metadata = {}
            ex.metadata["quality_metrics"] = scores

        return examples

    def sample_with_diversity(
        self,
        examples: List[TrainingExample],
        max_target: int
    ) -> List[TrainingExample]:
        """
        Samples examples up to max_target using priority quality scores, category diversity,
        and wide page coverage, avoiding blunt truncation.
        """
        if len(examples) <= max_target:
            return examples

        by_category: Dict[str, List[TrainingExample]] = {}
        for ex in examples:
            by_category.setdefault(ex.category, []).append(ex)

        for cat in by_category:
            by_category[cat].sort(key=lambda x: x.quality_score, reverse=True)

        selected: List[TrainingExample] = []
        selected_pages: set = set()
        cats = sorted(list(by_category.keys()))
        idx = 0

        while len(selected) < max_target and any(len(by_category[c]) > 0 for c in cats):
            cat = cats[idx % len(cats)]
            if by_category[cat]:
                # Try to pick an example from a page not yet represented to maximize document coverage
                cand_idx = 0
                for c_i, cand in enumerate(by_category[cat][:15]):
                    cand_pg = cand.provenance.page_numbers[0] if cand.provenance.page_numbers else 0
                    if cand_pg not in selected_pages:
                        cand_idx = c_i
                        selected_pages.add(cand_pg)
                        break
                selected.append(by_category[cat].pop(cand_idx))
            idx += 1

        return selected

