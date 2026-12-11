import os
import json
import random
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple, Optional
from .canonical_schema import TrainingExample, RejectionRecord

class LeakageAwareSplitter:
    """Splits training dataset into train, validation, and test sets grouped by record or source page/section."""

    def __init__(self, train_ratio: float = 0.80, val_ratio: float = 0.10, test_ratio: float = 0.10, seed: int = 42):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def split_dataset(
        self,
        examples: List[TrainingExample]
    ) -> Tuple[List[TrainingExample], List[TrainingExample], List[TrainingExample]]:
        if not examples:
            return [], [], []

        # Group examples by record_id or section/page to prevent train-test data leakage
        groups: Dict[str, List[TrainingExample]] = {}
        for ex in examples:
            rec_id = ex.metadata.get("record_id") if ex.metadata else None
            key = f"rec_{rec_id}" if rec_id else (ex.provenance.section or f"page_{ex.provenance.page_numbers[0] if ex.provenance.page_numbers else 0}")
            groups.setdefault(key, []).append(ex)

        train_set: List[TrainingExample] = []
        val_set: List[TrainingExample] = []
        test_set: List[TrainingExample] = []

        # Deterministic allocation based on seeded shuffle of group keys
        group_keys = sorted(groups.keys())
        rng = random.Random(self.seed)
        rng.shuffle(group_keys)

        total_examples = len(examples)
        target_train = max(1, int(total_examples * self.train_ratio))
        target_val = max(1, int(total_examples * self.val_ratio))

        for k in group_keys:
            grp = groups[k]
            if len(train_set) + len(grp) <= target_train or not train_set:
                train_set.extend(grp)
            elif len(val_set) + len(grp) <= target_val or not val_set:
                val_set.extend(grp)
            else:
                test_set.extend(grp)

        # Fallback if val or test remains empty with small datasets
        if not test_set and len(train_set) > 2:
            test_set.append(train_set.pop())
        if not val_set and len(train_set) > 2:
            val_set.append(train_set.pop())

        return train_set, val_set, test_set

    def global_leakage_safe_split(
        self,
        examples: List[TrainingExample],
        train_ratio: Optional[float] = None,
        val_ratio: Optional[float] = None,
        test_ratio: Optional[float] = None,
        seed: Optional[int] = None
    ) -> Tuple[List[TrainingExample], List[TrainingExample], List[TrainingExample], Dict[str, Any]]:
        """
        Splits master pool examples globally while strictly enforcing leakage prevention groups:
        Groups examples by (document_id, record_id) or (document_id, section/page).
        Guarantees that no atomic entity or source unit spans across train/val/test splits.
        """
        if not examples:
            empty_report = {
                "total_examples": 0,
                "train_count": 0,
                "val_count": 0,
                "test_count": 0,
                "leakage_groups_count": 0,
                "groups_by_split": {"train": 0, "validation": 0, "test": 0},
                "document_distribution": {}
            }
            return [], [], [], empty_report

        t_ratio = train_ratio if train_ratio is not None else self.train_ratio
        v_ratio = val_ratio if val_ratio is not None else self.val_ratio
        te_ratio = test_ratio if test_ratio is not None else self.test_ratio
        r_seed = seed if seed is not None else self.seed

        # 1. Build atomic leakage groups using Connected Components / Disjoint-Set Union
        # Edges connect examples that:
        # - Share the same (document_id, record_id)
        # - Share the same (document_id, section/page)
        # - Share the exact same normalized question (to guarantee zero train/val/test question overlap)
        import re

        def _norm_q(ex: TrainingExample) -> str:
            u_content = next((m.content for m in ex.messages if m.role == "user"), "")
            return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', u_content.lower())).strip()

        total_examples = len(examples)
        parent = list(range(total_examples))

        def find(i: int) -> int:
            path = []
            while parent[i] != i:
                path.append(i)
                i = parent[i]
            for node in path:
                parent[node] = i
            return i

        def union(i: int, j: int):
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_i] = root_j

        rec_to_indices: Dict[str, List[int]] = {}
        q_to_indices: Dict[str, List[int]] = {}

        for i, ex in enumerate(examples):
            doc_id = ex.provenance.document_id or (ex.metadata.get("document_id") if ex.metadata else "default_doc")
            rec_id = ex.metadata.get("record_id") if ex.metadata else None
            if rec_id:
                key = f"{doc_id}::rec_{rec_id}"
            elif ex.provenance.section:
                key = f"{doc_id}::sec_{ex.provenance.section}"
            elif ex.provenance.page_numbers:
                key = f"{doc_id}::page_{ex.provenance.page_numbers[0]}"
            else:
                key = f"{doc_id}::ex_{ex.example_id}"

            rec_to_indices.setdefault(key, []).append(i)

            nq = _norm_q(ex)
            if nq:
                q_to_indices.setdefault(nq, []).append(i)

        for indices in rec_to_indices.values():
            for idx in indices[1:]:
                union(indices[0], idx)

        for indices in q_to_indices.values():
            for idx in indices[1:]:
                union(indices[0], idx)

        # Assemble connected groups
        comp_map: Dict[int, List[TrainingExample]] = {}
        for i, ex in enumerate(examples):
            root = find(i)
            comp_map.setdefault(root, []).append(ex)

        groups: Dict[str, List[TrainingExample]] = {f"group_{k}": v for k, v in comp_map.items()}

        train_set: List[TrainingExample] = []
        val_set: List[TrainingExample] = []
        test_set: List[TrainingExample] = []
        groups_by_split: Dict[str, int] = {"train": 0, "validation": 0, "test": 0}

        # Deterministic allocation using seeded random shuffle of group keys
        total_groups_count = len(groups)
        group_keys = sorted(groups.keys())
        rng = random.Random(r_seed)
        rng.shuffle(group_keys)

        target_train = max(1, int(total_examples * t_ratio))
        target_val = max(1, int(total_examples * v_ratio))
        target_test = max(1, total_examples - target_train - target_val)

        train_groups: List[str] = []
        val_groups: List[str] = []
        test_groups: List[str] = []

        if len(group_keys) >= 3:
            # Guarantee that val and test each receive at least one intact group
            test_k = group_keys.pop()
            val_k = group_keys.pop()
            test_groups.append(test_k)
            val_groups.append(val_k)
            current_test_len = len(groups[test_k])
            current_val_len = len(groups[val_k])

            for k in group_keys:
                grp = groups[k]
                grp_len = len(grp)

                if current_val_len + grp_len <= target_val + 2 and current_val_len < target_val:
                    val_groups.append(k)
                    current_val_len += grp_len
                elif current_test_len + grp_len <= target_test + 2 and current_test_len < target_test:
                    test_groups.append(k)
                    current_test_len += grp_len
                else:
                    train_groups.append(k)
        elif len(group_keys) == 2:
            train_groups.append(group_keys[0])
            val_groups.append(group_keys[1])
        else:
            train_groups.extend(group_keys)

        for k in train_groups:
            train_set.extend(groups[k])
            groups_by_split["train"] += 1
        for k in val_groups:
            val_set.extend(groups[k])
            groups_by_split["validation"] += 1
        for k in test_groups:
            test_set.extend(groups[k])
            groups_by_split["test"] += 1


        # Calculate per-document contribution matrix
        doc_dist: Dict[str, Dict[str, int]] = {}
        for ex in train_set:
            doc_name = ex.provenance.source_filename
            doc_dist.setdefault(doc_name, {"train": 0, "validation": 0, "test": 0, "total": 0})
            doc_dist[doc_name]["train"] += 1
            doc_dist[doc_name]["total"] += 1

        for ex in val_set:
            doc_name = ex.provenance.source_filename
            doc_dist.setdefault(doc_name, {"train": 0, "validation": 0, "test": 0, "total": 0})
            doc_dist[doc_name]["validation"] += 1
            doc_dist[doc_name]["total"] += 1

        for ex in test_set:
            doc_name = ex.provenance.source_filename
            doc_dist.setdefault(doc_name, {"train": 0, "validation": 0, "test": 0, "total": 0})
            doc_dist[doc_name]["test"] += 1
            doc_dist[doc_name]["total"] += 1

        split_report = {
            "total_examples": total_examples,
            "train_count": len(train_set),
            "val_count": len(val_set),
            "test_count": len(test_set),
            "actual_ratios": {
                "train": round(len(train_set) / max(1, total_examples), 4),
                "validation": round(len(val_set) / max(1, total_examples), 4),
                "test": round(len(test_set) / max(1, total_examples), 4)
            },
            "target_ratios": {
                "train": t_ratio,
                "validation": v_ratio,
                "test": te_ratio
            },
            "seed": r_seed,
            "leakage_groups_count": total_groups_count,
            "groups_by_split": groups_by_split,
            "document_distribution": doc_dist
        }

        return train_set, val_set, test_set, split_report


    @staticmethod
    def export_jsonl(examples: List[TrainingExample], filepath: str, include_metadata: bool = True) -> None:
        """Exports examples to standard chat-style JSONL format."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            for ex in examples:
                record: Dict[str, Any] = {
                    "messages": [m.model_dump() for m in ex.messages]
                }
                if include_metadata:
                    meta = ex.provenance.model_dump()
                    if ex.metadata:
                        meta.update(ex.metadata)
                    record["metadata"] = meta
                    record["category"] = ex.category
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def export_rejected(rejected: List[RejectionRecord], filepath: str) -> None:
        """Exports rejected examples to rejected.jsonl with failure reasons."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            for r in rejected:
                f.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")

    @staticmethod
    def generate_manifest(
        dataset_name: str,
        source_doc_info: Dict[str, Any],
        train_count: int,
        val_count: int,
        test_count: int,
        rejected_count: int,
        categories: Dict[str, int],
        pages_covered: List[int],
        tables_covered: int,
        filepath: str
    ) -> Dict[str, Any]:
        manifest = {
            "dataset_name": dataset_name,
            "source_documents": [source_doc_info.get("source_filename", "document.pdf")],
            "source_hash": source_doc_info.get("source_hash", ""),
            "processing_version": "1.0.0",
            "total_examples": train_count + val_count + test_count,
            "train_examples": train_count,
            "validation_examples": val_count,
            "test_examples": test_count,
            "rejected_examples": rejected_count,
            "categories": categories,
            "pages_covered": sorted(list(set(pages_covered))),
            "tables_covered": tables_covered,
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        return manifest
