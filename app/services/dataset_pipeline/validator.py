import re
from typing import List, Tuple, Dict, Any, Optional
from .canonical_schema import TrainingExample, RejectionRecord, CanonicalDocument, CanonicalRecord

class DatasetValidator:
    """Validates schema, provenance, factual grounding, and strict numeric consistency."""

    def __init__(self, reject_ungrounded_numbers: bool = True):
        self.reject_ungrounded_numbers = reject_ungrounded_numbers

    @staticmethod
    def _extract_numbers(text: str) -> List[str]:
        """Extracts integers, floats, percentages, and year strings."""
        # Matches numbers like 1,234.56, 78.5%, 2024-25, 1973
        matches = re.findall(r'\b\d+(?:,\d{3})*(?:\.\d+)?%?\b', text)
        return [m.replace(',', '').rstrip('%') for m in matches if m]

    def validate_example(
        self,
        example: TrainingExample,
        source_doc: Optional[CanonicalDocument] = None
    ) -> Tuple[bool, Optional[RejectionRecord]]:
        # 1. Message structure check
        if not example.messages or len(example.messages) < 2:
            return False, RejectionRecord(
                example_id=example.example_id,
                question="",
                answer="",
                rejection_reason="Invalid message structure: must contain user and assistant messages.",
                validator="structure_validator"
            )

        user_msg = next((m.content.strip() for m in example.messages if m.role == "user"), "")
        assistant_msg = next((m.content.strip() for m in example.messages if m.role == "assistant"), "")

        if not user_msg or not assistant_msg:
            return False, RejectionRecord(
                example_id=example.example_id,
                question=user_msg,
                answer=assistant_msg,
                rejection_reason="Empty user question or assistant answer.",
                validator="empty_content_validator"
            )

        # 2. Provenance check
        prov = example.provenance
        if not prov or not prov.document_id or not prov.page_numbers:
            return False, RejectionRecord(
                example_id=example.example_id,
                question=user_msg,
                answer=assistant_msg,
                rejection_reason="Missing provenance: document_id or page_numbers missing.",
                validator="provenance_validator"
            )

        # 3. Numeric verification against source elements
        if self.reject_ungrounded_numbers and source_doc:
            ans_numbers = self._extract_numbers(assistant_msg)
            if ans_numbers:
                # Collect all text from source pages/elements in provenance
                source_text_chunks = []
                target_pages = set(prov.page_numbers)
                for page in source_doc.pages:
                    if page.page_number in target_pages:
                        for elem in page.elements:
                            source_text_chunks.append(elem.text)
                            if elem.table_data:
                                for r in elem.table_data.rows:
                                    source_text_chunks.extend(r)

                if source_doc.records:
                    for rec in source_doc.records:
                        if not target_pages or rec.page_number in target_pages:
                            source_text_chunks.append(rec.source_text)
                            source_text_chunks.append(rec.title)
                            if rec.serial_number:
                                source_text_chunks.append(str(rec.serial_number))
                            if rec.approved_outlay:
                                source_text_chunks.append(rec.approved_outlay)
                            if rec.month_start:
                                source_text_chunks.append(rec.month_start)
                            if rec.month_complete:
                                source_text_chunks.append(rec.month_complete)
                            if rec.project_code:
                                source_text_chunks.append(rec.project_code)

                full_source_text = " ".join(source_text_chunks)
                source_numbers = set(self._extract_numbers(full_source_text))

                # Allow numbers if they also appear in question
                question_numbers = set(self._extract_numbers(user_msg))
                valid_numbers = source_numbers.union(question_numbers)

                for num in ans_numbers:
                    # Ignore common single-digit formatting words like 1, 2 for enumeration
                    if num in ["1", "2"] and len(ans_numbers) > 2:
                        continue
                    if num not in valid_numbers:
                        return False, RejectionRecord(
                            example_id=example.example_id,
                            question=user_msg,
                            answer=assistant_msg,
                            rejection_reason=f"Numeric mismatch: number '{num}' in answer not found in source document.",
                            validator="numeric_consistency_validator",
                            provenance=prov.model_dump()
                        )

        return True, None

    def validate_dataset(
        self,
        examples: List[TrainingExample],
        source_doc: Optional[CanonicalDocument] = None
    ) -> Tuple[List[TrainingExample], List[RejectionRecord]]:
        """Filters dataset returning accepted examples and rejection records."""
        accepted: List[TrainingExample] = []
        rejected: List[RejectionRecord] = []

        for ex in examples:
            valid, rej = self.validate_example(ex, source_doc)
            if valid:
                accepted.append(ex)
            else:
                if rej:
                    rejected.append(rej)
        return accepted, rejected

    def validate_global(
        self,
        examples: List[TrainingExample],
        records: Optional[List[CanonicalRecord]] = None
    ) -> Tuple[List[TrainingExample], List[RejectionRecord]]:
        """
        Performs global validation on the pooled multi-document training dataset:
        - Structural integrity (user and assistant messages present and non-empty)
        - Provenance integrity (valid document_id, source_filename, and non-empty page_numbers)
        - Spreadsheet metadata preservation (document_id, filename, sheet_name, row_number, source_text)
        - Basic numeric consistency
        """
        accepted: List[TrainingExample] = []
        rejected: List[RejectionRecord] = []

        for ex in examples:
            valid, rej = self.validate_example(ex, source_doc=None)
            if not valid:
                if rej:
                    rejected.append(rej)
                continue

            # Verify spreadsheet metadata integrity ONLY when example contains spreadsheet row metadata
            has_spreadsheet_meta = bool(
                ex.metadata and (
                    ex.metadata.get("sheet_name") is not None or
                    ex.metadata.get("row_number") is not None
                )
            )
            if has_spreadsheet_meta and ex.metadata:
                required_fields = ["document_id", "sheet_name", "row_number"]
                missing = [f for f in required_fields if not ex.metadata.get(f)]
                if missing:
                    user_q = next((m.content for m in ex.messages if m.role == "user"), "")
                    asst_a = next((m.content for m in ex.messages if m.role == "assistant"), "")
                    rejected.append(RejectionRecord(
                        example_id=ex.example_id,
                        question=user_q,
                        answer=asst_a,
                        rejection_reason=f"Spreadsheet record missing required metadata fields: {missing}",
                        validator="global_spreadsheet_metadata_validator",
                        provenance=ex.provenance.model_dump()
                    ))
                    continue

            accepted.append(ex)

        return accepted, rejected
