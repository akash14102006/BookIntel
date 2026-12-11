import os
import time
import json
import logging
import hashlib
import gc
from typing import Dict, Any, Optional, Callable, List

from .canonical_schema import (
    CanonicalDocument,
    CanonicalRecord,
    TableStructure,
    Page,
    Element,
    ElementType,
    PageClassification,
    TrainingExample,
    RejectionRecord
)
from .pdf_analyzer import PDFAnalyzer, OCRPolicy
from .normalizer import DocumentNormalizer
from .table_processor import TableProcessor
from .dataset_generator import DatasetGenerator
from .validator import DatasetValidator
from .deduplicator import DatasetDeduplicator
from .splitter import LeakageAwareSplitter
from .reviewer import HumanReviewManager
from .spreadsheet_processor import SpreadsheetProcessor, detect_file_type

logger = logging.getLogger(__name__)

class DatasetPipelineRunner:
    """Production Master Pipeline: PDF Analysis -> PaddleOCR/PPStructure -> Normalization -> Table Processing -> Dataset Generation -> Validation -> Deduplication -> Train/Val/Test Split -> Manifest."""

    def __init__(
        self,
        output_base_dir: str = "artifacts/documents",
        ocr_policy: OCRPolicy = OCRPolicy.AUTO,
        ocr_device: str = "cpu"
    ):
        self.output_base_dir = output_base_dir
        self.ocr_policy = ocr_policy
        self.ocr_device = ocr_device
        self.analyzer = PDFAnalyzer(policy=self.ocr_policy)
        self.normalizer = DocumentNormalizer()
        self.table_processor = TableProcessor()
        self.generator = DatasetGenerator()
        self.validator = DatasetValidator(reject_ungrounded_numbers=True)
        self.deduplicator = DatasetDeduplicator()
        self.splitter = LeakageAwareSplitter()
        self.reviewer = HumanReviewManager()
        self.spreadsheet_processor = SpreadsheetProcessor()

    @staticmethod
    def compute_sha256(filepath: str) -> str:
        h = hashlib.sha256()
        with open(filepath, 'rb') as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    def _process_spreadsheet(
        self,
        filepath: str,
        output_dir: str,
        doc_id: str,
        doc_hash: str,
        file_size_bytes: int,
        dataset_job_id: Optional[str] = None,
        progress_callback: Optional[Callable[[str, int], None]] = None,
        start_time: float = 0.0
    ) -> Dict[str, Any]:
        """Executes native spreadsheet parsing, canonical mapping, Q&A generation, and artifact export."""
        stage_timings: Dict[str, float] = {}
        warnings_list: List[str] = []
        filename = os.path.basename(filepath)

        t_stage = time.time()
        if progress_callback:
            progress_callback("Spreadsheet Ingestion", 20)

        canonical_doc, all_canonical_records = self.spreadsheet_processor.process_spreadsheet_to_canonical(
            filepath=filepath,
            doc_id=doc_id,
            doc_hash=doc_hash,
            dataset_job_id=dataset_job_id
        )
        stage_timings["spreadsheet_extraction_ms"] = round((time.time() - t_stage) * 1000, 2)

        # Normalization
        t_stage = time.time()
        if progress_callback:
            progress_callback("Normalization", 50)
        canonical_doc = self.normalizer.normalize_document(canonical_doc)
        stage_timings["normalization_ms"] = round((time.time() - t_stage) * 1000, 2)

        # Persistence of document-level artifacts
        t_stage = time.time()
        with open(os.path.join(output_dir, "canonical_document.json"), 'w', encoding='utf-8') as f:
            json.dump(canonical_doc.model_dump(), f, indent=2, ensure_ascii=False)

        with open(os.path.join(output_dir, "canonical_records.json"), 'w', encoding='utf-8') as f:
            json.dump([r.model_dump() for r in all_canonical_records], f, indent=2, ensure_ascii=False)

        md_lines = [f"# {filename}\n"]
        for p in canonical_doc.pages:
            md_lines.append(f"\n[SHEET {p.page_number}: {p.elements[0].text if p.elements else ''}]\n")
            for el in p.elements:
                md_lines.append(el.text + "\n")
        canonical_md = "\n".join(md_lines)

        with open(os.path.join(output_dir, "canonical_document.md"), 'w', encoding='utf-8') as f:
            f.write(canonical_md)
        stage_timings["persistence_doc_ms"] = round((time.time() - t_stage) * 1000, 2)

        # Q&A Generation
        t_stage = time.time()
        if progress_callback:
            progress_callback("Training Example Generation", 68)
        raw_examples = self.generator.generate_from_document(canonical_doc)
        if dataset_job_id:
            for ex in raw_examples:
                if ex.metadata is None:
                    ex.metadata = {}
                ex.metadata["dataset_job_id"] = dataset_job_id
        stage_timings["generation_ms"] = round((time.time() - t_stage) * 1000, 2)

        # Validation
        t_stage = time.time()
        if progress_callback:
            progress_callback("Validation", 80)
        accepted_examples, rejected_records = self.validator.validate_dataset(raw_examples, canonical_doc)
        stage_timings["validation_ms"] = round((time.time() - t_stage) * 1000, 2)

        # Review queue export
        self.reviewer.export_review_queue(accepted_examples, output_dir)

        # Persist Document-Level Artifacts
        doc_dataset_dir = os.path.join(output_dir, "dataset")
        os.makedirs(doc_dataset_dir, exist_ok=True)
        self.splitter.export_jsonl(accepted_examples, os.path.join(output_dir, "document_qa.jsonl"), include_metadata=True)
        self.splitter.export_rejected(rejected_records, os.path.join(output_dir, "rejected.jsonl"))

        if len(all_canonical_records) == 0 and len(accepted_examples) == 0:
            pipeline_status = "EMPTY_EXTRACTION"
            status_reason = "Spreadsheet extraction completed but produced 0 canonical records and 0 training examples."
        else:
            pipeline_status = "SUCCESS"
            status_reason = "Spreadsheet extraction and dataset generation succeeded with full provenance."

        elapsed_sec = round(time.time() - start_time, 2)
        total_pages = canonical_doc.total_pages
        tables_count = len(canonical_doc.pages)

        diagnostics = {
            "pages": total_pages,
            "native_text": {
                "enabled": True,
                "spreadsheet": True,
                "total_sheets": total_pages
            },
            "ocr": {
                "used": False,
                "policy": "NONE"
            },
            "structure": {
                "tables_detected": tables_count,
                "fallback_reconstructed_tables": 0,
                "total_tables": tables_count
            },
            "normalization": {
                "canonical_records": len(all_canonical_records)
            },
            "dataset": {
                "generated": len(raw_examples),
                "accepted": len(accepted_examples),
                "rejected": len(rejected_records)
            }
        }

        doc_report = {
            "document": filename,
            "document_id": doc_id,
            "file_hash": doc_hash,
            "pages_total": total_pages,
            "pages_processed": total_pages,
            "processing_time_seconds": elapsed_sec,
            "raw_candidates": len(raw_examples),
            "accepted_examples": len(accepted_examples),
            "rejected_examples": len(rejected_records),
            "tables_detected": tables_count,
            "canonical_records": len(all_canonical_records),
            "output_directory": os.path.abspath(output_dir),
            "status": pipeline_status,
            "status_reason": status_reason,
            "warnings": warnings_list,
            "stage_timings": stage_timings,
            "diagnostics": diagnostics
        }

        with open(os.path.join(output_dir, "document_processing_report.json"), 'w', encoding='utf-8') as f:
            json.dump(doc_report, f, indent=2, ensure_ascii=False)

        return {
            "document_id": doc_id,
            "source_filename": filename,
            "source_hash": doc_hash,
            "file_size": file_size_bytes,
            "page_count": total_pages,
            "status": pipeline_status,
            "status_reason": status_reason,
            "warnings": warnings_list,
            "canonical_records": all_canonical_records,
            "raw_examples": raw_examples,
            "accepted_examples": accepted_examples,
            "rejected_records": rejected_records,
            "output_dir": output_dir,
            "diagnostics": diagnostics,
            "report": doc_report
        }

    def process_document(
        self,
        file_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        doc_id: Optional[str] = None,
        dataset_job_id: Optional[str] = None,
        max_pages: Optional[int] = None,
        progress_callback: Optional[Callable[[str, int], None]] = None,
        pdf_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes Document Layer:
        File validation, automatic format detection (PDF vs XLSX/XLS/CSV),
        native extraction, canonical document + records, Q&A generation,
        per-document validation, review queue, and persistence of document-level artifacts.
        """
        target_path = file_path or pdf_path
        if not target_path:
            raise ValueError("No file path provided to process_document.")

        start_time = time.time()
        stage_timings: Dict[str, float] = {}
        warnings_list: List[str] = []
        filename = os.path.basename(target_path)

        # STEP 1: File validation
        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Source file does not exist: {target_path}")
        file_size_bytes = os.path.getsize(target_path)
        if file_size_bytes == 0:
            raise ValueError(f"Source file is empty (0 bytes): {target_path}")

        doc_hash = self.compute_sha256(target_path)
        if not doc_id:
            doc_id = f"doc_{doc_hash[:12]}"

        if not output_dir:
            output_dir = os.path.join(self.output_base_dir, doc_id)
        os.makedirs(output_dir, exist_ok=True)

        file_type = detect_file_type(target_path)
        logger.info(f"=== Starting Document Processing for {filename} (ID: {doc_id}, Type: {file_type}, Size: {file_size_bytes} bytes) ===")

        if file_type in ["xlsx", "xls", "csv"]:
            return self._process_spreadsheet(
                filepath=target_path,
                output_dir=output_dir,
                doc_id=doc_id,
                doc_hash=doc_hash,
                file_size_bytes=file_size_bytes,
                dataset_job_id=dataset_job_id,
                progress_callback=progress_callback,
                start_time=start_time
            )

        pdf_path = target_path
        def on_analysis_progress(p_curr: int, p_tot: int):
            if progress_callback:
                pct = 5 + int((p_curr / max(p_tot, 1)) * 10)
                progress_callback(f"PDF Analysis ({p_curr}/{p_tot})", pct)

        if progress_callback:
            progress_callback("PDF Analysis", 5)

        # STEP 2 & 3: PDF Metadata & Page Count
        t_stage = time.time()
        analysis_report = self.analyzer.analyze_pdf(pdf_path, doc_id=doc_id, progress_callback=on_analysis_progress)
        stage_timings["pdf_analysis_ms"] = round((time.time() - t_stage) * 1000, 2)
        total_pages = analysis_report["total_pages"]
        if total_pages == 0:
            raise ValueError(f"Could not parse any pages from PDF (corrupted or unsupported format): {filename}")
        if max_pages and max_pages < total_pages:
            total_pages = max_pages

        pages_data = analysis_report["pages"][:total_pages]
        logger.info(f"[Stage 1: PDF Analysis] Total pages: {total_pages}, Scanned dominant: {analysis_report.get('is_predominantly_scanned', False)}")

        # STEPS 4 - 8: Native Text, OCR, Table Extraction & Fallback Reconstruction
        t_stage = time.time()
        doc_pages: List[Page] = []
        all_canonical_records: List[CanonicalRecord] = []
        total_native_chars = 0
        total_native_words = 0
        detected_tables_count = 0
        reconstructed_tables_count = 0
        failed_pages_count = 0
        failed_page_details: List[Dict[str, Any]] = []
        ocr_used = False

        active_headers: Optional[List[str]] = None

        try:
            import pymupdf
            fitz_doc = pymupdf.open(pdf_path)
        except Exception as e:
            logger.warning(f"PyMuPDF open failed: {e}. Falling back to PyPDF2.")
            fitz_doc = None

        checkpoints_dir = os.path.join(output_dir, "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)

        for idx, p_info in enumerate(pages_data):
            p_num = idx + 1
            # Heartbeat logging
            if p_num == 1 or p_num % 25 == 0 or p_num == total_pages:
                elapsed_sec = round(time.time() - t_stage, 1)
                logger.info(f"[PAGE_EXTRACTION] document={doc_id} page={p_num}/{total_pages} elapsed={elapsed_sec}s")

            if progress_callback:
                pct = 15 + int((p_num / max(total_pages, 1)) * 35)
                progress_callback(f"Extract Page {p_num}/{total_pages}", pct)

            # Per-page exception isolation: one bad page must never crash or freeze the whole document!
            try:
                page_elements: List[Element] = []
                page_tables: List[TableStructure] = []
                raw_text = ""

                if fitz_doc and idx < len(fitz_doc):
                    fitz_page = fitz_doc[idx]
                    raw_text = (fitz_page.get_text() or "").strip()
                    try:
                        extracted_tabs, active_headers = self.table_processor.extract_tables_from_pymupdf_page(
                            fitz_page, page_number=p_num, inherited_headers=active_headers
                        )
                        page_tables.extend(extracted_tabs)
                        detected_tables_count += len(extracted_tabs)
                    except Exception as tab_err:
                        logger.warning(f"[PAGE_TABLE_WARN] document={doc_id} page={p_num} table extraction error: {tab_err}")
                        warnings_list.append(f"Page {p_num}: Visual table extraction error: {tab_err}")

                char_cnt = len(raw_text)
                word_cnt = len(raw_text.split())
                total_native_chars += char_cnt
                total_native_words += word_cnt

                # Fallback row reconstruction if no visual tables detected
                if not page_tables and raw_text:
                    pipe_tab = self.table_processor.parse_table_matrix_from_text(raw_text, page_number=p_num)
                    if pipe_tab:
                        page_tables.append(pipe_tab)
                        detected_tables_count += 1
                    else:
                        rec_tab, rec_records = self.table_processor.reconstruct_rows_from_text(
                            raw_text, page_number=p_num, doc_id=doc_id
                        )
                        if rec_tab:
                            page_tables.append(rec_tab)
                            reconstructed_tables_count += 1
                            all_canonical_records.extend(rec_records)
                            warnings_list.append(f"Page {p_num}: Visual table detection returned 0 tables; text-based row reconstruction extracted {len(rec_records)} records.")

                for t_idx, tab_struct in enumerate(page_tables):
                    self.table_processor.save_table_artifacts(tab_struct, output_dir)
                    page_elements.append(Element(
                        element_id=f"el_p{p_num}_tab{t_idx + 1}",
                        element_type=ElementType.TABLE,
                        text=tab_struct.markdown,
                        page_number=p_num,
                        table_data=tab_struct
                    ))
                    if not any(r.page_number == p_num for r in all_canonical_records):
                        tab_records = self.table_processor.table_to_canonical_records(tab_struct, doc_id=doc_id)
                        all_canonical_records.extend(tab_records)

                paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
                if not paragraphs and raw_text:
                    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                    current_p: List[str] = []
                    for ln in lines:
                        current_p.append(ln)
                        if len(current_p) >= 4 or ln.endswith(('.', ':', ';')):
                            paragraphs.append(" ".join(current_p))
                            current_p = []
                    if current_p:
                        paragraphs.append(" ".join(current_p))

                for el_idx, p_text in enumerate(paragraphs[:15]):
                    is_heading = len(p_text.split()) <= 8 and (p_text.isupper() or p_text.istitle() or any(p_text.startswith(w) for w in ["Chapter", "Section", "Table", "List", "Project"]))
                    page_elements.append(Element(
                        element_id=f"el_p{p_num}_{el_idx + 1}",
                        element_type=ElementType.HEADING if is_heading else ElementType.PARAGRAPH,
                        text=p_text,
                        page_number=p_num
                    ))

                doc_pages.append(Page(
                    page_number=p_num,
                    classification=p_info["classification"],
                    elements=page_elements
                ))

            except Exception as page_exc:
                logger.error(f"[PAGE_ERROR] document={doc_id} page={p_num} failed: {page_exc}")
                warnings_list.append(f"Page {p_num}: Failed extraction with error: {page_exc}")
                failed_pages_count += 1
                failed_page_details.append({
                    "page_number": p_num,
                    "error": str(page_exc),
                    "status": "PROCESSING_ERROR"
                })
                # Add placeholder page to preserve sequence
                doc_pages.append(Page(
                    page_number=p_num,
                    classification=PageClassification.LOW_QUALITY,
                    elements=[]
                ))

            # Periodic checkpoint and garbage collection every 25 pages
            if p_num % 25 == 0 or p_num == total_pages:
                try:
                    checkpoint_file = os.path.join(checkpoints_dir, f"page_extraction_{p_num}.json")
                    with open(checkpoint_file, 'w', encoding='utf-8') as f_cp:
                        json.dump({
                            "document_id": doc_id,
                            "pages_processed": p_num,
                            "total_pages": total_pages,
                            "records_so_far": len(all_canonical_records),
                            "failed_pages_count": failed_pages_count
                        }, f_cp)
                except Exception:
                    pass
                gc.collect()

        if fitz_doc:
            fitz_doc.close()

        stage_timings["extraction_ms"] = round((time.time() - t_stage) * 1000, 2)

        # STEP 9 & 10: Canonical Document & Records
        t_stage = time.time()
        if progress_callback:
            progress_callback("Normalization", 55)

        canonical_doc = CanonicalDocument(
            document_id=doc_id,
            source_filename=filename,
            source_hash=doc_hash,
            total_pages=total_pages,
            pages=doc_pages,
            records=all_canonical_records,
            extraction={
                "native_text": True,
                "ocr_used": ocr_used,
                "tables_detected": detected_tables_count,
                "fallback_reconstructed_tables": reconstructed_tables_count,
                "canonical_records_count": len(all_canonical_records)
            },
            metadata={"ocr_policy": self.ocr_policy.value, "device": self.ocr_device, "dataset_job_id": dataset_job_id}
        )
        canonical_doc = self.normalizer.normalize_document(canonical_doc)
        stage_timings["normalization_ms"] = round((time.time() - t_stage) * 1000, 2)

        t_stage = time.time()
        with open(os.path.join(output_dir, "canonical_document.json"), 'w', encoding='utf-8') as f:
            json.dump(canonical_doc.model_dump(), f, indent=2, ensure_ascii=False)

        with open(os.path.join(output_dir, "canonical_records.json"), 'w', encoding='utf-8') as f:
            json.dump([r.model_dump() for r in all_canonical_records], f, indent=2, ensure_ascii=False)

        md_lines = [f"# {filename}\n"]
        for p in canonical_doc.pages:
            md_lines.append(f"\n[PAGE {p.page_number}]\n")
            for el in p.elements:
                md_lines.append(el.text + "\n")
        canonical_md = "\n".join(md_lines)

        with open(os.path.join(output_dir, "canonical_document.md"), 'w', encoding='utf-8') as f:
            f.write(canonical_md)
        stage_timings["persistence_doc_ms"] = round((time.time() - t_stage) * 1000, 2)

        # STEP 11: Q&A Generation
        t_stage = time.time()
        if progress_callback:
            progress_callback("Training Example Generation", 68)
        raw_examples = self.generator.generate_from_document(canonical_doc)
        if dataset_job_id:
            for ex in raw_examples:
                if ex.metadata is None:
                    ex.metadata = {}
                ex.metadata["dataset_job_id"] = dataset_job_id
        stage_timings["generation_ms"] = round((time.time() - t_stage) * 1000, 2)

        # STEP 12: Per-Document Validation
        t_stage = time.time()
        if progress_callback:
            progress_callback("Validation", 80)
        accepted_examples, rejected_records = self.validator.validate_dataset(raw_examples, canonical_doc)
        stage_timings["validation_ms"] = round((time.time() - t_stage) * 1000, 2)

        # STEP 13: Per-Document Review Routing
        self.reviewer.export_review_queue(accepted_examples, output_dir)

        # STEP 14 & 15: Persist Document-Level Artifacts
        doc_dataset_dir = os.path.join(output_dir, "dataset")
        os.makedirs(doc_dataset_dir, exist_ok=True)
        self.splitter.export_jsonl(accepted_examples, os.path.join(output_dir, "document_qa.jsonl"), include_metadata=True)
        self.splitter.export_rejected(rejected_records, os.path.join(output_dir, "rejected.jsonl"))

        # Determine Honest Status Semantics
        if failed_pages_count > 0:
            pipeline_status = "COMPLETED_WITH_WARNING"
            status_reason = f"Extraction completed with {failed_pages_count} failed/skipped page(s) out of {total_pages}."
        elif len(all_canonical_records) == 0 and len(accepted_examples) == 0:
            pipeline_status = "EMPTY_EXTRACTION"
            status_reason = "Extraction completed but produced 0 canonical records and 0 training examples."
        elif reconstructed_tables_count > 0 or detected_tables_count == 0:
            pipeline_status = "SUCCESS_WITH_WARNING"
            status_reason = "Extraction succeeded using text-based row reconstruction fallback (0 visual table grids detected)."
        else:
            pipeline_status = "SUCCESS"
            status_reason = "Extraction and dataset generation succeeded with full provenance."

        elapsed_sec = round(time.time() - start_time, 2)
        tables_count = detected_tables_count + reconstructed_tables_count
        diagnostics = {
            "pages": total_pages,
            "failed_pages_count": failed_pages_count,
            "failed_pages": failed_page_details,
            "native_text": {
                "enabled": True,
                "total_characters": total_native_chars,
                "total_words": total_native_words
            },
            "ocr": {
                "used": ocr_used,
                "policy": self.ocr_policy.value
            },
            "structure": {
                "tables_detected": detected_tables_count,
                "fallback_reconstructed_tables": reconstructed_tables_count,
                "total_tables": tables_count
            },
            "normalization": {
                "canonical_records": len(all_canonical_records)
            },
            "dataset": {
                "generated": len(raw_examples),
                "accepted": len(accepted_examples),
                "rejected": len(rejected_records)
            }
        }

        doc_report = {
            "document": filename,
            "document_id": doc_id,
            "file_hash": doc_hash,
            "pages_total": total_pages,
            "pages_processed": total_pages - failed_pages_count,
            "pages_failed": failed_pages_count,
            "failed_page_details": failed_page_details,
            "processing_time_seconds": elapsed_sec,
            "raw_candidates": len(raw_examples),
            "accepted_examples": len(accepted_examples),
            "rejected_examples": len(rejected_records),
            "tables_detected": tables_count,
            "canonical_records": len(all_canonical_records),
            "output_directory": os.path.abspath(output_dir),
            "status": pipeline_status,
            "status_reason": status_reason,
            "warnings": warnings_list,
            "stage_timings": stage_timings,
            "diagnostics": diagnostics
        }

        with open(os.path.join(output_dir, "document_processing_report.json"), 'w', encoding='utf-8') as f:
            json.dump(doc_report, f, indent=2, ensure_ascii=False)

        return {
            "document_id": doc_id,
            "source_filename": filename,
            "source_hash": doc_hash,
            "file_size": file_size_bytes,
            "page_count": total_pages,
            "failed_pages_count": failed_pages_count,
            "failed_pages": failed_page_details,
            "status": pipeline_status,
            "status_reason": status_reason,
            "warnings": warnings_list,
            "canonical_records": all_canonical_records,
            "raw_examples": raw_examples,
            "accepted_examples": accepted_examples,
            "rejected_records": rejected_records,
            "output_dir": output_dir,
            "diagnostics": diagnostics,
            "report": doc_report
        }

    def run_pipeline(
        self,
        pdf_path: str,
        max_pages: Optional[int] = None,
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> Dict[str, Any]:
        """
        Executes end-to-end pipeline for a single document (backward compatible with book route).
        Calls process_document, then performs deduplication and splitting.
        """
        doc_hash = self.compute_sha256(pdf_path)
        doc_id = f"doc_{doc_hash[:12]}"
        doc_output_dir = os.path.join(self.output_base_dir, doc_id)

        doc_res = self.process_document(
            pdf_path=pdf_path,
            output_dir=doc_output_dir,
            doc_id=doc_id,
            max_pages=max_pages,
            progress_callback=progress_callback
        )

        accepted_examples = doc_res["accepted_examples"]
        rejected_records = doc_res["rejected_records"]
        filename = doc_res["source_filename"]

        if progress_callback:
            progress_callback("Deduplication", 90)
        unique_examples, dup_count = self.deduplicator.deduplicate(accepted_examples)

        if progress_callback:
            progress_callback("Train/Val/Test Split", 95)
        train_set, val_set, test_set = self.splitter.split_dataset(unique_examples)

        dataset_dir = os.path.join(doc_output_dir, "dataset")
        os.makedirs(dataset_dir, exist_ok=True)
        self.splitter.export_jsonl(train_set, os.path.join(dataset_dir, "train.jsonl"), include_metadata=True)
        self.splitter.export_jsonl(val_set, os.path.join(dataset_dir, "validation.jsonl"), include_metadata=True)
        self.splitter.export_jsonl(test_set, os.path.join(dataset_dir, "test.jsonl"), include_metadata=True)
        self.splitter.export_rejected(rejected_records, os.path.join(dataset_dir, "rejected.jsonl"))

        category_counts: Dict[str, int] = {}
        for ex in unique_examples:
            category_counts[ex.category] = category_counts.get(ex.category, 0) + 1

        pages_represented = [p for ex in unique_examples for p in ex.provenance.page_numbers]
        tables_count = doc_res["diagnostics"]["structure"]["total_tables"]

        manifest_path = os.path.join(doc_output_dir, "dataset_manifest.json")
        self.splitter.generate_manifest(
            dataset_name=f"{os.path.splitext(filename)[0]}_fine_tuning",
            source_doc_info={"source_filename": filename, "source_hash": doc_hash},
            train_count=len(train_set),
            val_count=len(val_set),
            test_count=len(test_set),
            rejected_count=len(rejected_records),
            categories=category_counts,
            pages_covered=pages_represented,
            tables_covered=tables_count,
            filepath=manifest_path
        )

        report = dict(doc_res["report"])
        report.update({
            "accepted_examples": len(unique_examples),
            "duplicates_removed": dup_count,
            "train_examples": len(train_set),
            "validation_examples": len(val_set),
            "test_examples": len(test_set),
        })

        with open(os.path.join(doc_output_dir, "processing_report.json"), 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        return report

