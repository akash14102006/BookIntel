import os
import time
import json
import logging
import shutil
import traceback
from datetime import datetime, timezone
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Callable

from app.models import db, DatasetJob, DocumentJob
from .canonical_schema import TrainingExample, RejectionRecord, CanonicalRecord
from .pdf_analyzer import OCRPolicy
from .pipeline_runner import DatasetPipelineRunner
from .deduplicator import DatasetDeduplicator
from .splitter import LeakageAwareSplitter
from .quality_scorer import QualityScorer
from .quality_gates import QualityGateEngine
from .validator import DatasetValidator

logger = logging.getLogger(__name__)

MAX_CONCURRENT_DOCUMENTS = int(os.environ.get("MAX_CONCURRENT_DOCUMENTS", 2))
DB_LOCK = threading.Lock()

class BatchDatasetRunner:
    """
    Production Batch Dataset Pipeline Orchestrator.
    Enforces strict separation between Document Layer and Dataset Layer.
    Handles controlled concurrency, fault isolation, master Q&A pooling,
    multi-level deduplication, priority diversity sampling, leakage-safe splitting,
    coverage tracking, and quality gate validation.
    """

    TOPIC_MAPPING = {
        "fire": "Mine Fire & Thermal Inversion",
        "mine fire": "Mine Fire & Thermal Inversion",
        "safety": "Mine Safety & Occupational Health",
        "ventilation": "Ventilation & Gas Drainage",
        "subsidence": "Strata Control & Subsidence Monitoring",
        "strata": "Strata Control & Subsidence Monitoring",
        "cbm": "Coal Bed Methane (CBM) & Clean Coal",
        "methane": "Coal Bed Methane (CBM) & Clean Coal",
        "opencast": "Opencast Mining & Slope Stability",
        "underground": "Underground Mining & Pillar Liquidation",
        "coking coal": "Beneficiation & Coking Coal Quality",
        "beneficiation": "Beneficiation & Coking Coal Quality",
        "blasting": "Explosives & Blasting Optimization",
        "dump": "Overburden Dump Stability",
        "optical fiber": "Instrumentation & Technology R&D",
        "artificial intelligence": "AI, Digitalization & Machinery Prognosis",
        "virtual reality": "AI, Digitalization & Machinery Prognosis",
        "prognosis": "AI, Digitalization & Machinery Prognosis",
        "reclamation": "Environmental Monitoring & Reclamation",
        "co2": "Clean Energy & Environmental Initiatives",
        "production": "Coal Production & Operations",
        "outlay": "Project Budgeting & Financial Allocation"
    }

    def __init__(
        self,
        output_base_dir: str = "artifacts/datasets",
        max_workers: int = MAX_CONCURRENT_DOCUMENTS
    ):
        self.output_base_dir = output_base_dir
        self.max_workers = max_workers
        self.deduplicator = DatasetDeduplicator()
        self.splitter = LeakageAwareSplitter()
        self.scorer = QualityScorer()
        self.quality_gates = QualityGateEngine()
        self.validator = DatasetValidator(reject_ungrounded_numbers=True)

    def run_batch(
        self,
        app,
        dataset_job_id: str,
        config: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> Dict[str, Any]:
        """
        Executes batch dataset generation within a Flask application context.
        """
        start_time = time.time()
        config = config or {}
        train_ratio = float(config.get("train_ratio", 0.80))
        val_ratio = float(config.get("val_ratio", 0.10))
        test_ratio = float(config.get("test_ratio", 0.10))
        seed = int(config.get("seed", 42))
        max_examples_per_doc = config.get("max_examples_per_document")
        if max_examples_per_doc is not None:
            try:
                max_examples_per_doc = int(max_examples_per_doc)
            except (ValueError, TypeError):
                max_examples_per_doc = None
        policy_str = config.get("ocr_policy", "AUTO").upper()
        policy = OCRPolicy(policy_str) if policy_str in [p.value for p in OCRPolicy] else OCRPolicy.AUTO
        device_str = config.get("ocr_device", "cpu")

        dataset_dir = os.path.join(self.output_base_dir, dataset_job_id)
        docs_output_dir = os.path.join(dataset_dir, "documents")
        os.makedirs(docs_output_dir, exist_ok=True)

        with app.app_context():
            job: Optional[DatasetJob] = db.session.get(DatasetJob, dataset_job_id)
            if not job:
                raise ValueError(f"DatasetJob {dataset_job_id} not found in database.")

            job.status = "PROCESSING"
            job.status_reason = "Batch processing started across source documents."
            db.session.commit()

            doc_jobs: List[DocumentJob] = DocumentJob.query.filter_by(dataset_job_id=dataset_job_id).all()
            total_docs = len(doc_jobs)
            if total_docs == 0:
                job.status = "FAILED"
                job.status_reason = "No documents found in dataset batch."
                db.session.commit()
                return {"status": "FAILED", "reason": job.status_reason}

        logger.info(f"=== Starting Batch DatasetJob {dataset_job_id} with {total_docs} documents (max_workers={self.max_workers}) ===")

        # ============================================================
        # STAGE 1: DOCUMENT LAYER (Concurrent Per-Document Execution)
        # ============================================================
        document_results: Dict[str, Dict[str, Any]] = {}
        failed_documents: Dict[str, str] = {}

        def process_doc_task(doc_job_id: str, file_full_path: str, filename: str):
            """Thread worker for single document processing."""
            with DB_LOCK:
                with app.app_context():
                    d_job = db.session.get(DocumentJob, doc_job_id)
                    if d_job:
                        d_job.status = "PROCESSING"
                        d_job.stage = "Extracting"
                        d_job.progress = 10
                        db.session.commit()

            doc_sub_dir = os.path.join(docs_output_dir, doc_job_id)
            os.makedirs(doc_sub_dir, exist_ok=True)

            def on_doc_progress(stage: str, pct: int):
                try:
                    with DB_LOCK:
                        with app.app_context():
                            dj = db.session.get(DocumentJob, doc_job_id)
                            if dj:
                                dj.stage = stage
                                dj.progress = pct
                                db.session.commit()
                except Exception as e:
                    logger.debug(f"Progress update skipped for {doc_job_id}: {e}")

                if progress_callback:
                    try:
                        # In Stage 1 (documents), document progress (0-100) maps to batch progress (5-50)
                        overall_pct = 5 + int((pct / 100.0) * 45)
                        progress_callback(f"{filename}: {stage}", overall_pct)
                    except Exception:
                        pass

            runner = DatasetPipelineRunner(
                output_base_dir=docs_output_dir,
                ocr_policy=policy,
                ocr_device=device_str
            )

            try:
                res = runner.process_document(
                    file_path=file_full_path,
                    output_dir=doc_sub_dir,
                    doc_id=doc_job_id,
                    dataset_job_id=dataset_job_id,
                    progress_callback=on_doc_progress
                )
                with DB_LOCK:
                    with app.app_context():
                        dj = db.session.get(DocumentJob, doc_job_id)
                        if dj:
                            raw_st = res.get("status", "SUCCESS")
                            if raw_st in ["SUCCESS_WITH_WARNING", "EMPTY_EXTRACTION", "COMPLETED_WITH_WARNING"]:
                                dj.status = "COMPLETED_WITH_WARNING"
                            elif raw_st == "FAILED":
                                dj.status = "FAILED"
                            else:
                                dj.status = "COMPLETED"
                            dj.stage = "Completed"
                            dj.progress = 100
                            dj.page_count = res["page_count"]
                            dj.file_hash = res["source_hash"]
                            dj.file_size = res["file_size"]
                            dj.canonical_records_count = len(res["canonical_records"])
                            dj.raw_qa_count = len(res["raw_examples"])
                            dj.accepted_qa_count = len(res["accepted_examples"])
                            dj.rejected_qa_count = len(res["rejected_records"])
                            dj.output_dir = doc_sub_dir
                            dj.status_reason = res["status_reason"]
                            dj.diagnostics_json = json.dumps(res["diagnostics"])
                            db.session.commit()
                return doc_job_id, res, None
            except Exception as e:
                err_msg = f"{str(e)}\n{traceback.format_exc()}"
                logger.error(f"Error processing document {filename} ({doc_job_id}): {err_msg}")
                with DB_LOCK:
                    with app.app_context():
                        dj = db.session.get(DocumentJob, doc_job_id)
                        if dj:
                            dj.status = "FAILED"
                            dj.stage = "Failed"
                            dj.progress = 100
                            dj.error_message = str(e)
                            dj.status_reason = f"Document processing failed: {e}"
                            db.session.commit()
                return doc_job_id, None, str(e)

        # Checkpoint directory setup
        checkpoints_dir = os.path.join(dataset_dir, "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)

        current_stage = "PROCESSING"
        total_pages_all = 0
        total_records_all = 0
        total_raw_qa_all = 0
        master_accepted_examples: List[TrainingExample] = []
        master_rejected_records: List[RejectionRecord] = []

        try:
            # Run document extraction with controlled thread pool
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_doc = {}
                for dj in doc_jobs:
                    f_path = dj.file_path
                    if not os.path.isabs(f_path):
                        f_path = os.path.join(app.config['UPLOAD_FOLDER'], f_path)

                    doc_sub_dir = os.path.join(docs_output_dir, dj.id)
                    cached_report_file = os.path.join(doc_sub_dir, "document_processing_report.json")
                    cached_qa_file = os.path.join(doc_sub_dir, "document_qa.jsonl")
                    cached_records_file = os.path.join(doc_sub_dir, "canonical_records.json")

                    # If document was already marked failed, track and skip execution
                    if dj.status == "FAILED":
                        failed_documents[dj.id] = dj.error_message or dj.status_reason or "Document processing failed at upload"
                        continue

                    # If document is already completed and cached artifacts exist, reuse them (e.g. during retry/resume)
                    if dj.status in ["COMPLETED", "COMPLETED_WITH_WARNING"] and os.path.exists(cached_report_file) and os.path.exists(cached_qa_file):
                        logger.info(f"Reusing cached document artifacts for {dj.filename} ({dj.id})")
                        try:
                            with open(cached_report_file, 'r', encoding='utf-8') as rf:
                                rep = json.load(rf)
                            from app.services.dataset_pipeline.canonical_schema import TrainingExample, CanonicalRecord, Provenance, ChatMessage
                            cached_examples = []
                            with open(cached_qa_file, 'r', encoding='utf-8') as qf:
                                for idx, line in enumerate(qf):
                                    if not line.strip():
                                        continue
                                    raw_data = json.loads(line)
                                    if "messages" in raw_data and "metadata" in raw_data and "provenance" not in raw_data:
                                        meta = raw_data.get("metadata", {})
                                        prov = Provenance(
                                            document_id=meta.get("document_id", dj.id),
                                            source_filename=meta.get("source_filename", dj.filename),
                                            source_hash=meta.get("source_hash", dj.file_hash or ""),
                                            page_numbers=meta.get("page_numbers", [1]),
                                            section=meta.get("section"),
                                            element_ids=meta.get("element_ids", []),
                                            generation_method=meta.get("generation_method", "template"),
                                            processing_version=meta.get("processing_version", "2.0.0")
                                        )
                                        chat_msgs = [ChatMessage(role=m.get("role", "user"), content=m.get("content", "")) for m in raw_data.get("messages", [])]
                                        cached_examples.append(TrainingExample(
                                            example_id=meta.get("example_id") or f"{dj.id}_ex_{idx}",
                                            category=raw_data.get("category", "field_extraction"),
                                            messages=chat_msgs,
                                            provenance=prov,
                                            quality_score=meta.get("quality_score", 1.0),
                                            needs_review=meta.get("needs_review", False),
                                            metadata=meta
                                        ))
                                    else:
                                        cached_examples.append(TrainingExample.model_validate(raw_data))

                            cached_records = []
                            if os.path.exists(cached_records_file):
                                with open(cached_records_file, 'r', encoding='utf-8') as crf:
                                    for rec_data in json.load(crf):
                                        try:
                                            cached_records.append(CanonicalRecord.model_validate(rec_data))
                                        except Exception:
                                            pass

                            document_results[dj.id] = {
                                "document_id": dj.id,
                                "source_filename": dj.filename,
                                "source_hash": dj.file_hash or "",
                                "file_size": dj.file_size or 0,
                                "page_count": dj.page_count or 0,
                                "status": dj.status,
                                "status_reason": dj.status_reason or "Loaded from cached run",
                                "warnings": rep.get("warnings", []),
                                "canonical_records": cached_records,
                                "raw_examples": cached_examples,
                                "accepted_examples": cached_examples,
                                "rejected_records": [],
                                "output_dir": doc_sub_dir,
                                "diagnostics": rep.get("diagnostics", {}),
                                "report": rep
                            }
                            continue
                        except Exception as cache_err:
                            logger.warning(f"Failed to load cached artifacts for {dj.id}: {cache_err}. Re-processing.")

                    future = executor.submit(process_doc_task, dj.id, f_path, dj.filename)
                    future_to_doc[future] = dj.id

                # Helper to flush running totals to DatasetJob incrementally
                def _flush_document_progress():
                    running_pages = sum(res["page_count"] for res in document_results.values())
                    running_records = sum(len(res.get("canonical_records", [])) for res in document_results.values())
                    running_raw = sum(len(res.get("raw_examples", [])) for res in document_results.values())
                    running_accepted = sum(len(res.get("accepted_examples", [])) for res in document_results.values())
                    running_rejected = sum(len(res.get("rejected_records", [])) for res in document_results.values())

                    with app.app_context():
                        j = db.session.get(DatasetJob, dataset_job_id)
                        if j:
                            j.completed_documents = len(document_results)
                            j.failed_documents = len(failed_documents)
                            j.total_pages = running_pages
                            j.total_records = running_records
                            j.raw_qa_count = running_raw
                            j.accepted_qa_count = running_accepted
                            j.rejected_qa_count = running_rejected
                            j.status = "PROCESSING"
                            j.status_reason = f"Processing source documents ({len(document_results)}/{total_docs} complete, {running_accepted} accepted Q&A)..."
                            db.session.commit()

                # If documents were already loaded from cache, flush initial counts immediately
                if document_results:
                    _flush_document_progress()

                completed_count = len(document_results)
                for future in as_completed(future_to_doc):
                    doc_id = future_to_doc[future]
                    completed_count += 1
                    pct = int((completed_count / max(1, total_docs)) * 50)

                    try:
                        d_id, res, err = future.result()
                        if err:
                            failed_documents[d_id] = err
                        else:
                            document_results[d_id] = res
                    except Exception as exc:
                        failed_documents[doc_id] = str(exc)

                    _flush_document_progress()
                    if progress_callback:
                        progress_callback(f"Processed Document {completed_count}/{total_docs}", pct)

            logger.info(f"[Document Layer Completed] Successful: {len(document_results)}, Failed: {len(failed_documents)}")

            # CHECKPOINT 1: Document Processing Complete
            cp1_data = {
                "checkpoint": "checkpoint_1_documents",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "total_documents": total_docs,
                "completed_documents": len(document_results),
                "failed_documents": len(failed_documents),
                "total_pages": sum(res["page_count"] for res in document_results.values()),
                "total_records": sum(len(res.get("canonical_records", [])) for res in document_results.values()),
                "raw_qa_count": sum(len(res.get("raw_examples", [])) for res in document_results.values()),
                "accepted_qa_count": sum(len(res.get("accepted_examples", [])) for res in document_results.values()),
                "documents": [
                    {
                        "id": d_id,
                        "filename": r["source_filename"],
                        "records": len(r.get("canonical_records", [])),
                        "accepted": len(r.get("accepted_examples", []))
                    }
                    for d_id, r in document_results.items()
                ]
            }
            with open(os.path.join(checkpoints_dir, "checkpoint_1_documents.json"), 'w', encoding='utf-8') as f_cp1:
                json.dump(cp1_data, f_cp1, indent=2, ensure_ascii=False)

            # ============================================================
            # STAGE 2: DATASET LAYER (Master Q&A Pool Aggregation & Priority Sampling)
            # ============================================================
            current_stage = "AGGREGATING"
            total_pages_all = sum(res["page_count"] for res in document_results.values())
            total_records_all = sum(len(res.get("canonical_records", [])) for res in document_results.values())
            total_raw_qa_all = sum(len(res.get("raw_examples", [])) for res in document_results.values())
            running_accepted_total = sum(len(res.get("accepted_examples", [])) for res in document_results.values())

            with app.app_context():
                job = db.session.get(DatasetJob, dataset_job_id)
                if job:
                    job.status = "AGGREGATING"
                    job.status_reason = f"Aggregating {running_accepted_total} accepted Q&A candidates into master pool..."
                    job.completed_documents = len(document_results)
                    job.failed_documents = len(failed_documents)
                    job.total_pages = total_pages_all
                    job.total_records = total_records_all
                    job.raw_qa_count = total_raw_qa_all
                    job.accepted_qa_count = running_accepted_total
                    db.session.commit()

            if progress_callback:
                progress_callback("Aggregating Master Q&A Pool", 55)

            master_canonical_records: List[CanonicalRecord] = []
            master_pool_file = os.path.join(checkpoints_dir, "master_pool.jsonl")
            master_pool_root_file = os.path.join(dataset_dir, "master_pool.jsonl")

            with open(master_pool_file, 'w', encoding='utf-8') as f_mp:
                for d_id, res in document_results.items():
                    master_canonical_records.extend(res["canonical_records"])
                    master_rejected_records.extend(res["rejected_records"])

                    doc_examples = res["accepted_examples"]

                    # Apply smart priority and diversity sampling if requested
                    if max_examples_per_doc and len(doc_examples) > max_examples_per_doc:
                        logger.info(f"Applying diversity sampling to {res['source_filename']}: {len(doc_examples)} -> {max_examples_per_doc}")
                        doc_examples = self.scorer.sample_with_diversity(doc_examples, max_examples_per_doc)

                    for ex in doc_examples:
                        if ex.metadata is None:
                            ex.metadata = {}
                        ex.metadata["dataset_job_id"] = dataset_job_id
                        ex.metadata["dataset_id"] = dataset_job_id
                        ex.metadata["document_id"] = d_id
                        ex.metadata["source"] = res["source_filename"]
                        ex.metadata["filename"] = res["source_filename"]
                        master_accepted_examples.append(ex)
                        f_mp.write(ex.model_dump_json() + "\n")

            # Duplicate master_pool to root dataset_dir for immediate availability
            shutil.copy2(master_pool_file, master_pool_root_file)
            logger.info(f"[Master Q&A Pool Created] Checkpoint 2 written with {len(master_accepted_examples)} candidates.")

            # Empty Dataset Protection
            if not master_accepted_examples:
                logger.error(f"DatasetJob {dataset_job_id} generated 0 accepted training examples across all {total_docs} documents.")
                with app.app_context():
                    job = db.session.get(DatasetJob, dataset_job_id)
                    if job:
                        job.status = "FAILED"
                        job.status_reason = "No valid training examples were produced from any source document."
                        job.completed_documents = len(document_results)
                        job.failed_documents = len(failed_documents)
                        job.total_pages = total_pages_all
                        job.total_records = total_records_all
                        db.session.commit()
                return {
                    "status": "FAILED",
                    "dataset_job_id": dataset_job_id,
                    "reason": "No valid training examples were produced."
                }

            # ============================================================
            # STAGE 2.5: GLOBAL VALIDATION
            # ============================================================
            current_stage = "VALIDATION"
            if progress_callback:
                progress_callback("Global Validation", 60)

            master_accepted_examples, global_rejections = self.validator.validate_global(
                master_accepted_examples, records=master_canonical_records
            )
            master_rejected_records.extend(global_rejections)
            logger.info(f"[Global Validation Completed] Accepted: {len(master_accepted_examples)}, Rejected: {len(global_rejections)}")

            if not master_accepted_examples:
                raise ValueError("No valid training examples survived global validation.")

            # ============================================================
            # STAGE 3: THREE-LEVEL DEDUPLICATION
            # ============================================================
            current_stage = "DEDUPLICATING"
            with app.app_context():
                job = db.session.get(DatasetJob, dataset_job_id)
                if job:
                    job.status = "DEDUPLICATING"
                    job.status_reason = f"Running indexed global deduplication across {len(master_accepted_examples)} master examples..."
                    db.session.commit()

            if progress_callback:
                progress_callback("Global Deduplication", 65)

            unique_master_examples, dedup_report = self.deduplicator.global_deduplicate(master_accepted_examples)

            # Attach measurable quality scores to all unique examples
            unique_master_examples = self.scorer.score_dataset(unique_master_examples)

            # CHECKPOINT 3: Global Dedup Complete
            dedup_pool_file = os.path.join(checkpoints_dir, "dedup_pool.jsonl")
            with open(dedup_pool_file, 'w', encoding='utf-8') as f_dp:
                for ex in unique_master_examples:
                    f_dp.write(ex.model_dump_json() + "\n")

            dedup_report_path = os.path.join(dataset_dir, "dedup_report.json")
            with open(dedup_report_path, 'w', encoding='utf-8') as f:
                json.dump(dedup_report, f, indent=2, ensure_ascii=False)

            with app.app_context():
                job = db.session.get(DatasetJob, dataset_job_id)
                if job:
                    job.duplicate_qa_count = dedup_report["duplicates_removed"]
                    db.session.commit()

            logger.info(f"[Global Dedup Completed] Input: {len(master_accepted_examples)}, Unique: {len(unique_master_examples)}, Exact dups: {dedup_report['exact_duplicates']}, Near dups: {dedup_report['near_duplicates']}, Retained variants: {dedup_report['retained_diverse_variants']}")

            # ============================================================
            # STAGE 3.5: INTELLIGENT DOCUMENT BALANCING & COVERAGE SAMPLING
            # ============================================================
            current_stage = "BALANCING"
            if progress_callback:
                progress_callback("Intelligent Document Balancing", 70)

            # Group unique examples by source document
            doc_to_examples: Dict[str, List[TrainingExample]] = {}
            for ex in unique_master_examples:
                doc_name = ex.provenance.source_filename or (ex.metadata.get("source") if ex.metadata else "unknown")
                doc_to_examples.setdefault(doc_name, []).append(ex)

            balanced_master_examples: List[TrainingExample] = []
            balancing_removals: Dict[str, int] = {}
            total_unique_pre_balance = len(unique_master_examples)
            num_docs = len(doc_to_examples)

            # Check if any single document exceeds the 65% quality gate limit in multi-document batches (>2 documents)
            dominant_doc = None
            if num_docs > 2 and total_unique_pre_balance > 0:
                for d_name, d_exs in doc_to_examples.items():
                    if len(d_exs) / total_unique_pre_balance > 0.65:
                        dominant_doc = d_name
                        break

            if dominant_doc:
                other_count = sum(len(exs) for d_name, exs in doc_to_examples.items() if d_name != dominant_doc)
                if other_count > 0:
                    # Max allowed target <= 64% so that dominant / total <= 0.64 <= 0.65
                    # target <= (0.64 / 0.36) * other_count
                    max_dominant_target = max(int((0.64 / 0.36) * other_count), 25)
                    logger.info(f"[Intelligent Balancing] Dominant doc '{dominant_doc}' has {len(doc_to_examples[dominant_doc])} examples vs {other_count} in other documents. "
                                f"Balancing dominant document to {max_dominant_target} with category & page diversity.")

                    for d_name, d_exs in doc_to_examples.items():
                        if d_name == dominant_doc and len(d_exs) > max_dominant_target:
                            sampled = self.scorer.sample_with_diversity(d_exs, max_dominant_target)
                            balancing_removals[d_name] = len(d_exs) - len(sampled)
                            balanced_master_examples.extend(sampled)
                        else:
                            balancing_removals[d_name] = 0
                            balanced_master_examples.extend(d_exs)
                else:
                    for d_name, d_exs in doc_to_examples.items():
                        balancing_removals[d_name] = 0
                    balanced_master_examples = unique_master_examples
            else:
                for d_name, d_exs in doc_to_examples.items():
                    balancing_removals[d_name] = 0
                balanced_master_examples = unique_master_examples

            unique_master_examples = balanced_master_examples

            # Reduction Flow Accounting: raw -> accepted -> exact_dedup -> near_dedup -> semantic_dedup -> balancing -> final
            reduction_flow = {
                "overall": {
                    "raw_candidates": total_raw_qa_all,
                    "accepted_candidates": len(master_accepted_examples),
                    "exact_duplicates_removed": dedup_report.get("exact_duplicates", 0),
                    "near_duplicates_removed": dedup_report.get("near_duplicates", 0),
                    "semantic_duplicates_removed": dedup_report.get("semantic_duplicates", 0),
                    "balancing_sampled_out": sum(balancing_removals.values()),
                    "final_unique": len(unique_master_examples)
                },
                "stage_sequence": ["raw", "accepted", "exact_dedup", "near_dedup", "semantic_dedup", "balancing", "final"],
                "balancing_removals_by_document": balancing_removals
            }
            dedup_report["reduction_flow"] = reduction_flow

            # ============================================================
            # STAGE 4: GLOBAL LEAKAGE-SAFE SPLITTING (80 / 10 / 10)
            # ============================================================
            current_stage = "SPLITTING"
            with app.app_context():
                job = db.session.get(DatasetJob, dataset_job_id)
                if job:
                    job.status = "SPLITTING"
                    job.status_reason = f"Splitting {len(unique_master_examples)} unique examples into train/val/test with leakage prevention..."
                    db.session.commit()

            if progress_callback:
                progress_callback("Global Leakage-Safe Splitting", 75)

            train_set, val_set, test_set, split_report = self.splitter.global_leakage_safe_split(
                examples=unique_master_examples,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed
            )

            split_report_path = os.path.join(dataset_dir, "split_report.json")
            with open(split_report_path, 'w', encoding='utf-8') as f:
                json.dump(split_report, f, indent=2, ensure_ascii=False)

            # CHECKPOINT 4: Master Dataset Splits
            self.splitter.export_jsonl(train_set, os.path.join(dataset_dir, "train.jsonl"), include_metadata=True)
            self.splitter.export_jsonl(val_set, os.path.join(dataset_dir, "validation.jsonl"), include_metadata=True)
            self.splitter.export_jsonl(test_set, os.path.join(dataset_dir, "test.jsonl"), include_metadata=True)
            self.splitter.export_rejected(master_rejected_records, os.path.join(dataset_dir, "rejected.jsonl"))

            with app.app_context():
                job = db.session.get(DatasetJob, dataset_job_id)
                if job:
                    job.train_count = len(train_set)
                    job.val_count = len(val_set)
                    job.test_count = len(test_set)
                    db.session.commit()

            # ============================================================
            # STAGE 5: COVERAGE TRACKING (Source, Records & Topics)
            # ============================================================
            current_stage = "COVERAGE"
            topic_counts: Dict[str, int] = {}
            category_counts: Dict[str, int] = {}
            for ex in unique_master_examples:
                cat = ex.category
                category_counts[cat] = category_counts.get(cat, 0) + 1

                # Match mining topics
                u_text = next((m.content for m in ex.messages if m.role == "user"), "").lower()
                a_text = next((m.content for m in ex.messages if m.role == "assistant"), "").lower()
                comb = u_text + " " + a_text
                matched_topic = False
                for kw, topic_name in self.TOPIC_MAPPING.items():
                    if kw in comb:
                        topic_counts[topic_name] = topic_counts.get(topic_name, 0) + 1
                        matched_topic = True
                        break
                if not matched_topic:
                    topic_counts["General Mining & Coal Administration"] = topic_counts.get("General Mining & Coal Administration", 0) + 1

            topic_report = {
                "dataset_job_id": dataset_job_id,
                "total_unique_examples": len(unique_master_examples),
                "topics": topic_counts,
                "categories": category_counts
            }
            with open(os.path.join(dataset_dir, "topic_coverage.json"), 'w', encoding='utf-8') as f:
                json.dump(topic_report, f, indent=2, ensure_ascii=False)

            # Source & Record Coverage Tracking
            doc_counts: Dict[str, int] = {}
            source_coverage_list = []
            doc_splits = split_report.get("document_distribution", {})

            for d_id, res in document_results.items():
                doc_name = res["source_filename"]
                doc_examples = [ex for ex in unique_master_examples if ex.provenance.source_filename == doc_name]
                doc_counts[doc_name] = len(doc_examples)

                doc_recs = res["canonical_records"]
                covered_rec_ids = set()
                for ex in doc_examples:
                    r_id = ex.metadata.get("record_id") if ex.metadata else None
                    if r_id:
                        covered_rec_ids.add(str(r_id))

                coverage_pct = round((len(covered_rec_ids) / max(1, len(doc_recs))) * 100, 1) if doc_recs else 100.0
                split_info = doc_splits.get(doc_name, {})

                anomaly = None
                if len(doc_examples) == 0:
                    anomaly = "Zero examples contributed to final dataset."
                elif doc_recs and len(covered_rec_ids) < len(doc_recs) * 0.3:
                    anomaly = f"Low record coverage ({coverage_pct}%)."

                source_coverage_list.append({
                    "document_id": d_id,
                    "filename": doc_name,
                    "pages": res["page_count"],
                    "records_total": len(doc_recs),
                    "records_covered": len(covered_rec_ids),
                    "record_coverage_pct": coverage_pct,
                    "raw_qa": len(res["raw_examples"]),
                    "accepted_qa": len(res["accepted_examples"]),
                    "duplicates_removed": dedup_report.get("duplicates_by_document", {}).get(doc_name, 0),
                    "final_unique_examples": len(doc_examples),
                    "train_examples": split_info.get("train", 0),
                    "val_examples": split_info.get("validation", 0),
                    "test_examples": split_info.get("test", 0),
                    "anomaly": anomaly
                })

            source_coverage_report = {
                "dataset_job_id": dataset_job_id,
                "total_documents": len(document_results),
                "documents": source_coverage_list
            }
            with open(os.path.join(dataset_dir, "source_coverage.json"), 'w', encoding='utf-8') as f:
                json.dump(source_coverage_report, f, indent=2, ensure_ascii=False)

            # ============================================================
            # STAGE 6: QUALITY GATES EVALUATION
            # ============================================================
            current_stage = "AUDITING"
            with app.app_context():
                job = db.session.get(DatasetJob, dataset_job_id)
                if job:
                    job.status = "AUDITING"
                    job.status_reason = "Auditing 10 pre-training quality gates..."
                    db.session.commit()

            if progress_callback:
                progress_callback("Validating Quality Gates", 85)

            gate_results = self.quality_gates.evaluate_gates(
                train_examples=train_set,
                val_examples=val_set,
                test_examples=test_set,
                topic_counts=topic_counts,
                doc_counts=doc_counts
            )
            with open(os.path.join(dataset_dir, "quality_report.json"), 'w', encoding='utf-8') as f:
                json.dump(gate_results, f, indent=2, ensure_ascii=False)

            # ============================================================
            # STAGE 7: MASTER ARTIFACT EXPORTS
            # ============================================================
            current_stage = "EXPORTING"
            if progress_callback:
                progress_callback("Exporting Master Dataset Artifacts", 90)

            # Human Review Queue
            review_file = os.path.join(dataset_dir, "review.jsonl")
            review_csv = os.path.join(dataset_dir, "review.csv")
            with open(review_file, 'w', encoding='utf-8') as f_rev:
                for ex in unique_master_examples:
                    user_q = next((m.content for m in ex.messages if m.role == "user"), "")
                    asst_a = next((m.content for m in ex.messages if m.role == "assistant"), "")
                    rev_entry = {
                        "example_id": ex.example_id,
                        "dataset_job_id": dataset_job_id,
                        "document_id": ex.provenance.document_id,
                        "source": ex.provenance.source_filename,
                        "category": ex.category,
                        "pages": ex.provenance.page_numbers,
                        "user_question": user_q,
                        "assistant_answer": asst_a,
                        "status": "pending_review",
                        "decision": "pending",
                        "quality_score": ex.quality_score
                    }
                    f_rev.write(json.dumps(rev_entry, ensure_ascii=False) + "\n")

            try:
                import csv
                with open(review_csv, 'w', newline='', encoding='utf-8') as f_csv:
                    writer = csv.writer(f_csv)
                    writer.writerow(["example_id", "document_id", "source", "category", "pages", "user_question", "assistant_answer", "status", "quality_score"])
                    for ex in unique_master_examples:
                        user_q = next((m.content for m in ex.messages if m.role == "user"), "")
                        asst_a = next((m.content for m in ex.messages if m.role == "assistant"), "")
                        p_str = ",".join(str(p) for p in ex.provenance.page_numbers)
                        writer.writerow([ex.example_id, ex.provenance.document_id, ex.provenance.source_filename, ex.category, p_str, user_q, asst_a, "pending_review", ex.quality_score])
            except Exception as e:
                logger.warning(f"Could not generate review.csv: {e}")

            # Source Manifest
            source_docs_info = []
            for d_id, res in document_results.items():
                source_docs_info.append({
                    "document_id": d_id,
                    "filename": res["source_filename"],
                    "sha256": res["source_hash"],
                    "pages": res["page_count"],
                    "status": res["status"],
                    "canonical_records": len(res["canonical_records"]),
                    "qa_generated": len(res["raw_examples"]),
                    "qa_accepted": len(res["accepted_examples"])
                })

            for d_id, err in failed_documents.items():
                source_docs_info.append({
                    "document_id": d_id,
                    "filename": "Unknown",
                    "sha256": "",
                    "pages": 0,
                    "status": "failed",
                    "error": err
                })

            source_manifest_path = os.path.join(dataset_dir, "source_manifest.json")
            with open(source_manifest_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "dataset_job_id": dataset_job_id,
                    "total_documents": total_docs,
                    "successful_documents": len(document_results),
                    "failed_documents": len(failed_documents),
                    "sources": source_docs_info
                }, f, indent=2, ensure_ascii=False)

            # Average Quality Score
            avg_quality = round(sum(ex.quality_score for ex in unique_master_examples) / max(1, len(unique_master_examples)), 3)

            # Master Dataset Manifest
            dataset_manifest = {
                "dataset_job_id": dataset_job_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "quality_gate_status": gate_results["status"],
                "quality_gate_reason": gate_results["status_reason"],
                "average_quality_score": avg_quality,
                "source_documents": source_docs_info,
                "master_pool": {
                    "raw_examples": total_raw_qa_all,
                    "accepted_examples": len(master_accepted_examples),
                    "unique_examples": len(unique_master_examples),
                    "exact_duplicates": dedup_report["exact_duplicates"],
                    "near_duplicates": dedup_report["near_duplicates"],
                    "semantic_duplicates": dedup_report["semantic_duplicates"],
                    "retained_variants": dedup_report["retained_diverse_variants"],
                    "duplicates_removed": dedup_report["duplicates_removed"]
                },
                "split": {
                    "train": len(train_set),
                    "validation": len(val_set),
                    "test": len(test_set),
                    "seed": seed,
                    "ratios": {
                        "train": train_ratio,
                        "validation": val_ratio,
                        "test": test_ratio
                    }
                },
                "categories": category_counts,
                "topics": topic_counts
            }
            dataset_manifest_path = os.path.join(dataset_dir, "dataset_manifest.json")
            with open(dataset_manifest_path, 'w', encoding='utf-8') as f:
                json.dump(dataset_manifest, f, indent=2, ensure_ascii=False)

            # Overall Processing Report
            elapsed_sec = round(time.time() - start_time, 2)
            final_batch_status = "COMPLETED"
            if len(failed_documents) > 0 and len(document_results) > 0:
                final_batch_status = "PARTIAL_SUCCESS"
                status_reason = f"{len(document_results)} of {total_docs} documents contributed ({len(failed_documents)} failed). Quality Gate: {gate_results['status']}."
            elif len(document_results) == 0:
                final_batch_status = "FAILED"
                status_reason = "All source documents failed during processing."
            else:
                final_batch_status = "COMPLETED"
                status_reason = f"All {total_docs} documents processed into high-quality dataset ({len(unique_master_examples)} examples). Quality Gate: {gate_results['status']}."

            batch_report = {
                "dataset_job_id": dataset_job_id,
                "status": final_batch_status,
                "status_reason": status_reason,
                "quality_gate": gate_results,
                "average_quality_score": avg_quality,
                "processing_time_seconds": elapsed_sec,
                "total_documents": total_docs,
                "completed_documents": len(document_results),
                "failed_documents": len(failed_documents),
                "total_pages": total_pages_all,
                "total_canonical_records": total_records_all,
                "raw_qa_generated": total_raw_qa_all,
                "accepted_qa": len(master_accepted_examples),
                "rejected_qa": len(master_rejected_records),
                "exact_duplicates": dedup_report["exact_duplicates"],
                "near_duplicates": dedup_report["near_duplicates"],
                "semantic_duplicates": dedup_report["semantic_duplicates"],
                "retained_variants": dedup_report["retained_diverse_variants"],
                "duplicates_removed": dedup_report["duplicates_removed"],
                "unique_dataset_examples": len(unique_master_examples),
                "train_examples": len(train_set),
                "validation_examples": len(val_set),
                "test_examples": len(test_set),
                "leakage_groups": split_report["leakage_groups_count"],
                "output_directory": os.path.abspath(dataset_dir),
                "split_report": split_report,
                "dedup_report": dedup_report,
                "reduction_flow": reduction_flow,
                "topic_coverage": topic_report,
                "source_coverage": source_coverage_report
            }

            report_path = os.path.join(dataset_dir, "processing_report.json")
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(batch_report, f, indent=2, ensure_ascii=False)

            # CHECKPOINT 5: Mandatory Master Artifact Validation Before Reporting Success
            required_artifacts = [
                ("train.jsonl", len(train_set)),
                ("validation.jsonl", len(val_set)),
                ("test.jsonl", len(test_set)),
                ("dataset_manifest.json", 1),
                ("processing_report.json", 1),
                ("quality_report.json", 1),
                ("split_report.json", 1),
                ("master_pool.jsonl", min(1, len(master_accepted_examples))),
            ]
            for art_name, min_expected in required_artifacts:
                art_path = os.path.join(dataset_dir, art_name)
                if not os.path.exists(art_path):
                    raise FileNotFoundError(f"Required artifact '{art_name}' is missing at {art_path}.")
                if min_expected > 0 and os.path.getsize(art_path) == 0:
                    raise FileNotFoundError(f"Required artifact '{art_name}' is empty (expected at least {min_expected} records) at {art_path}.")
                if art_name in ["train.jsonl", "validation.jsonl", "test.jsonl"] and min_expected > 0:
                    with open(art_path, 'r', encoding='utf-8') as f_chk:
                        actual_lines = sum(1 for line in f_chk if line.strip())
                    if actual_lines != min_expected:
                        raise ValueError(f"Artifact '{art_name}' record count mismatch: expected {min_expected}, found {actual_lines}.")

            # Update DatasetJob in Database atomically
            with app.app_context():
                job = db.session.get(DatasetJob, dataset_job_id)
                if job:
                    job.status = final_batch_status
                    job.status_reason = status_reason
                    job.completed_documents = len(document_results)
                    job.failed_documents = len(failed_documents)
                    job.total_pages = total_pages_all
                    job.total_records = total_records_all
                    job.raw_qa_count = total_raw_qa_all
                    job.accepted_qa_count = len(master_accepted_examples)
                    job.rejected_qa_count = len(master_rejected_records)
                    job.duplicate_qa_count = dedup_report["duplicates_removed"]
                    job.train_count = len(train_set)
                    job.val_count = len(val_set)
                    job.test_count = len(test_set)
                    job.completed_at = datetime.now(timezone.utc)
                    db.session.commit()

            if progress_callback:
                progress_callback("Completed", 100)

            logger.info(f"=== Batch DatasetJob {dataset_job_id} Finished: {final_batch_status} in {elapsed_sec}s ===")
            return batch_report

        except Exception as e:
            err_tb = traceback.format_exc()
            logger.error(f"DatasetJob {dataset_job_id} failed in stage '{current_stage}': {type(e).__name__}: {e}\n{err_tb}")
            fail_status = "FAILED"
            if current_stage == "AGGREGATING":
                fail_status = "FAILED_AGGREGATION"
            elif current_stage == "DEDUPLICATING":
                fail_status = "FAILED_DEDUPLICATION"
            elif current_stage == "SPLITTING":
                fail_status = "FAILED_SPLIT"
            elif current_stage == "AUDITING":
                fail_status = "FAILED_AUDIT"
            elif current_stage == "EXPORTING":
                fail_status = "FAILED_EXPORT"
            elif len(document_results) > 0:
                fail_status = "PARTIAL_SUCCESS"

            with app.app_context():
                job = db.session.get(DatasetJob, dataset_job_id)
                if job:
                    job.status = fail_status
                    job.status_reason = f"Stage '{current_stage}' failed ({type(e).__name__}): {str(e)}"
                    job.completed_documents = len(document_results)
                    job.failed_documents = len(failed_documents)
                    job.total_pages = total_pages_all
                    job.total_records = total_records_all
                    job.raw_qa_count = total_raw_qa_all
                    if master_accepted_examples:
                        job.accepted_qa_count = len(master_accepted_examples)
                    db.session.commit()
            raise
