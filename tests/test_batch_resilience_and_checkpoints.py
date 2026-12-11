import os
import json
import time
import pytest
from app.models import db, DatasetJob, DocumentJob
from app.services.dataset_pipeline.canonical_schema import TrainingExample, ChatMessage, Provenance, CanonicalRecord
from app.services.dataset_pipeline.deduplicator import DatasetDeduplicator
from app.services.dataset_pipeline.batch_runner import BatchDatasetRunner


def test_fast_indexed_deduplication_large_scale():
    """Verify that global deduplication handles 15,000+ examples in under 2 seconds without O(N^2) stalls."""
    deduplicator = DatasetDeduplicator()
    examples = []
    
    templates = [
        "What was the coal production of mine {id} in financial year {year}?",
        "How much revenue was earned by division {id} during quarter {year}?",
        "What is the total workforce count stationed at facility {id} as of {year}?",
        "Detail the geological reserves identified in block {id} under survey {year}.",
        "What safety violations were recorded in sector {id} for period {year}?"
    ]

    # Generate 15,000 synthetic examples across 5 simulated documents
    for doc_idx in range(5):
        doc_id = f"doc_perf_{doc_idx}"
        for i in range(3000):
            t_idx = i % len(templates)
            q_id = i % 500
            yr = 2020 + (i % 5)
            q_text = templates[t_idx].format(id=q_id, year=yr)
            examples.append(
                TrainingExample(
                    example_id=f"{doc_id}_ex_{i}",
                    category="numerical" if i % 2 == 0 else "field_extraction",
                    messages=[
                        ChatMessage(role="user", content=q_text),
                        ChatMessage(role="assistant", content=f"Reported value for {q_id} in {yr} is {100 + i % 900}.")
                    ],
                    provenance=Provenance(
                        document_id=doc_id,
                        source_filename=f"sector_{doc_idx}.xlsx",
                        source_hash=f"hash_{doc_idx}",
                        page_numbers=[1]
                    )
                )
            )

    t0 = time.time()
    unique_examples, report = deduplicator.global_deduplicate(examples)
    elapsed = time.time() - t0

    assert elapsed < 2.0, f"Deduplication took {elapsed:.2f}s, expected < 2.0s"
    assert len(unique_examples) > 0
    assert report["duplicates_removed"] > 0
    assert report["total_input_examples"] == 15000



def test_checkpoints_created_and_resumable(app, tmp_path):
    """Verify checkpoints 1 through 5 are generated and completed documents are not re-processed upon resumption."""
    with app.app_context():
        # Setup test dataset job
        dataset_id = "test_checkpoints_batch_123"
        job = DatasetJob(
            id=dataset_id,
            name="Checkpoints Test Dataset",
            total_documents=2,
            status="QUEUED"
        )
        db.session.add(job)

        doc1 = DocumentJob(
            id="doc_ckpt_1",
            dataset_job_id=dataset_id,
            filename="test1.xlsx",
            file_path=os.path.join(tmp_path, "dummy1.xlsx"),
            status="COMPLETED",
            page_count=5,
            canonical_records_count=10,
            accepted_qa_count=20
        )
        doc2 = DocumentJob(
            id="doc_ckpt_2",
            dataset_job_id=dataset_id,
            filename="test2.xlsx",
            file_path=os.path.join(tmp_path, "dummy2.xlsx"),
            status="COMPLETED",
            page_count=3,
            canonical_records_count=6,
            accepted_qa_count=12
        )
        db.session.add_all([doc1, doc2])
        db.session.commit()

        # Create mock artifacts for doc1 and doc2
        artifacts_base = os.path.join(tmp_path, "artifacts")
        doc1_dir = os.path.join(artifacts_base, dataset_id, "documents", "doc_ckpt_1")
        doc2_dir = os.path.join(artifacts_base, dataset_id, "documents", "doc_ckpt_2")
        os.makedirs(doc1_dir, exist_ok=True)
        os.makedirs(doc2_dir, exist_ok=True)

        for d_dir, d_id, fname, count in [(doc1_dir, "doc_ckpt_1", "test1.xlsx", 20), (doc2_dir, "doc_ckpt_2", "test2.xlsx", 12)]:
            with open(os.path.join(d_dir, "document_processing_report.json"), "w") as f:
                json.dump({"warnings": [], "diagnostics": {}}, f)
            with open(os.path.join(d_dir, "canonical_records.json"), "w") as f:
                records = [
                    {
                        "source_document_id": d_id,
                        "page_number": 1,
                        "record_id": f"{d_id}_r_{i}",
                        "serial_number": str(i),
                        "title": f"Project {i}",
                        "source_text": f"Project text {i}",
                        "confidence": 1.0,
                        "metadata": {}
                    }
                    for i in range(count // 2)
                ]
                json.dump(records, f)
            with open(os.path.join(d_dir, "document_qa.jsonl"), "w") as f:
                for i in range(count):
                    f.write(json.dumps({
                        "messages": [
                            {"role": "user", "content": f"Question for {d_id} item {i}?"},
                            {"role": "assistant", "content": f"Answer for {d_id} item {i}."}
                        ],
                        "metadata": {
                            "document_id": d_id,
                            "source_filename": fname,
                            "page_numbers": [1],
                            "record_id": f"{d_id}_r_{i // 2}"
                        },
                        "category": "field_extraction"
                    }) + "\n")

        # Run BatchDatasetRunner with mock artifacts (should resume seamlessly)
        runner = BatchDatasetRunner(output_base_dir=artifacts_base)
        res = runner.run_batch(app, dataset_id)

        assert res["status"] in ["COMPLETED", "PARTIAL_SUCCESS"]
        assert res["total_canonical_records"] == 16
        assert res["accepted_qa"] == 32

        # Verify Checkpoints on disk
        ckpt_dir = os.path.join(artifacts_base, dataset_id, "checkpoints")
        assert os.path.exists(os.path.join(ckpt_dir, "checkpoint_1_documents.json"))
        assert os.path.exists(os.path.join(ckpt_dir, "master_pool.jsonl"))
        assert os.path.exists(os.path.join(ckpt_dir, "dedup_pool.jsonl"))

        # Verify final artifacts on disk
        dataset_dir = os.path.join(artifacts_base, dataset_id)
        assert os.path.exists(os.path.join(dataset_dir, "master_pool.jsonl"))
        assert os.path.exists(os.path.join(dataset_dir, "train.jsonl"))
        assert os.path.exists(os.path.join(dataset_dir, "validation.jsonl"))
        assert os.path.exists(os.path.join(dataset_dir, "test.jsonl"))
        assert os.path.exists(os.path.join(dataset_dir, "dataset_manifest.json"))
        assert os.path.exists(os.path.join(dataset_dir, "quality_report.json"))

        # Verify DB counts were updated and not zeroed out
        updated_job = db.session.get(DatasetJob, dataset_id)
        assert updated_job.completed_documents == 2
        assert updated_job.total_pages == 8
        assert updated_job.total_records == 16
        assert updated_job.accepted_qa_count == 32
        assert updated_job.train_count > 0
