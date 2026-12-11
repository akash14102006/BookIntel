import os
import json
import pytest
from app.services.dataset_pipeline import (
    CanonicalDocument,
    Page,
    Element,
    ElementType,
    TableStructure,
    TrainingExample,
    ChatMessage,
    Provenance,
    PDFAnalyzer,
    OCRPolicy,
    DocumentNormalizer,
    TableProcessor,
    DatasetGenerator,
    DatasetValidator,
    DatasetDeduplicator,
    LeakageAwareSplitter,
    HumanReviewManager,
    DatasetPipelineRunner
)

def test_canonical_schema_and_provenance():
    prov = Provenance(
        document_id="doc_123",
        source_filename="coal_directory.pdf",
        source_hash="abcd1234efgh5678",
        page_numbers=[45],
        section="Production & Productivity",
        element_ids=["el_1"],
        generation_method="template"
    )
    example = TrainingExample(
        example_id="ex_1",
        category="factual_qa",
        messages=[
            ChatMessage(role="user", content="When did coal production start?"),
            ChatMessage(role="assistant", content="Coal production began in 1774.")
        ],
        provenance=prov
    )
    d = example.model_dump()
    assert d["example_id"] == "ex_1"
    assert d["provenance"]["document_id"] == "doc_123"
    assert d["provenance"]["page_numbers"] == [45]
    assert len(d["messages"]) == 2

def test_document_normalizer():
    # Test de-hyphenation
    corrupted_text = "The coal indus-\ntry experienced signifi-\ncant expansion in 2024."
    cleaned = DocumentNormalizer.normalize_text(corrupted_text)
    assert "industry" in cleaned
    assert "significant" in cleaned
    assert "indus-\n" not in cleaned

    # Test section hierarchy propagation
    doc = CanonicalDocument(
        document_id="doc_test",
        source_filename="test.pdf",
        source_hash="1234",
        total_pages=1,
        pages=[
            Page(
                page_number=1,
                elements=[
                    Element(element_id="e1", element_type=ElementType.HEADING, text="Section 3: Production Trends", page_number=1),
                    Element(element_id="e2", element_type=ElementType.PARAGRAPH, text="Total raw coal production grew steadily.", page_number=1)
                ]
            )
        ]
    )
    norm_doc = DocumentNormalizer.normalize_document(doc)
    assert norm_doc.pages[0].elements[1].section == "Section 3: Production Trends"

def test_table_processor():
    raw_md = """
| Year | Raw Coal (MT) | Growth (%) |
| --- | --- | --- |
| 2023-24 | 780.5 | 8.2% |
| 2024-25 | 840.1 | 7.6% |
"""
    table = TableProcessor.parse_table_matrix_from_text(raw_md, page_number=51, title="Table 3.1 Coal Output")
    assert table is not None
    assert table.title == "Table 3.1 Coal Output"
    assert len(table.headers) == 3
    assert len(table.rows) == 2
    assert table.rows[0][1] == "780.5"

def test_dataset_generator_and_validator():
    tab = TableStructure(
        table_id="tab_1",
        title="Table 3.1 Production",
        page_number=12,
        headers=["Company", "Output (MT)"],
        rows=[["CIL", "703.2"], ["SCCL", "70.0"]]
    )
    doc = CanonicalDocument(
        document_id="doc_1",
        source_filename="report.pdf",
        source_hash="hash1",
        total_pages=1,
        pages=[
            Page(
                page_number=12,
                elements=[
                    Element(element_id="el_1", element_type=ElementType.HEADING, text="Coal Companies", page_number=12),
                    Element(element_id="el_2", element_type=ElementType.PARAGRAPH, text="Coking coal is defined as coal suitable for carbonization.", page_number=12),
                    Element(element_id="el_3", element_type=ElementType.TABLE, text="", page_number=12, table_data=tab)
                ]
            )
        ]
    )
    generator = DatasetGenerator()
    examples = generator.generate_from_document(doc)
    assert len(examples) >= 2

    validator = DatasetValidator(reject_ungrounded_numbers=True)
    accepted, rejected = validator.validate_dataset(examples, doc)
    assert len(accepted) > 0

    # Test rejection of hallucinated number
    hallucinated_ex = TrainingExample(
        example_id="bad_1",
        category="factual_qa",
        messages=[
            ChatMessage(role="user", content="What was the output?"),
            ChatMessage(role="assistant", content="The output was 99999.9 MT.") # 99999.9 does not exist in doc
        ],
        provenance=examples[0].provenance
    )
    is_valid, rej_record = validator.validate_example(hallucinated_ex, doc)
    assert not is_valid
    assert "Numeric mismatch" in rej_record.rejection_reason

def test_deduplication_and_splitting(tmp_path):
    prov = Provenance(
        document_id="d1", source_filename="f1.pdf", source_hash="h1",
        page_numbers=[1], section="Sec A", element_ids=["e1"]
    )
    ex1 = TrainingExample(
        example_id="1", category="qa",
        messages=[ChatMessage(role="user", content="What is coal?"), ChatMessage(role="assistant", content="A fossil fuel.")],
        provenance=prov
    )
    # Duplicate with different capitalization/punctuation
    ex2 = TrainingExample(
        example_id="2", category="qa",
        messages=[ChatMessage(role="user", content="what is coal???"), ChatMessage(role="assistant", content="A fossil fuel.")],
        provenance=prov
    )
    ex3 = TrainingExample(
        example_id="3", category="qa",
        messages=[ChatMessage(role="user", content="Where is coal mined?"), ChatMessage(role="assistant", content="Underground and opencast mines.")],
        provenance=prov
    )

    dedup = DatasetDeduplicator()
    unique, dups = dedup.deduplicate([ex1, ex2, ex3])
    assert len(unique) == 2
    assert dups == 1

    splitter = LeakageAwareSplitter()
    train, val, test = splitter.split_dataset(unique)
    assert len(train) + len(val) + len(test) == 2

    # Test JSONL export
    out_file = str(tmp_path / "train.jsonl")
    splitter.export_jsonl(train, out_file)
    assert os.path.exists(out_file)
    with open(out_file, 'r', encoding='utf-8') as f:
        line = json.loads(f.readline())
        assert "messages" in line
