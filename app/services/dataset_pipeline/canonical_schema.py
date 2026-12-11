from datetime import datetime, timezone
from enum import Enum
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field

class PageClassification(str, Enum):
    TEXT_NATIVE = "TEXT_NATIVE"
    SCANNED = "SCANNED"
    MIXED = "MIXED"
    LOW_QUALITY = "LOW_QUALITY"

class ElementType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    LIST = "list"
    CHART = "chart"
    CAPTION = "caption"

class TableCell(BaseModel):
    text: str = ""
    row_idx: int = 0
    col_idx: int = 0
    row_span: int = 1
    col_span: int = 1
    is_header: bool = False

class TableStructure(BaseModel):
    table_id: str
    title: str = ""
    page_number: int = 1
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    units: Optional[str] = None
    footnotes: List[str] = Field(default_factory=list)
    markdown: str = ""

class Element(BaseModel):
    element_id: str
    element_type: ElementType = ElementType.PARAGRAPH
    text: str = ""
    page_number: int = 1
    bbox: Optional[List[float]] = None # [x0, y0, x1, y1]
    confidence: float = 1.0
    section: Optional[str] = None
    subsection: Optional[str] = None
    table_data: Optional[TableStructure] = None
    source_reference: Optional[str] = None

class CanonicalRecord(BaseModel):
    source_document_id: str
    page_number: int
    record_id: str
    serial_number: Optional[Union[int, str]] = None
    title: str = ""
    implementing_agency: Optional[str] = None
    project_code: Optional[str] = None
    approved_outlay: Optional[str] = None
    month_start: Optional[str] = None
    month_complete: Optional[str] = None
    source_text: str = ""
    confidence: float = 1.0
    metadata: Dict[str, Any] = Field(default_factory=dict)

class Page(BaseModel):
    page_number: int
    width: float = 0.0
    height: float = 0.0
    classification: PageClassification = PageClassification.TEXT_NATIVE
    elements: List[Element] = Field(default_factory=list)

class CanonicalDocument(BaseModel):
    document_id: str
    source_filename: str
    source_hash: str
    total_pages: int
    processing_version: str = "1.0.0"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    pages: List[Page] = Field(default_factory=list)
    records: List[CanonicalRecord] = Field(default_factory=list)
    extraction: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)

class ChatMessage(BaseModel):
    role: str # "user" or "assistant" or "system"
    content: str

class Provenance(BaseModel):
    document_id: str
    source_filename: str
    source_hash: str
    page_numbers: List[int] = Field(default_factory=list)
    section: Optional[str] = None
    element_ids: List[str] = Field(default_factory=list)
    generation_method: str = "template"
    processing_version: str = "1.0.0"

class TrainingExample(BaseModel):
    example_id: str
    category: str
    messages: List[ChatMessage]
    provenance: Provenance
    quality_score: float = 1.0
    needs_review: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)

class RejectionRecord(BaseModel):
    example_id: str
    question: str
    answer: str
    rejection_reason: str
    validator: str
    provenance: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
