import re
import uuid
import logging
from typing import List, Dict, Any, Optional, Tuple
from .canonical_schema import (
    CanonicalDocument,
    CanonicalRecord,
    Element,
    ElementType,
    TrainingExample,
    ChatMessage,
    Provenance,
    TableStructure
)

logger = logging.getLogger(__name__)

class DatasetGenerator:
    """
    Advanced, Content-Aware Fine-Tuning Dataset Generator for Coal & Mining Documents.
    Generates source-grounded, multi-category training examples across:
    A. Direct Fact Extraction (disambiguated by project title/context)
    B. Entity Questions (implementing agencies, PSUs, research bodies)
    C. Temporal Questions (start, completion, duration, period)
    D. Numerical Questions (outlays in lakh/crore, verified against source)
    E. Semantic / Conceptual Questions (project objectives, challenges)
    F. Domain Thematic Questions (20+ specialized mining themes)
    G. Multi-Field Questions (combining agency, outlay, and timeline)
    H. Multi-Hop Questions (thematic concept -> project title -> agency -> completion)
    I. Comparison Questions (cross-project comparison within documents)
    J. Document-Level Questions (overarching research themes, safety initiatives)
    K. Table Interpretation Questions (highest outlay, agency counts, tabular analysis)
    """

    MINING_THEMES = [
        ("mine fire", "coal mine fire detection, prevention, and thermal inversion"),
        ("fire", "mine fire prevention and thermal monitoring"),
        ("ventilation", "underground mine ventilation optimization and air monitoring"),
        ("subsidence", "strata control, surface subsidence prediction, and continuous monitoring"),
        ("strata", "strata control, roof support, and geotechnical stability"),
        ("cbm", "coal bed methane (CBM) drainage and resource exploration"),
        ("methane", "methane drainage, gas monitoring, and utilization"),
        ("opencast", "opencast coal mining techniques and slope stability"),
        ("underground", "underground coal mining methods and pillar liquidation"),
        ("highwall", "highwall mining extraction and stability"),
        ("blasting", "rock fragmentation, explosives, and vibration minimization"),
        ("dump", "overburden dump height stability and slope monitoring"),
        ("coking coal", "coking coal washing, characterization, and beneficiation"),
        ("beneficiation", "coal preparation, dry washing, and quality enhancement"),
        ("optical fiber", "optical instrumentation and velocity of detonation measurement"),
        ("artificial intelligence", "AI and machine learning applications in automated mining systems"),
        ("virtual reality", "virtual reality simulation for miner safety training"),
        ("prognosis", "real-time equipment health prognosis and condition monitoring"),
        ("reclamation", "ecological restoration, mine land reclamation, and environmental sustainability"),
        ("co2", "carbon dioxide capture, conversion, and clean coal initiatives"),
        ("safety", "occupational safety, hazard identification, and disaster prevention")
    ]

    def __init__(self, processing_version: str = "2.0.0"):
        self.processing_version = processing_version

    def _build_provenance(
        self,
        doc: CanonicalDocument,
        pages: List[int],
        section: Optional[str],
        element_ids: List[str],
        method: str = "deterministic_template"
    ) -> Provenance:
        return Provenance(
            document_id=doc.document_id,
            source_filename=doc.source_filename,
            source_hash=doc.source_hash,
            page_numbers=sorted(list(set(pages))),
            section=section,
            element_ids=element_ids,
            generation_method=method,
            processing_version=self.processing_version
        )

    @staticmethod
    def _clean_title(title: str, max_len: int = 90) -> str:
        t = title.strip().replace("\n", " ")
        t = re.sub(r'\s+', ' ', t)
        if len(t) > max_len:
            return t[:max_len].rsplit(' ', 1)[0] + "..."
        return t

    @staticmethod
    def _format_outlay(outlay_raw: str) -> Tuple[str, str]:
        """
        Extracts primary numerical value and formats clean answer string.
        Preserves exact numerical values while standardizing presentation to ₹XX.XX lakh.
        """
        s = outlay_raw.strip()
        num_match = re.search(r'\b\d+(?:,\d{3})*(?:\.\d+)?\b', s)
        num_str = num_match.group(0) if num_match else s
        # Remove any extraneous trailing agency text that may have leaked into outlay field
        clean_num = num_str.replace(',', '')
        formatted = f"₹{num_str} lakh"
        return clean_num, formatted

    def generate_from_canonical_records(self, doc: CanonicalDocument) -> List[TrainingExample]:
        """Generates source-grounded QA pairs covering categories A, B, C, D, E, F, G, H from CanonicalRecords."""
        examples: List[TrainingExample] = []
        doc_name = doc.source_filename

        for rec in doc.records:
            sl = rec.serial_number or rec.record_id
            page = rec.page_number
            title = rec.title.strip()
            title_short = self._clean_title(title)
            agency = rec.implementing_agency.strip() if rec.implementing_agency else None
            code = rec.project_code.strip() if rec.project_code else None
            outlay_raw = rec.approved_outlay.strip() if rec.approved_outlay else None
            start_m = rec.month_start.strip() if rec.month_start else None
            comp_m = rec.month_complete.strip() if rec.month_complete else None

            dataset_id = (rec.metadata.get("dataset_id") if rec.metadata else None) or doc.metadata.get("dataset_job_id")
            sheet_name = rec.metadata.get("sheet_name") if rec.metadata else None
            row_number = rec.metadata.get("row_number") if rec.metadata else None

            base_meta = {
                "dataset_id": dataset_id,
                "document_id": doc.document_id,
                "filename": doc_name,
                "page": page,
                "record_id": str(sl),
                "source": doc_name,
                "source_text": rec.source_text
            }
            if sheet_name is not None:
                base_meta["sheet_name"] = sheet_name
            if row_number is not None:
                base_meta["row_number"] = row_number

            section_name = f"Sheet: {sheet_name}" if sheet_name else "Approved Outlay"

            # -------------------------------------------------------------
            # A & D. DIRECT FACT EXTRACTION & NUMERICAL OUTLAY
            # -------------------------------------------------------------
            if outlay_raw:
                clean_num, formatted_outlay = self._format_outlay(outlay_raw)
                # A. Direct Fact Question
                ex_id_a = f"ex_outlay_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_a,
                    category="field_extraction",
                    messages=[
                        ChatMessage(role="user", content=f"For project {sl} ('{title_short}'), what was the approved outlay?"),
                        ChatMessage(role="assistant", content=f"The approved outlay for project {sl} ('{title_short}') was {formatted_outlay}.")
                    ],
                    provenance=self._build_provenance(doc, [page], section_name, [rec.record_id], "direct_outlay"),
                    metadata=dict(base_meta, fact_type="outlay")
                ))

                # D. Numerical Question
                ex_id_d = f"ex_num_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_d,
                    category="numerical",
                    messages=[
                        ChatMessage(role="user", content=f"What was the financial fund allocation in lakh approved for project {sl} ('{title_short}')?"),
                        ChatMessage(role="assistant", content=f"The approved fund allocation was {formatted_outlay} (Project {sl}).")
                    ],
                    provenance=self._build_provenance(doc, [page], "Project Budget", [rec.record_id], "numerical_outlay"),
                    metadata=dict(base_meta, fact_type="numerical_outlay")
                ))

            # -------------------------------------------------------------
            # B. ENTITY QUESTIONS (Implementing Agency / Institution)
            # -------------------------------------------------------------
            if agency and len(agency) >= 2:
                ex_id_b = f"ex_agency_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_b,
                    category="entity",
                    messages=[
                        ChatMessage(role="user", content=f"Which organization or research institution implemented project {sl} ('{title_short}')?"),
                        ChatMessage(role="assistant", content=f"Project {sl} was implemented by {agency}.")
                    ],
                    provenance=self._build_provenance(doc, [page], "Implementing Agency", [rec.record_id], "entity_agency"),
                    metadata=dict(base_meta, fact_type="agency")
                ))

            # -------------------------------------------------------------
            # A. PROJECT CODE EXTRACTION
            # -------------------------------------------------------------
            if code and len(code) >= 3:
                ex_id_c = f"ex_code_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_c,
                    category="field_extraction",
                    messages=[
                        ChatMessage(role="user", content=f"What is the official project code assigned to project {sl} ('{title_short}')?"),
                        ChatMessage(role="assistant", content=f"The project code for '{title_short}' (Project {sl}) is {code}.")
                    ],
                    provenance=self._build_provenance(doc, [page], "Project Code", [rec.record_id], "field_project_code"),
                    metadata=dict(base_meta, fact_type="project_code")
                ))

            # -------------------------------------------------------------
            # C. TEMPORAL QUESTIONS (Start, Completion, Timeline)
            # -------------------------------------------------------------
            if start_m and comp_m:
                ex_id_t = f"ex_temp_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_t,
                    category="temporal",
                    messages=[
                        ChatMessage(role="user", content=f"What was the implementation timeline (start and completion) for project {sl} ('{title_short}')?"),
                        ChatMessage(role="assistant", content=f"Project {sl} commenced in {start_m} and was completed in {comp_m}.")
                    ],
                    provenance=self._build_provenance(doc, [page], "Implementation Timeline", [rec.record_id], "temporal_timeline"),
                    metadata=dict(base_meta, fact_type="timeline")
                ))
            elif comp_m:
                ex_id_t = f"ex_comp_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_t,
                    category="temporal",
                    messages=[
                        ChatMessage(role="user", content=f"When was project {sl} ('{title_short}') completed?"),
                        ChatMessage(role="assistant", content=f"Project {sl} was completed in {comp_m}.")
                    ],
                    provenance=self._build_provenance(doc, [page], "Completion Date", [rec.record_id], "temporal_completion"),
                    metadata=dict(base_meta, fact_type="completion")
                ))

            # -------------------------------------------------------------
            # G. MULTI-FIELD QUESTIONS (Agency + Outlay / Timeline + Code)
            # -------------------------------------------------------------
            if agency and outlay_raw:
                clean_num, formatted_outlay = self._format_outlay(outlay_raw)
                ex_id_mf = f"ex_mf_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_mf,
                    category="multi_field",
                    messages=[
                        ChatMessage(role="user", content=f"Who implemented project {sl} ('{title_short}') and what was its approved outlay?"),
                        ChatMessage(role="assistant", content=f"Project {sl} was implemented by {agency} with an approved outlay of {formatted_outlay}.")
                    ],
                    provenance=self._build_provenance(doc, [page], "Agency and Budget", [rec.record_id], "multi_field_agency_outlay"),
                    metadata=dict(base_meta, fact_type="multi_field_agency_outlay")
                ))

            if code and comp_m:
                ex_id_mf2 = f"ex_mf2_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_mf2,
                    category="multi_field",
                    messages=[
                        ChatMessage(role="user", content=f"What was the project code and completion date for project {sl} ('{title_short}')?"),
                        ChatMessage(role="assistant", content=f"Project {sl} ('{title_short}') was registered under project code {code} and completed in {comp_m}.")
                    ],
                    provenance=self._build_provenance(doc, [page], "Code and Completion", [rec.record_id], "multi_field_code_comp"),
                    metadata=dict(base_meta, fact_type="multi_field_code_comp")
                ))

            # -------------------------------------------------------------
            # F & H. DOMAIN THEMES & MULTI-HOP QUESTIONS
            # -------------------------------------------------------------
            title_lower = title.lower()
            for kw, kw_desc in self.MINING_THEMES:
                if kw in title_lower:
                    # F. Domain Concept Question
                    ex_id_dom = f"ex_dom_{uuid.uuid4().hex[:8]}"
                    examples.append(TrainingExample(
                        example_id=ex_id_dom,
                        category="semantic_domain",
                        messages=[
                            ChatMessage(role="user", content=f"Which project investigated {kw_desc} ('{title_short}', Project {sl})?"),
                            ChatMessage(role="assistant", content=f"Project {sl}, titled '{title_short}', focused on this domain area.")
                        ],
                        provenance=self._build_provenance(doc, [page], "Domain Themes", [rec.record_id], "semantic_domain_theme"),
                        metadata=dict(base_meta, fact_type="domain_theme", domain_topic=kw)
                    ))

                    # H. Multi-Hop Question (linking Theme -> Agency -> Timeline/Outlay)
                    if agency:
                        ex_id_mh = f"ex_mh_{uuid.uuid4().hex[:8]}"
                        asst_content = f"Project {sl} ('{title_short}') focused on {kw_desc}. It was conducted by {agency}"
                        if comp_m:
                            asst_content += f" and completed in {comp_m}."
                        elif outlay_raw:
                            clean_num, formatted_outlay = self._format_outlay(outlay_raw)
                            asst_content += f" with an approved outlay of {formatted_outlay}."
                        else:
                            asst_content += "."

                        examples.append(TrainingExample(
                            example_id=ex_id_mh,
                            category="multi_hop",
                            messages=[
                                ChatMessage(role="user", content=f"Which research project focused on {kw_desc} ('{title_short}', Project {sl}), and which institution executed it?"),
                                ChatMessage(role="assistant", content=asst_content)
                            ],
                            provenance=self._build_provenance(doc, [page], "Thematic Research", [rec.record_id], "multi_hop_theme_agency"),
                            metadata=dict(base_meta, fact_type="multi_hop", domain_topic=kw)
                        ))
                    break  # One theme match per record to keep focused

            # -------------------------------------------------------------
            # SPREADSHEET ROW AND CELL EXTRACTION (Grounded in Sheet & Row)
            # -------------------------------------------------------------
            if sheet_name and row_number:
                # Row Summary Question
                ex_id_row = f"ex_row_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_row,
                    category="record_summary",
                    messages=[
                        ChatMessage(role="user", content=f"What details are recorded in row {row_number} of sheet '{sheet_name}' in {doc_name}?"),
                        ChatMessage(role="assistant", content=f"Row {row_number} of sheet '{sheet_name}' records: {rec.source_text}.")
                    ],
                    provenance=self._build_provenance(doc, [page], f"Sheet: {sheet_name}", [rec.record_id], "spreadsheet_row_summary"),
                    metadata=dict(base_meta, fact_type="row_summary")
                ))

                # Key Column / Cell Extraction Questions
                raw_row = rec.metadata.get("raw_row", {}) if rec.metadata else {}
                cell_count = 0
                for col_k, cell_v in raw_row.items():
                    if cell_count >= 3:
                        break
                    cell_str = str(cell_v).strip()
                    if not cell_str or len(cell_str) > 120:
                        continue
                    col_lower = col_k.lower().strip()
                    # Skip columns already covered by specific fact extractors
                    if any(k in col_lower for k in ["outlay", "agency", "code", "start", "complete", "title", "serial", "sl"]):
                        continue

                    ex_id_cell = f"ex_cell_{uuid.uuid4().hex[:8]}"
                    subject_label = f"'{title_short}'" if title_short else f"record {sl}"
                    examples.append(TrainingExample(
                        example_id=ex_id_cell,
                        category="field_extraction",
                        messages=[
                            ChatMessage(role="user", content=f"In {doc_name} (Sheet: '{sheet_name}', Row: {row_number}), what is the {col_k} for {subject_label}?"),
                            ChatMessage(role="assistant", content=f"According to sheet '{sheet_name}', row {row_number} ({subject_label}), the {col_k} is {cell_str}.")
                        ],
                        provenance=self._build_provenance(doc, [page], f"Sheet: {sheet_name}", [rec.record_id], "spreadsheet_cell_extraction"),
                        metadata=dict(base_meta, fact_type=f"cell_{col_k}", column=col_k)
                    ))
                    cell_count += 1

        # -------------------------------------------------------------
        # I. COMPARISON QUESTIONS (Cross-Project Comparison within document)
        # -------------------------------------------------------------
        records_with_outlay = [
            r for r in doc.records
            if r.approved_outlay and re.search(r'\b\d+(?:\.\d+)?\b', r.approved_outlay)
        ]
        if len(records_with_outlay) >= 2:
            # Pair adjacent records for grounded comparison
            for idx in range(min(4, len(records_with_outlay) - 1)):
                r1 = records_with_outlay[idx]
                r2 = records_with_outlay[idx + 1]
                v1_match = re.search(r'\b\d+(?:,\d{3})*(?:\.\d+)?\b', r1.approved_outlay)
                v2_match = re.search(r'\b\d+(?:,\d{3})*(?:\.\d+)?\b', r2.approved_outlay)
                if v1_match and v2_match:
                    try:
                        val1 = float(v1_match.group(0).replace(',', ''))
                        val2 = float(v2_match.group(0).replace(',', ''))
                        if val1 != val2:
                            sl1 = r1.serial_number or r1.record_id
                            sl2 = r2.serial_number or r2.record_id
                            t1_s = self._clean_title(r1.title, max_len=60)
                            t2_s = self._clean_title(r2.title, max_len=60)
                            higher_r = r1 if val1 > val2 else r2
                            higher_sl = sl1 if val1 > val2 else sl2
                            higher_title = t1_s if val1 > val2 else t2_s
                            higher_val = max(val1, val2)
                            lower_val = min(val1, val2)

                            ex_id_cmp = f"ex_cmp_{uuid.uuid4().hex[:8]}"
                            examples.append(TrainingExample(
                                example_id=ex_id_cmp,
                                category="comparison",
                                messages=[
                                    ChatMessage(role="user", content=f"Between project {sl1} ('{t1_s}') and project {sl2} ('{t2_s}'), which had a higher approved outlay?"),
                                    ChatMessage(role="assistant", content=f"Project {higher_sl} ('{higher_title}') had the higher approved outlay at ₹{higher_val} lakh compared to ₹{lower_val} lakh for the other project.")
                                ],
                                provenance=self._build_provenance(
                                    doc,
                                    [r1.page_number, r2.page_number],
                                    "Budget Comparison",
                                    [r1.record_id, r2.record_id],
                                    "record_comparison"
                                ),
                                metadata={
                                    "document_id": doc.document_id,
                                    "page": r1.page_number,
                                    "record_id": f"{sl1}_{sl2}",
                                    "source": doc_name,
                                    "source_text": f"{r1.source_text} | {r2.source_text}",
                                    "fact_type": "budget_comparison"
                                }
                            ))
                    except ValueError:
                        pass

        return examples

    def generate_from_document(self, doc: CanonicalDocument) -> List[TrainingExample]:
        """Generates comprehensive training examples across all categories A through K."""
        examples: List[TrainingExample] = []
        doc_name = doc.source_filename

        # 1. Primary: Generate from Canonical Records
        if doc.records:
            record_examples = self.generate_from_canonical_records(doc)
            examples.extend(record_examples)
            logger.info(f"Generated {len(record_examples)} examples from {len(doc.records)} canonical records in {doc_name}.")

        # 2. Table Interpretation & Synthesis Questions (Category K)
        for page in doc.pages:
            for elem in page.elements:
                if elem.element_type == ElementType.TABLE and elem.table_data:
                    tab = elem.table_data
                    headers = tab.headers
                    rows = tab.rows
                    title = tab.title or f"Table on page {page.page_number}"
                    header_str = ", ".join(headers) if headers else "specified columns"

                    # K. Table Overview
                    ex_id_k1 = f"ex_tab_ov_{uuid.uuid4().hex[:8]}"
                    examples.append(TrainingExample(
                        example_id=ex_id_k1,
                        category="table_interpretation",
                        messages=[
                            ChatMessage(role="user", content=f"What structure and metrics are presented in {title} from {doc_name}?"),
                            ChatMessage(role="assistant", content=f"{title} (page {page.page_number}) documents tabular mining data structured with the following fields: {header_str}.")
                        ],
                        provenance=self._build_provenance(doc, [page.page_number], elem.section, [elem.element_id], "table_overview"),
                        metadata={
                            "document_id": doc.document_id,
                            "page": page.page_number,
                            "record_id": elem.element_id,
                            "source": doc_name,
                            "source_text": elem.text[:500],
                            "fact_type": "table_overview"
                        }
                    ))

                    # K. Table Record Count & Agency Synthesis
                    if len(rows) >= 2 and len(headers) >= 2:
                        ex_id_k2 = f"ex_tab_cnt_{uuid.uuid4().hex[:8]}"
                        examples.append(TrainingExample(
                            example_id=ex_id_k2,
                            category="table_interpretation",
                            messages=[
                                ChatMessage(role="user", content=f"How many entries or rows are cataloged in {title}?"),
                                ChatMessage(role="assistant", content=f"{title} contains {len(rows)} recorded project or statistical entries across {len(headers)} columns.")
                            ],
                            provenance=self._build_provenance(doc, [page.page_number], elem.section, [elem.element_id], "table_count"),
                            metadata={
                                "document_id": doc.document_id,
                                "page": page.page_number,
                                "record_id": elem.element_id,
                                "source": doc_name,
                                "source_text": elem.text[:500],
                                "fact_type": "table_count"
                            }
                        ))

        # 3. Document-Level Synthesis (Category J: document_understanding)
        if len(doc.records) >= 5:
            # Major implementing agencies in this document
            agencies = sorted(list(set(r.implementing_agency.strip() for r in doc.records if r.implementing_agency and len(r.implementing_agency.strip()) >= 3)))
            if agencies:
                agency_sample = ", ".join(agencies[:5])
                ex_id_j = f"ex_doc_j_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_j,
                    category="document_understanding",
                    messages=[
                        ChatMessage(role="user", content=f"Which key organizations and institutions are recorded as implementing research projects in {doc_name}?"),
                        ChatMessage(role="assistant", content=f"Research projects in {doc_name} were conducted by organizations including: {agency_sample}.")
                    ],
                    provenance=self._build_provenance(doc, [1], "Executive Summary", [], "document_agencies_summary"),
                    metadata={
                        "document_id": doc.document_id,
                        "page": 1,
                        "record_id": "doc_summary",
                        "source": doc_name,
                        "source_text": f"Agencies: {agency_sample}",
                        "fact_type": "document_agencies_summary"
                    }
                ))

        # Document Purpose & Scope Synthesis (for all documents with narrative paragraphs)
        first_page_paras = [e.text.strip() for p in doc.pages[:2] for e in p.elements if e.element_type == ElementType.PARAGRAPH and len(e.text.strip()) >= 60]
        if first_page_paras:
            combined_intro = " ".join(first_page_paras[:2])
            scope_match = re.search(r'(?:provides detailed information on|advance release calendar|publication of|compiled based on)[^.]+\.', combined_intro, re.IGNORECASE)
            if scope_match:
                scope_stmt = scope_match.group(0).strip()
                ex_id_scope = f"ex_doc_scope_{uuid.uuid4().hex[:8]}"
                examples.append(TrainingExample(
                    example_id=ex_id_scope,
                    category="document_understanding",
                    messages=[
                        ChatMessage(role="user", content=f"What is the official purpose and scope described in {doc_name}?"),
                        ChatMessage(role="assistant", content=f"According to {doc_name}, {scope_stmt}")
                    ],
                    provenance=self._build_provenance(doc, [1], "Overview", [], "document_scope_summary"),
                    metadata={
                        "document_id": doc.document_id,
                        "page": 1,
                        "record_id": "doc_scope",
                        "source": doc_name,
                        "source_text": scope_stmt,
                        "fact_type": "document_scope_summary"
                    }
                ))

        # 4. Paragraph Text Extraction (Definitions, Statutory Rules & Informational QA)
        for page in doc.pages:
            page_num = page.page_number
            for elem in page.elements:
                elem_text = elem.text.strip()
                if elem.element_type == ElementType.PARAGRAPH and len(elem_text) >= 40:
                    base_meta = {
                        "document_id": doc.document_id,
                        "page": page_num,
                        "record_id": elem.element_id,
                        "source": doc_name,
                        "source_text": elem_text[:500]
                    }

                    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', elem_text) if len(s.split()) >= 6]
                    for s in sentences[:4]:
                        # A. Temporal facts
                        num_match = re.search(r'\b(in\s+(?:19|20)\d{2}|during\s+(?:19|20)\d{2}|by\s+(?:19|20)\d{2}|for\s+(?:19|20)\d{2}-\d{2})\b', s, re.IGNORECASE)
                        if num_match:
                            time_phrase = num_match.group(1)
                            ex_id_fact = f"ex_fact_{uuid.uuid4().hex[:8]}"
                            examples.append(TrainingExample(
                                example_id=ex_id_fact,
                                category="factual_qa",
                                messages=[
                                    ChatMessage(role="user", content=f"According to {doc_name}, what was reported {time_phrase}?"),
                                    ChatMessage(role="assistant", content=s)
                                ],
                                provenance=self._build_provenance(doc, [page_num], elem.section, [elem.element_id], "factual_sentence"),
                                metadata=dict(base_meta, fact_type="temporal_fact")
                            ))

                        # B. Statutory / Regulatory acts & mandates
                        act_match = re.search(r'\b([A-Z][a-zA-Z\s]{3,}Act(?:,\s*\d{4})?)\b', s)
                        if act_match:
                            act_name = act_match.group(1).strip()
                            ex_id_act = f"ex_act_{uuid.uuid4().hex[:8]}"
                            examples.append(TrainingExample(
                                example_id=ex_id_act,
                                category="factual_qa",
                                messages=[
                                    ChatMessage(role="user", content=f"Under which statutory framework or act is information collected or regulated in {doc_name}?"),
                                    ChatMessage(role="assistant", content=s)
                                ],
                                provenance=self._build_provenance(doc, [page_num], elem.section, [elem.element_id], "statutory_reference"),
                                metadata=dict(base_meta, fact_type="statutory_fact")
                            ))

                        # C. Definitional / Informational statements
                        def_match = re.search(r'\b(provides detailed information on|is compiled based on|refers to|is defined as)\b', s, re.IGNORECASE)
                        if def_match and not act_match and not num_match:
                            ex_id_def = f"ex_def_{uuid.uuid4().hex[:8]}"
                            examples.append(TrainingExample(
                                example_id=ex_id_def,
                                category="factual_qa",
                                messages=[
                                    ChatMessage(role="user", content=f"What key information or methodology is outlined in {doc_name}?"),
                                    ChatMessage(role="assistant", content=s)
                                ],
                                provenance=self._build_provenance(doc, [page_num], elem.section, [elem.element_id], "informational_definition"),
                                metadata=dict(base_meta, fact_type="definition_fact")
                            ))

        return examples
