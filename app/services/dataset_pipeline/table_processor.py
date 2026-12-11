import os
import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from .canonical_schema import TableStructure, CanonicalRecord, Element, ElementType

logger = logging.getLogger(__name__)

class TableProcessor:
    """Processes, validates, and serializes tables into structured JSON, Markdown, and CanonicalRecords."""

    @staticmethod
    def render_markdown(headers: List[str], rows: List[List[str]], title: str = "") -> str:
        """Renders headers and rows into clean Markdown table syntax."""
        max_cols = max(len(headers), max((len(r) for r in rows), default=0))
        if max_cols == 0:
            return ""

        padded_headers = [str(h or "").replace("\n", " ").replace("|", "\\|").strip() for h in headers]
        while len(padded_headers) < max_cols:
            padded_headers.append(f"Col {len(padded_headers) + 1}")

        sep = ["---"] * max_cols
        out = []
        if title:
            out.append(f"### {title.strip()}\n")

        out.append("| " + " | ".join(padded_headers) + " |")
        out.append("| " + " | ".join(sep) + " |")

        for r in rows:
            padded_r = [str(c or "").replace("\n", " ").replace("|", "\\|").strip() for c in r]
            while len(padded_r) < max_cols:
                padded_r.append("")
            out.append("| " + " | ".join(padded_r) + " |")

        return "\n".join(out)

    @classmethod
    def extract_tables_from_pymupdf_page(
        cls,
        page: Any,
        page_number: int = 1,
        inherited_headers: Optional[List[str]] = None
    ) -> Tuple[List[TableStructure], Optional[List[str]]]:
        """Extracts tables from a PyMuPDF page using find_tables() with multi-line cell continuation and multi-page header inheritance."""
        structures: List[TableStructure] = []
        active_headers: Optional[List[str]] = inherited_headers

        try:
            tab_finder = page.find_tables()
            if not tab_finder or not tab_finder.tables:
                return [], active_headers

            for t_idx, tab in enumerate(tab_finder.tables):
                raw_rows = tab.extract()
                if not raw_rows or len(raw_rows) < 1:
                    continue

                # Check if first row is a title banner
                first_row = [str(c or "").strip() for c in raw_rows[0]]
                header_row_idx = 0
                if len(first_row) > 1 and sum(1 for c in first_row if c) <= 2 and len(raw_rows) > 2:
                    second_row = [str(c or "").strip() for c in raw_rows[1]]
                    if any(any(k in c.lower() for k in ["sl", "no", "title", "code", "date", "name"]) for c in second_row):
                        header_row_idx = 1

                cand_header = [str(c or "").strip() for c in raw_rows[header_row_idx]]

                # Continuation table detection: if cand_header[0] starts with a digit, it's a data row!
                is_data_row = bool(cand_header and re.match(r'^\d+$', cand_header[0]))
                has_header_words = any(any(k in c.lower() for k in ["sl", "no", "title", "code", "date", "name", "outlay"]) for c in cand_header)

                if is_data_row or (not has_header_words and inherited_headers and len(inherited_headers) == len(cand_header)):
                    headers = inherited_headers if inherited_headers and len(inherited_headers) == len(cand_header) else [f"Col_{i+1}" for i in range(len(cand_header))]
                    body_raw = raw_rows
                else:
                    headers = [str(c or f"Col_{i+1}").strip().replace("\n", " ") for i, c in enumerate(raw_rows[header_row_idx])]
                    active_headers = headers
                    body_raw = raw_rows[header_row_idx + 1:]

                merged_rows: List[List[str]] = []
                for r in body_raw:
                    if not r or not any(r):
                        continue
                    clean_row = [str(c or "").strip().replace("\n", " ") for c in r]
                    first_cell = clean_row[0] if clean_row else ""

                    # Continuation check: if first cell is empty, and previous row exists
                    if (not first_cell or first_cell == "None") and merged_rows:
                        prev = merged_rows[-1]
                        for c_idx in range(len(clean_row)):
                            cell_val = clean_row[c_idx]
                            if cell_val and cell_val != "None":
                                if c_idx < len(prev):
                                    prev[c_idx] = (prev[c_idx] + " ; " + cell_val).strip(" ;")
                                else:
                                    prev.append(cell_val)
                    else:
                        merged_rows.append(clean_row)

                if merged_rows:
                    table_id = f"tab_p{page_number}_{t_idx + 1}"
                    md = cls.render_markdown(headers, merged_rows, title=f"Table on Page {page_number}")
                    structures.append(TableStructure(
                        table_id=table_id,
                        title=f"Table on Page {page_number}",
                        page_number=page_number,
                        headers=headers,
                        rows=merged_rows,
                        markdown=md
                    ))
        except Exception as e:
            logger.warning(f"Error in PyMuPDF table extraction on page {page_number}: {e}")

        return structures, active_headers

    @classmethod
    def reconstruct_rows_from_text(
        cls,
        raw_text: str,
        page_number: int = 1,
        doc_id: str = "doc"
    ) -> Tuple[Optional[TableStructure], List[CanonicalRecord]]:
        """Fallback reconstruction: builds structured rows and CanonicalRecords from plain text / OCR coordinates."""
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        if not lines:
            return None, []

        records: List[CanonicalRecord] = []
        raw_projects: List[Dict[str, Any]] = []
        current: Optional[Dict[str, Any]] = None

        # Detect records starting with serial numbers (e.g. '1', '2', ..., '88')
        for line in lines:
            # Check if standalone serial number
            if re.match(r'^\d{1,3}$', line) and 1 <= int(line) <= 500:
                if current and current.get("lines"):
                    raw_projects.append(current)
                current = {"sl_no": int(line), "lines": []}
            elif current is not None:
                current["lines"].append(line)

        if current and current.get("lines"):
            raw_projects.append(current)

        if not raw_projects:
            return None, []

        date_pattern = re.compile(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s*(?:19|20)\d{2}\b|\b(?:19|20)\d{2}\b', re.IGNORECASE)
        code_pattern = re.compile(r'\b[A-Z0-9]+/[A-Z0-9/_\-\.]+\b')
        num_pattern = re.compile(r'\b\d+(?:\.\d+)?(?:\s*(?:lakh|crore))?\b', re.IGNORECASE)

        table_rows: List[List[str]] = []
        headers = ["Sl.No.", "Title of the Project", "Implementing", "Project Code", "Approved Outlay", "Month Start", "Month Complete"]

        for proj in raw_projects:
            sl_no = proj["sl_no"]
            proj_lines = proj["lines"]
            source_snippet = f"{sl_no}\n" + "\n".join(proj_lines)

            # Extract fields algorithmically
            dates = [ln for ln in proj_lines if date_pattern.search(ln)]
            codes = [ln for ln in proj_lines if code_pattern.search(ln) and any(k in ln for k in ["/", "CIL", "RD", "R&D"])]
            
            month_start = dates[0] if len(dates) >= 1 else None
            month_complete = dates[1] if len(dates) >= 2 else (dates[0] if len(dates) == 1 else None)
            project_code = codes[0] if codes else None

            # Outlay detection
            outlay = None
            for ln in proj_lines:
                if ln not in dates and ln != project_code:
                    if re.search(r'\b\d+\.\d+\b', ln) or "lakh" in ln.lower() or "cr" in ln.lower():
                        outlay = ln
                        break

            # Remaining lines belong to title and implementing agency
            content_lines = [ln for ln in proj_lines if ln not in dates and ln != project_code and ln != outlay]
            if len(content_lines) == 1:
                title = content_lines[0]
                agency = None
            elif len(content_lines) >= 2:
                # Typically title is first (or first few), agency is last before project code
                agency = content_lines[-1]
                title = " ".join(content_lines[:-1])
            else:
                title = f"Project {sl_no}"
                agency = None

            rec = CanonicalRecord(
                source_document_id=doc_id,
                page_number=page_number,
                record_id=f"rec_p{page_number}_{sl_no}",
                serial_number=sl_no,
                title=title,
                implementing_agency=agency,
                project_code=project_code,
                approved_outlay=outlay,
                month_start=month_start,
                month_complete=month_complete,
                source_text=source_snippet,
                confidence=0.90 if project_code or dates else 0.70
            )
            records.append(rec)
            table_rows.append([
                str(sl_no),
                title or "",
                agency or "",
                project_code or "",
                outlay or "",
                month_start or "",
                month_complete or ""
            ])

        if table_rows:
            table_id = f"tab_p{page_number}_reconstructed"
            md = cls.render_markdown(headers, table_rows, title=f"Reconstructed Project Table (Page {page_number})")
            struct = TableStructure(
                table_id=table_id,
                title=f"Reconstructed Project Table (Page {page_number})",
                page_number=page_number,
                headers=headers,
                rows=table_rows,
                markdown=md
            )
            return struct, records

        return None, records

    @classmethod
    def table_to_canonical_records(
        cls,
        table: TableStructure,
        doc_id: str = "doc"
    ) -> List[CanonicalRecord]:
        """Maps any TableStructure rows into CanonicalRecords based on detected or positional columns."""
        records: List[CanonicalRecord] = []
        headers_lower = [h.lower().strip() for h in table.headers]

        def find_col_idx(patterns: List[str]) -> Optional[int]:
            for p in patterns:
                for idx, h in enumerate(headers_lower):
                    if p in h:
                        return idx
            return None

        sl_col = find_col_idx(["sl", "no", "serial", "s.n", "item"])
        title_col = find_col_idx(["title", "project", "name", "desc", "subject", "publication", "concept", "indicator", "parameter"])
        agency_col = find_col_idx(["implement", "agency", "org", "institute", "dept"])
        code_col = find_col_idx(["code", "ref", "id", "link", "url"])
        outlay_col = find_col_idx(["outlay", "cost", "approved", "budget", "amount", "rs"])
        start_col = find_col_idx(["start", "from", "commence", "begin", "period"])
        complete_col = find_col_idx(["complete", "end", "to", "finish", "schedule", "release"])

        is_generic_headers = len(headers_lower) > 0 and all(re.match(r'^col_\d+$', h, re.IGNORECASE) for h in headers_lower)

        # Fallback to positional mapping only if generic headers like Col_1..Col_7
        if is_generic_headers:
            if sl_col is None:
                sl_col = 0
            if title_col is None or title_col == sl_col:
                title_col = 1
            if agency_col is None:
                agency_col = 2
            if code_col is None:
                code_col = 3
            if outlay_col is None:
                outlay_col = 4
            if start_col is None:
                start_col = 5
            if complete_col is None:
                complete_col = 6
        else:
            if title_col is None:
                title_col = 0 if sl_col != 0 else (1 if len(headers_lower) > 1 else 0)

        for r_idx, row in enumerate(table.rows):
            if not row or not any(row):
                continue

            sl_val = row[sl_col].strip() if sl_col is not None and sl_col < len(row) else None
            if not sl_val and len(row) > 0 and re.match(r'^\d+$', str(row[0]).strip()):
                sl_val = str(row[0]).strip()

            try:
                serial_num = int(re.sub(r'\D', '', sl_val)) if sl_val and re.search(r'\d', sl_val) else (r_idx + 1)
            except Exception:
                serial_num = r_idx + 1

            title_val = row[title_col].strip() if title_col is not None and title_col < len(row) else (row[1] if len(row) > 1 else row[0])
            agency_val = row[agency_col].strip() if agency_col is not None and agency_col < len(row) else None
            code_val = row[code_col].strip() if code_col is not None and code_col < len(row) else None
            outlay_val = row[outlay_col].strip() if outlay_col is not None and outlay_col < len(row) else None
            start_val = row[start_col].strip() if start_col is not None and start_col < len(row) else None
            complete_val = row[complete_col].strip() if complete_col is not None and complete_col < len(row) else None

            row_text = " | ".join(str(c or "") for c in row)
            rec_id = f"rec_p{table.page_number}_{serial_num}"

            records.append(CanonicalRecord(
                source_document_id=doc_id,
                page_number=table.page_number,
                record_id=rec_id,
                serial_number=serial_num,
                title=title_val or f"Record {serial_num}",
                implementing_agency=agency_val if agency_val else None,
                project_code=code_val if code_val else None,
                approved_outlay=outlay_val if outlay_val else None,
                month_start=start_val if start_val else None,
                month_complete=complete_val if complete_val else None,
                source_text=row_text,
                confidence=0.95 if code_val or outlay_val else 0.85,
                metadata={
                    "headers": table.headers,
                    "row_values": row
                }
            ))

        return records

    @staticmethod
    def parse_table_matrix_from_text(raw_text: str, page_number: int = 1, title: str = "") -> Optional[TableStructure]:
        """Attempts to parse table headers and rows from text/markdown/pipe syntax."""
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        if not lines:
            return None

        # Check for pipe-delimited Markdown table
        if any("|" in ln for ln in lines):
            rows = []
            for ln in lines:
                if re.match(r'^\s*\|?\s*:?-+:?\s*(\|?\s*:?-+:?\s*)+\|?\s*$', ln):
                    continue  # Skip separator line like |---|---|
                parts = [c.strip() for c in ln.strip("|").split("|")]
                if parts and any(parts):
                    rows.append(parts)

            if len(rows) >= 2:
                headers = rows[0]
                body_rows = rows[1:]
                md = TableProcessor.render_markdown(headers, body_rows, title=title)
                return TableStructure(
                    table_id=f"tab_p{page_number}_{abs(hash(raw_text)) % 10000}",
                    title=title,
                    page_number=page_number,
                    headers=headers,
                    rows=body_rows,
                    markdown=md
                )

        return None

    @classmethod
    def save_table_artifacts(cls, table: TableStructure, output_dir: str) -> Dict[str, str]:
        """Saves table to table_<id>.json and table_<id>.md in output_dir/tables/."""
        tables_dir = os.path.join(output_dir, "tables")
        os.makedirs(tables_dir, exist_ok=True)

        json_path = os.path.join(tables_dir, f"{table.table_id}.json")
        md_path = os.path.join(tables_dir, f"{table.table_id}.md")

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(table.model_dump(), f, indent=2, ensure_ascii=False)

        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(table.markdown or cls.render_markdown(table.headers, table.rows, table.title))

        return {"json": json_path, "md": md_path}

