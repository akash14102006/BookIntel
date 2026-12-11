import os
import re
import csv
import io
import logging
from typing import Dict, Any, List, Optional, Tuple, Union
from .canonical_schema import (
    CanonicalDocument,
    CanonicalRecord,
    Page,
    Element,
    ElementType,
    TableStructure,
    PageClassification
)

logger = logging.getLogger(__name__)


def detect_file_type(filepath: str) -> str:
    """
    Automatically detects the file type ('pdf', 'xlsx', 'xls', 'csv').
    Combines magic byte inspection with filename extension fallbacks.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()

    try:
        with open(filepath, 'rb') as f:
            header = f.read(8)
    except Exception:
        header = b""

    # Magic byte inspection
    if header.startswith(b'%PDF'):
        return "pdf"
    if header.startswith(b'PK\x03\x04'):
        # Zip container - check if it looks like XLSX or has .xlsx extension
        return "xlsx"
    if header.startswith(b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'):
        # OLE2 Compound Document (legacy Excel .xls)
        return "xls"

    # Fallback to extension
    if ext in ['.pdf']:
        return "pdf"
    if ext in ['.xlsx', '.xlsm']:
        return "xlsx"
    if ext in ['.xls']:
        return "xls"
    if ext in ['.csv', '.tsv', '.txt']:
        return "csv"

    # Final fallback for text/csv
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            first_lines = [f.readline() for _ in range(5)]
        sample = "".join(first_lines)
        if any(delimiter in sample for delimiter in [',', ';', '\t', '|']):
            return "csv"
    except Exception:
        pass

    # Default to extension or raise
    if ext:
        return ext.lstrip('.')
    return "csv"


class SpreadsheetProcessor:
    """
    Native Spreadsheet Extraction and CanonicalRecord Conversion.
    Handles XLSX, XLS, and CSV natively without any intermediate PDF conversion.
    Retains sheet names, 1-indexed row numbers, and maps data into CanonicalRecords.
    """

    COLUMN_PATTERNS = {
        "serial_number": ["sl", "no", "serial", "s.n", "s_no", "id", "item", "sr_no", "sr.no"],
        "title": ["title", "project", "project_name", "name", "desc", "description", "subject", "topic", "work"],
        "implementing_agency": ["agency", "implementing_agency", "org", "organization", "institute", "institution", "dept", "department", "company", "vendor", "contractor"],
        "project_code": ["code", "project_code", "ref", "reference", "sanction", "proj_id", "project_id"],
        "approved_outlay": ["outlay", "approved_outlay", "cost", "approved_cost", "budget", "amount", "fund", "allocation", "inr", "rs", "lakh", "price", "total"],
        "month_start": ["start", "start_month", "month_start", "commence", "commencement", "from", "start_date", "begin"],
        "month_complete": ["complete", "month_complete", "completion", "completion_month", "end", "end_date", "finish", "target", "to"]
    }

    def __init__(self):
        pass

    def extract_workbook(self, filepath: str, file_type: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        Extracts all sheets from a workbook (or single sheet for CSV).
        Returns a dictionary keyed by sheet_name:
        {
            "Sheet1": {
                "headers": ["Col1", "Col2", ...],
                "rows": [
                    {"row_number": 2, "values": ["Val1", "Val2", ...], "raw_dict": {...}},
                    ...
                ]
            }
        }
        """
        if not file_type:
            file_type = detect_file_type(filepath)

        if file_type == "xlsx":
            return self._extract_xlsx(filepath)
        elif file_type == "xls":
            return self._extract_xls(filepath)
        elif file_type == "csv":
            return self._extract_csv(filepath)
        else:
            raise ValueError(f"Unsupported spreadsheet file type: {file_type}")

    def _extract_xlsx(self, filepath: str) -> Dict[str, Dict[str, Any]]:
        """Extracts sheets from .xlsx using openpyxl natively."""
        import openpyxl

        wb = openpyxl.load_workbook(filepath, data_only=True, read_only=True)
        workbook_data: Dict[str, Dict[str, Any]] = {}

        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                headers: List[str] = []
                data_rows: List[Dict[str, Any]] = []

                for r_idx, row_cells in enumerate(ws.iter_rows(values_only=True), start=1):
                    # Convert None to empty strings, format values
                    row_vals = [str(c).strip() if c is not None else "" for c in row_cells]

                    # Skip entirely empty rows
                    if not any(row_vals):
                        continue

                    if not headers:
                        # First non-empty row is headers
                        headers = [h if h else f"Col_{i+1}" for i, h in enumerate(row_vals)]
                    else:
                        # Normalize length
                        if len(row_vals) < len(headers):
                            row_vals.extend([""] * (len(headers) - len(row_vals)))
                        elif len(row_vals) > len(headers):
                            row_vals = row_vals[:len(headers)]

                        raw_dict = {headers[i]: row_vals[i] for i in range(len(headers))}
                        data_rows.append({
                            "row_number": r_idx,
                            "values": row_vals,
                            "raw_dict": raw_dict
                        })

                if not headers:
                    headers = ["Col_1"]

                workbook_data[sheet_name] = {
                    "headers": headers,
                    "rows": data_rows
                }
        finally:
            wb.close()

        return workbook_data

    def _extract_xls(self, filepath: str) -> Dict[str, Dict[str, Any]]:
        """Extracts sheets from .xls using xlrd natively."""
        try:
            import xlrd
        except ImportError:
            raise ImportError("xlrd is required for reading legacy .xls files. Please install xlrd.")

        wb = xlrd.open_workbook(filepath)
        workbook_data: Dict[str, Dict[str, Any]] = {}

        for sheet_idx in range(wb.nsheets):
            sheet = wb.sheet_by_index(sheet_idx)
            sheet_name = sheet.name
            headers: List[str] = []
            data_rows: List[Dict[str, Any]] = []

            for r_idx in range(sheet.nrows):
                row_vals = [str(sheet.cell_value(r_idx, c_idx)).strip() for c_idx in range(sheet.ncols)]
                # Clean up .0 from float conversion of integers
                clean_vals = []
                for v in row_vals:
                    if v.endswith('.0') and re.match(r'^-?\d+\.0$', v):
                        clean_vals.append(v[:-2])
                    else:
                        clean_vals.append(v)

                if not any(clean_vals):
                    continue

                if not headers:
                    headers = [h if h else f"Col_{i+1}" for i, h in enumerate(clean_vals)]
                else:
                    if len(clean_vals) < len(headers):
                        clean_vals.extend([""] * (len(headers) - len(clean_vals)))
                    elif len(clean_vals) > len(headers):
                        clean_vals = clean_vals[:len(headers)]

                    raw_dict = {headers[i]: clean_vals[i] for i in range(len(headers))}
                    data_rows.append({
                        "row_number": r_idx + 1,  # 1-indexed
                        "values": clean_vals,
                        "raw_dict": raw_dict
                    })

            if not headers:
                headers = ["Col_1"]

            workbook_data[sheet_name] = {
                "headers": headers,
                "rows": data_rows
            }

        return workbook_data

    def _extract_csv(self, filepath: str) -> Dict[str, Dict[str, Any]]:
        """Extracts rows from CSV with encoding and delimiter sniffing."""
        sheet_name = os.path.splitext(os.path.basename(filepath))[0] or "Sheet1"

        # Detect encoding
        content: str = ""
        for enc in ['utf-8-sig', 'utf-8', 'latin-1', 'cp1252']:
            try:
                with open(filepath, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, Exception):
                continue

        if not content:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

        # Sniff delimiter
        delimiter = ','
        try:
            sample = content[:4096]
            dialect = csv.Sniffer().sniff(sample, delimiters=[',', ';', '\t', '|'])
            delimiter = dialect.delimiter
        except Exception:
            delimiter = ','

        reader = csv.reader(io.StringIO(content), delimiter=delimiter)
        headers: List[str] = []
        data_rows: List[Dict[str, Any]] = []

        for r_idx, row in enumerate(reader, start=1):
            clean_vals = [c.strip() for c in row]
            if not any(clean_vals):
                continue

            if not headers:
                headers = [h if h else f"Col_{i+1}" for i, h in enumerate(clean_vals)]
            else:
                if len(clean_vals) < len(headers):
                    clean_vals.extend([""] * (len(headers) - len(clean_vals)))
                elif len(clean_vals) > len(headers):
                    clean_vals = clean_vals[:len(headers)]

                raw_dict = {headers[i]: clean_vals[i] for i in range(len(headers))}
                data_rows.append({
                    "row_number": r_idx,
                    "values": clean_vals,
                    "raw_dict": raw_dict
                })

        if not headers:
            headers = ["Col_1"]

        return {
            sheet_name: {
                "headers": headers,
                "rows": data_rows
            }
        }

    def _find_column_indices(self, headers: List[str]) -> Dict[str, Optional[int]]:
        """Maps standard canonical fields to column indices based on header names."""
        headers_lower = [h.lower().strip() for h in headers]
        col_indices: Dict[str, Optional[int]] = {}

        for field, patterns in self.COLUMN_PATTERNS.items():
            matched_idx: Optional[int] = None
            for p in patterns:
                for idx, h in enumerate(headers_lower):
                    # Match exact or word boundary / contains
                    if p == h or p in h.replace(' ', '_').split('_') or p in h:
                        matched_idx = idx
                        break
                if matched_idx is not None:
                    break
            col_indices[field] = matched_idx

        # Positional fallbacks if some primary columns were not identified
        used_indices = {idx for idx in col_indices.values() if idx is not None}

        if col_indices["serial_number"] is None:
            col_indices["serial_number"] = 0
            used_indices.add(0)

        if col_indices["title"] is None:
            # First unused non-serial column
            for idx in range(len(headers)):
                if idx not in used_indices:
                    col_indices["title"] = idx
                    used_indices.add(idx)
                    break
            if col_indices["title"] is None:
                col_indices["title"] = 1 if len(headers) > 1 else 0

        return col_indices

    def process_spreadsheet_to_canonical(
        self,
        filepath: str,
        doc_id: str,
        doc_hash: str,
        dataset_job_id: Optional[str] = None
    ) -> Tuple[CanonicalDocument, List[CanonicalRecord]]:
        """
        Parses spreadsheet natively, builds CanonicalDocument and CanonicalRecords,
        preserving sheet names, 1-indexed row numbers, and required provenance metadata.
        """
        filename = os.path.basename(filepath)
        file_type = detect_file_type(filepath)
        workbook_data = self.extract_workbook(filepath, file_type=file_type)

        all_records: List[CanonicalRecord] = []
        doc_pages: List[Page] = []
        sheet_names = list(workbook_data.keys())
        total_sheets = len(sheet_names)

        for sheet_idx, sheet_name in enumerate(sheet_names, start=1):
            sheet_info = workbook_data[sheet_name]
            headers = sheet_info["headers"]
            rows_data = sheet_info["rows"]

            col_map = self._find_column_indices(headers)

            sheet_rows_values: List[List[str]] = []
            sheet_slug = re.sub(r'[^a-zA-Z0-9_]', '_', sheet_name).strip('_') or f"sheet_{sheet_idx}"

            for row_item in rows_data:
                row_num = row_item["row_number"]
                vals = row_item["values"]
                raw_dict = row_item["raw_dict"]
                sheet_rows_values.append(vals)

                sl_col = col_map["serial_number"]
                title_col = col_map["title"]
                agency_col = col_map["implementing_agency"]
                code_col = col_map["project_code"]
                outlay_col = col_map["approved_outlay"]
                start_col = col_map["month_start"]
                complete_col = col_map["month_complete"]

                sl_val = vals[sl_col].strip() if sl_col is not None and sl_col < len(vals) else str(row_num - 1)
                try:
                    num_match = re.search(r'\d+', sl_val)
                    serial_num: Union[int, str] = int(num_match.group(0)) if num_match else sl_val
                except Exception:
                    serial_num = sl_val

                title_val = vals[title_col].strip() if title_col is not None and title_col < len(vals) else ""
                if not title_val:
                    # Fallback to first non-empty value
                    for v in vals:
                        if v.strip():
                            title_val = v.strip()
                            break

                agency_val = vals[agency_col].strip() if agency_col is not None and agency_col < len(vals) else None
                code_val = vals[code_col].strip() if code_col is not None and code_col < len(vals) else None
                outlay_val = vals[outlay_col].strip() if outlay_col is not None and outlay_col < len(vals) else None
                start_val = vals[start_col].strip() if start_col is not None and start_col < len(vals) else None
                complete_val = vals[complete_col].strip() if complete_col is not None and complete_col < len(vals) else None

                # Build faithful source_text capturing all cell values
                cell_chunks = [f"{h}: {v}" for h, v in zip(headers, vals) if v]
                source_text = f"Sheet: {sheet_name} | Row {row_num}: " + " | ".join(cell_chunks)

                rec_id = f"{doc_id}_{sheet_slug}_r{row_num}"

                record = CanonicalRecord(
                    source_document_id=doc_id,
                    page_number=sheet_idx,  # Maps sheet to page index
                    record_id=rec_id,
                    serial_number=serial_num,
                    title=title_val,
                    implementing_agency=agency_val,
                    project_code=code_val,
                    approved_outlay=outlay_val,
                    month_start=start_val,
                    month_complete=complete_val,
                    source_text=source_text,
                    confidence=1.0,
                    metadata={
                        "dataset_id": dataset_job_id,
                        "document_id": doc_id,
                        "filename": filename,
                        "sheet_name": sheet_name,
                        "row_number": row_num,
                        "source_text": source_text,
                        "sheet_index": sheet_idx,
                        "raw_row": raw_dict,
                        "headers": headers
                    }
                )
                all_records.append(record)

            # Build markdown representation for the sheet
            md_lines = [f"### Sheet: {sheet_name}\n"]
            if headers:
                md_lines.append("| " + " | ".join(headers) + " |")
                md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                for r in sheet_rows_values[:50]:  # Cap markdown grid for performance
                    md_lines.append("| " + " | ".join(r) + " |")
            sheet_md = "\n".join(md_lines)

            # Build TableStructure for page
            table_struct = TableStructure(
                table_id=f"tbl_{sheet_slug}",
                title=f"Sheet: {sheet_name}",
                page_number=sheet_idx,
                headers=headers,
                rows=sheet_rows_values,
                markdown=sheet_md
            )

            # Build Page Elements
            page_elements = [
                Element(
                    element_id=f"el_sheet_hdr_{sheet_idx}",
                    element_type=ElementType.HEADING,
                    text=f"Sheet: {sheet_name}",
                    page_number=sheet_idx
                ),
                Element(
                    element_id=f"el_sheet_tbl_{sheet_idx}",
                    element_type=ElementType.TABLE,
                    text=sheet_md,
                    page_number=sheet_idx,
                    table_data=table_struct
                )
            ]

            doc_pages.append(Page(
                page_number=sheet_idx,
                width=1000.0,
                height=1400.0,
                classification=PageClassification.TEXT_NATIVE,
                elements=page_elements
            ))

        canonical_doc = CanonicalDocument(
            document_id=doc_id,
            source_filename=filename,
            source_hash=doc_hash,
            total_pages=max(1, total_sheets),
            pages=doc_pages,
            records=all_records,
            extraction={
                "native_text": True,
                "ocr_used": False,
                "spreadsheet": True,
                "file_type": file_type,
                "sheet_count": total_sheets,
                "canonical_records_count": len(all_records)
            },
            metadata={
                "dataset_job_id": dataset_job_id,
                "file_type": file_type,
                "sheets": sheet_names
            }
        )

        return canonical_doc, all_records
