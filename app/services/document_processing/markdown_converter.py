from typing import Dict, Any, List

class MarkdownConverter:
    """Converts structured page objects and table data into RAG-optimized Markdown."""

    @staticmethod
    def format_table_to_markdown(table_data: List[List[str]], title: str = "") -> str:
        """Converts a 2D matrix of strings into a Markdown table."""
        if not table_data:
            return ""

        lines = []
        if title:
            lines.append(f"### {title.strip()}\n")

        # Normalize matrix rows
        max_cols = max(len(row) for row in table_data) if table_data else 0
        if max_cols == 0:
            return ""

        padded_table = []
        for row in table_data:
            padded_row = [str(cell).replace("\n", " ").replace("|", "\\|").strip() for cell in row]
            while len(padded_row) < max_cols:
                padded_row.append("")
            padded_table.append(padded_row)

        header_row = padded_table[0]
        separator_row = ["---"] * max_cols

        lines.append("| " + " | ".join(header_row) + " |")
        lines.append("| " + " | ".join(separator_row) + " |")

        for body_row in padded_table[1:]:
            lines.append("| " + " | ".join(body_row) + " |")

        return "\n".join(lines)

    @classmethod
    def convert_structured_doc_to_markdown(cls, structured_doc: Dict[str, Any]) -> str:
        """Converts structured document dict into full Markdown string with page markers."""
        doc_title = structured_doc.get("source_file") or "Document"
        output_lines = [f"# {doc_title}\n"]

        pages = structured_doc.get("pages", [])
        for page in pages:
            page_num = page.get("page_number", 1)
            output_lines.append(f"\n[Page {page_num}]\n")

            elements = page.get("elements", [])
            for elem in elements:
                elem_type = elem.get("type", "paragraph").lower()
                text = (elem.get("text") or "").strip()

                if elem_type in ["heading", "header", "title"]:
                    level = elem.get("level", 2)
                    prefix = "#" * max(1, min(level, 6))
                    output_lines.append(f"\n{prefix} {text}\n")
                elif elem_type == "table":
                    table_data = elem.get("table_data", [])
                    table_title = elem.get("table_title") or text or "Table"
                    md_table = cls.format_table_to_markdown(table_data, title=table_title)
                    if md_table:
                        output_lines.append(f"\n{md_table}\n")
                    elif text:
                        output_lines.append(f"\n```table\n{text}\n```\n")
                elif elem_type in ["list", "bullet"]:
                    output_lines.append(f"- {text}")
                else:
                    if text:
                        output_lines.append(f"{text}\n")

        return "\n".join(output_lines)
