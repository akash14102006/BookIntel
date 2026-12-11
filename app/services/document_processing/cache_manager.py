import os
import hashlib
import json
from typing import Optional, Dict, Any

class CacheManager:
    """Manages SHA-256 hash-based idempotent caching for processed OCR artifacts."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def compute_file_hash(self, file_path: str) -> str:
        """Computes SHA-256 hash of a file."""
        hasher = hashlib.sha256()
        with open(file_path, 'rb') as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def get_document_cache_dir(self, file_hash: str) -> str:
        doc_dir = os.path.join(self.cache_dir, file_hash)
        os.makedirs(doc_dir, exist_ok=True)
        return doc_dir

    def is_cached(self, file_hash: str) -> bool:
        doc_dir = os.path.join(self.cache_dir, file_hash)
        json_file = os.path.join(doc_dir, "document.json")
        md_file = os.path.join(doc_dir, "document.md")
        return os.path.exists(json_file) and os.path.exists(md_file)

    def get_cached_result(self, file_hash: str) -> Optional[Dict[str, Any]]:
        doc_dir = os.path.join(self.cache_dir, file_hash)
        json_file = os.path.join(doc_dir, "document.json")
        md_file = os.path.join(doc_dir, "document.md")
        report_file = os.path.join(doc_dir, "processing_report.json")

        if not (os.path.exists(json_file) and os.path.exists(md_file)):
            return None

        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                structured_doc = json.load(f)
            with open(md_file, 'r', encoding='utf-8') as f:
                markdown_text = f.read()

            report = {}
            if os.path.exists(report_file):
                with open(report_file, 'r', encoding='utf-8') as f:
                    report = json.load(f)

            return {
                "structured_doc": structured_doc,
                "markdown": markdown_text,
                "report": report,
                "cached": True
            }
        except Exception:
            return None

    def save_cache(
        self,
        file_hash: str,
        structured_doc: Dict[str, Any],
        markdown_text: str,
        report: Dict[str, Any]
    ) -> str:
        doc_dir = self.get_document_cache_dir(file_hash)

        json_path = os.path.join(doc_dir, "document.json")
        md_path = os.path.join(doc_dir, "document.md")
        report_path = os.path.join(doc_dir, "processing_report.json")

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(structured_doc, f, indent=2, ensure_ascii=False)

        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(markdown_text)

        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        return doc_dir
