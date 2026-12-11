import os
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class PaddleOCRStructureProcessor:
    """Processes PDFs using PaddleOCR + PP-StructureV3 for layout, text & table extraction."""

    def __init__(self, lang: str = "en", device: str = "cpu"):
        self.lang = lang
        self.device = device
        self._table_engine = None
        self._ocr_engine = None

    def _init_engines(self):
        """Lazy loader for PaddleOCR and PPStructure engines."""
        if self._table_engine is not None and self._ocr_engine is not None:
            return True

        try:
            from paddleocr import PPStructure, PaddleOCR

            use_gpu = self.device.lower() in ["gpu", "cuda"]
            self._table_engine = PPStructure(
                show_log=False,
                image_orientation=False,
                lang=self.lang,
                use_gpu=use_gpu
            )
            self._ocr_engine = PaddleOCR(
                use_angle_cls=True,
                lang=self.lang,
                show_log=False,
                use_gpu=use_gpu
            )
            return True
        except Exception as e:
            logger.warning(f"PaddleOCR / PPStructure engine initialization fallback: {e}")
            return False

    def render_pdf_to_images(self, pdf_path: str) -> List[Any]:
        """Renders PDF pages to PIL Images using PyMuPDF (fitz) or pdf2image."""
        images = []
        # 1. Try PyMuPDF (fitz)
        try:
            import fitz
            from PIL import Image
            import io

            doc = fitz.open(pdf_path)
            for page in doc:
                pix = page.get_pixmap(dpi=150)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                images.append(img)
            if images:
                return images
        except Exception:
            pass

        # 2. Try pdf2image fallback
        try:
            from pdf2image import convert_from_path

            images = convert_from_path(pdf_path, dpi=150)
            if images:
                return images
        except Exception:
            pass

        return images

    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Runs PaddleOCR + PP-StructureV3 analysis over PDF pages."""
        source_file = os.path.basename(pdf_path)
        pages_out = []
        total_tables = 0
        total_blocks = 0
        engine_ready = self._init_engines()

        images = self.render_pdf_to_images(pdf_path)
        if not images:
            logger.warning(f"Could not render PDF pages to images for {source_file}")
            return {
                "source_file": source_file,
                "pages": [],
                "engine_used": "none",
                "tables_count": 0,
                "blocks_count": 0
            }

        import numpy as np

        for i, img in enumerate(images):
            page_num = i + 1
            elements = []

            if engine_ready and self._table_engine:
                try:
                    img_np = np.array(img.convert("RGB"))
                    result = self._table_engine(img_np)

                    for region in result:
                        region_type = region.get("type", "text").lower()
                        res = region.get("res", [])

                        if region_type == "table":
                            total_tables += 1
                            table_html = ""
                            table_data = []

                            if isinstance(res, dict):
                                table_html = res.get("html", "")
                                table_data = res.get("body", [])

                            elements.append({
                                "type": "table",
                                "text": table_html,
                                "table_data": table_data,
                                "page_number": page_num
                            })
                        else:
                            # Text / Header / Title / Figure
                            extracted_text = ""
                            if isinstance(res, list):
                                extracted_text = "\n".join([line[1][0] for line in res if line and len(line) > 1])
                            elif isinstance(res, str):
                                extracted_text = res

                            if extracted_text.strip():
                                total_blocks += 1
                                elem_kind = "heading" if region_type in ["title", "header"] else "paragraph"
                                elements.append({
                                    "type": elem_kind,
                                    "text": extracted_text.strip(),
                                    "page_number": page_num
                                })
                except Exception as page_exc:
                    logger.error(f"Error running PPStructure on page {page_num}: {page_exc}")
                    # Page-level fallback
                    elements.append({
                        "type": "paragraph",
                        "text": f"[Page {page_num} OCR processing fallback]",
                        "page_number": page_num
                    })

            pages_out.append({
                "page_number": page_num,
                "elements": elements
            })

        return {
            "source_file": source_file,
            "pages": pages_out,
            "engine_used": "paddleocr_ppstructure_v3" if engine_ready else "fallback",
            "tables_count": total_tables,
            "blocks_count": total_blocks
        }
