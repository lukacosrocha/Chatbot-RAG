"""
PDF parser – extracts text page by page using pypdf.

Falls back to PyPDF2 if pypdf is unavailable.
"""

from pathlib import Path
from typing import Dict, List, Tuple

from app.logger import logger
from app.parsers.base import BaseParser
from app.utils.text_utils import clean_text


class PDFParser(BaseParser):
    """Extract text from a PDF, one segment per page."""

    def parse(self, file_path: Path) -> List[Tuple[str, Dict]]:
        segments: List[Tuple[str, Dict]] = []

        try:
            from pypdf import PdfReader
        except ImportError:
            from PyPDF2 import PdfReader  # type: ignore[no-redef]

        try:
            reader = PdfReader(str(file_path))
            for page_idx, page in enumerate(reader.pages, start=1):
                raw = page.extract_text() or ""
                text = clean_text(raw)
                if text:
                    segments.append((text, {"page_number": page_idx}))

            logger.info(f"PDF  parsed: {file_path.name} → {len(segments)} page(s)")
        except Exception as exc:
            logger.error(f"PDF  failed: {file_path.name} – {exc}")

        return segments
