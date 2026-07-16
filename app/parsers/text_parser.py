"""
Plain-text / CSV parser – reads TXT and CSV as plain text.
"""

from pathlib import Path
from typing import Dict, List, Tuple

from app.logger import logger
from app.parsers.base import BaseParser
from app.utils.text_utils import clean_text


class TextParser(BaseParser):
    """Read an entire text/CSV file as a single segment."""

    def parse(self, file_path: Path) -> List[Tuple[str, Dict]]:
        segments: List[Tuple[str, Dict]] = []

        try:
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            text = clean_text(raw)
            if text:
                segments.append((text, {}))
            logger.info(f"TXT  parsed: {file_path.name} → {len(text)} chars")
        except Exception as exc:
            logger.error(f"TXT  failed: {file_path.name} – {exc}")

        return segments
