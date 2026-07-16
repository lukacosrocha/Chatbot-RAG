"""
Excel parser – XLSX / XLSM via openpyxl.

Improvements over basic parsing:
  • Detects header rows and uses them as column labels
  • Emits key-value pairs per row (header: value) for better chunk quality
  • Handles merged cells gracefully
  • Skips fully empty rows and sheets
  • Preserves sheet name in metadata for section-level tracking
  • Falls back to pipe-delimited format for sheets without detectable headers
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.logger import logger
from app.parsers.base import BaseParser
from app.utils.text_utils import clean_text


class ExcelParser(BaseParser):
    """Extract text from an Excel workbook with structured row formatting."""

    def parse(self, file_path: Path) -> List[Tuple[str, Dict]]:
        from openpyxl import load_workbook

        segments: List[Tuple[str, Dict]] = []

        try:
            wb = load_workbook(str(file_path), data_only=True, read_only=True)
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]

                all_rows: List[List[str]] = []
                for row in ws.iter_rows(values_only=True):
                    cells = [str(c).strip() if c is not None else "" for c in row]
                    all_rows.append(cells)

                if not all_rows:
                    continue

                # Detect header row: first row where most cells are non-empty text
                headers = self._detect_headers(all_rows)
                data_start = 1 if headers else 0

                lines: List[str] = []

                if headers:
                    # Emit each data row as key: value pairs
                    for row_idx, cells in enumerate(all_rows[data_start:], start=data_start + 1):
                        if self._is_empty_row(cells):
                            continue
                        pairs: List[str] = []
                        for col_idx, val in enumerate(cells):
                            if not val:
                                continue
                            col_label = headers[col_idx] if col_idx < len(headers) else f"Col{col_idx+1}"
                            if col_label:
                                pairs.append(f"{col_label}: {val}")
                            else:
                                pairs.append(val)
                        if pairs:
                            lines.append(f"[Row {row_idx}] " + " | ".join(pairs))
                else:
                    # Fallback: pipe-delimited format
                    for cells in all_rows:
                        row_text = " | ".join(c for c in cells if c).strip()
                        if row_text:
                            lines.append(row_text)

                text = clean_text("\n".join(lines))
                if text:
                    segments.append((text, {"sheet_name": sheet_name}))

            wb.close()
            logger.info(f"XLSX parsed: {file_path.name} → {len(segments)} sheet(s)")
        except Exception as exc:
            logger.error(f"XLSX failed: {file_path.name} – {exc}")

        return segments

    @staticmethod
    def _detect_headers(rows: List[List[str]]) -> Optional[List[str]]:
        """Return the first row as headers if it looks like a header row."""
        if not rows:
            return None

        first = rows[0]
        non_empty = sum(1 for c in first if c)

        # A header row: majority non-empty AND mostly non-numeric
        if non_empty < 2:
            return None

        numeric_count = sum(1 for c in first if c and _is_numeric(c))
        if numeric_count > non_empty * 0.5:
            return None  # looks like data, not headers

        return first

    @staticmethod
    def _is_empty_row(cells: List[str]) -> bool:
        return all(not c for c in cells)


def _is_numeric(val: str) -> bool:
    """Check if a string is purely numeric (int or float)."""
    try:
        float(val.replace(",", "."))
        return True
    except ValueError:
        return False
