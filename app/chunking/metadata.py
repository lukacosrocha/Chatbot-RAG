"""
Document metadata model and source classification.

Every chunk carries an immutable ChunkMetadata that records:
  • origin file, page / sheet
  • normative authority level (NORM vs SUPP)
This metadata is stored alongside the embedding in ChromaDB
and used at retrieval time for source-aware ranking and governance.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

from app.config import (
    NORM_ATTACHMENT_PREFIX,
    NORM_MAIN_PREFIX,
    SUPP_BOOKLET_PREFIX,
)


# ── Enums ────────────────────────────────────────────────────────────


class SourceGroup(str, Enum):
    """Top-level authority classification."""
    NORM = "NORM"   # normative authority (CDQ 0301 + attachments)
    SUPP = "SUPP"   # support-only (booklets)


class SourceType(str, Enum):
    """Fine-grained source classification."""
    MAIN = "MAIN"               # CDQ 0301 main document
    ATTACHMENT = "ATTACHMENT"    # CDQ 0301 attachment
    BOOKLET = "BOOKLET"         # support booklet
    UNKNOWN = "UNKNOWN"


# ── ChunkMetadata ────────────────────────────────────────────────────


@dataclass(frozen=True)
class ChunkMetadata:
    """Immutable metadata attached to every chunk."""

    filename: str
    full_path: str = ""
    source_group: str = SourceGroup.SUPP.value
    source_type: str = SourceType.UNKNOWN.value
    attachment_number: Optional[int] = None
    booklet_number: Optional[int] = None
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None
    section: Optional[str] = None
    heading: Optional[str] = None
    chunk_index: int = 0
    chunk_preview: str = ""

    # -- serialisation helpers (ChromaDB does not accept None) ---------

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (v if v is not None else "") for k, v in d.items()}

    @staticmethod
    def from_dict(d: dict) -> ChunkMetadata:
        for key in ("attachment_number", "booklet_number", "page_number", "chunk_index"):
            val = d.get(key)
            if val == "" or val is None:
                d[key] = None if key != "chunk_index" else 0
            else:
                d[key] = int(val)
        for key in ("sheet_name", "section", "heading", "chunk_preview"):
            if d.get(key) == "":
                d[key] = None if key != "chunk_preview" else ""
        known = {f for f in ChunkMetadata.__dataclass_fields__}
        return ChunkMetadata(**{k: v for k, v in d.items() if k in known})

    # -- convenience properties ----------------------------------------

    @property
    def is_normative(self) -> bool:
        return self.source_group == SourceGroup.NORM.value

    @property
    def is_support_only(self) -> bool:
        return self.source_group == SourceGroup.SUPP.value

    @property
    def is_booklet(self) -> bool:
        return self.source_type == SourceType.BOOKLET.value

    @property
    def citation_label(self) -> str:
        """Human-readable citation string shown in the answer."""
        tag = "[NORM]" if self.is_normative else "[SUPP]"
        parts = [tag, self.filename]
        if self.page_number:
            parts.append(f"p.{self.page_number}")
        if self.sheet_name:
            parts.append(f"sheet: {self.sheet_name}")
        if self.section:
            parts.append(f"§ {self.section}")
        if self.heading:
            parts.append(self.heading)
        return " | ".join(parts)

    @property
    def citation_with_preview(self) -> str:
        """Citation label plus a short chunk preview for richer display."""
        base = self.citation_label
        if self.chunk_preview:
            return f"{base}\n  ↳ \"{self.chunk_preview}\""
        return base


# ── Classification helper ────────────────────────────────────────────


def classify_file(filename: str, full_path: str = "") -> ChunkMetadata:
    """Return base metadata by matching the filename against known prefixes."""

    name_upper = filename.upper()

    if name_upper.startswith(NORM_MAIN_PREFIX.upper()):
        return ChunkMetadata(
            filename=filename,
            full_path=full_path,
            source_group=SourceGroup.NORM.value,
            source_type=SourceType.MAIN.value,
        )

    if name_upper.startswith(NORM_ATTACHMENT_PREFIX.upper()):
        return ChunkMetadata(
            filename=filename,
            full_path=full_path,
            source_group=SourceGroup.NORM.value,
            source_type=SourceType.ATTACHMENT.value,
            attachment_number=_extract_number(filename, r"Attachment[_\s]*(\d+)"),
        )

    if name_upper.startswith(SUPP_BOOKLET_PREFIX.upper()):
        return ChunkMetadata(
            filename=filename,
            full_path=full_path,
            source_group=SourceGroup.SUPP.value,
            source_type=SourceType.BOOKLET.value,
            booklet_number=_extract_number(filename, r"Booklet[_\s]*(\d+)"),
        )

    # default: treat as support-only for safety
    return ChunkMetadata(
        filename=filename,
        full_path=full_path,
        source_group=SourceGroup.SUPP.value,
        source_type=SourceType.UNKNOWN.value,
    )


def _extract_number(text: str, pattern: str) -> Optional[int]:
    m = re.search(pattern, text, re.IGNORECASE)
    return int(m.group(1)) if m else None


# ── Section / heading detection from text ────────────────────────────

# Patterns for section headings commonly found in Bosch norms
_SECTION_PATTERNS = [
    re.compile(r"^(\d+(?:\.\d+)*)\s+(.+)", re.MULTILINE),          # "3.2 Heading"
    re.compile(r"^(Section\s+\d+(?:\.\d+)*)\s*[:\-]?\s*(.+)", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^(Attachment\s+\d+)\s*[:\-]?\s*(.+)", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^(Anhang\s+\d+)\s*[:\-]?\s*(.+)", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^(Chapter\s+\d+)\s*[:\-]?\s*(.+)", re.MULTILINE | re.IGNORECASE),
]


def extract_section_heading(text: str) -> tuple[Optional[str], Optional[str]]:
    """Extract the first section number and heading from a text block.

    Returns (section_id, heading_text) or (None, None).
    """
    for pat in _SECTION_PATTERNS:
        m = pat.search(text[:500])  # only scan the start of the block
        if m:
            return m.group(1).strip(), m.group(2).strip()[:120]
    return None, None


def make_chunk_preview(text: str, max_len: int = 120) -> str:
    """Return a short preview of the chunk content for citation display."""
    preview = text.replace("\n", " ").strip()
    if len(preview) <= max_len:
        return preview
    return preview[:max_len].rsplit(" ", 1)[0] + "…"
