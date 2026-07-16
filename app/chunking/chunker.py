"""
Metadata-aware recursive character chunker.

Splits text into overlapping chunks while preserving and enriching
the ChunkMetadata that originated at file-level classification.
Extracts section headings from text and generates chunk previews.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.chunking.metadata import (
    ChunkMetadata,
    extract_section_heading,
    make_chunk_preview,
)
from app.logger import logger


def chunk_segments(
    segments: List[Tuple[str, Dict]],
    base_meta: ChunkMetadata,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Tuple[str, ChunkMetadata]]:
    """
    Turn parser segments into (text, ChunkMetadata) pairs.

    Parameters
    ----------
    segments : list of (text, extra_metadata_dict)
        Output of any parser.
    base_meta : ChunkMetadata
        File-level metadata (source_group, source_type, etc.).
    chunk_size / chunk_overlap : int
        Chunking parameters.

    Returns
    -------
    List of (chunk_text, enriched_ChunkMetadata).
    """

    chunks: List[Tuple[str, ChunkMetadata]] = []
    global_idx = 0

    for text, extra in segments:
        # merge extra keys (page_number, sheet_name, …) into metadata
        merged = _merge_extra(base_meta, extra)

        # extract section/heading from the beginning of the text block
        sec_id, sec_heading = extract_section_heading(text)
        if sec_id and not merged.section:
            merged = replace(merged, section=sec_id)
        if sec_heading and not merged.heading:
            merged = replace(merged, heading=sec_heading)

        # recursive character split
        splits = _recursive_split(text, chunk_size)

        # apply overlap
        overlapped = _apply_overlap(splits, chunk_overlap)

        for piece in overlapped:
            preview = make_chunk_preview(piece)
            meta = replace(merged, chunk_index=global_idx, chunk_preview=preview)
            chunks.append((piece, meta))
            global_idx += 1

    logger.debug(
        f"Chunked {len(segments)} segment(s) of {base_meta.filename} → "
        f"{len(chunks)} chunk(s)"
    )
    return chunks


# ── internal helpers ─────────────────────────────────────────────────


_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _recursive_split(text: str, max_len: int) -> List[str]:
    """Split *text* respecting paragraph / sentence boundaries."""

    if len(text) <= max_len:
        return [text] if text.strip() else []

    for sep in _SEPARATORS:
        if sep and sep not in text:
            continue

        parts = text.split(sep) if sep else list(text)
        result: List[str] = []
        buf = ""

        for part in parts:
            candidate = (buf + sep + part) if buf else part
            if len(candidate) <= max_len:
                buf = candidate
            else:
                if buf.strip():
                    result.append(buf.strip())
                # If a single part is larger than max_len, recurse deeper
                if len(part) > max_len:
                    result.extend(_recursive_split(part, max_len))
                    buf = ""
                else:
                    buf = part

        if buf.strip():
            result.append(buf.strip())

        if result:
            return result

    # ultimate fallback – hard cut
    return [text[i : i + max_len] for i in range(0, len(text), max_len)]


def _apply_overlap(parts: List[str], overlap: int) -> List[str]:
    """Prepend the tail of the previous chunk to each subsequent chunk."""

    if overlap <= 0 or len(parts) <= 1:
        return parts

    out = [parts[0]]
    for i in range(1, len(parts)):
        prev_tail = parts[i - 1][-overlap:]
        out.append(prev_tail + " " + parts[i])
    return out


def _merge_extra(base: ChunkMetadata, extra: Dict) -> ChunkMetadata:
    """Overlay parser-provided metadata onto the base file metadata."""

    overrides = {}
    if "page_number" in extra and extra["page_number"] is not None:
        overrides["page_number"] = extra["page_number"]
    if "sheet_name" in extra and extra["sheet_name"]:
        overrides["sheet_name"] = extra["sheet_name"]
    if "section" in extra and extra["section"]:
        overrides["section"] = extra["section"]

    return replace(base, **overrides) if overrides else base
