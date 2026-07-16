"""
Full ingestion pipeline – scan → parse → classify → chunk → embed → store.

This is the single entry-point called by both ``main.py --ingest``
and the Streamlit sidebar button.
"""

from pathlib import Path
from typing import List

from app.logger import logger
from app.config import SOURCE_FOLDER
from app.ingestion.scanner import scan_folder
from app.parsers.pdf_parser import PDFParser
from app.parsers.excel_parser import ExcelParser
from app.parsers.text_parser import TextParser
from app.chunking.metadata import classify_file, ChunkMetadata
from app.chunking.chunker import chunk_segments
from app.retrieval.embeddings import get_embeddings_batch
from app.retrieval.vectorstore import VectorStoreManager


# ── parser dispatch ──────────────────────────────────────────────────

_PARSERS = {
    ".pdf": PDFParser(),
    ".xlsx": ExcelParser(),
    ".xlsm": ExcelParser(),
    ".txt": TextParser(),
    ".csv": TextParser(),
}


def run_ingestion(source_folder: str = SOURCE_FOLDER) -> int:
    """
    Execute the full ingestion pipeline.

    Returns the total number of chunks stored.
    """

    files = scan_folder(source_folder)
    if not files:
        logger.warning("No files found – ingestion aborted.")
        return 0

    vs = VectorStoreManager()
    vs.reset_collection()  # fresh build each time

    total_chunks = 0

    for file_path in files:
        ext = file_path.suffix.lower()
        parser = _PARSERS.get(ext)
        if parser is None:
            logger.warning(f"No parser for {ext} – skipping {file_path.name}")
            continue

        # 1. Parse
        segments = parser.parse(file_path)
        if not segments:
            continue

        # 2. Classify (file-level metadata)
        base_meta = classify_file(file_path.name, str(file_path))

        # 3. Chunk
        chunks = chunk_segments(segments, base_meta)
        if not chunks:
            continue

        # 4. Embed
        texts = [c[0] for c in chunks]
        metas = [c[1] for c in chunks]
        embeddings = get_embeddings_batch(texts)

        # 5. Store
        ids = [
            f"{base_meta.filename}__chunk{m.chunk_index}" for m in metas
        ]
        vs.add(ids=ids, texts=texts, embeddings=embeddings, metadatas=metas)
        total_chunks += len(chunks)

        logger.info(
            f"Ingested {file_path.name}: {len(chunks)} chunks "
            f"({base_meta.source_group}/{base_meta.source_type})"
        )

    logger.info(f"Ingestion complete – {total_chunks} total chunks in vector store.")
    return total_chunks
