"""
ChromaDB vector store with source-aware metadata.

Stores chunks + metadata and supports filtered querying
(e.g. retrieve only NORM sources).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import chromadb

from app.config import VECTORSTORE_DIR, COLLECTION_NAME
from app.chunking.metadata import ChunkMetadata
from app.logger import logger


class VectorStoreManager:
    """Thin wrapper around a persistent ChromaDB collection."""

    def __init__(self) -> None:
        VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB ready – collection '{COLLECTION_NAME}' "
            f"({self._collection.count()} vectors)"
        )

    # ── write ────────────────────────────────────────────────────────

    def add(
        self,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[ChunkMetadata],
    ) -> None:
        """Upsert chunks into ChromaDB."""
        meta_dicts = [m.to_dict() for m in metadatas]
        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=meta_dicts,
        )

    def reset_collection(self) -> None:
        """Delete and recreate the collection (fresh ingestion)."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Vector store reset.")

    # ── read ─────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 10,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Query the collection and return a list of result dicts:
        [{"text": str, "metadata": ChunkMetadata, "distance": float}, ...]
        """
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, max(self._collection.count(), 1)),
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        results: List[Dict] = []
        if not raw["ids"] or not raw["ids"][0]:
            return results

        for doc, meta_dict, dist in zip(
            raw["documents"][0],
            raw["metadatas"][0],
            raw["distances"][0],
        ):
            results.append(
                {
                    "text": doc,
                    "metadata": ChunkMetadata.from_dict(meta_dict),
                    "distance": dist,
                }
            )

        return results

    @property
    def count(self) -> int:
        return self._collection.count()
