"""
Source-aware retriever with priority-based ranking and chunk logging.

Key design principles:
1. For normative queries  → retrieve NORM first, then fill with SUPP
2. For SPC queries        → retrieve NORM first, add SUPP for methodology
3. For methodological     → retrieve both, rank NORM higher
4. NORM documents always receive a score boost
5. SUPP documents never outrank strong NORM evidence
6. Every retrieved chunk is logged with metadata for traceability
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from app.config import NORM_BOOST, SCORE_THRESHOLD, TOP_K
from app.chunking.metadata import ChunkMetadata, SourceGroup
from app.retrieval.embeddings import get_embedding
from app.retrieval.query_classifier import QueryType, classify_query
from app.retrieval.vectorstore import VectorStoreManager
from app.logger import logger


@dataclass
class RetrievedChunk:
    """A single retrieval result with its metadata and ranking info."""
    text: str
    metadata: ChunkMetadata
    raw_distance: float
    boosted_score: float        # lower = better (cosine distance)
    rank: int = 0


def retrieve(
    query: str,
    vs: Optional[VectorStoreManager] = None,
    top_k: int = TOP_K,
) -> Dict:
    """
    Main retrieval entry-point.

    Returns
    -------
    dict with keys:
        query_classification : dict from classify_query
        results              : List[RetrievedChunk]  (ranked, truncated to top_k)
        norm_count           : int
        supp_count           : int
        booklet_only         : bool – True if ALL results are from booklets
    """

    if vs is None:
        vs = VectorStoreManager()

    if vs.count == 0:
        logger.warning("Vector store is empty – run ingestion first.")
        return _empty_result(query)

    qclass = classify_query(query)
    qtype: QueryType = qclass["type"]
    logger.info(f"Query type: {qtype.value} | confidence: {qclass['confidence']:.2f} | {qclass['reason']}")

    query_emb = get_embedding(query)

    # ── strategy depends on query type ───────────────────────────────

    if qtype == QueryType.NORMATIVE:
        results = _retrieve_normative_first(vs, query_emb, top_k)
    elif qtype == QueryType.SPC:
        results = _retrieve_spc_aware(vs, query_emb, top_k)
    elif qtype == QueryType.METHODOLOGICAL:
        results = _retrieve_both(vs, query_emb, top_k)
    else:  # MIXED
        results = _retrieve_both(vs, query_emb, top_k)

    # ── apply NORM boost & re-sort ───────────────────────────────────
    for r in results:
        if r.metadata.is_normative:
            r.boosted_score = max(0.0, r.raw_distance - NORM_BOOST)
        else:
            r.boosted_score = r.raw_distance

    results.sort(key=lambda r: r.boosted_score)

    # assign final ranks
    for i, r in enumerate(results):
        r.rank = i + 1

    results = results[:top_k]

    norm_count = sum(1 for r in results if r.metadata.is_normative)
    supp_count = sum(1 for r in results if r.metadata.is_support_only)
    booklet_only = all(r.metadata.is_booklet for r in results) if results else False

    # ── Log each retrieved chunk for traceability ────────────────────
    logger.info(
        f"Retrieved {len(results)} chunks: "
        f"NORM={norm_count}, SUPP={supp_count}, booklet_only={booklet_only}"
    )
    for r in results:
        tag = "NORM" if r.metadata.is_normative else "SUPP"
        logger.debug(
            f"  [{r.rank}] {tag} | {r.metadata.filename} | "
            f"p.{r.metadata.page_number or '-'} | "
            f"sheet={r.metadata.sheet_name or '-'} | "
            f"dist={r.raw_distance:.4f} → boosted={r.boosted_score:.4f} | "
            f"preview: {r.text[:100].replace(chr(10), ' ')}"
        )

    return {
        "query_classification": qclass,
        "results": results,
        "norm_count": norm_count,
        "supp_count": supp_count,
        "booklet_only": booklet_only,
    }


# ── private retrieval strategies ─────────────────────────────────────


def _retrieve_normative_first(
    vs: VectorStoreManager, emb: List[float], top_k: int
) -> List[RetrievedChunk]:
    """Retrieve NORM-only first; if not enough, fill with any source."""

    norm_raw = vs.query(
        emb,
        n_results=top_k,
        where={"source_group": SourceGroup.NORM.value},
    )
    norm_results = [_to_chunk(r) for r in norm_raw if r["distance"] < 1.0]

    if len(norm_results) >= top_k:
        return norm_results[:top_k]

    # fill remaining slots from all sources
    all_raw = vs.query(emb, n_results=top_k * 2)
    seen_texts = {r.text for r in norm_results}

    for r in all_raw:
        if len(norm_results) >= top_k:
            break
        chunk = _to_chunk(r)
        if chunk.text not in seen_texts:
            norm_results.append(chunk)
            seen_texts.add(chunk.text)

    return norm_results


def _retrieve_spc_aware(
    vs: VectorStoreManager, emb: List[float], top_k: int
) -> List[RetrievedChunk]:
    """SPC-aware retrieval: prioritise NORM, but always include SUPP methodology.

    For SPC queries we want normative evidence for requirements, plus
    booklet content for formulas and methodology.  We guarantee at least
    2 SUPP slots if available, but NORM always fills first.
    """
    min_supp = 2  # guarantee some methodological context

    # 1. Get NORM chunks
    norm_raw = vs.query(
        emb,
        n_results=top_k,
        where={"source_group": SourceGroup.NORM.value},
    )
    norm_results = [_to_chunk(r) for r in norm_raw if r["distance"] < 1.0]

    # 2. Get SUPP chunks
    supp_raw = vs.query(
        emb,
        n_results=top_k,
        where={"source_group": SourceGroup.SUPP.value},
    )
    supp_results = [_to_chunk(r) for r in supp_raw if r["distance"] < 1.0]

    # 3. Combine: fill NORM first, then ensure min_supp SUPP slots
    seen_texts = set()
    combined: List[RetrievedChunk] = []

    norm_slots = max(top_k - min_supp, 1)
    for r in norm_results[:norm_slots]:
        combined.append(r)
        seen_texts.add(r.text)

    supp_added = 0
    for r in supp_results:
        if len(combined) >= top_k:
            break
        if r.text not in seen_texts:
            combined.append(r)
            seen_texts.add(r.text)
            supp_added += 1

    # Fill any remaining slots from NORM
    if len(combined) < top_k:
        for r in norm_results[norm_slots:]:
            if len(combined) >= top_k:
                break
            if r.text not in seen_texts:
                combined.append(r)
                seen_texts.add(r.text)

    return combined


def _retrieve_both(
    vs: VectorStoreManager, emb: List[float], top_k: int
) -> List[RetrievedChunk]:
    """Retrieve from all sources but up-weight NORM via boost."""

    raw = vs.query(emb, n_results=top_k * 2)
    return [_to_chunk(r) for r in raw]


def _to_chunk(raw: Dict) -> RetrievedChunk:
    return RetrievedChunk(
        text=raw["text"],
        metadata=raw["metadata"],
        raw_distance=raw["distance"],
        boosted_score=raw["distance"],
    )


def _empty_result(query: str) -> Dict:
    return {
        "query_classification": classify_query(query),
        "results": [],
        "norm_count": 0,
        "supp_count": 0,
        "booklet_only": False,
    }
