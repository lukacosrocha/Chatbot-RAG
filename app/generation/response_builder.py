"""
Response builder – orchestrates retrieval → prompting → LLM → validation.

This is the main "brain" function called by the UI for each user turn.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from app.generation.llm import call_llm
from app.generation.prompts import (
    SYSTEM_PROMPT, build_user_prompt,
    BLOCK_ANSWER, BLOCK_PRIMARY, BLOCK_SUPPORT, BLOCK_CONT,
)
from app.retrieval.retriever import RetrievedChunk, retrieve
from app.retrieval.vectorstore import VectorStoreManager
from app.validation.governance import validate_answer
from app.evaluation.support_flags import compute_support_flag
from app.logger import logger


def _chunk_used_in_answer(chunk_text: str, answer: str) -> bool:
    """Check if significant phrases from the chunk appear in the answer."""
    words = chunk_text.lower().split()
    if len(words) < 6:
        return chunk_text.lower().strip() in answer.lower()
    answer_lower = answer.lower()
    hits = 0
    step = max(1, len(words) // 6)
    for i in range(0, len(words) - 4, step):
        phrase = " ".join(words[i : i + 5])
        if phrase in answer_lower:
            hits += 1
    return hits >= 2


def build_response(
    query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    vs: Optional[VectorStoreManager] = None,
) -> Dict:
    """
    End-to-end: retrieve → build prompt → call LLM → validate → return.

    Returns
    -------
    dict with keys:
        answer       : str   (final validated text)
        raw_answer   : str   (pre-validation text)
        retrieval    : dict  (from retriever)
        citations    : List[str]
        evidence_tag : str  ("NORM only", "NORM + SUPP", "insufficient normative evidence")
        validation   : dict  (from governance checker)
    """

    # 1. retrieve ─────────────────────────────────────────────────────
    retrieval = retrieve(query, vs=vs)
    chunks: List[RetrievedChunk] = retrieval["results"]
    qclass = retrieval["query_classification"]
    qtype = qclass["type"].value
    is_spc = qclass.get("is_spc", False)

    logger.info(
        f"Building response | query_type={qtype} | is_spc={is_spc} | "
        f"chunks={len(chunks)} | norm={retrieval['norm_count']} | "
        f"supp={retrieval['supp_count']} | booklet_only={retrieval.get('booklet_only', False)}"
    )

    # 2. build messages ───────────────────────────────────────────────
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # add conversation memory (last 6 turns max to save tokens)
    if conversation_history:
        messages.extend(conversation_history[-12:])

    user_msg = build_user_prompt(query, chunks, qtype)
    messages.append({"role": "user", "content": user_msg})

    # 3. call LLM ─────────────────────────────────────────────────────
    raw_answer = call_llm(messages)
    logger.debug(f"LLM raw answer length: {len(raw_answer)} chars")

    # 4. validate / governance ────────────────────────────────────────
    validation = validate_answer(raw_answer, chunks, is_spc_query=is_spc)
    final_answer = validation["rewritten"] if validation["rewritten"] else raw_answer

    # 4b. If no NORM evidence at all, prepend a normative-basis notice
    #     even when governance passes (answer may use non-normative language)
    if retrieval["norm_count"] == 0 and len(chunks) > 0 and not validation["rewritten"]:
        no_norm_notice = (
            "⚠️ **Note:** No sufficient normative basis was found in CDQ 0301 "
            "or its Attachments for this question. The information below comes "
            "from support-only material (booklets) and should be treated as "
            "**supportive guidance only — not normative.**\n\n---\n\n"
        )
        final_answer = no_norm_notice + final_answer

    # 5. format citations (rich: filename + page + preview) ───────────
    citations = _format_citations(chunks)

    # 6. evidence tag ─────────────────────────────────────────────────
    norm_count = retrieval["norm_count"]
    supp_count = retrieval["supp_count"]
    booklet_only = retrieval.get("booklet_only", False)

    if booklet_only:
        evidence_tag = "booklet-only (no normative evidence)"
    elif norm_count > 0 and supp_count == 0:
        evidence_tag = "NORM only"
    elif norm_count > 0:
        evidence_tag = "NORM + SUPP"
    else:
        evidence_tag = "insufficient normative evidence"

    # 7. Log final evidence summary ───────────────────────────────────
    logger.info(
        f"Response built | evidence={evidence_tag} | "
        f"governance_passed={validation['passed']} | "
        f"spc_warnings={len(validation.get('spc_warnings', []))} | "
        f"citations={len(citations)}"
    )

    # 8. support flag ─────────────────────────────────────────────────
    support_flag = compute_support_flag(
        norm_count=norm_count,
        supp_count=supp_count,
        booklet_only=booklet_only,
        governance_passed=validation["passed"],
        total_chunks=len(chunks),
    )

    # 9. chunk usage info (which chunks contributed to the answer) ────
    chunk_usage = []
    for c in chunks:
        used = _chunk_used_in_answer(c.text, final_answer)
        chunk_usage.append({
            "filename": c.metadata.filename,
            "source_group": c.metadata.source_group,
            "source_type": c.metadata.source_type,
            "page": c.metadata.page_number,
            "rank": c.rank,
            "raw_distance": c.raw_distance,
            "boosted_score": c.boosted_score,
            "used_in_answer": used,
            "preview": c.metadata.chunk_preview or c.text[:120].replace("\n", " "),
        })

    # 10. parse answer blocks ────────────────────────────────────────
    blocks = _parse_answer_blocks(final_answer)

    return {
        "answer": final_answer,
        "answer_main": blocks["answer"],
        "answer_primary": blocks["primary"],
        "answer_support": blocks["support"],
        "answer_continuation": blocks["continuation"],
        "raw_answer": raw_answer,
        "retrieval": retrieval,
        "citations": citations,
        "evidence_tag": evidence_tag,
        "support_flag": support_flag,
        "validation": validation,
        "chunk_usage": chunk_usage,
    }


def _parse_answer_blocks(answer: str) -> Dict[str, str]:
    """Split the LLM answer at the ===BLOCK=== delimiters.

    Returns dict with 'answer', 'primary', 'support', 'continuation'.
    If a delimiter is missing the whole text falls into 'answer'.
    """
    body = answer
    primary = ""
    support = ""
    continuation = ""

    if BLOCK_ANSWER in body:
        body = body.split(BLOCK_ANSWER, 1)[1]
    if BLOCK_PRIMARY in body:
        body, primary = body.split(BLOCK_PRIMARY, 1)
    if BLOCK_SUPPORT in primary:
        primary, support = primary.split(BLOCK_SUPPORT, 1)
    elif BLOCK_SUPPORT in body:
        body, support = body.split(BLOCK_SUPPORT, 1)

    # Continuation can appear after support, primary, or body
    for src_name in ("support", "primary", "body"):
        src = {"support": support, "primary": primary, "body": body}[src_name]
        if BLOCK_CONT in src:
            left, continuation = src.split(BLOCK_CONT, 1)
            if src_name == "support":
                support = left
            elif src_name == "primary":
                primary = left
            else:
                body = left
            break

    return {
        "answer": body.strip(),
        "primary": primary.strip(),
        "support": support.strip(),
        "continuation": continuation.strip(),
    }


def _format_citations(chunks: List[RetrievedChunk]) -> List[str]:
    """Return deduplicated rich citation labels with filename, page, and preview."""
    seen = set()
    out: List[str] = []
    for c in chunks:
        lbl = c.metadata.citation_with_preview
        # Deduplicate by base label (without preview)
        base = c.metadata.citation_label
        if base not in seen:
            seen.add(base)
            out.append(lbl)
    return out
