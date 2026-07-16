"""
Debug & evaluation runner.

Provides two capabilities:
1. **Debug mode** – run a single query and get a full transparency report
   (retrieved chunks, scores, NORM/SUPP tags, which chunks appear in the
   final answer, and the support-level flag).
2. **Evaluation mode** – run the predefined question set and export
   detailed results to CSV.

Both modes compute a *support_flag* for each answer:
  • normatively_supported   – majority NORM evidence, governance passed
  • partially_supported     – NORM + SUPP evidence, governance passed
  • support_only            – only booklet/SUPP evidence
  • insufficient_evidence   – too few or no relevant chunks
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from app.config import PROJECT_ROOT
from app.generation.response_builder import build_response
from app.retrieval.retriever import RetrievedChunk
from app.retrieval.vectorstore import VectorStoreManager
from app.evaluation.support_flags import (
    compute_support_flag,
    NORMATIVELY_SUPPORTED,
    PARTIALLY_SUPPORTED,
    SUPPORT_ONLY,
    INSUFFICIENT_EVIDENCE,
)
from app.logger import logger


# ── Data classes ─────────────────────────────────────────────────────

@dataclass
class ChunkDebugInfo:
    """One row per retrieved chunk in the debug report."""
    rank: int
    filename: str
    source_group: str          # NORM or SUPP
    source_type: str
    page: Optional[int]
    sheet: Optional[str]
    section: Optional[str]
    raw_distance: float
    boosted_score: float
    preview: str               # first ~120 chars
    used_in_answer: bool       # True if chunk text appears in the final answer


@dataclass
class DebugResult:
    """Full debug report for a single query."""
    query: str
    query_type: str
    is_spc: bool
    confidence: float

    support_flag: str          # one of the four flag constants
    evidence_tag: str
    governance_passed: bool
    governance_issues: List[str]
    spc_warnings: List[str]

    chunks: List[ChunkDebugInfo]
    norm_count: int
    supp_count: int
    booklet_only: bool

    answer: str
    raw_answer: str
    citations: List[str]


@dataclass
class EvalRow:
    """One row in the evaluation CSV export."""
    eval_id: str
    question: str
    expected_query_type: str
    actual_query_type: str
    expected_evidence: str
    actual_evidence_tag: str
    support_flag: str
    governance_passed: bool
    governance_issues: str
    spc_warnings: str
    keywords_found: str
    keywords_missing: str
    forbidden_found: str
    norm_count: int
    supp_count: int
    booklet_only: bool
    chunk_count: int
    answer_preview: str
    citations: str


# ── Chunk-in-answer detection ────────────────────────────────────────

def _chunk_used_in_answer(chunk_text: str, answer: str) -> bool:
    """Heuristic: check if significant words from the chunk appear in the answer."""
    # Extract distinctive multi-word phrases (4+ word sequences)
    words = chunk_text.lower().split()
    if len(words) < 6:
        return chunk_text.lower().strip() in answer.lower()
    # Check for 3 overlapping 5-word windows
    answer_lower = answer.lower()
    hits = 0
    step = max(1, len(words) // 6)
    for i in range(0, len(words) - 4, step):
        phrase = " ".join(words[i:i + 5])
        if phrase in answer_lower:
            hits += 1
    return hits >= 2


# ── Debug mode ───────────────────────────────────────────────────────

def run_debug_query(
    query: str,
    vs: Optional[VectorStoreManager] = None,
) -> DebugResult:
    """
    Run a single query and return a full debug/transparency report.
    """
    if vs is None:
        vs = VectorStoreManager()

    result = build_response(query=query, vs=vs)

    retrieval = result["retrieval"]
    qclass = retrieval["query_classification"]
    chunks: List[RetrievedChunk] = retrieval["results"]
    validation = result["validation"]

    # Build chunk debug info
    chunk_infos: List[ChunkDebugInfo] = []
    for c in chunks:
        m = c.metadata
        chunk_infos.append(ChunkDebugInfo(
            rank=c.rank,
            filename=m.filename,
            source_group=m.source_group,
            source_type=m.source_type,
            page=m.page_number,
            sheet=m.sheet_name,
            section=m.section,
            raw_distance=c.raw_distance,
            boosted_score=c.boosted_score,
            preview=m.chunk_preview or c.text[:120].replace("\n", " "),
            used_in_answer=_chunk_used_in_answer(c.text, result["answer"]),
        ))

    flag = compute_support_flag(
        norm_count=retrieval["norm_count"],
        supp_count=retrieval["supp_count"],
        booklet_only=retrieval.get("booklet_only", False),
        governance_passed=validation["passed"],
        total_chunks=len(chunks),
    )

    return DebugResult(
        query=query,
        query_type=qclass["type"].value,
        is_spc=qclass.get("is_spc", False),
        confidence=qclass.get("confidence", 0.0),
        support_flag=flag,
        evidence_tag=result["evidence_tag"],
        governance_passed=validation["passed"],
        governance_issues=validation["issues"],
        spc_warnings=validation.get("spc_warnings", []),
        chunks=chunk_infos,
        norm_count=retrieval["norm_count"],
        supp_count=retrieval["supp_count"],
        booklet_only=retrieval.get("booklet_only", False),
        answer=result["answer"],
        raw_answer=result["raw_answer"],
        citations=result["citations"],
    )


def print_debug_report(dr: DebugResult) -> None:
    """Pretty-print a debug report to the console."""
    print("\n" + "=" * 70)
    print("DEBUG REPORT")
    print("=" * 70)
    print(f"Query:       {dr.query}")
    print(f"Query type:  {dr.query_type} (confidence: {dr.confidence:.2f}, SPC: {dr.is_spc})")
    print(f"Support flag: {dr.support_flag}")
    print(f"Evidence tag: {dr.evidence_tag}")
    print(f"Governance:  {'✅ passed' if dr.governance_passed else '⚠️ FAILED'}")
    if dr.governance_issues:
        for iss in dr.governance_issues:
            print(f"  ⚠ {iss}")
    if dr.spc_warnings:
        for sw in dr.spc_warnings:
            print(f"  🔶 SPC: {sw}")

    print(f"\n── Retrieved chunks ({len(dr.chunks)}: NORM={dr.norm_count}, SUPP={dr.supp_count}) ──")
    for ci in dr.chunks:
        used = "✓ USED" if ci.used_in_answer else "  ---"
        print(
            f"  [{ci.rank}] {ci.source_group:<4} | {ci.filename:<45} | "
            f"p.{ci.page or '-':<4} | dist={ci.raw_distance:.4f} → {ci.boosted_score:.4f} | "
            f"{used}"
        )
        print(f"       └─ {ci.preview[:90]}")

    print(f"\n── Answer (support_flag={dr.support_flag}) ──")
    print(dr.answer[:2000])

    print(f"\n── Citations ──")
    for c in dr.citations:
        print(f"  • {c}")
    print("=" * 70)


# ── Evaluation mode with CSV export ─────────────────────────────────

def run_evaluation_with_export(
    output_dir: Optional[Path] = None,
    vs: Optional[VectorStoreManager] = None,
) -> Path:
    """
    Run all predefined evaluation questions and export results to CSV.

    Returns the path to the generated CSV file.
    """
    from app.evaluation.test_questions import EVALUATION_QUESTIONS

    if vs is None:
        vs = VectorStoreManager()
    if output_dir is None:
        output_dir = PROJECT_ROOT / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"eval_{timestamp}.csv"

    rows: List[EvalRow] = []

    print("=" * 70)
    print("CDQ 0301 RAG CHATBOT – EVALUATION RUN (with CSV export)")
    print("=" * 70)

    for eq in EVALUATION_QUESTIONS:
        print(f"\n{'─' * 70}")
        print(f"[{eq.id}] {eq.question}")

        dr = run_debug_query(eq.question, vs=vs)

        # Keyword checks
        answer_lower = dr.answer.lower()
        found_kw = [kw for kw in eq.expected_keywords if kw.lower() in answer_lower]
        missing_kw = [kw for kw in eq.expected_keywords if kw.lower() not in answer_lower]
        forbidden_found = [
            fw for fw in eq.forbidden_unsupported if fw.lower() in answer_lower
        ]

        # Print summary
        print(f"  Query type: expected={eq.expected_query_type}, actual={dr.query_type}")
        print(f"  Evidence:   expected={eq.expected_evidence}, actual={dr.evidence_tag}")
        print(f"  Support:    {dr.support_flag}")
        print(f"  Governance: {'✅' if dr.governance_passed else '⚠️'}")
        print(f"  Chunks:     {len(dr.chunks)} (NORM={dr.norm_count}, SUPP={dr.supp_count})")
        if missing_kw:
            print(f"  ⚠ Missing keywords: {missing_kw}")
        else:
            print("  ✅ All expected keywords found")
        if forbidden_found:
            print(f"  🚨 Forbidden phrases: {forbidden_found}")
        else:
            print("  ✅ No forbidden phrases")

        # Chunk table
        for ci in dr.chunks:
            used = "✓" if ci.used_in_answer else " "
            print(
                f"    [{ci.rank}] {ci.source_group} {ci.filename:<40} "
                f"dist={ci.boosted_score:.4f} {used}"
            )

        rows.append(EvalRow(
            eval_id=eq.id,
            question=eq.question,
            expected_query_type=eq.expected_query_type,
            actual_query_type=dr.query_type,
            expected_evidence=eq.expected_evidence,
            actual_evidence_tag=dr.evidence_tag,
            support_flag=dr.support_flag,
            governance_passed=dr.governance_passed,
            governance_issues=" | ".join(dr.governance_issues),
            spc_warnings=" | ".join(dr.spc_warnings),
            keywords_found=", ".join(found_kw),
            keywords_missing=", ".join(missing_kw),
            forbidden_found=", ".join(forbidden_found),
            norm_count=dr.norm_count,
            supp_count=dr.supp_count,
            booklet_only=dr.booklet_only,
            chunk_count=len(dr.chunks),
            answer_preview=dr.answer[:500].replace("\n", " "),
            citations=" | ".join(dr.citations),
        ))

    # Write CSV
    _write_eval_csv(csv_path, rows)

    print(f"\n{'=' * 70}")
    print(f"EVALUATION COMPLETE – {len(rows)} questions evaluated")
    print(f"CSV exported to: {csv_path}")
    print("=" * 70)

    return csv_path


def _write_eval_csv(path: Path, rows: List[EvalRow]) -> None:
    """Write evaluation rows to a CSV file."""
    if not rows:
        return
    fieldnames = list(EvalRow.__dataclass_fields__.keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    logger.info(f"Evaluation CSV written: {path}")
