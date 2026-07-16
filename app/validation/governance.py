"""
Answer governance – code-level enforcement of source hierarchy.

After the LLM generates an answer, this module:
1. Scans for normative-strength language sentence-by-sentence
2. Verifies each normative sentence has direct NORM evidence
3. Blocks booklet-only normative claims with a clear disclaimer
4. Detects conditional → universal inflation (especially for SPC/Cpk)
5. Applies SPC-specific handling to preserve conditionality
6. Reports partial evidence gaps explicitly

This is the *code-based* complement to the prompt-based governance
that lives in prompts.py.  Both layers must agree.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from app.retrieval.retriever import RetrievedChunk
from app.logger import logger


# Words that ONLY a NORM source may justify
_NORMATIVE_WORDS = re.compile(
    r"\b("
    r"required|mandatory|must|shall|"
    r"compliant|non-compliant|not compliant|"
    r"approved|not approved|"
    r"forbidden|prohibited|obligatory"
    r")\b",
    re.IGNORECASE,
)

# Phrases that signal the answer is making a conditional statement
# (these are acceptable even without strong NORM evidence)
_CONDITIONAL_SIGNALS = re.compile(
    r"\b(if|when|in case|provided that|unless|depending on|conditionally|"
    r"only when|only if|where applicable|under the condition)\b",
    re.IGNORECASE,
)

# SPC-related terms that require extra care to preserve conditionality
_SPC_CONDITIONAL_TERMS = re.compile(
    r"\b(cpk[_\-]?st|cpk\s*short[_\-]?term|short[_\-]?term\s*capability|"
    r"prerequisites?.{0,30}spc|spc.{0,30}prerequisites?)",
    re.IGNORECASE,
)

# Universal-strength words that should not appear near SPC conditional items
_UNIVERSAL_INFLATORS = re.compile(
    r"\b(always|in all cases|universally|without exception|in every case|"
    r"across all|for all processes|every process must)\b",
    re.IGNORECASE,
)


def validate_answer(
    answer: str,
    retrieved_chunks: List[RetrievedChunk],
    is_spc_query: bool = False,
) -> Dict:
    """
    Validate the LLM answer against the source hierarchy.

    Returns
    -------
    dict:
        passed              : bool
        norm_claims         : list of normative words found
        has_norm_support    : bool (at least one NORM chunk retrieved)
        booklet_only        : bool (all chunks are booklets)
        issues              : list of str describing violations
        rewritten           : Optional[str]  – conservative rewrite if failed
        spc_warnings        : list of str – SPC-specific conditionality warnings
        sentence_audit      : list of dict – per-sentence NORM support audit
        partial_evidence    : bool – True if some claims lack full NORM backing
    """

    norm_claims = _NORMATIVE_WORDS.findall(answer)
    has_norm_support = any(c.metadata.is_normative for c in retrieved_chunks)
    booklet_only = (
        all(c.metadata.is_booklet for c in retrieved_chunks)
        if retrieved_chunks else False
    )

    norm_chunks = [c for c in retrieved_chunks if c.metadata.is_normative]
    supp_chunks = [c for c in retrieved_chunks if c.metadata.is_support_only]

    issues: List[str] = []
    spc_warnings: List[str] = []
    rewritten: Optional[str] = None
    sentence_audit: List[Dict] = []
    partial_evidence = False

    # Build combined NORM text for sentence-level checks
    norm_text_combined = " ".join(c.text.lower() for c in norm_chunks)
    supp_text_combined = " ".join(c.text.lower() for c in supp_chunks)

    # ── Check 1: normative language without ANY NORM evidence ────────
    if norm_claims and not has_norm_support:
        issues.append(
            f"Answer uses normative language ({', '.join(set(norm_claims))}) "
            f"but no NORM source was retrieved."
        )

    # ── Check 2: booklet-only normative claims (BLOCK) ───────────────
    if norm_claims and booklet_only:
        issues.append(
            "BLOCKED: Answer makes normative claims but ALL retrieved "
            "evidence comes from booklets (support-only). "
            "Booklets cannot justify requirements, obligations, or compliance decisions."
        )
        logger.warning(
            "Booklet-only normative claim blocked. "
            f"Normative words: {set(norm_claims)}, "
            f"Sources: {[c.metadata.filename for c in retrieved_chunks]}"
        )

    # ── Check 3: per-sentence normative-word → NORM evidence audit ───
    unsupported_sentences: List[str] = []
    for sentence in _split_sentences(answer):
        norm_words_found = _NORMATIVE_WORDS.findall(sentence)
        is_conditional = bool(_CONDITIONAL_SIGNALS.search(sentence))

        if not norm_words_found:
            sentence_audit.append({
                "sentence": sentence.strip()[:120],
                "normative_words": [],
                "conditional": is_conditional,
                "norm_supported": True,
                "status": "ok_no_normative_language",
            })
            continue

        # This sentence uses normative language — check NORM evidence
        content_words = _extract_content_words(sentence)
        norm_overlap = sum(1 for w in content_words if w in norm_text_combined)
        supp_overlap = sum(1 for w in content_words if w in supp_text_combined)

        # Require at least 3 content-word overlaps with NORM text
        # (stricter than the old threshold of 2)
        has_direct_norm = norm_overlap >= 3

        if is_conditional:
            # Conditional sentences get a pass if any NORM support exists
            status = "ok_conditional"
            norm_supported = has_norm_support
        elif has_direct_norm:
            status = "ok_norm_supported"
            norm_supported = True
        elif has_norm_support and norm_overlap >= 1:
            status = "weak_norm_support"
            norm_supported = True
            partial_evidence = True
        else:
            status = "unsupported"
            norm_supported = False
            if not is_conditional:
                unsupported_sentences.append(sentence.strip()[:100])

        sentence_audit.append({
            "sentence": sentence.strip()[:120],
            "normative_words": list(set(norm_words_found)),
            "conditional": is_conditional,
            "norm_supported": norm_supported,
            "norm_overlap": norm_overlap,
            "supp_overlap": supp_overlap,
            "status": status,
        })

    if unsupported_sentences and has_norm_support:
        issues.append(
            f"Sentences with normative language lack direct NORM evidence "
            f"({len(unsupported_sentences)} found): "
            f"{unsupported_sentences[:3]}"
        )
        partial_evidence = True

    # ── Check 4: SPC conditional → universal inflation ────────────────
    spc_matches = _SPC_CONDITIONAL_TERMS.findall(answer)
    if spc_matches or is_spc_query:
        for sentence in _split_sentences(answer):
            has_spc = _SPC_CONDITIONAL_TERMS.search(sentence)
            has_universal = _UNIVERSAL_INFLATORS.search(sentence)
            if has_spc and has_universal:
                spc_warnings.append(
                    f"Conditional SPC item may be inflated to universal: "
                    f"\"{sentence.strip()[:100]}\""
                )
                issues.append(
                    "Answer inflates a conditional SPC requirement "
                    f"(e.g. {has_spc.group()}) to a universal one "
                    f"(uses '{has_universal.group()}')."
                )

        # Check if Cpk-ST is presented as a general mandatory prerequisite
        for sentence in _split_sentences(answer):
            cpk_st = re.search(
                r"cpk[_\-]?st.{0,60}(mandatory|required|must|shall|general\s+prerequisite)",
                sentence,
                re.IGNORECASE,
            )
            if cpk_st and not _CONDITIONAL_SIGNALS.search(sentence):
                spc_warnings.append(
                    "Cpk-ST appears to be presented as a general mandatory "
                    "prerequisite without a conditional qualifier."
                )
                issues.append(
                    "Cpk-ST must NOT be treated as a general mandatory prerequisite. "
                    "It is only conditionally required."
                )

    # ── General conditional → universal inflation ─────────────────────
    inflation = re.findall(
        r"(always|in all cases|universally)[^.]{0,60}(cpk|spc|prerequisit)",
        answer,
        re.IGNORECASE,
    )
    if inflation and not any("inflat" in i for i in issues):
        issues.append(
            "Answer may be inflating conditional requirements to universal ones."
        )

    passed = len(issues) == 0

    # ── Log evidence used in final answer ────────────────────────────
    if retrieved_chunks:
        logger.info(
            f"Governance check: passed={passed}, "
            f"norm_claims={set(norm_claims)}, "
            f"has_norm={has_norm_support}, booklet_only={booklet_only}, "
            f"issues={len(issues)}, spc_warnings={len(spc_warnings)}, "
            f"partial_evidence={partial_evidence}, "
            f"audit_sentences={len(sentence_audit)}"
        )
        for c in retrieved_chunks:
            tag = "NORM" if c.metadata.is_normative else "SUPP"
            logger.debug(
                f"  Evidence [{tag}]: {c.metadata.filename} "
                f"p.{c.metadata.page_number or '-'} | "
                f"dist={c.boosted_score:.4f}"
            )

    # ── Rewrite if governance failed ─────────────────────────────────
    if not passed:
        rewritten = _conservative_rewrite(
            answer, issues, has_norm_support, booklet_only,
            spc_warnings, partial_evidence,
        )
        logger.warning(f"Governance rewrite triggered – issues: {issues}")

    return {
        "passed": passed,
        "norm_claims": list(set(norm_claims)),
        "has_norm_support": has_norm_support,
        "booklet_only": booklet_only,
        "issues": issues,
        "rewritten": rewritten,
        "spc_warnings": spc_warnings,
        "sentence_audit": sentence_audit,
        "partial_evidence": partial_evidence,
    }


# ── helpers ──────────────────────────────────────────────────────────


def _split_sentences(text: str) -> List[str]:
    return re.split(r"(?<=[.!?])\s+", text)


def _extract_content_words(text: str) -> List[str]:
    words = re.findall(r"[a-z]{4,}", text.lower())
    return words


def _conservative_rewrite(
    answer: str,
    issues: List[str],
    has_norm: bool,
    booklet_only: bool,
    spc_warnings: List[str],
    partial_evidence: bool = False,
) -> str:
    """
    Prepend a warning banner and annotate the original answer.

    We do NOT throw away the LLM output – the user can still read it –
    but the warning makes the governance gap explicit.
    """

    warning_parts = ["⚠️ **Governance Notice**\n"]
    for iss in issues:
        warning_parts.append(f"- {iss}")

    if booklet_only:
        warning_parts.append(
            "\n**🔴 BOOKLET-ONLY EVIDENCE — NORMATIVE CLAIMS BLOCKED.**\n"
            "All retrieved sources are booklets (support-only material).  \n"
            "Booklets explain formulas and methodology but cannot establish "
            "requirements, obligations, or compliance decisions.  \n"
            "**No sufficient normative basis was found in CDQ 0301 or its Attachments.**  \n"
            "Consult the CDQ 0301 main document or its Attachments for normative authority.\n"
        )
    elif not has_norm:
        warning_parts.append(
            "\n**No sufficient normative basis was found in CDQ 0301 or its Attachments "
            "for this question.** "
            "The answer below may rely on booklet (support-only) material.  "
            "Do not treat it as a compliance decision.\n"
        )
    elif partial_evidence:
        warning_parts.append(
            "\n**⚠️ Partial normative evidence.** "
            "Some claims in the answer have NORM support, but others may rely on "
            "booklet material or lack direct normative backing.  \n"
            "Statements marked as normative should be verified against the original "
            "CDQ 0301 document or its Attachments.\n"
        )
    else:
        warning_parts.append(
            "\n**Some claims in the answer may not be fully supported by normative evidence.** "
            "Please verify with the original CDQ 0301 document.\n"
        )

    if spc_warnings:
        warning_parts.append("\n**SPC conditionality warnings:**")
        for sw in spc_warnings:
            warning_parts.append(f"- {sw}")
        warning_parts.append("")

    warning_parts.append("---\n")
    return "\n".join(warning_parts) + answer
