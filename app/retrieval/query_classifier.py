"""
Query classifier – labels each user question as
normative / methodological / spc / mixed.

Uses a keyword-based approach for transparency and determinism.
SPC queries get special treatment to avoid flattening conditional
requirements into universal ones.
"""

from enum import Enum
from typing import Dict


class QueryType(str, Enum):
    NORMATIVE = "normative"
    METHODOLOGICAL = "methodological"
    SPC = "spc"
    MIXED = "mixed"


_NORMATIVE_KW = {
    "required", "mandatory", "must", "shall", "compliant", "compliance",
    "non-compliant", "not compliant", "obligation", "rule", "regulation",
    "standard", "prerequisite", "criteria", "criterion", "checkpoint",
    "approval", "approved", "not approved", "forbidden", "allowed",
    "role", "responsibility", "define", "requires", "specifications",
    "normative", "binding", "enforce", "is it mandatory",
}

_METHODOLOGICAL_KW = {
    "how", "calculate", "formula", "procedure", "method", "step",
    "process", "example", "explanation", "interpret", "meaning",
    "guideline", "booklet", "support", "guidance", "tutorial",
}

_SPC_KW = {
    "cpk", "ppk", "cp", "pp", "sigma", "capability",
    "spc", "control chart", "histogram", "distribution",
    "statistical", "spc chart", "process capability",
    "cpk-st", "cpk_st", "short-term", "long-term",
    "sampling", "measurement system", "gage r&r",
    "special characteristic", "prerequisite for spc",
}


def classify_query(query: str) -> Dict:
    """
    Classify the user query.

    Returns
    -------
    dict with keys:
        type      : QueryType
        norm_hits : set of matched normative keywords
        meth_hits : set of matched methodological keywords
        spc_hits  : set of matched SPC keywords
        is_spc    : bool – whether query involves SPC topics
        reason    : str
        confidence: float (0.0 – 1.0)
    """
    q = query.lower()

    norm_hits = {kw for kw in _NORMATIVE_KW if kw in q}
    meth_hits = {kw for kw in _METHODOLOGICAL_KW if kw in q}
    spc_hits = {kw for kw in _SPC_KW if kw in q}

    has_norm = bool(norm_hits)
    has_meth = bool(meth_hits)
    has_spc = bool(spc_hits)

    # SPC-specific classification takes priority when SPC terms are present
    if has_spc and has_norm and not has_meth:
        qtype = QueryType.SPC
        reason = f"SPC + normative query: {spc_hits} / {norm_hits}"
        confidence = 0.9
    elif has_spc and has_meth and not has_norm:
        qtype = QueryType.METHODOLOGICAL
        reason = f"SPC methodological query: {spc_hits} / {meth_hits}"
        confidence = 0.85
    elif has_spc and not has_norm and not has_meth:
        qtype = QueryType.SPC
        reason = f"SPC keywords: {spc_hits}"
        confidence = 0.8
    elif has_spc and has_norm and has_meth:
        qtype = QueryType.MIXED
        reason = "SPC + normative + methodological terms all present"
        confidence = 0.7
    elif has_norm and has_meth:
        qtype = QueryType.MIXED
        reason = "Contains both normative and methodological terms"
        confidence = 0.75
    elif has_norm:
        qtype = QueryType.NORMATIVE
        reason = f"Normative keywords: {norm_hits}"
        confidence = 0.85
    elif has_meth:
        qtype = QueryType.METHODOLOGICAL
        reason = f"Methodological keywords: {meth_hits}"
        confidence = 0.85
    else:
        # Default to normative for safety (strictest governance)
        qtype = QueryType.NORMATIVE
        reason = "No specific keywords detected – defaulting to normative"
        confidence = 0.3

    return {
        "type": qtype,
        "norm_hits": norm_hits,
        "meth_hits": meth_hits,
        "spc_hits": spc_hits,
        "is_spc": has_spc,
        "reason": reason,
        "confidence": confidence,
    }
