"""
Support-level flag calculation.

Determines how well an answer is backed by normative evidence.
Extracted into its own module to avoid circular imports between
response_builder and evaluation.runner.
"""

NORMATIVELY_SUPPORTED = "normatively_supported"
PARTIALLY_SUPPORTED = "partially_supported"
SUPPORT_ONLY = "support_only"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"


def compute_support_flag(
    norm_count: int,
    supp_count: int,
    booklet_only: bool,
    governance_passed: bool,
    total_chunks: int,
) -> str:
    """Determine the support-level flag for an answer."""
    if total_chunks == 0:
        return INSUFFICIENT_EVIDENCE
    if booklet_only or (norm_count == 0 and supp_count > 0):
        return SUPPORT_ONLY
    if norm_count > 0 and supp_count == 0 and governance_passed:
        return NORMATIVELY_SUPPORTED
    if norm_count > 0 and supp_count > 0 and governance_passed:
        return PARTIALLY_SUPPORTED
    if norm_count > 0 and not governance_passed:
        return PARTIALLY_SUPPORTED  # NORM exists but governance flagged issues
    return INSUFFICIENT_EVIDENCE
