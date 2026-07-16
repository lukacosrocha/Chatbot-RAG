"""
Unit tests for the debug / evaluation runner module.
"""

import pytest

from app.evaluation.support_flags import (
    compute_support_flag,
    NORMATIVELY_SUPPORTED,
    PARTIALLY_SUPPORTED,
    SUPPORT_ONLY,
    INSUFFICIENT_EVIDENCE,
)
from app.evaluation.runner import _chunk_used_in_answer


class TestSupportFlag:
    """Verify the support_flag calculation logic."""

    def test_normatively_supported(self):
        flag = compute_support_flag(
            norm_count=5, supp_count=0,
            booklet_only=False, governance_passed=True, total_chunks=5,
        )
        assert flag == NORMATIVELY_SUPPORTED

    def test_partially_supported(self):
        flag = compute_support_flag(
            norm_count=3, supp_count=2,
            booklet_only=False, governance_passed=True, total_chunks=5,
        )
        assert flag == PARTIALLY_SUPPORTED

    def test_support_only_from_booklet(self):
        flag = compute_support_flag(
            norm_count=0, supp_count=3,
            booklet_only=True, governance_passed=True, total_chunks=3,
        )
        assert flag == SUPPORT_ONLY

    def test_support_only_no_norm(self):
        flag = compute_support_flag(
            norm_count=0, supp_count=4,
            booklet_only=False, governance_passed=True, total_chunks=4,
        )
        assert flag == SUPPORT_ONLY

    def test_insufficient_no_chunks(self):
        flag = compute_support_flag(
            norm_count=0, supp_count=0,
            booklet_only=False, governance_passed=True, total_chunks=0,
        )
        assert flag == INSUFFICIENT_EVIDENCE

    def test_norm_with_governance_fail(self):
        """NORM exists but governance failed → partially supported."""
        flag = compute_support_flag(
            norm_count=3, supp_count=0,
            booklet_only=False, governance_passed=False, total_chunks=3,
        )
        assert flag == PARTIALLY_SUPPORTED

    def test_mixed_with_governance_fail(self):
        flag = compute_support_flag(
            norm_count=2, supp_count=3,
            booklet_only=False, governance_passed=False, total_chunks=5,
        )
        assert flag == PARTIALLY_SUPPORTED


class TestChunkUsedInAnswer:
    """Test the heuristic that detects chunk content in the answer."""

    def test_short_chunk_found(self):
        assert _chunk_used_in_answer("SPC rules", "The SPC rules apply here.")

    def test_short_chunk_not_found(self):
        assert not _chunk_used_in_answer("SPC rules", "Nothing related here.")

    def test_long_chunk_found(self):
        chunk = (
            "The process capability index Cpk is calculated using "
            "the formula involving the mean and the specification limits "
            "of the characteristic under evaluation."
        )
        answer = (
            "According to CDQ 0301, the process capability index Cpk "
            "is calculated using the formula involving the mean and "
            "the specification limits of the characteristic under evaluation. "
            "This requires at least 25 samples."
        )
        assert _chunk_used_in_answer(chunk, answer)

    def test_long_chunk_not_found(self):
        chunk = (
            "The process capability index Cpk is calculated using "
            "the formula involving the mean and the specification limits "
            "of the characteristic under evaluation."
        )
        answer = "Completely unrelated answer about roles and responsibilities."
        assert not _chunk_used_in_answer(chunk, answer)
