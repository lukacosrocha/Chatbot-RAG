"""
Unit tests for the query classifier.
"""

from app.retrieval.query_classifier import QueryType, classify_query


class TestQueryClassifier:
    """Verify keyword-based query classification."""

    def test_normative_query(self):
        r = classify_query("What are the mandatory SPC requirements?")
        assert r["type"] in (QueryType.NORMATIVE, QueryType.SPC)

    def test_methodological_query(self):
        r = classify_query("How do I calculate the Cpk index?")
        assert r["type"] == QueryType.METHODOLOGICAL

    def test_mixed_query(self):
        r = classify_query(
            "What SPC methods are required and how are they calculated?"
        )
        assert r["type"] == QueryType.MIXED

    def test_default_normative(self):
        """Unknown queries should default to normative for safety."""
        r = classify_query("Tell me about CDQ 0301.")
        assert r["type"] == QueryType.NORMATIVE

    def test_spc_query_detected(self):
        """Pure SPC queries are classified as SPC type."""
        r = classify_query("What are the prerequisites for SPC?")
        assert r["type"] == QueryType.SPC
        assert r["is_spc"]
        assert "spc" in r["spc_hits"]

    def test_spc_normative_query(self):
        """SPC + normative keywords → SPC type."""
        r = classify_query("Is Cpk-ST mandatory for all measurements?")
        assert r["type"] == QueryType.SPC
        assert r["is_spc"]

    def test_spc_methodological_query(self):
        """SPC + methodological keywords → METHODOLOGICAL type."""
        r = classify_query("How do I calculate the Cpk for a process?")
        assert r["type"] == QueryType.METHODOLOGICAL
        assert r["is_spc"]

    def test_confidence_present(self):
        """All classifications should include a confidence score."""
        r = classify_query("What are the prerequisites for SPC?")
        assert "confidence" in r
        assert 0.0 <= r["confidence"] <= 1.0

    def test_spc_hits_populated(self):
        """SPC keywords should be captured in spc_hits."""
        r = classify_query("Explain the control chart and Cpk formula.")
        assert len(r["spc_hits"]) > 0
