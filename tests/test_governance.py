"""
Unit tests for the governance / answer-validation layer.
"""

import pytest

from app.chunking.metadata import ChunkMetadata, SourceGroup, SourceType
from app.retrieval.retriever import RetrievedChunk
from app.validation.governance import validate_answer


def _make_chunk(
    norm: bool,
    text: str = "sample text about SPC sampling",
    booklet: bool = False,
) -> RetrievedChunk:
    """Helper to build a RetrievedChunk for testing."""
    if booklet:
        sg = SourceGroup.SUPP.value
        st = SourceType.BOOKLET.value
    elif norm:
        sg = SourceGroup.NORM.value
        st = SourceType.MAIN.value
    else:
        sg = SourceGroup.SUPP.value
        st = SourceType.UNKNOWN.value
    return RetrievedChunk(
        text=text,
        metadata=ChunkMetadata(
            filename="test.pdf",
            source_group=sg,
            source_type=st,
        ),
        raw_distance=0.1,
        boosted_score=0.1,
    )


class TestGovernanceValidation:
    """Test the code-level governance checker."""

    def test_clean_answer_passes(self):
        """An answer without normative language should pass."""
        result = validate_answer(
            "The booklet explains the formula as follows.",
            [_make_chunk(norm=False)],
        )
        assert result["passed"]
        assert result["rewritten"] is None

    def test_normative_claim_with_norm_support_passes(self):
        """Normative word + NORM chunk → should pass."""
        result = validate_answer(
            "According to CDQ 0301, sampling is required.",
            [_make_chunk(norm=True, text="sampling is required per section 3.2")],
        )
        assert result["passed"]

    def test_normative_claim_without_norm_support_fails(self):
        """Normative word but only SUPP chunks → must fail and rewrite."""
        result = validate_answer(
            "According to the booklet, this is mandatory.",
            [_make_chunk(norm=False)],
        )
        assert not result["passed"]
        assert result["rewritten"] is not None
        assert "Governance Notice" in result["rewritten"]

    def test_no_chunks_with_normative_language_fails(self):
        """Normative word with zero chunks → must fail."""
        result = validate_answer("This is required by the standard.", [])
        assert not result["passed"]

    def test_conditional_language_not_flagged(self):
        """Conditional statements should not be penalised."""
        result = validate_answer(
            "If the process is special, then this is required.",
            [_make_chunk(norm=True)],
        )
        # Should pass because the normative word is in a conditional context
        assert result["passed"]


class TestBookletOnlyBlocking:
    """Test that booklet-only normative claims are blocked."""

    def test_booklet_only_with_normative_language_fails(self):
        """Normative language with only booklet evidence must be blocked."""
        result = validate_answer(
            "This sampling method is mandatory for all processes.",
            [_make_chunk(norm=False, booklet=True)],
        )
        assert not result["passed"]
        assert result["booklet_only"]
        assert any("BLOCKED" in iss for iss in result["issues"])
        assert "BOOKLET-ONLY" in result["rewritten"]

    def test_booklet_only_without_normative_language_passes(self):
        """Non-normative language with booklet evidence is fine."""
        result = validate_answer(
            "The booklet explains that Cpk is calculated using this formula.",
            [_make_chunk(norm=False, booklet=True)],
        )
        assert result["passed"]

    def test_mixed_sources_not_blocked(self):
        """If we have both NORM and booklet chunks, no booklet-only block."""
        result = validate_answer(
            "According to CDQ 0301, sampling is required.",
            [
                _make_chunk(norm=True, text="sampling is required per section 3.2"),
                _make_chunk(norm=False, booklet=True),
            ],
        )
        assert result["passed"]
        assert not result["booklet_only"]


class TestSPCConditionalHandling:
    """Test SPC-specific conditionality preservation."""

    def test_cpk_st_as_universal_mandatory_fails(self):
        """Cpk-ST presented as general mandatory prerequisite must fail."""
        result = validate_answer(
            "Cpk-ST is mandatory for all measurement processes.",
            [_make_chunk(norm=True, text="Cpk values section 4.1")],
            is_spc_query=True,
        )
        assert not result["passed"]
        assert any("Cpk-ST" in iss for iss in result["issues"])

    def test_cpk_st_conditional_passes(self):
        """Cpk-ST with conditional qualifier should pass."""
        result = validate_answer(
            "If short-term studies are required by the customer, then Cpk-ST is mandatory.",
            [_make_chunk(norm=True, text="Cpk short term customer requirement section 5")],
            is_spc_query=True,
        )
        assert result["passed"]

    def test_universal_inflator_near_spc_fails(self):
        """'always' near SPC terms should trigger inflation warning."""
        result = validate_answer(
            "SPC prerequisites are always required in all cases for every process.",
            [_make_chunk(norm=True, text="SPC prerequisites section 3")],
            is_spc_query=True,
        )
        assert not result["passed"]
        assert len(result["spc_warnings"]) > 0 or any("inflat" in i.lower() for i in result["issues"])

    def test_spc_methodological_answer_passes(self):
        """Pure methodological SPC answer without normative words should pass."""
        result = validate_answer(
            "To calculate Cpk, use the formula: Cpk = min((USL - mean) / (3 * sigma)).",
            [_make_chunk(norm=False, booklet=True, text="Cpk formula reference")],
            is_spc_query=True,
        )
        assert result["passed"]


class TestSentenceAudit:
    """Test the per-sentence NORM support audit trail."""

    def test_sentence_audit_present(self):
        """validate_answer must return a sentence_audit list."""
        result = validate_answer(
            "This is required. The booklet explains the method.",
            [_make_chunk(norm=True, text="This process is required by section 3")],
        )
        assert "sentence_audit" in result
        assert isinstance(result["sentence_audit"], list)
        assert len(result["sentence_audit"]) >= 1

    def test_audit_flags_normative_sentences(self):
        """Sentences with normative words must have normative_words populated."""
        result = validate_answer(
            "Sampling is mandatory. The formula is explained below.",
            [_make_chunk(norm=True, text="sampling mandatory per section 3.2 requirements")],
        )
        audit = result["sentence_audit"]
        normative_entries = [a for a in audit if a["normative_words"]]
        assert len(normative_entries) >= 1
        assert "mandatory" in normative_entries[0]["normative_words"]

    def test_non_normative_sentence_ok(self):
        """Sentences without normative words should be status ok_no_normative_language."""
        result = validate_answer(
            "The booklet explains the formula.",
            [_make_chunk(norm=False)],
        )
        audit = result["sentence_audit"]
        assert all(a["status"] == "ok_no_normative_language" for a in audit)


class TestPartialEvidence:
    """Test partial evidence flagging."""

    def test_partial_evidence_present(self):
        """validate_answer must return partial_evidence field."""
        result = validate_answer(
            "This sampling method is important.",
            [_make_chunk(norm=True, text="sampling section 3")],
        )
        assert "partial_evidence" in result
        assert isinstance(result["partial_evidence"], bool)

    def test_no_partial_when_fully_supported(self):
        """When all normative claims have NORM overlap, partial_evidence=False."""
        result = validate_answer(
            "According to CDQ 0301, sampling is required by the standard.",
            [_make_chunk(norm=True, text="sampling is required by the standard per section 3.2")],
        )
        assert not result["partial_evidence"]

    def test_booklet_only_normative_not_partial(self):
        """Booklet-only fails outright (BLOCKED), not just partial."""
        result = validate_answer(
            "This sampling method is mandatory for all processes.",
            [_make_chunk(norm=False, booklet=True)],
        )
        assert not result["passed"]
        assert result["booklet_only"]
