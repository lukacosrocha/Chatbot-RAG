"""
Unit tests for ChunkMetadata, source classification, and new metadata features.
"""

import pytest

from app.chunking.metadata import (
    ChunkMetadata,
    SourceGroup,
    SourceType,
    classify_file,
    extract_section_heading,
    make_chunk_preview,
)


class TestClassifyFile:
    """Test that filenames are classified correctly."""

    def test_norm_main(self):
        m = classify_file("NORM_CDQ0301_Main_Management_of_Characteristics.pdf")
        assert m.source_group == SourceGroup.NORM.value
        assert m.source_type == SourceType.MAIN.value
        assert m.is_normative

    def test_norm_attachment_with_number(self):
        m = classify_file("NORM_CDQ0301_Attachment_07_Roles.pdf")
        assert m.source_group == SourceGroup.NORM.value
        assert m.source_type == SourceType.ATTACHMENT.value
        assert m.attachment_number == 7
        assert m.is_normative

    def test_norm_attachment_xlsx(self):
        m = classify_file("NORM_CDQ0301_Attachment_03_Tables.xlsx")
        assert m.source_type == SourceType.ATTACHMENT.value
        assert m.attachment_number == 3

    def test_supp_booklet(self):
        m = classify_file("SUPP_Booklet_02_SPC_Formulas.pdf")
        assert m.source_group == SourceGroup.SUPP.value
        assert m.source_type == SourceType.BOOKLET.value
        assert m.booklet_number == 2
        assert m.is_support_only

    def test_unknown_file(self):
        m = classify_file("random_notes.txt")
        assert m.source_type == SourceType.UNKNOWN.value
        assert m.source_group == SourceGroup.SUPP.value  # safe default

    def test_case_insensitive(self):
        m = classify_file("norm_cdq0301_main_something.PDF")
        assert m.source_type == SourceType.MAIN.value


class TestChunkMetadata:
    """Test metadata serialisation, properties, and new fields."""

    def test_roundtrip(self):
        m = ChunkMetadata(
            filename="test.pdf",
            source_group=SourceGroup.NORM.value,
            source_type=SourceType.ATTACHMENT.value,
            page_number=5,
            attachment_number=2,
            chunk_index=3,
        )
        d = m.to_dict()
        restored = ChunkMetadata.from_dict(d)
        assert restored.filename == "test.pdf"
        assert restored.page_number == 5
        assert restored.attachment_number == 2
        assert restored.chunk_index == 3
        assert restored.is_normative

    def test_none_handling(self):
        """ChromaDB cannot store None; verify dict conversion handles it."""
        m = ChunkMetadata(filename="x.pdf")
        d = m.to_dict()
        assert d["page_number"] == ""  # None → empty string
        restored = ChunkMetadata.from_dict(d)
        assert restored.page_number is None  # empty string → None

    def test_citation_label(self):
        m = ChunkMetadata(
            filename="NORM_CDQ0301_Attachment_01.pdf",
            source_group=SourceGroup.NORM.value,
            source_type=SourceType.ATTACHMENT.value,
            page_number=12,
        )
        label = m.citation_label
        assert "[NORM]" in label
        assert "p.12" in label

    def test_is_booklet_property(self):
        m = ChunkMetadata(
            filename="SUPP_Booklet_01.pdf",
            source_group=SourceGroup.SUPP.value,
            source_type=SourceType.BOOKLET.value,
        )
        assert m.is_booklet
        assert m.is_support_only
        assert not m.is_normative

    def test_heading_in_citation(self):
        m = ChunkMetadata(
            filename="NORM_CDQ0301_Main.pdf",
            source_group=SourceGroup.NORM.value,
            heading="Management of Characteristics",
        )
        assert "Management of Characteristics" in m.citation_label

    def test_chunk_preview_in_citation_with_preview(self):
        m = ChunkMetadata(
            filename="test.pdf",
            chunk_preview="The sampling plan defines criteria for...",
        )
        result = m.citation_with_preview
        assert "The sampling plan defines" in result
        assert "↳" in result

    def test_roundtrip_with_new_fields(self):
        m = ChunkMetadata(
            filename="test.pdf",
            heading="SPC Requirements",
            chunk_preview="Cpk short-term must...",
        )
        d = m.to_dict()
        restored = ChunkMetadata.from_dict(d)
        assert restored.heading == "SPC Requirements"
        assert restored.chunk_preview == "Cpk short-term must..."


class TestSectionHeadingExtraction:
    """Test section/heading detection from text blocks."""

    def test_numeric_section(self):
        text = "3.2 Management of Special Characteristics\nThis section describes..."
        sec, heading = extract_section_heading(text)
        assert sec == "3.2"
        assert "Management" in heading

    def test_subsection(self):
        text = "4.1.3 Statistical Process Control\nSPC is used for..."
        sec, heading = extract_section_heading(text)
        assert sec == "4.1.3"
        assert "Statistical" in heading

    def test_no_heading(self):
        text = "Some regular paragraph text without section numbers."
        sec, heading = extract_section_heading(text)
        assert sec is None
        assert heading is None

    def test_attachment_heading(self):
        text = "Attachment 3: Roles and Responsibilities\nThis attachment..."
        sec, heading = extract_section_heading(text)
        assert "3" in sec
        assert "Roles" in heading


class TestMakeChunkPreview:
    """Test chunk preview generation."""

    def test_short_text(self):
        assert make_chunk_preview("Hello world") == "Hello world"

    def test_truncation(self):
        long_text = "word " * 100
        preview = make_chunk_preview(long_text, max_len=50)
        assert len(preview) <= 55  # max_len + ellipsis + some slack
        assert preview.endswith("…")

    def test_newlines_removed(self):
        text = "line one\nline two\nline three"
        preview = make_chunk_preview(text)
        assert "\n" not in preview
