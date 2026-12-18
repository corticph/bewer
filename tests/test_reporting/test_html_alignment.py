"""Tests for bewer.reporting.html.alignment module."""

from html import escape
from unittest.mock import Mock

import pytest

from bewer.alignment import Alignment, Op, OpType
from bewer.reporting.html.alignment import (
    _eliminate_newlines,
    _escape_and_nbsp,
    format_alignment_op_html,
    format_delete_op_html,
    format_insert_op_html,
    format_match_op_html,
    format_substitute_op_html,
    generate_alignment_html_lines,
    get_html_padding,
)
from bewer.reporting.html.color_schemes import HTMLDefaultAlignmentColors


class TestGetHtmlPadding:
    """Tests for get_html_padding function."""

    def test_get_html_padding_returns_string(self):
        """Test that get_html_padding returns a string."""
        result = get_html_padding(5)
        assert isinstance(result, str)

    def test_get_html_padding_correct_length(self):
        """Test that padding has correct number of nbsp entities."""
        result = get_html_padding(5)
        assert result.count("&nbsp;") == 5

    def test_get_html_padding_zero_length(self):
        """Test padding with zero length."""
        result = get_html_padding(0)
        assert result.count("&nbsp;") == 0

    def test_get_html_padding_contains_color(self):
        """Test that padding contains background-color style."""
        result = get_html_padding(3)
        assert "background-color" in result
        assert HTMLDefaultAlignmentColors.PAD in result

    def test_get_html_padding_is_wrapped_in_span(self):
        """Test that padding is wrapped in a span element."""
        result = get_html_padding(3)
        assert result.startswith("<span")
        assert result.endswith("</span>")

    def test_get_html_padding_uses_custom_color_scheme(self):
        """Test that padding uses custom color scheme."""

        class CustomColorScheme(HTMLDefaultAlignmentColors):
            PAD = "#123456"

        result = get_html_padding(2, color_scheme=CustomColorScheme)
        assert "#123456" in result


class TestFormatMatchOpHtml:
    """Tests for format_match_op_html function."""

    def test_format_match_op_html_returns_tuple(self):
        """Test that format_match_op_html returns a tuple of (ref_str, hyp_str, length)."""
        op = Op(type=OpType.MATCH, ref="hello", hyp="hello")
        ref_str, hyp_str, length = format_match_op_html(op)
        assert isinstance(ref_str, str)
        assert isinstance(hyp_str, str)
        assert isinstance(length, int)

    def test_format_match_op_html_equal_length(self):
        """Test match op with equal length ref and hyp."""
        op = Op(type=OpType.MATCH, ref="test", hyp="test")
        ref_str, hyp_str, length = format_match_op_html(op)
        assert length == 4
        assert escape("test") in ref_str
        assert escape("test") in hyp_str

    def test_format_match_op_html_ref_shorter(self):
        """Test match op where ref is shorter."""
        op = Op(type=OpType.MATCH, ref="hi", hyp="HI!")
        ref_str, hyp_str, length = format_match_op_html(op)
        assert length == 3
        assert "&nbsp;" in ref_str  # Contains padding

    def test_format_match_op_html_hyp_shorter(self):
        """Test match op where hyp is shorter."""
        op = Op(type=OpType.MATCH, ref="HELLO", hyp="hi")
        ref_str, hyp_str, length = format_match_op_html(op)
        assert length == 5
        assert "&nbsp;" in hyp_str  # Contains padding

    def test_format_match_op_html_uses_match_color(self):
        """Test that match op uses MATCH color."""
        op = Op(type=OpType.MATCH, ref="test", hyp="test")
        ref_str, hyp_str, _ = format_match_op_html(op)
        assert HTMLDefaultAlignmentColors.MATCH in ref_str
        assert HTMLDefaultAlignmentColors.MATCH in hyp_str

    def test_format_match_op_html_escapes_html_characters(self):
        """Test that HTML characters are properly escaped."""
        op = Op(type=OpType.MATCH, ref="<div>", hyp="<div>")
        ref_str, hyp_str, _ = format_match_op_html(op)
        assert "&lt;div&gt;" in ref_str
        assert "&lt;div&gt;" in hyp_str
        assert "<div>" not in ref_str  # Should not contain unescaped HTML


class TestFormatSubstituteOpHtml:
    """Tests for format_substitute_op_html function."""

    def test_format_substitute_op_html_returns_tuple(self):
        """Test that format_substitute_op_html returns a tuple."""
        op = Op(type=OpType.SUBSTITUTE, ref="cat", hyp="dog")
        ref_str, hyp_str, length = format_substitute_op_html(op)
        assert isinstance(ref_str, str)
        assert isinstance(hyp_str, str)
        assert isinstance(length, int)

    def test_format_substitute_op_html_equal_length(self):
        """Test substitute op with equal length tokens."""
        op = Op(type=OpType.SUBSTITUTE, ref="cat", hyp="dog")
        ref_str, hyp_str, length = format_substitute_op_html(op)
        assert length == 3
        assert escape("cat") in ref_str
        assert escape("dog") in hyp_str

    def test_format_substitute_op_html_ref_longer(self):
        """Test substitute op where ref is longer."""
        op = Op(type=OpType.SUBSTITUTE, ref="hello", hyp="hi")
        ref_str, hyp_str, length = format_substitute_op_html(op)
        assert length == 5
        assert "&nbsp;" in hyp_str  # Contains padding

    def test_format_substitute_op_html_hyp_longer(self):
        """Test substitute op where hyp is longer."""
        op = Op(type=OpType.SUBSTITUTE, ref="hi", hyp="hello")
        ref_str, hyp_str, length = format_substitute_op_html(op)
        assert length == 5
        assert "&nbsp;" in ref_str  # Contains padding

    def test_format_substitute_op_html_uses_sub_color(self):
        """Test that substitute op uses SUB color."""
        op = Op(type=OpType.SUBSTITUTE, ref="cat", hyp="dog")
        ref_str, hyp_str, _ = format_substitute_op_html(op)
        assert HTMLDefaultAlignmentColors.SUB in ref_str
        assert HTMLDefaultAlignmentColors.SUB in hyp_str


class TestFormatInsertOpHtml:
    """Tests for format_insert_op_html function."""

    def test_format_insert_op_html_returns_tuple(self):
        """Test that format_insert_op_html returns a tuple."""
        op = Op(type=OpType.INSERT, ref=None, hyp="inserted")
        ref_str, hyp_str, length = format_insert_op_html(op)
        assert isinstance(ref_str, str)
        assert isinstance(hyp_str, str)
        assert isinstance(length, int)

    def test_format_insert_op_html_ref_is_padding(self):
        """Test that ref is padding for insert op."""
        op = Op(type=OpType.INSERT, ref=None, hyp="new")
        ref_str, hyp_str, length = format_insert_op_html(op)
        assert length == 3
        assert "&nbsp;" in ref_str  # Ref should be padding
        assert escape("new") in hyp_str

    def test_format_insert_op_html_uses_insert_color(self):
        """Test that insert op uses INS color."""
        op = Op(type=OpType.INSERT, ref=None, hyp="new")
        ref_str, hyp_str, _ = format_insert_op_html(op)
        assert HTMLDefaultAlignmentColors.INS in hyp_str


class TestFormatDeleteOpHtml:
    """Tests for format_delete_op_html function."""

    def test_format_delete_op_html_returns_tuple(self):
        """Test that format_delete_op_html returns a tuple."""
        op = Op(type=OpType.DELETE, ref="deleted", hyp=None)
        ref_str, hyp_str, length = format_delete_op_html(op)
        assert isinstance(ref_str, str)
        assert isinstance(hyp_str, str)
        assert isinstance(length, int)

    def test_format_delete_op_html_hyp_is_padding(self):
        """Test that hyp is padding for delete op."""
        op = Op(type=OpType.DELETE, ref="old", hyp=None)
        ref_str, hyp_str, length = format_delete_op_html(op)
        assert length == 3
        assert escape("old") in ref_str
        assert "&nbsp;" in hyp_str  # Hyp should be padding

    def test_format_delete_op_html_uses_delete_color(self):
        """Test that delete op uses DEL color."""
        op = Op(type=OpType.DELETE, ref="old", hyp=None)
        ref_str, hyp_str, _ = format_delete_op_html(op)
        assert HTMLDefaultAlignmentColors.DEL in ref_str


class TestFormatAlignmentOpHtml:
    """Tests for format_alignment_op_html dispatch function."""

    def test_format_alignment_op_html_match(self):
        """Test format_alignment_op_html dispatches to match handler."""
        op = Op(type=OpType.MATCH, ref="test", hyp="test")
        ref_str, hyp_str, _ = format_alignment_op_html(op)
        assert escape("test") in ref_str
        assert escape("test") in hyp_str

    def test_format_alignment_op_html_substitute(self):
        """Test format_alignment_op_html dispatches to substitute handler."""
        op = Op(type=OpType.SUBSTITUTE, ref="dog", hyp="doggy")
        ref_str, hyp_str, length = format_alignment_op_html(op)
        assert length == 5
        assert escape("dog") in ref_str
        assert escape("doggy") in hyp_str

    def test_format_alignment_op_html_insert(self):
        """Test format_alignment_op_html dispatches to insert handler."""
        op = Op(type=OpType.INSERT, ref=None, hyp="new")
        ref_str, hyp_str, _ = format_alignment_op_html(op)
        assert "&nbsp;" in ref_str
        assert escape("new") in hyp_str

    def test_format_alignment_op_html_delete(self):
        """Test format_alignment_op_html dispatches to delete handler."""
        op = Op(type=OpType.DELETE, ref="old", hyp=None)
        ref_str, hyp_str, _ = format_alignment_op_html(op)
        assert escape("old") in ref_str
        assert "&nbsp;" in hyp_str

    def test_format_alignment_op_html_invalid_type_raises(self):
        """Test that invalid operation type raises ValueError."""
        # Create an op with invalid type (not one of the OpType values)
        op = Op(type=OpType.MATCH, ref="test", hyp="test")
        op.type = "INVALID"  # Override with invalid type

        with pytest.raises(ValueError, match="Unknown operation type"):
            format_alignment_op_html(op)


class TestGenerateAlignmentHtmlLines:
    """Tests for generate_alignment_html_lines function."""

    def _create_mock_example(self):
        """Helper to create a mock example with keywords and vocabs attributes."""
        mock_example = Mock()
        mock_example.keywords = None
        mock_example.vocabs = set()
        return mock_example

    def test_generate_alignment_html_lines_returns_list_of_tuples(self):
        """Test that generate_alignment_html_lines returns a list of tuples."""
        ops = [Op(type=OpType.MATCH, ref="test", hyp="test")]
        alignment = Alignment(ops, src=self._create_mock_example())
        result = generate_alignment_html_lines(alignment)
        assert isinstance(result, list)
        assert all(isinstance(item, tuple) for item in result)
        assert all(len(item) == 2 for item in result)

    def test_generate_alignment_html_lines_simple_alignment(self):
        """Test with a simple alignment."""
        ops = [
            Op(type=OpType.MATCH, ref="hello", hyp="hello"),
            Op(type=OpType.MATCH, ref="world", hyp="world"),
        ]
        alignment = Alignment(ops, src=self._create_mock_example())
        result = generate_alignment_html_lines(alignment)
        assert len(result) >= 1
        ref_line, hyp_line = result[0]
        assert "hello" in ref_line
        assert "world" in ref_line

    def test_generate_alignment_html_lines_all_op_types(self):
        """Test with all operation types."""
        ops = [
            Op(type=OpType.MATCH, ref="the", hyp="the"),
            Op(type=OpType.SUBSTITUTE, ref="cat", hyp="dog"),
            Op(type=OpType.INSERT, ref=None, hyp="big"),
            Op(type=OpType.DELETE, ref="sat", hyp=None),
        ]
        alignment = Alignment(ops, src=self._create_mock_example())
        result = generate_alignment_html_lines(alignment)
        assert len(result) >= 1
        ref_line, hyp_line = result[0]

        # Check that all operations are present
        assert "the" in ref_line
        assert "cat" in ref_line
        assert "sat" in ref_line
        assert "the" in hyp_line
        assert "dog" in hyp_line
        assert "big" in hyp_line

    def test_generate_alignment_html_lines_wraps_long_lines(self):
        """Test that long alignments wrap across multiple lines."""
        # Create a long alignment that should wrap
        ops = [Op(type=OpType.MATCH, ref=f"word{i}", hyp=f"word{i}") for i in range(20)]
        alignment = Alignment(ops, src=self._create_mock_example())
        result = generate_alignment_html_lines(alignment, max_line_length=30)

        # Should have multiple lines
        assert len(result) > 1

    def test_generate_alignment_html_lines_empty_alignment(self):
        """Test with empty alignment."""
        alignment = Alignment(src=self._create_mock_example())
        result = generate_alignment_html_lines(alignment)
        assert len(result) == 1  # Should have at least one line even if empty

    def test_generate_alignment_html_lines_handles_right_partial(self):
        """Test that right partial tokens are handled correctly."""
        ops = [
            Op(type=OpType.MATCH, ref="test", hyp="test", hyp_right_partial=True),
            Op(type=OpType.MATCH, ref="ing", hyp="ing"),
        ]
        alignment = Alignment(ops, src=self._create_mock_example())
        result = generate_alignment_html_lines(alignment)
        assert len(result) >= 1

        # Right partial should have different spacing
        _, hyp_line = result[0]
        assert "test" in hyp_line
        assert "ing" in hyp_line

    def test_generate_alignment_html_lines_uses_color_scheme(self):
        """Test that custom color scheme is used."""

        class CustomColorScheme(HTMLDefaultAlignmentColors):
            MATCH = "#custom123"

        ops = [Op(type=OpType.MATCH, ref="test", hyp="test")]
        alignment = Alignment(ops, src=self._create_mock_example())
        result = generate_alignment_html_lines(alignment, color_scheme=CustomColorScheme)

        ref_line, _ = result[0]
        assert "#custom123" in ref_line

    def test_generate_alignment_html_lines_escapes_html(self):
        """Test that HTML characters are properly escaped."""
        ops = [Op(type=OpType.MATCH, ref="<script>", hyp="<script>")]
        alignment = Alignment(ops, src=self._create_mock_example())
        result = generate_alignment_html_lines(alignment)

        ref_line, hyp_line = result[0]
        assert "&lt;script&gt;" in ref_line
        assert "&lt;script&gt;" in hyp_line
        assert "<script>" not in ref_line


class TestEliminateNewlines:
    """Tests for _eliminate_newlines function."""

    def test_no_newlines(self):
        """Text without newlines is unchanged."""
        assert _eliminate_newlines("Hello, world!") == "Hello, world!"

    def test_single_newline_no_adjacent_ws(self):
        """Newline with no adjacent whitespace is replaced with a space."""
        assert _eliminate_newlines("Hello,\nWorld") == "Hello, World"

    def test_newline_with_trailing_space(self):
        """Newline preceded by a space is removed."""
        assert _eliminate_newlines("Hello, \nWorld") == "Hello, World"

    def test_newline_with_leading_space(self):
        """Newline followed by a space is removed."""
        assert _eliminate_newlines("Hello,\n World") == "Hello, World"

    def test_double_newline(self):
        """Two consecutive newlines each become a space (no adjacent non-newline ws)."""
        assert _eliminate_newlines("Hello,\n\nWorld") == "Hello,  World"

    def test_newline_between_spaces(self):
        """Newline between spaces is removed."""
        assert _eliminate_newlines("Hello, \n World") == "Hello,  World"

    def test_empty_string(self):
        """Empty string returns empty."""
        assert _eliminate_newlines("") == ""

    def test_only_newlines(self):
        """Multiple newlines with no adjacent non-newline whitespace become spaces."""
        assert _eliminate_newlines("\n\n\n") == "   "


class TestEscapeAndNbsp:
    """Tests for _escape_and_nbsp function."""

    def test_plain_text(self):
        """Plain text is escaped but otherwise unchanged."""
        assert _escape_and_nbsp("Hello") == "Hello"

    def test_spaces_become_nbsp(self):
        """Spaces are converted to &nbsp; entities."""
        assert _escape_and_nbsp("Hello, world") == "Hello,&nbsp;world"

    def test_html_escaping(self):
        """HTML special characters are escaped."""
        assert _escape_and_nbsp("<script>") == "&lt;script&gt;"

    def test_combined(self):
        """HTML escaping and space conversion work together."""
        assert _escape_and_nbsp("a < b & c > d") == "a&nbsp;&lt;&nbsp;b&nbsp;&amp;&nbsp;c&nbsp;&gt;&nbsp;d"


class TestSurfaceFormRendering:
    """Tests for surface form rendering in generate_alignment_html_lines."""

    def _create_evaluation(self):
        """Create a evaluation with punctuation and mixed case for surface testing."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("Hello, world! This is a test.", "Hello, world! This was test.")
        return ds

    def test_surface_shows_standardized_form(self):
        """Surface mode shows the standardized (cased) form, not normalized (lowercase)."""
        ds = self._create_evaluation()
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        ref_text = " ".join(ref for ref, _ in result)
        assert "Hello" in ref_text
        assert "This" in ref_text

    def test_normalized_shows_lowercased_form(self):
        """Normalized mode (default) shows the lowercased form."""
        ds = self._create_evaluation()
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment)
        ref_text = " ".join(ref for ref, _ in result)
        assert "hello" in ref_text
        assert "Hello" not in ref_text

    def test_surface_includes_inter_token_punctuation(self):
        """Surface mode includes punctuation between tokens."""
        ds = self._create_evaluation()
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        ref_text = " ".join(ref for ref, _ in result)
        assert "," in ref_text
        assert "!" in ref_text

    def test_normalized_omits_inter_token_punctuation(self):
        """Normalized mode does not include inter-token punctuation."""
        ds = self._create_evaluation()
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment)
        ref_text = " ".join(ref for ref, _ in result)
        assert "," not in ref_text
        assert "!" not in ref_text

    def test_surface_with_newlines(self):
        """Surface mode eliminates newlines in inter-token content."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("Hello,\nworld!", "Hello,\nworld!")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        all_html = " ".join(ref for ref, _ in result) + " ".join(hyp for _, hyp in result)
        assert "\n" not in all_html

    def test_surface_fallback_without_src(self):
        """Surface mode falls back to normalized when alignment.src is None."""
        ops = [Op(type=OpType.MATCH, ref="hello", hyp="hello")]
        alignment = Alignment(ops, src=Mock(vocabs=set()))
        result = generate_alignment_html_lines(alignment, normalized=False)
        assert len(result) >= 1
        ref_text = result[0][0]
        assert "hello" in ref_text

    def test_surface_error_align_includes_punctuation(self):
        """Surface mode works with error_align alignments and includes punctuation."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("Hello, world! Bye.", "Hello, world! Bye.")
        alignment = ds.examples[0].metrics.error_align().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        ref_text = " ".join(ref for ref, _ in result)
        assert "," in ref_text
        assert "!" in ref_text

    def test_surface_same_op_types_and_colors(self):
        """Surface mode uses the same op type colors as normalized mode."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("the cat", "the dog")
        alignment = ds.examples[0].metrics.levenshtein().alignment

        norm_result = generate_alignment_html_lines(alignment)
        surf_result = generate_alignment_html_lines(alignment, normalized=False)

        norm_html = " ".join(ref for ref, _ in norm_result)
        surf_html = " ".join(ref for ref, _ in surf_result)

        assert HTMLDefaultAlignmentColors.MATCH in norm_html
        assert HTMLDefaultAlignmentColors.MATCH in surf_html
        assert HTMLDefaultAlignmentColors.SUB in norm_html
        assert HTMLDefaultAlignmentColors.SUB in surf_html

    def test_surface_format_text_overrides(self):
        """format_*_op_html functions accept ref_text/hyp_text overrides."""
        op = Op(type=OpType.MATCH, ref="hello", hyp="hello")
        ref_str, hyp_str, length = format_match_op_html(op, ref_text="Hello", hyp_text="Hello")
        assert "Hello" in ref_str
        assert "Hello" in hyp_str
        assert length == 5

        op = Op(type=OpType.SUBSTITUTE, ref="cat", hyp="dog")
        ref_str, hyp_str, length = format_substitute_op_html(op, ref_text="Cat", hyp_text="Dog")
        assert "Cat" in ref_str
        assert "Dog" in hyp_str

        op = Op(type=OpType.DELETE, ref="old", hyp=None)
        ref_str, _, length = format_delete_op_html(op, ref_text="Old")
        assert "Old" in ref_str
        assert length == 3

        op = Op(type=OpType.INSERT, ref=None, hyp="new")
        _, hyp_str, length = format_insert_op_html(op, hyp_text="New")
        assert "New" in hyp_str
        assert length == 3

    def test_surface_no_src_uses_op_text(self):
        """Without src, surface mode uses op.ref/op.hyp (same as normalized)."""
        ops = [Op(type=OpType.MATCH, ref="hello", hyp="hello")]
        alignment = Alignment(ops, src=Mock(vocabs=set()))
        norm_result = generate_alignment_html_lines(alignment, normalized=True)
        surf_result = generate_alignment_html_lines(alignment, normalized=False)
        assert norm_result == surf_result

    def test_surface_key_term_highlighting(self):
        """Key term highlighting works in surface mode when matches are passed."""
        from bewer import Vocabulary, get_config
        from bewer.core.evaluation import Evaluation
        from bewer.reporting.html.report import DEFAULT_REPORT_ALIGNMENT, _resolve_matches

        ds = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        ds.add("the quick brown fox", "the quick brown dog")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        matches = _resolve_matches(ds, DEFAULT_REPORT_ALIGNMENT)[0]
        result = generate_alignment_html_lines(alignment, key_term_matches=matches, normalized=False)
        ref_text = " ".join(ref for ref, _ in result)
        assert "kw" in ref_text


class TestPreSeparatorLineBreaking:
    """Tests that line breaks occur after inter-token separators, not before."""

    def test_separator_not_at_line_start(self):
        """Inter-token separator should not be the first thing on a new line."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("one two three four five six seven eight nine ten", "one two three four five six seven eight nine ten")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False, max_line_length=20)
        for ref_line, hyp_line in result:
            assert not ref_line.startswith("&nbsp;")
            assert not hyp_line.startswith('<span style="background-color:')

    def test_separator_attached_to_preceding_token(self):
        """Separator stays attached to the token it follows, not the next token."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("one two three", "one two three")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False, max_line_length=10)
        for ref_line, _ in result:
            assert not ref_line.startswith("&nbsp;")

    def test_no_trailing_separator(self):
        """Lines should not end with a trailing separator (pre-separator approach)."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("hello world", "hello world")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        ref_line = result[-1][0]
        assert not ref_line.endswith("&nbsp;")


class TestOneSidedOpInterTokenAlignment:
    """Tests that one-sided ops (INSERT/DELETE) align inter-token content correctly."""

    def test_delete_hyp_space_aligns_with_first_ref_gap(self):
        """For DELETE, the hyp inter-token space should align with the first ref gap."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("the old cat sat", "the cat sat")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        ref_html = result[0][0]
        hyp_html = result[0][1]

        # The hyp's real &nbsp; (not padding) should appear right after "the",
        # aligned with the ref's first space (before "old").
        assert "the</span>&nbsp;" in ref_html
        assert "the</span>&nbsp;" in hyp_html

    def test_insert_ref_space_aligns_with_first_hyp_gap(self):
        """For INSERT, the ref inter-token space should align with the first hyp gap."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("the cat sat", "the big cat sat")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        ref_html = result[0][0]
        hyp_html = result[0][1]

        # The ref's real &nbsp; should appear right after "the",
        # aligned with the hyp's first space (before "big").
        assert "the</span>&nbsp;" in ref_html
        assert "the</span>&nbsp;" in hyp_html

    def test_delete_second_ref_gap_has_padding_on_hyp(self):
        """For DELETE, the second ref inter-token gap should have padding on the hyp side."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("the old cat sat", "the cat sat")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        ref_html = result[0][0]
        hyp_html = result[0][1]

        # After "old" on the ref side, the separator should be a real &nbsp;.
        # After the padding (for "old") on the hyp side, the separator should be padding.
        # The hyp side should have: the + &nbsp; + PAD(3 for old) + PAD(1 for separator) + cat
        # i.e., padding background appears between the first &nbsp; and "cat"
        assert "background-color:" in hyp_html
        assert "background-color:" not in ref_html or "dc3545" in ref_html  # ref has red for delete, not padding

    def test_insert_second_hyp_gap_has_padding_on_ref(self):
        """For INSERT, the second hyp inter-token gap should have padding on the ref side."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("the cat sat", "the big cat sat")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        ref_html = result[0][0]
        hyp_html = result[0][1]

        # The ref side should have: the + &nbsp; + PAD(3 for big) + PAD(1 for separator) + cat
        assert "background-color:" in ref_html
        # The hyp side should have: the + &nbsp; + big + &nbsp; + cat (no padding for big)
        assert "17a2b8" in hyp_html  # teal color for insert

    def test_consecutive_deletes(self):
        """Consecutive DELETE ops handle inter-token content correctly."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("a b c d e", "a e")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        # Should produce valid output without errors
        assert len(result) >= 1

    def test_consecutive_inserts(self):
        """Consecutive INSERT ops handle inter-token content correctly."""
        from bewer.core.evaluation import Evaluation

        ds = Evaluation()
        ds.add("a e", "a b c d e")
        alignment = ds.examples[0].metrics.levenshtein().alignment
        result = generate_alignment_html_lines(alignment, normalized=False)
        assert len(result) >= 1
