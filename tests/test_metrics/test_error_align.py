"""Tests for bewer.metrics.error_align module."""

import pytest

from bewer.alignment import OpType
from bewer.metrics.alignment.error_align import ErrorAlign, ErrorAlign_


class TestErrorAlignExampleMetric:
    """Tests for ErrorAlign_ (ExampleMetric) class."""

    def test_perfect_match_counts(self, evaluation_perfect_match):
        """Test that a perfect match has zero edits and correct match count."""
        example = evaluation_perfect_match.examples[0]  # "hello world" vs "hello world"
        ea = example.metrics.error_align()
        assert ea.num_edits == 0
        assert ea.num_substitutions == 0
        assert ea.num_insertions == 0
        assert ea.num_deletions == 0
        assert ea.num_matches == 2

    def test_substitution(self, sample_evaluation):
        """Test substitution detection."""
        # "the quick brown fox" vs "the quick brown dog"
        example = sample_evaluation.examples[1]
        ea = example.metrics.error_align()
        assert ea.num_substitutions == 1
        assert ea.num_insertions == 0
        assert ea.num_deletions == 0
        assert ea.num_matches == 3

    def test_deletion(self, sample_evaluation):
        """Test deletion detection."""
        # "testing one two three" vs "testing one two"
        example = sample_evaluation.examples[2]
        ea = example.metrics.error_align()
        assert ea.num_deletions == 1
        assert ea.num_substitutions == 0
        assert ea.num_insertions == 0
        assert ea.num_matches == 3

    def test_num_edits_is_sum(self, sample_evaluation):
        """Test that num_edits equals sum of substitutions, insertions, and deletions."""
        for example in sample_evaluation.examples:
            ea = example.metrics.error_align()
            assert ea.num_edits == ea.num_substitutions + ea.num_insertions + ea.num_deletions

    def test_insertion(self, empty_evaluation):
        """Test insertion detection."""
        empty_evaluation.add("hello", "hello world")
        example = empty_evaluation.examples[0]
        ea = example.metrics.error_align()
        assert ea.num_insertions == 1
        assert ea.num_matches == 1

    def test_complete_mismatch(self, evaluation_with_errors):
        """Test complete mismatch."""
        # "hello" vs "goodbye"
        example = evaluation_with_errors.examples[0]
        ea = example.metrics.error_align()
        assert ea.num_edits > 0
        assert ea.num_matches == 0


class TestErrorAlignAlignment:
    """Tests for the alignment object returned by ErrorAlign."""

    def test_alignment_returns_alignment_type(self, sample_evaluation):
        """Test that alignment returns an Alignment object."""
        from bewer.alignment import Alignment

        example = sample_evaluation.examples[0]
        ea = example.metrics.error_align()
        assert isinstance(ea.alignment, Alignment)

    def test_alignment_op_types(self, sample_evaluation):
        """Test that ops have correct types for a substitution case."""
        # "the quick brown fox" vs "the quick brown dog"
        example = sample_evaluation.examples[1]
        ea = example.metrics.error_align()
        types = [op.type for op in ea.alignment]
        assert types.count(OpType.MATCH) == 3
        assert types.count(OpType.SUBSTITUTE) == 1

    def test_alignment_op_content_substitution(self, sample_evaluation):
        """Test that substitution op has correct ref and hyp values."""
        example = sample_evaluation.examples[1]
        ea = example.metrics.error_align()
        sub_ops = [op for op in ea.alignment if op.type == OpType.SUBSTITUTE]
        assert len(sub_ops) == 1
        assert sub_ops[0].ref == "fox"
        assert sub_ops[0].hyp == "dog"

    def test_alignment_op_content_deletion(self, sample_evaluation):
        """Test that deletion op has correct ref and None hyp."""
        example = sample_evaluation.examples[2]
        ea = example.metrics.error_align()
        del_ops = [op for op in ea.alignment if op.type == OpType.DELETE]
        assert len(del_ops) == 1
        assert del_ops[0].ref == "three"
        assert del_ops[0].hyp is None

    def test_alignment_op_content_match(self, evaluation_perfect_match):
        """Test that match ops have equal ref and hyp."""
        example = evaluation_perfect_match.examples[0]
        ea = example.metrics.error_align()
        for op in ea.alignment:
            assert op.type == OpType.MATCH
            assert op.ref == op.hyp

    def test_alignment_ref_token_idx_sequential(self, sample_evaluation):
        """Test that ref_token_idx is sequential for non-insertion ops."""
        example = sample_evaluation.examples[1]
        ea = example.metrics.error_align()
        ref_indices = [op.ref_token_idx for op in ea.alignment if op.ref_token_idx is not None]
        assert ref_indices == list(range(len(ref_indices)))

    def test_alignment_ref_span(self, sample_evaluation):
        """Test that ref_span correctly maps back to the reference text."""
        example = sample_evaluation.examples[1]
        ea = example.metrics.error_align()
        ref_text = example.ref.standardized
        for op in ea.alignment:
            if op.ref_span is not None and op.ref is not None:
                assert ref_text[op.ref_span] == op.ref

    def test_alignment_hyp_span(self, sample_evaluation):
        """Test that hyp_span correctly maps back to the hypothesis text."""
        example = sample_evaluation.examples[1]
        ea = example.metrics.error_align()
        hyp_text = example.hyp.standardized
        for op in ea.alignment:
            if op.hyp_span is not None and op.hyp is not None:
                assert hyp_text[op.hyp_span] == op.hyp


class TestErrorAlignNormalization:
    """Tests for selecting the normalizer, including the identity ``none`` normalizer."""

    def test_default_normalizer(self, sample_evaluation):
        """The default normalizer is selected unless another is requested."""
        example = sample_evaluation.examples[0]
        ea = example.metrics.error_align()
        assert ea.parent_metric.normalizer == "default"

    def test_none_normalizer(self, sample_evaluation):
        """normalizer="none" can be selected."""
        example = sample_evaluation.examples[0]
        ea = example.metrics.error_align(normalizer="none")
        assert ea.parent_metric.normalizer == "none"

    def test_normalized_does_not_change_edit_counts(self, sample_evaluation):
        """Test that normalization does not change the edit counts for ASCII-only text."""
        example = sample_evaluation.examples[1]
        ea_norm = example.metrics.error_align()
        ea_no_norm = example.metrics.error_align(normalizer="none")
        assert ea_norm.num_edits == ea_no_norm.num_edits
        assert ea_norm.num_matches == ea_no_norm.num_matches


class TestErrorAlignEvaluationNormalizer:
    """Tests that ErrorAlign uses the evaluation normalizer for alignment."""

    def test_diacritic_match_normalized(self, empty_evaluation):
        """Diacritics that the evaluation normalizer removes should match, not substitute."""
        empty_evaluation.add("café", "cafe")
        example = empty_evaluation.examples[0]
        ea = example.metrics.error_align()
        assert ea.num_matches == 1
        assert ea.num_substitutions == 0
        assert ea.num_edits == 0

    def test_diacritic_match_agrees_with_wer(self, empty_evaluation):
        """ErrorAlign with the default normalizer should agree with WER on diacritic inputs."""
        empty_evaluation.add("café", "cafe")
        example = empty_evaluation.examples[0]
        wer = example.metrics.wer()
        ea = example.metrics.error_align()
        assert ea.num_edits == 0
        assert wer.value == 0.0

    def test_case_difference_none_normalizer_is_substitution(self, empty_evaluation):
        """With normalizer="none", case differences are substitutions (no normalization during alignment)."""
        empty_evaluation.add("Hello World", "hello world")
        example = empty_evaluation.examples[0]
        ea = example.metrics.error_align(normalizer="none")
        assert ea.num_substitutions == 2
        assert ea.num_matches == 0

    def test_case_difference_default_normalizer_is_match(self, empty_evaluation):
        """With the default normalizer, case differences should match (lowercase normalizer)."""
        empty_evaluation.add("Hello World", "hello world")
        example = empty_evaluation.examples[0]
        ea = example.metrics.error_align()
        assert ea.num_matches == 2
        assert ea.num_substitutions == 0

    def test_cascading_diacritic_misalignment(self, empty_evaluation):
        """Multiple diacritic words should match correctly, not cascade into substitutions."""
        empty_evaluation.add("café résumé naïve hôtel", "hotel cafe resume naive")
        example = empty_evaluation.examples[0]
        ea = example.metrics.error_align()
        assert ea.num_matches == 3
        assert ea.num_substitutions == 0
        assert ea.num_edits == 2  # word reordering: insert + delete

    def test_length_changing_normalizer_does_not_crash(self, empty_evaluation):
        """Tokens whose normalization changes length (ß -> ss) should not crash."""
        empty_evaluation.add("Straße", "Strasse")
        example = empty_evaluation.examples[0]
        with pytest.warns(UserWarning, match="not length-preserving"):
            ea = example.metrics.error_align()
            assert ea.num_edits == 1  # ß -> ss is not length-preserving, falls back to basic_normalizer
            assert ea.num_substitutions == 1

    def test_none_normalizer_output_preserves_original(self, empty_evaluation):
        """With normalizer="none", output ops should contain original (unnormalized) text."""
        empty_evaluation.add("café", "cafe")
        example = empty_evaluation.examples[0]
        ea = example.metrics.error_align(normalizer="none")
        for op in ea.alignment:
            if op.ref is not None:
                assert op.ref == "café"
            if op.hyp is not None:
                assert op.hyp == "cafe"


class TestErrorAlignEvaluationMetric:
    """Tests for ErrorAlign (evaluation-level Metric) class."""

    def test_all_examples_computed(self, sample_evaluation):
        """Test that error_align can be computed for all examples."""
        for example in sample_evaluation.examples:
            ea = example.metrics.error_align()
            assert ea.num_edits + ea.num_matches > 0

    def test_perfect_match_evaluation(self, evaluation_perfect_match):
        """Test ErrorAlign on a evaluation with all perfect matches."""
        for example in evaluation_perfect_match.examples:
            ea = example.metrics.error_align()
            assert ea.num_edits == 0
            assert ea.num_matches > 0

    def test_empty_evaluation(self, empty_evaluation):
        """Test ErrorAlign on empty evaluation has no examples."""
        assert len(empty_evaluation.examples) == 0


class TestErrorAlignMetricAttributes:
    """Tests for ErrorAlign metric attributes."""

    def test_short_name(self, sample_evaluation):
        """Test ErrorAlign short_name."""
        ea = sample_evaluation.metrics.error_align()
        assert ea.short_name_base == "EA"

    def test_long_name(self, sample_evaluation):
        """Test ErrorAlign long_name."""
        ea = sample_evaluation.metrics.error_align()
        assert ea.long_name_base == "Error Alignment"

    def test_description(self, sample_evaluation):
        """Test ErrorAlign has description."""
        ea = sample_evaluation.metrics.error_align()
        assert len(ea.description) > 0

    def test_example_cls(self, sample_evaluation):
        """Test ErrorAlign has example_cls set."""
        ea = sample_evaluation.metrics.error_align()
        assert ea.example_cls == ErrorAlign_


class TestErrorAlignMetricValues:
    """Tests for ErrorAlign metric_values method."""

    def test_example_metric_values_main(self):
        """Test that alignment is the main metric on ErrorAlign_."""
        values = ErrorAlign_.metric_values()
        assert values["main"] == "alignment"

    def test_example_metric_values_other(self):
        """Test that edit counts are other metrics on ErrorAlign_."""
        values = ErrorAlign_.metric_values()
        other = values["other"]
        assert "num_substitutions" in other
        assert "num_insertions" in other
        assert "num_deletions" in other
        assert "num_edits" in other
        assert "num_matches" in other

    def test_evaluation_metric_has_no_main(self):
        """Test that ErrorAlign (evaluation-level) has no main metric."""
        values = ErrorAlign.metric_values()
        assert values["main"] is None
