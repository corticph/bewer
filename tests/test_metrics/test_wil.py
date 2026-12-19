"""Tests for bewer.metrics.general.wil module."""

import pytest

from bewer.core.evaluation import Evaluation
from bewer.metrics.general.wil import WIL, WIL_


@pytest.fixture
def evaluation_empty_texts():
    """Evaluation with empty reference and/or hypothesis edge cases."""
    evaluation = Evaluation()
    evaluation.add("", "silence")  # empty ref, non-empty hyp
    evaluation.add("hello", "")  # non-empty ref, empty hyp
    evaluation.add("", "")  # both empty
    return evaluation


class TestWILExampleMetric:
    """Tests for WIL_ (ExampleMetric) class."""

    def test_value_perfect_match(self, evaluation_perfect_match):
        """Test WIL value is 0 for perfect match."""
        example = evaluation_perfect_match.examples[0]
        wil = example.metrics.wil()
        assert wil.value == 0.0

    def test_value_with_substitution(self, sample_evaluation):
        """Test WIL value with a substitution."""
        # 1 - 0.5625 = 0.4375
        example = sample_evaluation.examples[1]
        wil = example.metrics.wil()
        assert wil.value == 0.4375

    def test_value_with_deletion(self, sample_evaluation):
        """Test WIL value with a deletion."""
        # 1 - 0.75 = 0.25
        example = sample_evaluation.examples[2]
        wil = example.metrics.wil()
        assert wil.value == 0.25

    def test_value_complete_mismatch(self, evaluation_with_errors):
        """Test WIL value for complete mismatch."""
        # "hello" vs "goodbye" - 0 matches = 1.0
        example = evaluation_with_errors.examples[0]
        wil = example.metrics.wil()
        assert wil.value == 1.0

    def test_value_empty_ref(self, evaluation_empty_texts):
        """Test WIL value is 1 when the reference is empty and the hypothesis is not."""
        example = evaluation_empty_texts.examples[0]
        wil = example.metrics.wil()
        assert wil.value == 1.0

    def test_value_empty_hyp(self, evaluation_empty_texts):
        """Test WIL value is 1 when the hypothesis is empty and the reference is not."""
        example = evaluation_empty_texts.examples[1]
        wil = example.metrics.wil()
        assert wil.value == 1.0

    def test_value_both_empty(self, evaluation_empty_texts):
        """Test WIL value is 0 when both texts are empty."""
        example = evaluation_empty_texts.examples[2]
        wil = example.metrics.wil()
        assert wil.value == 0.0


class TestWILIdentity:
    """Tests for the WIL + WIP = 1 identity."""

    def test_identity_example_level(self, sample_evaluation, evaluation_with_errors, evaluation_empty_texts):
        """Test example-level WIL is 1 minus example-level WIP."""
        for evaluation in (sample_evaluation, evaluation_with_errors, evaluation_empty_texts):
            for example in evaluation.examples:
                wil = example.metrics.wil()
                wip = example.metrics.wip()
                assert wil.value == pytest.approx(1.0 - wip.value)

    def test_identity_evaluation_level(self, sample_evaluation, evaluation_with_errors, evaluation_empty_texts):
        """Test evaluation-level WIL is 1 minus evaluation-level WIP."""
        for evaluation in (sample_evaluation, evaluation_with_errors, evaluation_empty_texts):
            wil = evaluation.metrics.wil()
            wip = evaluation.metrics.wip()
            assert wil.value == pytest.approx(1.0 - wip.value)

    def test_shared_params(self, sample_evaluation):
        """Test that WIL forwards its params and pipeline to the borrowed WIP metric."""
        wil = sample_evaluation.metrics.wil(normalizer="none")
        wip = wil._wip
        assert wip.normalizer == "none"
        assert wip.pipeline == wil.pipeline

    def test_borrowed_wip_is_cached(self, sample_evaluation):
        """Test that repeated WIL requests share the same borrowed WIP instance."""
        wil = sample_evaluation.metrics.wil()
        assert wil._wip is sample_evaluation.metrics.wip()
        assert wil._wip is sample_evaluation.metrics.wil()._wip


class TestWILEvaluationMetric:
    """Tests for WIL (evaluation-level Metric) class."""

    def test_value_calculation(self, sample_evaluation):
        """Test evaluation-level WIL value."""
        # 1 - (8/10) * (8/9), matching jiwer's corpus-level WIL
        wil = sample_evaluation.metrics.wil()
        assert wil.value == pytest.approx(1.0 - (8 / 10) * (8 / 9))

    def test_value_perfect_match_evaluation(self, evaluation_perfect_match):
        """Test WIL is 0 for evaluation with all perfect matches."""
        wil = evaluation_perfect_match.metrics.wil()
        assert wil.value == 0.0

    def test_empty_evaluation(self, empty_evaluation):
        """Test WIL on empty evaluation follows the both-empty convention."""
        wil = empty_evaluation.metrics.wil()
        assert wil.value == 0.0

    def test_value_bounds(self, sample_evaluation, evaluation_with_errors, evaluation_perfect_match):
        """Test WIL never exceeds 1."""
        for evaluation in (sample_evaluation, evaluation_with_errors, evaluation_perfect_match):
            assert 0.0 <= evaluation.metrics.wil().value <= 1.0


class TestWILMetricAttributes:
    """Tests for WIL metric attributes."""

    def test_short_name(self, sample_evaluation):
        """Test WIL short_name."""
        wil = sample_evaluation.metrics.wil()
        assert wil.short_name_base == "WIL"

    def test_long_name(self, sample_evaluation):
        """Test WIL long_name."""
        wil = sample_evaluation.metrics.wil()
        assert wil.long_name_base == "Word Information Lost"

    def test_description(self, sample_evaluation):
        """Test WIL has description."""
        wil = sample_evaluation.metrics.wil()
        assert len(wil.description) > 0

    def test_example_cls(self, sample_evaluation):
        """Test WIL has example_cls set."""
        wil = sample_evaluation.metrics.wil()
        assert wil.example_cls == WIL_


class TestWILMetricValues:
    """Tests for WIL metric_values method."""

    def test_metric_values_main(self):
        """Test that value is the main metric."""
        values = WIL.metric_values()
        assert values["main"] == "value"

    def test_metric_values_other(self):
        """Test that WIL has no other values besides the main one."""
        values = WIL.metric_values()
        assert values["other"] == []

    def test_example_metric_values(self):
        """Test WIL_ metric_values."""
        values = WIL_.metric_values()
        assert values["main"] == "value"
        assert values["other"] == []
