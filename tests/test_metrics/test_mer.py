"""Tests for bewer.metrics.general.mer module."""

import pytest

from bewer.core.evaluation import Evaluation
from bewer.metrics.general.mer import MER, MER_


@pytest.fixture
def evaluation_insertions():
    """Evaluation with insertion-heavy hypotheses, where MER diverges from WER."""
    evaluation = Evaluation()
    evaluation.add("hello", "hello there friend")  # 2 insertions: WER 2.0, MER 2/3
    evaluation.add("hello world", "hello there world")  # 1 insertion: WER 0.5, MER 1/3
    return evaluation


@pytest.fixture
def evaluation_empty_texts():
    """Evaluation with empty reference and/or hypothesis edge cases."""
    evaluation = Evaluation()
    evaluation.add("", "silence")  # empty ref, non-empty hyp
    evaluation.add("hello", "")  # non-empty ref, empty hyp
    evaluation.add("", "")  # both empty
    return evaluation


class TestMERExampleMetric:
    """Tests for MER_ (ExampleMetric) class."""

    def test_num_edits_perfect_match(self, evaluation_perfect_match):
        """Test num_edits is 0 for perfect match."""
        example = evaluation_perfect_match.examples[0]
        mer = example.metrics.mer()
        assert mer.num_edits == 0

    def test_num_edits_with_errors(self, sample_evaluation):
        """Test num_edits counts errors correctly."""
        # "the quick brown fox" vs "the quick brown dog" - 1 substitution
        example = sample_evaluation.examples[1]
        mer = example.metrics.mer()
        assert mer.num_edits == 1

    def test_num_edits_deletion(self, sample_evaluation):
        """Test num_edits counts deletions."""
        # "testing one two three" vs "testing one two" - 1 deletion
        example = sample_evaluation.examples[2]
        mer = example.metrics.mer()
        assert mer.num_edits == 1

    def test_num_matches_perfect_match(self, sample_evaluation):
        """Test num_matches returns matched token count."""
        # "hello world" - 2 matched tokens
        example = sample_evaluation.examples[0]
        mer = example.metrics.mer()
        assert mer.num_matches == 2

    def test_num_matches_with_substitution(self, sample_evaluation):
        """Test num_matches excludes substituted tokens."""
        # "the quick brown fox" vs "the quick brown dog" - 3 matches
        example = sample_evaluation.examples[1]
        mer = example.metrics.mer()
        assert mer.num_matches == 3

    def test_value_perfect_match(self, evaluation_perfect_match):
        """Test MER value is 0 for perfect match."""
        example = evaluation_perfect_match.examples[0]
        mer = example.metrics.mer()
        assert mer.value == 0.0

    def test_value_with_substitution(self, sample_evaluation):
        """Test MER value with a substitution."""
        # 1 edit / (1 edit + 3 matches) = 0.25
        example = sample_evaluation.examples[1]
        mer = example.metrics.mer()
        assert mer.value == 0.25

    def test_value_with_deletion(self, sample_evaluation):
        """Test MER value with a deletion."""
        # 1 edit / (1 edit + 3 matches) = 0.25
        example = sample_evaluation.examples[2]
        mer = example.metrics.mer()
        assert mer.value == 0.25

    def test_value_complete_mismatch(self, evaluation_with_errors):
        """Test MER value for complete mismatch."""
        # "hello" vs "goodbye" - 0 matches, 1 substitution = 1.0
        example = evaluation_with_errors.examples[0]
        mer = example.metrics.mer()
        assert mer.value == 1.0

    def test_value_with_insertions(self, evaluation_insertions):
        """Test MER value counts insertions in the denominator, unlike WER."""
        # "hello" vs "hello there friend" - 2 insertions: 2 / (2 + 1) = 2/3
        example = evaluation_insertions.examples[0]
        mer = example.metrics.mer()
        assert mer.value == pytest.approx(2 / 3)
        # WER exceeds 1 here while MER cannot
        assert example.metrics.wer().value == 2.0

    def test_value_empty_ref(self, evaluation_empty_texts):
        """Test MER value is 1 when the reference is empty and the hypothesis is not."""
        example = evaluation_empty_texts.examples[0]
        mer = example.metrics.mer()
        assert mer.value == 1.0

    def test_value_empty_hyp(self, evaluation_empty_texts):
        """Test MER value is 1 when the hypothesis is empty and the reference is not."""
        example = evaluation_empty_texts.examples[1]
        mer = example.metrics.mer()
        assert mer.value == 1.0

    def test_value_both_empty(self, evaluation_empty_texts):
        """Test MER value is 0 when both texts are empty."""
        example = evaluation_empty_texts.examples[2]
        mer = example.metrics.mer()
        assert mer.value == 0.0


class TestMEREvaluationMetric:
    """Tests for MER (evaluation-level Metric) class."""

    def test_num_edits_aggregates(self, sample_evaluation):
        """Test that evaluation num_edits aggregates example values."""
        mer = sample_evaluation.metrics.mer()
        expected = sum(ex.metrics.mer().num_edits for ex in sample_evaluation.examples)
        assert mer.num_edits == expected

    def test_num_matches_aggregates(self, sample_evaluation):
        """Test that evaluation num_matches aggregates example values."""
        mer = sample_evaluation.metrics.mer()
        expected = sum(ex.metrics.mer().num_matches for ex in sample_evaluation.examples)
        assert mer.num_matches == expected

    def test_value_calculation(self, sample_evaluation):
        """Test evaluation-level MER value is the ratio of summed counts."""
        # 2 edits / (2 edits + 8 matches) = 0.2, matching jiwer's corpus-level MER
        mer = sample_evaluation.metrics.mer()
        assert mer.value == 0.2
        assert mer.value == mer.num_edits / (mer.num_edits + mer.num_matches)

    def test_value_is_micro_averaged(self, sample_evaluation):
        """Test evaluation MER is not the mean of example MER values."""
        mer = sample_evaluation.metrics.mer()
        example_mean = sum(ex.metrics.mer().value for ex in sample_evaluation.examples) / len(
            sample_evaluation.examples
        )
        assert mer.value != example_mean

    def test_value_perfect_match_evaluation(self, evaluation_perfect_match):
        """Test MER is 0 for evaluation with all perfect matches."""
        mer = evaluation_perfect_match.metrics.mer()
        assert mer.value == 0.0

    def test_empty_evaluation(self, empty_evaluation):
        """Test MER on empty evaluation."""
        mer = empty_evaluation.metrics.mer()
        assert mer.num_edits == 0
        assert mer.num_matches == 0
        assert mer.value == 0.0

    def test_value_matches_wer_identity(self, sample_evaluation):
        """Test MER equals the WER-based identity num_edits / (ref_length + insertions)."""
        mer = sample_evaluation.metrics.mer()
        wer = sample_evaluation.metrics.wer()
        num_insertions = sum(ex.metrics.levenshtein().num_insertions for ex in sample_evaluation.examples)
        assert mer.value == pytest.approx(wer.num_edits / (wer.ref_length + num_insertions))


class TestMERNoneNormalizer:
    """Tests for MER with normalizer="none" (standardized tokens)."""

    def test_value_unnormalized(self, sample_evaluation):
        """Test MER value with unnormalized tokens."""
        mer = sample_evaluation.metrics.mer(normalizer="none")
        expected = sum(ex.metrics.mer(normalizer="none").num_edits for ex in sample_evaluation.examples)
        matches = sum(ex.metrics.mer(normalizer="none").num_matches for ex in sample_evaluation.examples)
        assert mer.num_edits == expected
        assert mer.num_matches == matches
        assert mer.value == expected / (expected + matches)


class TestMERMetricAttributes:
    """Tests for MER metric attributes."""

    def test_short_name(self, sample_evaluation):
        """Test MER short_name."""
        mer = sample_evaluation.metrics.mer()
        assert mer.short_name_base == "MER"

    def test_long_name(self, sample_evaluation):
        """Test MER long_name."""
        mer = sample_evaluation.metrics.mer()
        assert mer.long_name_base == "Match Error Rate"

    def test_description(self, sample_evaluation):
        """Test MER has description."""
        mer = sample_evaluation.metrics.mer()
        assert len(mer.description) > 0

    def test_example_cls(self, sample_evaluation):
        """Test MER has example_cls set."""
        mer = sample_evaluation.metrics.mer()
        assert mer.example_cls == MER_


class TestMERMetricValues:
    """Tests for MER metric_values method."""

    def test_metric_values_main(self):
        """Test that value is the main metric."""
        values = MER.metric_values()
        assert values["main"] == "value"

    def test_metric_values_other(self):
        """Test that num_edits and num_matches are other metrics."""
        values = MER.metric_values()
        assert "num_edits" in values["other"]
        assert "num_matches" in values["other"]

    def test_example_metric_values(self):
        """Test MER_ metric_values."""
        values = MER_.metric_values()
        assert values["main"] == "value"
        assert "num_edits" in values["other"]
        assert "num_matches" in values["other"]
