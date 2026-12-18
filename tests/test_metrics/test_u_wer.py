"""Tests for the U-WER (u_wer) metric."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.metrics.key_term.u_wer import UWER, UWER_


def _medical_evaluation():
    """A mixed evaluation over a single-token and a multi-token vocabulary term."""
    evaluation = Evaluation(
        config=get_config("base").clone().add_vocabulary(Vocabulary("medical", terms=["blood pressure", "fox"]))
    )
    evaluation.add(ref="the fox jumps", hyp="the dog jumps")  # substitution of a vocab token
    evaluation.add(ref="hello there", hyp="the man hello there")  # two non-vocab insertions
    evaluation.add(ref="hello", hyp="blood pressure hello")  # full multi-token term inserted
    evaluation.add(ref="hello", hyp="blood hello")  # partial term insert
    return evaluation


class TestUWERExampleMetric:
    """Tests for UWER_ (ExampleMetric) values."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_substitution_of_vocab_token(self, evaluation):
        """A vocab-token substitution leaves U-WER at zero errors."""
        u_wer = evaluation.examples[0].metrics.u_wer(vocab="medical")
        assert u_wer.num_unbiased_edits == 0
        assert u_wer.num_unbiased_ref_tokens == 2
        assert u_wer.value == 0.0

    def test_non_vocab_insertions(self, evaluation):
        """Non-vocab insertions count as unbiased errors."""
        u_wer = evaluation.examples[1].metrics.u_wer(vocab="medical")
        assert u_wer.num_unbiased_edits == 2
        assert u_wer.num_unbiased_ref_tokens == 2
        assert u_wer.value == 1.0

    def test_inserted_term_occurrence(self, evaluation):
        """A fully inserted term does not touch the unbiased side."""
        u_wer = evaluation.examples[2].metrics.u_wer(vocab="medical")
        assert u_wer.num_unbiased_edits == 0
        assert u_wer.num_unbiased_ref_tokens == 1
        assert u_wer.value == 0.0

    def test_partial_term_insert_unbiased(self, evaluation):
        """Occurrence semantics: a partial term insert is an unbiased error."""
        u_wer = evaluation.examples[3].metrics.u_wer(vocab="medical")
        assert u_wer.num_unbiased_edits == 1
        assert u_wer.num_unbiased_ref_tokens == 1
        assert u_wer.value == 1.0

    def test_substitution_of_non_vocab_token(self):
        """A non-vocab substitution counts as an unbiased error."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(ref="the dog house", hyp="the cat house")
        u_wer = evaluation.examples[0].metrics.u_wer(vocab="animals")
        assert u_wer.num_unbiased_edits == 1
        assert u_wer.num_unbiased_ref_tokens == 3
        assert u_wer.value == 1 / 3


class TestUWERZeroDenominators:
    """Tests for the empty-denominator convention (mirrors plain WER)."""

    def test_empty_ref_returns_num_unbiased_edits(self):
        """With no non-vocab reference tokens, the value is the raw unbiased-error count."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("medical", terms=["blood pressure"]))
        )
        evaluation.add(ref="", hyp="hello world")
        u_wer = evaluation.examples[0].metrics.u_wer(vocab="medical")
        assert u_wer.num_unbiased_ref_tokens == 0
        assert u_wer.value == float(u_wer.num_unbiased_edits) == 2.0


class TestUWEREvaluationMetric:
    """Tests for UWER (evaluation-level Metric) aggregation."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_num_unbiased_edits_aggregates(self, evaluation):
        """Evaluation num_unbiased_edits sums the example-level values."""
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        assert u_wer.num_unbiased_edits == 3
        expected = sum(ex.metrics.u_wer(vocab="medical").num_unbiased_edits for ex in evaluation.examples)
        assert u_wer.num_unbiased_edits == expected

    def test_num_unbiased_ref_tokens_aggregates(self, evaluation):
        """Evaluation num_unbiased_ref_tokens sums the example-level values."""
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        assert u_wer.num_unbiased_ref_tokens == 6
        expected = sum(ex.metrics.u_wer(vocab="medical").num_unbiased_ref_tokens for ex in evaluation.examples)
        assert u_wer.num_unbiased_ref_tokens == expected

    def test_value_calculation(self, evaluation):
        """Value is num_unbiased_edits over num_unbiased_ref_tokens."""
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        assert u_wer.value == u_wer.num_unbiased_edits / u_wer.num_unbiased_ref_tokens == 0.5

    def test_empty_evaluation(self):
        """An empty evaluation yields zero errors and zero length."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        u_wer = evaluation.metrics.u_wer(vocab="animals")
        assert u_wer.num_unbiased_ref_tokens == 0
        assert u_wer.num_unbiased_edits == 0


class TestUWERSplitOfWER:
    """Tests that U-WER pairs with B-WER into an exact split of plain WER."""

    def test_edits_split_wer(self):
        """U-WER + B-WER edits equal plain WER edits."""
        evaluation = _medical_evaluation()
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        wer = evaluation.metrics.wer()
        assert u_wer.num_unbiased_edits + b_wer.num_biased_edits == wer.num_edits
        assert u_wer.num_unbiased_ref_tokens + b_wer.num_biased_ref_tokens == wer.ref_length


class TestUWERMetricAttributes:
    """Tests for UWER metric attributes."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_short_name(self, evaluation):
        """UWER reports its registered display name."""
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        assert u_wer.short_name_base == "U-WER"

    def test_long_name(self, evaluation):
        """UWER reports its long display name."""
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        assert u_wer.long_name_base == "Unbiased Word Error Rate"

    def test_description(self, evaluation):
        """UWER has a non-empty description."""
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        assert len(u_wer.description) > 0

    def test_example_cls(self, evaluation):
        """UWER's example_cls is UWER_."""
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        assert u_wer.example_cls == UWER_


class TestUWERMetricValues:
    """Tests for UWER.metric_values() introspection."""

    def test_metric_values_main(self):
        """Value is the main metric value."""
        values = UWER.metric_values()
        assert values["main"] == "value"

    def test_metric_values_other(self):
        """num_unbiased_edits and num_unbiased_ref_tokens are other metric values."""
        values = UWER.metric_values()
        assert "num_unbiased_edits" in values["other"]
        assert "num_unbiased_ref_tokens" in values["other"]

    def test_example_metric_values(self):
        """UWER_ value: main value; num_unbiased_edits/num_unbiased_ref_tokens are other values."""
        values = UWER_.metric_values()
        assert values["main"] == "value"
        assert "num_unbiased_edits" in values["other"]
        assert "num_unbiased_ref_tokens" in values["other"]


class TestUWERParameters:
    """Tests for UWER parameter validation."""

    def test_missing_required_vocab(self):
        """Construction fails without the required vocab parameter."""
        evaluation = _medical_evaluation()
        with pytest.raises(ValueError, match="vocab"):
            evaluation.metrics.u_wer()

    def test_unknown_vocab(self):
        """Construction fails for a vocabulary not attached to the evaluation."""
        evaluation = _medical_evaluation()
        with pytest.raises(ValueError, match="Vocabulary 'animals' not found"):
            evaluation.metrics.u_wer(vocab="animals")

    def test_allow_subset_matches_not_supported(self):
        """The KTR-family subset-matching knob does not apply to UWER."""
        evaluation = _medical_evaluation()
        with pytest.raises(ValueError, match=r"Unknown parameter.*allow_subset_matches"):
            evaluation.metrics.u_wer(vocab="medical", allow_subset_matches=True)
