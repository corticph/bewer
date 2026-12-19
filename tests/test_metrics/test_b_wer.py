"""Tests for the B-WER (b_wer) metric."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.metrics.key_term.b_wer import BWER, BWER_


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


class TestBWERExampleMetric:
    """Tests for BWER_ (ExampleMetric) values."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_substitution_of_vocab_token(self, evaluation):
        """B-WER counts a substituted vocab token: 1 error over 1 vocab ref token."""
        b_wer = evaluation.examples[0].metrics.b_wer(vocab="medical")
        assert b_wer.num_biased_edits == 1
        assert b_wer.num_biased_ref_tokens == 1
        assert b_wer.value == 1.0

    def test_non_vocab_insertions(self, evaluation):
        """Non-vocab insertions leave B-WER at zero, with an empty denominator."""
        b_wer = evaluation.examples[1].metrics.b_wer(vocab="medical")
        assert b_wer.num_biased_edits == 0
        assert b_wer.num_biased_ref_tokens == 0

    def test_inserted_term_occurrence(self, evaluation):
        """A fully inserted term gives zero-denominator B-WER: value equals the error count."""
        b_wer = evaluation.examples[2].metrics.b_wer(vocab="medical")
        assert b_wer.num_biased_edits == 2
        assert b_wer.num_biased_ref_tokens == 0
        assert b_wer.value == 2.0

    def test_partial_term_insert_unbiased(self, evaluation):
        """Occurrence semantics: a partial term insert is not a biased error."""
        b_wer = evaluation.examples[3].metrics.b_wer(vocab="medical")
        assert b_wer.num_biased_edits == 0

    def test_deletion_of_vocab_token(self):
        """B-WER counts a deleted vocab token."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(ref="the fox jumps", hyp="the jumps")
        b_wer = evaluation.examples[0].metrics.b_wer(vocab="animals")
        assert b_wer.num_biased_edits == 1
        assert b_wer.num_biased_ref_tokens == 1
        assert b_wer.value == 1.0

    def test_perfect_match(self):
        """No errors on a perfect match of a multi-token term."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("medical", terms=["blood pressure"]))
        )
        evaluation.add(ref="blood pressure is normal", hyp="blood pressure is normal")
        b_wer = evaluation.examples[0].metrics.b_wer(vocab="medical")
        assert b_wer.num_biased_edits == 0
        assert b_wer.num_biased_ref_tokens == 2
        assert b_wer.value == 0.0


class TestBWERZeroDenominators:
    """Tests for the empty-denominator convention (mirrors plain WER)."""

    def test_empty_ref_returns_num_biased_edits(self):
        """With no biased reference tokens, the value is the raw biased-error count."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("medical", terms=["blood pressure"]))
        )
        evaluation.add(ref="", hyp="blood pressure")
        b_wer = evaluation.examples[0].metrics.b_wer(vocab="medical")
        assert b_wer.num_biased_ref_tokens == 0
        assert b_wer.value == float(b_wer.num_biased_edits) == 2.0


class TestBWEREvaluationMetric:
    """Tests for BWER (evaluation-level Metric) aggregation."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_num_biased_edits_aggregates(self, evaluation):
        """Evaluation num_biased_edits sums the example-level values."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        assert b_wer.num_biased_edits == 3
        expected = sum(ex.metrics.b_wer(vocab="medical").num_biased_edits for ex in evaluation.examples)
        assert b_wer.num_biased_edits == expected

    def test_num_biased_ref_tokens_aggregates(self, evaluation):
        """Evaluation num_biased_ref_tokens sums the example-level values."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        assert b_wer.num_biased_ref_tokens == 1
        expected = sum(ex.metrics.b_wer(vocab="medical").num_biased_ref_tokens for ex in evaluation.examples)
        assert b_wer.num_biased_ref_tokens == expected

    def test_value_calculation(self, evaluation):
        """Value is num_biased_edits over num_biased_ref_tokens."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        assert b_wer.value == b_wer.num_biased_edits / b_wer.num_biased_ref_tokens == 3.0

    def test_empty_evaluation(self):
        """An empty evaluation yields zero errors and zero length."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.metrics.b_wer(vocab="animals")
        b_wer = evaluation.metrics.b_wer(vocab="animals")
        assert b_wer.num_biased_ref_tokens == 0
        assert b_wer.num_biased_edits == 0


class TestBWERSplitOfWER:
    """Tests that B-WER and U-WER together form an exact split of plain WER."""

    def test_edits_split_wer(self):
        """B-WER + U-WER edits equal plain WER edits."""
        evaluation = _medical_evaluation()
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        wer = evaluation.metrics.wer()
        assert b_wer.num_biased_edits + u_wer.num_unbiased_edits == wer.num_edits
        assert b_wer.num_biased_ref_tokens + u_wer.num_unbiased_ref_tokens == wer.ref_length


class TestBWERMetricAttributes:
    """Tests for BWER metric attributes."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_short_name(self, evaluation):
        """BWER reports its registered display name."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        assert b_wer.short_name_base == "B-WER"

    def test_long_name(self, evaluation):
        """BWER reports its long display name."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        assert b_wer.long_name_base == "Biased Word Error Rate"

    def test_description(self, evaluation):
        """BWER has a non-empty description."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        assert len(b_wer.description) > 0

    def test_example_cls(self, evaluation):
        """BWER's example_cls is BWER_."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        assert b_wer.example_cls == BWER_


class TestBWERMetricValues:
    """Tests for BWER.metric_values() introspection."""

    def test_metric_values_main(self):
        """Value is the main metric value."""
        values = BWER.metric_values()
        assert values["main"] == "value"

    def test_metric_values_other(self):
        """num_biased_edits and num_biased_ref_tokens are other metric values."""
        values = BWER.metric_values()
        assert "num_biased_edits" in values["other"]
        assert "num_biased_ref_tokens" in values["other"]

    def test_example_metric_values(self):
        """BWER_ value: main value; num_biased_edits/num_biased_ref_tokens are other values."""
        values = BWER_.metric_values()
        assert values["main"] == "value"
        assert "num_biased_edits" in values["other"]
        assert "num_biased_ref_tokens" in values["other"]


class TestBWERParameters:
    """Tests for BWER parameter validation."""

    def test_missing_required_vocab(self):
        """Construction fails without the required vocab parameter."""
        evaluation = _medical_evaluation()
        with pytest.raises(ValueError, match="vocab"):
            evaluation.metrics.b_wer()

    def test_unknown_vocab(self):
        """Construction fails for a vocabulary not attached to the evaluation."""
        evaluation = _medical_evaluation()
        with pytest.raises(ValueError, match="Vocabulary 'animals' not found"):
            evaluation.metrics.b_wer(vocab="animals")

    def test_allow_subset_matches_not_supported(self):
        """The KTR-family subset-matching knob does not apply to BWER."""
        evaluation = _medical_evaluation()
        with pytest.raises(ValueError, match=r"Unknown parameter.*allow_subset_matches"):
            evaluation.metrics.b_wer(vocab="medical", allow_subset_matches=True)
