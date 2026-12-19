"""Tests for the private _BUWEROutcomes metric shared by B-WER and U-WER."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.metrics.base import METRIC_REGISTRY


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


class TestBUWEROutcomesAttribution:
    """Tests for _BUWEROutcomes_ (ExampleMetric) attribution under occurrence semantics."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_substitution_of_vocab_token(self, evaluation):
        """Substituted vocab token: biased error plus biased denominator."""
        stats = evaluation.examples[0].metrics._bu_wer_outcomes(vocab="medical")
        assert stats.num_biased_edits == 1
        assert stats.num_unbiased_edits == 0
        assert stats.num_biased_ref_tokens == 1
        assert stats.num_unbiased_ref_tokens == 2

    def test_non_vocab_insertions(self, evaluation):
        """Inserted non-vocab words: unbiased errors, no reference-side counts."""
        stats = evaluation.examples[1].metrics._bu_wer_outcomes(vocab="medical")
        assert stats.num_biased_edits == 0
        assert stats.num_unbiased_edits == 2
        assert stats.num_biased_ref_tokens == 0
        assert stats.num_unbiased_ref_tokens == 2

    def test_inserted_term_occurrence(self, evaluation):
        """A fully inserted multi-token term: every insert is a biased error."""
        stats = evaluation.examples[2].metrics._bu_wer_outcomes(vocab="medical")
        assert stats.num_biased_edits == 2
        assert stats.num_unbiased_edits == 0
        assert stats.num_biased_ref_tokens == 0
        assert stats.num_unbiased_ref_tokens == 1

    def test_partial_term_insert_is_not_biased(self, evaluation):
        """A partial term insert is unbiased: tokens count only within a full match."""
        stats = evaluation.examples[3].metrics._bu_wer_outcomes(vocab="medical")
        assert stats.num_biased_edits == 0
        assert stats.num_unbiased_edits == 1
        assert stats.num_biased_ref_tokens == 0
        assert stats.num_unbiased_ref_tokens == 1

    def test_deletion_of_vocab_token(self):
        """Deleted vocab token: biased error plus biased denominator."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(ref="the fox jumps", hyp="the jumps")
        stats = evaluation.examples[0].metrics._bu_wer_outcomes(vocab="animals")
        assert stats.num_biased_edits == 1
        assert stats.num_unbiased_edits == 0
        assert stats.num_biased_ref_tokens == 1
        assert stats.num_unbiased_ref_tokens == 2

    def test_substitution_of_non_vocab_token(self):
        """Substituted non-vocab token: unbiased error plus unbiased denominator."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(ref="the dog house", hyp="the cat house")
        stats = evaluation.examples[0].metrics._bu_wer_outcomes(vocab="animals")
        assert stats.num_biased_edits == 0
        assert stats.num_unbiased_edits == 1
        assert stats.num_biased_ref_tokens == 0
        assert stats.num_unbiased_ref_tokens == 3

    def test_perfect_match_attribution(self):
        """Perfect match of a multi-token term: biased denominator, no errors."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("medical", terms=["blood pressure"]))
        )
        evaluation.add(ref="blood pressure is normal", hyp="blood pressure is normal")
        stats = evaluation.examples[0].metrics._bu_wer_outcomes(vocab="medical")
        assert stats.num_biased_edits == 0
        assert stats.num_unbiased_edits == 0
        assert stats.num_biased_ref_tokens == 2
        assert stats.num_unbiased_ref_tokens == 2

    def test_empty_reference(self):
        """Empty reference: all inserts land on the unbiased side, zero denominators."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(ref="", hyp="hello world")
        stats = evaluation.examples[0].metrics._bu_wer_outcomes(vocab="animals")
        assert stats.num_biased_edits == 0
        assert stats.num_unbiased_edits == 2
        assert stats.num_biased_ref_tokens == 0
        assert stats.num_unbiased_ref_tokens == 0


class TestBUWEROutcomesDecomposition:
    """Tests that B/U statistics always form an exact split of plain WER."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_exact_split_of_wer(self, evaluation):
        """Biased + unbiased errors equal WER edits; denominators equal reference length."""
        stats = evaluation.metrics._bu_wer_outcomes(vocab="medical")
        wer = evaluation.metrics.wer()
        assert stats.num_biased_edits + stats.num_unbiased_edits == wer.num_edits
        assert stats.num_biased_ref_tokens + stats.num_unbiased_ref_tokens == wer.ref_length


class TestBUWEROutcomesEvaluationMetric:
    """Tests for the evaluation-level _BUWEROutcomes aggregation."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_aggregates_examples(self, evaluation):
        """Evaluation totals are the sum of example-level statistics."""
        stats = evaluation.metrics._bu_wer_outcomes(vocab="medical")
        expected = [
            sum(ex.metrics._bu_wer_outcomes(vocab="medical").num_biased_edits for ex in evaluation.examples),
            sum(ex.metrics._bu_wer_outcomes(vocab="medical").num_unbiased_edits for ex in evaluation.examples),
            sum(ex.metrics._bu_wer_outcomes(vocab="medical").num_biased_ref_tokens for ex in evaluation.examples),
            sum(ex.metrics._bu_wer_outcomes(vocab="medical").num_unbiased_ref_tokens for ex in evaluation.examples),
        ]
        assert (
            [
                stats.num_biased_edits,
                stats.num_unbiased_edits,
                stats.num_biased_ref_tokens,
                stats.num_unbiased_ref_tokens,
            ]
            == expected
            == [3, 3, 1, 6]
        )

    def test_empty_evaluation(self):
        """Statistics on an empty evaluation are zero."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.metrics._bu_wer_outcomes(vocab="animals")
        stats = evaluation.metrics._bu_wer_outcomes(vocab="animals")
        assert stats.num_biased_edits == 0
        assert stats.num_unbiased_edits == 0
        assert stats.num_biased_ref_tokens == 0
        assert stats.num_unbiased_ref_tokens == 0


class TestBUWEROutcomesIsPrivate:
    """Tests that _BUWEROutcomes is hidden from the public metric listing."""

    def test_not_in_list_metrics(self):
        """_bu_wer_outcomes is not visible in the default (non-private) metric listing."""
        public_names = [name for name in METRIC_REGISTRY.metric_classes if not name.startswith("_")]
        assert "_bu_wer_outcomes" not in public_names

    def test_visible_with_show_private(self):
        """_bu_wer_outcomes is present in the registry when private metrics are included."""
        assert "_bu_wer_outcomes" in METRIC_REGISTRY.metric_classes


class TestBUWEROutcomesSharing:
    """Tests that B-WER and U-WER share the same _BUWEROutcomes instance for identical params."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_b_wer_and_u_wer_share_instance(self, evaluation):
        """BWER and UWER with identical params share the same _BUWEROutcomes instance."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        u_wer = evaluation.metrics.u_wer(vocab="medical")
        assert b_wer._bu_wer_outcomes is u_wer._bu_wer_outcomes

    def test_different_vocabs_different_instances(self):
        """Different vocab params produce different _BUWEROutcomes instances."""
        config = get_config("base").clone()
        config = config.add_vocabulary(Vocabulary("animals", terms=["fox"]))
        config = config.add_vocabulary(Vocabulary("verbs", terms=["jumps"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="the fox jumps", hyp="the fox jumps")
        assert (
            evaluation.metrics.b_wer(vocab="animals")._bu_wer_outcomes
            is not evaluation.metrics.b_wer(vocab="verbs")._bu_wer_outcomes
        )

    def test_different_normalizer_different_instances(self, evaluation):
        """Different normalizers produce different _BUWEROutcomes instances."""
        norm = evaluation.metrics.b_wer(vocab="medical")
        unnorm = evaluation.metrics.b_wer(vocab="medical", normalizer="none")
        assert norm._bu_wer_outcomes is not unnorm._bu_wer_outcomes

    def test_instance_is_cached(self, evaluation):
        """Accessing _bu_wer_outcomes twice on the same metric returns the identical object."""
        b_wer = evaluation.metrics.b_wer(vocab="medical")
        assert b_wer._bu_wer_outcomes is b_wer._bu_wer_outcomes


class TestBUWEROutcomesParameters:
    """Tests for _BUWEROutcomes parameter validation."""

    @pytest.fixture
    def evaluation(self):
        return _medical_evaluation()

    def test_missing_required_vocab(self, evaluation):
        """Metric construction fails without the required vocab parameter."""
        with pytest.raises(ValueError, match="vocab"):
            evaluation.metrics._bu_wer_outcomes()

    def test_unknown_vocab(self, evaluation):
        """Metric construction fails for a vocabulary not attached to the evaluation."""
        with pytest.raises(ValueError, match="Vocabulary 'animals' not found"):
            evaluation.metrics._bu_wer_outcomes(vocab="animals")
