"""Tests for bewer.metrics.key_term.key_term_fpr module."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.metrics.key_term.key_term_fpr import KeyTermFPR


def _evaluation(ref: str, hyp: str, terms: list[str], name: str = "vocab") -> Evaluation:
    config = get_config("base").clone().add_vocabulary(Vocabulary(name=name, terms=terms))
    evaluation = Evaluation(config=config)
    evaluation.add(ref=ref, hyp=hyp)
    return evaluation


class TestKeyTermFPRValidation:
    """KTFPR is only defined for partial_credit=True."""

    def test_partial_credit_false_raises(self):
        ds = _evaluation("the fox jumps", "the fox jumps", ["fox"])
        with pytest.raises(ValueError, match="partial_credit=True"):
            ds.metrics.key_term_fpr(vocab="vocab", partial_credit=False).value

    def test_unknown_vocab_raises(self):
        ds = Evaluation()
        ds.add(ref="hello", hyp="hello")
        with pytest.raises(ValueError, match="not found in evaluation config vocabularies"):
            ds.metrics.key_term_fpr(vocab="missing").value

    def test_default_partial_credit_is_true(self):
        ds = _evaluation("the fox jumps", "the fox jumps", ["fox"])
        # should not raise
        assert ds.metrics.key_term_fpr(vocab="vocab").value == pytest.approx(0.0)


class TestKeyTermFPRNoFalsePositives:
    """FPR is 0 when the hypothesis contains no spurious key term detections."""

    def test_correct_transcription(self):
        ds = _evaluation("the fox jumps", "the fox jumps", ["fox"])
        assert ds.metrics.key_term_fpr(vocab="vocab").value == pytest.approx(0.0)

    def test_fn_only_no_fp(self):
        # key term missed entirely — FP=0, FPR=0
        ds = _evaluation("the fox jumps", "the dog jumps", ["fox"])
        assert ds.metrics.key_term_fpr(vocab="vocab").value == pytest.approx(0.0)


class TestKeyTermFPRWithFalsePositives:
    """FPR > 0 when hypothesis inserts spurious key term tokens."""

    def test_single_token_insertion(self):
        # ref="the jumps" (2 tokens), hyp="the fox jumps" — fox inserted
        # FP=1, N_R=2 → FPR=0.5
        ds = _evaluation("the jumps", "the fox jumps", ["fox"])
        fpr = ds.metrics.key_term_fpr(vocab="vocab")
        assert fpr.num_fp == 1
        assert fpr.num_ref_tokens == 2
        assert fpr.value == pytest.approx(0.5)

    def test_multitoken_insertion(self):
        # ref="the levels" (2 tokens), hyp="the blood sugar levels" — 2-token term inserted
        # partial-credit FP=2, N_R=2 → FPR=1.0
        ds = _evaluation("the levels", "the blood sugar levels", ["blood sugar"])
        fpr = ds.metrics.key_term_fpr(vocab="vocab")
        assert fpr.num_fp == 2
        assert fpr.num_ref_tokens == 2
        assert fpr.value == pytest.approx(1.0)

    def test_fp_correctly_transcribed_not_counted(self):
        # Only mismatched hyp positions count as FP.
        # ref="the fox jumps", hyp="the fox fox jumps" — second fox is an insertion → FP=1
        ds = _evaluation("the fox jumps", "the fox fox jumps", ["fox"])
        fpr = ds.metrics.key_term_fpr(vocab="vocab")
        assert fpr.num_fp == 1


class TestKeyTermFPRNumRefTokens:
    """num_ref_tokens equals the reference token count, vocabulary-independent."""

    def test_ref_token_count(self):
        ds = _evaluation("the quick brown fox jumps", "the quick brown fox jumps", ["fox"])
        assert ds.metrics.key_term_fpr(vocab="vocab").num_ref_tokens == 5

    def test_ref_token_count_independent_of_vocab(self):
        config = (
            get_config("base")
            .clone()
            .add_vocabulary(Vocabulary(name="v1", terms=["fox"]))
            .add_vocabulary(Vocabulary(name="v2", terms=["quick", "brown", "fox", "jumps"]))
        )
        ds = Evaluation(config=config)
        ds.add(ref="the quick brown fox jumps", hyp="the quick brown fox jumps")
        assert ds.metrics.key_term_fpr(vocab="v1").num_ref_tokens == ds.metrics.key_term_fpr(vocab="v2").num_ref_tokens


class TestKeyTermFPREvaluationLevel:
    """Evaluation-level FPR aggregates across examples."""

    def test_evaluation_aggregation(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="v", terms=["fox"]))
        ds = Evaluation(config=config)
        ds.add(ref="the jumps", hyp="the fox jumps")  # FP=1, N_R=2
        ds.add(ref="the run", hyp="the run")  # FP=0, N_R=2
        fpr = ds.metrics.key_term_fpr(vocab="v")
        assert fpr.num_fp == 1
        assert fpr.num_ref_tokens == 4
        assert fpr.value == pytest.approx(0.25)

    def test_zero_ref_tokens(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="v", terms=["fox"]))
        ds = Evaluation(config=config)
        ds.add(ref="", hyp="")
        assert ds.metrics.key_term_fpr(vocab="v").value == pytest.approx(0.0)


class TestKeyTermFPRExampleLevel:
    """Example-level KeyTermFPR_ properties."""

    def test_example_num_fp(self):
        ds = _evaluation("the jumps", "the fox jumps", ["fox"])
        assert ds.examples[0].metrics.key_term_fpr(vocab="vocab").num_fp == 1

    def test_example_num_ref_tokens(self):
        ds = _evaluation("the jumps", "the fox jumps", ["fox"])
        assert ds.examples[0].metrics.key_term_fpr(vocab="vocab").num_ref_tokens == 2

    def test_example_value(self):
        ds = _evaluation("the jumps", "the fox jumps", ["fox"])
        assert ds.examples[0].metrics.key_term_fpr(vocab="vocab").value == pytest.approx(0.5)


class TestKeyTermFPRSharing:
    """KTFPR shares its _KTOutcomes instance with KTR/KTP/KTF when params match."""

    def test_ktfpr_shares_kt_outcomes_with_ktr(self):
        ds = _evaluation("the fox jumps", "the fox jumps", ["fox"])
        key_term_fpr = ds.metrics.key_term_fpr(vocab="vocab")
        key_term_recall = ds.metrics.key_term_recall(vocab="vocab", partial_credit=True)
        assert key_term_fpr._kt_outcomes is key_term_recall._kt_outcomes


class TestKeyTermFPRRegistered:
    """KeyTermFPR is registered in the metric registry."""

    def test_ktfpr_accessible_via_metrics_accessor(self):
        ds = _evaluation("the fox jumps", "the fox jumps", ["fox"])
        result = ds.metrics.key_term_fpr(vocab="vocab")
        assert isinstance(result, KeyTermFPR)
