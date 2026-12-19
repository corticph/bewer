"""Tests for partial-credit counts in _KTOutcomes and the public KT metrics."""

import pytest

from bewer import Evaluation, Vocabulary, get_config


def _evaluation(ref: str, hyp: str, terms: list[str], name: str = "vocab") -> Evaluation:
    evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary(name, terms=terms)))
    evaluation.add(ref=ref, hyp=hyp)
    return evaluation


class TestPartialCreditStatsExactMatchEquivalence:
    """Single-token terms: partial-credit and exact-match must give identical counts."""

    def test_tp_single_token_correct(self):
        ds = _evaluation("the fox jumps", "the fox jumps", ["fox"])
        exact = ds.examples[0].metrics._kt_outcomes(vocab="vocab")
        partial = ds.examples[0].metrics._kt_outcomes(vocab="vocab", partial_credit=True)
        assert partial.num_tp == exact.num_tp == 1
        assert partial.num_fn == exact.num_fn == 0
        assert partial.num_fp == exact.num_fp == 0

    def test_fn_single_token_substitution(self):
        ds = _evaluation("the fox jumps", "the dog jumps", ["fox"])
        exact = ds.examples[0].metrics._kt_outcomes(vocab="vocab")
        partial = ds.examples[0].metrics._kt_outcomes(vocab="vocab", partial_credit=True)
        assert partial.num_tp == exact.num_tp == 0
        assert partial.num_fn == exact.num_fn == 1
        assert partial.num_fp == exact.num_fp == 0

    def test_fp_single_token_insertion(self):
        # hyp inserts a vocab term not present in ref
        ds = _evaluation("the jumps", "the fox jumps", ["fox"])
        exact = ds.examples[0].metrics._kt_outcomes(vocab="vocab")
        partial = ds.examples[0].metrics._kt_outcomes(vocab="vocab", partial_credit=True)
        assert partial.num_tp == exact.num_tp == 0
        assert partial.num_fn == exact.num_fn == 0
        assert partial.num_fp == exact.num_fp == 1


class TestPartialCreditMultiToken:
    """Multi-token terms: partial-credit counts token positions, exact-match counts occurrences."""

    def test_correct_multitoken_tp(self):
        # exact-match: 1 TP occurrence; partial-credit: 2 TP positions (both tokens matched)
        ds = _evaluation("blood sugar levels", "blood sugar levels", ["blood sugar"])
        exact = ds.examples[0].metrics._kt_outcomes(vocab="vocab")
        partial = ds.examples[0].metrics._kt_outcomes(vocab="vocab", partial_credit=True)
        assert exact.num_tp == 1
        assert partial.num_tp == 2
        assert partial.num_fn == 0
        assert partial.num_fp == 0

    def test_one_token_wrong(self):
        # ref="blood sugar", hyp="blood sweet" — second token substituted
        # exact-match: 0 TP, 1 FN (whole term fails)
        # partial-credit: 1 TP (blood), 1 FN (sugar→sweet)
        ds = _evaluation("blood sugar", "blood sweet", ["blood sugar"])
        exact = ds.examples[0].metrics._kt_outcomes(vocab="vocab")
        partial = ds.examples[0].metrics._kt_outcomes(vocab="vocab", partial_credit=True)
        assert exact.num_tp == 0
        assert exact.num_fn == 1
        assert partial.num_tp == 1
        assert partial.num_fn == 1
        assert partial.num_fp == 0

    def test_internal_insertion(self):
        # ref="blood sugar", hyp="blood sweet sugar" — insertion between the two correct tokens
        # exact-match: 0 TP, 1 FN (whole term span contains an insertion)
        # partial-credit: 2 TP (both constituent tokens matched), insertion not penalised per-token
        ds = _evaluation("blood sugar", "blood sweet sugar", ["blood sugar"])
        exact = ds.examples[0].metrics._kt_outcomes(vocab="vocab")
        partial = ds.examples[0].metrics._kt_outcomes(vocab="vocab", partial_credit=True)
        assert exact.num_tp == 0
        assert exact.num_fn == 1
        assert partial.num_tp == 2
        assert partial.num_fn == 0
        assert partial.num_fp == 0

    def test_fp_multitoken_insertion(self):
        # ref has no "blood sugar"; hyp inserts it
        # exact-match: 1 FP occurrence; partial-credit: 2 FP positions (both inserted tokens inside I_H)
        ds = _evaluation("the levels", "the blood sugar levels", ["blood sugar"])
        exact = ds.examples[0].metrics._kt_outcomes(vocab="vocab")
        partial = ds.examples[0].metrics._kt_outcomes(vocab="vocab", partial_credit=True)
        assert exact.num_fp == 1
        assert partial.num_fp == 2
        assert partial.num_tp == 0
        assert partial.num_fn == 0


class TestPartialCreditPositionDeduplication:
    """Positions covered by multiple overlapping terms are counted only once in partial-credit mode."""

    def test_overlapping_terms_count_once(self):
        # vocab: ["blood", "blood sugar"]
        # ref="blood sugar", hyp="blood sweet"
        # I_R = {0, 1} (pos 0 from "blood" AND "blood sugar"; pos 1 from "blood sugar")
        # Alignment: MATCH(blood), SUBSTITUTE(sugar→sweet)
        # partial-credit: TP=1 (pos 0 matched), FN=1 (pos 1 not matched), FP=0 (hyp "blood" matched so not FP)
        ds = _evaluation("blood sugar", "blood sweet", ["blood", "blood sugar"])
        partial = ds.examples[0].metrics._kt_outcomes(vocab="vocab", partial_credit=True)
        assert partial.num_tp == 1
        assert partial.num_fn == 1
        assert partial.num_fp == 0


class TestPartialCreditPublicMetrics:
    """KTR, KTP, KTF, KTER with partial_credit=True produce position-level values."""

    @pytest.fixture
    def ds_one_wrong(self):
        # ref="blood sugar", hyp="blood sweet"
        # partial-credit: TP=1, FN=1, FP=0
        ds = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("terms", terms=["blood sugar"])))
        ds.add(ref="blood sugar", hyp="blood sweet")
        return ds

    def test_ktr_partial_credit(self, ds_one_wrong):
        assert ds_one_wrong.metrics.key_term_recall(vocab="terms", partial_credit=True).value == pytest.approx(0.5)

    def test_ktr_exact_match(self, ds_one_wrong):
        assert ds_one_wrong.metrics.key_term_recall(vocab="terms", partial_credit=False).value == pytest.approx(0.0)

    def test_ktp_partial_credit(self, ds_one_wrong):
        # TP=1, FP=0 → precision=1.0
        assert ds_one_wrong.metrics.key_term_precision(vocab="terms", partial_credit=True).value == pytest.approx(1.0)

    def test_ktp_exact_match(self, ds_one_wrong):
        # TP=0, FP=0 → 0.0 (zero denominator)
        assert ds_one_wrong.metrics.key_term_precision(vocab="terms", partial_credit=False).value == pytest.approx(0.0)

    def test_ktf_partial_credit(self, ds_one_wrong):
        # TP=1, FN=1, FP=0, beta=1 → 2*1/(2*1 + 1*1 + 0) = 2/3
        assert ds_one_wrong.metrics.key_term_fscore(vocab="terms", partial_credit=True).value == pytest.approx(2 / 3)

    def test_ktf_exact_match(self, ds_one_wrong):
        assert ds_one_wrong.metrics.key_term_fscore(vocab="terms", partial_credit=False).value == pytest.approx(0.0)

    def test_kter_partial_credit(self, ds_one_wrong):
        # FN=1, TP+FN=2 → KTER=0.5
        assert ds_one_wrong.metrics.key_term_error_rate(vocab="terms", partial_credit=True).value == pytest.approx(0.5)

    def test_kter_exact_match(self, ds_one_wrong):
        # FN=1, TP+FN=1 → KTER=1.0
        assert ds_one_wrong.metrics.key_term_error_rate(vocab="terms", partial_credit=False).value == pytest.approx(1.0)


class TestPartialCreditKterDenominator:
    """KTER denominator uses TP+FN in both modes — backward-compatible with exact-match."""

    def test_kter_denominator_unchanged_for_exact_match(self):
        # exact-match: TP+FN == num_ref_terms always, so the formula change is invisible
        ds = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("v", terms=["fox"])))
        ds.add(ref="the fox jumps", hyp="the dog jumps")
        key_term_error_rate = ds.metrics.key_term_error_rate(vocab="v")
        # TP=0, FN=1 → KTER = 1/(0+1) = 1.0
        assert key_term_error_rate.value == pytest.approx(1.0)

    def test_kter_zero_ref_terms(self):
        ds = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("v", terms=["fox"])))
        ds.add(ref="the jumps", hyp="the jumps")
        key_term_error_rate = ds.metrics.key_term_error_rate(vocab="v")
        assert key_term_error_rate.value == pytest.approx(0.0)


class TestPartialCreditEvaluationLevel:
    """Evaluation-level aggregation works correctly for partial_credit=True."""

    def test_evaluation_aggregation(self):
        ds = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("terms", terms=["blood sugar"])))
        ds.add(ref="blood sugar levels", hyp="blood sugar levels")  # partial-credit: TP=2
        ds.add(ref="blood sugar levels", hyp="blood sweet levels")  # partial-credit: TP=1, FN=1

        outcomes = ds.metrics._kt_outcomes(vocab="terms", partial_credit=True)
        assert outcomes.num_tp == 3
        assert outcomes.num_fn == 1
        assert outcomes.num_fp == 0

    def test_ktr_evaluation_aggregation(self):
        ds = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("terms", terms=["blood sugar"])))
        ds.add(ref="blood sugar levels", hyp="blood sugar levels")  # TP=2, FN=0
        ds.add(ref="blood sugar levels", hyp="blood sweet levels")  # TP=1, FN=1

        key_term_recall = ds.metrics.key_term_recall(vocab="terms", partial_credit=True)
        # total TP=3, total FN=1 → recall = 3/4
        assert key_term_recall.value == pytest.approx(3 / 4)
