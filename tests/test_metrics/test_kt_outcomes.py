"""Tests for bewer.metrics.key_term._kt_outcomes module."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.alignment import Alignment, OpType
from bewer.metrics.base import METRIC_REGISTRY


class TestKTOutcomesExampleMetric:
    """Tests for _KTOutcomes_ (ExampleMetric) class."""

    @pytest.fixture
    def evaluation_correct(self):
        """Evaluation where key term is correctly transcribed (TP=1, FN=0, FP=0)."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(
            ref="the fox jumps",
            hyp="the fox jumps",
        )
        return evaluation

    @pytest.fixture
    def evaluation_error(self):
        """Evaluation where key term is in ref but absent from hyp (TP=0, FN=1, FP=0)."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(
            ref="the fox jumps",
            hyp="the dog jumps",
        )
        return evaluation

    @pytest.fixture
    def evaluation_fp(self):
        """Evaluation where ref has key term once but hyp has it twice (TP=1, FN=0, FP=1)."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(
            ref="the fox jumps",
            hyp="the fox fox jumps",
        )
        return evaluation

    def test_num_ref_terms(self, evaluation_correct):
        """Test num_ref_terms = 1 for a single key term in the reference."""
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_ref_terms == 1

    def test_num_hyp_terms_correct(self, evaluation_correct):
        """Test num_hyp_terms = 1 on an exact match."""
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_hyp_terms == 1

    def test_num_hyp_terms_with_fp(self, evaluation_fp):
        """Test num_hyp_terms = 2 when key term appears twice in hypothesis."""
        stats = evaluation_fp.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_hyp_terms == 2

    def test_num_tp_correct(self, evaluation_correct):
        """Test num_tp = 1 on correct transcription."""
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_tp == 1

    def test_num_tp_error(self, evaluation_error):
        """Test num_tp = 0 on incorrect transcription."""
        stats = evaluation_error.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_tp == 0

    def test_num_fn_correct(self, evaluation_correct):
        """Test num_fn = 0 on correct transcription."""
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_fn == 0

    def test_num_fn_error(self, evaluation_error):
        """Test num_fn = 1 on incorrect transcription."""
        stats = evaluation_error.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_fn == 1

    def test_num_fp_none(self, evaluation_correct):
        """Test num_fp = 0 on exact match."""
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_fp == 0

    def test_num_fp_with_false_positive(self, evaluation_fp):
        """Test num_fp = 1 when hyp has an extra key term occurrence."""
        stats = evaluation_fp.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_fp == 1

    def test_tp_plus_fn_equals_ref_terms(self, evaluation_correct):
        """Test invariant: TP + FN always equals num_ref_terms."""
        for fixture in [evaluation_correct]:
            stats = fixture.examples[0].metrics._kt_outcomes(vocab="animals")
            assert stats.num_tp + stats.num_fn == stats.num_ref_terms

    def test_tp_plus_fn_equals_ref_terms_on_error(self, evaluation_error):
        """Test invariant holds when key term is missed."""
        stats = evaluation_error.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.num_tp + stats.num_fn == stats.num_ref_terms


class TestKTOutcomesAlignmentAttributes:
    """Tests for tp_alignments, fn_alignments, fp_alignments on _KTOutcomes_."""

    @pytest.fixture
    def evaluation_correct(self):
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(ref="the fox jumps", hyp="the fox jumps")
        return evaluation

    @pytest.fixture
    def evaluation_error(self):
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(ref="the fox jumps", hyp="the dog jumps")
        return evaluation

    @pytest.fixture
    def evaluation_fp(self):
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"])))
        evaluation.add(ref="the fox jumps", hyp="the fox fox jumps")
        return evaluation

    def test_tp_alignments_correct(self, evaluation_correct):
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals")
        assert len(stats.tp_alignments) == 1
        assert all(op.type == OpType.MATCH for op in stats.tp_alignments[0])

    def test_fn_alignments_correct(self, evaluation_correct):
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.fn_alignments == []

    def test_fp_alignments_correct(self, evaluation_correct):
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.fp_alignments == []

    def test_tp_alignments_error(self, evaluation_error):
        stats = evaluation_error.examples[0].metrics._kt_outcomes(vocab="animals")
        assert stats.tp_alignments == []

    def test_fn_alignments_error(self, evaluation_error):
        stats = evaluation_error.examples[0].metrics._kt_outcomes(vocab="animals")
        assert len(stats.fn_alignments) == 1
        op_types = {op.type for op in stats.fn_alignments[0]}
        assert OpType.SUBSTITUTE in op_types

    def test_fp_alignments_fp_case(self, evaluation_fp):
        stats = evaluation_fp.examples[0].metrics._kt_outcomes(vocab="animals")
        assert len(stats.tp_alignments) == 1
        assert len(stats.fp_alignments) == 1

    def test_count_invariants(self, evaluation_correct, evaluation_error, evaluation_fp):
        for evaluation in (evaluation_correct, evaluation_error, evaluation_fp):
            for partial_credit in (False, True):
                stats = evaluation.examples[0].metrics._kt_outcomes(vocab="animals", partial_credit=partial_credit)
                assert len(stats.tp_alignments) == stats.num_tp
                assert len(stats.fn_alignments) == stats.num_fn
                assert len(stats.fp_alignments) == stats.num_fp

    def test_return_types(self, evaluation_fp):
        stats = evaluation_fp.examples[0].metrics._kt_outcomes(vocab="animals")
        for seg in stats.tp_alignments + stats.fn_alignments + stats.fp_alignments:
            assert isinstance(seg, Alignment)

    def test_partial_credit_alignments_are_single_ops(self, evaluation_error, evaluation_fp):
        """Partial-credit alignment entries are single-op slices."""
        for evaluation in (evaluation_error, evaluation_fp):
            stats = evaluation.examples[0].metrics._kt_outcomes(vocab="animals", partial_credit=True)
            for seg in stats.tp_alignments + stats.fn_alignments + stats.fp_alignments:
                assert isinstance(seg, Alignment)
                assert len(seg) == 1

    def test_partial_credit_tp_alignments_are_matches(self, evaluation_correct):
        """Every TP slice in partial-credit mode contains a MATCH op."""
        stats = evaluation_correct.examples[0].metrics._kt_outcomes(vocab="animals", partial_credit=True)
        assert len(stats.tp_alignments) == 1
        assert stats.tp_alignments[0][0].type == OpType.MATCH

    def test_partial_credit_fn_alignments_are_non_matches(self, evaluation_error):
        """Every FN slice in partial-credit mode contains a non-MATCH op."""
        stats = evaluation_error.examples[0].metrics._kt_outcomes(vocab="animals", partial_credit=True)
        assert len(stats.fn_alignments) == 1
        assert stats.fn_alignments[0][0].type != OpType.MATCH

    def test_fp_subset_match_excluded(self):
        """Correctly transcribed subset hyp match is neither TP nor FP when allow_subset_matches=False."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("vocab", terms=["hello world", "world"]))
        )
        evaluation.add(
            ref="hello world",
            hyp="hollow world",
        )
        stats = evaluation.examples[0].metrics._kt_outcomes(vocab="vocab", allow_subset_matches=False)
        assert stats.fp_alignments == []
        assert stats.num_fp == 0
        assert stats.num_fn == 1

    def test_fp_simultaneous_fn_and_fp(self):
        """A key term substituted for another key term produces both an FN and an FP."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("vocab", terms=["world", "wall"]))
        )
        evaluation.add(
            ref="world",
            hyp="wall",
        )
        stats = evaluation.examples[0].metrics._kt_outcomes(vocab="vocab")
        assert len(stats.fn_alignments) == 1
        assert len(stats.fp_alignments) == 1
        assert stats.fn_alignments[0] == stats.fp_alignments[0]


class TestKTOutcomesEvaluationMetric:
    """Tests for _KTOutcomes (evaluation-level Metric) class."""

    @pytest.fixture
    def mixed_evaluation(self):
        """Evaluation with one correct example and one missed key term."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox", "rabbit"]))
        )
        evaluation.add(
            ref="the fox jumps",
            hyp="the fox jumps",
        )
        evaluation.add(
            ref="the rabbit runs",
            hyp="the dog runs",
        )
        return evaluation

    def test_num_ref_terms_aggregates(self, mixed_evaluation):
        """Test num_ref_terms sums example-level counts."""
        stats = mixed_evaluation.metrics._kt_outcomes(vocab="animals")
        expected = sum(ex.metrics._kt_outcomes(vocab="animals").num_ref_terms for ex in mixed_evaluation.examples)
        assert stats.num_ref_terms == expected

    def test_num_hyp_terms_aggregates(self, mixed_evaluation):
        """Test num_hyp_terms sums example-level counts."""
        stats = mixed_evaluation.metrics._kt_outcomes(vocab="animals")
        expected = sum(ex.metrics._kt_outcomes(vocab="animals").num_hyp_terms for ex in mixed_evaluation.examples)
        assert stats.num_hyp_terms == expected

    def test_num_tp_aggregates(self, mixed_evaluation):
        """Test num_tp sums example-level counts."""
        stats = mixed_evaluation.metrics._kt_outcomes(vocab="animals")
        expected = sum(ex.metrics._kt_outcomes(vocab="animals").num_tp for ex in mixed_evaluation.examples)
        assert stats.num_tp == expected

    def test_num_fn_aggregates(self, mixed_evaluation):
        """Test num_fn sums example-level counts."""
        stats = mixed_evaluation.metrics._kt_outcomes(vocab="animals")
        expected = sum(ex.metrics._kt_outcomes(vocab="animals").num_fn for ex in mixed_evaluation.examples)
        assert stats.num_fn == expected

    def test_num_fp_aggregates(self, mixed_evaluation):
        """Test num_fp sums example-level counts."""
        stats = mixed_evaluation.metrics._kt_outcomes(vocab="animals")
        expected = sum(ex.metrics._kt_outcomes(vocab="animals").num_fp for ex in mixed_evaluation.examples)
        assert stats.num_fp == expected

    def test_empty_evaluation(self):
        """Test _KTOutcomes raises ValueError for unknown vocab."""
        evaluation = Evaluation()
        with pytest.raises(ValueError, match="not found"):
            evaluation.metrics._kt_outcomes(vocab="animals").num_tp


class TestKTOutcomesIsPrivate:
    """Tests that _KTOutcomes is hidden from the public metric listing."""

    def test_not_in_list_metrics(self):
        """Test _kt_outcomes is not visible in the default (non-private) metric listing."""
        public_names = [name for name in METRIC_REGISTRY.metric_classes if not name.startswith("_")]
        assert "_kt_outcomes" not in public_names

    def test_visible_with_show_private(self):
        """Test _kt_outcomes is present in the registry when private metrics are included."""
        assert "_kt_outcomes" in METRIC_REGISTRY.metric_classes


class TestKTOutcomesSharing:
    """Tests that all key term metrics share the same _KTOutcomes instance for identical params."""

    @pytest.fixture
    def evaluation(self):
        evaluation = Evaluation(
            config=get_config("base")
            .clone()
            .add_vocabulary(Vocabulary("animals", terms=["fox"]))
            .add_vocabulary(Vocabulary("verbs", terms=["jumps"]))
        )
        evaluation.add(
            ref="the fox jumps",
            hyp="the fox jumps",
        )
        return evaluation

    def test_ktr_and_kter_share_instance(self, evaluation):
        """KTR and KTER with identical params share the same _KTOutcomes instance."""
        key_term_recall = evaluation.metrics.key_term_recall(vocab="animals")
        key_term_error_rate = evaluation.metrics.key_term_error_rate(vocab="animals")
        assert key_term_recall._kt_outcomes is key_term_error_rate._kt_outcomes

    def test_ktr_and_ktp_share_instance(self, evaluation):
        """KTR and KTP with identical params share the same _KTOutcomes instance."""
        key_term_recall = evaluation.metrics.key_term_recall(vocab="animals")
        key_term_precision = evaluation.metrics.key_term_precision(vocab="animals")
        assert key_term_recall._kt_outcomes is key_term_precision._kt_outcomes

    def test_ktr_and_ktf_share_instance(self, evaluation):
        """KTR and KTF with identical params share the same _KTOutcomes instance."""
        key_term_recall = evaluation.metrics.key_term_recall(vocab="animals")
        key_term_fscore = evaluation.metrics.key_term_fscore(vocab="animals")
        assert key_term_recall._kt_outcomes is key_term_fscore._kt_outcomes

    def test_all_four_share_instance(self, evaluation):
        """KTER, KTR, KTP, and KTF all share the same _KTOutcomes for identical params."""
        key_term_error_rate = evaluation.metrics.key_term_error_rate(vocab="animals")
        key_term_recall = evaluation.metrics.key_term_recall(vocab="animals")
        key_term_precision = evaluation.metrics.key_term_precision(vocab="animals")
        key_term_fscore = evaluation.metrics.key_term_fscore(vocab="animals")
        assert (
            key_term_error_rate._kt_outcomes
            is key_term_recall._kt_outcomes
            is key_term_precision._kt_outcomes
            is key_term_fscore._kt_outcomes
        )

    def test_different_vocabs_different_instances(self, evaluation):
        """Different vocab params produce different _KTOutcomes instances."""
        ktr_animals = evaluation.metrics.key_term_recall(vocab="animals")
        ktr_verbs = evaluation.metrics.key_term_recall(vocab="verbs")
        assert ktr_animals._kt_outcomes is not ktr_verbs._kt_outcomes

    def test_different_normalizer_different_instances(self, evaluation):
        """Different normalizers produce different _KTOutcomes instances."""
        ktr_norm = evaluation.metrics.key_term_recall(vocab="animals")
        ktr_unnorm = evaluation.metrics.key_term_recall(vocab="animals", normalizer="none")
        assert ktr_norm._kt_outcomes is not ktr_unnorm._kt_outcomes

    def test_instance_is_cached(self, evaluation):
        """Accessing _kt_outcomes twice on the same metric returns the identical object."""
        key_term_recall = evaluation.metrics.key_term_recall(vocab="animals")
        assert key_term_recall._kt_outcomes is key_term_recall._kt_outcomes
