"""Tests for bewer.metrics.key_term.relaxed_key_term_recall module."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.metrics.key_term.relaxed_key_term_recall import RelaxedKeyTermRecall, RelaxedKeyTermRecall_


class TestRelaxedKeyTermRecallExampleMetric:
    """Tests for RelaxedKeyTermRecall_ (ExampleMetric) class."""

    @pytest.fixture
    def evaluation_perfect_match(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="key_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetes",
        )
        return evaluation

    @pytest.fixture
    def evaluation_one_char_error(self):
        # "diabetis" vs "diabetes": 1 edit, 8 ref chars → CER = 0.125
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="key_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetis",
        )
        return evaluation

    def test_perfect_match_is_tp(self, evaluation_perfect_match):
        example = evaluation_perfect_match.examples[0]
        relaxed_key_term_recall = example.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.0)
        assert relaxed_key_term_recall.value == 1.0
        assert relaxed_key_term_recall.num_relaxed_matches == 1

    def test_strict_threshold_rejects_error(self, evaluation_one_char_error):
        example = evaluation_one_char_error.examples[0]
        relaxed_key_term_recall = example.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.0)
        assert relaxed_key_term_recall.value == 0.0
        assert relaxed_key_term_recall.num_relaxed_matches == 0

    def test_relaxed_threshold_accepts_near_miss(self, evaluation_one_char_error):
        # 1/8 CER = 0.125 ≤ 0.2 → TP
        example = evaluation_one_char_error.examples[0]
        relaxed_key_term_recall = example.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.2)
        assert relaxed_key_term_recall.value == 1.0
        assert relaxed_key_term_recall.num_relaxed_matches == 1

    def test_threshold_boundary_equal(self, evaluation_one_char_error):
        # threshold exactly at CER should be TP (<=)
        example = evaluation_one_char_error.examples[0]
        relaxed_key_term_recall = example.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.125)
        assert relaxed_key_term_recall.value == 1.0

    def test_threshold_boundary_below(self, evaluation_one_char_error):
        # threshold just below CER should be FN
        example = evaluation_one_char_error.examples[0]
        relaxed_key_term_recall = example.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.124)
        assert relaxed_key_term_recall.value == 0.0

    def test_num_ref_terms(self, evaluation_perfect_match):
        example = evaluation_perfect_match.examples[0]
        relaxed_key_term_recall = example.metrics.relaxed_key_term_recall(vocab="key_terms")
        assert relaxed_key_term_recall.num_ref_terms == 1

    def test_partial_matches_with_threshold(self):
        config = (
            get_config("base").clone().add_vocabulary(Vocabulary(name="key_terms", terms=["diabetes", "hypertension"]))
        )
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="patient has diabetes and hypertension",
            hyp="patient has diabetis and hypotension",
        )
        example = evaluation.examples[0]
        # strict: both errors rejected
        rktr_strict = example.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.0)
        assert rktr_strict.num_ref_terms == 2
        assert rktr_strict.num_relaxed_matches == 0
        # relaxed: near-misses accepted (both have 1 edit in ≤13 chars)
        rktr_relaxed = example.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.2)
        assert rktr_relaxed.num_ref_terms == 2
        assert rktr_relaxed.num_relaxed_matches == 2
        assert rktr_relaxed.value == 1.0

    def test_default_threshold_is_zero(self, evaluation_perfect_match):
        example = evaluation_perfect_match.examples[0]
        rktr_default = example.metrics.relaxed_key_term_recall(vocab="key_terms")
        rktr_explicit = example.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.0)
        assert rktr_default.value == rktr_explicit.value


class TestRelaxedKeyTermRecallEvaluationMetric:
    """Tests for RelaxedKeyTermRecall (evaluation-level Metric) class."""

    @pytest.fixture
    def mixed_evaluation(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="key_terms", terms=["diabetes", "asthma"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="patient has diabetes",
            hyp="patient has diabetes",
        )
        evaluation.add(
            ref="patient has asthma",
            hyp="patient has astma",
        )
        return evaluation

    def test_num_ref_terms_aggregates(self, mixed_evaluation):
        relaxed_key_term_recall = mixed_evaluation.metrics.relaxed_key_term_recall(vocab="key_terms")
        expected = sum(
            ex.metrics.relaxed_key_term_recall(vocab="key_terms").num_ref_terms for ex in mixed_evaluation.examples
        )
        assert relaxed_key_term_recall.num_ref_terms == expected

    def test_num_relaxed_matches_aggregates(self, mixed_evaluation):
        relaxed_key_term_recall = mixed_evaluation.metrics.relaxed_key_term_recall(vocab="key_terms")
        expected = sum(
            ex.metrics.relaxed_key_term_recall(vocab="key_terms").num_relaxed_matches
            for ex in mixed_evaluation.examples
        )
        assert relaxed_key_term_recall.num_relaxed_matches == expected

    def test_strict_value(self, mixed_evaluation):
        relaxed_key_term_recall = mixed_evaluation.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.0)
        assert relaxed_key_term_recall.num_ref_terms == 2
        assert relaxed_key_term_recall.num_relaxed_matches == 1
        assert relaxed_key_term_recall.value == 0.5

    def test_relaxed_accepts_near_miss(self, mixed_evaluation):
        # "astma" vs "asthma": 1 edit / 6 chars ≈ 0.167 ≤ 0.2
        relaxed_key_term_recall = mixed_evaluation.metrics.relaxed_key_term_recall(vocab="key_terms", threshold=0.2)
        assert relaxed_key_term_recall.value == 1.0

    def test_empty_vocab_raises(self):
        evaluation = Evaluation()
        with pytest.raises(ValueError, match="not found in evaluation config vocabularies"):
            evaluation.metrics.relaxed_key_term_recall(vocab="key_terms").value

    def test_threshold_above_one_raises(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="has diabetes", hyp="has diabetes")
        with pytest.raises(ValueError, match="threshold must be between 0.0 and 1.0"):
            evaluation.metrics.relaxed_key_term_recall(vocab="k", threshold=1.1).value

    def test_threshold_below_zero_raises(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="has diabetes", hyp="has diabetes")
        with pytest.raises(ValueError, match="threshold must be between 0.0 and 1.0"):
            evaluation.metrics.relaxed_key_term_recall(vocab="k", threshold=-0.1).value

    def test_all_correct(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes", "asthma"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="diabetes mellitus", hyp="diabetes mellitus")
        evaluation.add(ref="acute asthma", hyp="acute asthma")
        assert evaluation.metrics.relaxed_key_term_recall(vocab="k").value == 1.0


class TestRelaxedKeyTermRecallPartialPenalty:
    """Tests for the hyp_left_partial / hyp_right_partial boundary penalty."""

    def test_hyp_right_partial_adds_penalty(self):
        # "blood" key term, hyp "bloodpressure": seg[-1].hyp_right_partial=True → +1 edit
        # Levenshtein("blood", "blood") = 0, total = 1, CER = 1/5 = 0.2
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["blood"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="patient has blood pressure",
            hyp="patient has bloodpressure",
        )
        example = evaluation.examples[0]
        ts = evaluation.metrics._rkt_outcomes(vocab="k")[example.index].term_outcomes
        assert ts[0].char_edits == 1
        assert ts[0].ref_chars == 5
        relaxed_key_term_recall = example.metrics.relaxed_key_term_recall(vocab="k", threshold=0.0)
        assert relaxed_key_term_recall.value == 0.0
        rktr_relaxed = example.metrics.relaxed_key_term_recall(vocab="k", threshold=0.2)
        assert rktr_relaxed.value == 1.0

    def test_hyp_left_partial_adds_penalty(self):
        # "pressure" key term, hyp "bloodpressure": seg[0].hyp_left_partial=True → +1 edit
        # Levenshtein("pressure", "pressure") = 0, total = 1, CER = 1/8 = 0.125
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["pressure"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="patient has blood pressure",
            hyp="patient has bloodpressure",
        )
        example = evaluation.examples[0]
        ts = evaluation.metrics._rkt_outcomes(vocab="k")[example.index].term_outcomes
        assert ts[0].char_edits == 1
        assert ts[0].ref_chars == 8
        relaxed_key_term_recall = example.metrics.relaxed_key_term_recall(vocab="k", threshold=0.0)
        assert relaxed_key_term_recall.value == 0.0
        rktr_relaxed = example.metrics.relaxed_key_term_recall(vocab="k", threshold=0.125)
        assert rktr_relaxed.value == 1.0

    def test_internal_partials_do_not_add_penalty(self):
        # "blood pressure" key term, hyp "bloodpressure": partials are internal to the segment
        # (seg[0].hyp_right_partial and seg[-1].hyp_left_partial), not at the outer boundary.
        # Only Levenshtein contributes (1 edit for missing space), no extra penalty.
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["blood pressure"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="patient has blood pressure",
            hyp="patient has bloodpressure",
        )
        example = evaluation.examples[0]
        ts = evaluation.metrics._rkt_outcomes(vocab="k")[example.index].term_outcomes
        assert ts[0].char_edits == 1
        assert ts[0].ref_chars == 14


class TestRelaxedKeyTermRecallMetricAttributes:
    """Tests for RelaxedKeyTermRecall metric class attributes."""

    def test_short_name_base(self):
        assert RelaxedKeyTermRecall.short_name_base == "RKTR"

    def test_long_name_base(self):
        assert RelaxedKeyTermRecall.long_name_base == "Relaxed Key-Term Recall"

    def test_description(self):
        assert len(RelaxedKeyTermRecall.description) > 0

    def test_example_cls(self):
        assert RelaxedKeyTermRecall.example_cls == RelaxedKeyTermRecall_

    def test_metric_values_main(self):
        assert RelaxedKeyTermRecall.metric_values()["main"] == "value"

    def test_metric_values_other(self):
        values = RelaxedKeyTermRecall.metric_values()
        assert "num_relaxed_matches" in values["other"]
        assert "num_ref_terms" in values["other"]
