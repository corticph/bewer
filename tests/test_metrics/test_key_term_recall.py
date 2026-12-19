"""Tests for the key_term_recall metric."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.metrics.key_term.key_term_recall import KeyTermRecall, KeyTermRecall_


class TestKeyTermRecallExampleMetric:
    """Tests for KeyTermRecall_ (ExampleMetric) class."""

    @pytest.fixture
    def evaluation_keyword_match(self):
        """Evaluation where a key term is correctly transcribed."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="key_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetes",
        )
        return evaluation

    @pytest.fixture
    def evaluation_keyword_error(self):
        """Evaluation where a key term is incorrectly transcribed."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="key_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetis",
        )
        return evaluation

    def test_value_perfect_match(self, evaluation_keyword_match):
        """Test KTR value is 1.0 when key term is correctly transcribed."""
        example = evaluation_keyword_match.examples[0]
        key_term_recall = example.metrics.key_term_recall(vocab="key_terms")
        assert key_term_recall.value == 1.0

    def test_value_with_error(self, evaluation_keyword_error):
        """Test KTR value is 0.0 when key term is incorrectly transcribed."""
        example = evaluation_keyword_error.examples[0]
        key_term_recall = example.metrics.key_term_recall(vocab="key_terms")
        assert key_term_recall.value == 0.0

    def test_num_matches_perfect(self, evaluation_keyword_match):
        """Test num_matches is 1 when key term matches."""
        example = evaluation_keyword_match.examples[0]
        key_term_recall = example.metrics.key_term_recall(vocab="key_terms")
        assert key_term_recall.num_matches == 1

    def test_num_matches_with_error(self, evaluation_keyword_error):
        """Test num_matches is 0 when key term has error."""
        example = evaluation_keyword_error.examples[0]
        key_term_recall = example.metrics.key_term_recall(vocab="key_terms")
        assert key_term_recall.num_matches == 0

    def test_num_ref_terms(self, evaluation_keyword_match):
        """Test num_ref_terms counts correctly."""
        example = evaluation_keyword_match.examples[0]
        key_term_recall = example.metrics.key_term_recall(vocab="key_terms")
        assert key_term_recall.num_ref_terms == 1

    def test_ktr_is_complement_of_kter(self, evaluation_keyword_error):
        """Test that KTR = 1 - KTER for the same example."""
        example = evaluation_keyword_error.examples[0]
        key_term_recall = example.metrics.key_term_recall(vocab="key_terms")
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="key_terms")
        assert key_term_recall.value == pytest.approx(1 - key_term_error_rate.value)

    def test_partial_matches(self):
        """Test KTR with some key terms matching and some not."""
        config = (
            get_config("base").clone().add_vocabulary(Vocabulary(name="key_terms", terms=["diabetes", "hypertension"]))
        )
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="patient has diabetes and hypertension",
            hyp="patient has diabetes and hypotension",
        )
        example = evaluation.examples[0]
        key_term_recall = example.metrics.key_term_recall(vocab="key_terms")
        assert key_term_recall.num_ref_terms == 2
        assert key_term_recall.num_matches == 1
        assert key_term_recall.value == 0.5

    def test_works_with_any_vocab(self):
        """Test KTR is domain-agnostic and works with any vocabulary name."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the quick brown fox",
            hyp="the quick brown fox",
        )
        example = evaluation.examples[0]
        key_term_recall = example.metrics.key_term_recall(vocab="animals")
        assert key_term_recall.value == 1.0
        assert key_term_recall.num_matches == 1


class TestKeyTermRecallEvaluationMetric:
    """Tests for KeyTermRecall (evaluation-level Metric) class."""

    @pytest.fixture
    def key_terms_evaluation(self):
        """Create a evaluation with key terms across multiple examples."""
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

    def test_num_ref_terms_aggregates(self, key_terms_evaluation):
        """Test that evaluation num_ref_terms sums example-level counts."""
        key_term_recall = key_terms_evaluation.metrics.key_term_recall(vocab="key_terms")
        expected = sum(
            ex.metrics.key_term_recall(vocab="key_terms").num_ref_terms for ex in key_terms_evaluation.examples
        )
        assert key_term_recall.num_ref_terms == expected

    def test_num_matches_aggregates(self, key_terms_evaluation):
        """Test that evaluation num_matches sums example-level counts."""
        key_term_recall = key_terms_evaluation.metrics.key_term_recall(vocab="key_terms")
        expected = sum(
            ex.metrics.key_term_recall(vocab="key_terms").num_matches for ex in key_terms_evaluation.examples
        )
        assert key_term_recall.num_matches == expected

    def test_value_calculation(self, key_terms_evaluation):
        """Test evaluation-level KTR value calculation."""
        key_term_recall = key_terms_evaluation.metrics.key_term_recall(vocab="key_terms")
        # 1 match out of 2 key terms = 0.5
        assert key_term_recall.num_ref_terms == 2
        assert key_term_recall.num_matches == 1
        assert key_term_recall.value == 0.5

    def test_ktr_is_complement_of_kter(self, key_terms_evaluation):
        """Test that evaluation-level KTR = 1 - KTER for the same vocab."""
        key_term_recall = key_terms_evaluation.metrics.key_term_recall(vocab="key_terms")
        key_term_error_rate = key_terms_evaluation.metrics.key_term_error_rate(vocab="key_terms")
        assert key_term_recall.value == pytest.approx(1 - key_term_error_rate.value)

    def test_empty_evaluation(self):
        """Test KTR on empty evaluation raises when vocab is not registered."""
        evaluation = Evaluation()
        with pytest.raises(ValueError, match="not found in evaluation config vocabularies"):
            evaluation.metrics.key_term_recall(vocab="key_terms").value

    def test_all_correct(self):
        """Test KTR is 1.0 when all key terms are correct."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="key_terms", terms=["diabetes", "asthma"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="diabetes mellitus", hyp="diabetes mellitus")
        evaluation.add(ref="acute asthma", hyp="acute asthma")
        key_term_recall = evaluation.metrics.key_term_recall(vocab="key_terms")
        assert key_term_recall.value == 1.0


class TestKeyTermRecallMetricAttributes:
    """Tests for KeyTermRecall metric attributes."""

    def test_short_name_base(self):
        assert KeyTermRecall.short_name_base == "KTR"

    def test_long_name_base(self):
        assert KeyTermRecall.long_name_base == "Key-Term Recall"

    def test_description(self):
        assert len(KeyTermRecall.description) > 0

    def test_example_cls(self):
        assert KeyTermRecall.example_cls == KeyTermRecall_

    def test_metric_values_main(self):
        values = KeyTermRecall.metric_values()
        assert values["main"] == "value"

    def test_metric_values_other(self):
        values = KeyTermRecall.metric_values()
        assert "num_matches" in values["other"]
        assert "num_ref_terms" in values["other"]
