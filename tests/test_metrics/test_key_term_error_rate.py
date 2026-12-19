"""Tests for bewer.metrics.key_term.key_term_error_rate module."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.metrics.key_term.key_term_error_rate import KeyTermErrorRate, KeyTermErrorRate_


class TestKeyTermErrorRateExampleMetric:
    """Tests for KeyTermErrorRate_ (ExampleMetric) class."""

    @pytest.fixture
    def evaluation_single_keyword_match(self):
        """Evaluation where a single-token key term is correctly transcribed."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the quick brown fox",
            hyp="the quick brown fox",
        )
        return evaluation

    @pytest.fixture
    def evaluation_single_keyword_error(self):
        """Evaluation where a single-token key term is incorrectly transcribed."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the quick brown fox",
            hyp="the quick brown dog",
        )
        return evaluation

    @pytest.fixture
    def evaluation_multi_token_keyword_match(self):
        """Evaluation where a multi-token key term is correctly transcribed."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="phrases", terms=["quick brown"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the quick brown fox",
            hyp="the quick brown fox",
        )
        return evaluation

    @pytest.fixture
    def evaluation_multi_token_keyword_error(self):
        """Evaluation where a multi-token key term is partially incorrectly transcribed."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="phrases", terms=["quick brown"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the quick brown fox",
            hyp="the slow brown fox",
        )
        return evaluation

    def test_num_errors_perfect_match(self, evaluation_single_keyword_match):
        """Test num_errors is 0 when key term is correctly transcribed."""
        example = evaluation_single_keyword_match.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="animals")
        assert key_term_error_rate.num_errors == 0

    def test_num_errors_single_keyword_error(self, evaluation_single_keyword_error):
        """Test num_errors is 1 when key term is incorrectly transcribed."""
        example = evaluation_single_keyword_error.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="animals")
        assert key_term_error_rate.num_errors == 1

    def test_num_key_terms_single(self, evaluation_single_keyword_match):
        """Test num_key_terms counts key term occurrences correctly."""
        example = evaluation_single_keyword_match.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="animals")
        assert key_term_error_rate.num_key_terms == 1

    def test_value_perfect_match(self, evaluation_single_keyword_match):
        """Test KTER value is 0.0 for perfect key term match."""
        example = evaluation_single_keyword_match.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="animals")
        assert key_term_error_rate.value == 0.0

    def test_value_all_errors(self, evaluation_single_keyword_error):
        """Test KTER value is 1.0 when all key terms have errors."""
        example = evaluation_single_keyword_error.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="animals")
        assert key_term_error_rate.value == 1.0

    def test_multi_token_keyword_match(self, evaluation_multi_token_keyword_match):
        """Test that multi-token key terms are correctly identified as matching."""
        example = evaluation_multi_token_keyword_match.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="phrases")
        assert key_term_error_rate.num_errors == 0
        assert key_term_error_rate.num_key_terms == 1
        assert key_term_error_rate.value == 0.0

    def test_multi_token_keyword_error(self, evaluation_multi_token_keyword_error):
        """Test that multi-token key terms with partial errors are counted as errors."""
        example = evaluation_multi_token_keyword_error.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="phrases")
        assert key_term_error_rate.num_errors == 1
        assert key_term_error_rate.num_key_terms == 1
        assert key_term_error_rate.value == 1.0

    def test_multiple_keyword_occurrences(self):
        """Test counting multiple occurrences of the same key term."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the fox met another fox",
            hyp="the fox met another dog",
        )
        example = evaluation.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="animals")
        assert key_term_error_rate.num_key_terms == 2
        assert key_term_error_rate.num_errors == 1  # Only the second "fox" is wrong

    def test_multiple_different_keywords(self):
        """Test with multiple different key terms in the same vocabulary."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["quick", "fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the quick brown fox",
            hyp="the slow brown dog",
        )
        example = evaluation.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="terms")
        assert key_term_error_rate.num_key_terms == 2
        assert key_term_error_rate.num_errors == 2
        assert key_term_error_rate.value == 1.0

    def test_keyword_not_in_ref(self):
        """Test that key terms not found in reference are not counted."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["missing"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="hello world",
            hyp="hello world",
        )
        example = evaluation.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="terms")
        assert key_term_error_rate.num_key_terms == 0
        assert key_term_error_rate.num_errors == 0

    def test_no_keywords_returns_zero(self):
        """Test value is 0 when there are no key terms to evaluate."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["missing"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="hello world",
            hyp="hello world",
        )
        example = evaluation.examples[0]
        key_term_error_rate = example.metrics.key_term_error_rate(vocab="terms")
        assert key_term_error_rate.value == 0.0


class TestKeyTermErrorRateNormalization:
    """Tests for KTER with normalizer="none"."""

    def test_unnormalized_casing_mismatch(self):
        """Test that differing casing causes an error under normalizer="none"."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="animals", terms=["Fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the Fox jumps",
            hyp="the fox jumps",
        )
        key_term_error_rate = evaluation.examples[0].metrics.key_term_error_rate(vocab="animals", normalizer="none")
        assert key_term_error_rate.num_errors == 1

    def test_unnormalized_casing_match(self):
        """Test that matching casing is fine under normalizer="none"."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="animals", terms=["FOX"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the FOX jumps",
            hyp="the FOX jumps",
        )
        key_term_error_rate = evaluation.examples[0].metrics.key_term_error_rate(vocab="animals", normalizer="none")
        assert key_term_error_rate.num_errors == 0


class TestKeyTermErrorRateEvaluationMetric:
    """Tests for KeyTermErrorRate (evaluation-level Metric) class."""

    @pytest.fixture
    def keyword_evaluation(self):
        """Create a evaluation with key terms across multiple examples."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="animals", terms=["fox", "dog"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the quick brown fox",
            hyp="the quick brown fox",
        )
        evaluation.add(
            ref="the lazy brown dog",
            hyp="the lazy brown cat",
        )
        return evaluation

    def test_num_errors_aggregates(self, keyword_evaluation):
        """Test that evaluation num_errors sums example-level errors."""
        key_term_error_rate = keyword_evaluation.metrics.key_term_error_rate(vocab="animals")
        expected = sum(ex.metrics.key_term_error_rate(vocab="animals").num_errors for ex in keyword_evaluation.examples)
        assert key_term_error_rate.num_errors == expected

    def test_num_key_terms_aggregates(self, keyword_evaluation):
        """Test that evaluation num_key_terms sums example-level keyword counts."""
        key_term_error_rate = keyword_evaluation.metrics.key_term_error_rate(vocab="animals")
        expected = sum(
            ex.metrics.key_term_error_rate(vocab="animals").num_key_terms for ex in keyword_evaluation.examples
        )
        assert key_term_error_rate.num_key_terms == expected

    def test_value_calculation(self, keyword_evaluation):
        """Test evaluation-level KTER value calculation."""
        key_term_error_rate = keyword_evaluation.metrics.key_term_error_rate(vocab="animals")
        # 1 error out of 2 key terms = 0.5
        assert key_term_error_rate.num_key_terms == 2
        assert key_term_error_rate.num_errors == 1
        assert key_term_error_rate.value == 0.5

    def test_value_all_correct(self):
        """Test KTER is 0.0 when all key terms match."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["hello", "foo"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="hello world", hyp="hello world")
        evaluation.add(ref="foo bar", hyp="foo bar")
        key_term_error_rate = evaluation.metrics.key_term_error_rate(vocab="terms")
        assert key_term_error_rate.value == 0.0

    def test_empty_evaluation(self):
        """Test KTER on empty evaluation raises when vocab is not registered."""
        evaluation = Evaluation()
        with pytest.raises(ValueError, match="not found in evaluation config vocabularies"):
            evaluation.metrics.key_term_error_rate(vocab="terms").value


class TestKeyTermErrorRateParameterValidation:
    """Tests for KTER parameter validation."""

    def test_missing_vocab_param_raises(self):
        """Test that omitting the required vocab parameter raises ValueError."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="hello world", hyp="hello world")
        with pytest.raises(ValueError, match="Missing required parameters"):
            evaluation.metrics.key_term_error_rate()

    def test_invalid_vocab_raises(self):
        """Test that using a non-existent vocabulary raises ValueError."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="hello world", hyp="hello world")
        with pytest.raises(ValueError, match="not found in evaluation config vocabularies"):
            evaluation.metrics.key_term_error_rate(vocab="nonexistent").value

    def test_vocab_param_type_validation(self):
        """Test that vocab parameter must be a string."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="hello world", hyp="hello world")
        with pytest.raises(TypeError, match="must be str"):
            evaluation.metrics.key_term_error_rate(vocab=123)


class TestKeyTermErrorRateMetricAttributes:
    """Tests for KeyTermErrorRate metric attributes."""

    def test_short_name_base(self):
        assert KeyTermErrorRate.short_name_base == "KTER"

    def test_long_name_base(self):
        assert KeyTermErrorRate.long_name_base == "Key-Term Error Rate"

    def test_description(self):
        assert len(KeyTermErrorRate.description) > 0

    def test_example_cls(self):
        assert KeyTermErrorRate.example_cls == KeyTermErrorRate_

    def test_metric_values_main(self):
        values = KeyTermErrorRate.metric_values()
        assert values["main"] == "value"

    def test_metric_values_other(self):
        values = KeyTermErrorRate.metric_values()
        assert "num_errors" in values["other"]
        assert "num_key_terms" in values["other"]

    def test_short_name_includes_params(self):
        """Test that short_name includes the vocab parameter."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="hello", hyp="hello")
        key_term_error_rate = evaluation.metrics.key_term_error_rate(vocab="terms")
        assert "vocab=terms" in key_term_error_rate.short_name

    def test_factory_caching(self):
        """Test that same parameters return cached instance."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="terms", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="hello", hyp="hello")
        kter1 = evaluation.metrics.key_term_error_rate(vocab="terms")
        kter2 = evaluation.metrics.key_term_error_rate(vocab="terms")
        assert kter1 is kter2


class TestKeyTermErrorRateSharesKTOutcomes:
    """Tests that KTER and KTR share the same _KTOutcomes instance."""

    def test_kter_and_ktr_share_kt_outcomes(self):
        """Test that KTER and KTR with identical params use the same cached _KTOutcomes instance."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="the fox jumps", hyp="the fox jumps")
        key_term_error_rate = evaluation.metrics.key_term_error_rate(vocab="animals")
        key_term_recall = evaluation.metrics.key_term_recall(vocab="animals")
        assert key_term_error_rate._kt_outcomes is key_term_recall._kt_outcomes
