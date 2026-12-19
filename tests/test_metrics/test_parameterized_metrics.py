"""Tests for parameterized metrics functionality."""

from dataclasses import dataclass

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.metrics.base import MetricParams


class TestParameterizedMetrics:
    """Test suite for parameterized metrics."""

    @pytest.fixture
    def sample_evaluation(self):
        """Create a sample evaluation for testing."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="medical_terms", terms=["hello", "foo"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="hello world",
            hyp="hello world",
        )
        evaluation.add(
            ref="foo bar",
            hyp="foo baz",
        )
        return evaluation

    def test_basic_metric_has_no_params(self, sample_evaluation):
        """Test that a basic metric has None params."""
        summary = sample_evaluation.metrics.dataset_summary()
        assert summary.params is None

    def test_factory_returns_new_instance(self, sample_evaluation):
        """Test that factory calls with different params return different instances."""
        rktr_base = sample_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms")
        rktr_params = sample_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms", threshold=0.5)
        assert rktr_base is not rktr_params
        assert rktr_params.params.threshold == 0.5

    def test_factory_caching(self, sample_evaluation):
        """Test that factory caches instances with same parameters."""
        rktr1 = sample_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms", threshold=0.5)
        rktr2 = sample_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms", threshold=0.5)
        assert rktr1 is rktr2

    def test_factory_different_params_different_instances(self, sample_evaluation):
        """Test that different parameters create different instances."""
        rktr1 = sample_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms", threshold=0.5)
        rktr2 = sample_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms", threshold=0.6)
        assert rktr1 is not rktr2

    def test_factory_non_hashable_params(self, sample_evaluation):
        """Test that non-hashable parameters raise TypeError with helpful message."""
        with pytest.raises(TypeError) as exc_info:
            sample_evaluation.metrics.relaxed_key_term_recall(
                vocab="medical_terms", config={"a": [1, 2, 3], "b": {"x": 1}}
            )
        error_msg = str(exc_info.value)
        assert "must be hashable" in error_msg or "unhashable type" in error_msg
        assert "config" in error_msg

    def test_factory_uses_defaults(self, sample_evaluation):
        """Test that factory uses default parameters."""
        # RKTR has default threshold=0.0
        rktr1 = sample_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms")
        assert rktr1.params.threshold == 0.0

    def test_factory_overrides_defaults(self, sample_evaluation):
        """Test that factory can override default parameters."""
        relaxed_key_term_recall = sample_evaluation.metrics.relaxed_key_term_recall(
            vocab="medical_terms", threshold=0.5
        )
        assert relaxed_key_term_recall.params.threshold == 0.5


class TestDynamicNaming:
    """Test suite for dynamic metric naming with parameters."""

    @pytest.fixture
    def sample_evaluation(self):
        """Create a sample evaluation for testing."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="medical_terms", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add(ref="hello world", hyp="hello world")
        return evaluation

    def test_base_metric_short_name_no_params(self, sample_evaluation):
        """Test that base metric without params shows base name."""
        summary = sample_evaluation.metrics.dataset_summary()
        assert summary.short_name == "Summary"

    def test_base_metric_long_name_no_params(self, sample_evaluation):
        """Test that base metric without params shows base long name."""
        summary = sample_evaluation.metrics.dataset_summary()
        assert summary.long_name == "Dataset Summary"

    def test_parameterized_metric_short_name_includes_params(self, sample_evaluation):
        """Test that parameterized metric includes params in short name."""
        relaxed_key_term_recall = sample_evaluation.metrics.relaxed_key_term_recall(
            vocab="medical_terms", threshold=0.5
        )
        assert "threshold=0.5" in relaxed_key_term_recall.short_name
        assert relaxed_key_term_recall.short_name.startswith("RKTR (")

    def test_parameterized_metric_long_name_includes_params(self, sample_evaluation):
        """Test that parameterized metric includes params in long name."""
        relaxed_key_term_recall = sample_evaluation.metrics.relaxed_key_term_recall(
            vocab="medical_terms", threshold=0.5
        )
        assert "threshold=0.5" in relaxed_key_term_recall.long_name
        assert relaxed_key_term_recall.long_name.startswith("Relaxed Key-Term Recall (")

    def test_multiple_params_in_name(self, sample_evaluation):
        """Test that multiple parameters are shown in name."""
        # RKTR exposes several params; check that more than one is rendered in the name.
        relaxed_key_term_recall = sample_evaluation.metrics.relaxed_key_term_recall(
            vocab="medical_terms", threshold=0.5
        )
        assert "threshold=0.5" in relaxed_key_term_recall.short_name
        assert "vocab=medical_terms" in relaxed_key_term_recall.short_name


class TestRelaxedKeyTermRecallParameterization:
    """Test suite for parameterization on a real parameterized metric (RKTR)."""

    @pytest.fixture
    def keyword_evaluation(self):
        """Create a evaluation with keywords for testing."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="medical_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetis",
        )
        return evaluation

    def test_default_threshold(self, keyword_evaluation):
        """Test that default threshold is set correctly."""
        relaxed_key_term_recall = keyword_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms")
        assert relaxed_key_term_recall.params.threshold == 0.0

    def test_custom_threshold(self, keyword_evaluation):
        """Test that custom threshold can be set."""
        relaxed_key_term_recall = keyword_evaluation.metrics.relaxed_key_term_recall(
            vocab="medical_terms", threshold=0.1
        )
        assert relaxed_key_term_recall.params.threshold == 0.1

    def test_short_name_includes_threshold(self, keyword_evaluation):
        """Test that RKTR short name includes threshold parameter."""
        relaxed_key_term_recall = keyword_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms")
        assert "threshold=0.0" in relaxed_key_term_recall.short_name

    def test_computes_with_threshold(self, keyword_evaluation):
        """Test that RKTR correctly uses threshold in computation."""
        # This is a basic integration test to ensure it doesn't crash
        relaxed_key_term_recall = keyword_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms")
        _ = relaxed_key_term_recall.num_relaxed_matches
        _ = relaxed_key_term_recall.num_ref_terms


class TestExampleMetricParamsAccess:
    """Test suite for ExampleMetric params property."""

    @pytest.fixture
    def keyword_evaluation(self):
        """Create a evaluation with keywords for testing."""
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="medical_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetis",
        )
        return evaluation

    def test_example_metric_has_params_property(self, keyword_evaluation):
        """Test that ExampleMetric has params property."""
        example = keyword_evaluation.examples[0]
        rktr_example = example.metrics.relaxed_key_term_recall(vocab="medical_terms")
        assert hasattr(rktr_example, "params")

    def test_example_metric_params_matches_parent(self, keyword_evaluation):
        """Test that ExampleMetric params matches parent metric params."""
        relaxed_key_term_recall = keyword_evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms")
        example = keyword_evaluation.examples[0]
        rktr_example = example.metrics.relaxed_key_term_recall(vocab="medical_terms")
        assert rktr_example.params == relaxed_key_term_recall.params

    def test_example_metric_params_with_custom_threshold(self, keyword_evaluation):
        """Test that ExampleMetric gets custom params from parent."""
        relaxed_key_term_recall = keyword_evaluation.metrics.relaxed_key_term_recall(
            vocab="medical_terms", threshold=0.1
        )
        # Force creation of example metric
        _ = relaxed_key_term_recall.num_relaxed_matches
        example = keyword_evaluation.examples[0]
        # Access the example metric for the parameterized parent
        # This requires getting it through the parameterized parent's cache
        rktr_example = relaxed_key_term_recall[example.index]
        assert rktr_example.params.threshold == 0.1


class TestCacheKeyGeneration:
    """Test suite for cache key generation."""

    def test_make_cache_key_empty_params(self):
        """Test cache key generation with empty params."""
        from bewer.metrics.base import MetricCollection

        key = MetricCollection._make_cache_key()
        assert key == ()

    def test_make_cache_key_single_param(self):
        """Test cache key generation with single parameter."""
        from bewer.metrics.base import MetricCollection

        key = MetricCollection._make_cache_key(threshold=0.5)
        assert key == (("threshold", 0.5),)

    def test_make_cache_key_multiple_params(self):
        """Test cache key generation with multiple parameters."""
        from bewer.metrics.base import MetricCollection

        key = MetricCollection._make_cache_key(threshold=0.5, ignore_insertions=True)
        # Sorted by key name
        assert key == (("ignore_insertions", True), ("threshold", 0.5))

    def test_make_cache_key_non_hashable_params(self):
        """Test that cache key with non-hashable parameters cannot be used as dict key."""
        from bewer.metrics.base import MetricCollection

        # _make_cache_key succeeds, but the result cannot be hashed
        key = MetricCollection._make_cache_key(config={"a": [1, 2, 3]})
        assert isinstance(key, tuple)

        # But trying to use it as a dict key raises TypeError
        with pytest.raises(TypeError):
            test_dict = {}
            test_dict[key] = "value"

    def test_make_cache_key_consistent(self):
        """Test that cache key is consistent for same params."""
        from bewer.metrics.base import MetricCollection

        key1 = MetricCollection._make_cache_key(threshold=0.5, value=1)
        key2 = MetricCollection._make_cache_key(threshold=0.5, value=1)
        assert key1 == key2

    def test_make_cache_key_order_independent(self):
        """Test that cache key is order-independent for params."""
        from bewer.metrics.base import MetricCollection

        key1 = MetricCollection._make_cache_key(a=1, b=2)
        key2 = MetricCollection._make_cache_key(b=2, a=1)
        assert key1 == key2


class TestDeclarativeHyperparams:
    """Test suite for declarative hyperparameters."""

    def test_metric_without_params_rejects_params(self):
        """Test that metrics without param_schema reject all parameters."""
        from bewer import Evaluation

        evaluation = Evaluation()
        evaluation.add(ref="hello world", hyp="hello world")

        # WER doesn't define param_schema, so it should reject params
        with pytest.raises(ValueError) as exc_info:
            evaluation.metrics.dataset_summary(threshold=0.5)
        assert "does not accept parameters" in str(exc_info.value)

    def test_metric_with_optional_hyperparam_uses_default(self):
        """Test that optional hyperparams use defaults when not provided."""
        from bewer import Evaluation

        config = get_config("base").clone().add_vocabulary(Vocabulary(name="medical_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetis",
        )

        # RKTR has threshold with default 0.0
        relaxed_key_term_recall = evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms")
        assert relaxed_key_term_recall.params.threshold == 0.0

    def test_metric_with_optional_hyperparam_can_override(self):
        """Test that optional hyperparams can be overridden."""
        from bewer import Evaluation

        config = get_config("base").clone().add_vocabulary(Vocabulary(name="medical_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetis",
        )

        # Override threshold
        relaxed_key_term_recall = evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms", threshold=0.5)
        assert relaxed_key_term_recall.params.threshold == 0.5

    def test_metric_rejects_unknown_hyperparam(self):
        """Test that unknown hyperparams are rejected with helpful message."""
        from bewer import Evaluation

        config = get_config("base").clone().add_vocabulary(Vocabulary(name="medical_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetis",
        )

        # Try to set unknown param
        with pytest.raises(ValueError) as exc_info:
            evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms", unknown_param=123)
        assert "Unknown parameter" in str(exc_info.value)
        assert "unknown_param" in str(exc_info.value)
        assert "Valid parameters:" in str(exc_info.value)
        assert "threshold" in str(exc_info.value)

    def test_metric_validates_hyperparam_type(self):
        """Test that hyperparam types are validated."""
        from bewer import Evaluation

        config = get_config("base").clone().add_vocabulary(Vocabulary(name="medical_terms", terms=["diabetes"]))
        evaluation = Evaluation(config=config)
        evaluation.add(
            ref="the patient has diabetes",
            hyp="the patient has diabetis",
        )

        # Try to set wrong type
        with pytest.raises(TypeError) as exc_info:
            evaluation.metrics.relaxed_key_term_recall(vocab="medical_terms", threshold="not a float")
        assert "must be float" in str(exc_info.value)


class TestRequiredHyperparams:
    """Test suite for required hyperparameters."""

    @pytest.fixture
    def sample_evaluation(self):
        """Create a sample evaluation for testing."""
        evaluation = Evaluation()
        evaluation.add(ref="hello world", hyp="hello world")
        evaluation.add(ref="foo bar", hyp="foo baz")
        return evaluation

    def test_required_hyperparam_raises_on_construction(self, sample_evaluation):
        """Test that missing required hyperparams raise error eagerly at construction."""
        # Create a test metric with required param
        from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, metric_property

        class TestMetricExample(ExampleMetric):
            @metric_property(type="main")
            def value(self) -> float:
                return 0.5

        @METRIC_REGISTRY.register("test_required")
        class TestRequiredMetric(Metric):
            short_name_base = "Test"
            long_name_base = "Test Metric"
            description = "Test metric with required param"
            example_cls = TestMetricExample

            @dataclass
            class param_schema(MetricParams):
                threshold: float

            @metric_property(type="main")
            def value(self) -> float:
                threshold = self.params.threshold
                return sum(em.value for em in self if em.value >= threshold)

        # Try to construct without providing required param — error is eager
        with pytest.raises(ValueError) as exc_info:
            sample_evaluation.metrics.test_required()
        assert "Missing required parameters" in str(exc_info.value)
        assert "threshold" in str(exc_info.value)

    def test_required_hyperparam_works_when_provided(self, sample_evaluation):
        """Test that required hyperparams work when provided."""
        from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, metric_property

        class TestMetricExample2(ExampleMetric):
            @metric_property(type="main")
            def value(self) -> float:
                return 0.5

        @METRIC_REGISTRY.register("test_required2")
        class TestRequiredMetric2(Metric):
            short_name_base = "Test2"
            long_name_base = "Test Metric 2"
            description = "Test metric with required param"
            example_cls = TestMetricExample2

            @dataclass
            class param_schema(MetricParams):
                threshold: float

            @metric_property(type="main")
            def value(self) -> float:
                threshold = self.params.threshold
                return threshold * 2

        # Provide required param - should work
        result = sample_evaluation.metrics.test_required2(threshold=0.5).value
        assert result == 1.0

    def test_mixed_required_and_optional_params(self, sample_evaluation):
        """Test metrics with both required and optional hyperparams."""
        from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, metric_property

        class TestMetricExample3(ExampleMetric):
            @metric_property(type="main")
            def value(self) -> float:
                return 0.5

        @METRIC_REGISTRY.register("test_mixed")
        class TestMixedMetric(Metric):
            short_name_base = "TestMixed"
            long_name_base = "Test Mixed Metric"
            description = "Test metric with mixed params"
            example_cls = TestMetricExample3

            @dataclass
            class param_schema(MetricParams):
                threshold: float
                min_length: int = 1

            @metric_property(type="main")
            def value(self) -> float:
                threshold = self.params.threshold
                min_length = self.params.min_length
                return threshold * min_length

        # Missing required param — error is eager at construction
        with pytest.raises(ValueError) as exc_info:
            sample_evaluation.metrics.test_mixed()
        assert "threshold" in str(exc_info.value)

        # Provide only required param - should use default for optional
        result = sample_evaluation.metrics.test_mixed(threshold=0.5).value
        assert result == 0.5  # 0.5 * 1 (default min_length)

        # Provide both params
        result = sample_evaluation.metrics.test_mixed(threshold=0.5, min_length=3).value
        assert result == 1.5  # 0.5 * 3

    def test_params_printed_in_definition_order(self, sample_evaluation):
        """Test that parameters are printed in the order they're defined in param_schema."""
        from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, metric_property

        class TestMetricExample4(ExampleMetric):
            @metric_property(type="main")
            def value(self) -> float:
                return 0.5

        @METRIC_REGISTRY.register("test_param_order")
        class TestParamOrderMetric(Metric):
            short_name_base = "TestOrder"
            long_name_base = "Test Parameter Order"
            description = "Test metric with multiple params"
            example_cls = TestMetricExample4

            @dataclass
            class param_schema(MetricParams):
                alpha: str = "a"
                beta: int = 2
                gamma: float = 3.0

            @metric_property(type="main")
            def value(self) -> float:
                return 1.0

        # Set params in different order than definition
        metric = sample_evaluation.metrics.test_param_order(gamma=5.0, alpha="z", beta=9)

        # Check that short_name shows params in definition order (alpha, beta, gamma)
        # not in the order they were provided (gamma, alpha, beta)
        assert metric.short_name == "TestOrder (alpha=z, beta=9, gamma=5.0)"
        assert metric.long_name == "Test Parameter Order (alpha=z, beta=9, gamma=5.0)"
