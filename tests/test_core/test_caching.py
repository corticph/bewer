"""Tests for bewer.core.caching module."""

from contextvars import ContextVar

import pytest

from bewer.configs.config import BewerConfig
from bewer.core.caching import _STAGE_INDEX, PipelineCachedProperty, pipeline_cached_property
from bewer.core.text import Text
from bewer.preprocessing.context import (
    PIPELINE_STAGES,
    STANDARDIZER_NAME,
    set_pipeline,
)
from bewer.preprocessing.normalization import Normalizer, Standardizer, Transform, lowercase, nfc
from bewer.preprocessing.tokenization import Tokenizer, strip_punctuation_keep_symbols_pattern


class TestStageIndex:
    """Tests for the _STAGE_INDEX lookup built at import time."""

    def test_all_stages_registered(self):
        """Every context var in PIPELINE_STAGES has an entry."""
        for cv, _ in PIPELINE_STAGES:
            assert cv in _STAGE_INDEX

    def test_first_stage_has_single_context_var(self):
        """The first pipeline stage key contains only itself."""
        first_cv, first_attr = PIPELINE_STAGES[0]
        context_vars, attr = _STAGE_INDEX[first_cv]
        assert context_vars == (first_cv,)
        assert attr == first_attr

    def test_later_stages_include_preceding_vars(self):
        """Each stage's key tuple includes all preceding stages."""
        for i, (cv, attr) in enumerate(PIPELINE_STAGES):
            context_vars, resolved_attr = _STAGE_INDEX[cv]
            expected = tuple(c for c, _ in PIPELINE_STAGES[: i + 1])
            assert context_vars == expected
            assert resolved_attr == attr


class TestPipelineCachedPropertyDescriptor:
    """Tests for the PipelineCachedProperty descriptor directly."""

    def test_class_access_returns_descriptor(self):
        """Accessing the descriptor on the class returns the descriptor itself."""
        STAGE = ContextVar("STAGE", default="default")
        _STAGE_INDEX[STAGE] = ((STAGE,), "funcs")

        class Dummy:
            _cache_value = {}
            _config = None

            @pipeline_cached_property(STAGE)
            def value(self, func):
                return func()

        assert isinstance(Dummy.__dict__["value"], PipelineCachedProperty)
        del _STAGE_INDEX[STAGE]

    def test_set_name_sets_cache_attr(self):
        """__set_name__ derives the cache attribute name correctly."""
        prop = PipelineCachedProperty(
            context_vars=(STANDARDIZER_NAME,),
            pipeline="standardizers",
            compute=lambda self, fn: fn(self.raw),
        )
        prop.__set_name__(object, "standardized")
        assert prop._name == "standardized"
        assert prop._cache_attr == "_cache_standardized"


class TestPipelineCachedPropertyIntegration:
    """Integration tests for pipeline_cached_property using set_pipeline context."""

    def test_cache_hit_returns_same_object(self, sample_text):
        """Accessing the same property twice returns the cached result."""
        std1 = sample_text.standardized
        std2 = sample_text.standardized
        assert std1 is std2

    def test_different_pipeline_produces_different_result(self):
        """Switching the pipeline context var produces a fresh computation."""
        config = BewerConfig(
            standardizers=(Standardizer("default", Transform(nfc)),),
        )
        text = Text(raw="hello world", config=config)

        std_default = text.standardized

        # Register an uppercase standardizer under a new name
        config.standardizers["upper"] = str.upper

        with set_pipeline(standardizer="upper"):
            std_upper = text.standardized

        assert std_default != std_upper
        assert std_upper == "HELLO WORLD"

    def test_cache_is_per_instance(self, sample_evaluation):
        """Each Text instance has its own cache dict."""
        text_a = sample_evaluation.examples[0].ref
        text_b = sample_evaluation.examples[1].ref
        _ = text_a.standardized
        _ = text_b.standardized
        assert text_a._cache_standardized is not text_b._cache_standardized

    def test_raises_when_config_is_none(self):
        """Raises ValueError when _config is None."""
        text = Text(raw="hello", config=None)
        with pytest.raises(ValueError, match="No standardizers found"):
            _ = text.standardized

    def test_raises_when_pipeline_name_not_found(self, sample_evaluation):
        """Raises ValueError when the context var names a missing pipeline entry."""
        text = sample_evaluation.examples[0].ref

        with set_pipeline(standardizer="nonexistent"):
            with pytest.raises(ValueError, match="'nonexistent' not found"):
                _ = text.standardized

    def test_token_normalized_uses_normalizer_stage(self, sample_evaluation):
        """Token.normalized goes through the normalizer pipeline stage."""
        text = sample_evaluation.examples[0].ref
        token = text.tokens[0]  # "hello"
        normalized = token.normalized
        assert isinstance(normalized, str)

    def test_token_normalized_different_normalizers(self):
        """Switching normalizer context produces different normalized values."""
        config = BewerConfig(
            standardizers=(Standardizer("default", Transform(nfc)),),
            tokenizers=(Tokenizer("default", strip_punctuation_keep_symbols_pattern(split_on_escaped="-/")),),
            normalizers=(Normalizer("default", Transform(lowercase)),),
        )
        text = Text(raw="hello world", config=config)
        token = text.tokens[0]

        norm_default = token.normalized

        # Register a shout normalizer under a new name
        config.normalizers["shout"] = lambda s: s.upper() + "!"

        with set_pipeline(normalizer="shout"):
            norm_shout = token.normalized

        assert norm_default != norm_shout
        assert norm_shout == "HELLO!"

    def test_tokens_cache_key_includes_standardizer_and_tokenizer(self, sample_evaluation):
        """The tokens cache key is a tuple of (standardizer, tokenizer) names."""
        text = sample_evaluation.examples[0].ref
        _ = text.tokens
        # Default pipeline names
        assert ("default", "default") in text._cache_tokens

    def test_standardized_cache_key_is_single_value(self, sample_evaluation):
        """The standardized cache key is a single string (not a tuple)."""
        text = sample_evaluation.examples[0].ref
        _ = text.standardized
        assert "default" in text._cache_standardized
