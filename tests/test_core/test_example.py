"""Tests for bewer.core.example module."""

import pytest

from bewer import Evaluation, Vocabulary, get_config
from bewer.core.example import Example
from bewer.core.text import Text, TextType


class TestExampleStandalone:
    """Tests for an Example constructed without a parent Evaluation (src=None)."""

    def test_constructs_without_evaluation(self, config):
        """A standalone Example can be built given only a BewerConfig."""
        example = Example("a b c", "a x c", config=config)
        assert example.src is None
        assert example.ref.tokens.standardized == ["a", "b", "c"]

    def test_vocabs_empty_without_evaluation(self, config):
        """vocabs is empty for an Example with no parent Evaluation."""
        example = Example("a b c", "a x c", config=config)
        assert example.vocabs == set()

    def test_metrics_raise_clear_error(self, config):
        """Evaluation-backed metrics are unavailable for a parentless Example."""
        example = Example("a b c", "a x c", config=config)
        with pytest.raises(ValueError, match="without a parent Evaluation"):
            example.metrics.wer()


class TestExampleInit:
    """Tests for Example.__init__()."""

    def test_creates_ref_text_object(self, sample_example):
        """Test that Example creates ref as Text object."""
        assert isinstance(sample_example.ref, Text)
        assert sample_example.ref.raw == "hello world"

    def test_creates_hyp_text_object(self, sample_example):
        """Test that Example creates hyp as Text object."""
        assert isinstance(sample_example.hyp, Text)
        assert sample_example.hyp.raw == "hello world"

    def test_ref_text_type(self, sample_example):
        """Test that ref has correct TextType."""
        assert sample_example.ref.text_type == TextType.REF

    def test_hyp_text_type(self, sample_example):
        """Test that hyp has correct TextType."""
        assert sample_example.hyp.text_type == TextType.HYP

    def test_index_property(self, sample_evaluation):
        """Test that examples have correct indices."""
        assert sample_evaluation.examples[0].index == 0
        assert sample_evaluation.examples[1].index == 1
        assert sample_evaluation.examples[2].index == 2

    def test_src_property(self, sample_example):
        """Test that src property returns the evaluation."""
        assert sample_example.src is not None


class TestExamplePrepareAndValidateKeyTerms:
    """Tests for Example key term preparation and validation."""

    def test_key_term_not_in_ref_no_matches(self):
        """Test that key term not in reference produces no matches."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("missing", terms=["nonexistent"]))
        evaluation = Evaluation(config=config)
        evaluation.add("hello world", "hello world")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["missing"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref)
        assert len(matches) == 0

    def test_case_insensitive_key_term_matching(self):
        """Test that key term matching is case insensitive."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("greetings", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add("Hello World", "hello world")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["greetings"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref)
        assert len(matches) == 1
        assert matches[0].tokens.standardized == ["Hello"]

    def test_empty_key_term_list_resolves_without_error(self):
        """Test that an empty key term list does not cause key term match resolution to fail."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("greetings", terms=[]))
        evaluation = Evaluation(config=config)
        evaluation.add("hello world", "hello world")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["greetings"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref)
        assert matches == []


class TestExampleVocabs:
    """Tests for Example.vocabs property."""

    def test_vocabs_includes_config_vocabularies(self, sample_evaluation):
        """Test that vocabs includes vocabularies declared in the config."""
        example = sample_evaluation.examples[0]
        assert "orthographically_complex_terms" in example.vocabs

    def test_vocabs_includes_global_evaluation_vocabs(self):
        """Test that vocabs includes global key term vocabularies from the parent evaluation."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("global_terms", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add("hello world", "hello world")
        example = evaluation.examples[0]
        assert "global_terms" in example.vocabs


class TestExampleRepr:
    """Tests for Example.__repr__()."""

    def test_repr_short_texts(self, sample_example):
        """Test repr with short texts."""
        repr_str = repr(sample_example)
        assert "Example" in repr_str
        assert "ref=" in repr_str
        assert "hyp=" in repr_str
        assert "hello world" in repr_str

    def test_repr_long_texts(self, sample_evaluation):
        """Test repr truncates long texts."""
        long_text = "a" * 100
        sample_evaluation.add(long_text, long_text)
        example = sample_evaluation.examples[-1]
        repr_str = repr(example)
        assert "..." in repr_str


class TestExampleHash:
    """Tests for Example.__hash__()."""

    def test_hash_includes_ref_and_hyp(self, sample_evaluation):
        """Test that hash is based on ref, hyp, and index."""
        example1 = sample_evaluation.examples[0]
        example2 = sample_evaluation.examples[0]
        assert hash(example1) == hash(example2)

    def test_different_examples_different_hash(self, sample_evaluation):
        """Test that different examples have different hashes."""
        example1 = sample_evaluation.examples[0]
        example2 = sample_evaluation.examples[1]
        assert hash(example1) != hash(example2)


class TestTextGetKeyTermMatches:
    """Tests for key-term matching using global and local key terms."""

    def test_global_key_terms_both_matched(self):
        """Global vocab (from config) produces all matches by default."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox", "brown"]))
        evaluation = Evaluation(config=config)
        evaluation.add("the quick brown fox", "the quick brown dog")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["animals"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref)
        matched_standardized = sorted(m.tokens.standardized for m in matches)
        assert ["brown"] in matched_standardized
        assert ["fox"] in matched_standardized

    def test_global_key_terms_match_count(self):
        """Global key terms produce the expected number of matches."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add("the quick brown fox", "the quick brown dog")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["animals"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref)
        assert len(matches) == 1

    def test_allow_subset_matches_true_deduplicates_exact(self):
        """With allow_subset_matches=True, exact duplicate matches from global vocab are deduplicated."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add("the quick brown fox", "the quick brown dog")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["animals"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref, allow_subset_matches=True)
        assert len(matches) == 1

    def test_allow_subset_matches_false_deduplicates(self):
        """With allow_subset_matches=False, subset matches from global vocab are deduplicated."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add("the quick brown fox", "the quick brown dog")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["animals"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref, allow_subset_matches=False)
        assert len(matches) == 1


class TestExampleMetrics:
    """Tests for Example.metrics attribute."""

    def test_metrics_collection_exists(self, sample_example):
        """Test that metrics collection is created."""
        assert hasattr(sample_example, "metrics")
        assert sample_example.metrics is not None
