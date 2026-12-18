"""Tests for bewer.key_term module."""

from bewer import Evaluation, Vocabulary, get_config
from bewer.core.text import Text, TextType, TokenList
from bewer.key_term import KeyTerm, KeyTermMatch, KeyTermTrie
from bewer.key_term.trie import _remove_subset_matches
from bewer.preprocessing.context import set_pipeline


class TestKeyTermInit:
    """Tests for KeyTerm initialization."""

    def test_is_subclass_of_text(self):
        """Test that KeyTerm is a subclass of Text."""
        assert issubclass(KeyTerm, Text)

    def test_text_type_is_key_term(self, sample_evaluation):
        """Test that KeyTerm always has TextType.KEY_TERM."""
        kt = KeyTerm("hello", config=sample_evaluation.config)
        assert kt.text_type == TextType.KEY_TERM

    def test_isinstance_text(self, sample_evaluation):
        """Test that KeyTerm instances are also Text instances."""
        kt = KeyTerm("hello", config=sample_evaluation.config)
        assert isinstance(kt, Text)
        assert isinstance(kt, KeyTerm)


class TestKeyTermProperties:
    """Tests for inherited standardized and tokens properties."""

    def test_standardized(self, sample_evaluation):
        """Test that standardized property works on KeyTerm."""
        kt = KeyTerm("hello", config=sample_evaluation.config)
        assert isinstance(kt.standardized, str)

    def test_tokens(self, sample_evaluation):
        """Test that tokens property works on KeyTerm."""
        kt = KeyTerm("hello", config=sample_evaluation.config)
        assert isinstance(kt.tokens, TokenList)
        assert len(kt.tokens) == 1


class TestKeyTermTrieFindInTokens:
    """Tests for KeyTermTrie.find_in_tokens() method."""

    def test_single_token_found(self, sample_evaluation):
        """Test finding a single-token key term in a token list."""
        sample_evaluation.add("the quick brown fox", "the quick brown dog")
        example = sample_evaluation.examples[-1]
        trie = KeyTermTrie({KeyTerm("fox", config=sample_evaluation.config)})
        ref_tokens = example.ref.tokens
        matches, _ = trie.find_in_tokens(ref_tokens)
        assert len(matches) == 1
        assert ref_tokens[matches[0]][0].standardized == "fox"

    def test_single_token_multiple_occurrences(self, sample_evaluation):
        """Test finding a token that appears multiple times."""
        sample_evaluation.add("the fox and the fox", "the fox")
        example = sample_evaluation.examples[-1]
        trie = KeyTermTrie({KeyTerm("fox", config=sample_evaluation.config)})
        matches, _ = trie.find_in_tokens(example.ref.tokens)
        assert len(matches) == 2

    def test_multi_token_key_term(self, sample_evaluation):
        """Test finding a multi-token key term contiguously."""
        sample_evaluation.add("the quick brown fox", "the quick dog")
        example = sample_evaluation.examples[-1]
        trie = KeyTermTrie({KeyTerm("quick brown", config=sample_evaluation.config)})
        ref_tokens = example.ref.tokens
        matches, _ = trie.find_in_tokens(ref_tokens)
        assert len(matches) == 1
        matched_tokens = ref_tokens[matches[0]]
        assert len(matched_tokens) == 2
        assert matched_tokens.standardized == ["quick", "brown"]

    def test_no_match(self, sample_evaluation):
        """Test that non-matching key term returns empty list."""
        sample_evaluation.add("hello world", "hello world")
        trie = KeyTermTrie({KeyTerm("hello", config=sample_evaluation.config)})
        # Search in a different example's tokens where "hello" doesn't appear
        other_tokens = sample_evaluation.examples[1].ref.tokens  # "the quick brown fox"
        matches, _ = trie.find_in_tokens(other_tokens)
        assert len(matches) == 0

    def test_returns_slices(self, sample_evaluation):
        """Test that matches are slice instances."""
        sample_evaluation.add("the quick brown fox", "the quick")
        example = sample_evaluation.examples[-1]
        trie = KeyTermTrie({KeyTerm("brown", config=sample_evaluation.config)})
        matches, _ = trie.find_in_tokens(example.ref.tokens)
        assert all(isinstance(m, slice) for m in matches)

    def test_matched_key_term_returned(self, sample_evaluation):
        """find_in_tokens returns the KeyTerm object that produced each match."""
        sample_evaluation.add("hello world", "hello world")
        example = sample_evaluation.examples[-1]
        kt = KeyTerm("hello", config=sample_evaluation.config)
        trie = KeyTermTrie({kt})
        _, key_terms = trie.find_in_tokens(example.ref.tokens)
        assert key_terms == [kt]

    def test_no_key_terms_when_unmatched(self, sample_evaluation):
        """find_in_tokens returns no key terms when nothing matches."""
        sample_evaluation.add("hello world", "hello world")
        example = sample_evaluation.examples[-1]
        kt = KeyTerm("nonexistent", config=sample_evaluation.config)
        trie = KeyTermTrie({kt})
        _, key_terms = trie.find_in_tokens(example.ref.tokens)
        assert key_terms == []


class TestKeyTermRepr:
    """Tests for KeyTerm.__repr__()."""

    def test_repr(self, sample_evaluation):
        """Test that repr shows KeyTerm prefix."""
        kt = KeyTerm("hello", config=sample_evaluation.config)
        assert "KeyTerm" in repr(kt)
        assert "hello" in repr(kt)


class TestTokenListIndices:
    """Tests for TokenList.indices() method."""

    def test_single_match(self, sample_evaluation):
        """Test finding a single matching token."""
        tokens = sample_evaluation.examples[1].ref.tokens  # "the quick brown fox"
        indices = tokens.indices("fox")
        assert indices == {3}

    def test_no_match(self, sample_evaluation):
        """Test that non-matching text returns empty set."""
        tokens = sample_evaluation.examples[1].ref.tokens  # "the quick brown fox"
        indices = tokens.indices("nonexistent")
        assert indices == set()

    def test_multiple_matches(self, sample_evaluation):
        """Test finding multiple matching tokens."""
        sample_evaluation.add("the fox and the fox", "the fox")
        tokens = sample_evaluation.examples[-1].ref.tokens
        indices = tokens.indices("the")
        assert indices == {0, 3}

    def test_standardized_mode(self, sample_evaluation):
        """Test using standardized text for comparison."""
        tokens = sample_evaluation.examples[1].ref.tokens  # "the quick brown fox"
        indices = tokens.indices("fox", normalized=False)
        assert indices == {3}


class TestRemoveSubsetMatches:
    """Tests for _remove_subset_matches() function."""

    def test_empty_input(self):
        assert _remove_subset_matches([]) == []

    def test_no_overlaps(self):
        matches = [slice(0, 1), slice(2, 3), slice(5, 7)]
        result = _remove_subset_matches(matches)
        assert len(result) == 3

    def test_subset_removed(self):
        """A shorter match contained within a longer match is removed."""
        matches = [slice(1, 4), slice(1, 3)]
        result = _remove_subset_matches(matches)
        assert result == [slice(1, 4)]

    def test_adjacent_kept(self):
        """Adjacent non-overlapping matches are preserved."""
        matches = [slice(0, 2), slice(2, 4)]
        result = _remove_subset_matches(matches)
        assert len(result) == 2

    def test_identical_deduplicated(self):
        """Identical matches are deduplicated to one."""
        matches = [slice(1, 3), slice(1, 3)]
        result = _remove_subset_matches(matches)
        assert result == [slice(1, 3)]


class TestTextGetKeyTermMatchesAllowSubsets:
    """Tests for KeyTermTrie.find_matches() with allow_subset_matches parameter."""

    def test_allow_subset_matches_true_returns_all(self, sample_evaluation):
        """With allow_subset_matches=True (default), overlapping key terms both match."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("phrases", terms=["quick", "quick brown"]))
        )
        evaluation.add(
            "the quick brown fox",
            "the quick brown fox",
        )
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["phrases"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref, allow_subset_matches=True)
        assert len(matches) == 2

    def test_allow_subset_matches_false_keeps_longer(self, sample_evaluation):
        """With allow_subset_matches=False, the shorter overlapping match is removed."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("phrases", terms=["quick", "quick brown"]))
        )
        evaluation.add(
            "the quick brown fox",
            "the quick brown fox",
        )
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["phrases"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref, allow_subset_matches=False)
        assert len(matches) == 1
        assert matches[0].tokens.standardized == ["quick", "brown"]


class TestKeyTermTrieAddCapitalized:
    """Tests for KeyTermTrie with add_capitalized parameter."""

    def test_add_capitalized_matches_sentence_start(self, sample_evaluation):
        """Under normalizer="none" with add_capitalized=True, matches capitalized variant."""
        sample_evaluation.add("Hello world", "Hello world")
        example = sample_evaluation.examples[-1]
        kt = KeyTerm("hello", config=sample_evaluation.config)
        with set_pipeline(normalizer="none"):
            trie = KeyTermTrie({kt}, add_capitalized=True)
            matches, _ = trie.find_in_tokens(example.ref.tokens)
        assert len(matches) == 1

    def test_no_capitalized_misses_sentence_start(self, sample_evaluation):
        """Under normalizer="none" with add_capitalized=False, does not match capitalized text."""
        sample_evaluation.add("Hello world", "Hello world")
        example = sample_evaluation.examples[-1]
        kt = KeyTerm("hello", config=sample_evaluation.config)
        with set_pipeline(normalizer="none"):
            trie = KeyTermTrie({kt}, add_capitalized=False)
            matches, _ = trie.find_in_tokens(example.ref.tokens)
        assert len(matches) == 0


class TestKeyTermTrieNormalizer:
    """Tests that KeyTermTrie matches in the active normalizer's token form."""

    def test_default_normalizer_matches_case_insensitively(self, sample_evaluation):
        """The lowercasing default normalizer makes matching case-insensitive."""
        sample_evaluation.add("Hello world", "Hello world")
        kt = KeyTerm("hello", config=sample_evaluation.config)
        trie = KeyTermTrie({kt})
        matches, _ = trie.find_in_tokens(sample_evaluation.examples[-1].ref.tokens)
        assert len(matches) == 1

    def test_none_normalizer_matches_standardized_tokens(self, sample_evaluation):
        """Under normalizer="none", matching compares standardized tokens and is case-sensitive."""
        sample_evaluation.add("Hello hello", "Hello hello")
        kt = KeyTerm("hello", config=sample_evaluation.config)
        with set_pipeline(normalizer="none"):
            trie = KeyTermTrie({kt})
            matches, _ = trie.find_in_tokens(sample_evaluation.examples[-1].ref.tokens)
        assert matches == [slice(1, 2)]


class TestKeyTermMatch:
    """Tests for the structured KeyTermMatch returned by find_matches()."""

    def test_returns_key_term_match_instances(self, sample_evaluation):
        """find_matches returns KeyTermMatch objects, not raw slices."""
        evaluation = Evaluation(config=get_config("base").clone().add_vocabulary(Vocabulary("med", terms=["diabetes"])))
        evaluation.add("the patient has diabetes", "the patient has diabetes")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["med"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(example.ref)
        assert len(matches) == 1
        assert all(isinstance(m, KeyTermMatch) for m in matches)

    def test_span_and_token_slice(self, sample_evaluation):
        """start/stop are token indices and token_slice indexes the parent TokenList."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("phrases", terms=["quick brown"]))
        )
        evaluation.add("the quick brown fox", "the quick brown fox")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["phrases"]
        matcher = vocab.build_matcher(evaluation)
        (match,) = matcher.find_matches(example.ref)
        assert (match.start, match.stop) == (1, 3)
        assert match.token_slice == slice(1, 3)
        assert example.ref.tokens[match.token_slice].standardized == ["quick", "brown"]

    def test_references_and_derived_fields(self, sample_evaluation):
        """src/key_term references and the derived tokens are correct."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("phrases", terms=["quick brown"]))
        )
        evaluation.add("the quick brown fox", "the quick brown fox")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["phrases"]
        matcher = vocab.build_matcher(evaluation)
        (match,) = matcher.find_matches(example.ref)
        assert match.src is example.ref
        assert isinstance(match.key_term, KeyTerm)
        assert match.key_term.raw == "quick brown"
        assert match.tokens.standardized == ["quick", "brown"]

    def test_side_reflects_ref_vs_hyp(self, sample_evaluation):
        """side mirrors the parent text's TextType for both ref and hyp matches."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["brown"]))
        )
        evaluation.add("the brown fox", "the brown dog")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["animals"]
        matcher = vocab.build_matcher(evaluation)
        (ref_match,) = matcher.find_matches(example.ref)
        (hyp_match,) = matcher.find_matches(example.hyp)
        assert ref_match.side == TextType.REF
        assert hyp_match.side == TextType.HYP

    def test_matched_tokens_preserve_original_casing(self, sample_evaluation):
        """The matched tokens are the standardized text even when matching is case-insensitive."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("greetings", terms=["hello"]))
        )
        evaluation.add("Hello World", "hello world")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["greetings"]
        matcher = vocab.build_matcher(evaluation)
        (match,) = matcher.find_matches(example.ref)
        assert match.tokens.standardized == ["Hello"]
        assert match.key_term.raw == "hello"

    def test_subset_removal_keeps_richer_object(self, sample_evaluation):
        """With allow_subset_matches=False the surviving longer match is a KeyTermMatch."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("phrases", terms=["quick", "quick brown"]))
        )
        evaluation.add("the quick brown fox", "the quick brown fox")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["phrases"]
        matcher = vocab.build_matcher(evaluation)
        (match,) = matcher.find_matches(example.ref, allow_subset_matches=False)
        assert isinstance(match, KeyTermMatch)
        assert match.tokens.standardized == ["quick", "brown"]

    def test_colliding_key_terms_resolve_deterministically(self, sample_evaluation):
        """When distinct raw terms collapse to the same token pattern, the reported key term
        is deterministic: the lexicographically smallest raw wins (here "Diabetes" < "diabetes")."""
        evaluation = Evaluation(
            config=get_config("base").clone().add_vocabulary(Vocabulary("med", terms=["diabetes", "Diabetes"]))
        )
        evaluation.add("the patient has diabetes", "the patient has diabetes")
        example = evaluation.examples[-1]
        vocab = evaluation.config.vocabularies["med"]
        matcher = vocab.build_matcher(evaluation)
        (match,) = matcher.find_matches(example.ref)
        assert match.key_term.raw == "Diabetes"
