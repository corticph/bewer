"""Tests for bewer.key_term.orthographically_complex_term_extractor and the generic regex extractor."""

import pytest
import regex

from bewer import Evaluation, Vocabulary, get_config
from bewer.key_term import (
    ORTHOGRAPHICALLY_COMPLEX_TERM_DEFAULT_PATTERN,
    OrthographicallyComplexTermExtractor,
    RegexExtractor,
    match_token_regex,
)
from bewer.preprocessing.context import set_pipeline


@pytest.fixture
def complex_term_context():
    """Activate the pipeline the complex-term metrics run under (no hyphen split, case kept)."""
    with set_pipeline(tokenizer="orthographically_complex_term", normalizer="cased"):
        yield


def _ref_tokens(evaluation):
    """Reference tokens of the first example, under the active pipeline."""
    return evaluation.examples[0].ref.tokens


class TestComplexTermDefaultPattern:
    """The default pattern accepts complex terms and rejects ordinary words/numbers."""

    @pytest.fixture(scope="class")
    def pattern(self):
        return regex.compile(ORTHOGRAPHICALLY_COMPLEX_TERM_DEFAULT_PATTERN)

    @pytest.mark.parametrize(
        "term",
        [
            "MRI",
            "NATO",
            "mmHg",
            "iPhone",
            "mRNA",
            "HbA1c",
            "DNase",
            "CO2",
            "B12",
            "3D",
            "5HT",
            "b12",
            "hello1",
            "THE",
            "OK",
            "μM",
            "ΔG",
            "γδ",
            "CT-scan",
            "pre-MRI",
            "X-ray",
            "D-glucose",
            "T-shirt",
            "5-HT-receptor",
            "random-b12-text",
            "α-helix",
        ],
    )
    def test_accepts_complex_terms(self, pattern, term):
        assert pattern.fullmatch(term) is not None

    @pytest.mark.parametrize(
        "term",
        ["Patient", "hello", "A", "I", "1st", "1er", "2024", "Hello-World", "Patient-Care", "up-to-date", "e-mail"],
    )
    def test_rejects_ordinary_tokens(self, pattern, term):
        assert pattern.fullmatch(term) is None


class TestMatchTokenRegex:
    """match_token_regex returns unit slices for fully-matching tokens."""

    def test_returns_slices_for_matches(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("the MRI showed CO2", "x")
        tokens = _ref_tokens(evaluation)
        pattern = regex.compile(ORTHOGRAPHICALLY_COMPLEX_TERM_DEFAULT_PATTERN)
        spans = match_token_regex(tokens, pattern)
        matched = [tokens[s.start].standardized for s in spans]
        assert all(s.stop - s.start == 1 for s in spans)
        assert matched == ["MRI", "CO2"]

    def test_no_matches_returns_empty(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("the patient is here", "x")
        tokens = _ref_tokens(evaluation)
        assert match_token_regex(tokens, regex.compile(ORTHOGRAPHICALLY_COMPLEX_TERM_DEFAULT_PATTERN)) == []

    def test_is_full_match_not_substring(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("preMRItext", "x")  # contains MRI but token as a whole is matched
        tokens = _ref_tokens(evaluation)
        # "preMRItext" has lowercase-then-uppercase evidence, so it matches as a whole token.
        spans = match_token_regex(tokens, regex.compile(ORTHOGRAPHICALLY_COMPLEX_TERM_DEFAULT_PATTERN))
        assert [tokens[s.start].standardized for s in spans] == ["preMRItext"]

    def test_custom_pattern(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("alpha BETA gamma", "x")
        tokens = _ref_tokens(evaluation)
        spans = match_token_regex(tokens, regex.compile(r"\p{Lu}+"))  # all-uppercase tokens
        assert [tokens[s.start].standardized for s in spans] == ["BETA"]


class TestRegexExtractorBase:
    """The generic RegexExtractor is reusable for other regex-based term families."""

    def test_default_pattern_matches_nothing(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("MRI and CO2", "x")
        assert RegexExtractor()(evaluation) == set()

    def test_explicit_pattern(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("alpha BETA GAMMA delta", "x")
        extractor = RegexExtractor(r"\p{Lu}+")
        assert extractor(evaluation) == {"BETA", "GAMMA"}

    def test_subclass_overrides_default_pattern(self, complex_term_context):
        class AllCapsExtractor(RegexExtractor):
            default_pattern = r"\p{Lu}+"

        evaluation = Evaluation()
        evaluation.add("the FDA approved it", "x")
        assert AllCapsExtractor()(evaluation) == {"FDA"}

    def test_accepts_compiled_pattern(self):
        compiled = regex.compile(r"\p{Lu}+")
        assert RegexExtractor(compiled).pattern is compiled

    def test_repr_includes_pattern(self):
        assert repr(RegexExtractor("[ab]+")) == "RegexExtractor('[ab]+')"


class TestRegexExtractorScansBothSides:
    """RegexExtractor scans references and hypotheses."""

    def test_extracts_from_hypothesis(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("the MRI was clear", "the MRI and HbA1c was clear")
        assert OrthographicallyComplexTermExtractor()(evaluation) == {"MRI", "HbA1c"}

    def test_unions_hypothesis_terms_across_examples(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("an MRI scan", "an MRI scan")
        evaluation.add("a normal reading", "a CO2 reading")
        assert OrthographicallyComplexTermExtractor()(evaluation) == {"MRI", "CO2"}

    def test_hypothesis_term_can_add_reference_occurrences_after_normalization(self):
        """Under the lowercasing default normalizer, hypothesis `MRI` also matches reference `mri`."""
        config = get_config("base").clone()
        config.add_vocabulary(Vocabulary("caps", extractors=[RegexExtractor(r"[A-Z]+")]))
        evaluation = Evaluation(config=config)
        evaluation.add("mri ECG", "MRI")
        ktr = evaluation.metrics.key_term_recall(vocab="caps")
        assert ktr.num_ref_terms == 2
        assert ktr.value == 0.5


class TestOrthographicallyComplexTermExtractor:
    """OrthographicallyComplexTermExtractor harvests complex terms from both sides as a global term set."""

    def test_extracts_complex_terms(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("the patient had an MRI and a CO2 test", "x")
        assert OrthographicallyComplexTermExtractor()(evaluation) == {"MRI", "CO2"}

    def test_preserves_case(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("measured HbA1c and mmHg", "x")
        assert OrthographicallyComplexTermExtractor()(evaluation) == {"HbA1c", "mmHg"}

    def test_keeps_hyphen_compounds_whole(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("ordered a CT-scan and an X-ray", "x")
        assert OrthographicallyComplexTermExtractor()(evaluation) == {"CT-scan", "X-ray"}

    def test_unions_terms_across_examples(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("an MRI scan", "x")
        evaluation.add("a CO2 reading", "x")
        assert OrthographicallyComplexTermExtractor()(evaluation) == {"MRI", "CO2"}

    def test_empty_when_no_complex_terms(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("the patient is doing well", "x")
        assert OrthographicallyComplexTermExtractor()(evaluation) == set()

    def test_custom_pattern(self, complex_term_context):
        evaluation = Evaluation()
        evaluation.add("MRI and CO2", "x")
        extractor = OrthographicallyComplexTermExtractor(pattern=r"\p{Lu}+")  # acronyms only, no alphanumerics
        assert extractor(evaluation) == {"MRI"}

    def test_registers_as_function_vocabulary(self):
        evaluation = Evaluation(
            config=get_config("base")
            .clone()
            .add_vocabulary(Vocabulary("cts", extractors=[OrthographicallyComplexTermExtractor()]))
        )
        evaluation.add("the MRI and CT-scan", "the MRI and CT-scan")
        vocab = evaluation.config.vocabularies["cts"]
        matcher = vocab.build_matcher(evaluation)
        matches = matcher.find_matches(evaluation.examples[0].ref)
        # Resolved under the default key-term-ish context; just assert the vocab resolves.
        assert isinstance(matches, list)

    def test_repr(self):
        assert (
            repr(OrthographicallyComplexTermExtractor())
            == f"OrthographicallyComplexTermExtractor({ORTHOGRAPHICALLY_COMPLEX_TERM_DEFAULT_PATTERN!r})"
        )
