"""Tests for bewer.core.evaluation module."""

import os
import tempfile

import pandas as pd
import pytest

from bewer import Vocabulary, get_config
from bewer.core.evaluation import Evaluation, EvaluationFrozenError, ExampleList, TextList, TextTokenList
from bewer.core.example import Example


class TestEvaluationInit:
    """Tests for Evaluation.__init__()."""

    def test_default_config(self):
        """Test Evaluation initialization with default config."""
        evaluation = Evaluation()
        assert evaluation.config is not None
        assert evaluation.config is not None

    def test_empty_examples_list(self):
        """Test that examples list is initially empty."""
        evaluation = Evaluation()
        assert len(evaluation.examples) == 0

    def test_metrics_collection_created(self):
        """Test that metrics collection is created."""
        evaluation = Evaluation()
        assert evaluation.metrics is not None


class TestEvaluationAdd:
    """Tests for Evaluation.add() method."""

    def test_add_single_example(self, empty_evaluation):
        """Test adding a single example."""
        empty_evaluation.add("hello", "hi")
        assert len(empty_evaluation.examples) == 1

    def test_add_multiple_examples(self, empty_evaluation):
        """Test adding multiple examples."""
        empty_evaluation.add("one", "1")
        empty_evaluation.add("two", "2")
        empty_evaluation.add("three", "3")
        assert len(empty_evaluation.examples) == 3

    def test_added_example_is_example_object(self, empty_evaluation):
        """Test that added item is an Example object."""
        empty_evaluation.add("hello", "hi")
        assert isinstance(empty_evaluation.examples[0], Example)

    def test_added_example_has_correct_text(self, empty_evaluation):
        """Test that added example has correct ref/hyp."""
        empty_evaluation.add("reference text", "hypothesis text")
        assert empty_evaluation.examples[0].ref.raw == "reference text"
        assert empty_evaluation.examples[0].hyp.raw == "hypothesis text"

    def test_added_example_has_correct_index(self, empty_evaluation):
        """Test that added examples have correct indices."""
        empty_evaluation.add("one", "1")
        empty_evaluation.add("two", "2")
        assert empty_evaluation.examples[0].index == 0
        assert empty_evaluation.examples[1].index == 1

    def test_add_with_key_terms(self):
        """Test registering a global key term vocabulary via the config."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add("the quick brown fox", "the quick brown dog")
        assert "animals" in evaluation.examples[0].vocabs
        assert "animals" in evaluation.config.vocabularies
        assert isinstance(evaluation.config.vocabularies["animals"], Vocabulary)


class TestEvaluationLoadPandas:
    """Tests for Evaluation.load_pandas() method."""

    def test_load_basic_dataframe(self, empty_evaluation):
        """Test loading a basic DataFrame."""
        df = pd.DataFrame({"ref": ["hello world", "test phrase"], "hyp": ["hello world", "test sentence"]})
        empty_evaluation.load_pandas(df)
        assert len(empty_evaluation.examples) == 2

    def test_load_custom_column_names(self, empty_evaluation):
        """Test loading DataFrame with custom column names."""
        df = pd.DataFrame({"reference": ["hello", "world"], "hypothesis": ["hi", "earth"]})
        empty_evaluation.load_pandas(df, ref_col="reference", hyp_col="hypothesis")
        assert len(empty_evaluation.examples) == 2
        assert empty_evaluation.examples[0].ref.raw == "hello"
        assert empty_evaluation.examples[0].hyp.raw == "hi"

    def test_load_invalid_type_raises(self, empty_evaluation):
        """Test that loading non-DataFrame raises TypeError."""
        with pytest.raises(TypeError, match="must be a pandas DataFrame"):
            empty_evaluation.load_pandas({"ref": ["hello"], "hyp": ["hi"]})


class TestEvaluationLoadCsv:
    """Tests for Evaluation.load_csv() method."""

    def test_load_csv_file(self, empty_evaluation):
        """Test loading from CSV file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("ref,hyp\n")
            f.write("hello world,hello world\n")
            f.write("test phrase,test sentence\n")
            csv_path = f.name

        try:
            empty_evaluation.load_csv(csv_path)
            assert len(empty_evaluation.examples) == 2
        finally:
            os.unlink(csv_path)

    def test_load_csv_custom_columns(self, empty_evaluation):
        """Test loading CSV with custom column names."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("reference,hypothesis\n")
            f.write("hello,hi\n")
            csv_path = f.name

        try:
            empty_evaluation.load_csv(csv_path, ref_col="reference", hyp_col="hypothesis")
            assert len(empty_evaluation.examples) == 1
            assert empty_evaluation.examples[0].ref.raw == "hello"
        finally:
            os.unlink(csv_path)


class TestEvaluationLoadJsonl:
    """Tests for Evaluation.load_jsonl() method."""

    def test_load_jsonl_file(self, empty_evaluation):
        """Test loading from JSONL file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"ref": "hello world", "hyp": "hello world"}\n')
            f.write('{"ref": "test phrase", "hyp": "test sentence"}\n')
            jsonl_path = f.name

        try:
            empty_evaluation.load_jsonl(jsonl_path)
            assert len(empty_evaluation.examples) == 2
            assert empty_evaluation.examples[0].ref.raw == "hello world"
            assert empty_evaluation.examples[1].hyp.raw == "test sentence"
        finally:
            os.unlink(jsonl_path)

    def test_load_jsonl_custom_columns(self, empty_evaluation):
        """Test loading JSONL with custom column names."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"reference": "hello", "hypothesis": "hi"}\n')
            jsonl_path = f.name

        try:
            empty_evaluation.load_jsonl(jsonl_path, ref_col="reference", hyp_col="hypothesis")
            assert len(empty_evaluation.examples) == 1
            assert empty_evaluation.examples[0].ref.raw == "hello"
            assert empty_evaluation.examples[0].hyp.raw == "hi"
        finally:
            os.unlink(jsonl_path)


class TestEvaluationAddVocabularyFromFile:
    """Tests for attaching a Vocabulary built from a file via add_file()."""

    def test_add_key_term_file(self):
        """Test loading key terms from a file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("fox\nbrown\n")
            key_term_path = f.name

        try:
            config = get_config("base").clone().add_vocabulary(Vocabulary("animals", files=[key_term_path]))
            evaluation = Evaluation(config=config)
            assert "animals" in evaluation.config.vocabularies
            assert isinstance(evaluation.config.vocabularies["animals"], Vocabulary)
        finally:
            os.unlink(key_term_path)

    def test_add_key_term_file_not_found(self, empty_evaluation):
        """Test that nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="not found"):
            Vocabulary(name="animals").add_file("/nonexistent/path/key_terms.txt")

    def test_add_key_term_file_matches_existing_examples(self):
        """Test that key terms from file are matched against existing examples."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("fox\n")
            key_term_path = f.name

        try:
            config = get_config("base").clone().add_vocabulary(Vocabulary("animals", files=[key_term_path]))
            evaluation = Evaluation(config=config)
            evaluation.add("the quick brown fox", "the quick brown dog")
            assert "animals" in evaluation.config.vocabularies
            vocab = evaluation.config.vocabularies["animals"]
            matcher = vocab.build_matcher(evaluation)
            matches = matcher.find_matches(evaluation.examples[0].ref)
            assert len(matches) == 1
        finally:
            os.unlink(key_term_path)


class TestVocabularyAddTermsValidation:
    """Tests for input validation in Vocabulary.add_terms()."""

    def test_add_terms_string_raises(self, empty_evaluation):
        """Test that passing a string raises TypeError."""
        with pytest.raises(TypeError, match="must be an iterable"):
            Vocabulary(name="test").add_terms("not_a_list")

    def test_add_terms_non_iterable_raises(self, empty_evaluation):
        """Test that passing a non-iterable raises TypeError."""
        with pytest.raises(TypeError, match="must be an iterable"):
            Vocabulary(name="test").add_terms(42)


class TestEvaluationRefsHyps:
    """Tests for Evaluation.refs and Evaluation.hyps properties."""

    def test_refs_returns_textlist(self, sample_evaluation):
        """Test that refs property returns TextList."""
        refs = sample_evaluation.refs
        assert isinstance(refs, TextList)

    def test_refs_correct_length(self, sample_evaluation):
        """Test that refs has correct length."""
        refs = sample_evaluation.refs
        assert len(refs) == len(sample_evaluation.examples)

    def test_hyps_returns_textlist(self, sample_evaluation):
        """Test that hyps property returns TextList."""
        hyps = sample_evaluation.hyps
        assert isinstance(hyps, TextList)

    def test_hyps_correct_length(self, sample_evaluation):
        """Test that hyps has correct length."""
        hyps = sample_evaluation.hyps
        assert len(hyps) == len(sample_evaluation.examples)


class TestEvaluationExamplesProperty:
    """Tests for the examples property and the non-container contract of Evaluation."""

    def test_examples_is_examplelist(self, sample_evaluation):
        """Test the examples property returns an ExampleList."""
        assert isinstance(sample_evaluation.examples, ExampleList)

    def test_len(self, sample_evaluation):
        """Test len() on the examples sequence returns correct count."""
        assert len(sample_evaluation.examples) == 3

    def test_getitem(self, sample_evaluation):
        """Test indexing the examples sequence returns correct example."""
        example = sample_evaluation.examples[0]
        assert isinstance(example, Example)
        assert example.ref.raw == "hello world"

    def test_getitem_negative_index(self, sample_evaluation):
        """Test indexing the examples sequence with negative index."""
        example = sample_evaluation.examples[-1]
        assert example.ref.raw == "testing one two three"

    def test_iter(self, sample_evaluation):
        """Test iterating the examples sequence."""
        examples = list(sample_evaluation.examples)
        assert len(examples) == 3
        assert all(isinstance(e, Example) for e in examples)

    def test_not_a_container(self, sample_evaluation):
        """Test the Evaluation itself supports neither len(), indexing nor iteration."""
        with pytest.raises(TypeError):
            len(sample_evaluation)
        with pytest.raises(TypeError):
            sample_evaluation[0]
        with pytest.raises(TypeError):
            iter(sample_evaluation)


class TestEvaluationRepr:
    """Tests for Evaluation.__repr__()."""

    def test_repr(self, sample_evaluation):
        """Test string representation."""
        repr_str = repr(sample_evaluation)
        assert "Evaluation" in repr_str
        assert "3" in repr_str  # number of examples


class TestTextList:
    """Tests for TextList class."""

    def test_raw_property(self, sample_evaluation):
        """Test raw property returns list of strings."""
        refs = sample_evaluation.refs
        raw = refs.raw
        assert isinstance(raw, list)
        assert all(isinstance(r, str) for r in raw)

    def test_standardized_property(self, sample_evaluation):
        """Test standardized property returns list of strings."""
        refs = sample_evaluation.refs
        standardized = refs.standardized
        assert isinstance(standardized, list)
        assert all(isinstance(s, str) for s in standardized)

    def test_tokens_property(self, sample_evaluation):
        """Test tokens property returns TextTokenList."""
        refs = sample_evaluation.refs
        tokens = refs.tokens
        assert isinstance(tokens, TextTokenList)

    def test_slice_returns_textlist(self, sample_evaluation):
        """Test that slicing returns TextList."""
        refs = sample_evaluation.refs
        sliced = refs[0:2]
        assert isinstance(sliced, TextList)
        assert len(sliced) == 2

    def test_add_returns_textlist(self, sample_evaluation):
        """Test that adding TextLists returns TextList."""
        refs = sample_evaluation.refs
        hyps = sample_evaluation.hyps
        combined = refs + hyps
        assert isinstance(combined, TextList)
        assert len(combined) == len(refs) + len(hyps)


class TestEvaluationLanguage:
    """Tests for Evaluation language parameter."""

    def test_default_language_strips_danish_chars(self):
        """Test that default evaluation strips language-specific chars."""
        ds = Evaluation()
        ds.add("patienten har høj blodtryk", "patienten har hoj blodtryk")
        normalized = ds.examples[0].ref.tokens.normalized
        assert "høj" not in normalized
        assert "hoj" in normalized

    def test_danish_language_preserves_chars(self):
        """Test that language='da' retains æ/ø/å in normalization."""
        ds = Evaluation("da")
        ds.add("patienten har høj blodtryk", "patienten har hoj blodtryk")
        normalized = ds.examples[0].ref.tokens.normalized
        assert "høj" in normalized

    def test_german_language_preserves_chars(self):
        """Test that language='de' retains ä/ö/ü/ß in normalization."""
        ds = Evaluation("de")
        ds.add("straße", "strasse")
        normalized = ds.examples[0].ref.tokens.normalized
        assert "straße" in normalized

    def test_french_language_preserves_chars(self):
        """Test that language='fr' retains accented chars in normalization."""
        ds = Evaluation("fr")
        ds.add("café", "cafe")
        normalized = ds.examples[0].ref.tokens.normalized
        assert "café" in normalized

    def test_swedish_language_preserves_chars(self):
        """Test that language='sv' retains å/ä/ö in normalization."""
        ds = Evaluation("sv")
        ds.add("höra är att se med öron och åror", "hora ar att se med oron och aror")
        normalized = ds.examples[0].ref.tokens.normalized
        assert "höra" in normalized
        assert "är" in normalized
        assert "öron" in normalized
        assert "åror" in normalized

    def test_english_language_same_as_default(self):
        """Test that language='en' behaves the same as no language arg."""
        ds_default = Evaluation()
        ds_en = Evaluation("en")
        ds_default.add("café", "cafe")
        ds_en.add("café", "cafe")
        assert ds_default.examples[0].ref.tokens.normalized == ds_en.examples[0].ref.tokens.normalized

    def test_unknown_language_raises(self):
        """Test that an unknown language raises an error."""
        with pytest.raises(KeyError, match="Config 'xx' not found"):
            Evaluation("xx")

    def test_language_does_not_affect_non_language_pipeline(self):
        """Test that language overlay only changes normalizer, not other pipeline steps."""
        ds_default = Evaluation()
        ds_da = Evaluation("da")
        ds_default.add("Hello World", "hello world")
        ds_da.add("Hello World", "hello world")
        # Standardization should be the same
        assert ds_default.examples[0].ref.standardized == ds_da.examples[0].ref.standardized


class TestTextTokenList:
    """Tests for TextTokenList class."""

    def test_standardized_property(self, sample_evaluation):
        """Test standardized property returns nested list."""
        tokens = sample_evaluation.refs.tokens
        standardized = tokens.standardized
        assert isinstance(standardized, list)
        assert isinstance(standardized[0], list)

    def test_normalized_property(self, sample_evaluation):
        """Test normalized property returns nested list."""
        tokens = sample_evaluation.refs.tokens
        normalized = tokens.normalized
        assert isinstance(normalized, list)
        assert isinstance(normalized[0], list)

    def test_flat_property(self, sample_evaluation):
        """Test flat property returns TokenList."""
        tokens = sample_evaluation.refs.tokens
        flat = tokens.flat
        from bewer.core.text import TokenList

        assert isinstance(flat, TokenList)


class TestEvaluationFreeze:
    """Tests for the freeze lifecycle (frozen property, auto-freeze, mutation guards)."""

    def test_new_evaluation_not_frozen(self, empty_evaluation):
        """A freshly created evaluation is not frozen."""
        assert empty_evaluation.is_frozen is False

    def test_requesting_metric_freezes(self, sample_evaluation):
        """Requesting a metric freezes the evaluation."""
        assert sample_evaluation.is_frozen is False
        sample_evaluation.metrics.wer()
        assert sample_evaluation.is_frozen is True

    def test_accessing_metric_factory_does_not_freeze(self, sample_evaluation):
        """Referencing the metric factory without calling it does not freeze."""
        _ = sample_evaluation.metrics.wer  # bound factory, not called
        assert sample_evaluation.is_frozen is False

    def test_list_metrics_does_not_freeze(self, sample_evaluation):
        """Listing metrics does not freeze the evaluation."""
        sample_evaluation.metrics.list_metrics()
        assert sample_evaluation.is_frozen is False

    def test_example_metric_request_freezes(self, sample_evaluation):
        """Requesting an example-level metric also freezes the evaluation."""
        sample_evaluation.examples[0].metrics.wer()
        assert sample_evaluation.is_frozen is True

    def test_manual_freeze(self, empty_evaluation):
        """freeze() sets the frozen flag and is idempotent."""
        empty_evaluation.freeze()
        assert empty_evaluation.is_frozen is True
        empty_evaluation.freeze()  # idempotent, no error
        assert empty_evaluation.is_frozen is True

    def test_building_before_freeze_works(self):
        """Data can be added freely before the evaluation is frozen."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("v", terms=["hello"]))
        evaluation = Evaluation(config=config)
        evaluation.add("hello", "hi")
        assert len(evaluation.examples) == 1

    def test_add_after_freeze_raises(self, sample_evaluation):
        """add() raises once the evaluation is frozen."""
        sample_evaluation.freeze()
        with pytest.raises(EvaluationFrozenError, match="frozen Evaluation"):
            sample_evaluation.add("foo", "bar")

    def test_load_pandas_after_freeze_raises(self, sample_evaluation):
        sample_evaluation.freeze()
        df = pd.DataFrame({"ref": ["a"], "hyp": ["b"]})
        with pytest.raises(EvaluationFrozenError):
            sample_evaluation.load_pandas(df)

    def test_load_csv_after_freeze_raises(self, sample_evaluation, tmp_path):
        sample_evaluation.freeze()
        csv_path = tmp_path / "data.csv"
        csv_path.write_text("ref,hyp\nhello,hi\n")
        with pytest.raises(EvaluationFrozenError):
            sample_evaluation.load_csv(str(csv_path))

    def test_load_jsonl_after_freeze_raises(self, sample_evaluation, tmp_path):
        sample_evaluation.freeze()
        jsonl_path = tmp_path / "data.jsonl"
        jsonl_path.write_text('{"ref": "hello", "hyp": "hi"}\n')
        with pytest.raises(EvaluationFrozenError):
            sample_evaluation.load_jsonl(str(jsonl_path))

    def test_load_dataset_after_freeze_raises(self, sample_evaluation):
        sample_evaluation.freeze()
        with pytest.raises(EvaluationFrozenError):
            sample_evaluation.load_dataset(None)

    def test_add_after_metric_computation_raises(self, sample_evaluation):
        """End-to-end: computing a metric value then adding data raises."""
        sample_evaluation.metrics.wer().value
        with pytest.raises(EvaluationFrozenError):
            sample_evaluation.add("foo", "bar")

    def test_failed_metric_request_does_not_freeze(self):
        """A metric request that raises (bad params) must leave the evaluation modifiable."""
        config = get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add("the quick brown fox", "the quick brown dog")
        with pytest.raises(ValueError):
            evaluation.metrics.key_term_recall(vocab="missing")  # vocab not in evaluation.examples
        assert evaluation.is_frozen is False

    def test_unknown_param_request_does_not_freeze(self, sample_evaluation):
        """An unknown parameter raises and leaves the evaluation unfrozen."""
        with pytest.raises(ValueError):
            sample_evaluation.metrics.wer(bogus=True)
        assert sample_evaluation.is_frozen is False

    def test_pipeline_typo_does_not_freeze(self, sample_evaluation):
        """A typo in a pipeline variant name raises and leaves the evaluation unfrozen."""
        with pytest.raises(ValueError, match="not found"):
            sample_evaluation.metrics.wer(normalizer="defualt")
        assert sample_evaluation.is_frozen is False
        # Recovery: request with the correct name.
        assert sample_evaluation.metrics.wer(normalizer="default").value is not None
        assert sample_evaluation.is_frozen is True


class TestEvaluationClone:
    """Tests for Evaluation.clone()."""

    def test_clone_copies_examples(self, sample_evaluation):
        clone = sample_evaluation.clone()
        assert clone.refs.raw == sample_evaluation.refs.raw
        assert clone.hyps.raw == sample_evaluation.hyps.raw

    def test_clone_is_unfrozen(self, sample_evaluation):
        sample_evaluation.freeze()
        clone = sample_evaluation.clone()
        assert clone.is_frozen is False
        clone.add("foo", "bar")  # modifiable
        assert len(clone.examples) == len(sample_evaluation.examples) + 1

    def test_clone_is_independent(self, empty_evaluation):
        empty_evaluation.add("hello", "hi")
        clone = empty_evaluation.clone()
        clone.add("foo", "bar")
        assert len(empty_evaluation.examples) == 1
        assert len(clone.examples) == 2

    def test_clone_copies_global_vocab(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary("animals", terms=["fox"]))
        evaluation = Evaluation(config=config)
        evaluation.add("the quick brown fox", "the quick brown dog")
        clone = evaluation.clone()
        assert "animals" in clone.config.vocabularies
        assert isinstance(clone.config.vocabularies["animals"], Vocabulary)
        # Matching still works against the cloned vocab.
        vocab = clone.config.vocabularies["animals"]
        matcher = vocab.build_matcher(clone)
        assert len(matcher.find_matches(clone.examples[0].ref)) == 1

    def test_clone_metric_values_match(self, evaluation_with_errors):
        original_value = evaluation_with_errors.metrics.wer().value
        clone = evaluation_with_errors.clone()
        assert clone.metrics.wer().value == original_value

    def test_clone_then_extend_and_recompute(self, evaluation_with_errors):
        evaluation_with_errors.metrics.wer()  # freeze original
        clone = evaluation_with_errors.clone()
        clone.add("perfect", "perfect")
        # New example reflected in the recomputed metric.
        assert len(clone.examples) == len(evaluation_with_errors.examples) + 1
        assert clone.metrics.wer().value is not None

    def test_clone_has_clean_metric_cache(self, sample_evaluation):
        sample_evaluation.metrics.wer()
        clone = sample_evaluation.clone()
        assert clone.metrics._metric_cache == {}
