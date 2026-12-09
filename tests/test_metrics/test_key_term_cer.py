"""Tests for bewer.metrics.key_term.key_term_cer module."""

import pytest

from bewer import Dataset, Vocabulary, get_config
from bewer.metrics.key_term.key_term_cer import KeyTermCER, KeyTermCER_


class TestKeyTermCERExampleMetric:
    """Tests for KeyTermCER_ (ExampleMetric) class."""

    def test_perfect_match(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes"]))
        dataset = Dataset(config=config)
        dataset.add(ref="the patient has diabetes", hyp="the patient has diabetes")
        example = dataset[0]
        assert example.metrics.key_term_cer(vocab="k").value == 0.0

    def test_single_char_error(self):
        # "diabetis" vs "diabetes": 1 edit, 8 ref chars → CER = 1/8
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes"]))
        dataset = Dataset(config=config)
        dataset.add(ref="the patient has diabetes", hyp="the patient has diabetis")
        example = dataset[0]
        key_term_cer = example.metrics.key_term_cer(vocab="k")
        assert key_term_cer.num_char_edits == 1
        assert key_term_cer.ref_chars == 8
        assert key_term_cer.value == pytest.approx(1 / 8)

    def test_num_char_edits_and_ref_chars(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes", "asthma"]))
        dataset = Dataset(config=config)
        dataset.add(
            ref="patient has diabetes and asthma",
            hyp="patient has diabetis and astma",
        )
        example = dataset[0]
        key_term_cer = example.metrics.key_term_cer(vocab="k")
        assert key_term_cer.num_char_edits == 2
        assert key_term_cer.ref_chars == 8 + 6  # len("diabetes") + len("asthma")
        assert key_term_cer.value == pytest.approx(2 / 14)

    def test_complete_deletion(self):
        # key term fully absent from hypothesis
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes"]))
        dataset = Dataset(config=config)
        dataset.add(ref="patient has diabetes", hyp="patient has")
        example = dataset[0]
        key_term_cer = example.metrics.key_term_cer(vocab="k")
        assert key_term_cer.num_char_edits == 8  # all 8 chars deleted
        assert key_term_cer.ref_chars == 8
        assert key_term_cer.value == pytest.approx(1.0)

    def test_none_normalizer_uses_standardized_tokens(self):
        # With normalizer="none", casing is preserved; a case mismatch counts as an edit.
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["Diabetes"]))
        dataset = Dataset(config=config)
        dataset.add(ref="patient has Diabetes", hyp="patient has diabetes")
        example = dataset[0]
        ktcer_normalized = example.metrics.key_term_cer(vocab="k")
        ktcer_raw = example.metrics.key_term_cer(vocab="k", normalizer="none")
        assert ktcer_normalized.value == 0.0
        assert ktcer_raw.value > 0.0

    def test_partial_boundary_penalty_flows_through(self):
        # "blood" key term, hyp "bloodpressure": +1 from hyp_right_partial
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["blood"]))
        dataset = Dataset(config=config)
        dataset.add(
            ref="patient has blood pressure",
            hyp="patient has bloodpressure",
        )
        example = dataset[0]
        key_term_cer = example.metrics.key_term_cer(vocab="k")
        assert key_term_cer.num_char_edits == 1
        assert key_term_cer.ref_chars == 5


class TestKeyTermCERDatasetMetric:
    """Tests for KeyTermCER (dataset-level Metric) class."""

    @pytest.fixture
    def mixed_dataset(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes", "asthma"]))
        dataset = Dataset(config=config)
        dataset.add(
            ref="patient has diabetes",
            hyp="patient has diabetes",
        )
        dataset.add(
            ref="patient has asthma",
            hyp="patient has astma",
        )
        return dataset

    def test_num_char_edits_aggregates(self, mixed_dataset):
        key_term_cer = mixed_dataset.metrics.key_term_cer(vocab="k")
        expected = sum(ex.metrics.key_term_cer(vocab="k").num_char_edits for ex in mixed_dataset)
        assert key_term_cer.num_char_edits == expected

    def test_ref_chars_aggregates(self, mixed_dataset):
        key_term_cer = mixed_dataset.metrics.key_term_cer(vocab="k")
        expected = sum(ex.metrics.key_term_cer(vocab="k").ref_chars for ex in mixed_dataset)
        assert key_term_cer.ref_chars == expected

    def test_value(self, mixed_dataset):
        # diabetes: 0 edits / 8 chars; asthma→astma: 1 edit / 6 chars → 1/14
        key_term_cer = mixed_dataset.metrics.key_term_cer(vocab="k")
        assert key_term_cer.value == pytest.approx(1 / 14)

    def test_all_correct(self):
        config = get_config("base").clone().add_vocabulary(Vocabulary(name="k", terms=["diabetes", "asthma"]))
        dataset = Dataset(config=config)
        dataset.add(ref="has diabetes", hyp="has diabetes")
        dataset.add(ref="has asthma", hyp="has asthma")
        assert dataset.metrics.key_term_cer(vocab="k").value == 0.0

    def test_empty_vocab_raises(self):
        dataset = Dataset()
        with pytest.raises(ValueError, match="not found in dataset config vocabularies"):
            dataset.metrics.key_term_cer(vocab="k").value


class TestKeyTermCERMetricAttributes:
    def test_short_name_base(self):
        assert KeyTermCER.short_name_base == "KTCER"

    def test_long_name_base(self):
        assert KeyTermCER.long_name_base == "Key-Term Character Error Rate"

    def test_description(self):
        assert len(KeyTermCER.description) > 0

    def test_example_cls(self):
        assert KeyTermCER.example_cls == KeyTermCER_

    def test_metric_values_main(self):
        assert KeyTermCER.metric_values()["main"] == "value"

    def test_metric_values_other(self):
        values = KeyTermCER.metric_values()
        assert "num_char_edits" in values["other"]
        assert "ref_chars" in values["other"]
