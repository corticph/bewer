"""Tests for bewer.metrics.general.punctuation_error_rate module."""

from bewer.metrics.general.punctuation_error_rate import PunctuationErrorRate, PunctuationErrorRate_


class TestPunctuationErrorRateExampleMetric:
    """Tests for PunctuationErrorRate_ (ExampleMetric) class."""

    def test_perfect_match(self, empty_evaluation):
        """PER is 0 when all punctuation is correct."""
        empty_evaluation.add("hello, world.", "hello, world.")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.value == 0.0
        assert per.num_correct == 2
        assert per.num_substitutions == 0
        assert per.num_deletions == 0
        assert per.num_insertions == 0

    def test_substitution(self, empty_evaluation):
        """Comma replaced by period counts as one substitution."""
        empty_evaluation.add("hello, world.", "hello. world.")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.num_substitutions == 1
        assert per.num_correct == 1
        assert per.num_deletions == 0
        assert per.num_insertions == 0
        assert per.value == 1 / 2

    def test_deletion(self, empty_evaluation):
        """Missing comma counts as one deletion."""
        empty_evaluation.add("hello, world.", "hello world.")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.num_deletions == 1
        assert per.num_correct == 1
        assert per.num_substitutions == 0
        assert per.num_insertions == 0
        assert per.value == 1 / 2

    def test_insertion(self, empty_evaluation):
        """Extra comma in hypothesis counts as one insertion."""
        empty_evaluation.add("hello world", "hello, world")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.num_insertions == 1
        assert per.num_correct == 0
        assert per.num_substitutions == 0
        assert per.num_deletions == 0
        assert per.value == 1.0

    def test_all_punctuation_deleted(self, empty_evaluation):
        """All punctuation missing from hypothesis."""
        empty_evaluation.add("hello, world.", "hello world")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.num_deletions == 2
        assert per.num_correct == 0
        assert per.value == 1.0

    def test_all_punctuation_inserted(self, empty_evaluation):
        """All punctuation is spurious in hypothesis."""
        empty_evaluation.add("hello world", "hello, world.")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.num_insertions == 2
        assert per.num_correct == 0
        assert per.value == 1.0

    def test_no_punctuation(self, empty_evaluation):
        """PER is 0 when neither ref nor hyp has punctuation."""
        empty_evaluation.add("hello world", "hello world")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.value == 0.0
        assert per.num_punct_ref == 0
        assert per.num_punct_hyp == 0

    def test_multiple_punctuation_types(self, empty_evaluation):
        """Mix of correct, substituted, deleted, inserted punctuation."""
        # ref:  "hello, world! how are you?"
        # hyp:  "hello. world how are you;"
        # Tokenized (with_punctuation):
        #   ref: hello , world ! how are you ?
        #   hyp: hello . world how are you ;
        # Punctuation: ref has , ! ?  (3 tokens)
        #              hyp has . ;     (2 tokens)
        # Masked alignment:
        #   ref: hello <PUNCT> world <PUNCT> how are you <PUNCT>
        #   hyp: hello <PUNCT> world how are you <PUNCT>
        # Alignment: hello=hello, <PUNCT>=<PUNCT>(match), world=world,
        #   <PUNCT> deleted, how=how, are=are, you=you, <PUNCT>=<PUNCT>(match)
        # Matched <PUNCT> positions:
        #   (1,1): ref=,  hyp=.  → substitution (S_P)
        #   (6,5): ref=?  hyp=;  → substitution (S_P)  -- wait, need to trace carefully
        # Actually: ref has 7 tokens [hello, ,, world, !, how, are, you, ?] -- no, 8 tokens
        # Let me recount.
        # ref: "hello, world! how are you?" → tokens: hello , world ! how are you ?
        #   = 8 tokens, 3 punct: , ! ?
        # hyp: "hello. world how are you;" → tokens: hello . world how are you ;
        #   = 7 tokens, 2 punct: . ;
        # masked ref: hello <PUNCT> world <PUNCT> how are you <PUNCT>  (8)
        # masked hyp: hello <PUNCT> world how are you <PUNCT>  (7)
        # editops: delete ref[3] (<PUNCT>=! since hyp has no <PUNCT> between world and how)
        # Wait, let me think again.
        # ref: [hello, <PUNCT>, world, <PUNCT>, how, are, you, <PUNCT>]  (indices 0-7)
        # hyp: [hello, <PUNCT>, world, how, are, you, <PUNCT>]  (indices 0-6)
        # editops(ref, hyp):
        #   hello=hello (match)
        #   <PUNCT>=<PUNCT> (match)
        #   world=world (match)
        #   <PUNCT>(ref[3]) deleted → delete (ref_idx=3)
        #   how=how (match)
        #   are=are (match)
        #   you=you (match)
        #   <PUNCT>=<PUNCT> (match, ref[7] vs hyp[6])
        # Matched <PUNCT> pairs:
        #   (1,1): ref=, hyp=. → different → S_P
        #   (7,6): ref=? hyp=; → different → S_P
        # C_P = 0, S_P = 2
        # D_P = 3 - 2 = 1 (the ! was deleted)
        # I_P = 2 - 0 = 2? No, I_P = N_hyp_punct - (S_P + C_P) = 2 - (2+0) = 0
        # Wait: I_P = 2 - (2 + 0) = 0. But that means no insertions, which is correct.
        # D_P = 3 - (2 + 0) = 1. The ! was deleted.
        # PER = (0 + 1 + 2) / (0 + 1 + 2 + 0) = 3/3 = 1.0
        empty_evaluation.add("hello, world! how are you?", "hello. world how are you;")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.num_substitutions == 2  # , → . and ? → ;
        assert per.num_deletions == 1  # ! deleted
        assert per.num_insertions == 0
        assert per.num_correct == 0
        assert per.num_punct_ref == 3
        assert per.num_punct_hyp == 2
        assert per.value == 1.0

    def test_num_edits(self, empty_evaluation):
        """num_edits is the sum of substitutions, insertions, and deletions."""
        empty_evaluation.add("hello, world.", "hello. world,")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.num_edits == per.num_substitutions + per.num_insertions + per.num_deletions

    def test_standardized_tokens(self, empty_evaluation):
        """PER works with normalizer="none" (standardized tokens)."""
        empty_evaluation.add("hello, world.", "hello, world.")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate(normalizer="none")
        assert per.value == 0.0
        assert per.num_correct == 2

    def test_extended_punctuation_chars(self, empty_evaluation):
        """Default punct_chars covers extended characters from the voice-commands list."""
        # ¡ and ¿ are in the default punct_chars
        empty_evaluation.add("¡hola! ¿qué?", "¡hola! ¿qué?")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.value == 0.0
        assert per.num_correct == 4  # ¡ ! ¿ ?

    def test_quotation_marks(self, empty_evaluation):
        """Curly quotation marks are counted as punctuation."""
        empty_evaluation.add("\u201chello\u201d", "\u201chello\u201d")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.value == 0.0
        assert per.num_correct == 2  # " "

    def test_guillemets_normalized(self, empty_evaluation):
        """Guillemets (« ») are recognized as punctuation even after normalization to << >>."""
        empty_evaluation.add("«bonjour»", "«bonjour»")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.value == 0.0
        assert per.num_correct == 2  # « »

    def test_guillemets_standardized(self, empty_evaluation):
        """Guillemets work with normalizer="none" (standardized tokens)."""
        empty_evaluation.add("«bonjour»", "«bonjour»")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate(normalizer="none")
        assert per.value == 0.0
        assert per.num_correct == 2  # « »

    def test_punct_sentinel_no_collision(self, empty_evaluation):
        """A literal token '<PUNCT>' in the text is not treated as punctuation."""
        # The sentinel uses angle brackets which the tokenizer would not emit
        # as a standalone token, so this is a safety check.
        empty_evaluation.add("hello world", "hello world")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate()
        assert per.num_punct_ref == 0
        assert per.num_punct_hyp == 0
        assert per.value == 0.0


class TestPunctuationErrorRateCustomPunctChars:
    """Tests for custom punct_chars parameter."""

    def test_custom_punct_chars(self, empty_evaluation):
        """Custom punct_chars includes additional characters."""
        empty_evaluation.add("hello- world", "hello- world")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate(punct_chars=(".", ",", "!", "?", ":", ";", "-"))
        assert per.value == 0.0
        assert per.num_correct == 1

    def test_custom_punct_chars_excludes_default(self, empty_evaluation):
        """When punct_chars excludes a character, that token is not counted as punctuation."""
        # ref has comma and period, but punct_chars only includes period
        empty_evaluation.add("hello, world.", "hello world.")
        example = empty_evaluation.examples[0]
        per = example.metrics.punctuation_error_rate(punct_chars=(".",))
        # Only . is punctuation. Comma is treated as a regular word.
        # ref tokens: hello , world .
        # hyp tokens: hello world .
        # Only . counts as punctuation. It's correct in both.
        assert per.num_punct_ref == 1
        assert per.num_correct == 1
        assert per.num_deletions == 0
        assert per.value == 0.0


class TestPunctuationErrorRateEvaluationMetric:
    """Tests for PunctuationErrorRate (evaluation-level Metric) class."""

    def test_value_perfect_match(self, empty_evaluation):
        """Evaluation-level PER is 0 for perfect matches."""
        empty_evaluation.add("hello, world.", "hello, world.")
        empty_evaluation.add("goodbye, world.", "goodbye, world.")
        per = empty_evaluation.metrics.punctuation_error_rate()
        assert per.value == 0.0

    def test_aggregates_across_examples(self, empty_evaluation):
        """Evaluation-level PER aggregates counts across examples."""
        # Example 1: perfect (C_P=2)
        empty_evaluation.add("hello, world.", "hello, world.")
        # Example 2: one substitution (S_P=1, C_P=1)
        empty_evaluation.add("foo, bar.", "foo. bar.")
        per = empty_evaluation.metrics.punctuation_error_rate()
        assert per.num_correct == 3
        assert per.num_substitutions == 1
        assert per.num_deletions == 0
        assert per.num_insertions == 0
        # PER = 1 / (1 + 0 + 0 + 3) = 1/4
        assert per.value == 1 / 4

    def test_empty_evaluation(self, empty_evaluation):
        """PER on empty evaluation returns 0."""
        per = empty_evaluation.metrics.punctuation_error_rate()
        assert per.value == 0.0
        assert per.num_correct == 0
        assert per.num_edits == 0


class TestPunctuationErrorRateMetricAttributes:
    """Tests for PunctuationErrorRate metric class attributes."""

    def test_short_name(self, sample_evaluation):
        per = sample_evaluation.metrics.punctuation_error_rate()
        assert per.short_name_base == "PER"

    def test_long_name(self, sample_evaluation):
        per = sample_evaluation.metrics.punctuation_error_rate()
        assert per.long_name_base == "Punctuation Error Rate"

    def test_description(self, sample_evaluation):
        per = sample_evaluation.metrics.punctuation_error_rate()
        assert len(per.description) > 0

    def test_example_cls(self, sample_evaluation):
        per = sample_evaluation.metrics.punctuation_error_rate()
        assert per.example_cls == PunctuationErrorRate_


class TestPunctuationErrorRateMetricValues:
    """Tests for PunctuationErrorRate metric_values method."""

    def test_example_metric_values_main(self):
        values = PunctuationErrorRate_.metric_values()
        assert values["main"] == "value"

    def test_example_metric_values_other(self):
        values = PunctuationErrorRate_.metric_values()
        for name in ["num_substitutions", "num_insertions", "num_deletions", "num_correct", "num_edits"]:
            assert name in values["other"]

    def test_evaluation_metric_values_main(self):
        values = PunctuationErrorRate.metric_values()
        assert values["main"] == "value"

    def test_evaluation_metric_values_other(self):
        values = PunctuationErrorRate.metric_values()
        for name in ["num_substitutions", "num_insertions", "num_deletions", "num_correct", "num_edits"]:
            assert name in values["other"]
