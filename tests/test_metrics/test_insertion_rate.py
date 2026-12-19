"""Tests for bewer.metrics.insertion_rate module."""

import pytest

from bewer.metrics.hallucination.insertion_rate import InsertionRate, InsertionRate_


@pytest.fixture
def evaluation_insertions():
    """Evaluation with various insertion patterns."""
    evaluation = __import__("bewer").Evaluation()
    evaluation.add("hello world", "hello world")  # perfect match
    evaluation.add("hello world", "hello there world")  # 1 insertion (run of 1)
    evaluation.add("hello world", "hello foo bar world")  # 2 insertions (run of 2)
    evaluation.add("a b c d", "a x y b z c d")  # runs [2, 1]
    return evaluation


@pytest.fixture
def evaluation_all_insertions():
    """Evaluation where hyp is pure insertion (empty ref)."""
    evaluation = __import__("bewer").Evaluation()
    evaluation.add("", "hello world")
    return evaluation


class TestInsertionRateExampleMetric:
    """Tests for InsertionRate_ (ExampleMetric) class."""

    def test_num_insertions_perfect_match(self, evaluation_perfect_match):
        """Test num_insertions is 0 for perfect match."""
        em = evaluation_perfect_match.examples[0].metrics.insertion_rate()
        assert em.num_insertions == 0

    def test_num_insertions_single_insertion(self, evaluation_insertions):
        """Test num_insertions counts a single insertion."""
        em = evaluation_insertions.examples[1].metrics.insertion_rate()
        assert em.num_insertions == 1

    def test_num_insertions_contiguous_run(self, evaluation_insertions):
        """Test num_insertions counts a contiguous run of 2."""
        em = evaluation_insertions.examples[2].metrics.insertion_rate()
        assert em.num_insertions == 2

    def test_num_insertions_multiple_runs(self, evaluation_insertions):
        """Test num_insertions counts across multiple runs."""
        em = evaluation_insertions.examples[3].metrics.insertion_rate()
        assert em.num_insertions == 3

    def test_num_insertions_min_run_length_2_excludes_singletons(self, evaluation_insertions):
        """Test num_insertions with min_run_length=2 excludes single insertions."""
        em = evaluation_insertions.examples[1].metrics.insertion_rate(min_run_length=2)
        assert em.num_insertions == 0

    def test_num_insertions_min_run_length_2_includes_run(self, evaluation_insertions):
        """Test num_insertions with min_run_length=2 includes run of 2."""
        em = evaluation_insertions.examples[2].metrics.insertion_rate(min_run_length=2)
        assert em.num_insertions == 2

    def test_num_insertions_min_run_length_2_multiple_runs(self, evaluation_insertions):
        """Test num_insertions with min_run_length=2 counts only runs >= 2."""
        em = evaluation_insertions.examples[3].metrics.insertion_rate(min_run_length=2)
        # runs [2, 1] -> only the run of 2 counts = 2
        assert em.num_insertions == 2

    def test_ref_length_perfect_match(self, evaluation_perfect_match):
        """Test ref_length for perfect match."""
        em = evaluation_perfect_match.examples[0].metrics.insertion_rate()
        assert em.ref_length == 2

    def test_ref_length_with_insertions(self, evaluation_insertions):
        """Test ref_length is the number of reference tokens."""
        em = evaluation_insertions.examples[1].metrics.insertion_rate()
        assert em.ref_length == 2

    def test_value_perfect_match(self, evaluation_perfect_match):
        """Test value is 0.0 for perfect match."""
        em = evaluation_perfect_match.examples[0].metrics.insertion_rate()
        assert em.value == 0.0

    def test_value_single_insertion_default(self, evaluation_insertions):
        """Test value with min_run_length=1 (default) counts all insertions."""
        em = evaluation_insertions.examples[1].metrics.insertion_rate()
        # 1 insertion / 2 ref tokens = 0.5
        assert em.value == 0.5

    def test_value_single_insertion_min_run_length_2(self, evaluation_insertions):
        """Test value with min_run_length=2 excludes single insertions."""
        em = evaluation_insertions.examples[1].metrics.insertion_rate(min_run_length=2)
        # 0 qualifying insertions / 2 ref tokens = 0.0
        assert em.value == 0.0

    def test_value_contiguous_run_default(self, evaluation_insertions):
        """Test value with min_run_length=1 counts all insertions."""
        em = evaluation_insertions.examples[2].metrics.insertion_rate()
        # 2 insertions / 2 ref tokens = 1.0
        assert em.value == 1.0

    def test_value_contiguous_run_min_run_length_2(self, evaluation_insertions):
        """Test value with min_run_length=2 includes run of 2."""
        em = evaluation_insertions.examples[2].metrics.insertion_rate(min_run_length=2)
        # 2 qualifying / 2 ref tokens = 1.0
        assert em.value == 1.0

    def test_value_contiguous_run_min_run_length_3(self, evaluation_insertions):
        """Test value with min_run_length=3 excludes run of 2."""
        em = evaluation_insertions.examples[2].metrics.insertion_rate(min_run_length=3)
        assert em.value == 0.0

    def test_value_multiple_runs_default(self, evaluation_insertions):
        """Test value with min_run_length=1 counts all insertions."""
        em = evaluation_insertions.examples[3].metrics.insertion_rate()
        # 3 insertions / 4 ref tokens = 3/4
        assert em.value == pytest.approx(3 / 4)

    def test_value_multiple_runs_min_run_length_2(self, evaluation_insertions):
        """Test value with min_run_length=2 counts only run of 2."""
        em = evaluation_insertions.examples[3].metrics.insertion_rate(min_run_length=2)
        # 2 qualifying / 4 ref tokens = 1/2
        assert em.value == 0.5

    def test_value_all_insertions(self, evaluation_all_insertions):
        """Test value when ref is empty (pure insertion)."""
        em = evaluation_all_insertions.examples[0].metrics.insertion_rate()
        # 2 insertions / 0 ref tokens -> return raw count
        assert em.value == 2.0


class TestInsertionRateNoneNormalizer:
    """Tests for InsertionRate with normalizer="none" (standardized tokens)."""

    def test_ref_length_normalized_vs_unnormalized(self, sample_evaluation):
        """Test that ref_length uses standardized tokens under normalizer="none"."""
        ds = __import__("bewer").Evaluation()
        ds.add("HELLO WORLD", "hello extra world")
        em_norm = ds.examples[0].metrics.insertion_rate()
        em_unnorm = ds.examples[0].metrics.insertion_rate(normalizer="none")
        # ref_length is the same (normalization doesn't change token count)
        assert em_norm.ref_length == 2
        assert em_unnorm.ref_length == 2

    def test_num_insertions_normalized(self, sample_evaluation):
        """Test num_insertions with the default normalizer (case-insensitive matching)."""
        ds = __import__("bewer").Evaluation()
        ds.add("HELLO WORLD", "hello extra world")
        em = ds.examples[0].metrics.insertion_rate()
        # Normalized: "hello" matches "hello", "extra" is insertion, "world" matches "world"
        assert em.num_insertions == 1

    def test_num_insertions_unnormalized(self, sample_evaluation):
        """Test num_insertions with normalizer="none" (case-sensitive matching)."""
        ds = __import__("bewer").Evaluation()
        ds.add("HELLO WORLD", "hello extra world")
        em = ds.examples[0].metrics.insertion_rate(normalizer="none")
        # Unnormalized: "HELLO"→"hello" is substitution, "extra" is insertion, "WORLD"→"world" is substitution
        assert em.num_insertions == 1

    def test_value_normalized(self, sample_evaluation):
        """Test value with the default normalizer."""
        ds = __import__("bewer").Evaluation()
        ds.add("HELLO WORLD", "hello extra world")
        em = ds.examples[0].metrics.insertion_rate()
        # 1 insertion / 2 ref tokens = 0.5
        assert em.value == 0.5

    def test_value_unnormalized(self, sample_evaluation):
        """Test value with normalizer="none"."""
        ds = __import__("bewer").Evaluation()
        ds.add("HELLO WORLD", "hello extra world")
        em = ds.examples[0].metrics.insertion_rate(normalizer="none")
        # 1 insertion / 2 ref tokens = 0.5
        assert em.value == 0.5

    def test_evaluation_level_none_normalizer(self, sample_evaluation):
        """Test evaluation-level IR with normalizer="none"."""
        ds = __import__("bewer").Evaluation()
        ds.add("HELLO WORLD", "hello extra world")
        ds.add("FOO BAR", "foo extra bar")
        ir = ds.metrics.insertion_rate(normalizer="none")
        assert ir.num_insertions == 2
        assert ir.ref_length == 4
        assert ir.value == 0.5


class TestInsertionRateErrorAlign:
    """Tests for InsertionRate with alignment='error_align'."""

    def test_value_matches_levenshtein_perfect_match(self, evaluation_perfect_match):
        """Test error_align gives same result as levenshtein for perfect match."""
        em_ea = evaluation_perfect_match.examples[0].metrics.insertion_rate(alignment="error_align")
        em_lev = evaluation_perfect_match.examples[0].metrics.insertion_rate(alignment="levenshtein")
        assert em_ea.value == em_lev.value == 0.0

    def test_value_matches_levenshtein_single_insertion(self, evaluation_insertions):
        """Test error_align gives same result as levenshtein for single insertion."""
        em_ea = evaluation_insertions.examples[1].metrics.insertion_rate(alignment="error_align")
        em_lev = evaluation_insertions.examples[1].metrics.insertion_rate(alignment="levenshtein")
        assert em_ea.num_insertions == em_lev.num_insertions == 1
        assert em_ea.value == em_lev.value == 0.5

    def test_value_matches_levenshtein_contiguous_run(self, evaluation_insertions):
        """Test error_align gives same result as levenshtein for contiguous run."""
        em_ea = evaluation_insertions.examples[2].metrics.insertion_rate(alignment="error_align")
        em_lev = evaluation_insertions.examples[2].metrics.insertion_rate(alignment="levenshtein")
        assert em_ea.num_insertions == em_lev.num_insertions == 2
        assert em_ea.value == em_lev.value == 1.0

    def test_value_matches_levenshtein_min_run_length_2(self, evaluation_insertions):
        """Test error_align with min_run_length=2 matches levenshtein."""
        em_ea = evaluation_insertions.examples[3].metrics.insertion_rate(alignment="error_align", min_run_length=2)
        em_lev = evaluation_insertions.examples[3].metrics.insertion_rate(alignment="levenshtein", min_run_length=2)
        assert em_ea.num_insertions == em_lev.num_insertions
        assert em_ea.value == em_lev.value

    def test_evaluation_level_error_align(self, evaluation_insertions):
        """Test evaluation-level IR with error_align."""
        ir_ea = evaluation_insertions.metrics.insertion_rate(alignment="error_align")
        ir_lev = evaluation_insertions.metrics.insertion_rate(alignment="levenshtein")
        assert ir_ea.num_insertions == ir_lev.num_insertions
        assert ir_ea.ref_length == ir_lev.ref_length
        assert ir_ea.value == ir_lev.value

    def test_short_name_includes_alignment(self, sample_evaluation):
        """Test short_name includes alignment parameter."""
        ir = sample_evaluation.metrics.insertion_rate(alignment="error_align")
        assert "alignment=error_align" in ir.short_name


class TestInsertionRateEmptyReference:
    """Tests for IR edge case: empty reference and hypothesis."""

    def test_empty_ref_and_hyp(self, empty_evaluation):
        """Test that empty ref and hyp gives 0.0."""
        empty_evaluation.add("", "")
        em = empty_evaluation.examples[0].metrics.insertion_rate()
        assert em.ref_length == 0
        assert em.value == 0.0


class TestInsertionRateEvaluationMetric:
    """Tests for InsertionRate (evaluation-level Metric) class."""

    def test_num_insertions_aggregates(self, evaluation_insertions):
        """Test that evaluation num_insertions aggregates example values."""
        ir = evaluation_insertions.metrics.insertion_rate()
        expected = sum(ex.metrics.insertion_rate().num_insertions for ex in evaluation_insertions.examples)
        assert ir.num_insertions == expected

    def test_num_insertions_min_run_length_2(self, evaluation_insertions):
        """Test num_insertions with min_run_length=2 excludes singletons."""
        ir = evaluation_insertions.metrics.insertion_rate(min_run_length=2)
        # Only runs >= 2: example 2 (run of 2) + example 3 (run of 2) = 2 + 2 = 4
        assert ir.num_insertions == 4

    def test_ref_length_aggregates(self, evaluation_insertions):
        """Test that evaluation ref_length aggregates example values."""
        ir = evaluation_insertions.metrics.insertion_rate()
        expected = sum(ex.metrics.insertion_rate().ref_length for ex in evaluation_insertions.examples)
        assert ir.ref_length == expected

    def test_value_calculation(self, evaluation_insertions):
        """Test evaluation-level IR value calculation."""
        ir = evaluation_insertions.metrics.insertion_rate()
        assert ir.value == ir.num_insertions / ir.ref_length

    def test_value_perfect_match_evaluation(self, evaluation_perfect_match):
        """Test IR is 0 for evaluation with all perfect matches."""
        ir = evaluation_perfect_match.metrics.insertion_rate()
        assert ir.value == 0.0

    def test_value_min_run_length_2(self, evaluation_insertions):
        """Test evaluation-level value with min_run_length=2."""
        ir = evaluation_insertions.metrics.insertion_rate(min_run_length=2)
        # num_insertions=4, ref_length=2+2+2+4=10
        assert ir.value == pytest.approx(4 / 10)

    def test_empty_evaluation(self, empty_evaluation):
        """Test IR on empty evaluation."""
        ir = empty_evaluation.metrics.insertion_rate()
        assert ir.ref_length == 0
        assert ir.num_insertions == 0
        assert ir.value == 0.0


class TestInsertionRateMetricAttributes:
    """Tests for InsertionRate metric attributes."""

    def test_short_name(self, sample_evaluation):
        """Test IR short_name."""
        ir = sample_evaluation.metrics.insertion_rate()
        assert ir.short_name_base == "IR"

    def test_long_name(self, sample_evaluation):
        """Test IR long_name."""
        ir = sample_evaluation.metrics.insertion_rate()
        assert ir.long_name_base == "Insertion Rate"

    def test_description(self, sample_evaluation):
        """Test IR has description."""
        ir = sample_evaluation.metrics.insertion_rate()
        assert len(ir.description) > 0

    def test_example_cls(self, sample_evaluation):
        """Test IR has example_cls set."""
        ir = sample_evaluation.metrics.insertion_rate()
        assert ir.example_cls == InsertionRate_

    def test_short_name_includes_params(self, sample_evaluation):
        """Test short_name includes parameters."""
        ir = sample_evaluation.metrics.insertion_rate(min_run_length=3)
        assert "min_run_length=3" in ir.short_name

    def test_long_name_includes_params(self, sample_evaluation):
        """Test long_name includes parameters."""
        ir = sample_evaluation.metrics.insertion_rate(min_run_length=3)
        assert "min_run_length=3" in ir.long_name


class TestInsertionRateMetricValues:
    """Tests for InsertionRate metric_values method."""

    def test_metric_values_main(self):
        """Test that value is the main metric."""
        values = InsertionRate.metric_values()
        assert values["main"] == "value"

    def test_metric_values_other(self):
        """Test that other metric values are present."""
        values = InsertionRate.metric_values()
        assert "num_insertions" in values["other"]
        assert "ref_length" in values["other"]

    def test_example_metric_values(self):
        """Test InsertionRate_ metric_values."""
        values = InsertionRate_.metric_values()
        assert values["main"] == "value"
        assert "num_insertions" in values["other"]
        assert "ref_length" in values["other"]


class TestInsertionRateValidation:
    """Tests for InsertionRate parameter validation."""

    def test_min_run_length_zero_raises(self, sample_evaluation):
        """Test that min_run_length=0 raises ValueError."""
        with pytest.raises(ValueError, match="min_run_length must be >= 1"):
            sample_evaluation.metrics.insertion_rate(min_run_length=0)

    def test_min_run_length_negative_raises(self, sample_evaluation):
        """Test that negative min_run_length raises ValueError."""
        with pytest.raises(ValueError, match="min_run_length must be >= 1"):
            sample_evaluation.metrics.insertion_rate(min_run_length=-1)

    def test_invalid_alignment_raises(self, sample_evaluation):
        """Test that invalid alignment value raises ValueError."""
        with pytest.raises(ValueError, match=r"Parameter 'alignment' must be one of \['levenshtein', 'error_align'\]"):
            sample_evaluation.metrics.insertion_rate(alignment="foo")
