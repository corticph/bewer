from __future__ import annotations

from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, MetricPropertyType, metric_property

__all__ = ["DatasetSummary"]


class DatasetSummary_(ExampleMetric):
    @metric_property(type=MetricPropertyType.VALUE)
    def num_ref_words(self) -> int:
        """The number of tokens in the reference text."""
        return len(self.example.ref.tokens)

    @metric_property(type=MetricPropertyType.VALUE)
    def num_ref_chars(self) -> int:
        """The number of characters in the reference text."""
        return len(self.example.ref.standardized)

    @metric_property(type=MetricPropertyType.VALUE)
    def num_hyp_words(self) -> int:
        """The number of tokens in the hypothesis text."""
        return len(self.example.hyp.tokens)

    @metric_property(type=MetricPropertyType.VALUE)
    def num_hyp_chars(self) -> int:
        """The number of characters in the hypothesis text."""
        return len(self.example.hyp.standardized)


@METRIC_REGISTRY.register("dataset_summary")
class DatasetSummary(Metric):
    short_name_base = "Summary"
    long_name_base = "Dataset Summary"
    description = (
        "Dataset Summary provides basic statistics about the dataset, including the number of words and characters "
        "in both the reference and hypothesis texts."
    )
    example_cls = DatasetSummary_

    @metric_property(type=MetricPropertyType.VALUE)
    def num_examples(self) -> int:
        """The total number of examples in the evaluation."""
        return len(self._src.examples)

    @metric_property(type=MetricPropertyType.VALUE)
    def num_ref_words(self) -> int:
        """The total number of tokens in the reference texts."""
        return sum(em.num_ref_words for em in self)

    @metric_property(type=MetricPropertyType.VALUE)
    def num_ref_chars(self) -> int:
        """The total number of characters in the reference texts."""
        return sum(em.num_ref_chars for em in self)

    @metric_property(type=MetricPropertyType.VALUE)
    def num_hyp_words(self) -> int:
        """The total number of tokens in the hypothesis texts."""
        return sum(em.num_hyp_words for em in self)

    @metric_property(type=MetricPropertyType.VALUE)
    def num_hyp_chars(self) -> int:
        """The total number of characters in the hypothesis texts."""
        return sum(em.num_hyp_chars for em in self)
