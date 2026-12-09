from __future__ import annotations

from rapidfuzz.distance import Levenshtein

from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, MetricPropertyType, metric_property

__all__ = ["WER"]


class WER_(ExampleMetric):
    @metric_property(type=MetricPropertyType.VALUE)
    def num_edits(self) -> int:
        """Get the number of edits between the hypothesis and reference text."""
        return Levenshtein.distance(
            self.example.ref.tokens.normalized,
            self.example.hyp.tokens.normalized,
        )

    @metric_property(type=MetricPropertyType.VALUE)
    def ref_length(self) -> int:
        """Get the number of tokens in the reference text."""
        return len(self.example.ref.tokens)

    @metric_property(type=MetricPropertyType.MAIN)
    def value(self) -> float:
        """Get the example-level word error rate."""
        if self.ref_length == 0:
            return float(self.num_edits)
        return self.num_edits / self.ref_length


@METRIC_REGISTRY.register("wer")
class WER(Metric):
    short_name_base = "WER"
    long_name_base = "Word Error Rate"
    description = (
        "Word error rate (WER) is computed as the word-level edit distance between the reference "
        "and hypothesis texts, divided by the total number of words in the reference texts."
    )
    example_cls = WER_

    @metric_property(type=MetricPropertyType.VALUE)
    def num_edits(self) -> int:
        """Get the number of edits between the hypothesis and reference texts."""
        return sum(em.num_edits for em in self)

    @metric_property(type=MetricPropertyType.VALUE)
    def ref_length(self) -> int:
        """Get the number of tokens in the reference texts."""
        return sum(em.ref_length for em in self)

    @metric_property(type=MetricPropertyType.MAIN)
    def value(self) -> float:
        """Get the word error rate."""
        if self.ref_length == 0:
            return float(self.num_edits)
        return self.num_edits / self.ref_length
