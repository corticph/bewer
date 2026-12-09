from __future__ import annotations

from rapidfuzz.distance import Levenshtein

from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, MetricPropertyType, metric_property

__all__ = ["CER"]


class CER_(ExampleMetric):
    @metric_property(type=MetricPropertyType.VALUE)
    def num_edits(self) -> int:
        """Get the number of edits between the hypothesis and reference text."""
        return Levenshtein.distance(
            self.example.hyp.joined(),
            self.example.ref.joined(),
        )

    @metric_property(type=MetricPropertyType.VALUE)
    def ref_length(self) -> int:
        """Get the number of characters in the reference text."""
        return len(self.example.ref.joined())

    @metric_property(type=MetricPropertyType.MAIN)
    def value(self) -> float:
        """Get the example-level character error rate."""
        if self.ref_length == 0:
            return float(self.num_edits)
        return self.num_edits / self.ref_length


@METRIC_REGISTRY.register("cer")
class CER(Metric):
    short_name_base = "CER"
    long_name_base = "Character Error Rate"
    description = (
        "Character error rate (CER) is computed as the character-level edit distance between the reference "
        "and hypothesis texts, divided by the total number of characters in the reference texts."
    )
    example_cls = CER_

    @metric_property(type=MetricPropertyType.VALUE)
    def num_edits(self) -> int:
        """Get the number of edits between the hypothesis and reference texts."""
        return sum(em.num_edits for em in self)

    @metric_property(type=MetricPropertyType.VALUE)
    def ref_length(self) -> int:
        """Get the number of characters in the reference texts."""
        return sum(em.ref_length for em in self)

    @metric_property(type=MetricPropertyType.MAIN)
    def value(self) -> float:
        """Get the character error rate."""
        if self.ref_length == 0:
            return float(self.num_edits)
        return self.num_edits / self.ref_length
