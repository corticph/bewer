from __future__ import annotations

from dataclasses import dataclass

from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, MetricPropertyType, dependency, metric_property

from ._keyterm_params import KeyTermSubsetParams

__all__ = ["KeyTermPrecision"]


class KeyTermPrecision_(ExampleMetric):
    @metric_property(type=MetricPropertyType.VALUE)
    def num_matches(self) -> int:
        """Get the number of key terms correctly transcribed in the hypothesis text."""
        return self.parent_metric._kt_outcomes[self.example.index].num_tp

    @metric_property(type=MetricPropertyType.VALUE)
    def num_fp(self) -> int:
        """Get the number of spurious key term occurrences in the hypothesis text."""
        return self.parent_metric._kt_outcomes[self.example.index].num_fp

    @metric_property(type=MetricPropertyType.MAIN)
    def value(self) -> float:
        """Get the example-level key term precision."""
        outcomes = self.parent_metric._kt_outcomes[self.example.index]
        if (outcomes.num_tp + outcomes.num_fp) == 0:
            return 0.0
        return outcomes.num_tp / (outcomes.num_tp + outcomes.num_fp)


@METRIC_REGISTRY.register("key_term_precision", tokenizer="key_term")
class KeyTermPrecision(Metric):
    short_name_base = "KTP"
    long_name_base = "Key-Term Precision"
    description = (
        "Key term precision (KTP) is computed as TP / (TP + FP). "
        "When partial_credit=False (default, exact-match view), each key term occurrence is treated as a single unit: "
        "TP if every constituent token is correctly transcribed, FP if any token in a hypothesis occurrence is wrong. "
        "When partial_credit=True (partial-credit view), TP and FP are counted at the token-position level within "
        "key term spans, giving proportional credit for partially correct multi-token terms."
    )
    example_cls = KeyTermPrecision_
    _kt_outcomes = dependency("_kt_outcomes", forward=("vocab", "allow_subset_matches", "partial_credit"))

    @dataclass
    class param_schema(KeyTermSubsetParams):
        """Parameters for the KTP metric.

        Attributes:
            vocab: The vocabulary name to use for key term identification.
            allow_subset_matches: Whether to allow subset matches.
            partial_credit: When False (default, exact-match view), each key term occurrence is a single
                TP or FP unit. When True (partial-credit view), TP and FP are counted at the
                token-position level within key term spans.
        """

        partial_credit: bool = False

    @metric_property(type=MetricPropertyType.VALUE)
    def num_matches(self) -> int:
        """Get the number of key terms correctly transcribed in the hypothesis texts."""
        return self._kt_outcomes.num_tp

    @metric_property(type=MetricPropertyType.VALUE)
    def num_fp(self) -> int:
        """Get the number of spurious key term occurrences in the hypothesis texts."""
        return self._kt_outcomes.num_fp

    @metric_property(type=MetricPropertyType.MAIN)
    def value(self) -> float:
        """Get the key term precision."""
        if (self._kt_outcomes.num_tp + self._kt_outcomes.num_fp) == 0:
            return 0.0
        return self._kt_outcomes.num_tp / (self._kt_outcomes.num_tp + self._kt_outcomes.num_fp)
