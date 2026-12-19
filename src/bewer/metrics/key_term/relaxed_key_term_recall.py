from __future__ import annotations

from dataclasses import dataclass

from bewer.alignment import Alignment
from bewer.metrics.base import METRIC_REGISTRY, ExampleMetric, Metric, MetricPropertyType, dependency, metric_property

from ._keyterm_params import KeyTermSubsetParams
from ._rkt_outcomes import TermOutcome

__all__ = ["RelaxedKeyTermRecall"]


def _is_tp(ts: TermOutcome, threshold: float) -> bool:
    """Return True if a term's char CER is at or below the threshold."""
    cer = ts.char_edits / ts.ref_chars if ts.ref_chars else float(ts.char_edits)
    return cer <= threshold


class RelaxedKeyTermRecall_(ExampleMetric):
    @metric_property(type=MetricPropertyType.VALUE)
    def tp_alignments(self) -> list[Alignment]:
        """Get alignment segments for each key term classified as TP."""
        outcomes = self.parent_metric._rkt_outcomes[self.example.index].term_outcomes
        return [ts.segment for ts in outcomes if _is_tp(ts, self.params.threshold)]

    @metric_property(type=MetricPropertyType.VALUE)
    def fn_alignments(self) -> list[Alignment]:
        """Get alignment segments for each key term classified as FN."""
        outcomes = self.parent_metric._rkt_outcomes[self.example.index].term_outcomes
        return [ts.segment for ts in outcomes if not _is_tp(ts, self.params.threshold)]

    @metric_property(type=MetricPropertyType.VALUE)
    def num_relaxed_matches(self) -> int:
        """Get the number of key terms classified as TP in the hypothesis text."""
        return len(self.tp_alignments)

    @metric_property(type=MetricPropertyType.VALUE)
    def num_ref_terms(self) -> int:
        """Get the number of key terms in the reference text."""
        return self.parent_metric._rkt_outcomes[self.example.index].num_ref_terms

    @metric_property(type=MetricPropertyType.MAIN)
    def value(self) -> float:
        """Get the example-level relaxed key term recall."""
        if self.num_ref_terms == 0:
            return 0.0
        return self.num_relaxed_matches / self.num_ref_terms


@METRIC_REGISTRY.register("relaxed_key_term_recall", tokenizer="key_term")
class RelaxedKeyTermRecall(Metric):
    short_name_base = "RKTR"
    long_name_base = "Relaxed Key-Term Recall"
    description = (
        "Relaxed key term recall (RKTR) is computed as TP / (TP + FN), where a key term is counted as TP "
        "if its character error rate (CER) against the aligned hypothesis text is at or below the given "
        "threshold. Alignment is derived from error_align. With threshold=0.0, RKTR is equivalent to KTR."
    )
    example_cls = RelaxedKeyTermRecall_
    _rkt_outcomes = dependency("_rkt_outcomes", forward=("vocab", "allow_subset_matches"))

    @dataclass
    class param_schema(KeyTermSubsetParams):
        """Parameters for the RKTR metric.

        Attributes:
            vocab: The vocabulary name to use for key term identification.
            allow_subset_matches: Whether to allow subset matches.
            threshold: Maximum character error rate for a key term to be classified as TP. Default 0.0
                means exact match (equivalent to KTR).
        """

        threshold: float = 0.0

        def validate(self) -> None:
            if not 0.0 <= self.threshold <= 1.0:
                raise ValueError(f"threshold must be between 0.0 and 1.0, got {self.threshold}.")
            super().validate()

    @metric_property(type=MetricPropertyType.VALUE)
    def num_relaxed_matches(self) -> int:
        """Get the number of key terms classified as TP across all hypothesis texts."""
        return sum(
            sum(1 for ts in self._rkt_outcomes[ex.index].term_outcomes if _is_tp(ts, self.params.threshold))
            for ex in self._src.examples
        )

    @metric_property(type=MetricPropertyType.VALUE)
    def num_ref_terms(self) -> int:
        """Get the number of key terms in the reference texts."""
        return self._rkt_outcomes.num_ref_terms

    @metric_property(type=MetricPropertyType.MAIN)
    def value(self) -> float:
        """Get the relaxed key term recall."""
        if self.num_ref_terms == 0:
            return 0.0
        return self.num_relaxed_matches / self.num_ref_terms
