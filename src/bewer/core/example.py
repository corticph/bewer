from typing import TYPE_CHECKING, Optional

from bewer.core.text import Text, TextType
from bewer.metrics.base import ExampleMetricCollection

if TYPE_CHECKING:
    from bewer.configs.config import BewerConfig
    from bewer.core.evaluation import Evaluation

__all__ = ["Example"]


class Example:
    """
    BeWER example representation.

    Attributes:
        ref (Text): Reference text object.
        hyp (Text): Hypothesis text object.
        metrics (ExampleMetricCollection): Metrics collection for this example.
    """

    def __init__(
        self,
        ref: str,
        hyp: str,
        *,
        config: "BewerConfig",
        src: Optional["Evaluation"] = None,
        index: Optional[int] = None,
    ):
        """
        Initialize the Example object.

        Args:
            ref: Reference text.
            hyp: Hypothesis text.
            config: The BewerConfig, forwarded to the Text objects (required).
            src: Optional parent Evaluation object. Read by the metrics layer and key term vocabulary lookup.
            index: The index of the example in the evaluation.
        """
        self._index = index

        self._src = src
        self._config = config

        self.metrics = ExampleMetricCollection(self)
        self.ref = Text(ref, config=self._config, src=self, text_type=TextType.REF)
        self.hyp = Text(hyp, config=self._config, src=self, text_type=TextType.HYP)

    @property
    def index(self) -> Optional[int]:
        """Get the example index."""
        return self._index

    @property
    def src(self) -> Optional["Evaluation"]:
        """Get the parent Evaluation object, if any."""
        return self._src

    @property
    def config(self):
        return self._config

    @property
    def vocabs(self) -> set[str]:
        """Get the set of all key term vocabularies associated with this example."""
        if self._src is None:
            return set()
        return set(self._src.config.vocabularies.keys())

    def __hash__(self):
        return hash((self.ref, self.hyp, self._index))

    def __repr__(self):
        ref = self.ref.raw if len(self.ref.raw) <= 45 else self.ref.raw[:42] + "..."
        hyp = self.hyp.raw if len(self.hyp.raw) <= 45 else self.hyp.raw[:42] + "..."
        return f'Example(ref="{ref}", hyp="{hyp}")'
