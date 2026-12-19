from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING, Union

import pandas as pd

from bewer.configs.config import BewerConfig, get_config
from bewer.core.example import Example
from bewer.core.text import TokenList
from bewer.metrics.base import MetricCollection

__all__ = ["Evaluation", "EvaluationFrozenError", "ExampleList", "TextList", "TextTokenList"]

if TYPE_CHECKING:
    from bewer.core.text import Text


class EvaluationFrozenError(RuntimeError):
    """Raised when attempting to modify an Evaluation after it has been frozen."""


class Evaluation(object):
    """BeWER evaluation.

    An Evaluation holds a collection of reference-hypothesis pairs and lazily computes
    metrics over them. It is not a container: index, iterate and take ``len`` on the
    :attr:`examples` sequence, not on the Evaluation itself.

    Attributes:
        config (BewerConfig): The resolved configuration object.
        examples (ExampleList): An immutable sequence of Example objects.
        metrics (MetricCollection): A metrics collection for the evaluation.
        refs (TextList): The reference texts in the evaluation.
        hyps (TextList): The hypothesis texts in the evaluation.
    """

    def __init__(
        self,
        config: BewerConfig | str | None = None,
    ):
        """Initialize the Evaluation.

        The evaluation must be populated using one of the load_* methods or manually using the add() method.

        Args:
            config (BewerConfig | str | None): A BewerConfig, a registered config
                name (e.g. "base", "en", "da"), or None for the base config.
        """
        if isinstance(config, BewerConfig):
            self._config = config
        elif isinstance(config, str):
            self._config = get_config(config)
        elif config is None:
            self._config = get_config("base")
        else:
            raise TypeError(f"config must be BewerConfig, str, or None, got {type(config)}")

        self._config.freeze()

        self._init_blank_state()

    def _init_blank_state(self) -> None:
        """Initialize the mutable, modifiable state of the evaluation.

        Shared by __init__ and clone(). Assumes config is already set (or will
        be set immediately after). Leaves the evaluation unfrozen with empty data
        and clean caches.
        """
        self._examples: list[Example] = []
        self.metrics = MetricCollection(self)
        self._frozen = False

    @property
    def is_frozen(self) -> bool:
        """Whether the evaluation is frozen (immutable). Frozen evaluations reject new data."""
        return self._frozen

    def freeze(self) -> None:
        """Freeze the evaluation, preventing any further modification.

        Called automatically the first time a metric is requested. Idempotent. To keep
        modifying the data after freezing, use clone() to get a fresh, modifiable copy.
        """
        self._frozen = True

    def _check_not_frozen(self) -> None:
        """Raise if the evaluation is frozen. Guards all data-mutating methods."""
        if self._frozen:
            raise EvaluationFrozenError(
                "Cannot modify a frozen Evaluation: metric computation has begun. "
                "Use Evaluation.clone() to get a fresh, modifiable copy."
            )

    def clone(self) -> "Evaluation":
        """Return a fresh, unfrozen copy of the evaluation with clean caches.

        The copy shares the resolved configuration (read-only at runtime) but rebuilds
        all examples, vocabularies and caches from scratch, so it carries none of the
        original's cached metric results. Works regardless of whether the original is
        frozen.

        Returns:
            Evaluation: A modifiable copy containing the same examples and key term vocabularies.
        """
        new = object.__new__(Evaluation)
        new._config = self._config
        new._init_blank_state()
        for example in self._examples:
            new.add(example.ref.raw, example.hyp.raw)
        return new

    @cached_property
    def examples(self) -> "ExampleList":
        """Get the examples as an ExampleList object.

        Returns:
            ExampleList: The examples.
        """
        return ExampleList(self._examples)

    @cached_property
    def refs(self) -> "TextList":
        """Get the reference texts as a TextList object.

        Returns:
            TextList: The reference texts.
        """
        return TextList([example.ref for example in self._examples])

    @cached_property
    def hyps(self) -> "TextList":
        """Get the hypothesis texts as a TextList object.

        Returns:
            TextList: The hypothesis texts.
        """
        return TextList([example.hyp for example in self._examples])

    def add(self, ref: str, hyp: str) -> None:
        """Add an example to the evaluation."""
        self._check_not_frozen()
        example = Example(ref, hyp, config=self._config, src=self, index=len(self._examples))
        self._examples.append(example)
        # Invalidate cached examples/refs/hyps so they stay fresh while the evaluation is still being built.
        self.__dict__.pop("examples", None)
        self.__dict__.pop("refs", None)
        self.__dict__.pop("hyps", None)

    def load_dataset(self, dataset, ref_col="ref", hyp_col="hyp") -> None:
        """Load a Hugging Face dataset."""
        self._check_not_frozen()
        raise NotImplementedError("load_dataset() method not implemented.")

    def load_pandas(self, df: pd.DataFrame, ref_col="ref", hyp_col="hyp") -> None:
        """Add a pandas DataFrame to the evaluation."""
        self._check_not_frozen()
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")

        # Add examples to the evaluation
        for row in df.itertuples(index=False):
            hyp = getattr(row, hyp_col)
            ref = getattr(row, ref_col)
            self.add(ref, hyp)

    def load_csv(self, csv_file: str, ref_col="ref", hyp_col="hyp", **kwargs) -> None:
        """Add a CSV file to the evaluation."""
        self._check_not_frozen()
        df = pd.read_csv(csv_file, **kwargs)
        self.load_pandas(df, ref_col, hyp_col)

    def load_jsonl(self, jsonl_file: str, ref_col="ref", hyp_col="hyp", **kwargs) -> None:
        """Add a JSONL file to the evaluation."""
        self._check_not_frozen()
        df = pd.read_json(jsonl_file, lines=True, **kwargs)
        self.load_pandas(df, ref_col, hyp_col)

    @property
    def config(self) -> BewerConfig:
        return self._config

    def __repr__(self):
        """Get a string representation of the evaluation."""
        return f"Evaluation({len(self._examples)} examples)"


class ExampleList(tuple["Example", ...]):
    """An immutable sequence of Example objects."""

    def __new__(cls, iterable=()):
        return super().__new__(cls, iterable)

    def __getitem__(self, index: int | slice) -> Union["Example", "ExampleList"]:
        if isinstance(index, slice):
            return ExampleList(super().__getitem__(index))
        return super().__getitem__(index)

    def __add__(self, other: "ExampleList") -> "ExampleList":
        return ExampleList(super().__add__(other))

    def __repr__(self):
        examples = self[:60]
        examples_str = ",\n ".join([repr(example) for example in examples])
        if len(self) > 60:
            examples_str += ",\n ..."
        return f"ExampleList([\n {examples_str}])"


class TextList(tuple["Text", ...]):
    """An immutable sequence of Text objects."""

    def __new__(cls, iterable=()):
        return super().__new__(cls, iterable)

    @property
    def raw(self) -> list[str]:
        """Get the raw texts as a regular Python list.

        Returns:
            list[str]: The raw text.
        """
        return [text.raw for text in self]

    @property
    def standardized(self) -> list[str]:
        """Get the standardized texts as a regular Python list.

        Returns:
            list[str]: The standardized texts.
        """
        return [text.standardized for text in self]

    @property
    def tokens(self) -> "TextTokenList":
        """Get the tokens as a TextTokenList object.

        Returns:
            TextTokenList: The tokens.
        """
        return TextTokenList([text.tokens for text in self])

    def __getitem__(self, index: int | slice) -> Union["Text", "TextList"]:
        if isinstance(index, slice):
            return TextList(super().__getitem__(index))
        return super().__getitem__(index)

    def __add__(self, other: "TextList") -> "TextList":
        return TextList(super().__add__(other))

    def __repr__(self):
        texts = self[:60]
        texts_str = ",\n ".join([repr(text) for text in texts])
        if len(self) > 60:
            texts_str += ",\n ..."
        return f"TextList([\n {texts_str}])"


class TextTokenList(tuple["TokenList", ...]):
    """An immutable sequence of TokenList objects."""

    def __new__(cls, iterable=()):
        return super().__new__(cls, iterable)

    @property
    def standardized(self) -> list[list[str]]:
        """Get the standardized tokens as a regular Python list.

        Returns:
            list[list[str]]: The standardized tokens.
        """
        return [tokens.standardized for tokens in self]

    @property
    def normalized(self) -> list[list[str]]:
        """Get the normalized tokens as a regular Python list.

        Returns:
            list[list[str]]: The normalized tokens.
        """
        return [tokens.normalized for tokens in self]

    @property
    def flat(self) -> "TokenList":
        """Flatten the TextTokenList into a TokenList.

        Returns:
            TokenList: The flattened TokenList.
        """
        return TokenList(chain(*self))

    def __getitem__(self, index: int | slice) -> Union["TokenList", "TextTokenList"]:
        if isinstance(index, slice):
            return TextTokenList(super().__getitem__(index))
        return super().__getitem__(index)

    def __add__(self, other: "TextTokenList") -> "TextTokenList":
        return TextTokenList(super().__add__(other))

    def __repr__(self):
        text_tokens = self[:60]
        text_tokens_str = ",\n ".join([tokens._sub_repr() for tokens in text_tokens])
        if len(self) > 60:
            text_tokens_str += ",\n ..."
        return f"TextTokenList([\n {text_tokens_str}])"
