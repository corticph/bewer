from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Optional

from bewer.flags import DEFAULT

__all__ = ["set_pipeline", "get_standardizer", "get_tokenizer", "get_normalizer"]

if TYPE_CHECKING:
    from bewer import Evaluation
    from bewer.preprocessing.normalization import Normalizer
    from bewer.preprocessing.tokenization import Tokenizer

# Define the context variables with default value "default"
STANDARDIZER_NAME = ContextVar("STANDARDIZER", default=DEFAULT)
TOKENIZER_NAME = ContextVar("TOKENIZER", default=DEFAULT)
NORMALIZER_NAME = ContextVar("NORMALIZER", default=DEFAULT)

# Ordered pipeline stages: (context_var, pipelines attribute name)
PIPELINE_STAGES = (
    (STANDARDIZER_NAME, "standardizers"),
    (TOKENIZER_NAME, "tokenizers"),
    (NORMALIZER_NAME, "normalizers"),
)


@contextmanager
def set_pipeline(standardizer=DEFAULT, tokenizer=DEFAULT, normalizer=DEFAULT):
    tok_token = TOKENIZER_NAME.set(tokenizer)
    std_token = STANDARDIZER_NAME.set(standardizer)
    norm_token = NORMALIZER_NAME.set(normalizer)
    try:
        yield
    finally:
        TOKENIZER_NAME.reset(tok_token)
        STANDARDIZER_NAME.reset(std_token)
        NORMALIZER_NAME.reset(norm_token)


def get_standardizer(evaluation: "Evaluation") -> Optional["Normalizer"]:
    """Get the standardizer for the evaluation in the current context."""
    return evaluation.config.standardizers.get(STANDARDIZER_NAME.get(), None)


def get_tokenizer(evaluation: "Evaluation") -> Optional["Tokenizer"]:
    """Get the tokenizer for the evaluation in the current context."""
    return evaluation.config.tokenizers.get(TOKENIZER_NAME.get(), None)


def get_normalizer(evaluation: "Evaluation") -> Optional["Normalizer"]:
    """Get the normalizer for the evaluation in the current context."""
    return evaluation.config.normalizers.get(NORMALIZER_NAME.get(), None)
