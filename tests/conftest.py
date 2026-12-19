"""Shared fixtures for BeWER unit tests."""

import pytest

from bewer.configs import CONFIG_REGISTRY
from bewer.core.evaluation import Evaluation


class StubParent:
    """Lightweight stand-in for a parent in the src hierarchy.

    ``pipelines`` is now passed explicitly to core objects, so a parent is only
    needed where ``src`` is genuinely read. This stub stands in for that parent in
    unit tests that build a ``Token``/``Text`` in isolation; it exposes only ``raw``,
    which ``Token.inctx`` reads from its ``src``.
    """

    def __init__(self, *, raw=""):
        self.raw = raw


@pytest.fixture
def stub_parent():
    """A minimal parent object for constructing core objects in isolation."""
    return StubParent()


@pytest.fixture
def config():
    """The default BewerConfig, for constructing core objects standalone."""
    return Evaluation().config


@pytest.fixture
def sample_evaluation():
    """Create a Evaluation with a few ref/hyp pairs for testing."""
    evaluation = Evaluation()
    evaluation.add("hello world", "hello world")
    evaluation.add("the quick brown fox", "the quick brown dog")
    evaluation.add("testing one two three", "testing one two")
    return evaluation


@pytest.fixture
def sample_example(sample_evaluation):
    """Create a single Example object for testing."""
    return sample_evaluation.examples[0]


@pytest.fixture
def sample_text(sample_example):
    """Create a Text object with known content for testing."""
    return sample_example.ref


@pytest.fixture
def sample_tokens(sample_text):
    """Create a TokenList with known tokens for testing."""
    return sample_text.tokens


@pytest.fixture
def empty_evaluation():
    """Create an empty Evaluation for testing edge cases."""
    return Evaluation()


@pytest.fixture
def evaluation_with_errors():
    """Create a Evaluation where all hypotheses differ from references."""
    evaluation = Evaluation()
    evaluation.add("hello", "goodbye")
    evaluation.add("world", "earth")
    return evaluation


@pytest.fixture
def evaluation_perfect_match():
    """Create a Evaluation where all hypotheses match references perfectly."""
    evaluation = Evaluation()
    evaluation.add("hello world", "hello world")
    evaluation.add("test phrase", "test phrase")
    return evaluation


@pytest.fixture
def isolated_registry():
    """Provide an isolated CONFIG_REGISTRY where temporary registrations are cleaned up."""
    with CONFIG_REGISTRY.isolated():
        yield CONFIG_REGISTRY
