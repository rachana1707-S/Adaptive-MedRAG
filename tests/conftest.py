# Retrieval fixtures shared by the test files; pytest loads this file automatically.

import pytest

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from tests.retrieval_helpers import FakeEmbedder, sample_corpus


# Creating the retrieval models once per test
@pytest.fixture
def bm25():
    return BM25Retriever(sample_corpus)


# Dense retriever that uses the fake embedder
@pytest.fixture
def dense():
    return DenseRetriever(sample_corpus, model=FakeEmbedder())


# Hybrid retriever built from the two fixtures above
@pytest.fixture
def hybrid(bm25, dense):
    return HybridRetriever(bm25, dense)


class FakeAskModel:
    # Stands in for the language model call and records every call made to it.
    # One reply is returned on every call; several replies are returned in order.

    # Starting with no replies and no calls
    def __init__(self):
        self.replies = []
        self.calls = []

    # Recording the call and returning the next reply
    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if len(self.replies) == 1:
            return self.replies[0]
        return self.replies[len(self.calls) - 1]

    # Counting how many times the model was called
    @property
    def call_count(self):
        return len(self.calls)


# A fresh fake language model for each test; patch it in with monkeypatch
@pytest.fixture
def fake_ask_model():
    return FakeAskModel()
