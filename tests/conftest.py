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


@pytest.fixture
def dense():
    return DenseRetriever(sample_corpus, model=FakeEmbedder())


@pytest.fixture
def hybrid(bm25, dense):
    return HybridRetriever(bm25, dense)
