# Unit tests for hybrid retrieval (BM25 + Dense combined with reciprocal rank fusion)

import math

import pytest

from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from tests.retrieval_helpers import FakeEmbedder, check_results, question, sample_corpus


# Checking hybrid search returns all 3 documents in the right format with doc1 first
def test_search_returns_all_documents_ranked(hybrid):
    results = hybrid.search(question, top_k=3)

    check_results(results, 3)
    assert results[0]["doc_id"] == "doc1"


# Checking top_k controls how many results come back
def test_top_k_limits_the_number_of_results(hybrid):
    assert len(hybrid.search(question, top_k=1)) == 1
    assert len(hybrid.search(question, top_k=2)) == 2
    # Asking for more documents than exist returns all of them
    assert len(hybrid.search(question, top_k=10)) == len(sample_corpus)


# Checking top_k of 0 or less returns an empty list
@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_returns_nothing(hybrid, top_k):
    assert hybrid.search(question, top_k=top_k) == []


# Checking each question finds the document about it
def test_each_query_finds_its_matching_document(hybrid):
    assert hybrid.search("fiber and digestive health", top_k=1)[0]["doc_id"] == "doc2"
    assert hybrid.search("exercise for the heart", top_k=1)[0]["doc_id"] == "doc3"


# Checking the RRF score is worked out correctly
def test_rrf_score_formula(hybrid):
    fused = dict(hybrid.reciprocal_rank_fusion(
        [{"doc_id": "a"}, {"doc_id": "b"}],
        [{"doc_id": "b"}, {"doc_id": "c"}]
    ))

    # Each ranking adds 1 / (rrf_k + rank)
    assert math.isclose(fused["a"], 1 / 61)
    assert math.isclose(fused["b"], 1 / 62 + 1 / 61)
    assert math.isclose(fused["c"], 1 / 62)


# Checking documents found by both methods rank highest
def test_rrf_prefers_documents_found_by_both_methods(hybrid):
    ranked = hybrid.reciprocal_rank_fusion(
        [{"doc_id": "z"}, {"doc_id": "both"}],
        [{"doc_id": "y"}, {"doc_id": "both"}]
    )

    # "both" wins; y and z have equal scores, so they are ordered by ID
    assert [doc_id for doc_id, score in ranked] == ["both", "y", "z"]


def test_score_is_the_rrf_score(hybrid):
    # doc1 is ranked first by both BM25 and Dense
    top = hybrid.search(question, top_k=1)[0]
    assert math.isclose(top["score"], 2 / 61)


# Checking each method is asked for enough candidates
def test_asks_each_method_for_enough_candidates(bm25, dense):
    calls = []

    class Spy:
        # Wraps a retriever and records the top_k it was asked for
        def __init__(self, retriever):
            self.retriever = retriever
            self.corpus = retriever.corpus

        # Recording top_k and passing the search on
        def search(self, query, top_k=5):
            calls.append(top_k)
            return self.retriever.search(query, top_k=top_k)

    # Never fewer candidates than top_k
    HybridRetriever(Spy(bm25), Spy(dense), candidate_k=2).search(question, top_k=3)
    assert calls == [3, 3]

    # Otherwise candidate_k candidates from each method
    calls.clear()
    HybridRetriever(Spy(bm25), Spy(dense), candidate_k=10).search(question, top_k=1)
    assert calls == [10, 10]


# Checking hybrid fails if BM25 and Dense use different documents
def test_rejects_retrievers_with_different_corpora(bm25):
    other_dense = DenseRetriever({"x": {"title": "", "text": "calcium"}}, model=FakeEmbedder())

    with pytest.raises(ValueError):
        HybridRetriever(bm25, other_dense)
