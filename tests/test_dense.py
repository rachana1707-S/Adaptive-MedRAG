# Unit tests for dense retrieval (with a fake embedding model)

import numpy as np
import pytest

from src.retrieval.dense import DenseRetriever
from tests.retrieval_helpers import FakeEmbedder, check_results, question, sample_corpus


# Checking dense search returns all 3 documents in the right format with doc1 first
def test_search_returns_all_documents_ranked(dense):
    results = dense.search(question, top_k=3)

    check_results(results, 3)
    assert results[0]["doc_id"] == "doc1"


# Checking top_k controls how many results come back
def test_top_k_limits_the_number_of_results(dense):
    assert len(dense.search(question, top_k=1)) == 1
    assert len(dense.search(question, top_k=2)) == 2
    # Asking for more documents than exist returns all of them
    assert len(dense.search(question, top_k=10)) == len(sample_corpus)


# Checking top_k of 0 or less returns an empty list
@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_returns_nothing(dense, top_k):
    assert dense.search(question, top_k=top_k) == []


# Checking each question finds the document about it
def test_each_query_finds_its_matching_document(dense):
    assert dense.search("fiber and digestive health", top_k=1)[0]["doc_id"] == "doc2"
    assert dense.search("exercise for the heart", top_k=1)[0]["doc_id"] == "doc3"


# Checking the scores are cosine similarities
def test_scores_are_cosine_similarities(dense):
    results = dense.search("calcium", top_k=3)

    # Normalized embeddings give scores between -1 and 1
    for result in results:
        assert -1.0 - 1e-9 <= result["score"] <= 1.0 + 1e-9

    # A document sharing no words with the query scores 0
    assert results[-1]["score"] == 0.0


# Checking saved embeddings are used instead of encoding again
def test_reuses_saved_embeddings():
    saved = FakeEmbedder().encode_document(
        [doc["title"] + " " + doc["text"] for doc in sample_corpus.values()]
    )
    model = FakeEmbedder()
    retriever = DenseRetriever(sample_corpus, model=model, document_embeddings=saved)

    # The documents were not encoded again
    assert model.encode_document_calls == 0
    assert retriever.search(question, top_k=1)[0]["doc_id"] == "doc1"


# Checking embeddings that do not match the corpus raise an error
def test_rejects_embeddings_of_the_wrong_size():
    with pytest.raises(ValueError):
        DenseRetriever(sample_corpus, model=FakeEmbedder(), document_embeddings=np.zeros((2, 8)))


# Checking an empty corpus raises an error
def test_rejects_an_empty_corpus():
    with pytest.raises(ValueError):
        DenseRetriever({}, model=FakeEmbedder())
