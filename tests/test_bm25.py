# Unit tests for BM25 retrieval

import pytest

from src.retrieval.bm25 import BM25Retriever
from tests.retrieval_helpers import check_results, question, sample_corpus


# Checking BM25 returns all 3 documents in the right format with doc1 first
def test_search_returns_all_documents_ranked(bm25):
    results = bm25.search(question, top_k=3)

    check_results(results, 3)
    assert results[0]["doc_id"] == "doc1"


# Checking top_k controls how many results come back
def test_top_k_limits_the_number_of_results(bm25):
    assert len(bm25.search(question, top_k=1)) == 1
    assert len(bm25.search(question, top_k=2)) == 2
    # Asking for more documents than exist returns all of them
    assert len(bm25.search(question, top_k=10)) == len(sample_corpus)


# Checking top_k of 0 or less returns an empty list
@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_returns_nothing(bm25, top_k):
    assert bm25.search(question, top_k=top_k) == []


# Checking each question finds the document about it
def test_each_query_finds_its_matching_document(bm25):
    assert bm25.search("fiber and digestive health", top_k=1)[0]["doc_id"] == "doc2"
    assert bm25.search("exercise for the heart", top_k=1)[0]["doc_id"] == "doc3"


# Checking the tokenizer lowercases words and removes punctuation
def test_tokenizer_lowercases_and_drops_punctuation(bm25):
    assert bm25.tokenize("Vitamin-D, CALCIUM!") == ["vitamin", "d", "calcium"]


# Checking uppercase questions still match
def test_search_ignores_case(bm25):
    assert bm25.search("CALCIUM", top_k=1)[0]["doc_id"] == "doc1"


def test_searches_the_title():
    # "melatonin" only appears in the title of the new document
    corpus = dict(sample_corpus, doc4={"title": "Melatonin", "text": "A sleep hormone."})
    assert BM25Retriever(corpus).search("melatonin", top_k=1)[0]["doc_id"] == "doc4"


# Checking documents with a missing or empty title or text still work
def test_handles_missing_title_or_text():
    corpus = {
        "a": {"text": "calcium intake"},
        "b": {"title": None, "text": None},
        "c": {"title": "Heart"}
    }
    results = BM25Retriever(corpus).search("calcium", top_k=3)

    assert results[0]["doc_id"] == "a"
    assert results[0]["title"] == ""


# Checking an empty corpus raises an error
def test_rejects_an_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever({})
