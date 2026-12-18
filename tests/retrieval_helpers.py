# Shared data and helpers for the retrieval tests (test_bm25.py, test_dense.py, test_hybrid.py).
# Dense retrieval uses a small fake embedding model, so no model is downloaded.

import re

import numpy as np


# Using a small sample corpus to test the modules
sample_corpus = {
    "doc1": {
        "title": "Vitamin D",
        "text": "Vitamin D helps the body absorb calcium."
    },
    "doc2": {
        "title": "Dietary Fiber",
        "text": "Dietary fiber supports digestive health."
    },
    "doc3": {
        "title": "Exercise",
        "text": "Regular exercise can improve heart health."
    }
}

question = "What helps calcium absorption?"

RESULT_KEYS = {"doc_id", "chunk_id", "score", "rank", "title", "text"}


class FakeEmbedder:
    # Stands in for SentenceTransformer: embeds text as a normalized bag of words

    vocabulary = ["vitamin", "calcium", "absorb", "fiber", "digestive", "exercise", "heart", "health"]

    # Counting how many times documents are encoded
    def __init__(self):
        self.encode_document_calls = 0

    # Counting the vocabulary words and normalizing the vector
    def embed(self, text):
        words = re.findall(r"\w+", text.lower())
        vector = np.array([words.count(word) for word in self.vocabulary], dtype=float)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    # Embedding a list of documents
    def encode_document(self, texts, **kwargs):
        self.encode_document_calls += 1
        return np.array([self.embed(text) for text in texts])

    # Embedding the question
    def encode_query(self, text, **kwargs):
        return self.embed(text)


def check_results(results, top_k):
    # Every method should return the same result format
    assert len(results) == top_k
    assert [result["rank"] for result in results] == list(range(1, top_k + 1))

    scores = [result["score"] for result in results]
    assert scores == sorted(scores, reverse=True)

    assert len({result["doc_id"] for result in results}) == top_k

    for result in results:
        assert set(result) == RESULT_KEYS
        assert isinstance(result["score"], float)
        assert result["chunk_id"] is None
        assert result["title"] == sample_corpus[result["doc_id"]]["title"]
        assert result["text"] == sample_corpus[result["doc_id"]]["text"]
