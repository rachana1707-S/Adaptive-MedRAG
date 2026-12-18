# Unit tests for the chunk corpus and the retrieval metrics.
# The BM25, Dense and Hybrid tests are in test_bm25.py, test_dense.py and test_hybrid.py.

import math

from src.retrieval.chunked import build_chunk_corpus
from src.evaluation.retrieval_metrics import recall_at_k, ndcg_at_k, evaluate_retriever
from tests.retrieval_helpers import question, sample_corpus


# ---------------------------------------------------------------- Chunk corpus

# Checking chunks get their parent title and map back to their document
def test_build_chunk_corpus_copies_parent_title_and_maps_ids():
    chunks = [
        {"chunk_id": "doc1_0", "doc_id": "doc1", "text": "Vitamin D helps"},
        {"chunk_id": "doc1_1", "doc_id": "doc1", "text": "absorb calcium."},
        {"chunk_id": "doc3_0", "doc_id": "doc3", "text": "Regular exercise"}
    ]
    chunk_corpus, parent_ids = build_chunk_corpus(chunks, sample_corpus)

    assert parent_ids == {"doc1_0": "doc1", "doc1_1": "doc1", "doc3_0": "doc3"}
    assert chunk_corpus["doc1_1"] == {"title": "Vitamin D", "text": "absorb calcium."}
    assert build_chunk_corpus([], sample_corpus) == ({}, {})


# ---------------------------------------------------------------- Metrics

# Checking recall and nDCG are both 1 for a perfect ranking
def test_metrics_for_a_perfect_ranking():
    relevant = {"doc1": 2}
    retrieved = ["doc1", "doc2", "doc3"]

    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert abs(ndcg_at_k(retrieved, relevant, 3) - 1.0) < 1e-9


# Checking Recall@k counts the relevant documents found
def test_recall_at_k():
    relevant = {"doc1": 1, "doc3": 1, "doc2": 0}  # a score of 0 means not relevant

    assert recall_at_k(["doc1", "doc2", "doc3"], relevant, 3) == 1.0
    assert recall_at_k(["doc1", "doc2", "doc3"], relevant, 2) == 0.5
    assert recall_at_k(["doc2"], relevant, 1) == 0.0
    assert recall_at_k(["doc1"], relevant, 0) == 0.0
    assert recall_at_k(["doc1"], {}, 1) == 0.0


# Checking nDCG against a value worked out by hand
def test_ndcg_at_k_matches_a_hand_calculation():
    relevant = {"doc1": 2, "doc3": 1}
    retrieved = ["doc3", "doc2", "doc1"]

    dcg = (2 ** 1 - 1) / math.log2(2) + (2 ** 2 - 1) / math.log2(4)
    idcg = (2 ** 2 - 1) / math.log2(2) + (2 ** 1 - 1) / math.log2(3)

    assert math.isclose(ndcg_at_k(retrieved, relevant, 3), dcg / idcg)


# Checking nDCG for no matches, k of 0 and no relevant documents
def test_ndcg_at_k_edge_cases():
    relevant = {"doc1": 2}

    assert ndcg_at_k(["doc2", "doc3"], relevant, 2) == 0.0
    assert ndcg_at_k(["doc1"], relevant, 0) == 0.0
    assert ndcg_at_k(["doc1"], {}, 1) == 0.0
    # A worse ranking scores lower than the best one
    assert ndcg_at_k(["doc2", "doc1"], relevant, 2) < ndcg_at_k(["doc1", "doc2"], relevant, 2)


# Checking every query with a question gets scored
def test_evaluate_retriever_scores_each_known_query(bm25):
    queries = {"q1": question, "q2": "fiber and digestive health"}
    # "missing" has no question, so it is skipped
    qrels = {"q1": {"doc1": 1}, "q2": {"doc2": 1}, "missing": {"doc3": 1}}

    frame = evaluate_retriever(bm25, queries, qrels, top_k=3)

    assert list(frame["query_id"]) == ["q1", "q2"]
    assert (frame["recall_5"] == 1.0).all()
    assert (frame["ndcg_10"] == 1.0).all()
    assert (frame["search_time_ms"] >= 0).all()
