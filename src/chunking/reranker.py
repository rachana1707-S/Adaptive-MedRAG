
"""
Cross-encoder reranking for Adaptive MedRAG.

Supports BM25, dense, and hybrid retrieval through their existing
search(query, top_k) interface.

The reranker:
- Retrieves a larger set of candidate documents
- Scores query-document pairs with a cross-encoder
- Sorts candidates by cross-encoder relevance
- Preserves the original retrieval scores and ranks
- Returns results compatible with the existing retrieval pipeline
"""

import math
from typing import Optional

import torch
from sentence_transformers import CrossEncoder


DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def select_device():
    """Select CUDA, Apple MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return "cuda"

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps"

    return "cpu"


def load_reranking_model(model_name=DEFAULT_MODEL):
    """Load the pretrained cross-encoder."""
    return CrossEncoder(
        model_name,
        device=select_device(),
        max_length=512,
    )


def prepare_pairs(query, retrieved_docs):
    """Build query-passage pairs for cross-encoder inference."""
    pairs = []

    for doc in retrieved_docs:
        title = doc.get("title") or ""
        text = doc.get("text") or ""

        passage = f"{title} {text}".strip()
        pairs.append((query, passage))

    return pairs


def score_candidates(model, query, retrieved_docs, batch_size=8):
    """Return a relevance score for each retrieved candidate."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if not retrieved_docs:
        return []

    pairs = prepare_pairs(query, retrieved_docs)

    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    return [float(score) for score in scores]


class CrossEncoderReranker:
    """
    Wrap an existing retriever with cross-encoder reranking.

    The base retriever must implement:
        search(query, top_k=5) -> list[dict]

    Returned results preserve the existing document fields and add:
        retrieval_score
        retrieval_rank
        rerank_score
    """

    # Setting up the reranker and checking the settings
    def __init__(
        self,
        base_retriever=None,
        model=None,
        model_name=DEFAULT_MODEL,
        candidate_k=50,
        batch_size=8,
    ):
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.base_retriever = base_retriever
        self.model = (
            model if model is not None
            else load_reranking_model(model_name)
        )
        self.candidate_k = candidate_k
        self.batch_size = batch_size

    def rerank(self, query, candidates, top_k=10):
        """Rerank a list of already-retrieved documents."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not candidates:
            return []

        scores = score_candidates(
            self.model,
            query,
            candidates,
            batch_size=self.batch_size,
        )

        if len(scores) != len(candidates):
            raise ValueError(
                "Number of scores does not match number of candidates"
            )

        results = []

        for index, (doc, score) in enumerate(
            zip(candidates, scores), start=1
        ):
            if not math.isfinite(score):
                raise ValueError(
                    f"Invalid cross-encoder score: {score}"
                )

            result = dict(doc)

            # Preserve the original retrieval information.
            result["retrieval_score"] = doc.get("score")
            result["retrieval_rank"] = doc.get("rank", index)

            # Replace the active score with cross-encoder relevance.
            result["score"] = score
            result["rerank_score"] = score

            results.append(result)

        # Deterministic ordering: score, original position, IDs.
        results.sort(
            key=lambda doc: (
                -doc["rerank_score"],
                doc["retrieval_rank"],
                str(doc.get("doc_id", "")),
                str(doc.get("chunk_id", "")),
            )
        )

        results = results[:top_k]

        # Assign new 1-based ranks.
        for rank, doc in enumerate(results, start=1):
            doc["rank"] = rank

        return results

    def search(self, query, top_k=10):
        """Retrieve candidates, then rerank them."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.base_retriever is None:
            raise ValueError(
                "A base retriever is required for search(). "
                "Use rerank() for an existing candidate list."
            )

        candidate_count = max(self.candidate_k, top_k)

        candidates = self.base_retriever.search(
            query,
            top_k=candidate_count,
        )

        return self.rerank(
            query,
            candidates,
            top_k=top_k,
        )
