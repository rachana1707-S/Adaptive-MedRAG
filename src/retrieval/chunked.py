"""Chunk-level retrieval with parent-document mapping, moved from notebooks/04_reranking.ipynb."""


# Turning chunks into a corpus and remembering each chunk's parent document
def build_chunk_corpus(chunks, original_corpus):
    chunk_corpus = {}
    parent_ids = {}

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        doc_id = chunk["doc_id"]

        chunk_corpus[chunk_id] = {
            "title": original_corpus[doc_id]["title"],
            "text": chunk["text"]
        }
        parent_ids[chunk_id] = doc_id

    return chunk_corpus, parent_ids


def search_chunked_documents(
    query,
    chunk_retriever,
    parent_ids,
    reranker,
    top_k=10,
    candidate_k=100,
    use_reranking=True
):
    """Retrieve chunks, optionally rerank them, and keep the best chunk of each parent document."""
    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("top_k and candidate_k must be positive")

    candidates = chunk_retriever.search(query, top_k=max(candidate_k, top_k))

    mapped_candidates = []
    for result in candidates:
        mapped = dict(result)
        mapped["chunk_id"] = result["doc_id"]
        mapped["doc_id"] = parent_ids[result["doc_id"]]
        mapped_candidates.append(mapped)

    if use_reranking and mapped_candidates:
        ranked = reranker.rerank(query, mapped_candidates, top_k=len(mapped_candidates))
    else:
        ranked = mapped_candidates

    unique_results = []
    seen_documents = set()
    for result in ranked:
        if result["doc_id"] in seen_documents:
            continue
        seen_documents.add(result["doc_id"])
        unique_results.append(dict(result))
        if len(unique_results) == top_k:
            break

    for rank, result in enumerate(unique_results, start=1):
        result["rank"] = rank

    return unique_results
