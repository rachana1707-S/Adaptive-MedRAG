"""Unit tests for fixed/adaptive chunking, cross-encoder reranking and chunk-to-document search.
Uses stand-in tokenizers and a fake cross-encoder: no model is downloaded or loaded."""

import math
import re

import pytest
import spacy

from src.chunking.adaptive_chunking import adaptive_chunking
from src.chunking.fixed_chunking import fixed_size_chunking
from src.chunking.reranker import CrossEncoderReranker
from src.retrieval.chunked import search_chunked_documents
from tests.test_demo_app import ListRetriever, WordTokenizer


class CharTokenizer:
    """One token per non-space character, so a single long word exceeds the token limit."""

    # Splitting text into one token per character
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, truncation=False):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S", text)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


class FakeCrossEncoder:
    """Scores a passage from a fixed table, like CrossEncoder.predict."""

    # Storing the score table and recording each call
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    # Looking up the score for each passage
    def predict(self, pairs, batch_size=8, show_progress_bar=False):
        self.calls.append(pairs)
        return [self.scores[passage] for _, passage in pairs]


# Making a small spaCy model that only splits sentences
@pytest.fixture
def nlp():
    model = spacy.blank("en")
    model.add_pipe("sentencizer")
    return model


# Counting the words in a text
def n_tokens(text):
    return len(WordTokenizer()(text)["input_ids"])


# Checking fixed chunks keep the size, overlap and original text
def test_fixed_chunks_respect_size_overlap_and_preserve_text():
    text = "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9"
    chunks = fixed_size_chunking({"doc_id": "7", "source": "pubmedqa", "text": text},
                                 WordTokenizer(), chunk_size=4, overlap=1)

    spans = [(c["metadata"]["start_token"], c["metadata"]["end_token"]) for c in chunks]
    assert spans == [(0, 4), (3, 7), (6, 10)]
    for chunk in chunks:
        meta = chunk["metadata"]
        assert chunk["text"] == text[meta["start_char"]:meta["end_char"]]
        assert n_tokens(chunk["text"]) <= 4
    # consecutive windows share exactly `overlap` words, and the last one reaches the end
    assert [c["text"].split()[-1] == n["text"].split()[0] for c, n in zip(chunks, chunks[1:])] == [True, True]
    assert chunks[-1]["text"].endswith("w9")
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


# Checking empty text, short text and bad size or overlap values
def test_fixed_chunking_edge_cases():
    tok = WordTokenizer()
    assert fixed_size_chunking({"doc_id": "1", "source": "s", "text": "   \n"}, tok) == []
    short = fixed_size_chunking({"doc_id": "1", "source": "s", "text": "  tiny doc  "}, tok, chunk_size=4, overlap=1)
    assert [c["text"] for c in short] == ["tiny doc"]
    for size, overlap in [(0, 0), (4, 4), (4, -1)]:
        with pytest.raises(ValueError):
            fixed_size_chunking({"doc_id": "1", "source": "s", "text": "a b"}, tok, chunk_size=size, overlap=overlap)


# Checking adaptive chunks stay under the token limit and inside sections
def test_adaptive_chunks_stay_within_token_limit_and_sections(nlp):
    sections = ["One two. Three four five.", "Six seven eight nine ten eleven twelve thirteen. Fourteen."]
    text = " ".join(sections)
    doc = {"doc_id": "9", "source": "pubmedqa", "text": text, "sections": sections}

    chunks = adaptive_chunking(doc, WordTokenizer(), nlp, max_tokens=5)

    # short sentences are merged; the oversized sentence is split at whitespace
    assert chunks[0]["text"] == sections[0]
    assert [c["metadata"]["section_index"] for c in chunks] == [0, 1, 1, 1]
    section_starts = [0, len(sections[0]) + 1]
    for chunk in chunks:
        meta = chunk["metadata"]
        assert chunk["text"] == text[meta["start_char"]:meta["end_char"]]
        assert n_tokens(chunk["text"]) <= 5
        sec_start = section_starts[meta["section_index"]]
        assert sec_start <= meta["start_char"] and meta["end_char"] <= sec_start + len(sections[meta["section_index"]])
    assert " ".join(c["text"] for c in chunks).split() == text.split()
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


# Checking a word longer than the token limit gets split and empty text gives no chunks
def test_adaptive_splits_oversized_word_and_skips_empty_text(nlp):
    assert adaptive_chunking({"doc_id": "1", "source": "s", "text": " "}, CharTokenizer(), nlp) == []

    text = "ab abcdefgh"
    chunks = adaptive_chunking({"doc_id": "1", "source": "s", "text": text}, CharTokenizer(), nlp, max_tokens=3)

    assert all(len(CharTokenizer()(c["text"])["input_ids"]) <= 3 for c in chunks)
    assert "".join(c["text"] for c in chunks).replace(" ", "") == text.replace(" ", "")
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


# Checking the reranker sorts by score and breaks ties by the old rank
def test_reranker_orders_by_score_breaks_ties_by_retrieval_rank_and_keeps_scores():
    model = FakeCrossEncoder({"T a": 1.0, "b": 3.0, "c": 1.0, "d": -2.0})
    candidates = [{"doc_id": "a", "title": "T", "text": "a", "score": 0.9, "rank": 1},
                  {"doc_id": "b", "text": "b", "score": 0.8, "rank": 2},
                  {"doc_id": "c", "text": "c", "score": 0.7, "rank": 3},
                  {"doc_id": "d", "text": "d", "score": 0.6, "rank": 4}]

    results = CrossEncoderReranker(model=model).rerank("q", candidates, top_k=3)

    assert [(r["doc_id"], r["rank"], r["retrieval_rank"], r["retrieval_score"]) for r in results] == [
        ("b", 1, 2, 0.8), ("a", 2, 1, 0.9), ("c", 3, 3, 0.7)]
    assert all(r["score"] == r["rerank_score"] for r in results)
    assert model.calls[0][0] == ("q", "T a")
    assert candidates[0]["rank"] == 1 and "rerank_score" not in candidates[0]  # inputs not mutated


# Checking the reranker with no candidates, NaN scores and candidate_k
def test_reranker_edge_cases():
    model = FakeCrossEncoder({"x": math.nan, "y": 1.0, "z": 2.0})
    reranker = CrossEncoderReranker(model=model, candidate_k=2)

    assert reranker.rerank("q", [], top_k=5) == [] and model.calls == []
    with pytest.raises(ValueError):
        reranker.rerank("q", [{"doc_id": "x", "text": "x"}])
    # search() asks the base retriever for max(candidate_k, top_k) candidates
    retriever = ListRetriever([{"doc_id": d, "text": d} for d in ["y", "z", "x"]])
    reranker.base_retriever = retriever
    assert [r["doc_id"] for r in reranker.search("q", top_k=1)] == ["z"]
    assert len(model.calls[-1]) == 2


# Checking duplicate chunks are merged so each parent document appears once
def test_chunked_search_collapses_duplicate_chunks_to_unique_parents():
    retriever = ListRetriever([{"doc_id": c, "text": c, "score": s}
                               for c, s in [("a1", 0.9), ("a1", 0.9), ("b1", 0.5), ("a2", 0.4), ("c1", 0.1)]])
    parents = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
    reranker = CrossEncoderReranker(model=FakeCrossEncoder({"a1": 0.2, "a2": 5.0, "b1": 1.0, "c1": 0.0}))

    hits = search_chunked_documents("q", retriever, parents, reranker, top_k=5, candidate_k=10)

    assert [(h["doc_id"], h["chunk_id"], h["rank"]) for h in hits] == [("A", "a2", 1), ("B", "b1", 2), ("C", "c1", 3)]
    assert hits[0]["retrieval_score"] == 0.4 and hits[0]["rerank_score"] == 5.0


# Checking an empty search gives an empty result with and without reranking
def test_chunked_search_returns_empty_when_nothing_is_retrieved():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder({}))
    for use_reranking in (True, False):
        assert search_chunked_documents("q", ListRetriever([]), {}, reranker, use_reranking=use_reranking) == []
