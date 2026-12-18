"""Tests for the demo app pipeline pieces, saved examples and rendering. No model is downloaded or loaded."""

import os
import re
import subprocess
import sys

import numpy as np
import pytest
import spacy

from src.demo_app.pipeline import (
    EXAMPLES, MODE_EXPLAIN, MODE_LABEL, Prefetched, index_fingerprint, load_index, make_chunks, save_index,
)
from src.demo_app.render import (
    CLOSEST_MATCHES, CLOSEST_MATCHES_NOTE, NOT_ENOUGH_EVIDENCE, render_answer, render_conversation, render_sources,
)
from src.demo_app.saved import find_saved_example, load_saved_examples
from src.retrieval.chunked import build_chunk_corpus, search_chunked_documents


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = {
    "1": {"title": "", "text": "Alpha beta gamma. Delta epsilon zeta. Eta theta iota."},
    "2": {"title": "", "text": "Kappa lambda mu. Nu xi omicron."},
}
SECTIONS = {"1": ["Alpha beta gamma. Delta epsilon zeta.", "Eta theta iota."], "2": ["Kappa lambda mu. Nu xi omicron."]}


class WordTokenizer:
    """Stands in for a Hugging Face fast tokenizer: one token per word."""
    name_or_path = "word-tokenizer"

    # Splitting text into one token per word
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, truncation=False):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


# Fake retriever that returns a fixed list of results
class ListRetriever:
    # Storing the fixed results
    def __init__(self, results):
        self.results = results

    # Returning the first top_k results with their ranks
    def search(self, query, top_k=5):
        return [dict(r, rank=i) for i, r in enumerate(self.results[:top_k], start=1)]


class ScoreReranker:
    """Scores a candidate by a fixed table, like CrossEncoderReranker.rerank."""

    # Storing the score table
    def __init__(self, scores):
        self.scores = scores

    # Sorting the candidates by their fixed scores
    def rerank(self, query, candidates, top_k=10):
        ranked = sorted((dict(c, rerank_score=self.scores[c["chunk_id"]]) for c in candidates),
                        key=lambda c: -c["rerank_score"])
        return ranked[:top_k]


# Making a fake answer result to test the rendering
def make_result(mode=MODE_LABEL, text="It works [1].", label="yes"):
    answer = {"label": label, "reason": "<b>Because</b>."} if mode == MODE_LABEL else {"text": text, "cited_ranks": [1]}
    return {"question": "Q?", "answer": answer, "no_rag": {"label": "maybe", "reason": "Unclear."},
            "settings": {"mode": mode, "chunking": "adaptive", "retrieval": "hybrid", "rerank": True,
                         "top_k": 1, "compare_no_rag": True},
            "weak_evidence": False,
            "sources": [{"rank": 1, "doc_id": "111", "chunk_id": "c", "passage": "matched part",
                         "text": "Intro. matched part. End.", "score": 0.03, "rerank_score": 4.0}],
            "timing": {"retrieval_ms": 120, "generation_ms": 2000, "total_ms": 2120},
            "reference": {"pubid": "111", "gold_answer": "yes", "gold_doc_rank": 1}}


# Tests for splitting the corpus into chunks

# Checking every chunk comes from its own document for all chunking methods
def test_chunks_map_back_to_their_documents():
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    for chunking in ["whole", "fixed", "adaptive"]:
        chunks = make_chunks(CORPUS, SECTIONS, chunking, WordTokenizer(), nlp)
        chunk_corpus, parents = build_chunk_corpus(chunks, CORPUS)
        assert set(parents.values()) == {"1", "2"}, chunking
        for chunk in chunks:
            assert chunk["text"] in CORPUS[chunk["doc_id"]]["text"], chunking
            assert parents[chunk["chunk_id"]] == chunk["doc_id"]
    assert len(make_chunks(CORPUS, SECTIONS, "whole", WordTokenizer(), nlp)) == 2


# Tests for searching chunks and mapping them to documents

PARENTS = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}


# Fake retriever returning four chunks from three documents
@pytest.fixture
def retriever():
    return ListRetriever([{"doc_id": c, "text": c, "score": 1.0} for c in ["a1", "a2", "b1", "c1"]])


# Checking only the best chunk of each document is kept
def test_keeps_best_chunk_per_parent_and_maps_ids(retriever):
    hits = search_chunked_documents("q", retriever, PARENTS, None, top_k=3, use_reranking=False)
    assert [(h["doc_id"], h["chunk_id"], h["rank"]) for h in hits] == [("A", "a1", 1), ("B", "b1", 2), ("C", "c1", 3)]


# Checking reranking changes the order before duplicates are removed
def test_reranking_reorders_before_deduplication(retriever):
    reranker = ScoreReranker({"a1": 0.1, "a2": 0.9, "b1": 0.5, "c1": 2.0})
    hits = search_chunked_documents("q", retriever, PARENTS, reranker, top_k=2, use_reranking=True)
    assert [(h["doc_id"], h["chunk_id"]) for h in hits] == [("C", "c1"), ("A", "a2")]


# Tests for saving and loading the search index

# Checking the index can be saved, loaded and rejected when settings change
def test_save_load_and_invalidate(tmp_path):
    chunks = [{"chunk_id": "1", "doc_id": "1", "text": "x"}, {"chunk_id": "2", "doc_id": "2", "text": "y"}]
    embeddings = np.eye(2, dtype=np.float32)
    fingerprint = index_fingerprint(CORPUS, "whole", "tok")
    folder = str(tmp_path)
    save_index(folder, fingerprint, chunks, embeddings)
    loaded_chunks, loaded_embeddings = load_index(folder, fingerprint)
    assert loaded_chunks == chunks
    np.testing.assert_array_equal(loaded_embeddings, embeddings)
    assert load_index(folder, index_fingerprint(CORPUS, "fixed", "tok")) is None
    assert load_index(os.path.join(folder, "missing"), fingerprint) is None


# Checking the fingerprint changes when the corpus or tokenizer changes
def test_fingerprint_changes_with_corpus_and_config():
    base = index_fingerprint(CORPUS, "adaptive", "tok")
    changed = dict(CORPUS, **{"2": {"title": "", "text": "different"}})
    assert base != index_fingerprint(changed, "adaptive", "tok")
    assert base != index_fingerprint(CORPUS, "adaptive", "other-tok")
    assert base == index_fingerprint(dict(CORPUS), "adaptive", "tok")


# Checking Prefetched returns the first top_k documents
def test_prefetched_returns_given_docs():
    assert Prefetched([1, 2, 3]).search("q", top_k=2) == [1, 2]


# Tests for the saved offline example answers

# Loading the saved examples from the repo root
@pytest.fixture
def saved(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    return load_saved_examples()


# Checking every saved example has answers for both modes
def test_every_example_has_both_modes(saved):
    assert [e["question"] for e in saved["examples"]] == [e["question"] for e in EXAMPLES]
    for example in saved["examples"]:
        for mode in [MODE_LABEL, MODE_EXPLAIN]:
            result = example["results"][mode]
            assert result["settings"]["mode"] == mode
            assert result["sources"]


# Checking saved examples find their source abstract and match the expert answer
def test_corpus_examples_retrieve_their_source_and_match_the_expert(saved):
    for example in saved["examples"]:
        reference = example["results"][MODE_LABEL]["reference"]
        if example["pubid"] is None:
            assert reference is None
            assert example["results"][MODE_EXPLAIN]["answer"]["text"] is None
            continue
        assert reference["gold_doc_rank"] == 1
        assert example["results"][MODE_LABEL]["answer"]["label"] == reference["gold_answer"]


# Checking saved examples are found even with different case or spaces
def test_find_saved_example_ignores_case_and_spacing(saved):
    assert find_saved_example(saved, "  " + EXAMPLES[0]["question"].upper() + " ") is not None
    assert find_saved_example(saved, "Not an example?") is None


# Tests for the HTML rendering of answers and sources

# Checking the yes/no answer is escaped and shows the no-RAG comparison
def test_label_answer_escapes_and_shows_comparison():
    page = render_answer(make_result())
    assert "<strong>Yes</strong>" in page
    assert "<b>Because</b>" not in page
    assert "Without retrieval" in page
    assert "Without retrieval" not in render_answer(make_result(), show_no_rag=False)


# Checking citations are shown and missing answers show a message
def test_explanation_and_insufficient_evidence():
    assert '<span class="mr-cite">[1]</span>' in render_answer(make_result(MODE_EXPLAIN))
    assert NOT_ENOUGH_EVIDENCE in render_answer(make_result(MODE_EXPLAIN, text=None))


# Checking sources are called closest matches only when no answer was given
def test_sources_are_labelled_closest_matches_only_when_no_answer_was_generated():
    declined = render_conversation([{"question": "Q?", "result": make_result(MODE_EXPLAIN, text=None)}])
    assert CLOSEST_MATCHES + "</div>" in declined
    assert CLOSEST_MATCHES_NOTE in declined
    assert "Sources</div>" not in declined
    for result in [make_result(MODE_EXPLAIN), dict(make_result(), weak_evidence=True)]:
        answered = render_conversation([{"question": "Q?", "result": result}])
        assert "Sources</div>" in answered
        assert CLOSEST_MATCHES_NOTE not in answered


# Checking the matched passage is highlighted in the source
def test_sources_highlight_the_matched_passage():
    sources = render_sources(make_result(MODE_EXPLAIN))
    assert "<mark>matched part</mark>" in sources
    assert "PubMed 111" in sources
    assert "cited" in sources


# Checking the page does not show GPU or model names
def test_no_hardware_or_model_details_on_the_page():
    page = render_answer(make_result()) + render_sources(make_result())
    for word in ["cuda", "GPU", "Qwen", "NVIDIA"]:
        assert word not in page


# Checking the chat keeps questions in order and shows each state
def test_conversation_keeps_order_and_states():
    assert "mr-empty" in render_conversation([])
    history = [{"question": "First <q>?", "result": make_result(MODE_EXPLAIN), "show_no_rag": False},
               {"question": "Second?", "result": None, "message": "Something went wrong."}]
    page = render_conversation(history, pending_question="Third?")
    assert page.index("First &lt;q&gt;?") < page.index("Second?")
    assert page.index("Second?") < page.index("Third?")
    assert page.count('class="mr-turn') == 3
    assert page.count("mr-sources-card") == 1
    assert "Something went wrong." in page
    assert "Generating answer..." in page
    assert "Generating answer..." not in render_conversation(history)


# Tests for choosing between the app and the terminal demo

# Checking demo.py starts the right mode without loading torch
def test_demo_routes_to_app_or_cli_without_importing_torch():
    code = ("import sys\n"
            "import demo, app\n"
            "assert 'torch' not in sys.modules\n"
            "calls = []\n"
            "app.main = lambda: calls.append('app')\n"
            "demo.run_cli = lambda: calls.append('cli')\n"
            "sys.argv = ['demo.py', '--saved-only']; demo.main()\n"
            "assert 'app' in calls and 'cli' not in calls and sys.argv == ['demo.py', '--saved-only']\n"
            "sys.argv = ['demo.py', '--cli', '--pubid', '1']; demo.main()\n"
            "assert 'cli' in calls and sys.argv == ['demo.py', '--pubid', '1']\n"
            "print('ok')\n")
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=180)
    assert completed.returncode == 0, completed.stderr[-2000:]


# Tests for the offline preview mode

# Checking the offline page builds without loading torch
def test_offline_page_builds_without_torch():
    code = ("import sys, app\n"
            "from src.demo_app.saved import load_saved_examples\n"
            "app.build_app(None, load_saved_examples())\n"
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n"
            "print('ok')\n")
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=180)
    assert completed.returncode == 0, completed.stderr[-2000:]
