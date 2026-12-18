"""Tests for the demo app pipeline pieces, saved examples and rendering. No model is downloaded or loaded."""

import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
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

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, truncation=False):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


# Fake retriever that returns a fixed list of results
class ListRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, query, top_k=5):
        return [dict(r, rank=i) for i, r in enumerate(self.results[:top_k], start=1)]


class ScoreReranker:
    """Scores a candidate by a fixed table, like CrossEncoderReranker.rerank."""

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
class TestChunking(unittest.TestCase):

    # Checking every chunk comes from its own document for all chunking methods
    def test_chunks_map_back_to_their_documents(self):
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        for chunking in ["whole", "fixed", "adaptive"]:
            chunks = make_chunks(CORPUS, SECTIONS, chunking, WordTokenizer(), nlp)
            chunk_corpus, parents = build_chunk_corpus(chunks, CORPUS)
            self.assertEqual(set(parents.values()), {"1", "2"}, chunking)
            for chunk in chunks:
                self.assertIn(chunk["text"], CORPUS[chunk["doc_id"]]["text"], chunking)
                self.assertEqual(parents[chunk["chunk_id"]], chunk["doc_id"])
        self.assertEqual(len(make_chunks(CORPUS, SECTIONS, "whole", WordTokenizer(), nlp)), 2)


# Tests for searching chunks and mapping them to documents
class TestChunkedSearch(unittest.TestCase):

    def setUp(self):
        self.parents = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
        self.retriever = ListRetriever([{"doc_id": c, "text": c, "score": 1.0} for c in ["a1", "a2", "b1", "c1"]])

    def test_keeps_best_chunk_per_parent_and_maps_ids(self):
        hits = search_chunked_documents("q", self.retriever, self.parents, None, top_k=3, use_reranking=False)
        self.assertEqual([(h["doc_id"], h["chunk_id"], h["rank"]) for h in hits], [("A", "a1", 1), ("B", "b1", 2), ("C", "c1", 3)])

    # Checking reranking changes the order before duplicates are removed
    def test_reranking_reorders_before_deduplication(self):
        reranker = ScoreReranker({"a1": 0.1, "a2": 0.9, "b1": 0.5, "c1": 2.0})
        hits = search_chunked_documents("q", self.retriever, self.parents, reranker, top_k=2, use_reranking=True)
        self.assertEqual([(h["doc_id"], h["chunk_id"]) for h in hits], [("C", "c1"), ("A", "a2")])


# Tests for saving and loading the search index
class TestIndexCache(unittest.TestCase):

    # Checking the index can be saved, loaded and rejected when settings change
    def test_save_load_and_invalidate(self):
        chunks = [{"chunk_id": "1", "doc_id": "1", "text": "x"}, {"chunk_id": "2", "doc_id": "2", "text": "y"}]
        embeddings = np.eye(2, dtype=np.float32)
        fingerprint = index_fingerprint(CORPUS, "whole", "tok")
        with tempfile.TemporaryDirectory() as folder:
            save_index(folder, fingerprint, chunks, embeddings)
            loaded_chunks, loaded_embeddings = load_index(folder, fingerprint)
            self.assertEqual(loaded_chunks, chunks)
            np.testing.assert_array_equal(loaded_embeddings, embeddings)
            self.assertIsNone(load_index(folder, index_fingerprint(CORPUS, "fixed", "tok")))
            self.assertIsNone(load_index(os.path.join(folder, "missing"), fingerprint))

    # Checking the fingerprint changes when the corpus or tokenizer changes
    def test_fingerprint_changes_with_corpus_and_config(self):
        base = index_fingerprint(CORPUS, "adaptive", "tok")
        changed = dict(CORPUS, **{"2": {"title": "", "text": "different"}})
        self.assertNotEqual(base, index_fingerprint(changed, "adaptive", "tok"))
        self.assertNotEqual(base, index_fingerprint(CORPUS, "adaptive", "other-tok"))
        self.assertEqual(base, index_fingerprint(dict(CORPUS), "adaptive", "tok"))

    def test_prefetched_returns_given_docs(self):
        self.assertEqual(Prefetched([1, 2, 3]).search("q", top_k=2), [1, 2])


# Tests for the saved offline example answers
class TestSavedExamples(unittest.TestCase):

    def setUp(self):
        os.chdir(REPO_ROOT)
        self.saved = load_saved_examples()

    # Checking every saved example has answers for both modes
    def test_every_example_has_both_modes(self):
        self.assertEqual([e["question"] for e in self.saved["examples"]], [e["question"] for e in EXAMPLES])
        for example in self.saved["examples"]:
            for mode in [MODE_LABEL, MODE_EXPLAIN]:
                result = example["results"][mode]
                self.assertEqual(result["settings"]["mode"], mode)
                self.assertTrue(result["sources"])

    # Checking saved examples find their source abstract and match the expert answer
    def test_corpus_examples_retrieve_their_source_and_match_the_expert(self):
        for example in self.saved["examples"]:
            reference = example["results"][MODE_LABEL]["reference"]
            if example["pubid"] is None:
                self.assertIsNone(reference)
                self.assertIsNone(example["results"][MODE_EXPLAIN]["answer"]["text"])
                continue
            self.assertEqual(reference["gold_doc_rank"], 1)
            self.assertEqual(example["results"][MODE_LABEL]["answer"]["label"], reference["gold_answer"])

    def test_find_saved_example_ignores_case_and_spacing(self):
        self.assertIsNotNone(find_saved_example(self.saved, "  " + EXAMPLES[0]["question"].upper() + " "))
        self.assertIsNone(find_saved_example(self.saved, "Not an example?"))



# Tests for the HTML rendering of answers and sources
class TestRender(unittest.TestCase):

    # Checking the yes/no answer is escaped and shows the no-RAG comparison
    def test_label_answer_escapes_and_shows_comparison(self):
        page = render_answer(make_result())
        self.assertIn("<strong>Yes</strong>", page)
        self.assertNotIn("<b>Because</b>", page)
        self.assertIn("Without retrieval", page)
        self.assertNotIn("Without retrieval", render_answer(make_result(), show_no_rag=False))

    def test_explanation_and_insufficient_evidence(self):
        self.assertIn('<span class="mr-cite">[1]</span>', render_answer(make_result(MODE_EXPLAIN)))
        self.assertIn(NOT_ENOUGH_EVIDENCE, render_answer(make_result(MODE_EXPLAIN, text=None)))

    # Checking sources are called closest matches only when no answer was given
    def test_sources_are_labelled_closest_matches_only_when_no_answer_was_generated(self):
        declined = render_conversation([{"question": "Q?", "result": make_result(MODE_EXPLAIN, text=None)}])
        self.assertIn(CLOSEST_MATCHES + "</div>", declined)
        self.assertIn(CLOSEST_MATCHES_NOTE, declined)
        self.assertNotIn("Sources</div>", declined)
        for result in [make_result(MODE_EXPLAIN), dict(make_result(), weak_evidence=True)]:
            answered = render_conversation([{"question": "Q?", "result": result}])
            self.assertIn("Sources</div>", answered)
            self.assertNotIn(CLOSEST_MATCHES_NOTE, answered)

    # Checking the matched passage is highlighted in the source
    def test_sources_highlight_the_matched_passage(self):
        sources = render_sources(make_result(MODE_EXPLAIN))
        self.assertIn("<mark>matched part</mark>", sources)
        self.assertIn("PubMed 111", sources)
        self.assertIn("cited", sources)

    # Checking the page does not show GPU or model names
    def test_no_hardware_or_model_details_on_the_page(self):
        page = render_answer(make_result()) + render_sources(make_result())
        for word in ["cuda", "GPU", "Qwen", "NVIDIA"]:
            self.assertNotIn(word, page)

    # Checking the chat keeps questions in order and shows each state
    def test_conversation_keeps_order_and_states(self):
        self.assertIn("mr-empty", render_conversation([]))
        history = [{"question": "First <q>?", "result": make_result(MODE_EXPLAIN), "show_no_rag": False},
                   {"question": "Second?", "result": None, "message": "Something went wrong."}]
        page = render_conversation(history, pending_question="Third?")
        self.assertLess(page.index("First &lt;q&gt;?"), page.index("Second?"))
        self.assertLess(page.index("Second?"), page.index("Third?"))
        self.assertEqual(page.count('class="mr-turn'), 3)
        self.assertEqual(page.count("mr-sources-card"), 1)
        self.assertIn("Something went wrong.", page)
        self.assertIn("Generating answer...", page)
        self.assertNotIn("Generating answer...", render_conversation(history))



# Tests for choosing between the app and the terminal demo
class TestDemoEntryPoint(unittest.TestCase):

    # Checking demo.py starts the right mode without loading torch
    def test_demo_routes_to_app_or_cli_without_importing_torch(self):
        code = ("import sys\n"
                "from unittest.mock import patch\n"
                "import demo, app\n"
                "assert 'torch' not in sys.modules\n"
                "with patch.object(app, 'main') as app_main, patch.object(demo, 'run_cli') as cli:\n"
                "    sys.argv = ['demo.py', '--saved-only']; demo.main()\n"
                "    assert app_main.called and not cli.called and sys.argv == ['demo.py', '--saved-only']\n"
                "    sys.argv = ['demo.py', '--cli', '--pubid', '1']; demo.main()\n"
                "    assert cli.called and sys.argv == ['demo.py', '--pubid', '1']\n"
                "print('ok')\n")
        completed = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])


# Tests for the offline preview mode
class TestOfflineMode(unittest.TestCase):

    # Checking the offline page builds without loading torch
    def test_offline_page_builds_without_torch(self):
        code = ("import sys, app\n"
                "from src.demo_app.saved import load_saved_examples\n"
                "app.build_app(None, load_saved_examples())\n"
                "assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n"
                "print('ok')\n")
        completed = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
