"""Tests for src/generation/explain.py. The language model is replaced with a fake."""

import unittest
from unittest.mock import patch

from src.generation.explain import (
    EXPLANATION_INSTRUCTIONS,
    EXPLANATION_TOKEN_LIMIT,
    build_explanation_prompt,
    explain_question,
    find_citations,
    keep_supported_citations,
    trim_to_last_sentence,
)
from src.generation.rag_pipeline import ONE_WORD_FORMAT


DOCS = [
    {"doc_id": "111", "rank": 1, "score": 0.03, "text": "Treatment lowered blood pressure in older patients."},
    {"doc_id": "222", "rank": 2, "score": 0.02, "text": "An unrelated study of knee surgery recovery."},
]


# Fake retriever that returns the first top_k sample documents
class FakeRetriever:

    def search(self, query, top_k=5):
        self.last_top_k = top_k
        return DOCS[:top_k]


# Tests for the explanation prompt
class TestPrompt(unittest.TestCase):

    # Checking the prompt has the instructions, numbered abstracts and question
    def test_prompt_has_instructions_evidence_and_question(self):
        prompt = build_explanation_prompt("Does treatment work?", DOCS)
        self.assertTrue(prompt.startswith(EXPLANATION_INSTRUCTIONS))
        self.assertIn("[1] Treatment lowered blood pressure", prompt)
        self.assertTrue(prompt.endswith("Question: Does treatment work?"))
        self.assertNotIn(ONE_WORD_FORMAT, prompt)


# Tests for cleaning up the generated answer
class TestPostProcessing(unittest.TestCase):

    # Checking an unfinished last sentence is cut off
    def test_trim_to_last_sentence(self):
        self.assertEqual(trim_to_last_sentence("One. Two."), "One. Two.")
        self.assertEqual(trim_to_last_sentence("One [1]. Two was cut"), "One [1].")
        self.assertEqual(trim_to_last_sentence("no ending"), "no ending")

    def test_find_citations(self):
        self.assertEqual(find_citations("A [2]. B [1, 2].", DOCS), [2, 1])
        self.assertEqual(find_citations("A [7].", DOCS), [])

    def test_supported_citation_is_kept(self):
        text = "Treatment lowered blood pressure in older patients [1]."
        self.assertEqual(keep_supported_citations(text, DOCS), text)

    # Checking citations to missing or unrelated abstracts are removed
    def test_unsupported_and_unknown_citations_are_removed(self):
        text = "Treatment lowered blood pressure [2]. Something else entirely [7]."
        self.assertEqual(keep_supported_citations(text, DOCS),
                         "Treatment lowered blood pressure. Something else entirely.")

    def test_group_keeps_only_supporting_numbers(self):
        self.assertEqual(keep_supported_citations("Lowered blood pressure [1, 2].", DOCS), "Lowered blood pressure [1].")


# Tests for the full explain_question function
class TestExplainQuestion(unittest.TestCase):

    # Checking the answer is trimmed and only real citations are kept
    @patch("src.generation.explain.ask_model")
    def test_returns_trimmed_cited_answer(self, fake_ask_model):
        fake_ask_model.return_value = "Treatment lowered blood pressure [1]. And then"
        retriever = FakeRetriever()

        result = explain_question("Does treatment work?", "tokenizer", "model", retriever, top_k=2)

        self.assertEqual(retriever.last_top_k, 2)
        self.assertEqual(result["answer"], "Treatment lowered blood pressure [1].")
        self.assertEqual(result["cited_ranks"], [1])
        self.assertEqual([s["doc_id"] for s in result["sources"]], ["111", "222"])
        self.assertEqual(fake_ask_model.call_args.kwargs["max_new_tokens"], EXPLANATION_TOKEN_LIMIT)


if __name__ == "__main__":
    unittest.main()
