"""
Unit tests for src/generation/rag_pipeline.py.

The language model is replaced with a fake, so these run in seconds
without a GPU.

Run from the repo root:
    python -m unittest discover tests
"""

import unittest
from unittest.mock import patch

from src.generation.rag_pipeline import (
    LABEL_DEFINITIONS,
    ONE_WORD_FORMAT,
    answer_question,
    build_gold_abstract_prompt,
    build_no_rag_prompt,
    build_pubmedqa_corpus,
    build_rag_prompt,
    build_reason_request,
    clean_reason,
    first_sentence,
)


class FakeRetriever:
    # Stands in for a real retriever and returns two fixed abstracts

    def __init__(self):
        self.last_top_k = None

    # Returning two fixed documents and remembering top_k
    def search(self, query, top_k=5):
        self.last_top_k = top_k
        return [
            {"doc_id": "111", "rank": 1, "text": "Treatment lowered blood pressure."},
            {"doc_id": "222", "rank": 2, "text": "An unrelated study."},
        ][:top_k]


# Tests for building the prompts
class TestPrompts(unittest.TestCase):

    # Checking every prompt has the label definitions, question and answer format
    def test_every_prompt_has_definitions_question_and_format(self):
        question = "Does treatment lower blood pressure?"
        retrieved_docs = FakeRetriever().search(question, top_k=2)

        prompts = [
            build_no_rag_prompt(question),
            build_gold_abstract_prompt(question, ["Part one.", "Part two."]),
            build_rag_prompt(question, retrieved_docs),
        ]
        for prompt in prompts:
            self.assertIn(LABEL_DEFINITIONS, prompt)
            self.assertIn("Question: " + question, prompt)
            self.assertTrue(prompt.endswith(ONE_WORD_FORMAT))

    # Checking the no-RAG prompt contains no abstract
    def test_no_rag_prompt_has_no_evidence(self):
        prompt = build_no_rag_prompt("Is it safe?")
        self.assertNotIn("Abstract", prompt)

    # Checking the RAG prompt numbers abstracts by their rank
    def test_rag_prompt_numbers_abstracts_by_rank(self):
        retrieved_docs = FakeRetriever().search("q", top_k=2)
        prompt = build_rag_prompt("q", retrieved_docs)
        self.assertIn("[1] Treatment lowered blood pressure.", prompt)
        self.assertIn("[2] An unrelated study.", prompt)

    # Checking the gold abstract's sections are joined into one abstract
    def test_gold_prompt_joins_abstract_sections(self):
        prompt = build_gold_abstract_prompt("q", ["Part one.", "Part two."])
        self.assertIn("Abstract: Part one. Part two.", prompt)


# Tests for building the PubMedQA corpus
class TestCorpus(unittest.TestCase):

    # Checking the corpus has empty titles and never includes the long answer
    def test_corpus_uses_empty_titles_and_never_the_long_answer(self):
        labeled_data = [{
            "pubid": 123,
            "question": "Does X help?",
            "context": {"contexts": ["Background.", "Results."]},
            "long_answer": "X helps.",
        }]
        corpus = build_pubmedqa_corpus(labeled_data)

        self.assertEqual(list(corpus.keys()), ["123"])
        self.assertEqual(corpus["123"]["title"], "")
        self.assertEqual(corpus["123"]["text"], "Background. Results.")
        self.assertNotIn("X helps.", corpus["123"]["text"])

# Tests for building the reason prompt and cleaning the reason
class TestReasonHelpers(unittest.TestCase):

    # Checking the reason prompt only changes the last line
    def test_reason_request_swaps_only_the_last_line(self):
        label_prompt = build_no_rag_prompt("Is it safe?")
        reason_prompt = build_reason_request(label_prompt, "no")

        self.assertNotIn(ONE_WORD_FORMAT, reason_prompt)
        self.assertTrue(reason_prompt.endswith("The answer is no. In one short sentence, explain why."))
        self.assertEqual(
            reason_prompt.replace("The answer is no. In one short sentence, explain why.", ONE_WORD_FORMAT),
            label_prompt,
        )
    # Checking a prompt without the answer format line is rejected
    def test_reason_request_rejects_an_unknown_prompt(self):
        with self.assertRaises(ValueError):
            build_reason_request("A prompt with no answer format line.", "yes")

    # Checking a "Yes," or "No." at the start of the reason is removed
    def test_clean_reason_drops_a_repeated_label(self):
        self.assertEqual(clean_reason("Yes, the study found it."), "the study found it.")
        self.assertEqual(clean_reason("No. The trial was negative"), "The trial was negative")

    def test_clean_reason_keeps_words_that_start_like_a_label(self):
        # "Not" begins with "No" but is part of the reason
        self.assertEqual(clean_reason("Not enough patients were studied."), "Not enough patients were studied.")

    # Checking only the first sentence of the reason is kept
    def test_first_sentence_keeps_only_the_first(self):
        self.assertEqual(first_sentence("First point. Second point."), "First point.")
        self.assertEqual(first_sentence("Only one sentence"), "Only one sentence")


# Tests for answer_question with a fake model
class TestAnswerQuestion(unittest.TestCase):

    # Checking the no-RAG answer calls the model once with no sources
    @patch("src.generation.rag_pipeline.ask_model")
    def test_no_rag_answer(self, fake_ask_model):
        fake_ask_model.return_value = "Maybe"

        result = answer_question("Is it safe?", tokenizer=None, model=None)

        self.assertEqual(result["prediction"], "maybe")
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["reason"], "")
        self.assertEqual(fake_ask_model.call_count, 1)

    @patch("src.generation.rag_pipeline.ask_model")
    def test_rag_answer_with_reason(self, fake_ask_model):
        # first call gives the label, second call gives the reason
        fake_ask_model.side_effect = ["Yes", "Yes, treatment lowered blood pressure. More text."]
        retriever = FakeRetriever()

        result = answer_question("Does treatment work?", None, None, retriever=retriever, top_k=2, with_reason=True)

        self.assertEqual(retriever.last_top_k, 2)
        self.assertEqual(result["prediction"], "yes")
        self.assertEqual(result["reason"], "treatment lowered blood pressure.")
        self.assertEqual(result["sources"][0]["doc_id"], "111")
        self.assertEqual(fake_ask_model.call_count, 2)

        # the label call must use the plain one-word prompt
        label_prompt = fake_ask_model.call_args_list[0][0][2]
        self.assertTrue(label_prompt.endswith(ONE_WORD_FORMAT))

    # Checking no reason is asked for when the label cannot be read
    @patch("src.generation.rag_pipeline.ask_model")
    def test_no_reason_when_the_label_is_unreadable(self, fake_ask_model):
        fake_ask_model.return_value = "I am not sure"

        result = answer_question("Is it safe?", None, None, with_reason=True)

        self.assertEqual(result["prediction"], "unknown")
        self.assertEqual(result["reason"], "")
        self.assertEqual(fake_ask_model.call_count, 1)


if __name__ == "__main__":
    unittest.main()