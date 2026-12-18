"""
Unit tests for src/generation/rag_pipeline.py.

The language model is replaced with a fake, so these run in seconds
without a GPU.

Run from the repo root:
    python -m pytest tests
"""

import pytest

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

    # Remembering the last top_k asked for
    def __init__(self):
        self.last_top_k = None

    # Returning two fixed documents and remembering top_k
    def search(self, query, top_k=5):
        self.last_top_k = top_k
        return [
            {"doc_id": "111", "rank": 1, "text": "Treatment lowered blood pressure."},
            {"doc_id": "222", "rank": 2, "text": "An unrelated study."},
        ][:top_k]


# Replacing the language model in rag_pipeline with the recording fake
@pytest.fixture
def patched_ask_model(monkeypatch, fake_ask_model):
    monkeypatch.setattr("src.generation.rag_pipeline.ask_model", fake_ask_model)
    return fake_ask_model


# Tests for building the prompts

# Checking every prompt has the label definitions, question and answer format
def test_every_prompt_has_definitions_question_and_format():
    question = "Does treatment lower blood pressure?"
    retrieved_docs = FakeRetriever().search(question, top_k=2)

    prompts = [
        build_no_rag_prompt(question),
        build_gold_abstract_prompt(question, ["Part one.", "Part two."]),
        build_rag_prompt(question, retrieved_docs),
    ]
    for prompt in prompts:
        assert LABEL_DEFINITIONS in prompt
        assert "Question: " + question in prompt
        assert prompt.endswith(ONE_WORD_FORMAT)


# Checking the no-RAG prompt contains no abstract
def test_no_rag_prompt_has_no_evidence():
    prompt = build_no_rag_prompt("Is it safe?")
    assert "Abstract" not in prompt


# Checking the RAG prompt numbers abstracts by their rank
def test_rag_prompt_numbers_abstracts_by_rank():
    retrieved_docs = FakeRetriever().search("q", top_k=2)
    prompt = build_rag_prompt("q", retrieved_docs)
    assert "[1] Treatment lowered blood pressure." in prompt
    assert "[2] An unrelated study." in prompt


# Checking the gold abstract's sections are joined into one abstract
def test_gold_prompt_joins_abstract_sections():
    prompt = build_gold_abstract_prompt("q", ["Part one.", "Part two."])
    assert "Abstract: Part one. Part two." in prompt


# Tests for building the PubMedQA corpus

# Checking the corpus has empty titles and never includes the long answer
def test_corpus_uses_empty_titles_and_never_the_long_answer():
    labeled_data = [{
        "pubid": 123,
        "question": "Does X help?",
        "context": {"contexts": ["Background.", "Results."]},
        "long_answer": "X helps.",
    }]
    corpus = build_pubmedqa_corpus(labeled_data)

    assert list(corpus.keys()) == ["123"]
    assert corpus["123"]["title"] == ""
    assert corpus["123"]["text"] == "Background. Results."
    assert "X helps." not in corpus["123"]["text"]


# Tests for building the reason prompt and cleaning the reason

# Checking the reason prompt only changes the last line
def test_reason_request_swaps_only_the_last_line():
    label_prompt = build_no_rag_prompt("Is it safe?")
    reason_prompt = build_reason_request(label_prompt, "no")

    assert ONE_WORD_FORMAT not in reason_prompt
    assert reason_prompt.endswith("The answer is no. In one short sentence, explain why.")
    assert reason_prompt.replace("The answer is no. In one short sentence, explain why.", ONE_WORD_FORMAT) == label_prompt


# Checking a prompt without the answer format line is rejected
def test_reason_request_rejects_an_unknown_prompt():
    with pytest.raises(ValueError):
        build_reason_request("A prompt with no answer format line.", "yes")


# Checking a "Yes," or "No." at the start of the reason is removed
def test_clean_reason_drops_a_repeated_label():
    assert clean_reason("Yes, the study found it.") == "the study found it."
    assert clean_reason("No. The trial was negative") == "The trial was negative"


def test_clean_reason_keeps_words_that_start_like_a_label():
    # "Not" begins with "No" but is part of the reason
    assert clean_reason("Not enough patients were studied.") == "Not enough patients were studied."


# Checking only the first sentence of the reason is kept
def test_first_sentence_keeps_only_the_first():
    assert first_sentence("First point. Second point.") == "First point."
    assert first_sentence("Only one sentence") == "Only one sentence"


# Tests for answer_question with a fake model

# Checking the no-RAG answer calls the model once with no sources
def test_no_rag_answer(patched_ask_model):
    patched_ask_model.replies = ["Maybe"]

    result = answer_question("Is it safe?", tokenizer=None, model=None)

    assert result["prediction"] == "maybe"
    assert result["sources"] == []
    assert result["reason"] == ""
    assert patched_ask_model.call_count == 1


def test_rag_answer_with_reason(patched_ask_model):
    # first call gives the label, second call gives the reason
    patched_ask_model.replies = ["Yes", "Yes, treatment lowered blood pressure. More text."]
    retriever = FakeRetriever()

    result = answer_question("Does treatment work?", None, None, retriever=retriever, top_k=2, with_reason=True)

    assert retriever.last_top_k == 2
    assert result["prediction"] == "yes"
    assert result["reason"] == "treatment lowered blood pressure."
    assert result["sources"][0]["doc_id"] == "111"
    assert patched_ask_model.call_count == 2

    # the label call must use the plain one-word prompt
    label_prompt = patched_ask_model.calls[0][0][2]
    assert label_prompt.endswith(ONE_WORD_FORMAT)


# Checking no reason is asked for when the label cannot be read
def test_no_reason_when_the_label_is_unreadable(patched_ask_model):
    patched_ask_model.replies = ["I am not sure"]

    result = answer_question("Is it safe?", None, None, with_reason=True)

    assert result["prediction"] == "unknown"
    assert result["reason"] == ""
    assert patched_ask_model.call_count == 1
