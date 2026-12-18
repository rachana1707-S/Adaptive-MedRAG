"""Tests for src/generation/explain.py. The language model is replaced with a fake."""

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

    # Remembering top_k and returning that many documents
    def search(self, query, top_k=5):
        self.last_top_k = top_k
        return DOCS[:top_k]


# Tests for the explanation prompt

# Checking the prompt has the instructions, numbered abstracts and question
def test_prompt_has_instructions_evidence_and_question():
    prompt = build_explanation_prompt("Does treatment work?", DOCS)
    assert prompt.startswith(EXPLANATION_INSTRUCTIONS)
    assert "[1] Treatment lowered blood pressure" in prompt
    assert prompt.endswith("Question: Does treatment work?")
    assert ONE_WORD_FORMAT not in prompt


# Tests for cleaning up the generated answer

# Checking an unfinished last sentence is cut off
def test_trim_to_last_sentence():
    assert trim_to_last_sentence("One. Two.") == "One. Two."
    assert trim_to_last_sentence("One [1]. Two was cut") == "One [1]."
    assert trim_to_last_sentence("no ending") == "no ending"


# Checking citation numbers are found and unknown ones are ignored
def test_find_citations():
    assert find_citations("A [2]. B [1, 2].", DOCS) == [2, 1]
    assert find_citations("A [7].", DOCS) == []


# Checking a citation that matches its abstract is kept
def test_supported_citation_is_kept():
    text = "Treatment lowered blood pressure in older patients [1]."
    assert keep_supported_citations(text, DOCS) == text


# Checking citations to missing or unrelated abstracts are removed
def test_unsupported_and_unknown_citations_are_removed():
    text = "Treatment lowered blood pressure [2]. Something else entirely [7]."
    assert keep_supported_citations(text, DOCS) == "Treatment lowered blood pressure. Something else entirely."


# Checking only matching numbers are kept in a group like [1, 2]
def test_group_keeps_only_supporting_numbers():
    assert keep_supported_citations("Lowered blood pressure [1, 2].", DOCS) == "Lowered blood pressure [1]."


# Tests for the full explain_question function

# Checking the answer is trimmed and only real citations are kept
def test_returns_trimmed_cited_answer(monkeypatch, fake_ask_model):
    monkeypatch.setattr("src.generation.explain.ask_model", fake_ask_model)
    fake_ask_model.replies = ["Treatment lowered blood pressure [1]. And then"]
    retriever = FakeRetriever()

    result = explain_question("Does treatment work?", "tokenizer", "model", retriever, top_k=2)

    assert retriever.last_top_k == 2
    assert result["answer"] == "Treatment lowered blood pressure [1]."
    assert result["cited_ranks"] == [1]
    assert [s["doc_id"] for s in result["sources"]] == ["111", "222"]
    assert fake_ask_model.calls[-1][1]["max_new_tokens"] == EXPLANATION_TOKEN_LIMIT
