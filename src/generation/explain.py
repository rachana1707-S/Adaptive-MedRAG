"""
Explanation mode: a short plain-English answer built only from the retrieved abstracts, citing them as [n].

Not part of the PubMedQA evaluation; rag_pipeline.py and its one-word prompts are unchanged.
"""

import re
import time

from src.generation.llm import ask_model
from src.generation.rag_pipeline import DEFAULT_TOP_K


EXPLANATION_INSTRUCTIONS = (
    "Answer the biomedical research question below using only the numbered abstracts.\n"
    "Write 2 to 4 short sentences in plain English.\n"
    "Cite the abstracts you rely on by their numbers in square brackets, like [1] or [2].\n"
    "If the abstracts do not contain evidence that answers the question, say that the "
    "retrieved abstracts do not answer it, and do not guess."
)
EXPLANATION_TOKEN_LIMIT = 200
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# share of a sentence's content words that must appear in a cited abstract to keep the citation
MIN_CITATION_OVERLAP = 0.3


# Putting the instructions, numbered abstracts and question into one prompt
def build_explanation_prompt(question, retrieved_docs):
    evidence_text = ""
    for doc in retrieved_docs:
        evidence_text = evidence_text + "[" + str(doc["rank"]) + "] " + doc["text"] + "\n\n"

    return EXPLANATION_INSTRUCTIONS + "\n\nAbstracts:\n" + evidence_text + "Question: " + question


# Cutting off an unfinished sentence at the end
def trim_to_last_sentence(text):
    text = text.strip()
    if text.endswith((".", "!", "?")):
        return text
    last_end = max(text.rfind(ending) for ending in ".!?")
    return text if last_end == -1 else text[:last_end + 1]


# Getting the longer words in a text to check if a citation matches
def content_words(text):
    return set(re.findall(r"[a-z0-9][a-z0-9\-]{3,}", text.lower()))


def keep_supported_citations(answer_text, retrieved_docs):
    """Drop citation markers that point to no retrieved abstract or to one sharing too few words with the sentence."""
    doc_words = {doc["rank"]: content_words(doc["text"]) for doc in retrieved_docs}
    sentences = []

    for sentence in re.split(r"(?<=[.!?])\s+", answer_text.strip()):
        words = content_words(CITATION.sub("", sentence))

        # Keeping only the citations whose abstract shares enough words with the sentence
        def check(match):
            kept = []
            for number in match.group(1).split(","):
                rank = int(number)
                if rank in doc_words and words and len(words & doc_words[rank]) / len(words) >= MIN_CITATION_OVERLAP:
                    kept.append(str(rank))
            return "[" + ", ".join(kept) + "]" if kept else ""

        sentences.append(CITATION.sub(check, sentence))

    return re.sub(r"\s+([.,;:])", r"\1", " ".join(sentences)).strip()


# Getting the cited abstract numbers that actually exist
def find_citations(answer_text, retrieved_docs):
    valid_ranks = {doc["rank"] for doc in retrieved_docs}
    cited = []
    for group in CITATION.findall(answer_text):
        for number in group.split(","):
            rank = int(number)
            if rank in valid_ranks and rank not in cited:
                cited.append(rank)
    return cited


# Retrieving abstracts and generating an explained answer
def explain_question(question, tokenizer, model, retriever, top_k=DEFAULT_TOP_K,
                     max_new_tokens=EXPLANATION_TOKEN_LIMIT):
    retrieval_start = time.perf_counter()
    retrieved_docs = retriever.search(question, top_k=top_k)
    retrieval_time_ms = round((time.perf_counter() - retrieval_start) * 1000)

    generation_start = time.perf_counter()
    raw_answer = ask_model(tokenizer, model, build_explanation_prompt(question, retrieved_docs),
                           max_new_tokens=max_new_tokens)
    generation_time_ms = round((time.perf_counter() - generation_start) * 1000)

    answer = keep_supported_citations(trim_to_last_sentence(raw_answer), retrieved_docs)

    return {
        "question": question,
        "raw_answer": raw_answer,
        "answer": answer,
        "cited_ranks": find_citations(answer, retrieved_docs),
        "sources": [{"doc_id": doc["doc_id"], "rank": doc["rank"], "score": doc.get("score"), "text": doc["text"]}
                    for doc in retrieved_docs],
        "retrieval_time_ms": retrieval_time_ms,
        "generation_time_ms": generation_time_ms,
        "response_time_ms": retrieval_time_ms + generation_time_ms,
    }
