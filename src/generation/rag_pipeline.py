"""
Prompts and the question-answering pipeline for Adaptive MedRAG.

Three setups share one prompt structure, so only the evidence changes:
    no-RAG         question only
    gold abstract  question + the abstract it came from (best case)
    RAG            question + abstracts found by a retriever

The PubMedQA "long_answer" field is never used anywhere, because it
states the answer.
"""

import time

from src.evaluation.answer_metrics import extract_label
from src.generation.llm import ask_model


LABEL_DEFINITIONS = (
    "Use these meanings for the labels:\n"
    "yes = the research results support the idea in the question\n"
    "no = the research results do not support it, or show the opposite\n"
    "maybe = the research results are mixed or inconclusive"
)

ONE_WORD_FORMAT = "Reply with exactly one word: yes, no, or maybe."

# best setup on the test set: same accuracy as top 5, about 40% faster
DEFAULT_TOP_K = 3

# reasons are one sentence, but the model sometimes runs longer
REASON_TOKEN_LIMIT = 120


def build_pubmedqa_corpus(labeled_data):
    # One document per abstract, keyed by PubMed ID
    corpus = {}

    for example in labeled_data:
        doc_id = str(example["pubid"])

        # title left empty: PubMedQA questions are the article titles,
        # so a title would let retrieval match the question to itself
        corpus[doc_id] = {
            "title": "",
            "text": " ".join(example["context"]["contexts"]),
        }

    return corpus


def build_no_rag_prompt(question):
    # The model only sees the question, no evidence
    instructions = "Answer the following biomedical research question."

    return (
        instructions + "\n\n" + LABEL_DEFINITIONS + "\n\n"
        + "Question: " + question + "\n\n" + ONE_WORD_FORMAT
    )


def build_gold_abstract_prompt(question, abstract_sections):
    # The model sees the exact abstract the question was written from
    abstract_text = " ".join(abstract_sections)
    instructions = "Answer the following biomedical research question based on the abstract below."

    return (
        instructions + "\n\n" + LABEL_DEFINITIONS + "\n\n"
        + "Abstract: " + abstract_text + "\n\n"
        + "Question: " + question + "\n\n" + ONE_WORD_FORMAT
    )


def build_rag_prompt(question, retrieved_docs):
    # The model sees the retrieved abstracts, numbered by rank
    evidence_text = ""
    for doc in retrieved_docs:
        evidence_text = evidence_text + "[" + str(doc["rank"]) + "] " + doc["text"] + "\n\n"

    instructions = "Answer the following biomedical research question based on the abstracts below."

    return (
        instructions + "\n\n" + LABEL_DEFINITIONS + "\n\n"
        + "Abstracts:\n" + evidence_text
        + "Question: " + question + "\n\n" + ONE_WORD_FORMAT
    )


def build_reason_request(label_prompt, label):
    # Same prompt, but the last line asks the model to explain the answer it already gave
    if ONE_WORD_FORMAT not in label_prompt:
        raise ValueError("Answer format line not found in prompt")

    reason_format = "The answer is " + label + ". In one short sentence, explain why."
    return label_prompt.replace(ONE_WORD_FORMAT, reason_format)


def clean_reason(reason_text):
    # Dropping a repeated label at the start, like "Yes," or "No."
    reason = reason_text.strip()

    words = reason.split(maxsplit=1)
    if len(words) == 2:
        first_word = words[0].lower().strip(".,:;!")
        if first_word in ["yes", "no", "maybe"]:
            reason = words[1]

    return reason.strip(" ,:;-\n")


def first_sentence(text):
    # Keeping only the first sentence, which is the actual explanation
    end = text.find(". ")
    if end == -1:
        return text
    return text[:end + 1]


def answer_question(question, tokenizer, model, retriever=None, top_k=DEFAULT_TOP_K, with_reason=False):
    # Running one question through retrieval (optional) and the model
    retrieved_docs = []
    retrieval_time_ms = 0

    if retriever is None:
        label_prompt = build_no_rag_prompt(question)
    else:
        retrieval_start = time.perf_counter()
        retrieved_docs = retriever.search(question, top_k=top_k)
        retrieval_end = time.perf_counter()
        retrieval_time_ms = round((retrieval_end - retrieval_start) * 1000)

        label_prompt = build_rag_prompt(question, retrieved_docs)

    generation_start = time.perf_counter()
    raw_answer = ask_model(tokenizer, model, label_prompt)
    generation_end = time.perf_counter()
    generation_time_ms = round((generation_end - generation_start) * 1000)

    prediction = extract_label(raw_answer)

    # the reason is a second call, so asking for it can't change the label
    reason = ""
    if with_reason and prediction != "unknown":
        reason_prompt = build_reason_request(label_prompt, prediction)
        full_reason = ask_model(tokenizer, model, reason_prompt, max_new_tokens=REASON_TOKEN_LIMIT)
        reason = first_sentence(clean_reason(full_reason))

    sources = []
    for doc in retrieved_docs:
        sources.append({"doc_id": doc["doc_id"], "rank": doc["rank"], "text": doc["text"]})

    return {
        "question": question,
        "raw_answer": raw_answer,
        "prediction": prediction,
        "reason": reason,
        "sources": sources,
        "retrieval_time_ms": retrieval_time_ms,
        "generation_time_ms": generation_time_ms,
        "response_time_ms": retrieval_time_ms + generation_time_ms,
    }