"""
Adaptive MedRAG demo.

    python demo.py                 the Gradio app (same as python app.py)
    python demo.py --saved-only    the app with precomputed example answers, no model needed
    python demo.py --cpu           the app on the CPU

Original terminal demo (Neeraj's part: answer generation). Asks one PubMedQA question
without evidence (no-RAG) and with the top hybrid-retrieved abstracts (RAG), then prints
both answers, the model's one-sentence reason, the sources and the timings:
    python demo.py --cli                          first PubMedQA question
    python demo.py --cli --pubid 21645374         a PubMedQA question by its ID
    python demo.py --cli --question "Does ...?"   any question you type
    python demo.py --cli --top-k 5                send 5 abstracts instead of 3
"""

import argparse
import sys
import textwrap


def read_arguments():
    from src.generation.rag_pipeline import DEFAULT_TOP_K

    # Reading the options typed after "python demo.py --cli"
    parser = argparse.ArgumentParser(description="Ask PubMedQA questions with and without RAG.")
    parser.add_argument("--question", help="any biomedical question to ask")
    parser.add_argument("--pubid", help="PubMed ID of a PubMedQA question, to also show its gold answer")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="number of abstracts to send")
    return parser.parse_args()


def pick_question(arguments, labeled_data):
    # Returning the question to ask and its gold answer (None for a typed question)
    if arguments.question:
        return arguments.question, None

    if arguments.pubid:
        for example in labeled_data:
            if str(example["pubid"]) == arguments.pubid:
                return example["question"], example["final_decision"]
        raise ValueError("No PubMedQA question with pubid " + arguments.pubid)

    first_example = labeled_data[0]
    return first_example["question"], first_example["final_decision"]


def print_answer(setup_name, result, gold_answer):
    # Printing one answer, marked correct or wrong when the gold answer is known
    line = setup_name + ": " + result["prediction"] + "   (" + str(result["response_time_ms"]) + " ms)"

    if gold_answer is not None:
        if result["prediction"] == gold_answer:
            line = line + "   CORRECT"
        else:
            line = line + "   WRONG"

    print(line)
    if result["reason"]:
        print(textwrap.fill("Reason: " + result["reason"], width=100, subsequent_indent="        "))


# Answering one question with and without RAG and printing both in the terminal
def run_cli():
    from datasets import load_dataset

    from src.generation.llm import MODEL_NAME, load_model
    from src.generation.rag_pipeline import answer_question, build_pubmedqa_corpus
    from src.retrieval.bm25 import BM25Retriever
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.hybrid import HybridRetriever

    arguments = read_arguments()

    print("Loading PubMedQA...")
    # pqa_labeled is the 1,000 expert-labeled questions used in all experiments
    labeled_data = load_dataset("qiaojin/PubMedQA", "pqa_labeled")["train"]
    corpus = build_pubmedqa_corpus(labeled_data)

    print("Building the hybrid retriever over", len(corpus), "abstracts...")
    bm25_retriever = BM25Retriever(corpus)
    dense_retriever = DenseRetriever(corpus)
    hybrid_retriever = HybridRetriever(bm25_retriever, dense_retriever)

    print("Loading", MODEL_NAME, "...")
    tokenizer, model = load_model()

    # the first call is slow while everything warms up, so it isn't timed
    answer_question("warm up", tokenizer, model, retriever=hybrid_retriever, top_k=1)

    question, gold_answer = pick_question(arguments, labeled_data)

    no_rag_result = answer_question(question, tokenizer, model, with_reason=True)
    rag_result = answer_question(
        question, tokenizer, model,
        retriever=hybrid_retriever, top_k=arguments.top_k, with_reason=True,
    )

    print()
    print("=" * 100)
    print(textwrap.fill("QUESTION: " + question, width=100))
    print("=" * 100)

    print("Top", arguments.top_k, "abstracts from hybrid retrieval:")
    for source in rag_result["sources"]:
        # first 40 words are enough to see what each abstract is about
        words = source["text"].split()
        preview = " ".join(words[:40])
        if len(words) > 40:
            preview = preview + " ..."
        print(textwrap.fill("[" + str(source["rank"]) + "] PubMed " + source["doc_id"] + ": " + preview,
                            width=100, subsequent_indent="    "))
    print("-" * 100)

    print_answer("No-RAG", no_rag_result, gold_answer)
    print_answer("RAG   ", rag_result, gold_answer)

    if gold_answer is not None:
        print("Gold  :", gold_answer)

    print("Times include only the label call; the reason is a second, separate call.")


# Running the terminal demo with --cli, otherwise the app
def main():
    if "--cli" in sys.argv:
        sys.argv.remove("--cli")
        run_cli()
    else:
        import app
        app.main()


if __name__ == "__main__":
    main()