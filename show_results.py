"""
Prints every evaluation result for Neeraj's part of Adaptive MedRAG.

Reads the saved result files in results/ and prints:
    1. accuracy, macro F1 and response time for every setup on the 900 test questions
    2. precision, recall and F1 for each label (yes / no / maybe)
    3. confusion matrices for no-RAG and the best RAG setup
    4. the hallucination check (300 test questions) and how often we agreed with the judge

No model is loaded, so this runs in seconds on any computer.

Run from the repo root:
    python show_results.py
"""

import json
import os

import pandas as pd

from src.evaluation.answer_metrics import (
    LABELS,
    build_confusion_matrix,
    calculate_accuracy,
    calculate_all_metrics,
    calculate_always_yes_accuracy,
    median_response_time,
)


RESULTS_FOLDER = "results"


def load_json(file_name):
    # Reading one result file, or returning None if it isn't there
    file_path = os.path.join(RESULTS_FOLDER, file_name)

    if not os.path.exists(file_path):
        print("Missing", file_path, "- skipping it")
        return None

    with open(file_path, "r") as result_file:
        return json.load(result_file)


def load_test_runs():
    # Collecting every test-set run as (setup name, abstracts sent, results)
    test_runs = []

    rag_file = load_json("rag_test_runs.json")
    if rag_file is not None:
        # no-RAG was rerun in the same session as RAG, so their times compare fairly
        test_runs.append(("No-RAG", 0, rag_file["runs"]["no_rag"]))
        test_runs.append(("Hybrid RAG, top 5", 5, rag_file["runs"]["rag_hybrid"]))

    rerank_file = load_json("rerank_test_runs.json")
    if rerank_file is not None:
        test_runs.append(("Hybrid RAG, top 3", 3, rerank_file["runs"]["hybrid_top3"]))
        test_runs.append(("Reranked RAG, top 3", 3, rerank_file["runs"]["rerank_top3"]))
        test_runs.append(("Hybrid RAG, top 1", 1, rerank_file["runs"]["hybrid_top1"]))

    gold_file = load_json("gold_abstract_test_run.json")
    if gold_file is not None:
        test_runs.append(("Gold abstract (best case)", 1, gold_file["run"]))

    return test_runs


def gold_abstract_found_rate(results):
    # Share of questions where retrieval found the abstract the question came from
    if "gold_doc_in_top_k" not in results[0]:
        return "n/a"

    found_count = 0
    for result in results:
        if result["gold_doc_in_top_k"]:
            found_count = found_count + 1

    return str(round(found_count / len(results) * 100, 1)) + "%"


# Printing a section title between two lines
def print_heading(title):
    print()
    print("=" * 90)
    print(title)
    print("=" * 90)


# Printing accuracy, macro F1, median time and retrieval rate for every setup
def print_main_table(test_runs):
    rows = []

    # always answering "yes" is the simple baseline every setup should beat
    first_results = test_runs[0][2]
    rows.append({
        "setup": "Always answer yes",
        "abstracts": "-",
        "accuracy": str(round(calculate_always_yes_accuracy(first_results) * 100, 1)) + "%",
        "macro F1": "-",
        "median ms": "-",
        "right abstract retrieved": "-",
    })

    for setup_name, abstracts_sent, results in test_runs:
        _, macro_f1 = calculate_all_metrics(results)
        rows.append({
            "setup": setup_name,
            "abstracts": abstracts_sent,
            "accuracy": str(round(calculate_accuracy(results) * 100, 1)) + "%",
            "macro F1": round(macro_f1, 3),
            "median ms": median_response_time(results),
            "right abstract retrieved": gold_abstract_found_rate(results),
        })

    print_heading("1. Main results (900 PubMedQA test questions, Qwen2.5-1.5B-Instruct)")
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print("Times come from different Colab sessions for some rows, so compare them roughly.")


# Printing precision, recall and F1 for each label
def print_label_table(test_runs):
    rows = []

    for setup_name, _, results in test_runs:
        all_label_metrics, _ = calculate_all_metrics(results)

        for label in LABELS:
            label_metrics = all_label_metrics[label]
            rows.append({
                "setup": setup_name,
                "label": label,
                "precision": round(label_metrics["precision"], 3),
                "recall": round(label_metrics["recall"], 3),
                "F1": round(label_metrics["f1"], 3),
            })

    print_heading("2. Precision, recall and F1 for each label (900 test questions)")
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print("Precision: when the model says this label, how often it is right.")
    print("Recall: of all questions with this label, how many the model caught.")


# Printing the confusion matrices for No-RAG and hybrid top 3
def print_confusion_matrices(test_runs):
    print_heading("3. Confusion matrices (rows = correct answer, columns = model's answer)")

    # no-RAG shows the model alone; hybrid top 3 is the best overall setup
    for setup_name, _, results in test_runs:
        if setup_name in ["No-RAG", "Hybrid RAG, top 3"]:
            print()
            print(setup_name)
            print(build_confusion_matrix(results).to_string())


# Printing how often each setup hallucinated
def print_hallucination_results():
    hallucination_file = load_json("hallucination_runs.json")
    if hallucination_file is None:
        return

    setup_names = {
        "no_rag": "No-RAG",
        "gold_abstract": "Gold abstract",
        "rag_hybrid_top3": "Hybrid RAG, top 3",
    }

    rows = []
    for setup_key in setup_names:
        counts = hallucination_file["test"]["hallucination"][setup_key]["counts"]
        rate = hallucination_file["test"]["hallucination"][setup_key]["hallucination_rate_percent"]
        rows.append({
            "setup": setup_names[setup_key],
            "supported": counts["supported"],
            "not supported": counts["not_supported"],
            "contradicted": counts["contradicted"],
            "hallucination rate": str(rate) + "%",
        })

    sample_size = hallucination_file["test_sample_size"]
    print_heading("4. Hallucination check (" + str(sample_size) + " random test questions)")
    print("The model gives a one-sentence reason for its answer, and an NLI model")
    print("(" + hallucination_file["judge_model"] + ")")
    print("checks whether the evidence supports that reason.")
    print()
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print("Hallucination rate = (not supported + contradicted) / " + str(sample_size) + ".")

    hand_check = hallucination_file.get("judge_hand_check")
    if hand_check is not None:
        print()
        print("Judge checked by hand on", hand_check["examples_checked"], "examples:",
              hand_check["agreed"], "agreed,",
              hand_check["judge_too_strict"], "too strict,",
              hand_check["judge_too_lenient"], "too lenient.")
        print("So the exact rates are approximate. The large gap between No-RAG and the")
        print("two setups with evidence is reliable, but the small gap between Gold abstract")
        print("and Hybrid RAG is not.")


# Printing all the result tables
def main():
    test_runs = load_test_runs()

    if len(test_runs) == 0:
        print("No result files found. Run this from the repo root, next to the results folder.")
        return

    print_main_table(test_runs)
    print_label_table(test_runs)
    print_confusion_matrices(test_runs)
    print_hallucination_results()


if __name__ == "__main__":
    main()