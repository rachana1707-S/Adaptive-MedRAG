"""Precomputed example answers and the project's saved evaluation results. Standard library only."""

import csv
import json
import os

from src.demo_app.pipeline import normalize_question


SAVED_EXAMPLES_PATH = os.path.join("app_data", "saved_examples.json")


def load_saved_examples(path=SAVED_EXAMPLES_PATH):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def find_saved_example(saved, question):
    if saved is None:
        return None
    wanted = normalize_question(question)
    return next((e for e in saved["examples"] if normalize_question(e["question"]) == wanted), None)


def _read_json(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _read_csv(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def pct(value):
    return f"{float(value) * 100:.1f}%"


def load_results_tables(folder="results"):
    """Compact tables built from the saved experiment outputs: (title, note, headers, rows)."""
    tables = []

    rows = []
    no_rag = _read_json(folder, "no_rag_eval_summary.json")
    if no_rag:
        rows.append(["Always answer \"yes\"", pct(no_rag["always_yes_accuracy"]), "–"])
        rows.append(["No retrieval", pct(no_rag["accuracy"]), f"{no_rag['macro_f1']:.3f}"])
    names = {"hybrid_top1": "Hybrid RAG, top 1", "hybrid_top3": "Hybrid RAG, top 3",
             "rag_hybrid": "Hybrid RAG, top 5", "rerank_top3": "Hybrid + reranking, top 3"}
    summaries = {s["run"]: s for name in ["rag_test_runs.json", "rerank_test_runs.json"]
                 for s in (_read_json(folder, name) or {}).get("summaries", [])}
    for run, label in names.items():
        if run in summaries:
            rows.append([label, pct(summaries[run]["accuracy"]), f"{summaries[run]['macro_f1']:.3f}"])
    gold = _read_json(folder, "gold_abstract_test_run.json")
    if gold:
        rows.append(["Correct abstract given (upper bound)", pct(gold["summary"]["accuracy"]),
                     f"{gold['summary']['macro_f1']:.3f}"])
    tables.append(("Answer accuracy", "PubMedQA, 900 test questions, Qwen2.5-1.5B-Instruct, whole abstracts.",
                   ["Setup", "Accuracy", "Macro F1"], rows))

    rows = [[r["Method"], f"{float(r['Recall@10']):.3f}", f"{float(r['nDCG@10']):.3f}", f"{float(r['Latency (ms)']):.0f}"]
            for r in _read_csv(folder, "chunk_reranking_summary.csv")]
    tables.append(("Retrieval: chunking and reranking", "NFCorpus, 323 test queries.",
                   ["Method", "Recall@10", "nDCG@10", "ms / query"], rows))

    rows = [[r["Method"], pct(r["Paired Hit@5"]), pct(r["Paired Hit@10"]), f"{float(r['Latency (ms)']):.0f}"]
            for r in _read_csv(folder, "pubmedqa_reranking_summary.csv")]
    tables.append(("Retrieval: finding the source abstract", "PubMedQA, 1,000 questions.",
                   ["Method", "Hit@5", "Hit@10", "ms / query"], rows))

    hallucination = _read_json(folder, "hallucination_runs.json")
    if hallucination:
        labels = {"no_rag": "No retrieval", "gold_abstract": "Correct abstract given", "rag_hybrid_top3": "Hybrid RAG, top 3"}
        rows = [[labels.get(run, run), f"{values['hallucination_rate_percent']:.1f}%"]
                for run, values in hallucination["test"]["hallucination"].items()]
        tables.append(("Reasons not supported by the evidence",
                       "300 test questions, judged by an NLI model (agreed with a hand check on 14 of 20).",
                       ["Setup", "Unsupported"], rows))

    return tables
