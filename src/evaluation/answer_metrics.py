"""
Answer evaluation for Adaptive MedRAG (PubMedQA yes / no / maybe).

Turns the model's raw text into a label, then measures accuracy,
per-label precision / recall / F1, macro F1, a confusion matrix
and response time.
"""

import pandas as pd


LABELS = ["yes", "no", "maybe"]

# "unknown" is a column too, so answers we couldn't read still show up
PREDICTION_COLUMNS = ["yes", "no", "maybe", "unknown"]


def extract_label(answer_text):
    # Reading yes / no / maybe out of the model's raw answer
    cleaned_text = answer_text.lower()

    punctuation_marks = [".", ",", "!", "?", ":", ";", "\"", "'", "*"]
    for mark in punctuation_marks:
        cleaned_text = cleaned_text.replace(mark, " ")

    words = cleaned_text.split()

    # check whole words only, so "not" or "know" don't count as "no"
    for word in words:
        if word == "yes":
            return "yes"
        if word == "no":
            return "no"
        if word == "maybe":
            return "maybe"

    return "unknown"


def calculate_accuracy(results):
    # Share of questions where the prediction matches the gold answer
    if len(results) == 0:
        return 0.0

    correct_count = 0
    for result in results:
        if result["prediction"] == result["gold_answer"]:
            correct_count = correct_count + 1

    return correct_count / len(results)


def calculate_always_yes_accuracy(results):
    # Accuracy of a baseline that answers "yes" to every question
    if len(results) == 0:
        return 0.0

    gold_yes_count = 0
    for result in results:
        if result["gold_answer"] == "yes":
            gold_yes_count = gold_yes_count + 1

    return gold_yes_count / len(results)


def calculate_label_metrics(results, label):
    # Precision, recall and F1 for one label
    true_positives = 0   # model said this label, and it was correct
    false_positives = 0  # model said this label, but the gold answer was different
    false_negatives = 0  # gold answer was this label, but the model said something else

    for result in results:
        predicted = result["prediction"]
        gold = result["gold_answer"]

        if predicted == label and gold == label:
            true_positives = true_positives + 1
        elif predicted == label and gold != label:
            false_positives = false_positives + 1
        elif predicted != label and gold == label:
            false_negatives = false_negatives + 1

    # a label the model never predicted would divide by zero, so it scores 0
    if true_positives + false_positives == 0:
        precision = 0.0
    else:
        precision = true_positives / (true_positives + false_positives)

    if true_positives + false_negatives == 0:
        recall = 0.0
    else:
        recall = true_positives / (true_positives + false_negatives)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def calculate_all_metrics(results):
    # Per-label metrics plus macro F1 (each label counts equally)
    all_label_metrics = {}
    f1_total = 0.0

    for label in LABELS:
        label_metrics = calculate_label_metrics(results, label)
        all_label_metrics[label] = label_metrics
        f1_total = f1_total + label_metrics["f1"]

    macro_f1 = f1_total / len(LABELS)
    return all_label_metrics, macro_f1


def build_confusion_matrix(results):
    # Rows are gold answers, columns are what the model predicted
    matrix = {}
    for gold_label in LABELS:
        matrix[gold_label] = {}
        for predicted_label in PREDICTION_COLUMNS:
            matrix[gold_label][predicted_label] = 0

    for result in results:
        gold_label = result["gold_answer"]
        predicted_label = result["prediction"]
        matrix[gold_label][predicted_label] = matrix[gold_label][predicted_label] + 1

    return pd.DataFrame(matrix).transpose()


def median_response_time(results):
    # Median, not average, so one slow call doesn't skew the number
    if len(results) == 0:
        return 0

    sorted_times = sorted(result["response_time_ms"] for result in results)
    return sorted_times[len(sorted_times) // 2]