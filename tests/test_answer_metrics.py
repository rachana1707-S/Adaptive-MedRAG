"""
Unit tests for src/evaluation/answer_metrics.py.

Run from the repo root:
    python -m pytest tests
"""

import pytest

from src.evaluation.answer_metrics import (
    build_confusion_matrix,
    calculate_accuracy,
    calculate_all_metrics,
    calculate_always_yes_accuracy,
    calculate_label_metrics,
    extract_label,
    median_response_time,
)


def make_result(gold_answer, prediction, response_time_ms=100):
    # Building a result in the same shape the pipeline saves
    return {
        "gold_answer": gold_answer,
        "prediction": prediction,
        "response_time_ms": response_time_ms,
    }


# Tests for reading yes, no or maybe out of the model's reply

# Checking that capitalised answers like Yes and No. are read correctly
def test_reads_capitalised_answers():
    assert extract_label("Yes") == "yes"
    assert extract_label("No.") == "no"
    assert extract_label("Maybe") == "maybe"


# Checking that bold text and punctuation around the label are ignored
def test_ignores_punctuation_and_markdown():
    assert extract_label("**No**") == "no"
    assert extract_label("Answer: yes!") == "yes"


def test_does_not_mistake_similar_words_for_no():
    # "not" and "know" contain "no" but are not the answer
    assert extract_label("I do not know") == "unknown"


# Checking that only the first label in the reply is used
def test_takes_the_first_label_in_the_text():
    assert extract_label("Yes, not maybe") == "yes"


# Checking that an empty reply counts as unknown
def test_empty_answer_is_unknown():
    assert extract_label("") == "unknown"


# Tests for accuracy and the always-yes baseline

# Checking accuracy is correct predictions divided by total
def test_counts_correct_predictions():
    results = [
        make_result("yes", "yes"),
        make_result("no", "yes"),
        make_result("maybe", "maybe"),
        make_result("no", "no"),
    ]
    assert calculate_accuracy(results) == 0.75


# Checking the always-yes baseline counts only the yes answers
def test_always_yes_baseline():
    results = [
        make_result("yes", "no"),
        make_result("yes", "no"),
        make_result("no", "no"),
        make_result("maybe", "no"),
    ]
    assert calculate_always_yes_accuracy(results) == 0.5


# Checking that accuracy on no results is 0 instead of an error
def test_empty_results_give_zero():
    assert calculate_accuracy([]) == 0.0


# Tests for precision, recall, F1 and macro F1

@pytest.fixture
def label_results():
    # gold "no" twice: one caught, one missed as "yes"; "no" predicted once wrongly for a "yes"
    return [
        make_result("no", "no"),
        make_result("no", "yes"),
        make_result("yes", "no"),
        make_result("yes", "yes"),
    ]


# Checking precision, recall and F1 for the no label
def test_precision_recall_f1_for_one_label(label_results):
    metrics = calculate_label_metrics(label_results, "no")
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5


def test_label_never_predicted_scores_zero(label_results):
    # nothing predicted "maybe", so this must not divide by zero
    metrics = calculate_label_metrics(label_results, "maybe")
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


# Checking macro F1 is the average F1 of yes, no and maybe
def test_macro_f1_is_the_average_of_the_three_labels(label_results):
    all_metrics, macro_f1 = calculate_all_metrics(label_results)
    expected = (all_metrics["yes"]["f1"] + all_metrics["no"]["f1"] + all_metrics["maybe"]["f1"]) / 3
    assert macro_f1 == pytest.approx(expected, abs=1e-7)
    assert macro_f1 == pytest.approx(1 / 3, abs=1e-7)


# Tests for the confusion matrix and median response time

# Checking each gold and predicted pair is counted in the right cell
def test_confusion_matrix_counts():
    results = [
        make_result("no", "yes"),
        make_result("no", "yes"),
        make_result("maybe", "unknown"),
    ]
    matrix = build_confusion_matrix(results)

    # rows are gold answers, columns are predictions
    assert matrix.loc["no", "yes"] == 2
    assert matrix.loc["maybe", "unknown"] == 1
    assert matrix.loc["yes", "yes"] == 0


# Checking the median is not pulled up by one slow answer
def test_median_ignores_one_slow_call():
    results = [
        make_result("yes", "yes", 70),
        make_result("yes", "yes", 80),
        make_result("yes", "yes", 600),
    ]
    assert median_response_time(results) == 80
