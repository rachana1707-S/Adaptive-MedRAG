"""
Unit tests for src/evaluation/answer_metrics.py.

Run from the repo root:
    python -m unittest discover tests
"""

import unittest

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
class TestExtractLabel(unittest.TestCase):

    # Checking that capitalised answers like Yes and No. are read correctly
    def test_reads_capitalised_answers(self):
        self.assertEqual(extract_label("Yes"), "yes")
        self.assertEqual(extract_label("No."), "no")
        self.assertEqual(extract_label("Maybe"), "maybe")

    # Checking that bold text and punctuation around the label are ignored
    def test_ignores_punctuation_and_markdown(self):
        self.assertEqual(extract_label("**No**"), "no")
        self.assertEqual(extract_label("Answer: yes!"), "yes")

    def test_does_not_mistake_similar_words_for_no(self):
        # "not" and "know" contain "no" but are not the answer
        self.assertEqual(extract_label("I do not know"), "unknown")

    # Checking that only the first label in the reply is used
    def test_takes_the_first_label_in_the_text(self):
        self.assertEqual(extract_label("Yes, not maybe"), "yes")

    # Checking that an empty reply counts as unknown
    def test_empty_answer_is_unknown(self):
        self.assertEqual(extract_label(""), "unknown")


# Tests for accuracy and the always-yes baseline
class TestAccuracy(unittest.TestCase):

    # Checking accuracy is correct predictions divided by total
    def test_counts_correct_predictions(self):
        results = [
            make_result("yes", "yes"),
            make_result("no", "yes"),
            make_result("maybe", "maybe"),
            make_result("no", "no"),
        ]
        self.assertEqual(calculate_accuracy(results), 0.75)

    # Checking the always-yes baseline counts only the yes answers
    def test_always_yes_baseline(self):
        results = [
            make_result("yes", "no"),
            make_result("yes", "no"),
            make_result("no", "no"),
            make_result("maybe", "no"),
        ]
        self.assertEqual(calculate_always_yes_accuracy(results), 0.5)

    # Checking that accuracy on no results is 0 instead of an error
    def test_empty_results_give_zero(self):
        self.assertEqual(calculate_accuracy([]), 0.0)

# Tests for precision, recall, F1 and macro F1
class TestLabelMetrics(unittest.TestCase):

    def setUp(self):
        # gold "no" twice: one caught, one missed as "yes"; "no" predicted once wrongly for a "yes"
        self.results = [
            make_result("no", "no"),
            make_result("no", "yes"),
            make_result("yes", "no"),
            make_result("yes", "yes"),
        ]

    # Checking precision, recall and F1 for the no label
    def test_precision_recall_f1_for_one_label(self):
        metrics = calculate_label_metrics(self.results, "no")
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)

    def test_label_never_predicted_scores_zero(self):
        # nothing predicted "maybe", so this must not divide by zero
        metrics = calculate_label_metrics(self.results, "maybe")
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1"], 0.0)

    # Checking macro F1 is the average F1 of yes, no and maybe
    def test_macro_f1_is_the_average_of_the_three_labels(self):
        all_metrics, macro_f1 = calculate_all_metrics(self.results)
        expected = (all_metrics["yes"]["f1"] + all_metrics["no"]["f1"] + all_metrics["maybe"]["f1"]) / 3
        self.assertAlmostEqual(macro_f1, expected)
        self.assertAlmostEqual(macro_f1, 1 / 3)

# Tests for the confusion matrix and median response time
class TestConfusionMatrixAndTime(unittest.TestCase):
    
    # Checking each gold and predicted pair is counted in the right cell
    def test_confusion_matrix_counts(self):
        results = [
            make_result("no", "yes"),
            make_result("no", "yes"),
            make_result("maybe", "unknown"),
        ]
        matrix = build_confusion_matrix(results)

        # rows are gold answers, columns are predictions
        self.assertEqual(matrix.loc["no", "yes"], 2)
        self.assertEqual(matrix.loc["maybe", "unknown"], 1)
        self.assertEqual(matrix.loc["yes", "yes"], 0)

    # Checking the median is not pulled up by one slow answer
    def test_median_ignores_one_slow_call(self):
        results = [
            make_result("yes", "yes", 70),
            make_result("yes", "yes", 80),
            make_result("yes", "yes", 600),
        ]
        self.assertEqual(median_response_time(results), 80)


if __name__ == "__main__":
    unittest.main()