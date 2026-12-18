"""Precomputed example answers for the offline preview. Standard library only."""

import json
import os

from src.demo_app.pipeline import normalize_question


SAVED_EXAMPLES_PATH = os.path.join("app_data", "saved_examples.json")


# Loading the saved example answers from the JSON file
def load_saved_examples(path=SAVED_EXAMPLES_PATH):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)


# Finding the saved example that matches the question
def find_saved_example(saved, question):
    if saved is None:
        return None
    wanted = normalize_question(question)
    return next((e for e in saved["examples"] if normalize_question(e["question"]) == wanted), None)
