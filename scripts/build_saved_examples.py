"""
Records the precomputed answers shown by `python app.py --saved-only`.

Runs every example question through the default live pipeline in both answer modes
(with the no-RAG comparison) and writes app_data/saved_examples.json.

    python scripts/build_saved_examples.py [--cpu]
"""

import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Re-running the example questions and saving the answers for offline mode
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    if parser.parse_args().cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    from src.demo_app.pipeline import DEFAULTS, EXAMPLES, MODE_EXPLAIN, MODE_LABEL, LivePipeline
    from src.demo_app.saved import SAVED_EXAMPLES_PATH

    pipeline = LivePipeline()
    pipeline.load()

    examples = []
    for example in EXAMPLES:
        results = {mode: pipeline.run(example["question"], mode=mode, compare_no_rag=True)
                   for mode in [MODE_LABEL, MODE_EXPLAIN]}
        reference = results[MODE_LABEL]["reference"]
        if (reference or {}).get("pubid") != example["pubid"]:
            raise ValueError("Example does not match its PubMedQA question: " + example["question"])
        print(example["question"], "|", results[MODE_LABEL]["answer"]["label"],
              "| gold:", reference["gold_answer"] if reference else "n/a")
        print("   ", results[MODE_EXPLAIN]["answer"]["text"])
        examples.append({"pubid": example["pubid"], "question": example["question"], "results": results})

    saved = {"generated_at": datetime.date.today().isoformat(), "settings": DEFAULTS, "examples": examples}
    os.makedirs(os.path.dirname(SAVED_EXAMPLES_PATH), exist_ok=True)
    with open(SAVED_EXAMPLES_PATH, "w", encoding="utf-8") as file:
        json.dump(saved, file, indent=2, ensure_ascii=False)
    print("Wrote", len(examples), "examples to", SAVED_EXAMPLES_PATH)


if __name__ == "__main__":
    main()
