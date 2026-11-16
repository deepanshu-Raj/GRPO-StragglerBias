import json
import re
import sys
from decimal import Decimal
from pathlib import Path

from datasets import load_from_disk

from grpo_straggler_bias.rewards import extract_answer

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
BOXED = re.compile(rf"\\boxed\s*\{{\s*({NUMBER})\s*\}}")


def main():
    records = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    dataset = load_from_disk("data/gsm8k_main")["train"]

    strict_correct = 0
    boxed_candidates = 0
    recovered_correct = 0

    for record in records:
        target = extract_answer(dataset[record["dataset_idx"]]["answer"])
        strict_correct += int(record["reward"] == 1)

        if record["reward"] == 1 or record["truncated"]:
            continue

        text = record["completion"]
        matches = list(BOXED.finditer(text))

        if not matches:
            continue

        last = matches[-1]

        # Require the boxed answer to be near the end.
        if len(text[last.end() :].strip()) > 120:
            continue

        boxed_candidates += 1
        prediction = Decimal(last.group(1).replace(",", ""))

        if prediction == target:
            recovered_correct += 1
            print(
                "MISSED CORRECT:",
                f"prompt={record['prompt_idx']}",
                f"completion={record['completion_idx']}",
                f"answer={prediction}",
            )

    print(f"\nTotal completions: {len(records)}")
    print(f"Strict correct: {strict_correct}")
    print(f"Boxed candidates for review: {boxed_candidates}")
    print(f"Missed correct boxed answers: {recovered_correct}")
    print(
        "Provisional combined correct:",
        strict_correct + recovered_correct,
    )


if __name__ == "__main__":
    main()
