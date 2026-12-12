import json
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, "03_dataset")
from prepare_data import keep, to_chat

OUT = Path("16_bigger_library/library.jsonl")
HELD_OUT = ["03_dataset/data/valid_eval.jsonl", "03_dataset/data/test_eval.jsonl"]


def main():
    # Questions we are tested on must never appear among the examples.
    held_ids, held_questions = set(), set()
    for path in HELD_OUT:
        for line in open(path):
            row = json.loads(line)
            held_ids.add(row["id"])
            held_questions.add(row["question"].strip().lower())

    dataset = load_dataset("gretelai/synthetic_text_to_sql")["train"]
    kept = removed_held_out = removed_unusable = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)

    with OUT.open("w") as f:
        for i, row in enumerate(dataset, 1):
            if row["id"] in held_ids or row["sql_prompt"].strip().lower() in held_questions:
                removed_held_out += 1
            elif not keep(row):
                removed_unusable += 1
            else:
                f.write(json.dumps(to_chat(row)) + "\n")
                kept += 1
            if i % 10000 == 0:
                print(f"checked {i:,} | kept {kept:,}")

    print(f"\nkept {kept:,} examples in {OUT}")
    print(f"removed {removed_held_out:,} validation/test questions")
    print(f"removed {removed_unusable:,} that are not SELECT queries or do not run in SQLite")


if __name__ == "__main__":
    main()