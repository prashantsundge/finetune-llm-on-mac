import json
import random
import re
import shutil
from pathlib import Path

LIBRARY = Path("16_bigger_library/library.jsonl")
HELD_OUT = ["03_dataset/data/valid_eval.jsonl", "03_dataset/data/test_eval.jsonl"]
OUT = Path("17_more_data/data")
N_TRAIN = 10000
SEED = 42


def normalise(question):
    """Lowercase, drop punctuation, squeeze spaces: catches near-copies that differ only in those."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", question.lower()).split())


def main():
    held = set()
    for path in HELD_OUT:
        for line in open(path):
            held.add(normalise(json.loads(line)["question"]))

    kept, near_copies = [], 0
    for line in LIBRARY.open():
        question = json.loads(line)["messages"][1]["content"].split("\n\nQuestion: ")[-1]
        if normalise(question) in held:
            near_copies += 1
        else:
            kept.append(line)

    random.Random(SEED).shuffle(kept)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train.jsonl").write_text("".join(kept[:N_TRAIN]))
    shutil.copy("03_dataset/data/valid.jsonl", OUT / "valid.jsonl")

    print(f"library examples:            {len(kept) + near_copies:,}")
    print(f"removed as near-copies:      {near_copies}")
    print(f"written to {OUT}/train.jsonl: {min(N_TRAIN, len(kept)):,}")


if __name__ == "__main__":
    main()