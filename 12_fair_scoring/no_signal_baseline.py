import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rescore import fair_match, run

DATA = Path("03_dataset/data/valid_eval.jsonl")

# Answers that never read the question. {t} is the first table in the schema.
BASELINES = {
    "SELECT COUNT(*) FROM <first table>": "SELECT COUNT(*) FROM {t};",
    "SELECT * FROM <first table>": "SELECT * FROM {t};",
}


def first_table(context):
    match = re.search(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+)", context, re.I)
    return match.group(1) if match else None


rows = [json.loads(line) for line in DATA.open()]
print(f"{'no-signal answer':40} {'strict':>8} {'fair':>8}")
for name, template in BASELINES.items():
    strict = fair = 0
    for r in rows:
        table = first_table(r["context"])
        gold = run(r["context"], r["sql"])
        if not table or gold is None:
            continue
        pred = run(r["context"], template.format(t=table))
        if pred is None:
            continue
        if sorted(gold, key=repr) == sorted(pred, key=repr):
            strict += 1
            fair += 1
        elif fair_match(gold, pred):
            fair += 1
    print(f"{name:40} {100 * strict / len(rows):7.1f}% {100 * fair / len(rows):7.1f}%")