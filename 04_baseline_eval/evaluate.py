import argparse
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import ollama

DATA = Path("03_dataset/data/test_eval.jsonl")
OUT = Path("04_baseline_eval/results")

SYSTEM = (
    "You are a SQL expert. You are given a database schema and a question.\n"
    "Reply with only one SQL query. No explanation, no markdown."
)


def ask(model, row):
    """Send one test question to the model and return its raw answer."""
    user = f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        think=False,
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 300},
    )
    return response["message"]["content"]


def clean_sql(text):
    """If the model wrapped its answer in a markdown code block, take what's inside."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (match.group(1) if match else text).strip()


def run(context, sql):
    """Execute sql on a fresh in-memory database. Returns sorted rows, or None on error."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(context)
        return sorted(con.execute(sql).fetchall(), key=repr)
    except (sqlite3.Error, sqlite3.Warning):
        return None
    finally:
        con.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3.5:0.8b")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions; 0 = all")
    args = p.parse_args()

    rows = [json.loads(line) for line in DATA.open()]
    if args.limit:
        rows = rows[: args.limit]

    results = []
    by_complexity = defaultdict(lambda: [0, 0])  # complexity -> [correct, total]
    start = time.time()

    for i, row in enumerate(rows, 1):
        predicted = clean_sql(ask(args.model, row))
        expected_rows = run(row["context"], row["sql"])
        predicted_rows = run(row["context"], predicted)

        if predicted_rows is None:
            status = "invalid_sql"
        elif predicted_rows == expected_rows:
            status = "correct"
        else:
            status = "wrong_result"

        by_complexity[row["complexity"]][1] += 1
        if status == "correct":
            by_complexity[row["complexity"]][0] += 1

        results.append({**row, "predicted": predicted, "status": status})
        print(f"[{i}/{len(rows)}] {status}")

    total = len(results)
    correct = sum(r["status"] == "correct" for r in results)
    invalid = sum(r["status"] == "invalid_sql" for r in results)
    summary = {
        "model": args.model,
        "questions": total,
        "correct": correct,
        "accuracy_percent": round(100 * correct / total, 1),
        "invalid_sql": invalid,
        "wrong_result": total - correct - invalid,
        "seconds": round(time.time() - start, 1),
        "by_complexity": {k: {"correct": c, "total": t} for k, (c, t) in by_complexity.items()},
    }

    OUT.mkdir(parents=True, exist_ok=True)
    name = args.model.replace(":", "_").replace("/", "_")
    (OUT / f"{name}.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))

    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()