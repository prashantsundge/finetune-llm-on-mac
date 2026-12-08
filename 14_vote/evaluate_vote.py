import argparse
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

OUT = Path("05_lora_finetune/results")

SYSTEM = (
    "You are a SQL expert. You are given a database schema and a question.\n"
    "Reply with only one SQL query. No explanation, no markdown."
)


def build_prompt(tokenizer, row):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"},
    ]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=False, enable_thinking=False)


def clean_sql(text):
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (match.group(1) if match else text).strip()


def run(context, sql):
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(context)
        return sorted(con.execute(sql).fetchall(), key=repr)
    except (sqlite3.Error, sqlite3.Warning):
        return None
    finally:
        con.close()


def vote(results):
    """Return (index of the winning attempt, how many attempts agreed with it)."""
    groups = {}  # a result -> the attempts that produced it
    for i, rows in enumerate(results):
        if rows is not None:
            groups.setdefault(repr(rows), []).append(i)
    if not groups:
        return 0, 0  # every attempt crashed: fall back to the first one
    winner = max(groups.values(), key=lambda attempts: (len(attempts), -attempts[0]))
    return winner[0], len(winner)


def status_of(rows, expected):
    if rows is None:
        return "invalid_sql"
    return "correct" if rows == expected else "wrong_result"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="03_dataset/data/valid_eval.jsonl")
    p.add_argument("--attempts", type=int, default=5)
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    mx.random.seed(42)
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)
    sampler = make_sampler(temp=args.temp)

    rows = [json.loads(line) for line in Path(args.data).open()]
    if args.limit:
        rows = rows[: args.limit]

    results = []
    by_agreement = defaultdict(lambda: [0, 0])  # agreement level -> [correct, total]
    start = time.time()

    for i, row in enumerate(rows, 1):
        prompt = build_prompt(tokenizer, row)
        # Attempt 1 is the usual careful answer; the rest add some randomness.
        attempts = [clean_sql(generate(model, tokenizer, prompt=prompt, max_tokens=300, verbose=False))]
        for _ in range(args.attempts - 1):
            attempts.append(clean_sql(generate(
                model, tokenizer, prompt=prompt, max_tokens=300, verbose=False, sampler=sampler)))

        outcomes = [run(row["context"], sql) for sql in attempts]
        expected = run(row["context"], row["sql"])
        pick, agreement = vote(outcomes)

        status = status_of(outcomes[pick], expected)
        single_status = status_of(outcomes[0], expected)
        by_agreement[agreement][1] += 1
        if status == "correct":
            by_agreement[agreement][0] += 1

        results.append({**row, "predicted": attempts[pick], "status": status,
                        "single_status": single_status, "agreement": agreement, "attempts": attempts})
        if i % 50 == 0:
            print(f"[{i}/{len(rows)}]")

    total = len(results)
    voted = sum(r["status"] == "correct" for r in results)
    single = sum(r["single_status"] == "correct" for r in results)
    summary = {
        "name": args.name,
        "model": args.model,
        "adapter": args.adapter_path,
        "questions": total,
        "attempts_per_question": args.attempts,
        "temperature": args.temp,
        "single_answer_accuracy": round(100 * single / total, 1),
        "voted_accuracy": round(100 * voted / total, 1),
        "fixed_by_voting": sum(r["single_status"] != "correct" and r["status"] == "correct" for r in results),
        "broken_by_voting": sum(r["single_status"] == "correct" and r["status"] != "correct" for r in results),
        "seconds": round(time.time() - start, 1),
        "accuracy_by_agreement": {
            str(k): {"questions": t, "correct": c, "accuracy": round(100 * c / t, 1)}
            for k, (c, t) in sorted(by_agreement.items(), reverse=True)
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.name}.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()