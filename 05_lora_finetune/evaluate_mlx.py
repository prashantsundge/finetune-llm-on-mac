import argparse
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from mlx_lm import generate, load

MODEL = "mlx-community/Qwen3.5-0.8B-bf16"
# DATA = Path("03_dataset/data/test_eval.jsonl")
OUT = Path("05_lora_finetune/results")

SYSTEM = (
    "You are a SQL expert. You are given a database schema and a question.\n"
    "Reply with only one SQL query. No explanation, no markdown."
)


# def ask(model, tokenizer, row):
#     messages = [
#         {"role": "system", "content": SYSTEM},
#         {"role": "user", "content": f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"},
#     ]
#     prompt = tokenizer.apply_chat_template(
#         messages, add_generation_prompt=True, return_dict=False, enable_thinking=False)
#     return generate(model, tokenizer, prompt=prompt, max_tokens=300, verbose=False)

def ask(model, tokenizer, row, think=False):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=False, enable_thinking=think)
    text = generate(model, tokenizer, prompt=prompt, max_tokens=2048 if think else 300, verbose=False)
    if think:
        if "</think>" not in text:
            return ""  # ran out of room while still thinking
        text = text.split("</think>")[-1]
    return text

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter-path", default=None, help="folder with the LoRA adapter; omit for the base model")
    p.add_argument("--name", required=True, help="label for the results file, e.g. mlx_base or mlx_lora")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--data", default="03_dataset/data/test_eval.jsonl", help="question file to score")
    p.add_argument("--model", default=MODEL, help="Hugging Face model id")
    p.add_argument("--think", action="store_true", help="let the model reason before answering")
    args = p.parse_args()

    # model, tokenizer = load(MODEL, adapter_path=args.adapter_path)
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)

    # rows = [json.loads(line) for line in DATA.open()]
    rows = [json.loads(line) for line in Path(args.data).open()]
    if args.limit:
        rows = rows[: args.limit]

    results = []
    by_complexity = defaultdict(lambda: [0, 0])
    start = time.time()

    for i, row in enumerate(rows, 1):
        predicted = clean_sql(ask(model, tokenizer, row))
        predicted = clean_sql(ask(model, tokenizer, row, args.think))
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
        if i % 50 == 0:
            print(f"[{i}/{len(rows)}]")

    total = len(results)
    correct = sum(r["status"] == "correct" for r in results)
    invalid = sum(r["status"] == "invalid_sql" for r in results)
    summary = {
        "name": args.name,
        # "model": MODEL,
        "model": args.model,
        "adapter": args.adapter_path,
        "questions": total,
        "correct": correct,
        "accuracy_percent": round(100 * correct / total, 1),
        "invalid_sql": invalid,
        "wrong_result": total - correct - invalid,
        "seconds": round(time.time() - start, 1),
        "by_complexity": {k: {"correct": c, "total": t} for k, (c, t) in by_complexity.items()},
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.name}.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
