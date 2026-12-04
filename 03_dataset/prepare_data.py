import json
import sqlite3
from pathlib import Path

from datasets import load_dataset

SEED = 42
# N_TRAIN, N_VALID, N_TEST = 2000, 200, 1000
N_TRAIN, N_VALID, N_TEST = 2000, 1000, 1000
OUT = Path("03_dataset/data")

SYSTEM = (
    "You are a SQL expert. You are given a database schema and a question.\n"
    "Reply with only one SQL query. No explanation, no markdown."
)


def runs_in_sqlite(context, sql):
    """True if the schema loads, the query runs, and it returns at least one row."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(context)
        return len(con.execute(sql).fetchall()) > 0
    except sqlite3.Error:
        return False
    finally:
        con.close()


def keep(row):
    is_select = row["sql"].strip().upper().startswith("SELECT")
    return is_select and runs_in_sqlite(row["sql_context"], row["sql"])


def pick(split, n):
    """Shuffle, then keep the first n rows that pass the quality filter."""
    picked = []
    for row in split.shuffle(seed=SEED):
        if keep(row):
            picked.append(row)
        if len(picked) == n:
            break
    return picked


def to_chat(row):
    user = f"Schema:\n{row['sql_context']}\n\nQuestion: {row['sql_prompt']}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": row["sql"]},
        ]
    }


def write_jsonl(path, records):
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    print(f"{path}: {len(records)} rows")

def to_eval(row):
    """Everything needed to execute and score one question."""
    return {"id": row["id"], "context": row["sql_context"], "question": row["sql_prompt"],
            "sql": row["sql"], "complexity": row["sql_complexity"]}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("gretelai/synthetic_text_to_sql")

    train_pool = pick(ds["train"], N_TRAIN + N_VALID)
    train, valid = train_pool[:N_TRAIN], train_pool[N_TRAIN:]
    test = pick(ds["test"], N_TEST)

    write_jsonl(OUT / "train.jsonl", [to_chat(r) for r in train])
    write_jsonl(OUT / "valid.jsonl", [to_chat(r) for r in valid])
    write_jsonl(OUT / "test.jsonl", [to_chat(r) for r in test])

    # Extra file for Step 04: everything needed to execute and score each test question
    # eval_rows = [
    #     {"id": r["id"], "context": r["sql_context"], "question": r["sql_prompt"],
    #      "sql": r["sql"], "complexity": r["sql_complexity"]}
    #     for r in test
    # ]

    write_jsonl(OUT / "test_eval.jsonl", [to_eval(r) for r in test])
    write_jsonl(OUT / "valid_eval.jsonl", [to_eval(r) for r in valid])

    print("\nExample training row:\n", json.dumps(to_chat(train[0]), indent=2))


if __name__ == "__main__":
    main()