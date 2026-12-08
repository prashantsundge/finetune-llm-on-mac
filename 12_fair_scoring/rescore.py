import json
import sqlite3
import sys
from pathlib import Path


def run(context, sql):
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(context)
        return con.execute(sql).fetchall()
    except (sqlite3.Error, sqlite3.Warning):
        return None
    finally:
        con.close()


def norm(value):
    """Treat 2.50001 and 2.5 as the same number."""
    return round(value, 2) if isinstance(value, float) else value


def as_set(rows):
    return sorted([tuple(norm(v) for v in row) for row in rows], key=repr)


def fair_match(gold, pred):
    """True if pred contains every column of gold, with the rows lined up the same way."""
    if gold is None or pred is None or len(gold) != len(pred) or not gold:
        return False
    if as_set(gold) == as_set(pred):
        return True
    if len(pred[0]) < len(gold[0]):
        return False

    def column(rows, i):
        return sorted((norm(row[i]) for row in rows), key=repr)

    # For each reference column, find a model column holding the same values.
    chosen = []
    for i in range(len(gold[0])):
        match = next((j for j in range(len(pred[0]))
                      if j not in chosen and column(pred, j) == column(gold, i)), None)
        if match is None:
            return False
        chosen.append(match)

    # Keep only those columns of the model's answer, then compare whole rows.
    trimmed = [tuple(row[j] for j in chosen) for row in pred]
    return as_set(trimmed) == as_set(gold)


def main():
    print(f"{'run':32} {'strict':>8} {'fair':>8} {'gap':>6}")
    for path in sys.argv[1:]:
        results = json.load(open(path))["results"]
        strict = sum(r["status"] == "correct" for r in results)
        fair = 0
        for r in results:
            if r["status"] == "correct":
                fair += 1
            elif r["status"] == "wrong_result":
                if fair_match(run(r["context"], r["sql"]), run(r["context"], r["predicted"])):
                    fair += 1
        n = len(results)
        print(f"{Path(path).stem:32} {100 * strict / n:7.1f}% {100 * fair / n:7.1f}% {100 * (fair - strict) / n:+5.1f}")


if __name__ == "__main__":
    main()