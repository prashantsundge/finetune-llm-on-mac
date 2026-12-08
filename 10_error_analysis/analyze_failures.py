import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path


def run(context, sql):
    """Return (rows, error). rows is None when the query fails."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(context)
        return con.execute(sql).fetchall(), ""
    except (sqlite3.Error, sqlite3.Warning) as e:
        return None, str(e)
    finally:
        con.close()


def columns(rows):
    """Each column as a sorted tuple of its values, so columns can be compared on their own."""
    if not rows:
        return []
    return [tuple(sorted(str(row[i]) for row in rows)) for i in range(len(rows[0]))]


def rounded(rows):
    return sorted(
        [tuple(round(v, 2) if isinstance(v, float) else v for v in row) for row in rows], key=repr
    )


def categorize(gold, pred, error):
    if pred is None:
        return "1_invalid_sql: " + error.split(":")[0]
    if len(pred) == 0:
        return "2_returns_nothing"
    gold_cols, pred_cols = columns(gold), columns(pred)
    if len(gold) == len(pred):
        if rounded(gold) == rounded(pred):
            return "3_same_answer_rounding_only"
        if sorted(gold_cols) == sorted(pred_cols):
            return "4_same_data_columns_in_other_order"
        if all(c in pred_cols for c in gold_cols):
            return "5_right_data_plus_extra_columns"
        if all(c in gold_cols for c in pred_cols):
            return "6_right_data_but_missing_columns"
        return "7_same_row_count_different_values"
    return "8_different_number_of_rows"


def short(rows, n=3):
    return "" if rows is None else json.dumps(rows[:n], default=str)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="a results .json file from an evaluation run")
    p.add_argument("--out", default="10_error_analysis/failures.csv")
    args = p.parse_args()

    results = json.load(open(args.results))["results"]
    failures = [r for r in results if r["status"] != "correct"]
    counts = Counter()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "complexity", "auto_category", "question", "reference_sql", "model_sql",
                    "reference_result", "model_result", "my_verdict", "my_note"])
        for r in failures:
            gold, _ = run(r["context"], r["sql"])
            pred, error = run(r["context"], r["predicted"])
            category = categorize(gold, pred, error)
            counts[category] += 1
            w.writerow([r["id"], r["complexity"], category, r["question"], r["sql"], r["predicted"],
                        short(gold), short(pred) or error, "", ""])

    print(f"{len(failures)} failures out of {len(results)} questions\n")
    for category, n in sorted(counts.items()):
        print(f"{n:4}  {category}")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()