import argparse
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
import sys

from mlx_lm import generate, load

OUT = Path("05_lora_finetune/results")

SYSTEM = (
    "You are a SQL expert. You are given a database schema and a question.\n"
    "Reply with only one SQL query. No explanation, no markdown."
)


def words(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


class Retriever:
    """Finds the solved questions most similar to a new question (TF-IDF cosine similarity)."""

    def __init__(self, examples):
        self.examples = examples
        counts = [Counter(words(e["question"])) for e in examples]
        seen_in = Counter(w for c in counts for w in c)
        # Rare words get a high weight, common words a low one.
        self.idf = {w: math.log(len(examples) / n) for w, n in seen_in.items()}
        self.vectors = [self._weigh(c) for c in counts]

    def _weigh(self, counts):
        vec = {w: n * self.idf.get(w, 0.0) for w, n in counts.items()}
        length = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / length for w, v in vec.items()}

    def top(self, question, k):
        """Return the k best matches as (similarity score, example) pairs, best first."""
        q = self._weigh(Counter(words(question)))
        scored = [(sum(q[w] * vec.get(w, 0.0) for w in q), i) for i, vec in enumerate(self.vectors)]
        return [(score, self.examples[i]) for score, i in sorted(scored, reverse=True)[:k]]


def load_training_examples(path):
    examples = []
    for line in Path(path).open():
        messages = json.loads(line)["messages"]
        user, sql = messages[1]["content"], messages[2]["content"]
        examples.append({"question": user.split("\n\nQuestion: ")[-1], "user": user, "sql": sql})
    return examples


def build_prompt(tokenizer, row, shots):
    messages = [{"role": "system", "content": SYSTEM}]
    for shot in shots:  # each worked example is a past question and its answer
        messages.append({"role": "user", "content": shot["user"]})
        messages.append({"role": "assistant", "content": shot["sql"]})
    messages.append({"role": "user", "content": f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"})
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="03_dataset/data/valid_eval.jsonl")
    p.add_argument("--library", default="03_dataset/data/train.jsonl", help="file of solved examples to search")
    p.add_argument("--shots", type=int, default=3, help="how many worked examples to show")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--retriever", default="tfidf", choices=["tfidf", "embed"], help="how to search the library")
    args = p.parse_args()

    print(f"Loading examples from {args.library} ...")
    # retriever = Retriever(load_training_examples(args.library))
    examples = load_training_examples(args.library)
    if args.retriever == "embed":
        sys.path.insert(0, "19_embedding_search")
        from embed_retriever import EmbeddingRetriever
        retriever = EmbeddingRetriever(examples, "19_embedding_search/library_embeddings.npy")
    else:
        retriever = Retriever(examples)
    print(f"{len(retriever.examples):,} examples in the library")
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)

    rows = [json.loads(line) for line in Path(args.data).open()]
    if args.limit:
        rows = rows[: args.limit]

    results = []
    by_complexity = defaultdict(lambda: [0, 0])
    start = time.time()

    for i, row in enumerate(rows, 1):
        found = retriever.top(row["question"], args.shots)
        shots = [example for _, example in found]
        prompt = build_prompt(tokenizer, row, shots)
        predicted = clean_sql(generate(model, tokenizer, prompt=prompt, max_tokens=300, verbose=False))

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
        results.append({
            **row,
            "predicted": predicted,
            "status": status,
            "shots": [s["question"] for s in shots],
            "best_similarity": round(found[0][0], 3) if found else 0.0,
        })
        if i % 50 == 0:
            print(f"[{i}/{len(rows)}]")

    total = len(results)
    correct = sum(r["status"] == "correct" for r in results)
    invalid = sum(r["status"] == "invalid_sql" for r in results)
    summary = {
        "name": args.name,
        "model": args.model,
        "adapter": args.adapter_path,
        "library": args.library,
        "library_size": len(retriever.examples),
        "retriever": args.retriever,
        "shots": args.shots,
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