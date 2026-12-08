import argparse
import sqlite3
from pathlib import Path

from mlx_lm import generate, load

SYSTEM = (
    "You are a SQL expert. You are given a database schema and a question.\n"
    "Reply with only one SQL query. No explanation, no markdown."
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3.5-4B-8bit")
    p.add_argument("--adapter-path", default="07_bigger_model/final_adapter_big")
    p.add_argument("--schema", default="08_use_your_model/demo_shop.sql")
    args = p.parse_args()

    schema = Path(args.schema).read_text()
    print("Loading the model...")
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)
    print("Ready. Ask a question about the database. Press Enter on an empty line to quit.")

    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            break

        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=False, enable_thinking=False)
        sql = generate(model, tokenizer, prompt=prompt, max_tokens=300, verbose=False).strip()
        print(f"\nSQL:\n  {sql}")

        con = sqlite3.connect(":memory:")
        try:
            con.executescript(schema)
            cursor = con.execute(sql)
            if cursor.description:
                print("\nResult:")
                print("  " + " | ".join(col[0] for col in cursor.description))
                for row in cursor.fetchmany(10):
                    print("  " + " | ".join(str(v) for v in row))
        except sqlite3.Error as e:
            print(f"\nThe query failed: {e}")
        finally:
            con.close()


if __name__ == "__main__":
    main()