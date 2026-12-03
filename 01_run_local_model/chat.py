import ollama

MODEL = "qwen3.5:0.8b"

stream = ollama.chat(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are a SQL expert. Reply with only the SQL query."},
        {"role": "user", "content": "Find the top 5 customers by total order amount."},
    ],
    think=False,
    stream=True,
    options={"temperature": 0, "num_ctx": 4096, "num_predict": 300},
)

for chunk in stream:
    print(chunk["message"]["content"], end="", flush=True)

print()
print("tokens in:", chunk["prompt_eval_count"], "| tokens out:", chunk["eval_count"])