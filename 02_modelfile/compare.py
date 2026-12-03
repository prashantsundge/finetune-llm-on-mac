import ollama

SCHEMA = "customers(customer_id, name, city)\norders(order_id, customer_id, amount, order_date)"
QUESTION = "Find the top 5 customers by total order amount."
PROMPT = f"Schema:\n{SCHEMA}\n\nQuestion: {QUESTION}"


def ask(model):
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        think=False,
        options={"temperature": 0, "num_predict": 300},
    )
    thinking = response["message"].get("thinking") or ""
    return response["message"]["content"], response["eval_count"], len(thinking)


for model in ["qwen3.5:0.8b", "sql-assistant"]:
    answer, tokens, thinking_chars = ask(model)
    print(f"\n===== {model} | tokens out: {tokens} | hidden thinking chars: {thinking_chars} =====")
    print(answer)