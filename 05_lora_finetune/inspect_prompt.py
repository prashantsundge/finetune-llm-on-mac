import json

from mlx_lm import generate, load

MODEL = "mlx-community/Qwen3.5-0.8B-bf16"

model, tokenizer = load(MODEL)

with open("03_dataset/data/train.jsonl") as f:
    messages = json.loads(f.readline())["messages"]

question_only = messages[:-1]   # system + user, without the answer

print("\n===== 1. TRAINING TEXT: what the model studies =====")
print(tokenizer.apply_chat_template(messages, tokenize=False))

print("\n===== 2. TEST PROMPT, thinking ON (default) =====")
print(tokenizer.apply_chat_template(question_only, add_generation_prompt=True, tokenize=False))

print("\n===== 3. TEST PROMPT, thinking OFF =====")
print(tokenizer.apply_chat_template(
    question_only, add_generation_prompt=True, tokenize=False, enable_thinking=False))

token_ids = tokenizer.apply_chat_template(messages, return_dict=False)
print("\n===== 4. SIZE =====")
print("tokens in this training example:", len(token_ids))

print("\n===== 5. BASE MODEL ANSWER (no fine-tuning, thinking OFF) =====")
prompt = tokenizer.apply_chat_template(
    question_only, add_generation_prompt=True, return_dict=False, enable_thinking=False)
print(generate(model, tokenizer, prompt=prompt, max_tokens=200))

print("\n===== EXPECTED ANSWER =====")
print(messages[-1]["content"])