[← Previous: Step 00: System baseline](../00_system_baseline/STEP_00_SYSTEM_BASELINE.md) | [Home](../README.md) | [Next: Step 02: Modelfile →](../02_modelfile/STEP_02_MODELFILE.md)

# Step 01: Run a local model and talk to it from Python

> **Reading order:** document 4 of 17. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** get a small language model running on your own Mac, chat with it in the terminal, then call it from a Python script. No cloud, no API key, no cost.

**Machine used here:** MacBook Pro, M5 Max, 36 GB unified memory.
**Model:** `qwen3.5:0.8b` (0.8 billion parameters, Apache 2.0 licence).

---

## 1. The idea in one picture

```
Your terminal / Python script  --->  Ollama server (localhost:11434)  --->  Model in memory (GPU)
        (the client)                     (always-on local service)
```

Ollama is a small server that runs on your machine. It downloads models, loads them into memory, and answers requests. The `ollama` command and the Python library are both just clients that talk to that server over HTTP.

## 2. Install and download

```bash
brew install ollama          # or install the app from ollama.com
ollama --version
ollama pull qwen3.5:0.8b     # downloads about 1.2 GB
```

## 3. Commands you will use all the time

| Command | What it does |
|---|---|
| `ollama pull <model>` | Download a model to disk |
| `ollama run <model>` | Chat in the terminal (`/bye` to exit) |
| `ollama list` | Models on disk and their size |
| `ollama ps` | Models loaded in memory right now |
| `ollama show <model>` | Model details: parameters, context length, template |
| `ollama rm <model>` | Delete a model from disk |

### Real output from this machine

```
$ ollama list
NAME            ID              SIZE      MODIFIED
qwen3.5:0.8b    d9c89605f39a    1.2 GB    59 minutes ago
qwen2.5:14b     7cdf5a0187d5    9.0 GB    4 weeks ago

$ ollama ps
NAME            ID              SIZE      PROCESSOR    CONTEXT    RUNNER    UNTIL
qwen3.5:0.8b    d9c89605f39a    4.3 GB    100% GPU     4096       mlx       4 minutes from now
```

How to read `ollama ps`:

| Column | Meaning |
|---|---|
| `SIZE 4.3 GB` | Memory used while loaded. Bigger than the 1.2 GB on disk because a loaded model also needs working memory (for example the context cache). |
| `PROCESSOR 100% GPU` | The whole model runs on the Apple GPU. If you ever see a CPU share here, the model did not fit and will be slow. |
| `CONTEXT 4096` | How many tokens the model can see at once in this session. |
| `RUNNER mlx` | The engine underneath. On Apple Silicon, Ollama uses Apple's MLX framework. The same framework is what we fine-tune with later. |
| `UNTIL` | Ollama unloads an idle model after a few minutes to free memory. |

## 4. The Python script

File: [`chat.py`](chat.py)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ollama
python 01_run_local_model/chat.py
```

```python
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
```

### Every part explained

| Code | What it means |
|---|---|
| `ollama.chat(...)` | Sends one HTTP request to the local server's `/api/chat` endpoint. |
| `messages` | The conversation, as a list. Each item has a `role` and `content`. |
| `role: system` | Standing instructions: who the model is and how to answer. |
| `role: user` | The question. The model's reply comes back with `role: assistant`. |
| `think=False` | Skip the hidden "reasoning" phase (see the lesson below). |
| `stream=True` | Return the answer piece by piece instead of all at the end. |
| `temperature: 0` | Always pick the most likely next token, so the same prompt gives the same answer. Essential for fair before/after comparisons. |
| `num_ctx: 4096` | Context window size in tokens. |
| `num_predict: 300` | Hard limit on output tokens. A safety net against endless output. |
| `prompt_eval_count` | Tokens the model read (the prompt). |
| `eval_count` | Tokens the model generated. |

> **Why the `messages` format matters:** fine-tuning data in later steps uses this exact system/user/assistant structure. Learn it here once.

### Real output

```sql
SELECT
    c.customer_id,
    c.customer_name,
    SUM(o.order_amount) AS total_order_amount
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
GROUP BY c.customer_id, c.customer_name
ORDER BY total_order_amount DESC
LIMIT 5;
```

```
tokens in: 39 | tokens out: 243
```

This is our first "before fine-tuning" sample. The SQL is correct, but notice the model had to guess the table and column names because we gave it no schema. Giving the schema, and measuring accuracy properly, comes in later steps.

## 5. Key concepts

- **Token:** the unit a model reads and writes. Roughly a word piece. Speed, cost and limits are all counted in tokens.
- **Parameters (0.8B):** the numbers inside the model that were learned in training. More parameters usually means smarter but slower and heavier.
- **Context window:** the maximum number of tokens the model can consider at once (prompt plus answer).
- **Quantization:** storing each parameter with fewer bits to shrink the model and speed it up, at a small quality cost. It is why a 0.8B-parameter model fits in 1.2 GB.
- **Unified memory:** on Apple Silicon the CPU and GPU share the same RAM. There is no separate VRAM, so "36 GB RAM" is also the GPU's memory budget.
- **Thinking model:** a model trained to write out reasoning before its final answer.

## 6. Lessons learned (append-only log)

### 2026-12-03: "The terminal is stuck" was really a thinking loop

**Symptom:** `python chat.py` printed nothing and looked frozen.

**Cause:** Qwen3.5 is a thinking model. The first version of the script waited for the complete response before printing, and the model was busy producing a very long hidden reasoning block. Proof from the terminal: the two-word prompt `say hi` produced about 185 lines of thinking, rewriting the same greeting dozens of times, before a one-line answer.

**Fix:** three changes in `chat.py`:

1. `think=False` to switch the reasoning phase off.
2. `stream=True` to see tokens as they arrive, so slow and stuck look different.
3. `num_predict` to cap the output.

**Takeaway:** very small thinking models can loop. For narrow tasks such as SQL generation, turn thinking off. Always stream while developing.

### 2026-12-03: Open question on the token count

The script reported 243 output tokens, but the visible SQL looks like fewer than 100. To be investigated in the next step: whether some reasoning tokens are still generated and counted even with `think=False`.

---

[← Previous: Step 00: System baseline](../00_system_baseline/STEP_00_SYSTEM_BASELINE.md) | [Home](../README.md) | [Next: Step 02: Modelfile →](../02_modelfile/STEP_02_MODELFILE.md)
