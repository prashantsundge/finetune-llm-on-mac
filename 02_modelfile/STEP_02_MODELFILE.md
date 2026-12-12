[← Previous: Step 01: Run a local model](../01_run_local_model/STEP_01_RUN_LOCAL_MODEL.md) | [Home](../README.md) | [Next: Step 03: Prepare the dataset →](../03_dataset/STEP_03_PREPARE_DATASET.md)

# Step 02: Build your own model with a Modelfile

> **Reading order:** document 5 of 18. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** package a base model with your own system prompt and settings under a new name, then measure what that changes. No training happens in this step.

**Why it matters:** this is the strongest result you can get *without* fine-tuning. Fine-tuning in later steps has to beat this, not the raw base model.

---

## 1. What a Modelfile is

A Modelfile is a recipe, like a Dockerfile for models. It says "start from this model, add these instructions and defaults, call the result X".

- The file is named exactly `Modelfile`. It has **no extension** (not `.py`, not `.txt`). It is plain text.
- The model's weights are **not changed**. Only configuration is added on top.

File: [`Modelfile`](Modelfile)

```
FROM qwen3.5:0.8b

SYSTEM """You are a SQL expert. You are given a database schema and a question.
Reply with only one SQL query. No explanation, no markdown."""

PARAMETER temperature 0
PARAMETER num_ctx 4096
PARAMETER num_predict 300
```

| Instruction | What it does |
|---|---|
| `FROM` | The base model to build on |
| `SYSTEM` | A system prompt baked in, so every caller gets it automatically |
| `PARAMETER` | Default generation settings (temperature, context size, output limit) |
| `TEMPLATE` | How chat messages become the raw text the model sees. Inherited from the base model; leave it alone. |
| `ADAPTER` | Attaches fine-tuned LoRA weights. Used in Step 07. |

## 2. Build and inspect

```bash
ollama create sql-assistant -f 02_modelfile/Modelfile
ollama list
ollama show sql-assistant --modelfile
ollama run sql-assistant --think=false "Schema: orders(id, customer_id, amount). Question: total amount per customer."
```

**Layers:** `ollama list` shows a size for `sql-assistant`, but disk usage barely moves. Ollama stores models as shared layers, so the new model points at the same weight file as the base and adds only a few kilobytes of settings.

## 3. Compare base vs custom

File: [`compare.py`](compare.py)

The script sends the **same prompt** (a schema plus a question) to both models. The only difference between them is the Modelfile, so any difference in output is caused by the Modelfile alone.

> **Rule for every experiment in this repo:** change one thing at a time.

```bash
python 02_modelfile/compare.py
```

### Real result

Prompt:

```
Schema:
customers(customer_id, name, city)
orders(order_id, customer_id, amount, order_date)

Question: Find the top 5 customers by total order amount.
```

| | `qwen3.5:0.8b` (base) | `sql-assistant` (Modelfile) |
|---|---|---|
| Output tokens | 300 (hit the limit, answer cut off) | 51 |
| Format | Explanation, markdown, bullet list, then started a Pandas example nobody asked for | Bare SQL only |
| SQL correct? | Yes | Yes |
| Usable by a program? | No, the SQL has to be dug out of the text | Yes, directly |

Output of `sql-assistant`:

```sql
SELECT c.customer_id, c.name, SUM(o.amount) as total_amount
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
GROUP BY c.customer_id, c.name
ORDER BY total_amount DESC
LIMIT 5;
```

### What this teaches

1. **A system prompt is powerful and free.** About six times fewer tokens, which means about six times faster, with the same correct SQL.
2. **Giving the schema matters.** In Step 01 the model invented column names (`customer_name`, `order_amount`). Here it used the real ones (`name`, `amount`).
3. **The base model also said something wrong.** It claimed the solution uses a "Window Function", then wrote a query with no window function. Small models can sound confident and be inaccurate in their explanations.
4. **Always try prompting first.** If a prompt fixes the problem, you do not need fine-tuning. Fine-tuning earns its place when prompting runs out: harder questions, consistent style, shorter prompts.

## 4. Key concepts

- **Modelfile:** a text recipe that builds a named model from a base plus settings.
- **System prompt:** standing instructions the model sees before every conversation.
- **Layers:** Ollama stores weights and settings as separate, shareable pieces.
- **Prompt engineering vs fine-tuning:** prompt engineering changes what you *say* to the model; fine-tuning changes the model's *weights*.

## 5. Lessons learned (append-only log)

### 2026-12-03: One easy question is not an evaluation

Both models got this question right, so on correctness there is nothing to choose between them yet. A single easy example cannot show where the model fails. Step 04 builds a proper test set with many questions and an automatic score.

### 2026-12-03: Token-count question from Step 01, partly answered

`compare.py` checks the hidden thinking text and found zero characters for both models, so `think=False` does switch reasoning off here, and the token counts match the visible text (51 tokens for the bare SQL). The 243 tokens seen in Step 01 for a similar-length answer is still unexplained.

---

[← Previous: Step 01: Run a local model](../01_run_local_model/STEP_01_RUN_LOCAL_MODEL.md) | [Home](../README.md) | [Next: Step 03: Prepare the dataset →](../03_dataset/STEP_03_PREPARE_DATASET.md)
