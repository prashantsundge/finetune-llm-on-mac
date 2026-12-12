[← Previous: Step 02: Modelfile](../02_modelfile/STEP_02_MODELFILE.md) | [Home](../README.md) | [Next: Step 04: Baseline evaluation →](../04_baseline_eval/STEP_04_BASELINE_EVALUATION.md)

# Step 03: Choose and prepare the dataset

> **Reading order:** document 6 of 18. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** download a public text-to-SQL dataset, clean it, and save it in the exact format the fine-tuning tool expects.

**Why it matters:** a model learns whatever is in its data, including the mistakes. Most of the quality of a fine-tuned model is decided in this step, before any training starts.

---

## 1. The dataset

[`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) on Hugging Face.

| | |
|---|---|
| Size | 105,851 records (100,000 train, 5,851 test) |
| Licence | Apache 2.0 |
| Coverage | 100 business domains; from basic queries to joins, subqueries and window functions |

The three fields we use:

| Field | Content | Example |
|---|---|---|
| `sql_prompt` | The question in English | List the top 5 digital assets by the total number of transactions. |
| `sql_context` | `CREATE TABLE` and `INSERT` statements | `CREATE TABLE transactions (asset TEXT, tx_date DATE); INSERT INTO ...` |
| `sql` | The correct query | `SELECT asset, COUNT(*) AS total_tx FROM transactions GROUP BY asset ORDER BY total_tx DESC LIMIT 5;` |

**Why this dataset:** the context contains real rows, so every query can actually be *run*. That lets us score the model by executing its SQL (Step 04) instead of just comparing text.

## 2. The three splits

| Split | Rows | Used for | Rule |
|---|---|---|---|
| **Train** | 2,000 | The model learns from these | |
| **Validation** | 200 | Checked during training to spot overfitting | Never trained on |
| **Test** | 200 | The final exam, before and after fine-tuning | Never seen in training, taken from the dataset's own separate test split |

> **The most important rule in this step: test data must never leak into training.** If it does, the accuracy number is meaningless. The model would be marking an exam it has already seen.

We use 2,000 of the 100,000 training rows on purpose. LoRA on a narrow task learns from a few thousand examples, and small data means training runs take minutes, so you can experiment many times.

## 3. The format MLX-LM needs

A folder with `train.jsonl`, `valid.jsonl` and `test.jsonl`. JSONL means one JSON record per line. Each record is a conversation in the same `messages` structure used in Step 01:

```json
{"messages": [
  {"role": "system",    "content": "You are a SQL expert. You are given a database schema and a question.\nReply with only one SQL query. No explanation, no markdown."},
  {"role": "user",      "content": "Schema:\nCREATE TABLE transactions (...); INSERT INTO ...\n\nQuestion: List the top 5 digital assets by the total number of transactions."},
  {"role": "assistant", "content": "SELECT asset, COUNT(*) AS total_tx FROM transactions GROUP BY asset ORDER BY total_tx DESC LIMIT 5;"}
]}
```

The last message (the assistant's) is what the model learns to produce. The system prompt is identical to the one in the Step 02 Modelfile, so the model is trained in the same way it will be used.

## 4. The script

File: [`prepare_data.py`](prepare_data.py)

```bash
pip install datasets
python 03_dataset/prepare_data.py
```

| Part | What it does | Why |
|---|---|---|
| `SEED = 42` | Fixes the random shuffle | Anyone who runs the script gets the same rows. This is reproducibility. |
| `runs_in_sqlite()` | Creates a temporary in-memory database, loads the schema, runs the reference query | The dataset is synthetic and mixes SQL dialects, so some "correct" answers do not run in SQLite. A broken answer key would corrupt both training and scoring. |
| `keep()` | Keeps only `SELECT` queries that run and return at least one row | An empty result cannot tell a right query from a wrong one. |
| `pick()` | Shuffles, then collects rows until it has enough good ones | |
| `to_chat()` | Turns one record into system, user and assistant messages | |
| `write_jsonl()` | Writes one JSON record per line | |
| `test_eval.jsonl` | The same 200 test questions with context and reference SQL as separate fields | Step 04 needs these to execute and score each answer. |

## 5. Real result

```
03_dataset/data/train.jsonl: 2000 rows
03_dataset/data/valid.jsonl: 200 rows
03_dataset/data/test.jsonl: 200 rows
03_dataset/data/test_eval.jsonl: 200 rows
```

Checks made on the output:

| Check | Result |
|---|---|
| Questions shared between train and test | 0 |
| Questions shared between train and validation | 0 |
| Average record size | about 770 characters |
| Longest record | about 1,630 characters, comfortably inside the 4,096-token context |
| Total size on disk | 2.6 MB |

What kinds of question are in the 200-question test set:

| Complexity | Count |
|---|---|
| Basic SQL | 113 |
| Aggregation | 45 |
| Single join | 24 |
| Window functions | 8 |
| Subqueries | 6 |
| Multiple joins | 3 |
| Set operations | 1 |

**Read this table carefully.** More than half the test is basic SQL, and the hard categories have only a handful of questions each. An overall accuracy number will mostly reflect easy questions, and the score for "window functions" rests on just 8 examples, so it will swing a lot. Step 04 reports accuracy per category for this reason.

## 6. Key concepts

- **Dataset split:** separate portions for learning (train), monitoring (validation) and the final exam (test).
- **Data leakage:** test examples ending up in training. It makes results look better than they are.
- **Data cleaning:** removing broken or useless examples before training.
- **Reproducibility:** fixing random seeds and recording steps so others get the same result.
- **Synthetic data:** data generated by a model instead of collected from real use. Large and varied, but it can contain errors, which is why we filter it.

## 7. Lessons learned (append-only log)

### 2026-12-03: An empty file runs without any error

**Symptom:** `head: 03_dataset/data/train.jsonl: No such file or directory`.

**Cause:** `prepare_data.py` existed but was 0 bytes. The code had been pasted into the editor and not saved. Python runs an empty file successfully and silently, so there was no error message, just no output.

**Fix:** save the file (Cmd+S), confirm with `wc -l prepare_data.py`, run again. Turning on **File → Auto Save** in VS Code prevents it.

**Takeaway:** when a script "does nothing", check that the file on disk has content before debugging anything else.

### 2026-12-03: The Hugging Face token warning is harmless

`Warning: You are sending unauthenticated requests to the HF Hub` appears on download. Public datasets download fine without a token; it only means slower rate limits. No action needed.

---

[← Previous: Step 02: Modelfile](../02_modelfile/STEP_02_MODELFILE.md) | [Home](../README.md) | [Next: Step 04: Baseline evaluation →](../04_baseline_eval/STEP_04_BASELINE_EVALUATION.md)
