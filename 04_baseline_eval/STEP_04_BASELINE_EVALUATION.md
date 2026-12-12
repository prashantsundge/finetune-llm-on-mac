[← Previous: Step 03: Prepare the dataset](../03_dataset/STEP_03_PREPARE_DATASET.md) | [Home](../README.md) | [Next: Step 05: First LoRA fine-tune →](../05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md)

# Step 04: Measure the baseline

> **Reading order:** document 7 of 18. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** get an honest accuracy number for the model *before* any fine-tuning, on 200 test questions it has never seen.

**Why it matters:** without a "before" number you cannot claim fine-tuning helped. This number is what every later step is compared with.

---

## 1. How we score: execution accuracy

For each test question:

1. Ask the model for a SQL query.
2. Build a fresh database from the question's schema and rows.
3. Run the model's query, and run the reference (correct) query.
4. If both return the same rows, the answer is **correct**.

Each answer ends in one of three states:

| Status | Meaning |
|---|---|
| `correct` | The query ran and returned the same rows as the reference |
| `wrong_result` | The query ran but returned different rows |
| `invalid_sql` | The query did not run at all (syntax error, unknown column and so on) |

**Why not just compare the text?** Two queries can be written differently and both be right (`COUNT(*)` vs `COUNT(id)`, different aliases, different spacing). Comparing results is fairer than comparing text.

**A limitation to know:** the comparison is strict. If the model returns an extra column, or leaves one out, it is marked wrong even when a person might accept it. The same rule is applied before and after fine-tuning, so the comparison stays fair.

## 2. The script

File: [`evaluate.py`](evaluate.py)

```bash
python 04_baseline_eval/evaluate.py --limit 10     # quick trial on 10 questions
python 04_baseline_eval/evaluate.py                # full run on all 200
```

| Part | What it does | Why |
|---|---|---|
| `ask()` | Sends the schema and question to the model | Same system prompt, same format, same temperature 0 as the training data, so the test matches how the model will be trained and used |
| `clean_sql()` | If the answer is wrapped in a markdown code block, extracts the query inside | Judges the SQL, not the formatting |
| `run()` | Creates a new in-memory SQLite database, loads the schema, runs one query, returns the rows sorted | A fresh database per query means no question can affect another; sorting means row order does not count against the model |
| `status` logic | Sorts each answer into correct, wrong result or invalid SQL | Shows *how* the model fails, not just how often |
| `by_complexity` | Counts correct answers per question type | The overall number hides big differences between easy and hard questions |
| Results file | Saves every question, the model's answer and its status to `results/<model>.json` | You can read the failures afterwards |

## 3. Real result: `qwen3.5:0.8b` before fine-tuning

| Metric | Value |
|---|---|
| Questions | 200 |
| **Correct** | **113 (56.5%)** |
| Wrong result | 59 (29.5%) |
| Invalid SQL | 28 (14.0%) |
| Time for all 200 | 27.5 seconds (about 0.14 s per question) |

### By question type

| Complexity | Correct | Total | Accuracy |
|---|---|---|---|
| Basic SQL | 89 | 113 | 78.8% |
| Single join | 11 | 24 | 45.8% |
| Subqueries | 3 | 6 | 50.0% |
| Aggregation | 10 | 45 | 22.2% |
| Window functions | 0 | 8 | 0% |
| Multiple joins | 0 | 3 | 0% |
| Set operations | 0 | 1 | 0% |

Categories with fewer than 10 questions are too small to trust as percentages; one answer changes them by 12 points or more.

## 4. Reading the failures

Numbers tell you how often the model fails. Reading the actual answers tells you why, and that is what guides the next steps.

### Failure type 1: inventing column names (20 of the 28 invalid queries)

The single biggest cause of invalid SQL is the error `no such column`. The model uses a column that is not in the schema it was given.

```sql
-- Model wrote:
SELECT COUNT(*) as tram_count FROM electric_trams WHERE service_date LIKE '%2021%' AND city = 'Istanbul';
-- Error: no such column: city
```

Another example: it gave a table the alias `a` and then wrote `attendees.age` instead of `a.age`.

### Failure type 2: missing the grouping in "for each" questions

Aggregation is the weakest large category (22%). The typical mistake is returning one total when the question asks for a number per group.

```sql
-- Question: List the number of cultural heritage sites in Tokyo and Seoul.
-- Reference:
SELECT city, COUNT(*) FROM asian_sites WHERE city IN ('Tokyo', 'Seoul') AND type = 'historical' GROUP BY city;
-- Model:
SELECT COUNT(*) AS site_count FROM asian_sites WHERE city IN ('Tokyo', 'Seoul');
```

### Failure type 3: misreading the filter

```sql
-- Question: total quantity of size 8 and size 9 women's shoes sold in the United Kingdom?
-- Reference:
SELECT SUM(s.quantity) FROM sales_2 s WHERE s.product = 'shoes' AND s.size IN (8, 9) AND s.country = 'UK';
-- Model:
SELECT SUM(quantity) as total_quantity FROM sales_2 WHERE size = 8 AND country = 'UK' AND product LIKE '%women%';
```

The model dropped "size 9" and guessed at how the product is stored.

### What the model already does well

- **Format:** 0 of 200 answers used markdown code blocks, and the average answer is 117 characters. The system prompt from Step 02 solved the formatting problem completely. Fine-tuning does not need to fix that.
- **Simple queries:** nearly 4 in 5 basic questions are right.

## 5. An honest note about the answer key

Some reference answers are debatable. For "What was the total energy storage capacity in California in 2018 and 2019?", the reference returns one total per year, while the model returned a single combined total. A person could argue either reading is acceptable.

The dataset is synthetic, so its answer key is not perfect. Two consequences:

1. **100% is not a realistic target.** Some questions are ambiguous enough that a correct-looking answer is marked wrong.
2. **Part of what fine-tuning will learn is this dataset's style**, such as including the grouping column in the output. That is a real gain for this task, and it is also a reason to describe results accurately: "accuracy on this test set", not "the model became better at SQL in general".

## 6. What this tells us to expect from fine-tuning

| Problem | Share of all failures | Can fine-tuning help? |
|---|---|---|
| Invented column names | 20 of 87 | Yes. Training on 2,000 examples that only use columns from the given schema teaches this habit. |
| Missing grouping, wrong output shape | A large part of the 59 wrong results | Yes. This is a consistent pattern in the training data. |
| Hard query types (window functions, multiple joins) | 12 questions, 0 correct | Partly. A 0.8B model has limited capacity; this is where a larger model may be needed. |

## 7. Key concepts

- **Baseline:** the score before your change.
- **Execution accuracy:** judging SQL by running it and comparing results.
- **Error analysis:** reading the failures to find patterns, instead of only looking at the score.
- **Held-out test set:** questions the model has never seen in training.
- **Label noise:** mistakes or ambiguity in the reference answers. It limits the best score any model can reach.

## 8. Lessons learned (append-only log)

### 2026-12-03: The overall score hides the real picture

56.5% overall sounds like "about half right". The breakdown shows something more useful: 79% on basic queries and 22% on aggregation. A single number would have hidden where the model actually needs help.

### 2026-12-03: Ten questions are not enough

The 10-question trial gave 50.0%; the full 200 gave 56.5%. Small samples are for checking that the script works, not for conclusions.

### 2026-12-03: A small model is fast

200 questions took 27.5 seconds. Evaluation is cheap enough to run after every experiment, which is exactly why the project starts with a 0.8B model.

---

[← Previous: Step 03: Prepare the dataset](../03_dataset/STEP_03_PREPARE_DATASET.md) | [Home](../README.md) | [Next: Step 05: First LoRA fine-tune →](../05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md)
