[← Previous: Step 07: A bigger model](../07_bigger_model/STEP_07_BIGGER_MODEL.md) | [Home](../README.md) | [Next: Step 10: Read the failures →](../10_error_analysis/STEP_10_ERROR_ANALYSIS.md)

# Step 08: Use your fine-tuned model

> **Reading order:** document 11 of 18. Start at the [Home page](../README.md) if you arrived here first.

**The last step of Part 1.** Everything so far measured the model with scripts and scores. This step puts it to work: you type a question in English, the model writes SQL, and you see the answer.

**Goal:** a small interactive program that runs the fine-tuned model on a database it has never seen.

![The fine-tuned model answering four questions in the terminal](../assets/demo_terminal.png)

---

## 1. What "using" a fine-tuned model means

After fine-tuning you have two things:

- **The base model:** the original 4B model, unchanged. About 5 GB.
- **The adapter:** the small file of changes that training produced. 8 MB.

Using the fine-tuned model means loading both together. In the sticky-note picture from the glossary: the textbook plus your notes on top.

In MLX that is one line:

```python
model, tokenizer = load("mlx-community/Qwen3.5-4B-8bit", adapter_path="07_bigger_model/final_adapter_big")
```

Leave out `adapter_path` and you get the untrained model. That is the only difference between "before" and "after" in this whole project.

## 2. The demo database

File: [`demo_shop.sql`](demo_shop.sql)

A tiny shop: 5 customers, 4 products, 8 orders. It is written the same way as the training data (table definitions followed by rows), so the model receives it in a familiar form. **The model has never seen this database.** It was not in the training, validation or test data.

## 3. The program

File: [`ask.py`](ask.py)

```bash
python 08_use_your_model/ask.py
```

| Part | What it does | Why |
|---|---|---|
| `load(..., adapter_path=...)` | Loads the base model and attaches the adapter | This is the fine-tuned model |
| `while True` with `input()` | Keeps asking for questions until you press Enter on an empty line | Makes it interactive |
| `messages` and `apply_chat_template` | Builds the prompt in exactly the format used for training and for every evaluation | A model works best when it sees what it was trained on |
| `enable_thinking=False` | No reasoning step | Step 13 showed it costs time and adds nothing here |
| `sqlite3.connect(":memory:")` | Creates a fresh, throwaway database for every question | Whatever SQL the model writes, it cannot touch real data |
| `cursor.description` | The column names of the result | Used as the table header |
| `fetchmany(10)` | Shows at most 10 rows | Keeps the screen readable |

### A note on safety

This program runs SQL written by a model. That is safe here for one reason only: the database is a temporary copy in memory, rebuilt for each question. In a real system this is the point where protections go: read-only access, row limits, timeouts, and a check that the query only touches allowed tables.

## 4. What happened

| Question typed | What the model wrote | Right? |
|---|---|---|
| how many customers are in pune? | `SELECT COUNT(*) FROM customers WHERE city = 'Pune';` | Yes: 2 |
| what is the total quantity ordered for each product? | `SELECT product_id, SUM(quantity) as total_quantity FROM orders GROUP BY product_id;` | Yes |
| which customer spent the most moeny ? | A query joining all three tables, multiplying quantity by price, sorting, and taking the top row | Yes: Asha, 77,000 |
| List customers who have never ordered a Laptop. | `SELECT name FROM customers WHERE customer_id NOT IN (SELECT DISTINCT customer_id FROM orders WHERE product_id = 1);` | Yes: Ravi, Meera, Sara |

All four answers were checked by hand against the data.

### Things worth noticing

- **It fixed the capital letter.** The question said "pune"; the data says "Pune"; the model wrote `'Pune'`. It read the rows in the prompt, not just the table definitions.
- **It coped with a spelling mistake.** "moeny" did not confuse it.
- **The third question needed real work.** No column holds "money spent". The model had to join three tables and work out quantity times price.
- **The fourth answer took a shortcut.** Instead of looking up the product named "Laptop", the model wrote `product_id = 1`. It could do that because it saw in the prompt that the Laptop is product 1. The answer is right, but the query would break if the Laptop's number ever changed. A careful SQL writer would join to the products table and filter on the name.

That last point shows a limit of this whole setup. The model is given every row of the database in its prompt. That is only possible because the tables are tiny. A real database has millions of rows; the model would see only the table definitions and perhaps a few sample values, and shortcuts like this would not be available. Step 18 in Part 2 deals with realistic databases.

## 5. Four right answers are not a measurement

It is tempting to look at this and say "it works". Four questions prove very little. **The measured accuracy of this model is 75.2%** on 1,000 unseen test questions, which means roughly one answer in four is wrong. Try more questions and you will find some.

A demo shows what a model *can* do. An evaluation shows how *often* it does it. Part 1 exists because the second is the one you can rely on.

## 6. What about Ollama?

The original plan was to export the fine-tuned model into Ollama, so it could be started with `ollama run`. That has not been done, and here is why.

- Ollama's way of importing fine-tuned models was changing at the time of writing. Importing model weights goes through an experimental option that the official import guide does not yet describe.
- The simple route, attaching an adapter with an `ADAPTER` line in a Modelfile, is reported to have been removed in a recent version.
- There are open bug reports about importing this model family through the new route.

So the export depends on the exact Ollama version and may or may not work. Running the model directly with MLX, as this step does, always works and uses the same engine that Ollama itself uses on Apple Silicon.

The export is left as an optional extra. If it is attempted, the outcome will be recorded here whichever way it goes.

## 7. Part 1 in one page

| Step | What was built | What was learned |
|---|---|---|
| 00 | A system monitor | Unified memory; measure before you start |
| 01 | First local model, called from Python | Tokens, context, thinking models |
| 02 | A Modelfile | A system prompt is powerful and free |
| 03 | A cleaned dataset | Splits, leakage, checking the answer key |
| 04 | A scoring script | Execution accuracy; read the failures |
| 05 | The first fine-tune | LoRA, memory limits, loss is not accuracy |
| 06 | Three experiments | Sample size, one change at a time, validation versus test |
| 07 | A bigger model | Size beat training; diminishing returns |
| 08 | A working demo | A demo is not an evaluation |

**Result: 55.3% → 75.2% on 1,000 unseen questions, on a MacBook.**

Part 2 continues with ways to raise that number.

## 8. Key concepts

| Term | Meaning |
|---|---|
| **Inference** | Using a trained model to get answers. No learning happens. |
| **Loading an adapter** | Attaching the fine-tuned changes to the base model when it starts |
| **Demo vs evaluation** | A demo shows a few chosen examples; an evaluation measures many unchosen ones |
| **Sandbox** | A safe, isolated place to run something risky. The in-memory database is one. |

## 9. Lessons learned (append-only log)

### 2026-12-08: A planned step can change, and the guide should say so

The plan from day one was "export to Ollama". The tooling moved while the project was under way. The step was changed to something that works reliably, and the reason is written down instead of being quietly dropped.

### 2026-12-08: Read the query, not just the answer

The fourth answer was correct, and its SQL contained a shortcut that would fail on a changed database. Checking only whether the output looks right would have missed it.

---

[← Previous: Step 07: A bigger model](../07_bigger_model/STEP_07_BIGGER_MODEL.md) | [Home](../README.md) | [Next: Step 10: Read the failures →](../10_error_analysis/STEP_10_ERROR_ANALYSIS.md)
