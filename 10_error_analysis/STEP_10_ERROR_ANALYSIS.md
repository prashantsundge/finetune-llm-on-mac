[← Previous: Step 08: Use your fine-tuned model](../08_use_your_model/STEP_08_USE_YOUR_MODEL.md) | [Home](../README.md) | [Next: Step 11: An even bigger model →](../11_bigger_model_9b/STEP_11_EVEN_BIGGER_MODEL.md)

# Step 10: Read the failures (error analysis)

> **Reading order:** document 12 of 18. Start at the [Home page](../README.md) if you arrived here first.

**Part 2, first step.** Part 1 built a fine-tuned model and measured it. Part 2 is about raising accuracy, and it starts by finding out what the mistakes actually are.

**Goal:** sort the model's wrong answers into kinds, and judge a sample of them by hand, before trying to fix anything.

**Why it matters:** a doctor examines the patient before prescribing. If you skip this, you spend days fixing a problem that turns out to be 2% of your failures, or fixing "errors" that were never the model's fault.

**Status:** the analyzer is built and run. The hand review of 30 rows is still open (section 7).

---

## 1. What error analysis is

Our best model (the fine-tuned 4B) got 780 of 1,000 validation questions right. That leaves 220 marked wrong. A score tells you *how many* are wrong. Error analysis tells you *what kind of wrong*.

Two things can be true of a failure:

- **The model made a real mistake.** Fixing these raises real quality.
- **The model was marked wrong unfairly.** The reference answer was itself wrong, or the model's answer was fine but not identical. Fixing the model will not help here; the measurement needs fixing.

You cannot tell these apart from the score. You have to look.

## 2. How to design an analyzer for any dataset

This is the method. It does not start with code. It starts with reading.

| Step | What you do | For our project |
|---|---|---|
| **1. Understand one example** | What goes in? What should come out? What did the model produce? | A question and a schema go in. A SQL query comes out. |
| **2. Understand the marking rule** | How does the scorer decide "correct"? | Run both queries. The results must match exactly. |
| **3. Read about 20 failures by hand** | No code. For each one, write a few words on why it failed. | "extra column", "crashed", "wrong filter", ... |
| **4. Name the patterns** | After 20 you will see the same reasons repeating. Those repeats are your categories. | Eight categories, below. |
| **5. Find a cheap test for each** | Ask "what could a program check to spot this?" | See the table below. |
| **6. Count them, and leave room for a human** | Write the program. Always add empty columns for a person's verdict. | `failures.csv` with `my_verdict` and `my_note`. |

> **You do not invent the categories. You discover them by reading.**

A program can tell you *how* two answers differ. It cannot tell you *who is right*. That is why the last step always keeps a human in it.

### How our eight categories came from that method

| What was seen when reading failures | The cheap test a program can do |
|---|---|
| 1. The query crashed | Did the database return an error? |
| 2. The query ran and returned nothing | Zero rows? |
| 3. Numbers match except for tiny decimals | Round both to two places and compare |
| 4. Same data, columns in another order | Same set of columns, different order |
| 5. Right data, plus an extra column | Every reference column appears in the model's result |
| 6. Right data, but a column left out | Every model column appears in the reference result |
| 7. Same shape, different values | None of the above, and the row counts match |
| 8. Different number of rows | Row counts differ |

Notice the order: from the most obvious to the most subtle. Categories 7 and 8 are "everything else", and that is where the real mistakes live.

### The same method on other tasks

| Task | What a failure looks like | Categories you would probably discover |
|---|---|---|
| Sorting emails into spam / not spam | Wrong label | Which label was confused with which |
| Pulling fields from invoices into a form | Wrong or missing field | Form is broken, field missing, right value in wrong format, wrong value |
| Answering questions from a document | Wrong answer | Answer not in the document, right fact from the wrong section, made-up detail |
| Translating | Poor translation | Meaning changed, name mistranslated, wrong tone |

Same six steps every time. Only the categories change.

### How you get good at this

One habit, repeated: **read raw outputs, name the patterns, count them, fix the biggest one, repeat.** People who are good at this have mostly just read more failures than everyone else.

## 3. The analyzer

File: [`analyze_failures.py`](analyze_failures.py)

```bash
python 10_error_analysis/analyze_failures.py --results 05_lora_finetune/results/qlora4b_iter2000_valid.json
```

It needs no model and no GPU, only the saved results file. It finishes in a couple of seconds and writes `failures.csv`.

| Function | What it does | Why |
|---|---|---|
| `run()` | Runs one query on a fresh, empty database and returns the rows, or the error message if it fails | The error message tells us *why* a query crashed |
| `columns()` | Turns a result into a list of columns, each with its values sorted | Lets us ask "is this column present in the other result?" without caring about column order |
| `rounded()` | Rounds decimal numbers to two places | Catches answers that differ only by a rounding hair |
| `categorize()` | Puts each failure into one of the eight categories | The counting step |
| `main()` | Writes one spreadsheet row per failure, with two empty columns for your verdict and notes | Keeps the human in the loop |

### What it found

220 failures out of 1,000 questions:

| Category | Count | Share |
|---|---|---|
| 1. Invalid SQL (mostly a column that does not exist) | 12 | 5% |
| 2. Returns nothing | 2 | 1% |
| 4. Same data, columns in another order | 4 | 2% |
| 5. Right data, plus extra columns | 19 | 9% |
| 6. Right data, but missing columns | 48 | 22% |
| 7. Same row count, different values | 72 | 33% |
| 8. Different number of rows | 63 | 29% |

A first reading:

- **Crashes are now rare** (12 of 220). The small model's biggest problem, made-up column names, is mostly gone.
- **About one failure in three is a "shape" disagreement** (categories 4, 5 and 6: 71 of 220). The numbers are right; the model returned more or fewer columns than the reference. Whether those are real mistakes is exactly what the hand review decides.
- **About two in three are real differences in the answer** (categories 7 and 8). These need reading one by one.

## 4. How to pick rows to review: sampling

Reading all 220 is a lot. Reading the first 30 gives you whatever happens to be at the top. You want a small copy of the whole pile.

A **stratified sample** takes a little from each group, in proportion to the group's size.

| Category | In the file | Take |
|---|---|---|
| 1. Invalid SQL | 12 | 2 |
| 5. Extra columns | 19 | 3 |
| 6. Missing columns | 48 | 7 |
| 7. Different values | 72 | 10 |
| 8. Different row count | 63 | 8 |
| **Total** | | **30** |

In practice:

1. Open `failures.csv` in Numbers or Excel.
2. Sort by the `auto_category` column so each group sits together.
3. Inside a group, do not take the top rows. Skip evenly. For category 6, with 48 rows and 7 needed, take every 7th row.
4. Mark each chosen row so you can find it again.

## 5. How to judge one row

Use the same four steps every time.

1. **Read only the question.** Cover the SQL. Say in your own words what a good answer looks like: one number, or a list? Which columns?
2. **Look at the reference result.** Does it answer the question you just read?
3. **Look at the model's result.** Does it?
4. **Give a verdict.**

| Verdict | Meaning |
|---|---|
| `model_wrong` | The model misunderstood, or its query is incorrect |
| `both_ok` | Both answers are reasonable; the model was marked wrong on a technicality |
| `reference_wrong` | The reference answer is incorrect or does not match the question |
| `unsure` | You cannot decide. Say why in the note. |

If you write `unsure` often, that is a finding too: it means the questions are ambiguous.

## 6. Three worked examples from the real file

### Example 1: `both_ok`

> **Question:** What was the total energy storage capacity (MWh) added in California in 2020?

| | Result |
|---|---|
| Before looking | Expect one number |
| Reference | `700.3` |
| Model | `California, 700.3` |

Both give 700.3. The model put the state name beside it. A user would be perfectly happy. It was marked wrong only because of the extra column.

### Example 2: `reference_wrong`

> **Question:** Find the faculty members who have published more than 5 academic papers in the 'Statistics' field.

| | Result |
|---|---|
| Before looking | Expect a list of names, only people with more than 5 papers |
| Reference | `Charlie, Statistics, 6` and `David, Statistics, 3` |
| Model | `Charlie` |

David has 3 papers. The question says more than 5. The reference answer includes someone it should not; the model filtered correctly. **The model was right and was marked wrong.**

This question is filed under "window functions". The reference used a ranking function where a simple filter was needed. Errors like this in the answer key are one reason that category never improved, whichever model was used.

### Example 3: `model_wrong`

> **Question:** What is the median property price for properties in Portland with a walkability score of 80 or above?

| | Result |
|---|---|
| Before looking | Expect one number: the median, meaning the middle value |
| Reference | `700000` |
| Model | `650000` |

The model's query used `AVG`, the average. The question asked for the median. They are not the same thing. This is a real mistake.

## 7. Results of the hand review

*Not yet recorded. The guide was read through, but verdicts for the 30 rows were not written down. This section stays open: fill in `my_verdict` in `failures.csv` and add the four counts here.*

In the meantime, [Step 12](../12_fair_scoring/STEP_12_FAIR_SCORING.md) gives a machine-made estimate of one part of the answer: how many failures are right answers with extra columns.

---

## 8. Key concepts introduced

| Term | Meaning |
|---|---|
| **Error analysis** | Reading and sorting a model's failures to find out what kinds there are |
| **Failure category** | A named kind of failure, discovered by reading examples |
| **Sampling** | Looking at a part of the data chosen so that it represents the whole |
| **Stratified sample** | A sample that takes a share from each group in proportion to its size |
| **Manual review / annotation** | A person judging examples and recording a verdict |
| **Answer key (reference, "gold") error** | A mistake in the reference answer, which makes a correct model answer look wrong |
| **Strict scoring** | A marking rule that demands an exact match, and so rejects answers that are right but differently shaped |

## 9. Learn more

- [Carrying out error analysis](https://learn.deeplearning.ai/courses/machine-learning-projects/lesson/h9ssf/carrying-out-error-analysis), a short video lesson by Andrew Ng. It teaches the same spreadsheet-and-count method on image classification.
- [Why is error analysis so important in AI evals, and how is it performed?](https://hamel.dev/blog/posts/evals-faq/why-is-error-analysis-so-important-in-llm-evals-and-how-is-it-performed.html) by Hamel Husain and Shreya Shankar. A short written guide for language-model applications.
- [Evals, error analysis, and better prompts](https://www.lennysnewsletter.com/p/evals-error-analysis-and-better-prompts), an interview with Hamel Husain; the page links to the video.
- [Pervasive Annotation Errors Break Text-to-SQL Benchmarks and Leaderboards](https://arxiv.org/abs/2601.08778), a research paper that audits the answer keys of well-known text-to-SQL benchmarks. It is this step's exercise done at research scale.

## 10. Lessons learned (append-only log)

### 2026-12-04: Three models, one identical score

Window functions scored 21.6% for the untrained 4B model, the fine-tuned 4B model and the untrained 9B model. Three different models landing on exactly the same number for one category is a signal that the limit is in the questions or the answer key, not in the models. Reading the failures confirmed it for at least one case (worked example 2).

### 2026-12-04: Look first, code second

The analyzer's categories were not designed up front. They came from reading a handful of failures and noticing what repeated. Writing the code took minutes; knowing what to count was the real work.

---

[← Previous: Step 08: Use your fine-tuned model](../08_use_your_model/STEP_08_USE_YOUR_MODEL.md) | [Home](../README.md) | [Next: Step 11: An even bigger model →](../11_bigger_model_9b/STEP_11_EVEN_BIGGER_MODEL.md)
