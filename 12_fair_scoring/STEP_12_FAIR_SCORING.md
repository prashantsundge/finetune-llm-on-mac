[← Previous: Step 11: An even bigger model](../11_bigger_model_9b/STEP_11_EVEN_BIGGER_MODEL.md) | [Home](../README.md) | [Next: Step 13: Let the model think first →](../13_thinking/STEP_13_THINKING.md)

# Step 12: A fairer ruler

> **Reading order:** document 13 of 14. Start at the [Home page](../README.md) if you arrived here first.

**Part 2, lever 2.** This step does not change any model. It changes how answers are marked, and that turns out to change what we can honestly say about fine-tuning.

**Goal:** add a second scoring rule that accepts answers which are right but carry extra columns, and see how every result so far looks under it.

**Result:** about 2.5 points of every model's "failures" were right answers marked wrong. And for the small model, about 4 of the 10 points credited to fine-tuning in Part 1 came from learning the answer key's preferred layout, not from getting more answers right.

---

## 1. The problem, in simple words

Imagine a maths test where the answer sheet says `700.3`. A child writes `California: 700.3`. The number is right. A strict marker gives zero because the answer is not *exactly* what the sheet says.

Our scorer from Step 04 is that strict marker. It runs the model's SQL and the reference SQL and demands identical results: same rows, same columns, nothing extra.

Step 10 found that about a third of the failures were of this "right numbers, different columns" kind. This step measures how much that strictness costs.

## 2. Two rulers

| | Strict score (used so far) | Fair score (new) |
|---|---|---|
| Rows must match | Yes | Yes |
| Row order matters | No | No |
| Tiny decimal differences | Count as wrong | Forgiven |
| Columns in a different order | Count as wrong | Forgiven |
| **Extra columns in the model's answer** | Count as wrong | **Forgiven** |
| Missing columns in the model's answer | Count as wrong | Count as wrong |

**Why extra columns are forgiven but missing ones are not.** If you ask for a total and get the total plus a label, you have what you asked for. If you ask for names and totals and get only totals, you do not.

**The fair score does not replace the strict score.** Both are reported side by side. The strict score is the one that can be compared with other people's results; the fair score tells you how much of the gap is real.

Well-known benchmarks have run into the same issue. The BIRD benchmark added softer metrics alongside its strict one for this reason.

## 3. The script

File: [`rescore.py`](rescore.py)

```bash
cd 05_lora_finetune/results
python ../../12_fair_scoring/rescore.py base_valid.json exp3_iter2000_valid.json \
    base4b_valid.json qlora4b_iter2000_valid.json base9b_valid.json
```

It needs no model and no GPU. It re-reads result files that already exist, so every past experiment can be re-marked in seconds.

| Part | What it does |
|---|---|
| `norm()` | Rounds decimals to two places, so `2.50001` and `2.5` count as the same |
| `as_set()` | Sorts the rows, so row order does not matter |
| `fair_match()`, first half | For each column of the reference answer, finds a column in the model's answer holding the same values. If one cannot be found, the answer fails. |
| `fair_match()`, second half | Drops the model's extra columns, then compares what is left row by row |
| `main()` | Prints the strict score, the fair score, and the gap for each file |

### Why the second half matters

Suppose the reference says:

| City | Count |
|---|---|
| Tokyo | 5 |
| Seoul | 3 |

and the model says Tokyo 3, Seoul 5. Each *column* holds the same values as the reference (Tokyo and Seoul; 5 and 3), but the answer is wrong, because the numbers are attached to the wrong cities. Comparing whole rows after trimming catches this. A fair ruler must not become a careless one.

## 4. Result on 1,000 validation questions

| Model | Training | Strict | Fair | Gap |
|---|---|---|---|---|
| 0.8B | none | 53.6% | 60.4% | +6.8 |
| 0.8B | fine-tuned | 63.6% | 66.2% | +2.6 |
| 4B | none | 74.2% | 76.8% | +2.6 |
| 4B | fine-tuned | 78.0% | 80.3% | +2.3 |
| 9B | none | 76.9% | 79.3% | +2.4 |

## 5. What this says

### Every model was being under-marked by about 2.5 points

Four of the five models gain between 2.3 and 2.6 points. Our best model is at **80.3%** under the fair rule.

### The untrained small model stands out, and that tells a story

Its gap is 6.8 points, more than double the others. In plain words: the untrained small model *often had the right answer but wrote extra things next to it*.

Now look at what fine-tuning did to the small model under each ruler:

| | Before fine-tuning | After | Gain |
|---|---|---|---|
| Strict score | 53.6% | 63.6% | **+10.0** |
| Fair score | 60.4% | 66.2% | **+5.8** |

Think of a child who knows the answers but scribbles extra notes in the answer box, and a marker who gives zero for that. A tutor can raise that child's marks in two ways:

1. **Teach them more maths.** They now get more answers right.
2. **Teach them to write only what the marker wants in the box.** Same knowledge, more marks.

The strict score counts both. The fair score counts only the first.

So of the small model's 10-point gain, **about 6 points were the model truly getting more questions right, and about 4 points were the model learning the dataset's preferred layout**: which columns to show and which to leave out.

Both are real effects of fine-tuning. Learning the expected output format is useful: a program reading the model's output needs a predictable shape. But they are different achievements, and "accuracy rose 10 points" hides the difference.

### The bigger model's gain was almost all real

| 4B model | Before fine-tuning | After | Gain |
|---|---|---|---|
| Strict score | 74.2% | 78.0% | +3.8 |
| Fair score | 76.8% | 80.3% | +3.5 |

The gain barely changes between rulers. The 4B model already wrote answers in roughly the expected shape, so fine-tuning had little layout to teach it. What it learned was mostly correctness.

### How this changes the Part 1 story

Part 1 reported that fine-tuning was worth +10 points to the small model and +3.8 to the big one, which makes fine-tuning look nearly three times more useful on the small model. Under the fair ruler the figures are +5.8 and +3.5. Fine-tuning still helps the small model more, but by much less than it first appeared.

## 6. What the fair ruler does not fix

- **Missing columns (48 failures in Step 10).** The reference often includes a label column, for example the group name beside each total, that the model leaves out. Those still count as wrong here. Some of them are debatable, and only a human review can settle them.
- **Wrong reference answers.** If the answer key is wrong, both rulers mark a correct model answer as a failure.
- **Real mistakes.** Most remaining failures (categories 7 and 8 in Step 10) are true differences in the answer. Those are what the next levers aim at.

## 7. Key concepts

| Term | Meaning |
|---|---|
| **Metric** | The rule used to turn a model's answers into a score |
| **Strict vs lenient metric** | A strict metric demands an exact match; a lenient one accepts answers that are right in substance |
| **Output format** | The shape of an answer, such as which columns appear, as opposed to whether its content is right |
| **Re-scoring** | Applying a new marking rule to saved outputs, without running the model again |

## 8. Lessons learned (append-only log)

### 2026-12-08: The marking rule is part of the result

The same model outputs give 78.0% or 80.3% depending on the ruler. A score always means "this score, under this rule". When reading anyone's results, including your own, ask how the answers were marked.

### 2026-12-08: Save the model's outputs, not just its score

This whole step took seconds because every evaluation since Step 04 saved each question, the model's answer and the reference to a file. A new marking rule could be applied to months of experiments without running a single model. Had only the final percentages been kept, every model would have needed re-running.

### 2026-12-08: A gain can be part skill and part style

Fine-tuning's +10 points on the small model was about 6 points of getting more right and 4 points of matching the expected layout. One number hid two different things. Looking at the same result under a second ruler separated them.

### 2026-12-08: Error analysis chose this step

Step 10 showed that only 12 of 220 failures were crashed queries, while 71 were column-shape differences. That is why this step came before the "check and retry" idea, which could have gained at most 1.2 points.

---

[← Previous: Step 11: An even bigger model](../11_bigger_model_9b/STEP_11_EVEN_BIGGER_MODEL.md) | [Home](../README.md) | [Next: Step 13: Let the model think first →](../13_thinking/STEP_13_THINKING.md)
