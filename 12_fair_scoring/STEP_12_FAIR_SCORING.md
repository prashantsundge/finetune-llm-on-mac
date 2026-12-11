[← Previous: Step 11: An even bigger model](../11_bigger_model_9b/STEP_11_EVEN_BIGGER_MODEL.md) | [Home](../README.md) | [Next: Step 13: Let the model think first →](../13_thinking/STEP_13_THINKING.md)

# Step 12: A fairer ruler

> **Reading order:** document 14 of 16. Start at the [Home page](../README.md) if you arrived here first.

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
| `as_bag()` | Sorts the rows, so row order does not matter. Duplicate rows are kept. |
| `fair_match()`, first half | For each column of the reference answer, lists the columns in the model's answer that hold the same values. If none can be found, the answer fails. |
| `fair_match()`, second half | Tries each way of pairing the columns, drops the model's extra columns, and compares what is left row by row |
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

## 8. Reader feedback: testing the ruler itself

*Added 2026-12-09, after this step was shared publicly.*

A reader on dev.to, [eqvero](https://dev.to/eqvero), raised a fair challenge: could the "extra columns are forgiven" rule accept an answer that is actually different? Their example: the question asks for a total per state, and the model adds a customer ID column, which splits each state into several rows. They suggested comparing rows as a **multiset** (a collection where duplicates are counted, so two identical rows are not merged into one) and adding test cases with **tied values**.

### What was checked

A ruler that is used to judge everything else deserves its own tests. So a small test file was written with 12 hand-made cases, each with a known right answer.

File: [`test_rescore.py`](test_rescore.py)

```bash
cd 12_fair_scoring && python test_rescore.py
```

| Case | Should it be accepted? |
|---|---|
| Identical results | Yes |
| Extra label column | Yes |
| Columns in another order | Yes |
| Tiny decimal difference | Yes |
| Missing column | No |
| Values attached to the wrong rows | No |
| **Extra column that changes the grouping (more rows)** | **No** |
| **Duplicate rows merged into one** | **No** |
| Duplicate rows present in both | Yes |
| **Tied columns: an extra column holds the same values in another order** | **Yes** |
| Tied columns with no correct pairing | No |
| Crashed query | No |

### What the tests found

**The reader's two specific worries were already handled.** An extra column that changes the number of rows is rejected, because the rule requires the same row count. Duplicate rows are kept, because rows are compared as a sorted list, not as a set.

**But the suggestion to test tied values exposed a real gap.** The original code matched each reference column to the *first* model column holding the same values. When two model columns hold the same values in a different order, the first one can be the wrong one, and a correct answer gets rejected.

| | Before the fix | After the fix |
|---|---|---|
| Test cases passed | 11 of 12 | 12 of 12 |

Note the direction of the error. The old code could wrongly **reject** a correct answer. It could not wrongly **accept** an incorrect one, because the final step always compares whole rows. So the fair scores reported so far were, if anything, slightly too low, never too high.

### The fix

*Credit: the tied-value test that found this gap was suggested by [eqvero](https://dev.to/eqvero).*

`fair_match()` now lists every model column that could stand in for each reference column, and tries each combination until one lines up row by row, instead of settling for the first match.

### Did it change any result?

All eight saved runs were re-scored with the corrected code. **Every score is unchanged.** The gap was real in principle and did not occur in this data.

### A mistake in the tests themselves

The first version of one test case was wrong. It was meant to be an example with no correct pairing, but a correct pairing did exist (with the two columns swapped), so the corrected code "failed" a test by giving the right answer. The test was fixed, not the code.

When a test fails, there are two suspects: the code and the test.

## 9. Reader feedback: what does an answer with no thought score?

*Added 2026-12-11.*

A second reader on dev.to, [senanurcetin](https://dev.to/senanurcetin), shared a story from medical imaging. Their model scored very well on an eye-disease grading task, until they found that a classifier which **never saw the images** could already reach a surprisingly high score on the same data. The metric had been computed correctly. Nobody had asked what a model with no real information could reach. Since then, they put a **no-signal baseline** next to every headline number.

### The idea in simple words

Before praising a student for 60% on a quiz, ask what someone would get by writing the same answer to every question without reading it. If that is 5%, then 60% is impressive. If that is 50%, it is not.

A **no-signal baseline** is a "model" that ignores the question completely. Its score is the **floor**: the mark you get for nothing. Every real score should be read as "this much above the floor".

### Two no-signal answers for text-to-SQL

Neither reads the question. Each just looks up the name of the first table.

| No-signal answer | What it does |
|---|---|
| `SELECT * FROM <first table>;` | Returns every row and every column |
| `SELECT COUNT(*) FROM <first table>;` | Returns the number of rows |

File: [`no_signal_baseline.py`](no_signal_baseline.py)

```bash
python 12_fair_scoring/no_signal_baseline.py
```

### Result on 1,000 validation questions

| Answer | Strict | Fair |
|---|---|---|
| `SELECT COUNT(*) FROM <first table>` | 5.9% | 5.9% |
| `SELECT * FROM <first table>` | 1.7% | **17.0%** |
| For comparison: 0.8B model, untrained | 53.6% | 60.4% |
| For comparison: 4B model, fine-tuned | 78.0% | 80.3% |

### What this says

**The strict floor is about 6%.** Always answering "count the rows" is right 59 times in 1,000. The tables in this dataset are tiny, and "how many ...?" is a common question, so now and then the count of all rows happens to be the answer.

**The fair floor is 17%, and that is a weakness of the fair ruler.** "Return everything" never reads the question, yet the fair rule accepts it one time in six. The reason: the fair rule forgives extra columns. Whenever the correct answer is "some columns of every row", dumping the whole table contains it.

So the fair ruler can be gamed by a model that returns too much. It measures "is the right answer somewhere in the output", which is more generous than "is this a good answer".

### Did our models benefit from this?

The question that matters is whether the models' fair scores were inflated by `SELECT *` answers. Counting the answers that the fair rule accepted and the strict rule did not:

| Model | Accepted by fair only | Of those, used `SELECT *` |
|---|---|---|
| 0.8B, untrained | 68 | 0 |
| 0.8B, fine-tuned | 26 | 2 |
| 4B, untrained | 26 | 4 |
| 4B, fine-tuned | 23 | 8 |
| 9B, untrained | 24 | 6 |

Only a few. The fair-only credits mostly come from answers with one or two extra columns, which was the intent. But for the best model, 8 of its 23 fair-only credits are `SELECT *` answers, which is 0.8 points that a careful reviewer might not grant.

### What changes

- **The fair score is an upper estimate.** The true "a person would accept this" score lies between strict and fair.
- **Strict stays the headline number**, now with a second reason: its floor is low (about 6%), so it is hard to score well on by accident.
- **Both floors are added to the scoreboard**, so every score can be read against them.

## 10. Lessons learned (append-only log)

### 2026-12-08: The marking rule is part of the result

The same model outputs give 78.0% or 80.3% depending on the ruler. A score always means "this score, under this rule". When reading anyone's results, including your own, ask how the answers were marked.

### 2026-12-08: Save the model's outputs, not just its score

This whole step took seconds because every evaluation since Step 04 saved each question, the model's answer and the reference to a file. A new marking rule could be applied to months of experiments without running a single model. Had only the final percentages been kept, every model would have needed re-running.

### 2026-12-08: A gain can be part skill and part style

Fine-tuning's +10 points on the small model was about 6 points of getting more right and 4 points of matching the expected layout. One number hid two different things. Looking at the same result under a second ruler separated them.

### 2026-12-08: Error analysis chose this step

Step 10 showed that only 12 of 220 failures were crashed queries, while 71 were column-shape differences. That is why this step came before the "check and retry" idea, which could have gained at most 1.2 points.

### 2026-12-09: Publishing the work found a bug that private work did not

Two readers commented within a day. One asked a design question worth answering (which ruler is the default?). The other suggested tests that exposed a real gap in the scoring code. Neither would have happened with the repo kept private. Share work early, and treat criticism as free review.

### 2026-12-09: Test the measuring tool, not only the model

Twelve hand-made cases with known answers took minutes to write and found a flaw in a function that every Part 2 result depends on. Any scoring code should have a small set of such cases, including the awkward ones: duplicates, ties, empty results.

### 2026-12-09: Know which way your tool can be wrong

The flaw could only reject correct answers, never accept wrong ones. That mattered more than the flaw itself: it meant no reported score was inflated. When you find a bug in a metric, work out the direction of the error before deciding how worried to be.

### 2026-12-09: Which ruler is the default?

Asked by a reader on dev.to, [Abdullah Naseer](https://dev.to/userxnom). The position taken here: **strict is the headline number**, because it is the rule other people use and can be compared with published results. **Fair is the diagnostic**, used to explain where a strict difference comes from. If the model's output is read by a program, strict is also the one that matters in practice, since a program needs a predictable shape. If the output is read by a person, fair is closer to what that person experiences. Both are always reported.

### 2026-12-09: Does the format share shrink on a bigger model?

A follow-up question from [Abdullah Naseer](https://dev.to/userxnom): on the small model about 4 of the 10 points from fine-tuning were format, not correctness. Does that share stay at about four points on a bigger model, or shrink?

It shrinks to almost nothing.

| Model | Strict gain from fine-tuning | Fair gain | Format share |
|---|---|---|---|
| 0.8B | +10.0 | +5.8 | about 4.2 points |
| 4B | +3.8 | +3.5 | about 0.3 points |

The untrained models show why. The fair ruler lifted the untrained 0.8B by 6.8 points and the untrained 4B by only 2.6. The small model wrote right answers in the wrong shape; the bigger model already wrote them in roughly the expected shape, so fine-tuning had little format left to teach it.

**Takeaway:** part of what fine-tuning does for a small model is teach it to follow the expected output format. A bigger model largely arrives with that skill.

### 2026-12-11: Every headline number needs a floor beside it

A reader's story about a model that scored well without seeing its input prompted a check here. Two answers that never read the question score 5.9% (strict) and 17.0% (fair). Neither number was known before. A score means little until you know what scoring nothing-in-particular gets.

### 2026-12-11: A more generous metric is easier to game

The fair ruler was built to stop punishing right answers with an extra column. The same generosity gives 17% to "return the whole table". Every metric rewards something other than what you meant; a no-signal baseline is a quick way to find out what.

### 2026-12-11: The fixed-and-broken count has a name

The comparison used since Step 06 (count questions fixed and broken, then ask how likely that split is by chance) is the exact form of **McNemar's test**. [senanurcetin](https://dev.to/senanurcetin) pointed this out, and also why it is more sensitive than comparing two accuracies: questions that both models get right, or both get wrong, say nothing about which model is better. Only the questions where they differ carry information.

---

[← Previous: Step 11: An even bigger model](../11_bigger_model_9b/STEP_11_EVEN_BIGGER_MODEL.md) | [Home](../README.md) | [Next: Step 13: Let the model think first →](../13_thinking/STEP_13_THINKING.md)
