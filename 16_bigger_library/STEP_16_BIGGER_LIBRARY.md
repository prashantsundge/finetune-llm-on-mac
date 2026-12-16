[← Previous: Step 15: Show the model similar solved examples](../15_few_shot/STEP_15_FEW_SHOT.md) | [Home](../README.md) | [Next: Step 17: Train on five times more data →](../17_more_data/STEP_17_TRAIN_ON_MORE_DATA.md)

# Step 16: A bigger library of examples

> **Reading order:** document 18 of 22. Start at the [Home page](../README.md) if you arrived here first.

**Part 2, lever 6.**

**Goal:** search 56,623 solved examples instead of 2,000 when choosing what to show the model, and see whether closer matches give better answers.

**Result:** the best score of the project so far. The fine-tuned 4B model with three examples from the big library reaches **80.7%** on validation, up from 78.0% for the fine-tuned model alone, and **77.7% on the test set**, up from 75.2%. The gain is real on both, and a check shows it does not come from near-copies of the questions.

| Configuration | Strict | Fair |
|---|---|---|
| 4B fine-tuned, no examples (Part 1 result) | 78.0% | 80.3% |
| 4B fine-tuned + 3 examples from 2,000 | 78.8% | 81.0% |
| **4B fine-tuned + 3 examples from 56,623** | **80.7%** | **82.3%** |

---

## 1. The idea in simple words

In Step 15 the model was shown the three most similar examples out of 2,000. The dataset holds 100,000. Searching more examples is like moving from one bookshelf to a whole library: you are far more likely to find a worked example close to your problem.

Nothing is trained. Only the collection being searched changes.

This is also a cheap test of the "more data" idea. If more examples help when searched, that is evidence that more data carries useful information the model does not yet have.

## 2. Hypothesis and prediction

- **Hypothesis:** a bigger library gives closer matches, and closer matches give better answers.
- **Prediction:** a gain for the untrained model, and this time for the fine-tuned model too, because the new examples are ones it has never seen.
- **The one change:** the library, from 2,000 examples to all usable ones.

## 3. Building the library without leaking answers

File: [`build_library.py`](build_library.py)

```bash
python 16_bigger_library/build_library.py
```

The 1,000 validation questions were originally drawn from this same pool of 100,000. Left in the library, they would hand the model its own exam answers. So the builder removes every validation and test question, checking both the record ID and the question text.

| Part | What it does |
|---|---|
| `from prepare_data import keep, to_chat` | Reuses the Step 03 quality filter and formatter. The library is cleaned by exactly the same rules as the training data. One copy of the logic, used twice. |
| `held_ids`, `held_questions` | Everything the model is tested on. Any candidate matching either is removed. |
| `keep(row)` | A `SELECT` query that runs in SQLite and returns at least one row |

**Result: 56,623 examples**, 43 MB. A little over half of the 100,000 passed the filter. The file is rebuilt by the script, so it is kept out of git.

The evaluation script gained a `--library` option and now records, for each question, how similar the best example was (`best_similarity`, from 0 to 1).

## 4. Result on 1,000 validation questions

| Configuration | Strict | Fair | Invalid SQL |
|---|---|---|---|
| 4B untrained, no examples | 74.2% | 76.8% | 25 |
| 4B untrained + 3 from 2,000 | 77.8% | 80.0% | 22 |
| 4B untrained + 3 from 56,623 | 79.4% | 80.9% | 22 |
| 4B fine-tuned, no examples | 78.0% | 80.3% | 12 |
| 4B fine-tuned + 3 from 2,000 | 78.8% | 81.0% | 6 |
| **4B fine-tuned + 3 from 56,623** | **80.7%** | **82.3%** | 17 |

| Comparison | Fixed | Broken | p-value | Verdict |
|---|---|---|---|---|
| Fine-tuned: no examples → big library | 64 | 37 | 0.009 | **real gain** |
| Untrained: no examples → big library | 81 | 29 | below 0.001 | **real gain** |
| Fine-tuned: small library → big library | 59 | 40 | 0.07 | suggestive, not proven |
| Untrained: small library → big library | 52 | 36 | 0.11 | suggestive, not proven |

### How to read these

- **Against no examples, the big library is a clear, real gain** for both models.
- **Against the small library, the big one is ahead by about 1.6 to 1.9 points** on both models, but neither comparison alone reaches the usual 0.05 line. Two independent models both moving the same way by a similar amount is more convincing than either alone, yet the careful statement is "probably better, not proven".
- **The prediction held:** unlike Step 15, the fine-tuned model gained this time. The examples it was shown were new to it.

## 5. The leak check: are near-copies doing the work?

This dataset was written by a model, so some questions are near-copies of each other. Even after removing exact matches, the search found a few examples that are the validation question with only the punctuation changed:

| Validation question | Best example found |
|---|---|
| What is the average length of songs in the Pop genre? | What is the average length of songs in the 'pop' genre? |
| Find the average donation amount for each program? | Find the average donation amount for each program. |

If the gain came from handing the model near-identical questions with their answers, it would be a trick of this dataset and not a real improvement. So the questions were split by how similar their best example was, and the fine-tuned model was compared with and without the big library in each group.

| Similarity of best example | Questions | No examples | Big library | Fixed / broken |
|---|---|---|---|---|
| Below 0.7 (loosely related) | 445 | 76.2% | 78.9% | 26 / 14 |
| 0.7 to 0.9 (clearly related) | 445 | 78.2% | 82.2% | 35 / 17 |
| 0.9 and above (near-copies) | 110 | 84.5% | 81.8% | 3 / 6 |

**The near-copies did not help at all.** In that group the score went *down* slightly. The whole gain comes from the other two groups.

Removing the 110 near-copy questions entirely and comparing on the remaining 890: 77.2% without examples, 80.6% with the big library, 61 fixed and 31 broken, p = 0.002. **The gain is real and does not depend on near-copies.**

### Why near-copies did not help

A near-copy has the same *question wording*, but it was written for a *different database*: different table names, different columns. The example's SQL is a correct answer to the same words about another schema. That is at best no help and at worst a distraction, since the model may copy a column name that does not exist in its own schema.

The most useful examples turned out to be the clearly related ones (0.7 to 0.9): similar enough to show the right kind of query, different enough that the model still has to read its own schema.

## 6. What this says

- **More examples carry real information.** The fine-tuned model had learned everything it could from 2,000 examples. Showing it relevant examples from a pool 28 times larger still fixed 64 questions.
- **Retrieval and fine-tuning now add up.** In Step 15 they overlapped, because both used the same 2,000 examples. Here the library has information the fine-tune never saw, so the two combine: 78.0% from fine-tuning, 80.7% with the big library on top.
- **The untrained model with the big library (79.4%) now beats the fine-tuned model with no examples (78.0%).** With enough good examples to search, retrieval alone outperformed training.
- **It suggests training on more data would help too.** If 56,000 examples are worth this much when searched, they probably hold lessons worth learning permanently. That is the next lever.

## 7. Confirmed on the test set

Every number above is a validation score, and by this point several choices had been made using validation. So the best configuration was run once on the 1,000 test questions, which it had never touched. The library builder had already removed every test question.

```bash
caffeinate -i python 15_few_shot/evaluate_few_shot.py --name biglib3_qlora4b_test \
    --model mlx-community/Qwen3.5-4B-8bit --library 16_bigger_library/library.jsonl \
    --adapter-path 07_bigger_model/final_adapter_big --data 03_dataset/data/test_eval.jsonl
```

### The whole project on the test set

| Configuration | Strict | Fair |
|---|---|---|
| 0.8B, untrained | 55.3% | 61.2% |
| 0.8B, fine-tuned | 63.2% | 65.3% |
| 4B, untrained | 73.1% | 75.7% |
| 4B, fine-tuned (end of Part 1) | 75.2% | 77.4% |
| **4B, fine-tuned + 3 examples from the big library** | **77.7%** | **80.2%** |

Against the fine-tuned model alone: 66 questions fixed, 41 broken, p = 0.02. **A real gain of 2.5 points, confirmed on unseen questions.**

| Question type | Questions | Fine-tuned | + big library |
|---|---|---|---|
| Basic SQL | 541 | 87.2% | 87.4% |
| Aggregation | 227 | 67.8% | 70.5% |
| Single join | 140 | 67.1% | 72.1% |
| Subqueries | 36 | 52.8% | 61.1% |
| Window functions | 36 | 11.1% | 22.2% |

The gain is on the harder question types. Basic SQL, already at 87%, did not move.

### Validation predicted the gain, and overstated the level

| | Validation | Test |
|---|---|---|
| Fine-tuned alone | 78.0% | 75.2% |
| + big library | 80.7% | 77.7% |
| **Gain** | **+2.7** | **+2.5** |

The test scores are about 3 points lower than validation for both configurations. That is the same gap seen in Step 07, and it comes from choosing the fine-tuned checkpoint by its validation score. But the *gain* from the library is almost identical on both sets, which is the best evidence that it is a real effect and not a lucky fit to the validation questions.

### The leak check, repeated on the test set

115 test questions had a near-copy as their best example. Removing them and comparing on the other 885: 74.9% without examples, 77.3% with the big library, 59 fixed and 38 broken, p = 0.04. **The gain holds without the near-copies here too.**

## 8. Costs and limits

- **The library must be kept and searched at answer time.** 43 MB here; loading it takes a few seconds and each search a few hundredths of a second.
- **Prompts are about three times longer**, as in Step 15.
- **Word matching is still crude.** It finds the right subject, not necessarily the right kind of query. A meaning-based search (embeddings) might do better.

## 9. Key concepts

| Term | Meaning |
|---|---|
| **Example library (knowledge base)** | The collection of solved examples that is searched |
| **Near-duplicate** | Two items that are almost the same, differing in a word or punctuation |
| **Data contamination** | Test material, or close copies of it, reaching the model through training or the prompt |
| **Stratified analysis** | Splitting results into groups by some property and checking the effect in each group |
| **Ablation** | Removing one part to see how much it was contributing. Here: removing the near-copy questions. |

## 10. Lessons learned (append-only log)

### 2026-12-12: Check for the boring explanation before celebrating

A jump to 80.7% from a library that shares an origin with the test questions has an obvious dull explanation: leaked near-copies. Splitting the results by similarity took a few minutes and ruled it out. The gain is more believable for having been attacked.

### 2026-12-12: The check found something unexpected

Near-copies were expected to help, perhaps too much. They did not help at all, because the same question about a different database has a different answer. The most similar example is not automatically the most useful one.

### 2026-12-12: Exact-match filtering misses near-copies

The builder removed validation questions by ID and by exact text. Ten near-identical questions still got through, differing only in quotation marks or a full stop. For serious use, a leak filter should normalise punctuation, or remove anything above a similarity threshold.

### 2026-12-12: "Not significant" twice in the same direction

Big library against small library gave p = 0.07 on one model and p = 0.11 on the other. Neither passes the usual line. But both moved the same way by a similar amount. The careful wording is "probably better, not proven", which is different from both "better" and "no difference".

### 2026-12-12: Reusing code kept the library consistent

The library was filtered with the same `keep()` function as the training data, imported from Step 03 instead of copied. Had the rule been retyped, a small difference could have crept in and nobody would have noticed.

### 2026-12-12: The size of a gain travels better than the level of a score

Validation said 80.7%; the test set said 77.7%. Validation said the library was worth +2.7; the test set said +2.5. The absolute level dropped, as expected after choosing by validation. The difference between two configurations held almost exactly. When reporting from validation data, differences are more trustworthy than levels.

### 2026-12-16: A reader's check: is the answer itself sitting in the library?

Suggested by [HAOHAOnovai](https://dev.to/aiapikey) on dev.to: the leak check in section 5 compared question text only. A stricter check also compares the reference SQL. If a question's own answer is in the library and gets retrieved, part of the score is a lookup.

Checked on the saved results, with SQL lowercased and spacing ignored:

| | Validation | Test |
|---|---|---|
| Questions whose reference SQL appears, word for word, somewhere in the library | 13 | 18 |
| Questions where one of the 3 retrieved examples has that identical SQL | 9 | 14 |
| Gain with all 1,000 questions | 78.0% → 80.7% (64 fixed / 37 broken) | 75.2% → 77.7% (66 / 41) |
| Gain with those questions removed | 77.8% → 80.5% (64 / 37) | 74.9% → 77.5% (66 / 41) |

The fixed and broken counts do not change at all. The reason is simple: the questions with a matching answer in the library are short, common queries such as `SELECT region, COUNT(*) FROM customers GROUP BY region`, and the model already answered them correctly without any examples (9 of 9 on validation, 13 of 14 on the test set). None of the gain comes from looked-up answers.

The lesson: a leak check on question text is half a check. The answer side should be compared as well. Here it came back clean, and the result is stronger for having been tested a second way.

---

[← Previous: Step 15: Show the model similar solved examples](../15_few_shot/STEP_15_FEW_SHOT.md) | [Home](../README.md) | [Next: Step 17: Train on five times more data →](../17_more_data/STEP_17_TRAIN_ON_MORE_DATA.md)
