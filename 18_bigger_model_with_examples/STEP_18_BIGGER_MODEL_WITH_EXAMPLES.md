[← Previous: Step 17: Train on five times more data](../17_more_data/STEP_17_TRAIN_ON_MORE_DATA.md) | [Home](../README.md) | [Next: Step 19: Search by meaning (embeddings) →](../19_embedding_search/STEP_19_EMBEDDING_SEARCH.md)

# Step 18: The bigger model with retrieved examples

> **Reading order:** document 20 of 21. Start at the [Home page](../README.md) if you arrived here first.

**Part 3, question 1.**

**Goal:** give the untrained 9B model the same three retrieved examples that helped the 4B model, and see whether the two things known to help add up.

**Result:** the highest numbers of the project, **81.1% on validation and 78.9% on the test set**, with no training at all. But the lead over the previous best (the fine-tuned 4B model with examples) is too small to tell from luck. The honest verdict is a tie, reached by a different route.

| Setup | Validation (strict / fair) | Test (strict / fair) |
|---|---|---|
| 4B, fine-tuned + 3 examples (best of Part 2) | 80.7% / 82.3% | 77.7% / 80.2% |
| **9B, untrained + 3 examples** | **81.1% / 83.0%** | **78.9% / 81.8%** |

---

## 1. The idea in simple words

Two things have helped so far:

- **A bigger brain.** The 9B model has more than twice the parameters of the 4B model (Step 11).
- **An open book.** Showing the model three solved examples that look like the question (Steps 15 and 16).

Until now only the 4B model got the open book. This step hands it to the 9B model.

Nothing is trained and no new code is written. The script from Step 15 is run with a different model name.

**Why this is not obvious.** Two helpful things do not always add up. If a tutor and a textbook both teach you the same ten facts, having both is no better than having one. Gains add up only when each lever fixes different mistakes.

## 2. Hypothesis and prediction

- **Hypothesis:** the examples helped the untrained 4B model a lot (74.2% → 79.4%), so they will help the 9B model too.
- **Prediction (written before the run):** 80 to 82% on validation, about level with the best setup so far (80.7%). A tie, not a new record, because the 9B model was only a little better than the 4B model to begin with.
- **The one change:** the model, from 4B to 9B. The library, the search and the number of examples stay the same.

## 3. Running it

```bash
caffeinate -i python 15_few_shot/evaluate_few_shot.py --name biglib3_base9b_valid --model mlx-community/Qwen3.5-9B-8bit --library 16_bigger_library/library.jsonl && \
caffeinate -i python 15_few_shot/evaluate_few_shot.py --name biglib3_base9b_test --model mlx-community/Qwen3.5-9B-8bit --library 16_bigger_library/library.jsonl --data 03_dataset/data/test_eval.jsonl
```

| Part of the command | Meaning |
|---|---|
| `--model mlx-community/Qwen3.5-9B-8bit` | The 9B model, stored with 8-bit numbers to save memory |
| no `--adapter-path` | No fine-tuned adapter is loaded. The model is used as downloaded. |
| `--library 16_bigger_library/library.jsonl` | Search the 56,623 solved examples from Step 16 |
| `--data ...test_eval.jsonl` | The second run uses the test questions. Without it the script uses validation. |
| `&&` | Run the second command only if the first one finished without an error |

**Why both sets were run in one go.** Step 17 warned against choosing a winner on the validation set and then quoting its validation score. Here there is nothing to choose: one setup, decided in advance. Running the test set straight away is safe.

## 4. Results

### Did the examples help the 9B model?

Yes, clearly.

| Validation, 1,000 questions | Strict | Fair | Fixed / broken | p-value |
|---|---|---|---|---|
| 9B, untrained, no examples | 76.9% | 79.3% | | |
| 9B, untrained + 3 examples | 81.1% | 83.0% | 67 / 25 | below 0.001 |

The gain is 4.2 points. For the 4B model the same examples were worth 5.2 points. The bigger model gains a little less from the open book, which fits the idea that it already knew a little more.

### Is it better than the 4B model with the same examples?

| Compared with | Set | Strict | Fixed / broken (strict) | p-value | Fixed / broken (fair) | p-value |
|---|---|---|---|---|---|---|
| 4B untrained + examples (79.4%) | Validation | 81.1% | 44 / 27 | 0.06 | 40 / 19 | 0.009 |
| 4B fine-tuned + examples (80.7%) | Validation | 81.1% | 43 / 39 | 0.74 | 38 / 31 | 0.47 |
| 4B fine-tuned + examples (77.7%) | Test | 78.9% | 51 / 39 | 0.25 | 52 / 36 | 0.11 |

Reading the three rows:

- Against the **untrained 4B** with examples: probably better. Strict scoring just misses the usual line (p = 0.06), fair scoring passes it.
- Against the **fine-tuned 4B** with examples, the best of Part 2: **no difference that can be shown**, on either set. On the test set it fixed 51 questions and broke 39. Two equally good models produce a split like that often.

The number is the highest in the project. The lead is not proven. Both sentences are true and both belong in the report.

### By question type (test set)

| Question type | 4B fine-tuned + examples | 9B untrained + examples |
|---|---|---|
| Basic SQL (541) | 473 | 474 |
| Aggregation (227) | 160 | 162 |
| Single join (140) | 101 | 104 |
| Subqueries (36) | 22 | 27 |
| Window functions (36) | 8 | 6 |
| Multiple joins (13) | 8 | 10 |
| Set operations (7) | 5 | 6 |

Almost level everywhere. No single type explains the 12-question gap, and with groups this small none of these differences should be trusted alone (the Step 17 lesson).

## 5. What it cost

| | 4B fine-tuned + examples | 9B untrained + examples |
|---|---|---|
| Training needed | Yes, once (about 20 minutes plus setup) | None |
| Time for 1,000 questions | 10.7 minutes | 15.8 minutes |
| Memory | Less: the 4B model is under half the size of the 9B model (not measured separately in this step) | Model memory peaked at 11.4 GB; whole-system memory peaked at 25.4 GB of 36 GB with other apps open |
| Files to keep | Model + 8 MB adapter + library | Bigger model + library |

Memory was recorded with [`monitor.py`](../00_system_baseline/monitor.py) from Step 00, sampled every 5 seconds for the whole run. Swap stayed at zero, so the Mac never ran short.

**Which one would you choose?**

- **The 9B setup** if you never want to train anything and have the memory. Swap the model file, keep the library, done.
- **The 4B setup** if memory or speed matters. It answers about 1.5 times faster and needs less memory, at the price of one training run.

Same accuracy, different bills. This is a common ending for an engineering comparison, and it is a useful one: it means the choice can be made on cost alone.

## 6. What this says about the whole project

Line up the test-set scores:

| Setup | Test (strict) |
|---|---|
| 4B, untrained | 73.1% |
| 4B, fine-tuned | 75.2% |
| 4B, fine-tuned + examples | 77.7% |
| 9B, untrained + examples | 78.9% |

Two different routes (fine-tune a mid-size model and add examples, or take a bigger model and add examples) end within about a point of each other, near 78 to 79%. When different levers all stop at the same place, the wall is probably not the model. Step 10 pointed at the likely cause: questions that can be read two ways, and an answer key that accepts only one layout. That remains a guess until the failures are reviewed by hand.

**Not tested:** a *fine-tuned* 9B model with examples. Fine-tuning added about 1 point on top of examples for the 4B model (validation 79.4% → 80.7%), so the expected gain is small, and training the 9B model needs far more memory than the 4B run that already had to be squeezed in Step 07.

## 7. Key concepts

| Term | Meaning |
|---|---|
| **Stacking levers** | Using two improvements together and checking whether their gains add up |
| **Overlapping gains** | Two improvements that fix the same mistakes, so having both adds little |
| **Statistical tie** | Two scores whose gap is small enough to be luck. Neither can be called better. |
| **Cost-based choice** | Choosing between equally accurate options by memory, speed and effort |
| **Training-free pipeline** | A system built only from a downloaded model, a library and a search, with no fine-tuning |

## 8. Lessons learned (append-only log)

### 2026-12-15: The highest score is not the same as the best model

81.1% and 78.9% are the top numbers in this repo. Against the previous best they come with 43 fixed / 39 broken and 51 fixed / 39 broken. Reporting "new best" without those counts would claim more than was measured.

### 2026-12-15: A prediction that held, for once

The prediction was a tie at 80 to 82% on validation. The result was 81.1%. After wrong predictions on layers, longer training, thinking and more data, this one was right. The reasoning that worked: look at how much each lever was worth alone, and expect less than the sum.

### 2026-12-15: No training, same result

A downloaded 9B model plus a searchable library matches a fine-tuned 4B model plus the same library. For someone starting a similar task, the cheapest first experiment is retrieval with the largest model that fits, before any fine-tuning.

### 2026-12-15: Equal accuracy turns the question into one about cost

Once two setups tie, the useful comparison is memory, speed and maintenance. The 4B setup is 1.5 times faster and lighter on memory; the 9B setup needs no training run to maintain.

### 2026-12-15: Different routes, one ceiling

Fine-tuning, a bigger model and retrieved examples, in different combinations, all arrive near 78 to 79% on the test set. That pattern suggests the remaining errors are not something a stronger model fixes. It is a hint about where to look next (the questions and the answer key), not a proof.

### 2026-12-15: Measure the heavy run

Recording memory during the 9B run took one extra terminal. It turned "the 9B model needs more memory" into "11.4 GB for the model, no swap on a 36 GB machine", which is what a reader with a 16 GB or 24 GB Mac needs to know.

---

[← Previous: Step 17: Train on five times more data](../17_more_data/STEP_17_TRAIN_ON_MORE_DATA.md) | [Home](../README.md) | [Next: Step 19: Search by meaning (embeddings) →](../19_embedding_search/STEP_19_EMBEDDING_SEARCH.md)
