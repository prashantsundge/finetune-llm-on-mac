[← Previous: Step 16: A bigger library of examples](../16_bigger_library/STEP_16_BIGGER_LIBRARY.md) | [Home](../README.md) | [Next: Step 18: The bigger model with retrieved examples →](../18_bigger_model_with_examples/STEP_18_BIGGER_MODEL_WITH_EXAMPLES.md)

# Step 17: Train on five times more data

> **Reading order:** document 19 of 22. Start at the [Home page](../README.md) if you arrived here first.

**Part 2, lever 7.**

**Goal:** fine-tune the 4B model on 10,000 examples instead of 2,000 and see whether more training data gives better SQL.

**Result:** it did not. On the test set the two models are level: **76.0%** for the 10,000-example model against **75.2%** for the 2,000-example model, a gap too small to tell from luck. Training took five times as long. This step also contains the clearest case in the project of a comparison that looked like a loss and turned out to be nothing.

| Model | Validation (strict / fair) | Test (strict / fair) |
|---|---|---|
| 4B fine-tuned on 2,000 examples (Part 1 result) | 78.0% / 80.3% | 75.2% / 77.4% |
| 4B fine-tuned on 10,000 examples | 76.1% / 79.3% | 76.0% / 78.8% |

Read the two columns separately. Validation says the new model is worse. The test set says it is the same or a touch better. Section 6 explains why they disagree and which one to believe.

---

## 1. The idea in simple words

A student who has practised 2,000 maths problems sits an exam. Would the same student do better after practising 10,000? It feels obvious that the answer is yes. "More data" is the most common advice in machine learning.

Step 16 gave a reason to hope. Showing the model three examples from a library of 56,623 helped, which suggested the extra examples hold something the model has not learned yet. This step tests whether training on them works as well as showing them.

## 2. Hypothesis and prediction

- **Hypothesis:** more training examples teach the model more patterns, so it answers more questions correctly.
- **Prediction (written before the run):** a modest gain, largest on the harder question types (joins and subqueries).
- **The one change:** the training set, from 2,000 examples to 10,000. Training length grows with it so each example is still seen once.

The prediction was wrong. It is recorded here unchanged.

## 3. Building the bigger training set

File: [`build_train_set.py`](build_train_set.py)

```bash
python 17_more_data/build_train_set.py
```

```
library examples:            56,623
removed as near-copies:      7
written to 17_more_data/data/train.jsonl: 10,000
```

What the script does, in order:

| Part of the code | What it does | Why |
|---|---|---|
| `normalise(question)` | Makes the question lowercase, removes punctuation, squeezes repeated spaces | So that "What is the total?" and "what is the total" count as the same question |
| the `held` set | Collects the normalised text of every validation and test question | These are the exam questions. Nothing like them may enter training. |
| the loop over `LIBRARY` | Reads the 56,623-example library from Step 16 and drops any example whose normalised question is in `held` | Removes near-copies of exam questions. Step 16 found that exact-match filtering lets a few through. |
| `random.Random(SEED).shuffle(kept)` | Shuffles the remaining examples with a fixed seed (42) | A random sample, and the same one every time the script runs |
| `kept[:N_TRAIN]` | Takes the first 10,000 | The new training set |
| `shutil.copy(... "valid.jsonl" ...)` | Copies the validation file unchanged | The training tool expects `train.jsonl` and `valid.jsonl` in one folder |

**New idea: a leak filter that normalises text.** A leak is exam material getting into the practice material. If it happens, the score goes up for the wrong reason: the model has seen the answer. The filter in Step 16 compared questions letter for letter, and missed copies that differed by a full stop. This one compares after cleaning the text, and found 7 more.

## 4. The training recipe: one thing changed

File: [`qlora_4b_10k.yaml`](qlora_4b_10k.yaml)

Everything is the same as the Step 07 recipe except these lines:

| Setting | Step 07 | Step 17 | Why it changed |
|---|---|---|---|
| `data` | `03_dataset/data` (2,000 examples) | `17_more_data/data` (10,000 examples) | This is the experiment |
| `iters` | 2,000 | 10,000 | One training step reads one example. 10,000 steps means every example is read once, the same as before. |
| `steps_per_eval` | 500 | 1,000 | Check the validation loss less often, because the run is longer |
| `save_every` | 500 | 2,000 | Save a checkpoint less often, because the run is longer |
| `adapter_path` | `07_bigger_model/adapters_4b` | `17_more_data/adapters_4b_10k` | So the old adapter is not overwritten |

The model, the adapter size (rank 8, 4 layers, 2 million trainable numbers, 0.048% of the model), the learning rate and the seed are untouched. If the score changes, the data is the only suspect.

**Why training length had to grow.** If the steps had stayed at 2,000, the model would have read only 2,000 of the 10,000 examples and the experiment would have tested nothing. "More data" always means "more training time" as well. That cost belongs in the verdict.

```bash
caffeinate -i mlx_lm.lora --config 17_more_data/qlora_4b_10k.yaml 2>&1 | tee 17_more_data/qlora_4b_10k_log.txt
```

Time taken: 1 hour 42 minutes.

## 5. What validation said

### The loss looked excellent

Validation loss is the training tool's own measure of how surprised the model is by the correct answers. Lower is better.

| Step | 1 | 1,000 | 2,000 | 4,000 | 6,000 | 8,000 | 9,000 | 10,000 |
|---|---|---|---|---|---|---|---|---|
| Validation loss | 0.871 | 0.129 | 0.216 | 0.218 | 0.174 | 0.159 | 0.126 | **0.124** |

0.124 is the lowest validation loss of the whole project. The Step 07 checkpoint that became the Part 1 model had a loss of 0.230.

### The accuracy did not agree

Three checkpoints, scored on the 1,000 validation questions by running the SQL:

| Checkpoint | Strict | Fair | Fixed / broken against the 2,000-example model | p-value |
|---|---|---|---|---|
| 2,000-example model (reference) | 78.0% | 80.3% | | |
| 10,000 examples, step 6,000 | 75.1% | 77.9% | 28 / 57 | 0.002 |
| 10,000 examples, step 8,000 | 76.4% | 78.6% | 23 / 39 | 0.056 |
| 10,000 examples, step 10,000 | 76.1% | 79.3% | 27 / 46 | 0.034 |

Taken at face value this says more data made the model **worse**, and the p-values say it is not luck. Joins and subqueries, where a gain was predicted, looked hit hardest:

| Question type (validation) | Trained on 2,000 | Trained on 10,000 |
|---|---|---|
| Basic SQL | 88.1% | 86.7% |
| Aggregation | 70.4% | 70.9% |
| Single join | 73.1% | 65.7% |
| Subqueries | 72.1% | 60.5% |

It would have been easy to stop here and write "more data hurts". That would have been wrong.

## 6. Why that comparison was unfair

The 78.0% model was not an ordinary checkpoint. In Step 07, four checkpoints were scored on this same validation set and the best was kept:

| Step 07 run | Step 1,000 | Step 2,000 | Step 3,000 | Step 4,000 |
|---|---|---|---|---|
| Validation | 74.8% | **78.0%** | 73.2% | 77.0% |

Two students sit the same quiz. The first takes it four times and reports the best mark. The second takes it once. The first one's mark is higher, and it tells you nothing about who knows more. Part of that best mark is skill, part is a good day.

This is the **winner's curse** from Step 07: a score that was used to pick a winner is too high for that winner. The 78.0% is partly the model being good and partly these 1,000 questions happening to suit that checkpoint. Its own test score showed this at the time: 75.2%.

Look again at the numbers with that in mind. The new model's three checkpoints scored 75.1%, 76.4% and 76.1%. The old run's four checkpoints scored between 73.2% and 78.0%. The new model sits in the middle of the old model's own range. It was being compared with the old model's personal best, on the questions that personal best was set on.

**The p-values were not lying, and they were still misleading.** A p-value answers "could this gap be luck in which questions were drawn?" It cannot see that one side was hand-picked on those exact questions. A sign test assumes a fair race. This was not one.

## 7. The fair comparison: the test set

The test set is neutral ground. Neither model was chosen with it.

To avoid picking a winner a second time, the checkpoint was named **before** looking at any test score: step 10,000, the end of training. This is called a **pre-declared choice**. Choosing after seeing the scores would repeat the mistake this section is fixing.

```bash
caffeinate -i python 05_lora_finetune/evaluate_mlx.py --name qlora4b_10k_test --model mlx-community/Qwen3.5-4B-8bit --adapter-path 17_more_data/ckpt_4b_10k_10000

python 06_experiments/compare_runs.py 05_lora_finetune/results/final_big_test.json 05_lora_finetune/results/qlora4b_10k_test.json
```

| Test set, 1,000 questions | Trained on 2,000 | Trained on 10,000 | Fixed / broken | p-value |
|---|---|---|---|---|
| Strict | 75.2% | 76.0% | 41 / 33 | 0.42 |
| Fair | 77.4% | 78.8% | 43 / 29 | 0.13 |

The new model answered 41 questions the old one got wrong and lost 33 the old one got right. A split of 41 against 33 is what two equally good models produce all the time. **No difference that this test can detect.**

The "collapse" on joins and subqueries is gone too:

| Question type (test) | Trained on 2,000 | Trained on 10,000 |
|---|---|---|
| Basic SQL (541 questions) | 87.2% | 86.9% |
| Aggregation (227) | 67.8% | 70.9% |
| Single join (140) | 67.1% | 66.4% |
| Subqueries (36) | 52.8% | 55.6% |
| Multiple joins (13) | 8 of 13 | 9 of 13 |
| Window functions (36) | 4 of 36 | 4 of 36 |
| Set operations (7) | 1 of 7 | 3 of 7 |

On validation, subqueries fell from 72.1% to 60.5%. That is 31 correct against 26, out of 43 questions. Five questions made a 12-point swing. Small groups produce large percentages from very little.

## 8. Verdict

| Question | Answer |
|---|---|
| Did five times more data improve the model? | Not measurably. +0.8 points strict on the test set, well inside what luck produces. |
| Did it make the model worse, as validation suggested? | No. That was the winner's curse. |
| What did it cost? | 1 hour 42 minutes of training, and a 7.4 MB training file instead of 1.5 MB. |
| Which model does the project keep? | The 2,000-example model. With no evidence of a difference, the cheaper and simpler one wins. |

An honest limit: with 1,000 questions, this test reliably sees gaps of roughly 3 points or more. A true gain of 1 point from more data could exist and would be invisible here. What can be said is that if there is a gain, it is small.

## 9. Why did more data not help?

The experiment shows that it did not help. It does not show why. These are possible reasons, none of them tested here:

1. **The questions follow a small number of patterns.** This dataset was written by a machine. If 2,000 examples already cover the patterns, the next 8,000 repeat them. Reading the same kind of problem a fifth time teaches little.
2. **The adapter is small.** Only 2 million numbers are trained, in 4 of the model's layers. A small notebook fills up. More data may need a bigger adapter (higher rank, more layers) before it can be used. Step 06 tried more layers on the small model with 2,000 examples and found nothing, so this is not certain either.
3. **The remaining mistakes are not knowledge gaps.** Step 10 found many failures were unclear questions, or answers that were right but laid out differently from the answer key. More practice does not fix an exam question that can be read two ways.
4. **The model already knew SQL.** The untrained 4B model scores 73.1%. Fine-tuning mostly teaches it this dataset's habits, and habits are learned quickly.

**Then why did the same examples help in Step 16?** There the model was shown the three examples most like the question at the moment of answering, with the tables and the SQL in front of it. Here the examples were blended into 2 million numbers during training, and specific details did not survive. For this model and this dataset, looking something up beat having studied it.

## 10. What this means for a real project

- **"Get more data" is a hypothesis, to be tested like any other.** It cost five times the training time here and bought nothing measurable.
- **Run a small version first.** Before labelling or buying 10,000 examples, train on 500, 1,000 and 2,000 and plot the scores. If the line has gone flat, more of the same data will not lift it.
- **More of the same is different from more of what is missing.** Random extra examples did nothing. Examples aimed at the failures (window functions score 4 of 36) might. That is a separate experiment.
- **Keep one set of questions that no decision has ever touched.** Without the test set this step would have reported a loss that did not exist.

## 11. Key concepts

| Term | Meaning |
|---|---|
| **Winner's curse (selection bias)** | The best of several tries looks better than it really is, on the data used to pick it |
| **Pre-declared choice** | Deciding which version will be tested before seeing any result, so the result cannot influence the choice |
| **Neutral ground** | Data that neither side of a comparison was tuned or chosen on |
| **Saturation** | The point where extra training data no longer improves the score |
| **Leak filter** | A check that removes exam questions, and close copies of them, from the training data |
| **Text normalisation** | Cleaning text (lowercase, no punctuation) so that trivial differences do not hide a match |
| **Data scaling experiment** | Training on different amounts of data to see how the score responds |

## 12. Lessons learned (append-only log)

### 2026-12-15: The lowest loss of the project bought nothing

Validation loss fell to 0.124, against 0.230 for the checkpoint the project had been using. On the test set the two models are level. Loss and accuracy have disagreed before in this project (Steps 05, 06 and 07). This is the widest gap yet. Loss measures how closely the model's wording matches the answer key. Accuracy measures whether the query returns the right rows. Only the second matters to a user.

### 2026-12-15: A selected baseline makes every challenger look bad

The 2,000-example model was the best of four checkpoints on the validation set. Anything compared with it on that same set starts behind. The fix is to compare on data that neither side was chosen on, and to name the challenger's checkpoint in advance.

### 2026-12-15: A small p-value does not prove the race was fair

The validation comparison gave p = 0.034 and p = 0.002. Both were arithmetically correct and both pointed at a conclusion the test set did not support. A significance test checks for luck in the draw of questions. It does not check whether one side had an advantage built in.

### 2026-12-15: Twelve points can be five questions

Subqueries dropped from 72.1% to 60.5% on validation, which looked like damage. The group has 43 questions; the change was 31 correct to 26. On the test set the same category went slightly up. Any percentage should be read next to the number of questions behind it.

### 2026-12-15: The loss check itself is noisy

The training tool measures validation loss on 50 questions each time, not all 1,000. The readings went 0.129, 0.216, 0.199, 0.218, 0.175 across the first half of training. That is bounce from a small sample, the same problem as the 200-question test set in Step 05.

### 2026-12-15: A wrong prediction, kept on the page

A modest gain was predicted, largest on joins and subqueries. There was none. Step 16's result had been read as a sign that more training data would help; it was a sign that showing examples helps, which is a different thing. The prediction in section 2 stays as written.

### 2026-12-15: The step that almost ended one run too early

After the three validation scores, the natural write-up was "more data hurts". One further 15-minute run on the test set reversed that. When a result is surprising, the first question should be whether the comparison is fair, before any attempt to explain it.

---

[← Previous: Step 16: A bigger library of examples](../16_bigger_library/STEP_16_BIGGER_LIBRARY.md) | [Home](../README.md) | [Next: Step 18: The bigger model with retrieved examples →](../18_bigger_model_with_examples/STEP_18_BIGGER_MODEL_WITH_EXAMPLES.md)
