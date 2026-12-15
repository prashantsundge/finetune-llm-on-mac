[← Previous: Step 19: Search by meaning (embeddings)](../19_embedding_search/STEP_19_EMBEDDING_SEARCH.md) | [Home](../README.md) | This is the last step

# Step 20: A bigger adapter for the bigger dataset

> **Reading order:** document 22 of 22. Start at the [Home page](../README.md) if you arrived here first.

**Part 3, question 3. The last experiment of the course.**

**Goal:** Step 17 gave the model five times more training data and nothing improved. One possible reason was that the adapter was too small to hold what the extra data taught. This step makes the adapter four times bigger (rank 8 → rank 32) and trains on the same 10,000 examples.

**Result:** no gain. The bigger adapter scored a little lower, and on the test set it was not measurably better than the model with no training at all. The adapter's size was not what limited Step 17.

| Model | Validation (strict / fair) | Test (strict / fair) |
|---|---|---|
| 4B, no training | 74.2% / 76.8% | 73.1% / 75.7% |
| 4B, rank 8, 2,000 examples (Part 1 model) | 78.0% / 80.3% | 75.2% / 77.4% |
| 4B, rank 8, 10,000 examples (Step 17) | 76.1% / 79.3% | 76.0% / 78.8% |
| **4B, rank 32, 10,000 examples (this step)** | **75.5% / 78.4%** | **74.4% / 77.0%** |

---

## 1. The idea in simple words

### What LoRA does

A model is made of big tables of numbers called weights. One table might have 1,000 rows and 1,000 columns: a million numbers. Ordinary fine-tuning changes every number in every table, which needs far more memory than a laptop has.

LoRA leaves the big table frozen and adds two thin tables beside it:

- Table A: 1,000 rows × 8 columns
- Table B: 8 rows × 1,000 columns

Multiplying A by B gives a full 1,000 × 1,000 table of changes, but only 16,000 numbers had to be learned to make it. The model's answer is the frozen table's answer plus that change.

### What rank is

**Rank is the thin middle number**, the 8.

| Rank | Numbers learned for a 1,000 × 1,000 table | Share of the full table |
|---|---|---|
| 8 | 16,000 | 1.6% |
| 32 | 64,000 | 6.4% |
| 1,000 (full fine-tuning) | 1,000,000 | 100% |

### The notebook picture

The model is a student who owns a thick textbook (the frozen weights). The student may not rewrite the textbook. They get a small notebook for their own notes. **Rank is how many lines each page of the notebook has.**

- **Rank 8:** eight lines. Room for a few broad rules.
- **Rank 32:** thirty-two lines. Room for more detailed ones.

In Step 17 the student was given five times more practice problems and did not improve. Perhaps the notebook was full after 2,000 problems and there was nowhere to write what the other 8,000 taught. This step hands over a notebook four times bigger and the same 10,000 problems.

### The settings around rank

| Setting | What it is | Notebook picture | Value here |
|---|---|---|---|
| `rank` | Width of the thin tables | Lines per page | 8 → **32** |
| `num_layers` | How many of the model's layers get an adapter, counted from the end | How many chapters may have notes | 4, unchanged |
| `scale` | How strongly the adapter's change counts against the frozen weights | How loudly the notes speak | 5.0, unchanged |
| `dropout` | Randomly ignoring part of the adapter during training, to discourage memorising | Covering random lines while revising | 0, unchanged |

**Rank costs little memory; layers cost a lot.** The thin tables are small whatever the rank. Training has to work backwards through every layer that has an adapter, and that is what fills memory. This is why Step 05 crashed with 16 layers, and why the layer count stays at 4 here.

### Too small and too big

| | Notebook too small | Notebook too big |
|---|---|---|
| What happens | The student cannot write down all that the practice teaches | The student copies practice problems word for word |
| Name | Underfitting | Overfitting |
| Sign | More data does not help | Training loss keeps falling while validation results get worse |

## 2. Hypothesis and prediction

- **Hypothesis:** rank 8 was too small to hold what 10,000 examples teach. Rank 32 can.
- **Prediction (written before the run):** a tie, within about a point of 76%. In Step 06 doubling the layers changed nothing, and in Step 18 two different routes stopped at the same ceiling. Both suggest the remaining errors are not a capacity problem.
- **The one change:** `rank: 8` → `rank: 32` in the config.
- **The fair comparison:** the rank-8 model trained on the same 10,000 examples in Step 17, final checkpoint on both sides. Neither was picked from several, so the winner's curse from Step 17 does not apply.

## 3. The run

File: [`qlora_4b_10k_r32.yaml`](qlora_4b_10k_r32.yaml). It is the Step 17 config with two lines changed: `rank: 32` and a new `adapter_path`.

A 20-step smoke test first, to check memory before spending two hours:

```bash
mlx_lm.lora --config 20_bigger_adapter/qlora_4b_10k_r32.yaml --iters 20 --adapter-path /tmp/smoke_r32
```

Then training and both evaluations chained together:

```bash
caffeinate -i mlx_lm.lora --config 20_bigger_adapter/qlora_4b_10k_r32.yaml 2>&1 | tee 20_bigger_adapter/qlora_4b_10k_r32_log.txt && \
caffeinate -i python 05_lora_finetune/evaluate_mlx.py --name qlora4b_10k_r32_valid --model mlx-community/Qwen3.5-4B-8bit --adapter-path 20_bigger_adapter/adapters_4b_10k_r32 --data 03_dataset/data/valid_eval.jsonl && \
caffeinate -i python 05_lora_finetune/evaluate_mlx.py --name qlora4b_10k_r32_test --model mlx-community/Qwen3.5-4B-8bit --adapter-path 20_bigger_adapter/adapters_4b_10k_r32
```

| | Rank 8 (Step 17) | Rank 32 (this step) |
|---|---|---|
| Trainable parameters | 2.03 million (0.048% of the model) | 8.12 million (0.193%) |
| Adapter file | 8 MB | 32 MB |
| Training time | 1 h 42 min | 1 h 57 min |
| Final validation loss | 0.124 | 0.137 |

Exactly four times the parameters and four times the file size, as the arithmetic predicts. Speed was about the same, about 20 minutes per 2,000 steps, except for one stretch that took 39 minutes.

**That slow stretch.** The memory monitor showed the Mac using up to 7.8 GB of **swap** during the run. Swap is the Mac borrowing disk space when memory runs short, and it is far slower than real memory. Whole-system memory peaked at 27.8 GB of 36 GB, with other applications open. GPU memory, which is mostly the training job, peaked at 13.4 GB. The slow stretch lines up with the swap. Closing other applications before a long run avoids this.

## 4. Results

### Against the rank-8 model on the same data

| Set | Rank 8 | Rank 32 | Fixed / broken (strict) | p-value | Fixed / broken (fair) | p-value |
|---|---|---|---|---|---|---|
| Validation | 76.1% | 75.5% | 25 / 31 | 0.50 | 26 / 35 | 0.31 |
| Test | 76.0% | 74.4% | 17 / 33 | 0.03 | 18 / 36 | 0.02 |

The two sets do not fully agree. Validation says a tie. The test set says rank 32 is somewhat worse. Both point the same way (more broken than fixed), so the careful reading is: **no gain, and possibly a small loss.** There is no reading of these numbers in which the bigger adapter helped.

### Against the other models (test set)

| Compared with | Its score | Rank 32 | Fixed / broken | p-value | Reading |
|---|---|---|---|---|---|
| 4B, rank 8, 2,000 examples (Part 1 model) | 75.2% | 74.4% | 44 / 52 | 0.48 | no difference |
| 4B, no training | 73.1% | 74.4% | 66 / 53 | 0.27 | **no difference that can be shown** |

The second row is the uncomfortable one. After two hours of training on 10,000 examples with the largest adapter in the project, the model cannot be shown to beat the one that was simply downloaded.

### By question type (test set)

| Question type | Rank 8, 10,000 examples | Rank 32, 10,000 examples |
|---|---|---|
| Basic SQL (541) | 470 | 462 |
| Aggregation (227) | 161 | 158 |
| Single join (140) | 93 | 87 |
| Subqueries (36) | 20 | 19 |
| Window functions (36) | 4 | 5 |
| Multiple joins (13) | 9 | 10 |
| Set operations (7) | 3 | 3 |

A little lower in the large groups, level in the small ones. Window functions, the weakest type, did not move: 4 of 36 became 5 of 36. More notebook space did not teach the model the thing it is worst at.

## 5. Why did it not help? One honest complication

The answer to the question asked is clear: **the adapter being too small was not the reason more data failed in Step 17.**

Why rank 32 came out slightly *worse* is less clear, and there is a flaw in the experiment that has to be stated.

The config changed one line, the rank. But in MLX the adapter's change is multiplied by `scale` directly, whatever the rank. Many other tools divide the strength by the rank (they use `alpha / rank`), exactly so that a bigger adapter does not also become a louder one. With four times as many lines in the notebook and the same loudness per line, the notes as a whole may speak louder than before. Step 06 showed that an adapter that is too loud hurts: scale 20 scored 58.4% and scale 5 scored 61.7% on the small model.

So this run may have changed two things at once: the size of the notebook, and how loudly it speaks. That is a **confound**: a second change riding along with the one being tested, so the result cannot be pinned on either.

What can and cannot be said:

- **Can be said:** rank 32 at scale 5 on 10,000 examples is no better than rank 8, and may be slightly worse.
- **Cannot be said:** that rank 32 is worse in general. Rank 32 with a lower scale (for example 2.5) was not tested and might match or beat rank 8.

It is unlikely to change the main conclusion. All three training runs on the 4B model landed between 74% and 76% on the test set, and a different scale would need to break that pattern. But it is untested, and it is listed under open questions.

## 6. What the whole project found

Step 20 closes the course. Here is every training experiment on the 4B model, on the test set:

| Training setup | Test (strict) | Against no training (73.1%) |
|---|---|---|
| Rank 8, 2,000 examples | 75.2% | +2.1 |
| Rank 8, 10,000 examples | 76.0% | +2.9 |
| Rank 32, 10,000 examples | 74.4% | +1.3 |

And the two things that moved the score by more than training did:

| Lever | Test (strict) | Gain |
|---|---|---|
| Model size: 0.8B → 4B, no training | 55.3% → 73.1% | +17.8 |
| Retrieved examples on top of the fine-tuned 4B | 75.2% → 77.7% | +2.5 |

In plain words:

1. **Choosing the model mattered most.** Nothing else came close.
2. **Showing examples at answer time was worth as much as training,** and it needed no training.
3. **Fine-tuning a model that already knows the task gave a small gain,** and more data or a bigger adapter did not enlarge it.
4. **Fine-tuning helped the small model far more** (+7.9 points for 0.8B). Training pays best where the model knows least.
5. **Everything stopped near 78 to 79%.** When every route ends in the same place, the limit is probably in the questions and the answer key, as Step 10 first suggested.

## 7. Open questions left for readers

- Rank 32 with a lower scale, to remove the confound in section 5.
- Adapters on more layers with the 10,000 examples (needs care with memory).
- Training examples chosen for the weakest type, window functions, with a larger set of test questions for that type.
- A hand review of the failures (Step 10, section 7) to measure how many "wrong" answers are the answer key's fault.
- A realistic benchmark such as BIRD.

## 8. Key concepts

| Term | Meaning |
|---|---|
| **Rank** | The width of LoRA's two thin tables. A higher rank lets the adapter store more. |
| **Trainable parameters** | The numbers training is allowed to change. Here 0.193% of the model. |
| **Alpha / rank scaling** | The habit, in many tools, of dividing adapter strength by the rank so that a bigger adapter is not also a stronger one. MLX does not do this. |
| **Confound** | A second thing that changed along with the one being tested, so the result cannot be credited to either |
| **Capacity** | How much an adapter or model is able to learn and hold |
| **Underfitting / overfitting** | Too little room to learn the lesson / so much room that the examples are memorised |
| **Swap** | Disk space the computer borrows when memory runs short. Much slower than memory. |

## 9. Lessons learned (append-only log)

### 2026-12-15: The question was answered, and the answer was no

The hypothesis was specific: the adapter was too small for the data. The test was direct: the same data with four times the adapter. The result was no gain. A clear "no" to a clear question is a finished piece of work, and it removes one explanation for Step 17.

### 2026-12-15: "One change in the config" is not always one change in the model

Only the rank line was edited. Because MLX applies `scale` without dividing by rank, the adapter's overall strength may have changed too. The config looked like a clean experiment and the model may not have agreed. Before changing a setting, it is worth asking what else depends on it.

### 2026-12-15: This flaw was found after the run, and is reported anyway

The scale issue was noticed when trying to explain why rank 32 came out lower. It would have been tidier to leave it out. It stays in because a reader who repeats this with another tool, where strength is divided by rank, may get a different answer and should know why.

### 2026-12-15: Two test sets disagreed about how bad

Validation said 25 fixed / 31 broken, a tie. The test set said 17 / 33, p = 0.03. Neither is wrong. They are two samples of 1,000 questions, and a small real effect shows in one and not the other. The honest summary joins them: no gain, possibly a small loss.

### 2026-12-15: Compare with the starting point as well as the last step

Against the previous model the result looked like a small step back. Against the untrained model it was 66 fixed / 53 broken, which cannot be told from nothing. The second comparison is the one that says how much the two hours bought.

### 2026-12-15: The monitor explained a slow stretch

One block of 2,000 steps took 39 minutes where the others took 20. The memory log showed 7.8 GB of swap in use at that time. Without the log the slowdown would have been a mystery, or would have been blamed on the bigger adapter.

### 2026-12-15: A third prediction that held, and what changed

The prediction was a tie near 76%; the result was 75.5% and 74.4%. The early predictions in this project were guesses from general advice ("more layers help", "more data helps"). The later ones were built from this project's own results, and they were right. Evidence from your own task beats general advice about everyone else's.

### 2026-12-15: Where the course ends

Twenty steps, most of them ending in "no gain". The two findings that held up were to choose the right model, and to show it examples. The method mattered more than either: a prediction written first, one change at a time, counts of fixed and broken questions, a test set kept clean, and every result reported, including this one.

---

[← Previous: Step 19: Search by meaning (embeddings)](../19_embedding_search/STEP_19_EMBEDDING_SEARCH.md) | [Home](../README.md) | This is the last step
