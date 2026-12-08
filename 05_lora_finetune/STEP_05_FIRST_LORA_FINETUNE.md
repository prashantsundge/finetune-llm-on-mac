[← Previous: Step 04: Baseline evaluation](../04_baseline_eval/STEP_04_BASELINE_EVALUATION.md) | [Home](../README.md) | [Next: Step 06: Experiments →](../06_experiments/STEP_06_EXPERIMENTS.md)

# Step 05: First LoRA fine-tune

> **Reading order:** document 8 of 15. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** fine-tune the model on 2,000 text-to-SQL examples with LoRA, then measure whether it got better on the 200 unseen test questions.

**The honest headline:** training ran and the loss fell sharply, but accuracy did not improve: **64.0% before, 64.5% after.** That is one extra question out of 200, which is noise. This guide explains what was done, what went wrong along the way, and why a falling loss did not turn into better answers. Step 06 uses these findings to do better.

> **Update, 2026-12-04 (from Step 06):** re-measured on a larger test set of 1,000 questions, the same adapter scores **58.9% against 55.3%** for the base model: it fixed 118 questions and broke 82. That is a small but real gain which 200 questions were too few to show. The text below is kept as originally written, because the reasoning at the time is part of the lesson. See the last entry in the lessons log.

> A first fine-tune that does not help is normal. The skill is in measuring honestly, finding out why, and changing one thing at a time.

---

## 1. Concepts you need for this step

### What LoRA is

Fine-tuning normally means changing the model's weights. Changing all 752 million of them needs a lot of memory and risks damaging what the model already knows.

**LoRA (Low-Rank Adaptation)** freezes every original weight and adds two small trainable matrices, A and B, beside selected layers:

```
                 frozen (never changes)
Input ──► [ original weight matrix W ] ──┬──► Output
     │                                   │
     └──► [ A ] ──► [ B ] ───────────────┘   (added on top)
          small, trainable
```

- **Why we used it:** it trains a tiny fraction of the model (here 0.12%), fits in laptop memory, takes minutes, and produces a small file you can share.
- **Rank:** the width of A and B. Higher rank means more capacity to learn and more memory.
- **Scale:** how strongly the adapter's output is added to the original. Too high and the adapter can override what the model already knew.
- **Adapter:** the saved A and B matrices. Ours is 3.6 MB.

### Why we need a different copy of the model

Ollama's copy of the model is packaged for *running*. Training needs the original weights, which are published on Hugging Face. We use `mlx-community/Qwen3.5-0.8B-bf16`: the same model, in MLX format, at full precision.

- **bf16** is a number format that stores each weight in 16 bits. "Full precision" here means the weights have not been quantized (compressed).
- **Why full precision:** training on uncompressed weights is the cleanest starting point, and adapters trained this way are the most portable.

### Loss, in plain words

**Loss** measures how surprised the model is by the correct answer, averaged over each token. Lower is better.

| Loss | Roughly means |
|---|---|
| 1.18 | The model gave the correct next token about a 31% chance |
| 0.30 | About a 74% chance |
| 0.00 | Certain every time |

**Training loss** is measured on examples the model is learning from. **Validation loss** is measured on 200 examples it never trains on, to check that it is learning the skill and not memorising.

---

## 2. Part A: look at what the model actually sees

File: [`inspect_prompt.py`](inspect_prompt.py)

**Why this comes first:** the model never sees JSON with `role` and `content`. A **chat template** turns the messages into one block of text with special marker tokens. If the text used in training does not match the text used at test time, the fine-tune quietly underperforms, and you cannot see it unless you print both.

```bash
python 05_lora_finetune/inspect_prompt.py
```

Real output, training text (shortened):

```
<|im_start|>system
You are a SQL expert. ...<|im_end|>
<|im_start|>user
Schema:
CREATE TABLE transactions (...); ...

Question: List the top 5 digital assets by the total number of transactions.<|im_end|>
<|im_start|>assistant
<think>

</think>

SELECT asset, COUNT(*) AS total_tx FROM transactions GROUP BY asset ORDER BY total_tx DESC LIMIT 5;<|im_end|>
```

What to notice:

| In the output | Meaning |
|---|---|
| `<|im_start|>` / `<|im_end|>` | Special tokens that mark where each role's text begins and ends |
| `<think>` ... `</think>` | The model's reasoning area. Empty here, meaning "no reasoning, answer directly" |
| Test prompt with thinking OFF ends in `<think>\n\n</think>` | Exactly what precedes the SQL in the training text. **Training and testing match.** |
| Test prompt with thinking ON ends in an open `<think>` | Thinking on or off is only a difference in the prompt text |

This example is 197 tokens, so 2,000 examples is roughly 400,000 tokens of training data.

---

## 3. Part B: training

### First attempt: out of memory

The first config used batch size 4 and adapters on 16 layers. It crashed on the first training step:

```
RuntimeError: [METAL] Command buffer execution failed: Insufficient Memory
(kIOGPUCommandBufferCallbackErrorOutOfMemory)
```

The monitor from Step 00 showed only about 10 GB of 36 GB in use, so the Mac was not short of memory in the ordinary sense. The cause was the model's design.

### Why: Gated DeltaNet

**Standard attention** lets the model, at every token, look back at all earlier tokens. Powerful, but the cost grows with the square of the text length.

**Gated DeltaNet** is a cheaper replacement that Qwen3.5 uses in most of its layers (by default three of every four). Instead of looking back at everything, it keeps a small fixed-size **memory** and updates it once per token, like a running notebook.

- **Delta:** the update corrects the memory by the difference between what it stored and what it should have stored.
- **Gated:** a control decides how much old memory to keep and how much to fade.

**Why it broke training.** To *run* the model, MLX uses a fast hand-written GPU routine for this update. To *train*, the system must trace every operation backwards to compute gradients (the **backward pass**), and that fast routine cannot be traced. The library switches to a slower path that processes one token at a time and stores every intermediate memory state. In the library's code this is literally `use_kernel=not self.training`. With 4 examples per batch, hundreds of tokens each, across 16 layers, the stored states exceeded what one GPU allocation can hold.

**We did not choose Gated DeltaNet.** It comes with Qwen3.5 and is why the model runs fast. The lesson is that support for running a new architecture and support for training it are two different things.

### The fix

| Setting | Change | What it does | Trade-off |
|---|---|---|---|
| `batch_size` | 4 → 1 | One example per step: about a quarter of the memory | Each step is noisier |
| `grad_accumulation_steps` | 1 → 4 | Adds up gradients from 4 single examples, then updates once, so learning behaves like batch size 4 | None on memory |
| `num_layers` | 16 → 4 | Adapters on the last 4 layers only; gradients are traced back through 4 layers, not 16 | The model has less freedom to change |
| `grad_checkpoint` | off → on | Recomputes intermediate values in the backward pass instead of storing them | Slower |

A 20-iteration **smoke test** (a short trial to check the job runs at all) confirmed the fix before the full run.

### The config that produced the result

File: [`lora_config.yaml`](lora_config.yaml)

| Setting | Value | Meaning | Why this value |
|---|---|---|---|
| `fine_tune_type` | `lora` | Train add-on matrices, freeze the rest | Fits in memory, fast |
| `mask_prompt` | `true` | Only the answer (the SQL) counts towards the loss | The model should learn to write SQL, not to predict the question |
| `num_layers` | 4 | Layers that get adapters | Memory limit, see above |
| `rank` | 8 | Width of the LoRA matrices | Common starting value |
| `scale` | 20.0 | Strength of the adapter | Library default |
| `batch_size` | 1 | Examples per step | Memory limit |
| `grad_accumulation_steps` | 4 | Steps added together before an update | Restores an effective batch of 4 |
| `iters` | 1200 | Training steps; 1,200 examples seen, 0.6 of one pass through the data | Kept the first run short |
| `learning_rate` | 0.0001 | Size of each update | Common LoRA starting value |
| `steps_per_eval` | 100 | How often validation loss is measured | |
| `val_batches` | 50 | Validation examples per check | |
| `save_every` | 200 | How often a checkpoint is saved | Lets us compare earlier points later |
| `seed` | 42 | Fixes randomness | Reproducibility |

```bash
mlx_lm.lora --config 05_lora_finetune/lora_config.yaml 2>&1 | tee 05_lora_finetune/training_log.txt
```

Full log: [`training_log.txt`](training_log.txt)

### What the run looked like

| Measure | Value |
|---|---|
| Trainable parameters | 0.902 million of 752 million (0.120%) |
| Duration | about 6.5 minutes |
| Memory used by training | about 5 to 7 GB (system RAM rose from 11 GB to a peak of 18.5 GB) |
| GPU utilisation | about 74% |
| Speed | about 100 answer tokens per second after warm-up |
| Adapter size | 3.6 MB |

### The loss curve

| Iteration | Validation loss |
|---|---|
| 1 | 1.180 |
| 100 | 0.398 |
| 200 | 0.355 |
| 300 | 0.333 |
| 400 | 0.349 |
| 500 | 0.266 |
| 600 | 0.212 (lowest) |
| 700 | 0.314 |
| 800 | 0.246 |
| 900 | 0.251 |
| 1000 | 0.239 |
| 1100 | 0.301 |
| 1200 | 0.306 |

How to read it:

- **Most learning happened in the first 100 steps** (1.18 to 0.40).
- **From step 500 it bounces between 0.21 and 0.31.** Each check uses only 50 examples, so this is noise, not a trend.
- **No clear overfitting.** Overfitting would show training loss falling while validation loss rises steadily. Both stayed in the same band.

---

## 4. Part C: did it get better?

File: [`evaluate_mlx.py`](evaluate_mlx.py)

The same 200 questions and the same scoring as Step 04, run through MLX. The base model is re-measured here so that the **only** difference between the two runs is the adapter.

```bash
python 05_lora_finetune/evaluate_mlx.py --name mlx_base
python 05_lora_finetune/evaluate_mlx.py --name mlx_lora --adapter-path 05_lora_finetune/adapters
```

### Result

| | Base model | With LoRA adapter | Change |
|---|---|---|---|
| **Correct** | **128 (64.0%)** | **129 (64.5%)** | +1 question |
| Wrong result | 54 | 56 | +2 |
| Invalid SQL | 18 | 15 | -3 |

| Question type | Base | With LoRA | Change |
|---|---|---|---|
| Basic SQL (113) | 92 | 84 | -8 |
| Aggregation (45) | 18 | 27 | +9 |
| Single join (24) | 12 | 14 | +2 |
| Subqueries (6) | 4 | 2 | -2 |
| Window functions (8) | 1 | 1 | 0 |
| Multiple joins (3) | 1 | 0 | -1 |
| Set operations (1) | 0 | 1 | +1 |

### What actually happened

The overall number hides a lot of movement. Comparing the two runs question by question:

| | Questions |
|---|---|
| Fixed by fine-tuning (wrong before, right after) | 24 |
| Broken by fine-tuning (right before, wrong after) | 23 |
| Wrong both times | 48 |

**The fine-tune changed the model's behaviour a great deal. It just broke as many answers as it fixed.**

**What it learned:** the dataset's habits for grouped questions. Aggregation went from 18 to 27 correct. This is the "missing grouping" weakness found in Step 04, and training did address it.

**What it damaged:** simple queries the base model already handled. Examples from the results:

```sql
-- Question: names and maintenance costs of military equipment in the Atlantic region ...
-- Base (correct):  SELECT name, maintenance_cost FROM MilitaryEquipment WHERE ...
-- LoRA (invalid):  SELECT equipment_name, maintenance_cost FROM MilitaryEquipment WHERE ...
--                  the column is called "name"; it invented "equipment_name"

-- Question: average annual rainfall in Asia for the last 5 years?
-- Base (ran):      SELECT AVG(rainfall) AS avg_rainfall FROM rainfall_asia WHERE ...
-- LoRA (invalid):  SELECT AVG(railfall) FROM rainfall_asia WHERE ...
--                  a spelling slip: "railfall"

-- Question: average goals by the home team where attendance was over 50000?
-- Base (correct):  SELECT AVG(goals_home) ... WHERE attendance > 50000;
-- LoRA (wrong):    SELECT AVG(goals_home) ... WHERE attendance > 50000 AND home_team = 'Barcelona';
--                  added a filter nobody asked for
```

Spelling slips, invented filters and needlessly complicated queries are signs of a model that has been pushed off balance, not one that has been carefully improved.

### Why loss fell but accuracy did not

- **Loss** measures how closely the model's output matches the reference answer *token by token*. It rewards writing in the dataset's style: same layout, same alias habits, same phrasing.
- **Accuracy** measures whether the query *returns the right rows*.

The model became much better at sounding like the dataset, which is what loss measures. That is not the same as being right more often.

> **Loss is a training signal, not the goal.** Always measure the thing you actually care about.

### Likely causes (to be tested in Step 06)

These are hypotheses, not conclusions. Each one becomes an experiment.

| Hypothesis | Reasoning |
|---|---|
| The adapter is applied too strongly (`scale: 20`) | A strong adapter on only 4 layers can override knowledge the model already had, which fits the damage to easy questions |
| Too few layers adapted | Memory forced 4 layers; a gentler change spread over more layers may work better |
| Training was too short and too noisy | 0.6 of one pass, one example per step |
| The final checkpoint is not the best one | Validation loss was lowest at step 600, not at step 1200 |
| The test set is too small to see small gains | See the next section |

---

## 5. How much can 200 questions tell us?

With 200 questions, a model whose true accuracy is 64% will score anywhere from about 57% to 71% by chance alone on different samples of questions. So:

- **64.0% vs 64.5% is no difference at all.**
- Even a real improvement of three or four points would be hard to see.

A bigger test set gives a sharper measurement. Evaluating 200 questions takes 30 seconds, so using 1,000 costs about two and a half minutes. Step 06 does this first, before any other experiment.

## 6. A second finding: the same model scored differently in Ollama

| Where the base model ran | Accuracy on the same 200 questions |
|---|---|
| Ollama, `qwen3.5:0.8b` (Step 04) | 56.5% |
| MLX, `Qwen3.5-0.8B-bf16` (this step) | 64.0% |

Same model family, same questions, same prompt, 7.5 points apart. The two copies differ in how the weights are stored (Ollama's copy is packaged and compressed for running) and in the software that runs them. Given the noise described above, part of this gap may also be chance.

**Takeaway:** a "before" and "after" must be measured on the same copy of the model with the same software. That is why this step re-measured the baseline in MLX instead of reusing the Step 04 number.

---

## 7. Key concepts introduced

| Term | Meaning |
|---|---|
| **LoRA, rank, scale, adapter** | See section 1 |
| **Chat template** | The formatting that turns messages into the text the model reads |
| **Special tokens** | Marker tokens such as `<|im_start|>` that structure the text |
| **Attention / Gated DeltaNet** | Two ways for a model to use earlier text; see section 3 |
| **Backward pass** | Tracing operations backwards to compute gradients; the reason training needs more memory than running |
| **Gradient accumulation / checkpointing** | Two ways to cut training memory |
| **Smoke test** | A short trial run before the real one |
| **Checkpoint** | A saved copy of the adapter partway through training |
| **Regression** | Something that worked before a change and is broken after it |
| **Statistical noise** | Variation in a score caused by chance, not by a real difference |

All of these are also in the [Glossary](../GLOSSARY.md), section 9.

## 8. Lessons learned (append-only log)

### 2026-12-03: Running support is not training support

Qwen3.5 ran perfectly in Steps 01 to 04. Training hit a memory wall because its Gated DeltaNet layers fall back to a slow, memory-hungry path during training. Check that a model trains well in your framework before building a project on it.

### 2026-12-03: Smoke test before the long run

A 20-iteration trial took seconds and proved the memory fix worked. Never start a long job without one.

### 2026-12-03: My time estimate was wrong

Estimated about 20 minutes from the smoke-test speed; the real run took 6.5. Speed in the first few iterations includes warm-up and is not representative. Measure, do not extrapolate from the first seconds.

### 2026-12-03: Loss fell 75%, accuracy did not move

Validation loss went from 1.18 to about 0.3 while accuracy stayed at 64%. Loss rewarded matching the dataset's style. Only the task metric shows whether the model is more useful.

### 2026-12-03: Look at what changed, not only the total

A net change of +1 hid 24 fixes and 23 regressions. Comparing the two runs question by question showed that the model had been disturbed, which a single accuracy figure would never reveal.

### 2026-12-03: Reporting a null result

It would have been easy to compare the fine-tuned model with the Step 04 Ollama number (56.5%) and claim an 8-point gain. That comparison changes two things at once, the adapter and the copy of the model, and would have been wrong. The like-for-like result is +0.5 points, and that is what is reported.

### 2026-12-04: The "null result" was partly a measurement problem

On 1,000 test questions instead of 200:

| | Base | LoRA v1 |
|---|---|---|
| Correct | 553 (55.3%) | 589 (58.9%) |
| Invalid SQL | 110 | 89 |
| Fixed by fine-tuning | | 118 |
| Broken by fine-tuning | | 82 |

Two things changed in the picture:

1. **The gain is real but small** (+3.6 points). With 118 fixes against 82 regressions, a split this uneven would happen by chance only about 1 time in 75 if the two models were equally good.
2. **The first 200 questions were easier than average.** The base model scored 64.0% on them and 55.3% on the full 1,000. Same model, same day; the only difference is which questions were asked. This is what "noise from a small test set" looks like in practice.

The diagnosis in section 4 still stands: the adapter breaks a lot of answers it should not (82 of them). Where the gain came from is also the same: aggregation (37.9% to 48.0%) and single joins (33.6% to 45.7%), while basic SQL did not move (74.3% to 73.9%).

**Takeaway:** a conclusion is only as good as the measurement behind it. The first write-up was right to call +0.5 points "noise", and it would have been wrong to call the fine-tune useless.

---

[← Previous: Step 04: Baseline evaluation](../04_baseline_eval/STEP_04_BASELINE_EVALUATION.md) | [Home](../README.md) | [Next: Step 06: Experiments →](../06_experiments/STEP_06_EXPERIMENTS.md)
