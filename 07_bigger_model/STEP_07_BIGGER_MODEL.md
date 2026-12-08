[← Previous: Step 06: Experiments](../06_experiments/STEP_06_EXPERIMENTS.md) | [Home](../README.md) | [Next: Step 08: Use your fine-tuned model →](../08_use_your_model/STEP_08_USE_YOUR_MODEL.md)

# Step 07: A bigger model

> **Reading order:** document 10 of 15. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** find out how much a model five times bigger helps, first with no training at all, then with the fine-tuning recipe learned in Step 06.

**Status:** complete.

| Model | Training | Validation | Test (final) |
|---|---|---|---|
| Small (0.8B) | none | 53.6% | 55.3% |
| Small (0.8B) | fine-tuned (Step 06 best) | 63.6% | 63.2% |
| **Big (4B)** | **none** | **74.2%** | **73.1%** |
| **Big (4B)** | **fine-tuned, 2,000 steps** | **78.0%** | **75.2%** |

---

## 1. Why a bigger model

Step 06 tried three different ways of improving the small model. All of them left it in the low 60s, and the hardest question types did not move at all. The full reasoning is in [Step 06, section 6](../06_experiments/STEP_06_EXPERIMENTS.md).

The short version, as a school story: we had a bright 7-year-old and tried a gentler tutor, more notebooks, and more study hours. The marks stopped going up. The child was not badly taught; the child was too young for the exam. A bigger model is an older student.

**What "bigger" means.** A model's size is its number of **parameters**: the learned numbers inside it.

| | Small | Big |
|---|---|---|
| Name | `Qwen3.5-0.8B` | `Qwen3.5-4B` |
| Parameters | 0.75 billion | 4.2 billion |
| Family and design | the same | the same |

Same family, same design, same chat format, so every script from the earlier steps works unchanged. Only the size differs.

## 2. One new idea: quantization and QLoRA

The big model at full quality is over 9 GB. We use a copy stored at **8 bits per weight** instead of 16, which is about half the size.

- **Quantization** means storing each number with fewer bits. Think of a textbook photocopied at a smaller size to save paper: slightly less sharp, still perfectly readable.
- **QLoRA** (Quantized LoRA) means training a LoRA adapter on top of a quantized model. The photocopied book never changes; your sticky notes (the adapter) are still written at full quality.

`mlx-lm` does this automatically when the base model is quantized. There is nothing to switch on.

**A caveat on fairness.** Moving from the small model to this one changes two things at once: the size, and the storage precision (16 bits to 8). The comparison between small and big is therefore not perfectly clean. Lower precision normally costs a little accuracy, so if anything it works against the big model.

## 3. Part A: the big model with no training

Before any fine-tuning, measure. The evaluation script gained a `--model` option so it can score any model.

```bash
python 05_lora_finetune/evaluate_mlx.py --name base4b_valid \
    --model mlx-community/Qwen3.5-4B-8bit --data 03_dataset/data/valid_eval.jsonl
```

### Result on 1,000 validation questions

| | Small, untrained | Small, fine-tuned | Big, untrained |
|---|---|---|---|
| **Correct** | 53.6% | 63.6% | **74.2%** |
| Invalid SQL | 94 | 84 | 25 |
| Time for 1,000 questions | 2.8 min | 3.0 min | 11.3 min |

| Question type | Questions | Small, untrained | Small, fine-tuned | Big, untrained |
|---|---|---|---|---|
| Basic SQL | 528 | 73.5% | 81.2% | 85.2% |
| Aggregation | 223 | 35.4% | 55.2% | 65.0% |
| Single join | 134 | 34.3% | 39.6% | 65.7% |
| Subqueries | 43 | 23.3% | 30.2% | 74.4% |
| Multiple joins | 22 | 27.3% | 40.9% | 63.6% |
| Window functions | 37 | 13.5% | 13.5% | 21.6% |

### What this says

**The older student with no tutoring beat the younger student with our best tutoring, by more than 10 points.**

- **Size beat training.** All of our fine-tuning lifted the small model by 10 points. Using a model five times bigger, with no training, lifted it by 20.
- **The gap is widest on hard questions.** Subqueries: 30% to 74%. Single joins: 40% to 66%. These need the model to keep several things in mind at once, which is what more parameters buy.
- **It keeps track of the schema.** Invalid SQL fell from 84 to 25. Making up column names, the small model's most stubborn fault, mostly disappears.
- **The price is speed:** about four times slower per answer.

**The practical lesson:** try a bigger model before you spend effort fine-tuning a small one. Fine-tuning a small model is the right choice when you need its speed or small footprint, for example on a phone or for very high volumes.

## 4. Part B: fine-tuning the big model

The config is the Step 06 recipe with only the model changed.

File: [`qlora_4b.yaml`](qlora_4b.yaml). Log: [`qlora_4b_log.txt`](qlora_4b_log.txt)

| Setting | Value | Where it came from |
|---|---|---|
| `model` | `mlx-community/Qwen3.5-4B-8bit` | this step |
| `scale` | 5.0 | Step 06, Experiment 1 |
| `num_layers` | 4 | Step 06, Experiment 2 |
| `iters` | 2000 (one full pass) | Step 06, Experiment 3 |
| `batch_size` 1, `grad_accumulation_steps` 4, `grad_checkpoint` on | | Step 05 memory fix |

### Smoke test

The memory failure in Step 05 came from the model's design, and this model is five times bigger, so a 20-step trial came first. It passed.

```bash
mlx_lm.lora --config 07_bigger_model/qlora_4b.yaml --iters 20 --steps-per-report 5
```

### The run

```bash
mlx_lm.lora --config 07_bigger_model/qlora_4b.yaml 2>&1 | tee 07_bigger_model/qlora_4b_log.txt
```

| Measure | Small model | Big model |
|---|---|---|
| Trainable parameters | 0.90 million (0.120%) | 2.03 million (0.048%) |
| Adapter file | 3.6 MB | 8.1 MB |
| Training speed | about 110 tokens/s | about 60 tokens/s |
| Starting validation loss | about 1.2 | 0.92 |
| Highest system memory in use while the job ran (all apps included) | 18.5 GB | 26 GB |

The big model trains a *smaller share* of itself (0.048%) because the frozen part is so much larger.

Validation loss during training:

| Step | Validation loss |
|---|---|
| 1 | 0.922 |
| 500 | 0.195 |
| 1000 | 0.167 |
| 1500 | 0.174 |
| 2000 | 0.230 |

### Result on 1,000 validation questions

| | Untrained | Step 1,000 | Step 2,000 |
|---|---|---|---|
| **Correct** | 74.2% | 74.8% | **78.0%** |
| Fixed, compared with untrained | | 41 | 58 |
| Broken, compared with untrained | | 35 | 20 |
| p-value against untrained | | 0.57 | below 0.001 |
| Invalid SQL | 25 | 17 | 12 |

| Question type | Questions | Untrained | Step 1,000 | Step 2,000 |
|---|---|---|---|---|
| Basic SQL | 528 | 85.2% | 86.6% | 88.1% |
| Aggregation | 223 | 65.0% | 68.6% | 70.4% |
| Single join | 134 | 65.7% | 67.9% | 73.1% |
| Subqueries | 43 | 74.4% | 58.1% | 72.1% |
| Multiple joins | 22 | 63.6% | 54.5% | 77.3% |
| Window functions | 37 | 21.6% | 13.5% | 21.6% |

### What this says

- **Fine-tuning helps the big model too: 74.2% to 78.0%**, with 58 questions fixed and only 20 broken. That is a real gain.
- **The gain is smaller than the small model's** (+3.8 points against +10). A student who already knows most of the material has less left to learn from the same 2,000 examples.
- **It breaks far fewer answers.** The small model's best version broke 44 correct answers; this one broke 20. A bigger model has room to learn new habits without losing old ones.
- **Halfway was not enough.** At step 1,000 the model was no better than untrained, and it had temporarily got *worse* at subqueries (74% down to 58%) before recovering by step 2,000. The small model had taken most of its gain by step 1,000; this one needed the full pass.
- **Loss misleads once more.** Validation loss was *lowest* at step 1,000 (0.167), where accuracy was no better than untrained, and *higher* at step 2,000 (0.230), where accuracy was best.

Because accuracy was still rising at step 2,000, one longer run was tried next.

---

## 5. Part C: does training longer help?

Accuracy was still rising at step 2,000, so training was continued for a second pass through the data.

**Resuming.** Instead of starting again from nothing, training can pick up from a saved adapter. One extra line in the config does it:

```yaml
resume_adapter_file: 07_bigger_model/adapters_4b/adapters.safetensors
```

Config: [`qlora_4b_continue.yaml`](qlora_4b_continue.yaml). Log: [`qlora_4b_continue_log.txt`](qlora_4b_continue_log.txt)

```bash
caffeinate -i mlx_lm.lora --config 07_bigger_model/qlora_4b_continue.yaml 2>&1 | tee 07_bigger_model/qlora_4b_continue_log.txt
```

`caffeinate -i` is a built-in macOS command that stops the Mac going to sleep while the job runs. With it, 2,000 steps took 20 minutes, with a checkpoint every 5 minutes like clockwork.

### The full learning curve for the big model

| Total steps | Passes through the data | Validation accuracy | Fixed vs untrained | Broken vs untrained |
|---|---|---|---|---|
| 0 | 0 | 74.2% | | |
| 1,000 | 0.5 | 74.8% | 41 | 35 |
| **2,000** | **1.0** | **78.0%** | **58** | **20** |
| 3,000 | 1.5 | 73.2% | 47 | 57 |
| 4,000 | 2.0 | 77.0% | 62 | 34 |

```
accuracy
 78% |              ●
 77% |                                      ●
 76% |
 75% |      ●
 74% | ●
 73% |                          ●
     +----------------------------------------
       0     1000   2000      3000        4000   steps
```

### What this says

- **More training did not help.** Step 4,000 (77.0%) is no better than step 2,000 (78.0%): 17 questions fixed, 27 broken, p = 0.17.
- **Step 3,000 was actively worse** than step 2,000 (22 fixed, 70 broken) and no better than the untrained model. Stopping there would have thrown the whole gain away.
- **Step 2,000 stays the chosen checkpoint**: highest score, fewest broken answers, least training.

### A pattern worth noticing

Both models, small and big, show the same zig-zag: checkpoints at the *end* of a pass through the data (2,000 and 4,000) are good, and checkpoints in the *middle* of a pass (1,000 and 3,000) are worse.

| | Step 1,000 | Step 2,000 | Step 3,000 | Step 4,000 |
|---|---|---|---|---|
| Small model | 61.8% | 63.6% | 59.8% | 63.5% |
| Big model | 74.8% | 78.0% | 73.2% | 77.0% |

A likely explanation, not proven here: the model is trained on one example at a time with a learning rate that never shrinks, so at any moment it leans towards whatever it studied most recently. Because the examples come in the same order on every pass, steps 1,000 and 3,000 land right after the same stretch of examples, and that stretch may pull the model in an unhelpful direction.

The standard remedy is a **learning-rate schedule**: start with larger steps and shrink them as training goes on, so the model settles instead of continuing to swing. That is left as future work.

**The practical rule holds either way: save several checkpoints, score them all on validation, and pick the best.**

---

## 6. The final test-set scores

All choices were made on validation questions. The test set was then used once per model.

```bash
caffeinate -i python 05_lora_finetune/evaluate_mlx.py --name base4b_test --model mlx-community/Qwen3.5-4B-8bit
caffeinate -i python 05_lora_finetune/evaluate_mlx.py --name final_big_test --model mlx-community/Qwen3.5-4B-8bit \
    --adapter-path 07_bigger_model/ckpt_4b_2000
```

### The project's results table: 1,000 unseen test questions

| Model | Training | Correct | Invalid SQL |
|---|---|---|---|
| Small (0.8B) | none | 55.3% | 110 |
| Small (0.8B) | fine-tuned | 63.2% | 84 |
| Big (4B) | none | 73.1% | 29 |
| **Big (4B)** | **fine-tuned** | **75.2%** | **17** |

| Question type | Questions | Small | Small, tuned | Big | Big, tuned |
|---|---|---|---|---|---|
| Basic SQL | 541 | 74.3% | 80.0% | 85.2% | 87.2% |
| Aggregation | 227 | 37.9% | 53.7% | 63.9% | 67.8% |
| Single join | 140 | 33.6% | 42.9% | 67.1% | 67.1% |
| Subqueries | 36 | 38.9% | 33.3% | 52.8% | 52.8% |
| Window functions | 36 | 5.6% | 8.3% | 5.6% | 11.1% |
| Multiple joins | 13 | 7.7% | 15.4% | 53.8% | 61.5% |

### What this says

- **From 55.3% to 75.2%: twenty points, on a laptop.** About eight came from fine-tuning the small model, and the rest from moving to a bigger model and fine-tuning that.
- **Fine-tuning the big model is a real but modest gain: +2.1 points** (49 questions fixed, 28 broken, p = 0.02).
- **Model size was the biggest single lever: +18 points** from small to big with no training.
- **Window functions are still unsolved** in every model: at best 4 right out of 36.

### The test score came in below the validation score, and why that matters

| Big model, fine-tuned | Validation | Test |
|---|---|---|
| Accuracy | 78.0% | 75.2% |
| Gain over untrained | +3.8 | +2.1 |

The same model scored nearly 3 points lower on the test questions. This is expected, and it is the reason the test set was kept apart.

Four checkpoints were scored on validation and the best one was chosen. Each score is partly skill and partly luck with those particular questions. **When you pick the highest of several scores, you tend to pick the one that was also the luckiest.** On fresh questions the luck does not repeat, so the score falls back a little. This is sometimes called the **winner's curse**.

Think of four students of equal ability sitting a quiz. One will come top by chance. Give all four a new quiz and that student will probably score closer to the others.

The small model showed almost no such drop (63.6% validation, 63.2% test). The big model's did, partly because its checkpoints differed more from one another, so there was more luck to pick up.

**The honest number to report is the test number: 75.2%.** The validation number was a tool for choosing, and it did its job; it picked a checkpoint that is truly better than the untrained model.

---

## 7. Key concepts introduced

| Term | Meaning |
|---|---|
| **Model size** | The number of parameters. The main thing that sets how capable a model is. |
| **Quantization** | Storing weights with fewer bits to shrink the model |
| **8-bit / 16-bit** | How many bits each weight uses. Fewer bits: smaller, slightly less exact |
| **QLoRA** | Training a LoRA adapter on a quantized base model |
| **Diminishing returns** | Each extra bit of effort buying less improvement than the one before |
| **Speed/quality trade-off** | A bigger model answers better and slower; the right choice depends on the job |
| **Resuming** | Continuing training from a saved adapter instead of starting over |
| **Learning-rate schedule** | Changing the learning rate during training, usually shrinking it so the model settles |
| **Winner's curse** | The best of several scores is partly luck, so it tends to drop on fresh questions |

## 8. Lessons learned (append-only log)

### 2026-12-04: Measure the bigger model before fine-tuning the smaller one

A morning of experiments moved the small model from 53.6% to 63.6%. Downloading a bigger model and running one command gave 74.2%. Had this been measured first, the priorities would have been obvious. Always get a baseline for the next size up early.

### 2026-12-04: Lessons from the small model transferred

Scale 5, four layers and the memory settings were all found on the small model in minutes, and they worked first time on the big one. Learning cheaply on a small model and applying it to a large one saved hours.

### 2026-12-04: What transferred, and what did not

The settings transferred. The training length did not: the small model had most of its gain by step 1,000, while the big model showed nothing at step 1,000 and its full gain at step 2,000. Check the learning curve again whenever the model changes.

### 2026-12-04: A long job on a laptop needs the laptop to stay awake

About 18 minutes of computing took 76 minutes on the clock: the checkpoints show five minutes for the first 500 steps and then a 39-minute gap, most likely the Mac going to sleep. Prefix long jobs with `caffeinate -i` to keep the machine awake.

### 2026-12-04: "Still rising" is not a promise

At step 2,000 the big model's accuracy had just jumped, so continuing looked like an obvious win. Two thousand more steps bought nothing, and the checkpoint in between was worse than no training at all. An upward trend from two points is a guess; the experiment was cheap and settled it.

### 2026-12-04: The same zig-zag in two different models

Mid-pass checkpoints were worse than end-of-pass checkpoints for both the small and the big model. Seeing the same odd pattern twice, in different models, makes it unlikely to be chance and points at the training process itself. Noticing a repeated pattern is how you find the next thing to investigate.

### 2026-12-04: The validation score flattered the chosen checkpoint

78.0% on validation became 75.2% on test. Nothing went wrong; choosing the best of four checkpoints also selects for luck. Report the test number, and expect it to be a little lower than the validation number whenever a choice was made.

---

[← Previous: Step 06: Experiments](../06_experiments/STEP_06_EXPERIMENTS.md) | [Home](../README.md) | [Next: Step 08: Use your fine-tuned model →](../08_use_your_model/STEP_08_USE_YOUR_MODEL.md)
