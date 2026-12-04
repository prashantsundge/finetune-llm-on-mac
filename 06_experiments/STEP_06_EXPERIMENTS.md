[← Previous: Step 05: First LoRA fine-tune](../05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md) | [Home](../README.md) | Next: Step 07 (coming soon)

# Step 06: Experiments, making the fine-tune better

> **Reading order:** document 9 of 9. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** improve on the first fine-tune by testing one idea at a time, and be able to say with confidence whether each idea helped.

**Status:** in progress. This guide grows as each experiment finishes.

| Experiment | The one change | Validation accuracy | Verdict |
|---|---|---|---|
| Base model | no adapter | 53.6% | reference |
| LoRA v1 (Step 05) | scale 20 | 58.4% | real gain over base |
| **Exp 1** | **scale 20 → 5** | **61.7%** | **real gain over v1; new default** |

---

## 1. First fix the measuring tool

Step 05 ended with 64.0% against 64.5% on 200 questions and no way to tell whether that was a real difference. Before trying to improve the model, we improved the measurement.

### Why 200 questions was not enough

Every test set is a sample of all possible questions. A different sample gives a different score, even for the same model. The smaller the sample, the bigger the swing.

| Test size | A model that is truly 64% accurate will usually score between | Smallest gain you can trust |
|---|---|---|
| 200 questions | 57% and 71% | about 7 points |
| 1,000 questions | 61% and 67% | about 3 points |

Proof from our own data: the base model scored **64.0% on the first 200 test questions and 55.3% on all 1,000.** Same model. The first 200 simply happened to be easier.

### Two sets, two jobs

| Set | Size | Used for | Rule |
|---|---|---|---|
| **Validation** | 1,000 | Choosing: which setting, which checkpoint | Use as often as you like |
| **Test** | 1,000 | The final report | Use once, after all choices are made |

**Why keep them apart.** Every time you pick the better of two options using a set of questions, you fit your choices to those particular questions a little. Do it many times and your score on that set becomes flattering. If you make every choice on validation, the test set stays untouched and gives an honest final number. Choosing settings by their test score is a quiet form of **data leakage**.

Both sets were built by changing one line in [`prepare_data.py`](../03_dataset/prepare_data.py). Checks after rebuilding:

| Check | Result |
|---|---|
| Training file changed? | No |
| First 200 validation and test questions same as before? | Yes |
| Questions shared between train and validation | 0 |
| Questions shared between validation and test | 0 |

## 2. A tool to compare two runs

File: [`compare_runs.py`](compare_runs.py)

```bash
python 06_experiments/compare_runs.py <results A> <results B>
```

Two accuracy numbers hide what happened. This script lines the two runs up question by question and counts:

- **Fixed:** wrong in A, right in B.
- **Broken:** right in A, wrong in B.

### The sign test, in plain words

If two models were equally good, then each question whose outcome changed is like a coin flip: as likely to be a fix as a break. So fixes and breaks should come out roughly even.

The script works out: **if it really were coin flips, how often would the split be at least this lopsided?** That number is called the **p-value**.

| p-value | Meaning |
|---|---|
| 0.30 | Would happen by luck about 3 times in 10. Proves nothing. |
| 0.05 | The usual line. Below this, "probably real". |
| 0.003 | About 3 times in 1,000 by luck. Strong evidence. |

A p-value does not say how *big* the improvement is, only how unlikely it is to be luck. Always report both: the size (points gained) and the confidence (p-value).

---

## 3. Experiment 1: adapter strength (`scale`)

### What scale is

Recall how LoRA works: the original layer's output stays as it is, and the adapter adds a correction on top.

```
output  =  original layer's output  +  scale × adapter's correction
```

**Scale is the number that correction is multiplied by.** It is a volume knob for the adapter.

| Scale | Effect |
|---|---|
| 0 | The adapter is silent. The model behaves exactly like the base model. |
| Small (for example 5) | The adapter gently nudges the model. |
| Large (for example 20) | The adapter's voice is loud compared with what the model already knew. |

### Why it matters during training, not just after

The adapter starts at zero and grows a little with every training step. Scale multiplies the effect of each of those steps on the model's behaviour.

- With scale 20, each training step changes the model's output roughly four times as much as with scale 5.
- Big steps learn the new task quickly, but they also trample existing knowledge and overshoot. Think of adjusting a shower tap: big turns swing between too hot and too cold; small turns settle on the right temperature.
- The symptoms of steps that are too big are exactly what Step 05 found: the fine-tuned model started misspelling column names (`railfall`), inventing columns, and adding filters nobody asked for, on questions the base model had answered correctly.

**Catastrophic forgetting** is the name for a model losing abilities it had before fine-tuning. Too strong an adapter is one common cause.

**Scale and learning rate are related.** Both control how far each training step moves the model. They are not identical, but lowering either one makes training gentler.

**Why 20 in the first place?** It is the library's default. Defaults are reasonable starting points for typical cases, not tuned for your model and data. Ours is a very small model with adapters on only 4 layers, so each adapted layer carries a lot of the change.

### The hypothesis and the test

- **Hypothesis:** scale 20 is too strong, which is why the first fine-tune broke easy questions.
- **Prediction:** a lower scale will break fewer questions and score higher.
- **The one change:** `scale: 20.0` → `scale: 5.0`. Same data, same seed, same number of steps, same everything else.

Config: [`exp1_scale5.yaml`](exp1_scale5.yaml). Log: [`exp1_scale5_log.txt`](exp1_scale5_log.txt)

```bash
mlx_lm.lora --config 06_experiments/exp1_scale5.yaml 2>&1 | tee 06_experiments/exp1_scale5_log.txt
python 05_lora_finetune/evaluate_mlx.py --name exp1_scale5_valid \
    --data 03_dataset/data/valid_eval.jsonl --adapter-path 06_experiments/adapters_exp1_scale5
```

### Result on 1,000 validation questions

| | Base | Scale 20 | Scale 5 |
|---|---|---|---|
| **Correct** | 536 (53.6%) | 584 (58.4%) | **617 (61.7%)** |
| Fixed, compared with base | | 112 | 132 |
| **Broken, compared with base** | | 64 | **51** |
| Invalid SQL | 94 | 99 | 83 |

Head to head, scale 20 against scale 5: 77 questions fixed, 44 broken, p = 0.003. **A real improvement.**

| Question type | Questions | Base | Scale 20 | Scale 5 |
|---|---|---|---|---|
| Basic SQL | 528 | 73.5% | 75.4% | 77.7% |
| Aggregation | 223 | 35.4% | 52.9% | 57.0% |
| Single join | 134 | 34.3% | 33.6% | 41.0% |
| Subqueries | 43 | 23.3% | 20.9% | 25.6% |
| Window functions | 37 | 13.5% | 13.5% | 13.5% |
| Multiple joins | 22 | 27.3% | 22.7% | 31.8% |
| Set operations | 13 | 15.4% | 30.8% | 15.4% |

### A second signal that agrees: the loss curve

Validation loss during training, measured on the same examples in both runs:

| Iteration | Scale 20 | Scale 5 |
|---|---|---|
| 100 | 0.398 | 0.273 |
| 300 | 0.333 | 0.256 |
| 600 | 0.212 | 0.183 |
| 1000 | 0.239 | 0.200 |
| 1200 | 0.306 | 0.270 |

Lower at almost every check. The gentler adapter learns more smoothly.

### Conclusion

The prediction held on every count: **more questions fixed (132 vs 112), fewer broken (51 vs 64), higher accuracy (61.7% vs 58.4%).** Scale 5 becomes the default for the experiments that follow.

What it did not fix: window functions did not move at all (13.5% in all three), and 51 broken questions is still a lot. Those are targets for the next experiments.

---

## 4. Key concepts introduced

| Term | Meaning |
|---|---|
| **Hyperparameter** | A setting you choose before training (scale, rank, learning rate, layers), as opposed to the weights the model learns |
| **Hyperparameter tuning** | Trying different settings to find the ones that work best |
| **Scale** | The multiplier on the adapter's correction; how loud the adapter is |
| **Catastrophic forgetting** | Losing existing abilities while learning new ones |
| **Controlled experiment** | Changing exactly one thing so that any difference in the result has one possible cause |
| **Hypothesis / prediction** | Stating what you expect and why *before* running, so the result can prove you wrong |
| **Sample size** | How many questions a score is based on |
| **Sign test** | A simple test of whether fixes outnumber breaks by more than luck would explain |
| **p-value** | How often luck alone would produce a result at least this strong |
| **Validation vs test** | Validation is for choosing; test is for the final report |

## 5. Lessons learned (append-only log)

### 2026-12-04: Improve the measurement before the model

The first hour of this step produced no better model, only a better ruler. It was the most useful hour: it turned "no difference" into "a real +3.6 points", and it made every later experiment readable.

### 2026-12-04: The same experiment, two sample sizes, two verdicts

Scale 20 against scale 5:

| Validation size | Result | p-value | Verdict |
|---|---|---|---|
| 200 | 56.5% vs 59.5% (13 fixed, 7 broken) | 0.263 | could easily be chance |
| 1,000 | 58.4% vs 61.7% (77 fixed, 44 broken) | 0.003 | likely real |

The gap was about 3 points both times. Only the amount of evidence changed. "Not proven" on a small sample does not mean "no effect".

### 2026-12-04: A skipped step shows up in the numbers

The validation set was meant to be enlarged before Experiment 1 but the one-line edit was missed, so the first comparison ran on 200 questions. `wc -l` on the data files caught it. Check the size of your evaluation set before trusting any score from it.

### 2026-12-04: Library defaults are starting points

`scale: 20` is the default, and it was the main thing holding the first fine-tune back. Lowering it gave a bigger gain than the first fine-tune's gain over the base model on some question types.

---

[← Previous: Step 05: First LoRA fine-tune](../05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md) | [Home](../README.md) | Next: Step 07 (coming soon)
