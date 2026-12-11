[← Previous: Step 05: First LoRA fine-tune](../05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md) | [Home](../README.md) | [Next: Step 07: A bigger model →](../07_bigger_model/STEP_07_BIGGER_MODEL.md)

# Step 06: Experiments, making the fine-tune better

> **Reading order:** document 9 of 16. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** improve on the first fine-tune by testing one idea at a time, and be able to say with confidence whether each idea helped.

**Status:** complete for the small model. The bigger model continues in Step 07.

| Experiment | The one change | Validation accuracy | Verdict |
|---|---|---|---|
| Base model | no adapter | 53.6% | reference |
| LoRA v1 (Step 05) | scale 20 | 58.4% | real gain over base |
| **Exp 1** | **scale 20 → 5** | **61.7%** | **real gain over v1; new default** |
| Exp 2 | layers 4 → 8 | 61.4% | no difference; keep 4 layers |
| Exp 3 | training steps 1,200 → 4,000 | 63.6% at step 2,000 | levels off around 62 to 64%; not a clear gain |

**Final test score for the small model: 55.3% → 63.2%** (section 7).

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

*This is also known as the exact form of **McNemar's test**, the standard way to compare two models on the same questions.*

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

## 4. Experiment 2: more layers (`num_layers`)

### What the setting is

A model is a stack of layers. `num_layers` says how many of them, counting back from the last one, get a LoRA adapter. Layers without an adapter stay exactly as they were.

| | 4 layers | 8 layers |
|---|---|---|
| Trainable parameters | 0.90 million (0.12%) | 1.80 million (0.24%) |
| Adapter file | 3.6 MB | 7.2 MB |

**Why it might matter.** Later layers shape the final wording of the answer; earlier layers build the understanding of the question. Adapting more layers gives the model more places to change, so the same amount of learning can be spread more thinly instead of being squeezed into a few layers.

### The hypothesis and the test

- **Hypothesis:** 4 layers is too few; spreading the change over 8 will learn more and break less.
- **The one change:** `num_layers: 4` → `8`, keeping scale 5.
- **Risk:** memory. Adapting 16 layers is what crashed the very first attempt in Step 05, so a 20-iteration smoke test was run first. It passed.

Config: [`exp2_layers8.yaml`](exp2_layers8.yaml). Log: [`exp2_layers8_log.txt`](exp2_layers8_log.txt)

### Result on 1,000 validation questions

| | Exp 1 (4 layers) | Exp 2 (8 layers) |
|---|---|---|
| **Correct** | 617 (61.7%) | 614 (61.4%) |
| Fixed, compared with base | 132 | 137 |
| Broken, compared with base | 51 | 59 |
| Invalid SQL | 83 | 89 |

Head to head: 54 questions fixed, 57 broken, p = 0.85. **No difference.** A split of 54 to 57 is what two equally good models look like.

| Question type | Questions | 4 layers | 8 layers |
|---|---|---|---|
| Basic SQL | 528 | 77.7% | 77.1% |
| Aggregation | 223 | 57.0% | 58.3% |
| Single join | 134 | 41.0% | 35.1% |
| Subqueries | 43 | 25.6% | 32.6% |
| Window functions | 37 | 13.5% | 10.8% |
| Multiple joins | 22 | 31.8% | 40.9% |

Some categories went up and some went down, which is what random variation looks like. Reading meaning into "subqueries improved by 7 points" would be a mistake: that is 3 questions out of 43.

### One more look at loss versus accuracy

| | 4 layers | 8 layers |
|---|---|---|
| Final validation loss | 0.270 | 0.216 |
| Lowest validation loss | 0.183 | 0.197 |
| Validation accuracy | 61.7% | 61.4% |

The 8-layer run finished with a clearly lower loss and the same accuracy. Twice the trainable parameters let it match the reference wording more closely without making it right more often.

### Conclusion

The hypothesis was wrong. Doubling the adapted layers doubled the adapter size and the training time (about 13 minutes against 6.5) for no gain. **4 layers stays the default**: when two options perform the same, choose the smaller, faster one.

This also tells us something useful: the limit is probably not the adapter's capacity. The next experiment looks at how much the model has been trained instead.

## 5. Experiment 3: train longer (`iters`)

### What the setting is

- **Iteration (step):** the model looks at one training example and adjusts itself a little.
- **Epoch:** one full pass through all the training examples. We have 2,000, so 2,000 steps is one epoch.
- **Learning curve:** the model's score measured at several points during training. It shows whether the model is still improving, has stopped improving, or is getting worse.
- **Checkpoint:** a saved copy of the adapter partway through training, so each point on the curve can be scored afterwards.

Until now every run stopped at 1,200 steps, a little over half of one epoch. The model had not even seen all of its study material once.

### The hypothesis and the test

- **Hypothesis:** the model is under-trained; more steps will raise accuracy.
- **The one change:** `iters: 1200` → `4000` (two epochs). Scale 5 and 4 layers kept.
- **Extra:** a checkpoint every 1,000 steps, each scored on the 1,000 validation questions.

Config: [`exp3_long.yaml`](exp3_long.yaml). Log: [`exp3_long_log.txt`](exp3_long_log.txt)

### Result: the learning curve

| Training steps | Epochs | Validation accuracy | Fixed vs base | Broken vs base |
|---|---|---|---|---|
| 0 (base model) | 0 | 53.6% | | |
| 1,000 | 0.5 | 61.8% | 126 | 44 |
| 2,000 | 1.0 | **63.6%** | 144 | 44 |
| 3,000 | 1.5 | 59.8% | 144 | 82 |
| 4,000 | 2.0 | 63.5% | 148 | 49 |

```
accuracy
 64% |              ●                       ●
 62% |      ●
 60% |                          ●
 58% |
 56% |
 54% | ●
     +----------------------------------------
       0     1000   2000      3000        4000   steps
```

How to read it:

- **The big jump comes in the first 1,000 steps** (53.6% to 61.8%).
- **After that it levels off** between about 60% and 64%. Step 2,000 and step 4,000 score the same. Doubling the training bought nothing.
- **Step 3,000 dipped to 59.8%**, breaking 82 questions instead of 44. Training one example at a time is bumpy, and a checkpoint can land on a bad moment. This is why you score several checkpoints instead of trusting the last one.
- **Against Experiment 1 (61.7%)**, the best checkpoint is +1.9 points with p = 0.10. Suggestive, but not strong enough to call real.

This shape, a fast rise and then a flat line, is called a **plateau**. It means the model has taken what it can from this training setup.

### Conclusion

More training gave at most a couple of points, and not reliably. The checkpoint chosen as the best small-model result is **step 2,000**: the highest validation score, at half the training time of step 4,000.

---

## 6. Why we are moving to a bigger model

*Written to be readable with no background at all.*

### The story so far, as a school story

Imagine a bright **7-year-old** who is good at simple sums. We want them to pass a harder maths exam. We tried three ways of helping.

| What we tried | In school terms | What happened |
|---|---|---|
| Experiment 1: lower the adapter strength | The tutor was shouting. We asked the tutor to speak gently. | Helped. The child stopped getting confused and forgetting easy things. 58.4% → 61.7% |
| Experiment 2: adapt more layers | We gave the child twice as many notebooks to write in. | No change. Notebooks were not what was missing. 61.7% → 61.4% |
| Experiment 3: train longer | We made the child study for more than three times as long. | Almost no change. After a point, more hours did not add more marks. About 62 to 64% |

Three different kinds of help, and the score stays stuck in the low 60s. When that happens, the honest conclusion is that the limit is not the teaching. **The child is simply too young for this exam.**

A language model's "age" is its size: the number of parameters. Ours has 0.8 billion, which is very small. A bigger model is like an older student: more brain to hold the rules and more ability to reason about a hard question.

### The evidence, in plain facts

1. **The score will not climb.** Seven different trained versions (counting each checkpoint) all landed between 58% and 64%.
2. **Some question types never moved at all.** Window functions (a harder kind of SQL) scored 13.5% for the untrained model and never rose above 13.5% in any trained version. That is like long division for the 7-year-old: no amount of tutoring helped, because the child cannot yet hold all the steps in their head.
3. **More study stopped helping.** Step 2,000 and step 4,000 scored the same.
4. **It still makes up column names.** Between 80 and 100 answers in every 1,000 fail to run, in every version, mostly because the model uses a column that does not exist. A small model loses track of the details of the schema it was just shown.
5. **Learning new things still costs old things.** Even the best version breaks about 44 questions the untrained model got right. A small model has little spare room, so new knowledge pushes some old knowledge out.

### What a bigger model costs

Nothing is free. Going from 0.8 billion to 4 billion parameters means:

| | Small model (0.8B) | Bigger model (4B) |
|---|---|---|
| Download | about 1.7 GB | about 5 GB for a compressed copy (over 9 GB uncompressed) |
| Memory while running | a few GB | several times more |
| Speed | very fast | noticeably slower |
| Training time | about 6 minutes | much longer |
| Training memory | fits after the Step 05 fixes | unknown; the same memory problem may return, bigger |

So the plan is careful: first just **measure** the bigger model with no training at all. If an untrained bigger model already beats our best trained small model, that is a lesson in itself.

### What we did not try

To be fair to the small model, one idea is untested: **more training examples.** We used 2,000 of the 100,000 available. More study time on the same 2,000 did not help, but new, different examples might. A bigger model is the more likely big win, which is why it comes first, but this remains an open question.

### Was the small model a waste of time?

No. Because it trains in 6 minutes, we could afford to run four trainings and a dozen evaluations in one morning, and learn how scale, layers and training length behave. Doing the same learning on a big model would have taken days. **Learn on a small model, then apply what you learned to a big one.**

## 7. The final score for the small model

Every choice (scale 5, 4 layers, the step-2,000 checkpoint) was made using validation questions. With the choices fixed, the test set was used once.

```bash
python 05_lora_finetune/evaluate_mlx.py --name final_small_test --adapter-path 06_experiments/ckpt_exp3_2000
python 06_experiments/compare_runs.py 05_lora_finetune/results/base_test1000.json 05_lora_finetune/results/final_small_test.json
```

### Result on 1,000 unseen test questions

| | Base model | First fine-tune (Step 05) | Tuned fine-tune (this step) |
|---|---|---|---|
| **Correct** | 553 (55.3%) | 589 (58.9%) | **632 (63.2%)** |
| Invalid SQL | 110 | 89 | 84 |
| Wrong result | 337 | 322 | 284 |

| Comparison | Fixed | Broken | p-value |
|---|---|---|---|
| Base → tuned fine-tune | 135 | 56 | below 0.001 |
| First fine-tune → tuned fine-tune | 96 | 53 | 0.001 |

| Question type | Questions | Base | First fine-tune | Tuned fine-tune |
|---|---|---|---|---|
| Basic SQL | 541 | 74.3% | 73.9% | 80.0% |
| Aggregation | 227 | 37.9% | 48.0% | 53.7% |
| Single join | 140 | 33.6% | 45.7% | 42.9% |
| Subqueries | 36 | 38.9% | 27.8% | 33.3% |
| Window functions | 36 | 5.6% | 8.3% | 8.3% |
| Multiple joins | 13 | 7.7% | 15.4% | 15.4% |

What this says:

- **Fine-tuning a 0.8B model with a 3.6 MB adapter raised accuracy from 55.3% to 63.2%: +7.9 points**, on questions it had never seen.
- **The experiments doubled the gain.** The first attempt added 3.6 points; tuning the settings added another 4.3.
- **The first fine-tune's weakness is fixed.** Basic SQL was flat at 74% after the first attempt; it is now 80%.
- **Validation predicted the test score.** The chosen checkpoint scored 63.6% on validation and 63.2% on test. When those two agree, the selection process was sound. A test score far below validation would mean the choices had been over-fitted to the validation questions.
- **The hard categories are still hard.** Window functions: 3 of 36. That is the limit described in the previous section.

## 8. Key concepts introduced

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
| **Epoch** | One full pass through the training data |
| **Learning curve** | The score measured at several points during training |
| **Plateau** | A learning curve that has gone flat: more training no longer helps |
| **Model capacity** | How much a model is able to learn and hold, mostly set by its size |

## 9. Lessons learned (append-only log)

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

### 2026-12-04: A null result is a result

Experiment 2 changed nothing measurable. It still earned its place: it ruled out "not enough adapter capacity" as the bottleneck, and it saved us from carrying a model twice the size for no benefit. Record experiments that do not work with the same care as the ones that do.

### 2026-12-04: Do not read tea leaves in small categories

In Experiment 2, subqueries rose 7 points and single joins fell 6. With 43 and 134 questions in those categories and no overall difference, these are noise. Trust per-category numbers only when the category is large or the overall difference is real.

### 2026-12-04: When three different fixes give the same score, the limit is elsewhere

Strength, layers and training length are three unrelated levers. All three left the score in the low 60s. Getting the same result from unrelated changes is strong evidence that none of them is the bottleneck, and here the remaining suspect is the size of the model itself.

### 2026-12-04: Never trust the last checkpoint blindly

In Experiment 3 the checkpoints at steps 2,000 and 4,000 scored about 63.5%, while step 3,000 in between scored 59.8%. Had training been stopped at 3,000, the conclusion would have been that longer training hurts. Score several checkpoints.

---

[← Previous: Step 05: First LoRA fine-tune](../05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md) | [Home](../README.md) | [Next: Step 07: A bigger model →](../07_bigger_model/STEP_07_BIGGER_MODEL.md)
