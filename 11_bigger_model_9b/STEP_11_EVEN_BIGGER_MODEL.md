[← Previous: Step 10: Read the failures](../10_error_analysis/STEP_10_ERROR_ANALYSIS.md) | [Home](../README.md) | [Next: Step 12: A fairer ruler →](../12_fair_scoring/STEP_12_FAIR_SCORING.md)

# Step 11: An even bigger model

> **Reading order:** document 13 of 15. Start at the [Home page](../README.md) if you arrived here first.

**Part 2, lever 1.** In Part 1, moving from a 0.8B model to a 4B model was worth far more than any fine-tuning. This step asks the obvious next question.

**Goal:** measure a model more than twice the size of the 4B, with no training, and see whether size keeps paying.

**Result:** it helps a little. 9B untrained scores 76.9% against 74.2% for 4B untrained. That is a real gain, but about seven times smaller than the previous jump in size, and it only ties our fine-tuned 4B.

---

## 1. The idea in simple words

In the school story from Step 06, the 0.8B model was a 7-year-old and the 4B model an older student. This step brings in a student who is older still.

The question is whether each extra year of age keeps adding the same number of marks. In real life it does not: the difference between a 7-year-old and a 12-year-old is huge, and the difference between a 17-year-old and a 22-year-old on the same school exam is small. Models behave the same way.

## 2. The hypothesis and the test

- **Hypothesis:** a bigger model scores higher with no training.
- **The one change:** the model, `Qwen3.5-4B-8bit` → `Qwen3.5-9B-8bit`. Same family, same 8-bit storage, same prompt, same 1,000 validation questions.
- **No training in this step.** Only measuring.

```bash
caffeinate -i python 05_lora_finetune/evaluate_mlx.py --name base9b_valid \
    --model mlx-community/Qwen3.5-9B-8bit --data 03_dataset/data/valid_eval.jsonl
```

## 3. Result on 1,000 validation questions

| Model | Training | Correct | Invalid SQL |
|---|---|---|---|
| 0.8B | none | 53.6% | 94 |
| 4B | none | 74.2% | 25 |
| 4B | fine-tuned | 78.0% | 12 |
| **9B** | **none** | **76.9%** | **16** |

| Comparison | Fixed | Broken | p-value | Verdict |
|---|---|---|---|---|
| 4B untrained → 9B untrained | 57 | 30 | 0.005 | real gain |
| 4B fine-tuned → 9B untrained | 43 | 54 | 0.31 | no difference |

| Question type | Questions | 4B | 4B fine-tuned | 9B |
|---|---|---|---|---|
| Basic SQL | 528 | 85.2% | 88.1% | 86.9% |
| Aggregation | 223 | 65.0% | 70.4% | 67.3% |
| Single join | 134 | 65.7% | 73.1% | 74.6% |
| Subqueries | 43 | 74.4% | 72.1% | 69.8% |
| Window functions | 37 | 21.6% | 21.6% | 21.6% |
| Multiple joins | 22 | 63.6% | 77.3% | 68.2% |

## 4. What this says

### Size pays less and less

| Step up in size | Parameters | Gain with no training |
|---|---|---|
| 0.8B → 4B | about 5 times more | +20.6 points |
| 4B → 9B | about 2 times more | +2.7 points |

This is **diminishing returns**. The first jump took the model from "often lost" to "usually right". After that, most of the questions it still fails are hard for a different reason, and more size alone does not reach them.

### A fine-tuned smaller model matched a bigger untrained one

The 4B model with our 8 MB adapter (78.0%) and the 9B model with nothing (76.9%) are a statistical tie. But they are not equal in cost:

| | 4B fine-tuned | 9B untrained |
|---|---|---|
| Download | about 5 GB | about 10 GB |
| Memory while running | less than half | more than double |
| Speed | faster | slower |
| Effort | 20 minutes of training | none |

**This is the practical case for fine-tuning:** it lets a smaller, cheaper, faster model do the job of a larger one. For one person asking a few questions it hardly matters. For a service answering thousands of questions a day, halving the model size is a large saving.

### One category did not move at all

Window functions: 21.6% for all three models. Three different models landing on exactly the same score is a sign that the limit is not in the models. [Step 10](../10_error_analysis/STEP_10_ERROR_ANALYSIS.md) found at least one of those questions where the reference answer itself is wrong.

## 5. What was not done

- **The 9B model was not fine-tuned.** The memory problem from Step 05 grows with model size, and the gain from fine-tuning shrank from +10 points (0.8B) to +3.8 (4B). A fine-tuned 9B would probably land a point or two above 78%, for a large cost in memory and time. It remains untested.
- **Timing was not measured cleanly.** The run reported 80 minutes for 1,000 questions, about ten times longer than the 4B model. A model twice the size should be roughly two to three times slower, so something else was slowing the machine, most likely memory shared with other apps. Treat the timing as unknown.

## 6. Key concepts

| Term | Meaning |
|---|---|
| **Diminishing returns** | Each further step of the same kind buys less than the one before |
| **Cost/quality trade-off** | A bigger model answers a little better and costs much more to run |
| **Inference cost** | What it costs, in memory, time and money, to run a model for each answer |

## 7. Lessons learned (append-only log)

### 2026-12-04: Check the next size up, then stop when it flattens

One command showed that 9B is worth 2.7 points over 4B. That is enough to know that "use a bigger model" is close to used up as a lever for this task, and that the remaining gains have to come from somewhere else.

### 2026-12-08: An unexplained timing is not a measurement

The 80-minute run time does not fit the model's size. It was recorded as "unknown" instead of being reported as the model's speed. A number you cannot explain should not go into a results table.

---

[← Previous: Step 10: Read the failures](../10_error_analysis/STEP_10_ERROR_ANALYSIS.md) | [Home](../README.md) | [Next: Step 12: A fairer ruler →](../12_fair_scoring/STEP_12_FAIR_SCORING.md)
