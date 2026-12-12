[← Previous: Step 14: Several attempts, then vote](../14_vote/STEP_14_VOTING.md) | [Home](../README.md) | [Next: Step 16: A bigger library of examples →](../16_bigger_library/STEP_16_BIGGER_LIBRARY.md)

# Step 15: Show the model similar solved examples

> **Reading order:** document 17 of 18. Start at the [Home page](../README.md) if you arrived here first.

**Part 2, lever 5.** The first lever that changes what the model *knows* when it answers.

**Goal:** before each question, find a few similar questions that already have correct answers, put them in the prompt, and see whether the model answers better.

**Result:** it works for the untrained model and adds nothing to the fine-tuned one.

| Model | Without examples | With 3 examples |
|---|---|---|
| 4B, untrained | 74.2% | **77.8%** (real gain) |
| 4B, fine-tuned | 78.0% | 78.8% (no reliable difference) |

**The headline: an untrained model shown three examples (77.8%) matches a fine-tuned model shown none (78.0%).** Three worked examples in the prompt did the same job as 20 minutes of training.

---

## 1. The idea in simple words

Until now every question was a closed-book exam: the model got the schema and the question, nothing else. This step makes it an open-book exam. Before each question the model is shown three similar questions with their correct answers, like a student given worked examples before attempting a problem.

| Term | Meaning |
|---|---|
| **Zero-shot** | No examples in the prompt. What we did until now. |
| **Few-shot** | A few solved examples in the prompt. "Shot" just means "example". |
| **Retrieval** | Searching a collection to find the most relevant items |
| **In-context learning** | A model picking up a pattern from examples in its prompt, with no training |

### Fine-tuning and few-shot both teach by example

| | Fine-tuning | Few-shot |
|---|---|---|
| Where the lessons go | Into the model's weights | Into the prompt |
| How long they last | Permanently | Only for that one question |
| Training needed | Yes | No |
| Cost per question | Normal | Higher: the prompt is longer |
| Changing the examples | Retrain | Edit a file |

## 2. How "similar" is decided: TF-IDF

Two questions are treated as similar if they share words, and **rare words count for more than common ones**.

"What is the total ..." appears in hundreds of questions, so sharing those words means little. "Marine species" and "Indian Ocean" are rare, so sharing them means a lot. That weighting is called **TF-IDF**.

A real example from the run. For the question *"Which marine species are endemic to the Indian Ocean?"* the three examples found were:

- How many marine species are affected by ocean acidification in the Indian Ocean?
- What is the average maximum depth of marine species habitats in the Indian Ocean?
- What percentage of marine protected areas are in the Indian ocean?

All on the right topic. But notice the limit: it matches on **subject**, not on **the kind of SQL needed**. The question needs a simple filter; the first example is a counting query. Word matching cannot see the shape of the answer.

## 3. Hypothesis and prediction

- **Hypothesis:** worked examples help the model write the right kind of query.
- **Prediction:** a clear gain for the untrained model, which has never seen this dataset's style; a smaller gain or none for the fine-tuned model, which was trained on these same 2,000 examples.
- **Guard against leakage:** examples come only from the training set. No validation question also appears among the training questions (checked: 0 overlaps).

## 4. The script

File: [`evaluate_few_shot.py`](evaluate_few_shot.py)

```bash
caffeinate -i python 15_few_shot/evaluate_few_shot.py --name fewshot3_base4b_valid \
    --model mlx-community/Qwen3.5-4B-8bit
caffeinate -i python 15_few_shot/evaluate_few_shot.py --name fewshot3_qlora4b_valid \
    --model mlx-community/Qwen3.5-4B-8bit --adapter-path 07_bigger_model/final_adapter_big
```

| Part | What it does |
|---|---|
| `words()` | Splits a question into lowercase words |
| `Retriever.__init__` | Reads all 2,000 training questions once and works out how rare each word is |
| `self.idf` | The rarity weight for each word. A word found in few questions gets a high number. |
| `_weigh()` | Turns a question into weighted words, scaled so long and short questions compare fairly |
| `top()` | Scores the new question against every training question and returns the best `k` |
| `build_prompt()` | Adds each example as a past user question followed by the assistant's answer, then the real question last. The model sees a conversation in which it has already answered three similar questions correctly. |
| `"shots"` in the results | Records which examples were shown for each question |

The search itself is fast: scoring one question against all 2,000 takes about a thousandth of a second.

## 5. Result on 1,000 validation questions

| Configuration | Strict | Fair | Invalid SQL |
|---|---|---|---|
| 4B untrained | 74.2% | 76.8% | 25 |
| 4B untrained + 3 examples | **77.8%** | 80.0% | 22 |
| 4B fine-tuned | 78.0% | 80.3% | 12 |
| 4B fine-tuned + 3 examples | 78.8% | 81.0% | 6 |

| Comparison | Fixed | Broken | p-value | Verdict |
|---|---|---|---|---|
| Untrained: no examples → 3 examples | 60 | 24 | below 0.001 | **real gain** |
| Fine-tuned: no examples → 3 examples | 46 | 38 | 0.45 | no reliable difference |
| Fine-tuned (no examples) vs untrained + 3 examples | 48 | 50 | 0.92 | **the same** |
| Untrained + 3 examples vs fine-tuned + 3 examples | 34 | 24 | 0.24 | no reliable difference |

| Question type | Questions | Untrained | Untrained + 3 | Fine-tuned | Fine-tuned + 3 |
|---|---|---|---|---|---|
| Basic SQL | 528 | 85.2% | 87.9% | 88.1% | 88.1% |
| Aggregation | 223 | 65.0% | 69.5% | 70.4% | 71.7% |
| Single join | 134 | 65.7% | 75.4% | 73.1% | 79.1% |
| Subqueries | 43 | 74.4% | 69.8% | 72.1% | 62.8% |
| Window functions | 37 | 21.6% | 16.2% | 21.6% | 24.3% |
| Multiple joins | 22 | 63.6% | 68.2% | 77.3% | 77.3% |

## 6. What this says

### Three examples did the work of a fine-tune

The untrained model with three examples (77.8%) and the fine-tuned model with none (78.0%) are indistinguishable: 48 questions went one way and 50 the other.

Both methods taught the model the same thing, the habits of this dataset, from the same 2,000 examples. One stored the lessons in the weights; the other handed over the three most relevant lessons at the moment of the question.

### Doing both adds almost nothing

Giving the fine-tuned model examples moved it from 78.0% to 78.8%, with 46 fixed and 38 broken. That is not a reliable gain.

In simple words: the fine-tuned model has already studied these examples. Showing it three of them again is like handing a student the notes they have already memorised.

### The gain is where examples would be expected to help

Single joins rose the most for the untrained model (65.7% to 75.4%). Seeing how a similar join was written is exactly the kind of hint a worked example gives. Small categories (subqueries, window functions) moved in both directions, which with 37 to 43 questions is noise.

### So which should you use?

| Choose few-shot when | Choose fine-tuning when |
|---|---|
| You cannot or do not want to train | You answer many questions and prompt length costs you |
| Your examples change often | You want the fastest, shortest prompts |
| You are trying an idea quickly | The model must run where no example store is available |
| You use a model you can only prompt, not train | You need behaviour that is hard to show in a few examples |

For one person on a laptop, few-shot gave the same accuracy with no training. For a service handling heavy traffic, every prompt carrying three extra examples adds up, and fine-tuning pays for itself.

## 7. Limits of this version

- **Word matching finds the right subject, not the right kind of query.** A smarter search (for example **embeddings**, which compare meaning instead of words) might find examples with the right SQL shape.
- **The library is small.** Only 2,000 examples are searched, out of 100,000 available. A bigger library means closer matches. This is the natural next experiment, and it needs no training.
- **Only `k = 3` was tried.** One or five examples might behave differently.

## 8. Key concepts

| Term | Meaning |
|---|---|
| **Few-shot prompting** | Putting a few solved examples in the prompt |
| **Zero-shot** | No examples in the prompt |
| **In-context learning** | Learning a pattern from the prompt alone, without changing the weights |
| **Retrieval** | Searching a collection for the most relevant items |
| **TF-IDF** | A way to score word overlap in which rare words count for more |
| **Cosine similarity** | A number from 0 to 1 for how alike two weighted word lists are |
| **Dynamic few-shot** | Choosing different examples for each question, instead of the same fixed ones |
| **Embeddings** | Turning text into numbers that capture meaning, so "car" and "vehicle" come out close |

## 9. Lessons learned (append-only log)

### 2026-12-12: Try the cheap version of an idea before the expensive one

Fine-tuning took a memory crash, three experiments and hours of work to reach 78.0%. Three retrieved examples reached 77.8% with no training at all. Had few-shot been tried first, it would have set the bar that fine-tuning needed to beat. Prompting first, then retrieval, then training is the usual order of effort.

### 2026-12-12: Two ways of delivering the same information do not add up

Fine-tuning and few-shot both drew on the same 2,000 examples. Each alone gave about +3.7 points; together they gave +4.6, not +7. When two improvements teach the same thing, you get the benefit once.

### 2026-12-12: The prediction was right this time, and that is worth recording too

It was predicted that examples would help the untrained model and not the fine-tuned one. That is what happened. Writing predictions down beforehand, and noting when they hold as well as when they fail, is how you find out whether your understanding of the system is improving.

---

[← Previous: Step 14: Several attempts, then vote](../14_vote/STEP_14_VOTING.md) | [Home](../README.md) | [Next: Step 16: A bigger library of examples →](../16_bigger_library/STEP_16_BIGGER_LIBRARY.md)
