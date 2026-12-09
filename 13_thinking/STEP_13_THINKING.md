[← Previous: Step 12: A fairer ruler](../12_fair_scoring/STEP_12_FAIR_SCORING.md) | [Home](../README.md) | [Next: Step 14: Several attempts, then vote →](../14_vote/STEP_14_VOTING.md)

# Step 13: Let the model think first

> **Reading order:** document 15 of 16. Start at the [Home page](../README.md) if you arrived here first.

**Part 2, lever 3.** The first lever aimed at the model's real mistakes.

**Goal:** find out whether letting the model reason before answering produces better SQL.

**Result:** no. Thinking made answers almost five times slower and did not make them more correct. Under the fair ruler the two settings are identical (77.7% and 77.3%). This lever is dropped.

---

## 1. The idea in simple words

Until now the model has had to write the SQL the moment it finished reading the question, like a student who must answer immediately. For an easy sum that is fine. For a hard one, most people do better with scrap paper: work it out, then write the answer.

**Thinking** is the model's scrap paper. It writes its reasoning inside a `<think>` block, which we throw away, and then writes the SQL.

It was switched off in Step 01 because the tiny 0.8B model went round in circles for 185 lines just to say "hi". The 4B model is much more capable, so it deserved a fresh test.

## 2. Hypothesis, prediction and test

- **Hypothesis:** reasoning first helps on questions with several moving parts.
- **Prediction:** gains on joins, subqueries and aggregation; little change on basic SQL; much slower.
- **The one change:** thinking off → on. Same untrained 4B model, same prompt, same questions.

**Why the untrained model.** The fine-tuned adapter was trained with thinking switched off. Turning thinking on for it would change two things at once.

**Why only 300 questions.** A thinking answer can be many times longer than a plain one, so 1,000 questions could take hours. The validation set was shuffled when it was built, so its first 300 questions are a fair random slice. The cost is a blunter ruler: 300 questions can only detect an effect of roughly 5 points or more.

## 3. The code change

File: [`evaluate_mlx.py`](../05_lora_finetune/evaluate_mlx.py) gained a `--think` flag.

| Change | Reason |
|---|---|
| `enable_thinking=think` | Switches the scrap paper on or off. As Step 05 showed, this only changes how the prompt ends. |
| `max_tokens=2048` when thinking | Reasoning needs room. The usual 300 tokens would cut it off before the answer. |
| `if "</think>" not in text: return ""` | If the model is still thinking when it hits the limit, it never wrote an answer. That counts as wrong. |
| `text.split("</think>")[-1]` | Keeps only what comes after the reasoning: the SQL. |

```bash
# baseline on the same 300 questions
python 05_lora_finetune/evaluate_mlx.py --name base4b_valid300 --model mlx-community/Qwen3.5-4B-8bit \
    --data 03_dataset/data/valid_eval.jsonl --limit 300

# smoke test, then the full 300 with thinking
python 05_lora_finetune/evaluate_mlx.py --name think_smoke --model mlx-community/Qwen3.5-4B-8bit \
    --data 03_dataset/data/valid_eval.jsonl --limit 5 --think
caffeinate -i python 05_lora_finetune/evaluate_mlx.py --name base4b_think_valid300 \
    --model mlx-community/Qwen3.5-4B-8bit --data 03_dataset/data/valid_eval.jsonl --limit 300 --think
```

## 4. Result on 300 validation questions

| | Thinking off | Thinking on |
|---|---|---|
| **Strict score** | 74.7% | 71.7% |
| **Fair score** | 77.7% | 77.3% |
| Invalid SQL | 8 | 11 |
| Never finished thinking | | 1 |
| **Time for 300 questions** | **4.2 minutes** | **20.4 minutes** |

Head to head on the strict score: 11 questions fixed, 20 broken, p = 0.15. Not a reliable difference.

| Question type | Questions | Off | On |
|---|---|---|---|
| Basic SQL | 172 | 83.7% | 82.6% |
| Aggregation | 52 | 61.5% | 51.9% |
| Single join | 41 | 70.7% | 70.7% |
| Subqueries | 13 | 61.5% | 53.8% |
| Window functions | 11 | 27.3% | 18.2% |
| Multiple joins | 6 | 83.3% | 83.3% |

## 5. What this says

### The prediction was wrong

Thinking was expected to help most on joins, subqueries and aggregation. Joins did not move. Subqueries and aggregation went *down*. Nothing went up.

### The two rulers tell slightly different stories, and both matter

- **Strict:** thinking looks 3 points worse.
- **Fair:** the two are the same (77.7% and 77.3%).

Putting those together: thinking did not make the model more or less *correct*. It made the model more likely to add extra columns, which the strict ruler punishes. After reasoning about a question at length, the model tends to give a fuller answer than was asked for.

This is the second time the fair ruler from Step 12 has changed the reading of a result. Without it, the conclusion would have been "thinking hurts". The more accurate conclusion is "thinking does nothing for correctness and loosens the output format".

### It costs nearly five times as long

20.4 minutes against 4.2. Even if thinking had gained a point or two, that price would be hard to justify. With no gain, the decision is easy.

### Looking at individual questions

Thinking did fix some real mistakes:

```sql
-- Question: What is the maximum cost of a project in the Southeast, and what is its ID?
-- Off (wrong): SELECT MAX(cost), id FROM projects WHERE region = 'Southeast';
-- On (right):  SELECT id, cost FROM projects WHERE region = 'Southeast' ORDER BY cost DESC LIMIT 1;
```

and it introduced others:

```sql
-- Question: average population of polar bears ... for the last 5 years
-- Off (accepted): SELECT AVG(population) FROM arctic_polar_bears ORDER BY year DESC LIMIT 5;
-- On (invalid):   SELECT AVG(population) FROM arctic_polar_bears WHERE year >= YEAR(CURRENT_DATE) - 4
--                 YEAR() is not a SQLite function, so the query crashes
```

In the second case the reasoning led the model to a more "textbook" query in the wrong SQL dialect. More reasoning is not automatically better reasoning.

### Why it probably did not help

These are possible explanations, not proven ones:

- **The questions are mostly not reasoning problems.** A typical question here needs one or two tables and a filter. The model's mistakes are more often about *reading* the question (which column, which filter value) than about working through steps.
- **A 4B model's reasoning is limited.** Thinking helps most when the thinking itself is reliable.
- **The system prompt asks for only a query.** That instruction may pull against long reasoning.

## 6. Decision

**Thinking stays off.** It adds a large cost and no correctness. The lever is dropped for this task and this model.

It was run on 300 questions, so a small effect in either direction cannot be ruled out. Nothing in the result suggests a full 1,000-question run would be worth more than an hour of computing, so it was not done.

## 7. Key concepts

| Term | Meaning |
|---|---|
| **Thinking / reasoning mode** | Letting a model write out its reasoning before the final answer |
| **Latency** | How long one answer takes to arrive |
| **Cost/benefit** | Weighing what a change gains against what it costs in time, memory or money |
| **SQL dialect** | The version of SQL a particular database speaks. A query valid in MySQL can fail in SQLite. |

## 8. Lessons learned (append-only log)

### 2026-12-08: A popular technique is still a hypothesis

"Let the model think" is widely recommended and often helps. Here it did not. A technique working elsewhere is a reason to test it, not a reason to assume it.

### 2026-12-08: Measure the cost in the same table as the benefit

Accuracy alone would have shown "about the same". Putting the time next to it (4.2 against 20.4 minutes) turned a shrug into a clear decision.

### 2026-12-08: Two rulers prevented a wrong conclusion

On the strict score alone, thinking appears to make the model worse. The fair score shows correctness unchanged and only the output shape affected. Keep both rulers in every comparison from now on.

### 2026-12-08: Knowing when not to run the bigger test

A 300-question run cannot prove a small effect is absent. But the full run would cost over an hour, and nothing in the data pointed to a gain. Spending effort where the evidence points is part of the method.

---

[← Previous: Step 12: A fairer ruler](../12_fair_scoring/STEP_12_FAIR_SCORING.md) | [Home](../README.md) | [Next: Step 14: Several attempts, then vote →](../14_vote/STEP_14_VOTING.md)
