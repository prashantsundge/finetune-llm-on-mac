[← Previous: Step 13: Let the model think first](../13_thinking/STEP_13_THINKING.md) | [Home](../README.md) | [Next: Step 15: Show the model similar solved examples →](../15_few_shot/STEP_15_FEW_SHOT.md)

# Step 14: Several attempts, then vote

> **Reading order:** document 16 of 18. Start at the [Home page](../README.md) if you arrived here first.

**Part 2, lever 4.**

**Goal:** ask the model the same question five times, keep the answer most attempts agree on, and see whether that beats asking once.

**Result:** voting did not raise accuracy (78.0% asking once, 77.7% with voting). But it produced something the project did not have before: **a reliable signal of when the model is unsure.** When all five attempts agree, the answer is right 88.7% of the time. When they split, it is close to a coin flip or worse.

---

## 1. The idea in simple words

Ask five people the same question separately. If four say "42" and one says "17", you trust 42.

Why this can work: there is only one way to be right, and many different ways to be wrong. So right answers tend to match each other, and wrong answers tend to scatter.

Two things are needed to do this with a model.

**Temperature.** At temperature 0 the model always picks its single most likely next word, so five attempts would be identical. Raising the temperature adds a little randomness, like asking someone to answer quickly instead of carefully, so each attempt can differ. We used 0.7.

**Voting on results, not text.** Two queries can be written differently and return the same rows. So we run all five on the database and compare what they *return*.

This method is known as **self-consistency**.

## 2. Hypothesis and prediction

- **Hypothesis:** the majority answer is right more often than a single answer.
- **Prediction:** a gain of a few points, and much higher accuracy when all five attempts agree than when they split.
- **Cost:** five times the computing per question.
- **Model:** the fine-tuned 4B, our best. All 1,000 validation questions.

## 3. The script

File: [`evaluate_vote.py`](evaluate_vote.py)

```bash
caffeinate -i python 14_vote/evaluate_vote.py --name vote5_qlora4b_valid \
    --model mlx-community/Qwen3.5-4B-8bit --adapter-path 07_bigger_model/final_adapter_big
```

| Part | What it does | Why |
|---|---|---|
| `make_sampler(temp=0.7)` | Builds the "add some randomness" rule | So attempts can differ |
| `mx.random.seed(42)` | Fixes the randomness | So the run can be repeated exactly |
| Attempt 1 with no sampler | The normal, careful, temperature-0 answer | The same run also gives the ordinary single-answer score, for free |
| `outcomes` | Each attempt's rows after running it, or nothing if it crashed | Votes are cast on results |
| `vote()` | Groups attempts by what they returned and picks the biggest group. Crashed attempts get no vote. Ties go to the group containing the earliest attempt. | Attempt 1, the careful one, breaks ties |
| `agreement` | How many attempts were in the winning group, 1 to 5 | **The confidence signal** |

**A built-in check.** Attempt 1 is exactly what Step 07 measured. Its score here came out at 78.0%, the same as before. When a new script reproduces an old number, you can trust that the new script is measuring the same thing.

## 4. Result on 1,000 validation questions

| | Asking once | Five attempts, then vote |
|---|---|---|
| **Strict score** | 78.0% | 77.7% |
| **Fair score** | 80.3% | 80.3% |
| Time | about 7.5 minutes | 38 minutes |

Voting fixed 9 questions and broke 12. No difference.

## 5. Why voting did not help

Three findings from the saved attempts explain it.

### The model is wrong in a consistent way

Of the 223 questions the voted answer got wrong, **77 were wrong with all five attempts agreeing.** The model did not waver on these. It gave the same wrong answer five times.

Voting can only fix mistakes that come from wavering. It cannot fix a belief. If you ask a child "what is 7 × 8?" five times and they are sure it is 54, you get 54 five times.

### The extra attempts are worse than the first one

| Attempt | How it was made | Accuracy |
|---|---|---|
| 1 | Carefully (temperature 0) | 78.0% |
| 2 | With randomness | 72.3% |
| 3 | With randomness | 73.5% |
| 4 | With randomness | 73.0% |
| 5 | With randomness | 73.2% |

Adding randomness costs about 5 points per attempt. So the vote is one careful voter and four less careful ones, and the four can outvote the one. That is how voting broke 12 answers that asking once had right.

### For one question in six, no attempt was right at all

| | Questions |
|---|---|
| All five attempts right | 606 |
| Some right, some wrong | 231 |
| **No attempt right** | **163** |

For 163 questions the model never produced a correct answer in five tries. No way of choosing between attempts can help those. And if we could always magically pick the best of the five, the score would be 83.7%. That is the ceiling for *any* method that only selects among this model's answers.

## 6. What voting did give us: confidence

Until now the model answered every question in the same confident tone, right or wrong. The agreement count changes that.

| Attempts that agreed | Questions | How often the answer was right |
|---|---|---|
| 5 of 5 | 683 | **88.7%** |
| 4 of 5 | 147 | 67.3% |
| 3 of 5 | 104 | 53.8% |
| 2 of 5 | 49 | 28.6% |
| 1 of 5 | 14 | 14.3% |

The pattern is clean: more agreement, more often right. That means agreement is a usable measure of how much to trust an answer.

### How a real system would use this

A wrong answer delivered confidently is worse than "I'm not sure". With the agreement count, a system can choose which questions to answer:

| Rule | Questions answered | Accuracy on those |
|---|---|---|
| Answer everything | 100% | 77.7% |
| Answer if at least 3 agree | 93.4% | 81.5% |
| Answer if at least 4 agree | 83.0% | 84.9% |
| Answer only if all 5 agree | 68.3% | 88.7% |

For the rest, the system would say "I'm not certain, could you rephrase?" or pass the question to a person.

This is called **selective answering**. It trades **coverage** (how many questions get an answer) for **accuracy** (how often those answers are right). Which row to pick depends on the cost of a wrong answer. For a dashboard a manager trusts without checking, the last row. For an analyst who reads the SQL anyway, the first.

### An important caution

**88.7% is not the model's accuracy.** It is the accuracy on the 68% of questions where the model was most sure. The model's accuracy on all questions is still 77.7%. Quoting 88.7% without saying "on the questions it chose to answer" would be misleading.

Even at full agreement, 77 of 683 answers are wrong. Confident does not mean correct.

## 7. Decision

- **As a way to raise accuracy: dropped.** No gain, five times the cost.
- **As a confidence signal: kept**, for any setting where a wrong answer is expensive. It is the only lever so far that makes the system *safer* without making the model smarter.

## 8. What this tells us about the remaining errors

Steps 13 and 14 both tried to squeeze more out of the same model: think harder, or try more times. Neither helped. Together with the 163 questions where no attempt was right, the picture is consistent: **the remaining mistakes are things the model does not know, not things it knows but fumbles.**

That points to levers that put new information in front of the model: worked examples in the prompt, and more or better training data.

## 9. Key concepts

| Term | Meaning |
|---|---|
| **Self-consistency / majority voting** | Generating several answers and keeping the most common one |
| **Temperature** | How much randomness the model uses when choosing each word |
| **Sampling** | Generating with randomness, so repeated attempts differ |
| **Confidence signal** | A number that indicates how likely an answer is to be right |
| **Calibration** | Whether stated confidence matches reality. Here: more agreement really does mean more often right. |
| **Selective answering (abstention)** | Answering only when confident, and declining otherwise |
| **Coverage** | The share of questions that get an answer |
| **Oracle / upper bound** | The best score possible if you could always pick the right attempt. A ceiling, not something achievable. |
| **Systematic vs random error** | A systematic error repeats every time; a random one varies. Voting helps only with the second. |

## 10. Lessons learned (append-only log)

### 2026-12-08: An experiment can fail at its goal and still pay off

The goal was a higher score, and that failed. The agreement table was a side product, and it is the most useful thing for real-world use that this project has produced so far. Record everything an experiment shows, not only whether it hit its target.

### 2026-12-08: Know which kind of error you have before choosing a fix

Voting and thinking both assume the model knows the answer and slips. The data says most remaining errors are consistent. Step 10 sorted failures by their shape; this step added a second useful split: does the model waver on this question, or is it sure and wrong?

### 2026-12-08: A subset accuracy is not an accuracy

88.7% was first read as "the model got 88%". It is the score on the easiest two-thirds, chosen by the model's own confidence. Always say what a percentage is a percentage *of*.

### 2026-12-08: Work out the ceiling before investing in a method

If the best of five attempts were always chosen, the score would be 83.7%. Any cleverer way of picking among attempts is capped there. One calculation shows how much a whole family of ideas could ever be worth.

---

[← Previous: Step 13: Let the model think first](../13_thinking/STEP_13_THINKING.md) | [Home](../README.md) | [Next: Step 15: Show the model similar solved examples →](../15_few_shot/STEP_15_FEW_SHOT.md)
