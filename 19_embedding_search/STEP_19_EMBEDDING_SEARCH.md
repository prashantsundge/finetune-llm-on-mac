[← Previous: Step 18: The bigger model with retrieved examples](../18_bigger_model_with_examples/STEP_18_BIGGER_MODEL_WITH_EXAMPLES.md) | [Home](../README.md) | [Next: Step 20: A bigger adapter for the bigger dataset →](../20_bigger_adapter/STEP_20_BIGGER_ADAPTER.md)

# Step 19: Search by meaning (embeddings)

> **Reading order:** document 21 of 22. Start at the [Home page](../README.md) if you arrived here first.

**Part 3, question 2.**

**Goal:** choose the three examples with a search that understands meaning, in place of one that only matches words, and see whether better-matched examples give better SQL.

**Result:** no difference. The meaning-based search picked largely different examples and the model scored the same. This is a useful null result: it says the choice of search method was not what was holding the score back.

| Validation, 1,000 questions | Word matching (TF-IDF) | Meaning matching (embeddings) | Fixed / broken | p-value |
|---|---|---|---|---|
| 4B fine-tuned + 3 examples | 80.7% | 80.2% | 28 / 33 | 0.61 |
| 4B untrained + 3 examples | 79.4% | 78.9% | 34 / 39 | 0.64 |

Fair scoring agrees: 82.3% against 82.1%, and 80.9% against 80.9%.

---

## 1. The idea in simple words

The search from Step 15 matches **words**. Look at these two questions:

- "How many users signed up last month?"
- "Count the customers who registered in the previous month"

A person sees at once that they ask the same thing. They share almost no words, so word matching gives them a score near zero.

An **embedding model** is a small model that reads a sentence and turns it into a list of numbers. Think of a huge map. Every sentence gets a pin. Sentences that mean similar things get pins close together, even when the words are different. To search, pin the new question on the map and take the three nearest pins.

| | Word matching (TF-IDF) | Meaning matching (embeddings) |
|---|---|---|
| Looks at | Which words two sentences share | What the sentences mean |
| "users signed up" vs "customers registered" | No match | Close match |
| Needs a model | No | Yes, a small one |
| Needs preparation | Almost none | Every library sentence must be pinned once |
| Also called | Lexical or keyword search | Semantic or vector search |

**Why try it:** this is the standard upgrade in real systems, and the search is the one lever in this project that clearly worked. If any part deserved improving, it was this one.

## 2. Hypothesis and prediction

- **Hypothesis:** matching by meaning finds more useful examples than matching by words.
- **Prediction (written before the run):** a small gain or a tie, leaning towards a tie. Step 16 showed that the most similar example is not always the most useful, and word matching already finds the right subject most of the time.
- **The one change:** how the three examples are chosen. Same model, same library of 56,623 examples, same number of examples.

## 3. The new concepts

| Term | Plain meaning |
|---|---|
| **Embedding** | The list of numbers a sentence is turned into. Here each list has 384 numbers. |
| **Vector** | Another word for that list of numbers |
| **Dimensions** | How many numbers are in the list. 384 here. More dimensions can hold finer shades of meaning and cost more memory. |
| **Embedding model** | The model that produces the list. It does not write text; it only reads. |
| **Similarity score (dot product / cosine)** | One number saying how close two lists point. Near 1 means almost the same meaning; near 0 means unrelated. |
| **Vector cache (or index)** | The saved lists for the whole library, so they are computed once and reused |

**The model used:** `all-MiniLM-L6-v2`, about 22 million parameters, tiny next to the 4-billion-parameter SQL model. It is one of the most widely used small embedding models. The copy used here is stored in 4-bit form to run under MLX.

**Why a small one:** it embeds all 56,623 questions in a few minutes on a laptop, and a search takes a few hundredths of a second. **The trade-off:** larger embedding models understand subtler differences. That was not tested here.

## 4. The code

File: [`embed_retriever.py`](embed_retriever.py)

```bash
pip install mlx-embeddings
python 19_embedding_search/embed_retriever.py
```

The second command is a small self-test. It embeds three sentences and prints how close they are.

| Part of the code | What it does | Why |
|---|---|---|
| `load(MODEL)` | Loads the embedding model and its tokenizer | The tokenizer cuts sentences into pieces the model can read |
| `for start in range(0, len(texts), BATCH)` | Works through the sentences 64 at a time | Faster than one at a time, and small enough to fit in memory |
| `padding=True` | Fills short sentences in a batch with blank pieces | A batch must be a neat rectangle, every row the same length |
| `truncation=True, max_length=128` | Cuts off anything past 128 pieces | The questions are short, so nothing real is lost |
| `attention_mask` | Tells the model which pieces are real and which are padding | So the blanks do not change the meaning |
| `outputs.text_embeds` | One list of 384 numbers per sentence, already scaled to length 1 | Scaling to length 1 means a simple multiplication gives the similarity |
| `np.save` / `np.load` | Writes the 56,623 lists to `library_embeddings.npy` and reads them back | The slow job runs once. The file is 87 MB and is not committed to git. |
| `self.matrix @ q` | Compares the new question with every library question in one step | 56,623 comparisons in a few thousandths of a second |
| `np.argsort(-scores)[:k]` | The positions of the k highest scores | The three nearest pins |
| the `assert` | Stops if the saved file has a different number of rows from the library | A stale cache would silently return the wrong examples |

The evaluation script from Step 15 gained one option, `--retriever`, with two values: `tfidf` (the default, so every earlier command behaves as before) and `embed`.

```bash
caffeinate -i python 15_few_shot/evaluate_few_shot.py --name embed3_qlora4b_valid --model mlx-community/Qwen3.5-4B-8bit --adapter-path 07_bigger_model/final_adapter_big --library 16_bigger_library/library.jsonl --retriever embed

caffeinate -i python 15_few_shot/evaluate_few_shot.py --name embed3_base4b_valid --model mlx-community/Qwen3.5-4B-8bit --library 16_bigger_library/library.jsonl --retriever embed
```

## 5. Results

| Validation | Strict | Fair | Against word matching: fixed / broken | p-value |
|---|---|---|---|---|
| 4B fine-tuned, word matching | 80.7% | 82.3% | | |
| 4B fine-tuned, meaning matching | 80.2% | 82.1% | 28 / 33 | 0.61 |
| 4B untrained, word matching | 79.4% | 80.9% | | |
| 4B untrained, meaning matching | 78.9% | 80.9% | 34 / 39 | 0.64 |

Both models, both rulers: no difference. The test set was not run. The plan, set before the run, was to confirm on the test set only if embeddings looked better.

## 6. The surprising part: different examples, same score

Did the two searches simply pick the same examples? No.

| Examples shared by the two searches (out of 3) | Questions | Word matching correct | Meaning matching correct |
|---|---|---|---|
| None | 265 | 210 | 204 |
| 1 | 425 | 341 | 342 |
| 2 | 264 | 217 | 218 |
| All 3 | 46 | 39 | 38 |

For more than a quarter of the questions the two searches agreed on **nothing**, and for only 46 questions out of 1,000 did they pick the same three. Yet the scores match in every row.

One real case. The question was: *"How many visitors identified as Latinx attended events in the past 6 months?"*

- Word matching returned questions with the same sentence shape: "How many visitors identified as BIPOC have attended our virtual tours in the last 6 months?"
- Meaning matching returned questions on the same topic: "How many attendees at the ArtExpo event identified as Hispanic or Latino?"

Word matching found the same **pattern**; meaning matching found the same **subject**. Both were good enough.

**What this says.** The model does not seem to need the best three examples. It needs three reasonable ones: on a similar subject, with a similar kind of query. A library of 56,623 examples holds many reasonable choices for most questions, and either search finds some. The examples appear to work as a reminder of the house style (how tables are named, how answers are laid out) more than as a solution to copy.

This also explains an earlier puzzle. In Step 16, near-copies of the question did not help. If the exact match were what mattered, they would have.

## 7. Verdict

| Question | Answer |
|---|---|
| Does meaning-based search beat word matching here? | No. A tie on both models. |
| Which one does the project keep? | Word matching. It needs no extra model, no 87 MB file and no preparation step. |
| Is embedding search useless, then? | No. See the limits below. |

**Limits. Where embeddings would be expected to win, and this test could not show it:**

- **This dataset is kind to word matching.** The questions were written by a machine in a regular style, so similar questions tend to reuse the same words. Real users phrase things in many different ways.
- **The library is huge and from the same source.** With 56,623 examples there is almost always a word-level match. With a library of 200, meaning matching might find something where words find nothing.
- **One small embedding model was tried.** A larger one might do better.
- **Only the question was embedded.** Embedding the table definitions too, or the SQL, might retrieve examples with a more similar *kind* of query.

## 8. Key concepts

| Term | Meaning |
|---|---|
| **Lexical search** | Search that matches the words themselves. TF-IDF is one kind. |
| **Semantic search** | Search that matches meaning, using embeddings |
| **Vector search** | Finding the stored lists of numbers closest to a new one |
| **Hybrid search** | Using word matching and meaning matching together and combining their scores. Common in real systems. Not tested here. |
| **Null result** | An experiment where the change made no measurable difference |
| **Retrieval quality versus answer quality** | Finding better-matched examples is one thing; the model giving better answers is another. This step improved neither measurably, and showed that the first does not guarantee the second. |

## 9. Lessons learned (append-only log)

### 2026-12-15: The fancier tool tied with the simple one

Embedding search is the standard recommendation. On this task it scored 80.2% against 80.7% for forty lines of word counting. The simple version stays. A baseline that is easy to build should always be measured first, because sometimes it is already enough.

### 2026-12-15: Check what changed, not only the score

The scores were equal, which could have meant the two searches returned the same examples. Counting the overlap showed the opposite: no shared examples for 265 questions. That turned "no difference" into a finding: the model is not sensitive to which reasonable examples it gets.

### 2026-12-15: A null result has a scope

"Embeddings did not help" is true for a machine-written dataset, a 56,623-example library from the same source, and one small embedding model. Writing the limits next to the result stops it being read as "embeddings do not help".

### 2026-12-15: Decide the next step before seeing the number

The plan said: run the test set only if embeddings look better on validation. They did not, so the test set was left alone. Every extra look at the test set makes it a little less neutral, so it is spent only when a decision depends on it.

### 2026-12-15: A second prediction that held

The prediction leaned towards a tie, based on Step 16's finding that the most similar example is not the most useful. Results from earlier steps are the best guide to later ones, when they are read for what they showed and not for what was hoped.

### 2026-12-15: An appended line joined the one before it

`echo "..." >> .gitignore` added the new rule onto the end of the previous line, because the file did not end with a line break. Both rules stopped working, and three checkpoint folders and an 87 MB file showed up as files to commit. Running `git status` before `git add` caught it. When appending to a file from the terminal, check the last line afterwards.

### 2026-12-16: A reader's question: how much could a hybrid search gain at most?

Raised by [HAOHAOnovai](https://dev.to/aiapikey) on dev.to. The numbers in section 6 are enough to put a ceiling on it without running anything.

Imagine a perfect chooser (an **oracle**) that, for every question, knows which of the two searches will lead to a correct answer and picks that one. It would get right every question that either search gets right:

| Questions | Word matching correct | Wrong with words, right with meaning | Best possible by choosing |
|---|---|---|---|
| The 265 where the searches share no examples | 210 | 9 | 219 |
| All 1,000 | 807 | 28 | 835 |

So the most a hybrid could add is 28 questions, or 2.8 points, and only with a chooser that is never wrong. A real hybrid cannot know in advance which search will work, so it would get a fraction of that. The open question now has a size: at most 2.8 points, realistically much less.

Two more readings of the same table:

- **The direction is not a result.** On the 265 full-disagreement questions, meaning matching fixed 9 and broke 15. A sign test on 24 questions gives p = 0.31. "Word matching is slightly ahead" cannot be claimed from this. A run that wants to claim it needs a few hundred such questions.
- **The 46 same-three questions are a control.** Where both searches gave the model the same three examples, the scores are level (39 and 38). The model behaves the same when its input is the same, so any difference elsewhere comes from which examples were retrieved.

The lesson: before running an experiment, check whether numbers already saved can bound its best possible outcome. If the ceiling is small, the experiment may not be worth the time.

---

[← Previous: Step 18: The bigger model with retrieved examples](../18_bigger_model_with_examples/STEP_18_BIGGER_MODEL_WITH_EXAMPLES.md) | [Home](../README.md) | [Next: Step 20: A bigger adapter for the bigger dataset →](../20_bigger_adapter/STEP_20_BIGGER_ADAPTER.md)
