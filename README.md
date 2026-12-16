# Fine-tune an LLM on your Mac, step by step

![Platform](https://img.shields.io/badge/platform-Apple%20Silicon-black)
![Runs with](https://img.shields.io/badge/runs%20with-Ollama-blue)
![Trained with](https://img.shields.io/badge/trained%20with-MLX%20%2B%20LoRA-orange)
![Python](https://img.shields.io/badge/python-3.10%2B-yellow)
![License](https://img.shields.io/badge/license-MIT-green)
![Cloud GPU](https://img.shields.io/badge/cloud%20GPU-not%20needed-brightgreen)

A hands-on course that takes you from "I have never run a local model" to "I fine-tuned one and measured the improvement", entirely on a MacBook. No cloud GPU, no API key, no cost.

**The project:** teach a model to turn English questions into SQL, and prove with numbers that fine-tuning made it better.

**The tools:** [Ollama](https://ollama.com) to run models, Apple [MLX](https://github.com/ml-explore/mlx-lm) to fine-tune with LoRA.

```mermaid
flowchart LR
    A[Base model] --> B[Run it<br/>Ollama]
    B --> C[Measure it<br/>1,000 test questions]
    C --> D[Fine-tune it<br/>MLX + LoRA]
    D --> E[Measure again]
    E --> F[Find out why<br/>error analysis]
    F --> D
```

## The result at a glance

```mermaid
xychart-beta
    title "Accuracy on 1,000 unseen test questions (%)"
    x-axis ["0.8B untrained", "0.8B fine-tuned", "4B untrained", "4B fine-tuned", "4B + examples"]
    y-axis "Correct answers (%)" 0 --> 100
    bar [55.3, 63.2, 73.1, 75.2, 77.7]
```

| | Small model (0.8B) | Bigger model (4B) |
|---|---|---|
| No training | 55.3% | 73.1% |
| Fine-tuned on a MacBook | 63.2% | 75.2% |
| Fine-tuned + similar examples in the prompt | | **77.7%** |

Three things this repo will show you that most tutorials leave out:

- **The first attempt failed.** Training ran out of memory, and the first fine-tune looked like it did nothing. The guides show how each problem was found and fixed.
- **How to know a result is real.** Every comparison reports how many questions were fixed and how many were broken, and whether the difference could be luck.
- **What did not work.** Experiments that changed nothing are written up with the same care as the ones that helped.

## See it work

The fine-tuned model answering questions about a database it has never seen ([Step 08](08_use_your_model/STEP_08_USE_YOUR_MODEL.md)):

![The fine-tuned model answering four questions in the terminal](assets/demo_terminal.png)

Four right answers are a demo, not a measurement. The measured accuracy is in the table above: about three answers in four are right.

## Who this is for

- You know basic Python and the terminal.
- You have an Apple Silicon Mac (M1 or newer, 16 GB or more recommended).
- You want to understand what every command and every line does, not just copy it.

New to the vocabulary? Start with the **[Glossary](GLOSSARY.md)**: more than 120 terms explained in plain English, with everyday comparisons.

## How to read this repo

Read the documents in this order. Every document has Previous and Next links at the top and bottom, so you can simply keep clicking Next.

1. This page
2. [Glossary](GLOSSARY.md): more than 120 terms in plain English
3. [Step 00: System baseline](00_system_baseline/STEP_00_SYSTEM_BASELINE.md)
4. [Step 01: Run a local model](01_run_local_model/STEP_01_RUN_LOCAL_MODEL.md)
5. [Step 02: Modelfile](02_modelfile/STEP_02_MODELFILE.md)
6. [Step 03: Prepare the dataset](03_dataset/STEP_03_PREPARE_DATASET.md)
7. [Step 04: Baseline evaluation](04_baseline_eval/STEP_04_BASELINE_EVALUATION.md)
8. [Step 05: First LoRA fine-tune](05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md)
9. [Step 06: Experiments](06_experiments/STEP_06_EXPERIMENTS.md)
10. [Step 07: A bigger model](07_bigger_model/STEP_07_BIGGER_MODEL.md)
11. [Step 08: Use your fine-tuned model](08_use_your_model/STEP_08_USE_YOUR_MODEL.md)
12. [Step 10: Read the failures](10_error_analysis/STEP_10_ERROR_ANALYSIS.md) (Part 2 starts here)
13. [Step 11: An even bigger model](11_bigger_model_9b/STEP_11_EVEN_BIGGER_MODEL.md)
14. [Step 12: A fairer ruler](12_fair_scoring/STEP_12_FAIR_SCORING.md)
15. [Step 13: Let the model think first](13_thinking/STEP_13_THINKING.md)
16. [Step 14: Several attempts, then vote](14_vote/STEP_14_VOTING.md)
17. [Step 15: Show the model similar solved examples](15_few_shot/STEP_15_FEW_SHOT.md)
18. [Step 16: A bigger library of examples](16_bigger_library/STEP_16_BIGGER_LIBRARY.md)
19. [Step 17: Train on five times more data](17_more_data/STEP_17_TRAIN_ON_MORE_DATA.md)
20. [Step 18: The bigger model with retrieved examples](18_bigger_model_with_examples/STEP_18_BIGGER_MODEL_WITH_EXAMPLES.md) (Part 3 starts here)
21. [Step 19: Search by meaning (embeddings)](19_embedding_search/STEP_19_EMBEDDING_SEARCH.md)
22. [Step 20: A bigger adapter for the bigger dataset](20_bigger_adapter/STEP_20_BIGGER_ADAPTER.md) (the last step)

## Results

Accuracy on 1,000 unseen test questions, scored by running the SQL and comparing results. **Strict** demands an exact match; **fair** also accepts right answers that carry extra columns.

| Model | Setup | Strict | Fair |
|---|---|---|---|
| `Qwen3.5-0.8B` | no training | 55.3% | 61.2% |
| `Qwen3.5-0.8B` | LoRA fine-tune, 3.6 MB adapter | 63.2% | 65.3% |
| `Qwen3.5-4B` | no training | 73.1% | 75.7% |
| `Qwen3.5-4B` | QLoRA fine-tune, 8.1 MB adapter (end of Part 1) | 75.2% | 77.4% |
| `Qwen3.5-4B` | fine-tune + 3 similar solved examples in the prompt (Part 2) | **77.7%** | **80.2%** |
| `Qwen3.5-9B` | no training + 3 similar solved examples in the prompt (Part 3) | 78.9% | 81.8% |

The last two rows are a tie: the 9B setup fixed 51 questions and broke 39 against the 4B setup, a gap that luck can produce. The 4B setup is about 1.5 times faster and needs less memory; the 9B setup needs no training ([Step 18](18_bigger_model_with_examples/STEP_18_BIGGER_MODEL_WITH_EXAMPLES.md)).

**From 55.3% to 77.7% on a MacBook.** What each lever was worth on the test set:

- Fine-tuning the small model: **+7.9 points** ([Step 06](06_experiments/STEP_06_EXPERIMENTS.md))
- A model five times bigger, no training: **+17.8 points** over the untrained small model ([Step 07](07_bigger_model/STEP_07_BIGGER_MODEL.md))
- Fine-tuning the big model: **+2.1 points**
- Showing it similar solved examples from a 56,623-example library: **+2.5 points** ([Step 16](16_bigger_library/STEP_16_BIGGER_LIBRARY.md))

Things that were tried and did **not** help: more adapter layers, longer training, letting the model "think" first, asking five times and voting, training on five times more data, replacing word matching with embedding search, and a four times bigger adapter. Each is written up with its numbers.

The path was not smooth, and the guides say so: the first training attempt ran out of memory, the first result looked like no improvement at all until the test set was enlarged from 200 to 1,000 questions, and readers found weaknesses in the scoring code after it was published. Results are reported as measured.

## The steps

The repo has three parts. Part 1 is a complete project on its own. Part 2 is for going further. Part 3 tests the questions Part 2 left open. **All three parts are complete.**

Each folder has one guide (named after its step) with the commands, the code explained line by line, real output from a real run, and a "lessons learned" log of what went wrong and how it was fixed.

### Part 1: Fine-tune a local model and measure it honestly

For beginners. Follow the steps in order. **Part 1 is complete.**

| Step | Topic | You learn | Status |
|---|---|---|---|
| [00](00_system_baseline/STEP_00_SYSTEM_BASELINE.md) | Record your system baseline | Unified memory, how to measure RAM, GPU, disk | Done |
| [01](01_run_local_model/STEP_01_RUN_LOCAL_MODEL.md) | Run a local model and call it from Python | Tokens, context window, streaming, thinking models | Done |
| [02](02_modelfile/STEP_02_MODELFILE.md) | Build your own model with a Modelfile | System prompts, parameters, prompting vs fine-tuning | Done |
| [03](03_dataset/STEP_03_PREPARE_DATASET.md) | Choose and prepare the dataset | JSONL, chat format, train/validation/test split, data cleaning | Done |
| [04](04_baseline_eval/STEP_04_BASELINE_EVALUATION.md) | Measure the baseline | Evaluation, execution accuracy, error analysis | Done |
| [05](05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md) | First LoRA fine-tune | LoRA, chat templates, memory limits, loss vs accuracy | Done |
| [06](06_experiments/STEP_06_EXPERIMENTS.md) | Experiments: making the fine-tune better | Sample size, validation vs test, sign test, adapter strength, learning curves, model capacity | Done |
| [07](07_bigger_model/STEP_07_BIGGER_MODEL.md) | A bigger model | Model size, quantization, QLoRA, diminishing returns, winner's curse | Done |
| [08](08_use_your_model/STEP_08_USE_YOUR_MODEL.md) | Use your fine-tuned model | Loading an adapter, a safe sandbox, demo versus evaluation | Done |

### Part 2: Raise the accuracy

For readers who have finished Part 1. One lever per step, each measured the same way: a hypothesis, one change, a validation score, and counts of questions fixed and broken.

| Step | Lever | Needs training? | Status |
|---|---|---|---|
| [10](10_error_analysis/STEP_10_ERROR_ANALYSIS.md) | Read the failures: what is truly wrong, and what is the answer key's fault | No | Done. The 30-row hand review in section 7 is left as an exercise for the reader |
| [11](11_bigger_model_9b/STEP_11_EVEN_BIGGER_MODEL.md) | An even bigger model | No | Done |
| [12](12_fair_scoring/STEP_12_FAIR_SCORING.md) | A fairer ruler: scoring that accepts right answers with extra columns | No | Done |
| [13](13_thinking/STEP_13_THINKING.md) | Let the model think before answering | No | Done: no gain, 5 times slower, dropped |
| [14](14_vote/STEP_14_VOTING.md) | Several attempts, then vote | No | Done: no gain in accuracy, but a working confidence signal |
| [15](15_few_shot/STEP_15_FEW_SHOT.md) | Show similar solved examples in the prompt | No | Done: +3.6 for the untrained model, matching the fine-tune; nothing extra on top of fine-tuning |
| [16](16_bigger_library/STEP_16_BIGGER_LIBRARY.md) | A bigger library of examples to search (2,000 → 56,623) | No | Done: best result so far, 80.7% |
| [17](17_more_data/STEP_17_TRAIN_ON_MORE_DATA.md) | Train on five times more data (2,000 → 10,000 examples) | Yes | Done: no measurable gain on the test set (76.0% against 75.2%), five times the training time |
| | Check and retry: run the SQL, feed errors back | No | Not planned: Step 10 showed at most about 1 point to gain |

#### Part 2 scoreboard

Validation accuracy on 1,000 questions. Every lever gets a row, including the ones that change nothing. **Strict** demands an exact match; **fair** also accepts right answers that carry extra columns ([Step 12](12_fair_scoring/STEP_12_FAIR_SCORING.md)).

| Configuration | Strict | Fair | Compared with | Fixed / broken (strict) | Verdict |
|---|---|---|---|---|---|
| No-signal answer: `SELECT COUNT(*)` on the first table | 5.9% | 5.9% | | | the floor for strict scoring |
| No-signal answer: `SELECT *` on the first table | 1.7% | 17.0% | | | the floor for fair scoring; shows the fair ruler can be gamed |
| 0.8B, untrained | 53.6% | 60.4% | | | |
| 0.8B, fine-tuned | 63.6% | 66.2% | 0.8B untrained | 144 / 44 | real gain; about 4 of the 10 strict points are layout, not correctness |
| 4B, untrained | 74.2% | 76.8% | | | reference for Part 2 |
| 4B, fine-tuned (Part 1 result) | 78.0% | 80.3% | 4B untrained | 58 / 20 | real gain |
| 9B, untrained | 76.9% | 79.3% | 4B untrained | 57 / 30 | real gain, far smaller than 0.8B → 4B |
| 9B, untrained | 76.9% | 79.3% | 4B fine-tuned | 43 / 54 | no difference |
| 4B, untrained, thinking on (300 questions) | 71.7% | 77.3% | same model, thinking off: 74.7% strict, 77.7% fair | 11 / 20 | no gain in correctness; about 5 times slower; dropped |
| 4B, fine-tuned, 5 attempts then vote | 77.7% | 80.3% | same model, one attempt: 78.0% strict, 80.3% fair | 9 / 12 | no gain; 5 times the cost. When all 5 attempts agree (68% of questions) the answer is right 88.7% of the time |
| 4B, untrained + 3 retrieved examples | 77.8% | 80.0% | 4B untrained | 60 / 24 | real gain; equals the fine-tuned model with no training |
| 4B, fine-tuned + 3 retrieved examples | 78.8% | 81.0% | 4B fine-tuned | 46 / 38 | no reliable difference |
| 4B, untrained + 3 examples from a 56,623 library | 79.4% | 80.9% | 4B untrained | 81 / 29 | real gain; beats the fine-tuned model with no examples |
| **4B, fine-tuned + 3 examples from a 56,623 library** | **80.7%** | **82.3%** | 4B fine-tuned | 64 / 37 | **real gain; best so far.** Not from near-copies: the gain holds with them removed. Confirmed on the test set: 77.7% strict, 80.2% fair |
| 4B, fine-tuned on 10,000 examples instead of 2,000 | 76.1% | 79.3% | 4B fine-tuned | 27 / 46 | looks worse here, but the comparison is unfair: the 78.0% model was the best of four checkpoints picked on these same questions. On the test set the two are level: 76.0% against 75.2% strict (41 fixed / 33 broken), 78.8% against 77.4% fair. No measurable gain from five times the data |

### Part 3: The open questions

Part 2 ends at **77.7% strict / 80.2% fair on the test set**. That is where Part 2 stopped, which is different from the best this dataset allows. Part 3 tests the levers that were left over.

| Step | Lever | Needs training? | Status |
|---|---|---|---|
| [18](18_bigger_model_with_examples/STEP_18_BIGGER_MODEL_WITH_EXAMPLES.md) | The 9B model with retrieved examples: the two things known to help, combined | No | Done: 81.1% validation, 78.9% test, the highest numbers so far, but a tie with the best of Part 2 (51 fixed / 39 broken on test) |
| [19](19_embedding_search/STEP_19_EMBEDDING_SEARCH.md) | Meaning-based search (embeddings) for choosing the examples, in place of word matching | No | Done: a tie (80.2% against 80.7% on validation, 28 fixed / 33 broken). The two searches picked different examples and the model scored the same. Word matching is kept |
| [20](20_bigger_adapter/STEP_20_BIGGER_ADAPTER.md) | A bigger adapter (rank 8 → 32) with the 10,000 examples: was the adapter too small to use the extra data? | Yes | Done: no. 74.4% on the test set against 76.0% for rank 8 (17 fixed / 33 broken), and not measurably better than no training. One caveat about adapter strength is explained in the guide |

**What the whole course found:** choosing the model mattered most (+17.8 points from 0.8B to 4B). Showing similar solved examples at answer time was worth as much as fine-tuning and needed no training. Fine-tuning helped the small model a lot (+7.9) and the bigger model a little (+2.1), and neither more data nor a bigger adapter enlarged that. Every route stopped near 78 to 79% on the test set, which points at the questions and the answer key as the remaining limit.

Left for readers, with the tools already in this repo: rank 32 with a lower scale, extra training examples aimed at the weakest type (window functions, 4 of 36 correct), a realistic benchmark such as BIRD, and finishing the hand review of failures in Step 10. Results are welcome as an issue or pull request.

## Quick start

```bash
git clone https://github.com/prashantsundge/finetune-llm-on-mac.git
cd finetune-llm-on-mac
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then follow the reading order below.

## Setup used for the recorded results

| | |
|---|---|
| Machine | MacBook Pro, M5 Max, 36 GB unified memory |
| Models | `Qwen3.5-0.8B` for learning, `Qwen3.5-4B` for the final result (Apache 2.0) |
| Dataset | [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (Apache 2.0) |
| Method | Supervised fine-tuning with LoRA |

Smaller Macs work too; the step guides note where to pick a smaller model.

## How this repo is written

- **One change at a time.** Every experiment changes a single thing, so the cause of any difference is clear.
- **Real output only.** Numbers and outputs in the guides come from actual runs, including the failures.
- **Append-only lessons.** Each step keeps a dated log of problems and fixes. Nothing is deleted, so you can see how the understanding grew.

## Acknowledgements

Models by the Qwen team, runtime by Ollama, training framework by Apple MLX, dataset by Gretel.

**Thanks to readers who improved this repo:**

- [eqvero](https://dev.to/eqvero), whose suggestion to test tied values found a gap in the fair scorer ([Step 12](12_fair_scoring/STEP_12_FAIR_SCORING.md), section 8).
- [Abdullah Naseer](https://dev.to/userxnom), whose questions on which ruler should be the default, and whether the format share shrinks on a bigger model, are answered in [Step 12](12_fair_scoring/STEP_12_FAIR_SCORING.md).
- [senanurcetin](https://dev.to/senanurcetin), who pointed out that the fixed-and-broken count is McNemar's test, and whose advice to put a no-signal baseline beside every headline number exposed a weakness in the fair scorer ([Step 12](12_fair_scoring/STEP_12_FAIR_SCORING.md), section 9).
- [HAOHAOnovai](https://dev.to/aiapikey), who asked for the example library to be checked against the test questions on the reference SQL as well as the question text. The check came back clean and is recorded in [Step 16](16_bigger_library/STEP_16_BIGGER_LIBRARY.md), in the lessons log.

Found a mistake or have a better way? Open an issue or comment on the write-ups. Corrections are credited here.

## License

Code and guides are released under the [MIT License](LICENSE). The training data comes from [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (Apache 2.0), and the models are from the Qwen3.5 family (Apache 2.0).
