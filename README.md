# Fine-tune an LLM on your Mac, step by step

A hands-on course that takes you from "I have never run a local model" to "I fine-tuned one and measured the improvement", entirely on a MacBook. No cloud GPU, no API key, no cost.

**The project:** teach a small model to turn English questions into SQL, and prove with numbers that fine-tuning made it better.

**The tools:** [Ollama](https://ollama.com) to run models, Apple [MLX](https://github.com/ml-explore/mlx-lm) to fine-tune with LoRA.

```
Base model  ->  run it (Ollama)  ->  measure it  ->  fine-tune it (MLX + LoRA)  ->  measure again  ->  serve it (Ollama)
```

## Who this is for

- You know basic Python and the terminal.
- You have an Apple Silicon Mac (M1 or newer, 16 GB or more recommended).
- You want to understand what every command and every line does, not just copy it.

New to the vocabulary? Start with the **[Glossary](GLOSSARY.md)**: about 80 terms explained in plain English.

## How to read this repo

Read the documents in this order. Every document has Previous and Next links at the top and bottom, so you can simply keep clicking Next.

1. This page
2. [Glossary](GLOSSARY.md): every term in plain English
3. [Step 00: System baseline](00_system_baseline/STEP_00_SYSTEM_BASELINE.md)
4. [Step 01: Run a local model](01_run_local_model/STEP_01_RUN_LOCAL_MODEL.md)
5. [Step 02: Modelfile](02_modelfile/STEP_02_MODELFILE.md)
6. [Step 03: Prepare the dataset](03_dataset/STEP_03_PREPARE_DATASET.md)
7. [Step 04: Baseline evaluation](04_baseline_eval/STEP_04_BASELINE_EVALUATION.md)
8. [Step 05: First LoRA fine-tune](05_lora_finetune/STEP_05_FIRST_LORA_FINETUNE.md)
9. [Step 06: Experiments](06_experiments/STEP_06_EXPERIMENTS.md)
10. [Step 07: A bigger model](07_bigger_model/STEP_07_BIGGER_MODEL.md)

## Results

Accuracy on 1,000 unseen test questions, scored by running the SQL and comparing results.

| Model | Training | Accuracy | SQL that fails to run |
|---|---|---|---|
| `Qwen3.5-0.8B` | none | 55.3% | 110 |
| `Qwen3.5-0.8B` | LoRA fine-tune, 3.6 MB adapter | 63.2% | 84 |
| `Qwen3.5-4B` | none | 73.1% | 29 |
| `Qwen3.5-4B` | QLoRA fine-tune, 8.1 MB adapter | **75.2%** | 17 |

**From 55.3% to 75.2% on a MacBook.** What each lever was worth:

- Fine-tuning the small model: **+7.9 points** ([Step 06](06_experiments/STEP_06_EXPERIMENTS.md))
- A model five times bigger, no training: **+17.8 points** over the untrained small model ([Step 07](07_bigger_model/STEP_07_BIGGER_MODEL.md))
- Fine-tuning the big model: **+2.1 points**

The path was not smooth, and the guides say so: the first training attempt ran out of memory, the first result looked like no improvement at all until the test set was enlarged from 200 to 1,000 questions, two of the experiments changed nothing, and the final test score came in below the validation score. Results are reported as measured.

## The steps

Each folder has one guide (named after its step) with the commands, the code explained line by line, real output from a real run, and a "lessons learned" log of what went wrong and how it was fixed.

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
| 08 | Export the fine-tuned model to Ollama | Adapters, fusing, GGUF | Planned |
| 09 | Final results and write-up | Honest reporting of results | Planned |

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
