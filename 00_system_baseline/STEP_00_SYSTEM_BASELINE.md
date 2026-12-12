[← Previous: Glossary](../GLOSSARY.md) | [Home](../README.md) | [Next: Step 01: Run a local model →](../01_run_local_model/STEP_01_RUN_LOCAL_MODEL.md)

# Step 00: Record your system baseline

> **Reading order:** document 3 of 18. Start at the [Home page](../README.md) if you arrived here first.

**Goal:** before installing or running anything, record how much memory, disk and GPU your Mac is using. Every later step (loading a model, training) is then measured against this starting point.

**Why it matters:** "fine-tuning used 9 GB" only means something if you know where you started.

---

## 1. One thing to understand first: unified memory

On Apple Silicon the CPU and the GPU share the same RAM. There is no separate graphics memory (VRAM). On this 36 GB machine, 36 GB is the total budget for macOS, your apps, and the model together.

## 2. Quick commands (no code needed)

| Command | What it shows |
|---|---|
| `system_profiler SPHardwareDataType` | Chip, cores, total memory |
| `df -h /` | Free disk space |
| `du -sh ~/.ollama/models` | Disk used by downloaded Ollama models |
| `memory_pressure` | Memory status and free percentage |
| `ollama ps` | Which model is loaded and how much memory it takes |
| `sudo powermetrics --samplers gpu_power -i 1000 -n 1` | GPU utilisation and power (needs sudo) |

## 3. The tracker script

File: [`monitor.py`](monitor.py)

```bash
pip install psutil

# one snapshot
python 00_system_baseline/monitor.py --label baseline

# keep sampling every 2 seconds until Ctrl+C (run in a second terminal while a model works)
python 00_system_baseline/monitor.py --label training --watch 2
```

Every snapshot is printed and appended as a row to `metrics.csv`.

### What each function does

| Function | Job |
|---|---|
| `gpu_stats()` | Runs `ioreg` (the macOS hardware registry tool) and extracts GPU utilisation and GPU memory in use. No sudo needed. |
| `ollama_models_gb()` | Adds up the size of every file under `~/.ollama/models`. |
| `snapshot(label)` | Collects one row of all metrics. |
| `main()` | Reads the command-line options and appends rows to the CSV. |

### What each column means

| Column | Meaning |
|---|---|
| `label` | Your tag for what was happening (`baseline`, `model_loaded`, `training`) |
| `cpu_percent` | CPU load across all cores |
| `ram_used_gb` | `total - available`. macOS deliberately keeps "free" memory low by caching files, so "available" is the honest number. |
| `swap_used_gb` | Memory pushed to disk. **This is the warning light:** if it grows during training, the model is too big and everything slows down. |
| `gpu_util_percent` | How busy the GPU is, for the whole system, not just your model |
| `gpu_mem_gb` | Memory the GPU currently has in use |
| `disk_free_gb` | Free disk space |
| `ollama_models_gb` | Disk used by Ollama models |

## 4. Real numbers from this machine (M5 Max, 36 GB)

| Label | CPU % | RAM used | Swap | GPU % | GPU mem | Disk free | Ollama models |
|---|---|---|---|---|---|---|---|
| `baseline` | 2.3 | 20.07 GB | 0 | 95 | 2.01 GB | 1,676.88 GB | 9.53 GB |
| `idle_check` | 3.2 | 19.70 GB | 0 | 31 | 0.77 GB | 1,676.01 GB | 9.53 GB |

How to read this:

- **About 20 GB of RAM is already in use** by macOS and open apps (browser, VS Code and so on). That leaves roughly 16 GB for models unless apps are closed before training.
- **Swap is 0**, so the machine is not under memory pressure.
- **9.53 GB of models on disk:** `qwen2.5:14b` (9.0 GB, from an earlier project) plus `qwen3.5:0.8b` (1.2 GB) minus rounding.

## 5. Lessons learned (append-only log)

### 2026-12-03: A single GPU reading is noisy

The first snapshot showed 95% GPU with only 2.3% CPU; a second one, with nothing running, showed 31%. The GPU figure is for the whole system (the display, VS Code, the browser all use it) and it is an instant reading, so it jumps around. One snapshot is not reliable for GPU load.

**Takeaway:** for GPU, use `--watch 2` for a minute and look at the trend, not one number. RAM, swap and disk are stable and fine as single snapshots.

---

[← Previous: Glossary](../GLOSSARY.md) | [Home](../README.md) | [Next: Step 01: Run a local model →](../01_run_local_model/STEP_01_RUN_LOCAL_MODEL.md)
