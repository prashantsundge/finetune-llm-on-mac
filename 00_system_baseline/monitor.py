


import argparse, csv, re, subprocess, time
from datetime import datetime
from pathlib import Path

import psutil

GB = 1024 ** 3


def gpu_stats():
    """Read GPU utilisation from the macOS IORegistry (no sudo needed)."""
    out = subprocess.run(
        ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
        capture_output=True, text=True,
    ).stdout
    util = re.search(r'"Device Utilization %"=(\d+)', out)
    mem = re.search(r'"In use system memory"=(\d+)', out)
    return (
        int(util.group(1)) if util else None,
        round(int(mem.group(1)) / GB, 2) if mem else None,
    )


def ollama_models_gb():
    """Disk space taken by downloaded Ollama models."""
    path = Path.home() / ".ollama" / "models"
    if not path.exists():
        return 0.0
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / GB, 2)


def snapshot(label):
    ram = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    gpu_util, gpu_mem = gpu_stats()
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "label": label,
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "ram_used_gb": round((ram.total - ram.available) / GB, 2),
        "ram_total_gb": round(ram.total / GB, 2),
        "swap_used_gb": round(psutil.swap_memory().used / GB, 2),
        "gpu_util_percent": gpu_util,
        "gpu_mem_gb": gpu_mem,
        "disk_free_gb": round(disk.free / GB, 2),
        "ollama_models_gb": ollama_models_gb(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="baseline", help="what you are measuring")
    p.add_argument("--watch", type=float, default=0, help="seconds between samples; 0 = one snapshot")
    p.add_argument("--out", default="00_system_baseline/metrics.csv")
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()

    with out.open("a", newline="") as f:
        writer = None
        while True:
            row = snapshot(args.label)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                if new_file:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row)
            if not args.watch:
                break
            time.sleep(args.watch)


if __name__ == "__main__":
    main()