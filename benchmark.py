#!/usr/bin/env python3
"""Benchmark exercise classification across models x fps x videos.

Runs a grid of (model, fps, video) combinations through the same pipeline used by
analyze_lift.py, records the predicted exercise vs. ground truth, the per-run time,
and the full JSON answer. Produces:
    benchmark_results/summary.csv        - one row per (model, fps, video)
    benchmark_results/<model>__fps<f>__<video>.json  - full model answer

Goal is measurement, not tuning: this does not change the prompt or analyze_lift.py.

Prerequisites:
    - Ollama running with all MODELS pulled (see README / `ollama pull <model>`).
    - data/ground_truth.csv mapping each video filename to its true label.
    - Optional: set OLLAMA_HOSTS=http://host1:port,http://host2:port to distribute
      runs across multiple Ollama instances (one per GPU).

Usage:
    python benchmark.py
"""

import concurrent.futures
import csv
import os
import queue
import sys
import threading
import time
from pathlib import Path

import ollama

from analyze_lift import analyze, extract_frames, AnalysisError

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODELS = [
    "gemma4:e4b",
    "qwen3-vl:8b",
    "minicpm-v:8b",
]
FPS_VALUES = [1.0, 3.0]

DATA_DIR = Path("data")
GROUND_TRUTH_CSV = DATA_DIR / "ground_truth.csv"
OUTPUT_DIR = Path("benchmark_results")
SUMMARY_CSV = OUTPUT_DIR / "summary.csv"

CSV_FIELDS = [
    "model",
    "fps",
    "video",
    "expected",
    "predicted",
    "correct",
    "confidence",
    "seconds",
    "status",
]

_print_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_ground_truth() -> dict[str, str]:
    """Read data/ground_truth.csv into {video_filename: expected_label}."""
    if not GROUND_TRUTH_CSV.exists():
        raise FileNotFoundError(
            f"Missing ground truth file: {GROUND_TRUTH_CSV}. "
            "Expected columns: video,label"
        )
    with GROUND_TRUTH_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {row["video"]: row["label"] for row in rows}


def ensure_models(models: list[str], host: str) -> None:
    """Pull any configured model that is not already available on the given host."""
    client = ollama.Client(host=host)
    installed = {m.model for m in client.list().models}
    for model in models:
        if model not in installed:
            print(f"[{host}] Pulling {model}...", file=sys.stderr)
            client.pull(model)


def _safe_name(text: str) -> str:
    """Make a string safe for use in a filename (model tags contain ':' and '/')."""
    return text.replace(":", "_").replace("/", "_")


def _save_full_json(model: str, fps: float, video: str, result: dict) -> None:
    import json

    out = OUTPUT_DIR / f"{_safe_name(model)}__fps{fps}__{video}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Single-run worker (called concurrently)
# ---------------------------------------------------------------------------


def _run_one(
    model: str,
    fps: float,
    video: str,
    frames: list[bytes],
    expected: str,
    host: str,
    index: int,
    total: int,
) -> dict:
    with _print_lock:
        print(f"[{index}/{total}] start {model} fps={fps} {video} → {host}", file=sys.stderr)

    row = {
        "model": model,
        "fps": fps,
        "video": video,
        "expected": expected,
        "predicted": "",
        "correct": False,
        "confidence": "",
        "seconds": "",
        "status": "ok",
    }

    t0 = time.time()
    result = None
    try:
        result = analyze(frames, model, host=host)
    except AnalysisError:
        row["status"] = "no_analysis"
    except Exception as e:
        row["status"] = "error"
        row["predicted"] = f"ERROR: {e}"[:100]
    finally:
        row["seconds"] = round(time.time() - t0, 1)

    if row["status"] == "ok" and result is not None:
        exercise = result.get("exercise") or {}
        predicted = exercise.get("label", "")
        row["predicted"] = predicted
        row["confidence"] = exercise.get("confidence", "")
        row["correct"] = predicted == expected
        _save_full_json(model, fps, video, result)

    with _print_lock:
        status = "✓" if row["correct"] else "✗"
        print(
            f"[{index}/{total}] done  {model} fps={fps} {video}"
            f" → {row.get('predicted','?')} {status} ({row['seconds']}s)",
            file=sys.stderr,
        )

    return row


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


def run_benchmark() -> list[dict]:
    """Run the full grid and return the rows written to the summary CSV."""
    ground_truth = load_ground_truth()
    OUTPUT_DIR.mkdir(exist_ok=True)

    hosts = os.environ.get("OLLAMA_HOSTS", "http://localhost:11434").split(",")

    for host in hosts:
        ensure_models(MODELS, host)

    videos = list(ground_truth)
    combinations = [
        (model, fps, video)
        for model in MODELS
        for fps in FPS_VALUES
        for video in videos
    ]
    total = len(combinations)

    print("Extracting frames...", file=sys.stderr)
    frames_cache: dict[tuple[str, float], list[bytes]] = {}
    for video in videos:
        for fps in FPS_VALUES:
            frames_cache[(video, fps)] = extract_frames(str(DATA_DIR / video), fps)

    host_queue: queue.Queue[str] = queue.Queue()
    for host in hosts:
        host_queue.put(host)

    def _worker(model, fps, video, frames, expected, index):
        host = host_queue.get()
        try:
            return _run_one(model, fps, video, frames, expected, host, index, total)
        finally:
            host_queue.put(host)

    rows: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as executor:
        futures = {
            executor.submit(
                _worker,
                model, fps, video,
                frames_cache[(video, fps)],
                ground_truth[video],
                i + 1,
            ): (model, fps, video)
            for i, (model, fps, video) in enumerate(combinations)
        }
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())

    rows.sort(key=lambda r: (
        MODELS.index(r["model"]),
        FPS_VALUES.index(r["fps"]),
        r["video"],
    ))

    _write_summary(rows)
    _print_aggregates(rows)
    return rows


def _write_summary(rows: list[dict]) -> None:
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSummary written to: {SUMMARY_CSV}", file=sys.stderr)


def _print_aggregates(rows: list[dict]) -> None:
    """Print accuracy per model and per (model, fps), plus average time."""
    print("\n=== Accuracy per model ===")
    for model in MODELS:
        model_rows = [r for r in rows if r["model"] == model]
        correct = sum(1 for r in model_rows if r["correct"])
        avg_s = _avg_seconds(model_rows)
        print(f"  {model:16s} {correct}/{len(model_rows)} correct  (avg {avg_s}s)")

    print("\n=== Accuracy per model x fps ===")
    for model in MODELS:
        for fps in FPS_VALUES:
            cell = [r for r in rows if r["model"] == model and r["fps"] == fps]
            correct = sum(1 for r in cell if r["correct"])
            print(f"  {model:16s} fps={fps}: {correct}/{len(cell)}")


def _avg_seconds(rows: list[dict]) -> float:
    times = [r["seconds"] for r in rows if isinstance(r["seconds"], (int, float))]
    return round(sum(times) / len(times), 1) if times else 0.0


if __name__ == "__main__":
    run_benchmark()
