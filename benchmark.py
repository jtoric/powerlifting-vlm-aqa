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

Usage:
    python benchmark.py
"""

import csv
import sys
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


def ensure_models(models: list[str]) -> None:
    """Pull any configured model that is not already available in Ollama.

    Makes the benchmark self-contained (works the same locally and in Docker,
    where the container has no Ollama CLI to pre-pull with).
    """
    installed = {m.model for m in ollama.list().models}
    for model in models:
        if model not in installed:
            print(f"Pulling {model} (not found locally)...", file=sys.stderr)
            ollama.pull(model)


def _safe_name(text: str) -> str:
    """Make a string safe for use in a filename (model tags contain ':' and '/')."""
    return text.replace(":", "_").replace("/", "_")


def _save_full_json(model: str, fps: float, video: str, result: dict) -> None:
    import json

    out = OUTPUT_DIR / f"{_safe_name(model)}__fps{fps}__{video}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


def run_benchmark() -> list[dict]:
    """Run the full grid and return the rows written to the summary CSV."""
    ground_truth = load_ground_truth()
    ensure_models(MODELS)
    OUTPUT_DIR.mkdir(exist_ok=True)

    videos = list(ground_truth)
    total = len(MODELS) * len(FPS_VALUES) * len(videos)

    # Extract frames once per (video, fps) - frames are independent of the model.
    print("Extracting frames...", file=sys.stderr)
    frames_cache: dict[tuple[str, float], list[bytes]] = {}
    for video in videos:
        for fps in FPS_VALUES:
            frames_cache[(video, fps)] = extract_frames(str(DATA_DIR / video), fps)

    rows: list[dict] = []
    i = 0
    for model in MODELS:
        for fps in FPS_VALUES:
            for video in videos:
                i += 1
                expected = ground_truth[video]
                print(f"[{i}/{total}] {model} fps={fps} {video}", file=sys.stderr)

                frames = frames_cache[(video, fps)]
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
                try:
                    result = analyze(frames, model)
                except AnalysisError:
                    row["status"] = "no_analysis"
                except Exception as e:  # keep the grid running on any model error
                    row["status"] = "error"
                    row["predicted"] = f"ERROR: {e}"[:100]
                finally:
                    row["seconds"] = round(time.time() - t0, 1)

                if row["status"] == "ok":
                    exercise = result.get("exercise") or {}
                    predicted = exercise.get("label", "")
                    row["predicted"] = predicted
                    row["confidence"] = exercise.get("confidence", "")
                    row["correct"] = predicted == expected
                    _save_full_json(model, fps, video, result)

                rows.append(row)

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
