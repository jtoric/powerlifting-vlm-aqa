#!/usr/bin/env python3
"""Benchmark exercise classification and error detection across models x fps x videos.

Runs a grid of (model, fps, video) combinations through the same pipeline used by
analyze_lift.py, records the predicted exercise vs. ground truth, the per-run time,
and the full JSON answer. Produces:
    benchmark_results/summary.csv        - one row per (model, fps, video)
    benchmark_results/<model>__fps<f>__<video>.json  - {"meta": ..., "result": ...}

Error-detection metrics are NOT computed here - run evaluate.py on the saved
JSONs afterwards. Goal is measurement, not tuning.

Resume: a (model, fps, video) combination whose per-run JSON already exists is
skipped and its summary row is rebuilt from the saved file, so a crashed or
interrupted run can simply be restarted. A saved run is re-executed when its
inputs changed: the prompt/schema fingerprint (CONFIG_HASH) or the video file
content hash stored in its meta no longer match. Results for videos that are
no longer in labels.csv are deleted at startup (purge_stale_results). Use
--force to re-run everything unconditionally.

Prerequisites:
    - Ollama running with all models pulled (see README / `ollama pull <model>`).
    - data/labels.csv mapping each video to its lift label (python taxonomy.py init).
    - Optional: set OLLAMA_HOSTS=http://host1:port,http://host2:port to distribute
      runs across multiple Ollama instances (one per GPU).

Usage:
    python benchmark.py
    python benchmark.py --models qwen3-vl:8b --fps 0.5 1 2 --videos sq*.mp4
"""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import queue
import sys
import threading
import time
from fnmatch import fnmatch
from pathlib import Path

import ollama

from analyze_lift import ANALYSIS_PROMPT, ANALYSIS_SCHEMA, analyze, extract_frames, AnalysisError
from taxonomy import load_labels

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_MODELS = [
    "qwen3-vl:8b",
    "qwen3-vl:4b",
    "minicpm-v:8b",
    "gemma4:e4b",
]
DEFAULT_FPS_VALUES = [3.0]

DATA_DIR = Path("data")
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


# Fingerprints stored in each run's meta. Resume re-runs a combination when
# either changes: the prompt/schema in code, or the video file's content
# (e.g. a clip re-trimmed under the same name).
CONFIG_HASH = hashlib.sha256(
    (ANALYSIS_PROMPT + json.dumps(ANALYSIS_SCHEMA, sort_keys=True)).encode("utf-8")
).hexdigest()[:12]


def _video_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _json_path(model: str, fps: float, video: str) -> Path:
    return OUTPUT_DIR / f"{_safe_name(model)}__fps{fps}__{video}.json"


def _summary_row(meta: dict, result: dict | None) -> dict:
    """Build a summary CSV row from run metadata plus the model result (if any)."""
    row = {
        "model": meta["model"],
        "fps": meta["fps"],
        "video": meta["video"],
        "expected": meta["expected"],
        "predicted": meta.get("predicted", ""),
        "correct": False,
        "confidence": "",
        "seconds": meta.get("seconds", ""),
        "status": meta.get("status", "ok"),
    }
    if row["status"] == "ok" and result is not None:
        exercise = result.get("exercise") or {}
        row["predicted"] = exercise.get("label", "")
        row["confidence"] = exercise.get("confidence", "")
        row["correct"] = row["predicted"] == row["expected"]
    return row


def _load_existing_run(
    model: str, fps: float, video: str, expected: str, video_hash: str,
) -> dict | None:
    """Rebuild a summary row from a previously saved per-run JSON, or None
    when the run is missing or was produced with different inputs."""
    path = _json_path(model, fps, video)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    # Files without the meta wrapper predate the closed-set error schema;
    # treating them as done would silently mix incompatible results - re-run.
    meta = data.get("meta")
    if not meta:
        return None
    # Stale-input guard: re-run when the prompt/schema or the video content
    # changed since the run was saved. Runs from before these fields existed
    # are accepted as-is (they gain fingerprints on their next re-run).
    if meta.get("config_hash", CONFIG_HASH) != CONFIG_HASH:
        return None
    if meta.get("video_hash", video_hash) != video_hash:
        return None
    meta = {
        "model": model, "fps": fps, "video": video, "expected": expected,
    } | meta | {"status": meta.get("status", "ok")}
    return _summary_row(meta, data.get("result"))


# ---------------------------------------------------------------------------
# Single-run worker (called concurrently)
# ---------------------------------------------------------------------------


def _run_one(
    model: str,
    fps: float,
    video: str,
    frames: list[bytes],
    expected: str,
    video_hash: str,
    host: str,
    index: int,
    total: int,
) -> dict:
    with _print_lock:
        print(f"[{index}/{total}] start {model} fps={fps} {video} → {host}", file=sys.stderr)

    meta = {
        "model": model,
        "fps": fps,
        "video": video,
        "expected": expected,
        "host": host,
        "n_frames": len(frames),
        "config_hash": CONFIG_HASH,
        "video_hash": video_hash,
        "status": "ok",
    }

    t0 = time.time()
    result = None
    try:
        result = analyze(frames, model, host=host)
    except AnalysisError:
        meta["status"] = "no_analysis"
    except Exception as e:
        meta["status"] = "error"
        meta["predicted"] = f"ERROR: {e}"[:100]
    finally:
        meta["seconds"] = round(time.time() - t0, 1)

    # Save even failed runs so resume knows the combination was attempted; the
    # meta.status field distinguishes them.
    out = _json_path(model, fps, video)
    out.write_text(
        json.dumps({"meta": meta, "result": result}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    row = _summary_row(meta, result)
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


def purge_stale_results(known_videos: set[str]) -> None:
    """Delete saved runs that can no longer be evaluated: files for videos
    that are no longer in labels.csv (renamed/removed) and files in the old
    pre-meta format. Runs for videos still in the dataset are kept - that is
    what resume and multi-server splits rely on."""
    removed = 0
    for path in OUTPUT_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            video = (data.get("meta") or {}).get("video")
        except (json.JSONDecodeError, OSError):
            video = None
        if video is None or video not in known_videos:
            path.unlink()
            removed += 1
    if removed:
        print(f"Purged {removed} stale result files.", file=sys.stderr)


def run_benchmark(
    models: list[str],
    fps_values: list[float],
    video_patterns: list[str] | None = None,
    force: bool = False,
) -> list[dict]:
    """Run the grid (skipping already-saved runs) and write the summary CSV."""
    labels = load_labels()
    all_videos = {row["video"] for row in labels}
    ground_truth = {row["video"]: row["label"] for row in labels}
    if video_patterns:
        ground_truth = {
            v: l for v, l in ground_truth.items()
            if any(fnmatch(v, pat) for pat in video_patterns)
        }
    if not ground_truth:
        raise SystemExit("No videos matched. Check data/labels.csv and --videos.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    purge_stale_results(all_videos)

    hosts = os.environ.get("OLLAMA_HOSTS", "http://localhost:11434").split(",")
    for host in hosts:
        ensure_models(models, host)

    videos = sorted(ground_truth)
    combinations = [
        (model, fps, video)
        for model in models
        for fps in fps_values
        for video in videos
    ]

    video_hashes = {video: _video_hash(DATA_DIR / video) for video in videos}

    # Resume: split into already-done runs (summary rebuilt from disk) and
    # combinations that still need to execute.
    done_rows: list[dict] = []
    todo: list[tuple[str, float, str]] = []
    for model, fps, video in combinations:
        row = None if force else _load_existing_run(
            model, fps, video, ground_truth[video], video_hashes[video]
        )
        if row is not None:
            done_rows.append(row)
        else:
            todo.append((model, fps, video))
    if done_rows:
        print(f"Resume: {len(done_rows)} runs already saved, "
              f"{len(todo)} to go.", file=sys.stderr)
    total = len(todo)

    print("Extracting frames...", file=sys.stderr)
    needed = {(video, fps) for _, fps, video in todo}
    frames_cache = {
        (video, fps): extract_frames(str(DATA_DIR / video), fps)
        for video, fps in sorted(needed)
    }

    host_queue: queue.Queue[str] = queue.Queue()
    for host in hosts:
        host_queue.put(host)

    def _worker(model, fps, video, index):
        host = host_queue.get()
        try:
            return _run_one(
                model, fps, video,
                frames_cache[(video, fps)],
                ground_truth[video],
                video_hashes[video],
                host, index, total,
            )
        finally:
            host_queue.put(host)

    rows = list(done_rows)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as executor:
        futures = [
            executor.submit(_worker, model, fps, video, i + 1)
            for i, (model, fps, video) in enumerate(todo)
        ]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())

    rows.sort(key=lambda r: (
        models.index(r["model"]),
        fps_values.index(r["fps"]),
        r["video"],
    ))

    _write_summary(rows)
    _print_aggregates(rows, models, fps_values)
    return rows


def _write_summary(rows: list[dict]) -> None:
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSummary written to: {SUMMARY_CSV}", file=sys.stderr)


def _print_aggregates(rows: list[dict], models: list[str], fps_values: list[float]) -> None:
    """Print accuracy per model and per (model, fps), plus average time."""
    print("\n=== Accuracy per model ===")
    for model in models:
        model_rows = [r for r in rows if r["model"] == model]
        correct = sum(1 for r in model_rows if r["correct"])
        avg_s = _avg_seconds(model_rows)
        print(f"  {model:16s} {correct}/{len(model_rows)} correct  (avg {avg_s}s)")

    if len(fps_values) > 1:
        print("\n=== Accuracy per model x fps ===")
        for model in models:
            for fps in fps_values:
                cell = [r for r in rows if r["model"] == model and r["fps"] == fps]
                correct = sum(1 for r in cell if r["correct"])
                print(f"  {model:16s} fps={fps}: {correct}/{len(cell)}")


def _avg_seconds(rows: list[dict]) -> float:
    times = [r["seconds"] for r in rows if isinstance(r["seconds"], (int, float))]
    return round(sum(times) / len(times), 1) if times else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help=f"Ollama models to run (default: {DEFAULT_MODELS})")
    parser.add_argument("--fps", nargs="+", type=float, default=DEFAULT_FPS_VALUES,
                        help=f"Sampling fps values (default: {DEFAULT_FPS_VALUES})")
    parser.add_argument("--videos", nargs="+", default=None, metavar="GLOB",
                        help="Only run videos matching these glob patterns "
                        "(default: all videos in data/labels.csv)")
    parser.add_argument("--force", action="store_true",
                        help="Re-run combinations even if their JSON already exists")
    args = parser.parse_args()
    run_benchmark(args.models, args.fps, args.videos, args.force)


if __name__ == "__main__":
    main()
