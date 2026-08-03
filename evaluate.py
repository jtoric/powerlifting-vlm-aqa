#!/usr/bin/env python3
r"""Evaluate saved benchmark runs against the ground-truth error annotations.

Reads benchmark_results/*.json (written by benchmark.py, {"meta":..., "result":...})
and data/labels.csv, and computes per (model, fps):

    1. Lift recognition: accuracy + confusion matrix.
    2. Per-error detection (only errors of the video's true lift, only videos
       where the ground truth is present/absent - not_visible GT is excluded):
       prediction "present" counts as positive; absent / not_visible /
       not_applicable count as negative. Precision, recall, F1, support.
    3. Macro-F1 per (model, lift), per (model, track: ipf vs tech), overall
       (macro over errors with at least one positive ground-truth example).
    4. Degeneracy diagnostics: fraction of "present" predictions, not_visible
       rate, cross-lift confusion (errors of the OTHER lifts not marked
       not_applicable), and an abstention-aware F1 that drops predicted
       not_visible pairs instead of counting them as negatives.
    5. IPF verdict agreement. Both verdicts are DERIVED from per-error values
       by the same rule (taxonomy.derive_ipf_verdict): ground-truth values on
       one side, the model's error marks for the true lift on the other. The
       verdict is intentionally not a separate model output.

Outputs (benchmark_results/eval/):
    classification.csv, confusion.csv, per_error_metrics.csv,
    macro_summary.csv, diagnostics.csv, verdict_agreement.csv;
    LaTeX for the paper (\input-ready, regenerated on every run so the paper
    always shows current numbers): table_main.tex, table_per_error.tex,
    table_dataset.tex, stats.tex; and, with --figures, f1_heatmap.png
    (needs matplotlib).

Usage:
    python evaluate.py
    python evaluate.py --fps 1.0 --figures
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from taxonomy import (
    ABSENT,
    ERROR_IDS,
    LIFT_OF,
    LIFTS,
    NOT_APPLICABLE,
    NOT_VISIBLE,
    PRESENT,
    TRACK_OF,
    derive_ipf_verdict,
    load_labels,
)

RESULTS_DIR = Path("benchmark_results")
EVAL_DIR = RESULTS_DIR / "eval"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_runs(results_dir: Path, fps_filter: float | None) -> list[dict]:
    """Load all per-run JSONs: [{'model', 'fps', 'video', 'status', 'seconds',
    'result'}]. Skips files without the meta wrapper (pre-rework format)."""
    runs = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            print(f"skip {path.name}: {e}", file=sys.stderr)
            continue
        meta = data.get("meta")
        if not meta:
            print(f"skip {path.name}: no meta wrapper (old format)", file=sys.stderr)
            continue
        if fps_filter is not None and float(meta["fps"]) != fps_filter:
            continue
        runs.append(meta | {"result": data.get("result")})
    return runs


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_group(runs: list[dict], gt: dict[str, dict]) -> dict:
    """Compute all metrics for one (model, fps) group of runs."""
    ok_runs = [r for r in runs if r["status"] == "ok" and r["result"]]

    # --- 1. classification ---
    confusion = Counter()
    for r in ok_runs:
        true = gt[r["video"]]["label"]
        pred = ((r["result"].get("exercise") or {}).get("label")) or "uncertain"
        confusion[(true, pred)] += 1
    n_ok = len(ok_runs)
    n_correct = sum(c for (t, p), c in confusion.items() if t == p)

    # --- 2. per-error counts ---
    # counts[eid] = Counter with tp/fp/fn/tn, plus abstention-aware variants
    # (suffix _abst: pairs where the model predicted not_visible are dropped).
    counts: dict[str, Counter] = defaultdict(Counter)
    pred_value_counts = Counter()      # over own-lift error slots
    cross_lift_values = Counter()      # over other-lift error slots
    for r in ok_runs:
        row = gt[r["video"]]
        errors = r["result"].get("errors") or {}
        for eid in ERROR_IDS:
            pred = errors.get(eid, "")
            if LIFT_OF[eid] != row["label"]:
                cross_lift_values[pred] += 1
                continue
            pred_value_counts[pred] += 1
            truth = row[eid]
            if truth not in (PRESENT, ABSENT):
                continue  # not_visible / blank GT: excluded from scoring
            pred_pos = pred == PRESENT
            key = (
                ("tp" if pred_pos else "fn") if truth == PRESENT
                else ("fp" if pred_pos else "tn")
            )
            counts[eid][key] += 1
            if pred != NOT_VISIBLE:
                counts[eid][key + "_abst"] += 1

    per_error = {}
    for eid in ERROR_IDS:
        c = counts[eid]
        precision, recall, f1 = _prf(c["tp"], c["fp"], c["fn"])
        _, _, f1_abst = _prf(c["tp_abst"], c["fp_abst"], c["fn_abst"])
        per_error[eid] = {
            "support": c["tp"] + c["fn"],
            "n_scored": c["tp"] + c["fp"] + c["fn"] + c["tn"],
            "tp": c["tp"], "fp": c["fp"], "fn": c["fn"], "tn": c["tn"],
            "precision": precision, "recall": recall, "f1": f1,
            "f1_abstention_aware": f1_abst,
        }

    # --- 3. macro-F1 (over errors with at least one positive GT example) ---
    def macro(eids: list[str]) -> tuple[float, int]:
        scored = [per_error[e]["f1"] for e in eids if per_error[e]["support"] > 0]
        return (sum(scored) / len(scored), len(scored)) if scored else (0.0, 0)

    macros = {("all", ""): macro(ERROR_IDS)}
    for lift in LIFTS:
        macros[("lift", lift)] = macro([e for e in ERROR_IDS if LIFT_OF[e] == lift])
    for track in ("ipf", "tech"):
        macros[("track", track)] = macro([e for e in ERROR_IDS if TRACK_OF[e] == track])

    # --- 4. diagnostics ---
    n_slots = sum(pred_value_counts.values())
    n_cross = sum(cross_lift_values.values())
    diagnostics = {
        "n_runs": len(runs),
        "n_ok": n_ok,
        "present_rate": pred_value_counts[PRESENT] / n_slots if n_slots else 0.0,
        "absent_rate": pred_value_counts[ABSENT] / n_slots if n_slots else 0.0,
        "not_visible_rate": pred_value_counts[NOT_VISIBLE] / n_slots if n_slots else 0.0,
        "cross_lift_confusion_rate": (
            (n_cross - cross_lift_values[NOT_APPLICABLE]) / n_cross if n_cross else 0.0
        ),
        "avg_seconds": (
            round(sum(float(r["seconds"]) for r in runs if r.get("seconds") != "")
                  / len(runs), 1) if runs else 0.0
        ),
    }

    # --- 5. IPF verdict agreement (both sides derived by the same rule) ---
    verdict_confusion = Counter()
    for r in ok_runs:
        row = gt[r["video"]]
        gt_verdict = derive_ipf_verdict(row, row["label"])
        pred_verdict = derive_ipf_verdict(
            r["result"].get("errors") or {}, row["label"]
        )
        verdict_confusion[(gt_verdict, pred_verdict)] += 1
    decided = {
        (t, p): c for (t, p), c in verdict_confusion.items()
        if t in ("valid", "invalid") and p in ("valid", "invalid")
    }
    n_decided = sum(decided.values())
    verdict = {
        "confusion": verdict_confusion,
        "decided_agreement": (
            sum(c for (t, p), c in decided.items() if t == p) / n_decided
            if n_decided else 0.0
        ),
        "n_decided": n_decided,
        "pred_uncertain_rate": (
            sum(c for (_, p), c in verdict_confusion.items() if p == "uncertain")
            / n_ok if n_ok else 0.0
        ),
    }

    return {
        "n_ok": n_ok,
        "accuracy": n_correct / n_ok if n_ok else 0.0,
        "confusion": confusion,
        "per_error": per_error,
        "macros": macros,
        "diagnostics": diagnostics,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}", file=sys.stderr)


def write_outputs(
    results: dict[tuple[str, float], dict],
    gt: dict[str, dict],
    latex_results: dict[tuple[str, float], dict] | None = None,
) -> None:
    """Write all CSVs (from `results`) + LaTeX includes (from `latex_results`,
    defaulting to `results` - the caller restricts it to the canonical fps
    when several fps values are loaded)."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    groups = sorted(results)

    _write_csv(
        EVAL_DIR / "classification.csv",
        ["model", "fps", "n_ok", "accuracy", "avg_seconds"],
        [{
            "model": m, "fps": f, "n_ok": r["n_ok"],
            "accuracy": round(r["accuracy"], 3),
            "avg_seconds": r["diagnostics"]["avg_seconds"],
        } for (m, f), r in ((g, results[g]) for g in groups)],
    )

    _write_csv(
        EVAL_DIR / "confusion.csv",
        ["model", "fps", "true", "predicted", "count"],
        [{"model": m, "fps": f, "true": t, "predicted": p, "count": c}
         for (m, f) in groups
         for (t, p), c in sorted(results[(m, f)]["confusion"].items())],
    )

    _write_csv(
        EVAL_DIR / "per_error_metrics.csv",
        ["model", "fps", "error_id", "lift", "track", "support", "n_scored",
         "tp", "fp", "fn", "tn", "precision", "recall", "f1",
         "f1_abstention_aware"],
        [{
            "model": m, "fps": f, "error_id": eid,
            "lift": LIFT_OF[eid], "track": TRACK_OF[eid],
            **{k: (round(v, 3) if isinstance(v, float) else v)
               for k, v in results[(m, f)]["per_error"][eid].items()},
        } for (m, f) in groups for eid in ERROR_IDS],
    )

    _write_csv(
        EVAL_DIR / "macro_summary.csv",
        ["model", "fps", "scope", "scope_value", "macro_f1", "n_errors_scored"],
        [{
            "model": m, "fps": f, "scope": scope, "scope_value": value,
            "macro_f1": round(mf1, 3), "n_errors_scored": n,
        } for (m, f) in groups
          for (scope, value), (mf1, n) in results[(m, f)]["macros"].items()],
    )

    _write_csv(
        EVAL_DIR / "diagnostics.csv",
        ["model", "fps", "n_runs", "n_ok", "present_rate", "absent_rate",
         "not_visible_rate", "cross_lift_confusion_rate", "avg_seconds"],
        [{"model": m, "fps": f,
          **{k: (round(v, 3) if isinstance(v, float) else v)
             for k, v in results[(m, f)]["diagnostics"].items()}}
         for (m, f) in groups],
    )

    _write_csv(
        EVAL_DIR / "verdict_agreement.csv",
        ["model", "fps", "gt_verdict", "pred_verdict", "count",
         "decided_agreement", "n_decided", "pred_uncertain_rate"],
        [{
            "model": m, "fps": f, "gt_verdict": t, "pred_verdict": p, "count": c,
            "decided_agreement": round(results[(m, f)]["verdict"]["decided_agreement"], 3),
            "n_decided": results[(m, f)]["verdict"]["n_decided"],
            "pred_uncertain_rate": round(results[(m, f)]["verdict"]["pred_uncertain_rate"], 3),
        } for (m, f) in groups
          for (t, p), c in sorted(results[(m, f)]["verdict"]["confusion"].items())],
    )

    for name, content in latex_tables(latex_results or results, gt).items():
        (EVAL_DIR / name).write_text(content, encoding="utf-8")
        print(f"wrote {EVAL_DIR / name}", file=sys.stderr)


_GEN = "% Auto-generated by evaluate.py - do not edit by hand.\n"
_LIFT_TITLES = {"squat": "Squat", "bench_press": "Bench press",
                "deadlift": "Deadlift"}


def _esc(text: str) -> str:
    return text.replace("_", "\\_")


def _short(eid: str) -> str:
    """Human-readable error name for table rows: strip lift/track prefix."""
    return eid.split("_", 2)[2].replace("_", " ")


_MODEL_SHORT = {
    "qwen3-vl:8b": "Qwen-8B",
    "qwen3-vl:4b": "Qwen-4B",
    "qwen3-vl:32b": "Qwen-32B",
    "minicpm-v:8b": "MiniCPM",
    "gemma4:e4b": "Gemma-E4B",
}


def _model(name: str) -> str:
    return _MODEL_SHORT.get(name, _esc(name))


def latex_tables(results: dict[tuple[str, float], dict],
                 gt: dict[str, dict]) -> dict[str, str]:
    """{filename: content} of \\input-ready LaTeX for the paper."""
    groups = sorted(results)

    # --- table_main.tex: model, accuracy, macro-F1 (all/IPF/tech), time ---
    main = [_GEN, "\\begin{tabular}{lrrrrr}\n\\hline\n"
            "Model & Acc. & F1 & F1\\textsubscript{IPF} & "
            "F1\\textsubscript{tech} & s/video \\\\\n\\hline\n"]
    for m, f in groups:
        r = results[(m, f)]
        main.append(
            f"{_model(m)} & {r['accuracy']:.2f}"
            f" & {r['macros'][('all', '')][0]:.2f}"
            f" & {r['macros'][('track', 'ipf')][0]:.2f}"
            f" & {r['macros'][('track', 'tech')][0]:.2f}"
            f" & {r['diagnostics']['avg_seconds']:.0f} \\\\\n"
        )
    main.append("\\hline\n\\end{tabular}\n")

    # --- table_per_error.tex: F1 per error, grouped by lift ---
    ncols = len(groups)
    header = " & ".join(_model(m) for m, _ in groups)
    per = [_GEN, "\\begin{tabular}{l" + "r" * ncols + "}\n\\hline\n"
           f"Error (support) & {header} \\\\\n\\hline\n"]
    for lift in LIFTS:
        per.append(f"\\multicolumn{{{ncols + 1}}}{{l}}"
                   f"{{\\textit{{{_LIFT_TITLES[lift]}}}}} \\\\\n")
        for eid in ERROR_IDS:
            if LIFT_OF[eid] != lift:
                continue
            support = max(results[g]["per_error"][eid]["support"] for g in groups)
            cells = []
            for g in groups:
                pe = results[g]["per_error"][eid]
                cells.append(f"{pe['f1']:.2f}" if pe["support"] else "--")
            per.append(f"\\quad {_short(eid)} ({support}) & "
                       + " & ".join(cells) + " \\\\\n")
    per.append("\\hline\n\\end{tabular}\n")

    # --- table_dataset.tex: per-error annotation counts ---
    ds = [_GEN, "\\begin{tabular}{lrrr}\n\\hline\n"
          "Error & present & absent & not visible \\\\\n\\hline\n"]
    for lift in LIFTS:
        rows = [r for r in gt.values() if r["label"] == lift]
        ds.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{_LIFT_TITLES[lift]}}}"
                  f" ({len(rows)} videos)}} \\\\\n")
        for eid in ERROR_IDS:
            if LIFT_OF[eid] != lift:
                continue
            counts = Counter(r[eid] for r in rows)
            ds.append(f"\\quad {_short(eid)} & {counts[PRESENT]}"
                      f" & {counts[ABSENT]} & {counts[NOT_VISIBLE]} \\\\\n")
    ds.append("\\hline\n\\end{tabular}\n")

    # --- stats.tex: numeric macros usable in running text ---
    per_lift = Counter(r["label"] for r in gt.values())
    n_pos = sum(
        1 for r in gt.values() for eid in ERROR_IDS if r[eid] == PRESENT
    )
    n_invalid = sum(
        1 for r in gt.values()
        if derive_ipf_verdict(r, r["label"]) == "invalid"
    )
    stats = [
        _GEN,
        f"\\newcommand{{\\StatNVideos}}{{{len(gt)}}}\n",
        f"\\newcommand{{\\StatNSquat}}{{{per_lift['squat']}}}\n",
        f"\\newcommand{{\\StatNBench}}{{{per_lift['bench_press']}}}\n",
        f"\\newcommand{{\\StatNDeadlift}}{{{per_lift['deadlift']}}}\n",
        f"\\newcommand{{\\StatNErrors}}{{{len(ERROR_IDS)}}}\n",
        f"\\newcommand{{\\StatNPositive}}{{{n_pos}}}\n",
        f"\\newcommand{{\\StatNInvalid}}{{{n_invalid}}}\n",
        f"\\newcommand{{\\StatNModels}}{{{len(groups)}}}\n",
    ]

    return {
        "table_main.tex": "".join(main),
        "table_per_error.tex": "".join(per),
        "table_dataset.tex": "".join(ds),
        "stats.tex": "".join(stats),
    }


def fps_ablation_table(grouped: dict[tuple[str, float], list[dict]],
                       gt: dict[str, dict]) -> str | None:
    """table_fps.tex: accuracy and macro-F1 per (model x fps).

    Comparable numbers require the SAME videos at every fps, so metrics are
    computed only over the intersection of videos with an ok run in every
    (model, fps) group; models missing any fps entirely (e.g. a model run
    only at the canonical fps) are excluded. Returns None when fewer than
    two fps values are present.
    """
    fps_values = sorted({f for _, f in grouped})
    if len(fps_values) < 2:
        return None
    models = sorted(
        m for m in {m for m, _ in grouped}
        if all((m, f) in grouped for f in fps_values)
    )
    if not models:
        return None

    common: set[str] | None = None
    for m in models:
        for f in fps_values:
            vids = {r["video"] for r in grouped[(m, f)]
                    if r["status"] == "ok" and r["result"]}
            common = vids if common is None else common & vids
    if not common:
        return None

    header = " & ".join(
        f"Acc@{f:g} & F1@{f:g}" for f in fps_values
    )
    parts = [_GEN,
             f"% {len(common)} videos common to all fps values: "
             f"{', '.join(sorted(common))}\n",
             "\\begin{tabular}{l" + "rr" * len(fps_values) + "}\n\\hline\n"
             f"Model & {header} \\\\\n\\hline\n"]
    for m in models:
        cells = []
        for f in fps_values:
            subset = [r for r in grouped[(m, f)] if r["video"] in common]
            res = evaluate_group(subset, gt)
            cells.append(f"{res['accuracy']:.2f}")
            cells.append(f"{res['macros'][('all', '')][0]:.2f}")
        parts.append(f"{_model(m)} & " + " & ".join(cells) + " \\\\\n")
    parts.append("\\hline\n\\end{tabular}\n")
    return "".join(parts)


def write_heatmap(results: dict[tuple[str, float], dict]) -> None:
    """Per-error F1 heatmap (errors x model/fps groups); needs matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping heatmap", file=sys.stderr)
        return

    groups = sorted(results)
    data = [[results[g]["per_error"][eid]["f1"] for g in groups]
            for eid in ERROR_IDS]

    fig, ax = plt.subplots(
        figsize=(1.4 * len(groups) + 4, 0.32 * len(ERROR_IDS) + 1.5)
    )
    im = ax.imshow(data, vmin=0.0, vmax=1.0, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(groups)),
                  [f"{m}\nfps={f:g}" for m, f in groups], fontsize=8)
    ax.set_yticks(range(len(ERROR_IDS)), ERROR_IDS, fontsize=8)
    for i, eid in enumerate(ERROR_IDS):
        for j, g in enumerate(groups):
            pe = results[g]["per_error"][eid]
            label = f"{pe['f1']:.2f}" if pe["support"] else "--"
            ax.text(j, i, label, ha="center", va="center", fontsize=7,
                    color="white" if pe["f1"] < 0.5 else "black")
    ax.set_title("Per-error F1")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    out = EVAL_DIR / "f1_heatmap.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--fps", type=float, default=None,
                        help="Only evaluate runs with this sampling fps")
    parser.add_argument("--figures", action="store_true",
                        help="Also render f1_heatmap.png (needs matplotlib)")
    args = parser.parse_args()

    gt = {row["video"]: row for row in load_labels()}
    runs = load_runs(args.results_dir, args.fps)
    runs = [r for r in runs if r["video"] in gt]
    if not runs:
        print("No usable runs found in", args.results_dir, file=sys.stderr)
        return 1

    grouped: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for r in runs:
        grouped[(r["model"], float(r["fps"]))].append(r)

    results = {key: evaluate_group(group, gt) for key, group in grouped.items()}

    # With several fps values loaded, the paper's main tables must stay on the
    # canonical fps (3.0 when present); the ablation gets its own include.
    fps_values = {f for _, f in results}
    if len(fps_values) > 1:
        canonical = 3.0 if 3.0 in fps_values else max(
            fps_values,
            key=lambda f: sum(len(v) for (m, g), v in grouped.items() if g == f),
        )
        latex_results = {k: v for k, v in results.items() if k[1] == canonical}
        print(f"Multiple fps values loaded - LaTeX tables use fps {canonical:g}; "
              "table_fps.tex covers the ablation.", file=sys.stderr)
    else:
        latex_results = results

    write_outputs(results, gt, latex_results)

    fps_table = fps_ablation_table(grouped, gt)
    if fps_table is not None:
        (EVAL_DIR / "table_fps.tex").write_text(fps_table, encoding="utf-8")
        print(f"wrote {EVAL_DIR / 'table_fps.tex'}", file=sys.stderr)

    if args.figures:
        write_heatmap(latex_results)

    print("\n=== Summary ===")
    for (m, f) in sorted(results):
        r = results[(m, f)]
        print(f"  {m:16s} fps={f:g}: acc {r['accuracy']:.2f} "
              f"({r['n_ok']}/{r['diagnostics']['n_runs']} ok), "
              f"macro-F1 {r['macros'][('all', '')][0]:.2f}, "
              f"IPF-agree {r['verdict']['decided_agreement']:.2f} "
              f"(n={r['verdict']['n_decided']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
