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
    macro_summary.csv, diagnostics.csv, verdict_agreement.csv,
    staged_recall.csv (recall on staged vs. spontaneous positives);
    LaTeX for the paper (\input-ready, regenerated on every run so the paper
    always shows current numbers): table_main.tex, table_per_error.tex,
    table_taxonomy.tex (taxonomy merged with label distribution),
    table_fps.tex (only when runs at several fps values are loaded),
    stats.tex (\Stat... macros for numbers used in running text);
    with --figures (needs matplotlib): figure_diagnostics.pdf/.png
    (answer composition + cross-lift confusion, Fig. 2 in the paper)
    and f1_heatmap.png (working figure, not used in the paper).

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
    # Recall on positive GT pairs, split by whether the video's faults were
    # deliberately demonstrated ("staged") or occurred spontaneously.
    staged_pos: dict[str, Counter] = {"staged": Counter(), "spontaneous": Counter()}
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
            if truth == PRESENT:
                subset = "staged" if row.get("staged") == "yes" else "spontaneous"
                staged_pos[subset]["tp" if pred_pos else "fn"] += 1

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

    staged_recall = {
        subset: {
            "n_pos": c["tp"] + c["fn"],
            "tp": c["tp"],
            "recall": c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0,
        }
        for subset, c in staged_pos.items()
    }

    return {
        "n_ok": n_ok,
        "accuracy": n_correct / n_ok if n_ok else 0.0,
        "confusion": confusion,
        "per_error": per_error,
        "macros": macros,
        "diagnostics": diagnostics,
        "verdict": verdict,
        "staged_recall": staged_recall,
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
        EVAL_DIR / "staged_recall.csv",
        ["model", "fps", "subset", "n_pos", "tp", "recall"],
        [{
            "model": m, "fps": f, "subset": subset,
            "n_pos": sr["n_pos"], "tp": sr["tp"],
            "recall": round(sr["recall"], 3),
        } for (m, f) in groups
          for subset, sr in results[(m, f)]["staged_recall"].items()],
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
    "gemma4:e4b": "Gemma",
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

    # --- table_taxonomy.tex: taxonomy (IDs, level, description) merged with
    # the ground-truth label distribution - one table instead of two.
    from taxonomy import TAXONOMY
    ds = [_GEN, "\\begin{tabular}{lp{3.9cm}rrr}\n\\hline\n"
          "Item & Description & pres. & abs. & n/v \\\\\n\\hline\n"]
    for lift in LIFTS:
        rows = [r for r in gt.values() if r["label"] == lift]
        ds.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{_LIFT_TITLES[lift]}}}"
                  f" ({len(rows)} videos)}} \\\\\n")
        for eid, track, desc in TAXONOMY[lift]:
            counts = Counter(r[eid] for r in rows)
            tag = "IPF" if track == "ipf" else "tech"
            short_desc = desc.split(":", 1)[-1].strip() if ":" in desc else desc
            ds.append(f"\\quad {_short(eid)} & \\textit{{{tag}:}} {_esc(short_desc)}"
                      f" & {counts[PRESENT]} & {counts[ABSENT]}"
                      f" & {counts[NOT_VISIBLE]} \\\\\n")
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
    n_staged = sum(1 for r in gt.values() if r.get("staged") == "yes")
    n_staged_pos = sum(
        1 for r in gt.values() if r.get("staged") == "yes"
        for eid in ERROR_IDS if r[eid] == PRESENT
    )
    stats = [
        _GEN,
        f"\\newcommand{{\\StatNVideos}}{{{len(gt)}}}\n",
        f"\\newcommand{{\\StatNStagedVideos}}{{{n_staged}}}\n",
        f"\\newcommand{{\\StatNStagedPos}}{{{n_staged_pos}}}\n",
        f"\\newcommand{{\\StatNSpontPos}}{{{n_pos - n_staged_pos}}}\n",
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
        "table_taxonomy.tex": "".join(ds),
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


def write_diagnostics_figure(results: dict[tuple[str, float], dict]) -> None:
    """Answer-composition + cross-lift confusion figure for the paper.

    Top panel: 100 percent stacked horizontal bars per model - share of
    present / absent / not visible / not applicable answers on the items of
    the clip's own lift. Bottom panel: cross-lift confusion rate. Colors
    validated for CVD and grayscale (lightness-separated) with hatching as
    secondary encoding; direct labels on all segments >= 5 percent.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print("matplotlib not installed - skipping diagnostics figure", file=sys.stderr)
        return

    order = ["qwen3-vl:4b", "qwen3-vl:8b", "qwen3-vl:32b",
             "minicpm-v:8b", "gemma4:e4b"]
    keys = [next(k for k in results if k[0] == m)
            for m in order if any(k[0] == m for k in results)]
    labels = [_MODEL_SHORT.get(m, m) for m, _ in keys]

    # (category, color, hatch) - palette validated (see plan): distinct
    # lightness for grayscale print, hatches carry identity without color.
    cats = [
        ("present", "#B2182B", None),
        ("absent", "#5586CC", None),
        ("not visible", "#E8930C", "///"),
        ("wrong lift", "#2E8B57", "xxx"),
    ]
    rows = []
    for m, f in keys:
        d = results[(m, f)]["diagnostics"]
        p, a, nv = d["present_rate"], d["absent_rate"], d["not_visible_rate"]
        rows.append([p, a, nv, max(0.0, 1.0 - p - a - nv)])
    cross = [results[k]["diagnostics"]["cross_lift_confusion_rate"] for k in keys]

    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.45, 2.35), height_ratios=[1.55, 1.0],
        constrained_layout=True,
    )

    y = range(len(keys))
    for ax in (ax1, ax2):
        ax.invert_yaxis()
        ax.tick_params(length=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)

    left = [0.0] * len(keys)
    for ci, (name, color, hatch) in enumerate(cats):
        widths = [r[ci] for r in rows]
        ax1.barh(y, widths, left=left, height=0.62, color=color,
                 hatch=hatch, edgecolor="white", linewidth=0.8)
        for yi, (w, l) in enumerate(zip(widths, left)):
            if w >= 0.04:
                dark = color in ("#B2182B", "#5586CC", "#2E8B57")
                ax1.text(l + w / 2, yi, f"{w * 100:.0f}", ha="center",
                         va="center", fontsize=6,
                         color="white" if dark else "black")
        left = [l + w for l, w in zip(left, widths)]
    ax1.set_yticks(y, labels)
    ax1.set_xlim(0, 1)
    ax1.set_xticks([0, 0.25, 0.5, 0.75, 1.0],
                   ["0", "25", "50", "75", "100"])
    ax1.set_xlabel("share of answers on own-lift items (percent)", fontsize=7)
    ax1.legend(
        handles=[Patch(facecolor=c, hatch=h, edgecolor="white", label=n)
                 for n, c, h in cats],
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
        frameon=False, fontsize=6, handlelength=1.2, columnspacing=0.9,
    )

    ax2.barh(y, cross, height=0.62, color="#4A4A4A",
             edgecolor="white", linewidth=0.8)
    for yi, v in enumerate(cross):
        ax2.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=6,
                 color="#333333")
    ax2.set_yticks(y, labels)
    ax2.set_xlim(0, 1.12)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("cross-lift confusion rate", fontsize=7)
    ax2.xaxis.grid(True, color="#DDDDDD", linewidth=0.5)
    ax2.set_axisbelow(True)

    for ext in ("pdf", "png"):
        out = EVAL_DIR / f"figure_diagnostics.{ext}"
        fig.savefig(out, dpi=300)
        print(f"wrote {out}", file=sys.stderr)
    plt.close(fig)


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
        write_diagnostics_figure(latex_results)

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
