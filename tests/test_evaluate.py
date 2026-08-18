"""Synthetic checks for evaluate.evaluate_group against hand-computed values.

Run from the repository root:
    python tests/test_evaluate.py
No model, no data/ and no network needed - the ground truth and the model
predictions are constructed in-memory.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taxonomy import ERROR_IDS, LIFT_OF, derive_ipf_verdict  # noqa: E402
from evaluate import evaluate_group  # noqa: E402


def gt_row(video, label, staged="", **overrides):
    row = {"video": video, "label": label, "angle": "", "staged": staged}
    for eid in ERROR_IDS:
        row[eid] = "absent" if LIFT_OF[eid] == label else ""
    row.update(overrides)
    return row


def pred_errors(**overrides):
    errors = {eid: ("absent" if LIFT_OF[eid] == "squat" else "not_applicable")
              for eid in ERROR_IDS}
    errors.update(overrides)
    return errors


def run(video, errors, label="squat", seconds=10.0):
    return {
        "model": "m", "fps": 3.0, "video": video, "status": "ok",
        "seconds": seconds,
        "result": {
            "exercise": {"label": label, "confidence": 0.9, "other_name": None},
            "errors": errors,
        },
    }


gt = {
    # v1: staged positive (depth); v2: clean; v3: GT not_visible on valgus.
    "v1.mp4": gt_row("v1.mp4", "squat", staged="yes", sq_ipf_depth="present"),
    "v2.mp4": gt_row("v2.mp4", "squat"),
    "v3.mp4": gt_row("v3.mp4", "squat", sq_tech_knee_valgus="not_visible"),
    # v4: spontaneous positive (hip shoot).
    "v4.mp4": gt_row("v4.mp4", "squat", sq_tech_hip_shoot="present"),
}

runs = [
    # v1: model flags depth (TP) and valgus (FP vs. GT absent).
    run("v1.mp4", pred_errors(sq_ipf_depth="present",
                              sq_tech_knee_valgus="present")),
    # v2: model flags depth again (FP); hip_shoot not_visible (counts negative).
    run("v2.mp4", pred_errors(sq_ipf_depth="present",
                              sq_tech_hip_shoot="not_visible")),
    # v3: all absent; GT valgus not_visible -> that pair must be excluded.
    # Also misclassified as deadlift -> classification error.
    run("v3.mp4", pred_errors(), label="deadlift"),
    # v4: model misses the spontaneous hip shoot (FN).
    run("v4.mp4", pred_errors()),
]

res = evaluate_group(runs, gt)

# --- per-error: sq_ipf_depth -> TP on v1, FP on v2, TN on v3/v4 ---
pe = res["per_error"]["sq_ipf_depth"]
assert (pe["tp"], pe["fp"], pe["fn"], pe["tn"]) == (1, 1, 0, 2), pe
assert abs(pe["f1"] - 2 / 3) < 1e-9
assert pe["support"] == 1

# --- GT not_visible pair excluded from scoring ---
pe = res["per_error"]["sq_tech_knee_valgus"]
assert (pe["tp"], pe["fp"], pe["fn"], pe["tn"]) == (0, 1, 0, 2), pe
assert pe["support"] == 0

# --- predicted not_visible counts as negative in the primary metric ---
pe = res["per_error"]["sq_tech_hip_shoot"]
assert pe["fn"] == 1 and pe["fp"] == 0, pe

# --- classification: 3/4 correct ---
assert abs(res["accuracy"] - 3 / 4) < 1e-9

# --- macro over errors with support > 0: depth 2/3, hip_shoot 0 -> 1/3 ---
mf1, n = res["macros"][("all", "")]
assert n == 2 and abs(mf1 - 1 / 3) < 1e-9, (mf1, n)

# --- derived verdicts ---
assert derive_ipf_verdict(gt["v1.mp4"], "squat") == "invalid"
assert derive_ipf_verdict(gt["v2.mp4"], "squat") == "valid"
assert derive_ipf_verdict(gt["v4.mp4"], "squat") == "valid"  # tech-only fault

# --- staged split: staged positive caught (v1 depth), spontaneous missed (v4) ---
sr = res["staged_recall"]
assert sr["staged"]["n_pos"] == 1 and sr["staged"]["tp"] == 1
assert sr["spontaneous"]["n_pos"] == 1 and sr["spontaneous"]["tp"] == 0
assert sr["staged"]["recall"] == 1.0 and sr["spontaneous"]["recall"] == 0.0

# --- diagnostics: no cross-lift confusion in these predictions ---
assert res["diagnostics"]["cross_lift_confusion_rate"] == 0.0

print("test_evaluate: all checks passed")
