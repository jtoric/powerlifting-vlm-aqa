#!/usr/bin/env python3
"""Error taxonomy for powerlifting AQA - the single source of truth.

Every error has a stable snake_case ID used consistently as:
    - a required key in the model output schema (analyze_lift.ANALYSIS_SCHEMA)
    - a column in the ground-truth annotation file (data/labels.csv)
    - a row in the paper's metric tables (evaluate.py)

Two tracks per lift:
    ipf  - observable causes for "no lift" under the IPF Technical Rulebook
    tech - common technique faults a coach would flag (not rule violations)

Annotation values (ground truth, per video):
    present / absent / not_visible   (shorthand p / a / nv accepted)
Model predictions additionally use not_applicable for errors belonging to a
lift other than the one identified in the clip.

data/labels.csv layout (wide format, one row per single-repetition video):
    video,label,angle,staged,<19 error columns>
Columns of the two lifts not shown in a video stay empty (structurally not
applicable, distinct from not_visible). `staged` is "yes" for repetitions
whose faults were deliberately demonstrated for the dataset. A competition
validity verdict is never annotated or asked of a model - it is derived from
the item marks by derive_ipf_verdict(), identically for ground truth and
predictions.

CLI:
    python taxonomy.py init   - create/update data/labels.csv with one blank
                                row per video found in data/, keeping existing
                                annotations (lift label guessed from the
                                sq/bp/dl filename prefix)
"""

import csv
import sys
from pathlib import Path

LIFTS = ["squat", "bench_press", "deadlift"]

IPF = "ipf"
TECH = "tech"

# Ground-truth annotation values.
PRESENT = "present"
ABSENT = "absent"
NOT_VISIBLE = "not_visible"
GT_VALUES = {PRESENT, ABSENT, NOT_VISIBLE}

# Model predictions may additionally mark an error as belonging to another lift.
NOT_APPLICABLE = "not_applicable"
PREDICTION_VALUES = GT_VALUES | {NOT_APPLICABLE}

# Shorthand accepted in the annotation CSV, normalized on load.
_SHORTHAND = {
    "p": PRESENT,
    "a": ABSENT,
    "nv": NOT_VISIBLE,
    "n/v": NOT_VISIBLE,
}

# {lift: [(error_id, track, description), ...]}
# Descriptions are written to be directly usable both in the model prompt and
# in the paper's taxonomy table - keep them short, observable, unambiguous.
TAXONOMY: dict[str, list[tuple[str, str, str]]] = {
    "squat": [
        ("sq_ipf_depth", IPF,
         "insufficient depth: the hip crease does not descend below the top "
         "of the knee at the lowest point"),
        ("sq_ipf_downward_movement", IPF,
         "any downward movement of the bar during the ascent, including a "
         "double bounce out of the bottom"),
        ("sq_ipf_no_lockout", IPF,
         "knees not fully locked with the lifter upright at the start or at "
         "the completion of the lift"),
        ("sq_tech_knee_valgus", TECH,
         "knee valgus: one or both knees cave inward during the descent or "
         "ascent"),
        ("sq_tech_hip_shoot", TECH,
         "hips rise noticeably faster than the chest out of the bottom, "
         "tipping the torso forward (good-morning pattern)"),
        ("sq_tech_uneven_bar", TECH,
         "the bar is visibly tilted or shifted toward one side"),
    ],
    "bench_press": [
        ("bp_ipf_no_pause", IPF,
         "no visible motionless pause with the bar on the chest before the "
         "press (touch-and-go), even without a bounce"),
        ("bp_ipf_butt_lift", IPF,
         "the buttocks lift off the bench at any point during the lift"),
        ("bp_ipf_downward_movement", IPF,
         "the whole bar moves downward during the press (heave or sink)"),
        ("bp_ipf_no_lockout", IPF,
         "elbows not fully extended at the completion of the press"),
        ("bp_tech_bar_instability", TECH,
         "wobbling, shaking, or an erratic bar path during the press"),
        ("bp_tech_uneven_bar", TECH,
         "visibly uneven, asymmetric extension of the arms; the bar tilts to "
         "one side"),
        ("bp_tech_bounce", TECH,
         "the bar visibly bounces (rebounds) off the chest to start the press"),
    ],
    "deadlift": [
        ("dl_ipf_hitching", IPF,
         "hitching: supporting or ratcheting the bar on the thighs during the "
         "ascent"),
        ("dl_ipf_downward_movement", IPF,
         "any downward movement of the bar before reaching the final erect "
         "position"),
        ("dl_ipf_soft_lockout", IPF,
         "failure to finish erect: shoulders not back or knees not locked at "
         "completion"),
        ("dl_tech_rounded_back", TECH,
         "visible rounding of the lumbar or thoracic spine under load"),
        ("dl_tech_bar_drift", TECH,
         "the bar drifts forward away from the body during the pull"),
        ("dl_tech_hip_shoot", TECH,
         "hips shoot up early off the floor, turning the pull into a "
         "stiff-legged lift"),
    ],
}

def derive_ipf_verdict(values: dict, lift: str) -> str:
    """Competition validity implied by per-error values for the given lift.

    Used symmetrically on ground-truth annotations and on model predictions,
    so the verdict is never a separate degree of freedom:
        invalid   - at least one IPF item of the lift is present
        valid     - every IPF item of the lift is absent
        uncertain - otherwise (not_visible / unanswered items)
    """
    ipf_values = [values.get(eid, "") for eid, track, _ in TAXONOMY[lift]
                  if track == IPF]
    if PRESENT in ipf_values:
        return "invalid"
    if all(v == ABSENT for v in ipf_values):
        return "valid"
    return "uncertain"


# Flat, ordered list of all error IDs (schema keys, CSV columns, table rows).
ERROR_IDS: list[str] = [eid for lift in LIFTS for eid, _, _ in TAXONOMY[lift]]

# error_id -> lift, error_id -> track, error_id -> description
LIFT_OF = {eid: lift for lift in LIFTS for eid, _, _ in TAXONOMY[lift]}
TRACK_OF = {eid: track for lift in LIFTS for eid, track, _ in TAXONOMY[lift]}
DESCRIPTION_OF = {eid: desc for lift in LIFTS for eid, _, desc in TAXONOMY[lift]}

# ---------------------------------------------------------------------------
# Ground-truth annotation file (data/labels.csv)
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")
LABELS_CSV = DATA_DIR / "labels.csv"

# staged: "yes" when the repetition's faults were deliberately demonstrated
# for the dataset rather than occurring spontaneously in training.
META_COLUMNS = ["video", "label", "angle", "staged"]
LABELS_COLUMNS = META_COLUMNS + ERROR_IDS

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def normalize_value(raw: str) -> str:
    """Normalize one annotation cell: shorthand -> full value, '' stays ''."""
    value = (raw or "").strip().lower()
    if not value:
        return ""
    value = _SHORTHAND.get(value, value)
    if value not in GT_VALUES:
        raise ValueError(f"Unknown annotation value: {raw!r}")
    return value


def load_labels(path: Path = LABELS_CSV) -> list[dict]:
    """Read labels.csv into a list of row dicts with normalized error values.

    Error cells for lifts other than the row's lift are expected to be empty
    (structurally not applicable) and stay ''. Raises on unknown values or
    unknown lift labels so annotation typos fail fast.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Missing labels file: {path}. Create it with: python taxonomy.py init"
        )
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["label"] not in LIFTS:
            raise ValueError(f"{row['video']}: unknown lift label {row['label']!r}")
        for eid in ERROR_IDS:
            try:
                row[eid] = normalize_value(row.get(eid, ""))
            except ValueError as e:
                raise ValueError(f"{row['video']}, column {eid}: {e}") from e
    return rows


def init_labels_csv(path: Path = LABELS_CSV) -> None:
    """Create labels.csv, or add blank rows for new videos found in data/.

    Existing rows (and their annotations) are preserved. Lift labels for new
    rows are guessed from filename prefixes sq/bp/dl when possible.
    """
    existing: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            existing = {row["video"]: row for row in csv.DictReader(f)}

    prefix_to_lift = {"sq": "squat", "bp": "bench_press", "dl": "deadlift"}
    videos = sorted(
        p.name for p in DATA_DIR.iterdir()
        if p.suffix.lower() in VIDEO_EXTENSIONS
    )

    rows = []
    added = 0
    for video in videos:
        if video in existing:
            rows.append(existing[video])
            continue
        guess = next(
            (lift for pre, lift in prefix_to_lift.items()
             if video.lower().startswith(pre)),
            "",
        )
        rows.append({col: "" for col in LABELS_COLUMNS} | {
            "video": video, "label": guess,
        })
        added += 1

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABELS_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path}: {len(rows)} rows ({added} new)", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "init":
        init_labels_csv()
    else:
        print(__doc__, file=sys.stderr)
        raise SystemExit(1)
