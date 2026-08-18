#!/usr/bin/env python3
"""Analyze powerlifting videos with a multimodal model via Ollama.

The script samples frames from a video, sends them to a multimodal model, and
reports which exercise is shown plus a closed-set error assessment: every error
in the taxonomy (taxonomy.py) is judged present / absent / not_visible /
not_applicable, and an observable IPF competition-validity verdict is derived.

Pipeline (one model call):
    extract_frames()  -> sample + downscale frames to JPEG bytes
    analyze()         -> send frames to the model, get structured JSON back
    format_result()   -> render that JSON as human-readable text

Prerequisites:
    1. Ollama installed and running, model pulled (e.g. ollama pull qwen3-vl:8b)
    2. pip install ollama opencv-python

Examples:
    python analyze_lift.py data/sq001.mp4 --model qwen3-vl:8b
    python analyze_lift.py data/dl001.mp4 --fps 3 --json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import ollama

from taxonomy import (
    ERROR_IDS,
    LIFT_OF,
    LIFTS,
    PREDICTION_VALUES,
    TAXONOMY,
    derive_ipf_verdict,
)

DEFAULT_MODEL = "gemma4:e4b"

# Longest frame side (px) before sending to the model. Larger images are often
# rejected by Ollama ("no image provided"), and Gemma vision works internally at
# ~896px - so each frame is downscaled to this size. Drastically reduces payload
# size so higher --fps / more frames work reliably.
MAX_FRAME_SIZE = 896
JPEG_QUALITY = 85

# Hard upper bound on the number of frames sent to the model. The user picks the
# frame count via --fps; this is only a safeguard so a long video at high --fps
# does not send too many images (slow + model rejects images). Not a CLI option.
MAX_FRAMES_CAP = 20

# ---------------------------------------------------------------------------
# Output schema and prompts
# ---------------------------------------------------------------------------

# Allowed enum values for each field. Used both in the schema (to constrain the
# model) and when rendering output (see _IPF_LABELS below).
EXERCISE_LABELS = {"squat", "bench_press", "deadlift", "other", "uncertain"}

# JSON schema passed to Ollama (format=) to guarantee valid, structured output
# matching exactly these fields. Every taxonomy error ID is a REQUIRED key so a
# model cannot silently omit items (which would break recall computation).
ANALYSIS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "exercise": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "label": {"type": "string", "enum": sorted(EXERCISE_LABELS)},
                "other_name": {"type": ["string", "null"]},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["label", "other_name", "confidence"],
        },
        "errors": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                eid: {"type": "string", "enum": sorted(PREDICTION_VALUES)}
                for eid in ERROR_IDS
            },
            "required": ERROR_IDS,
        },
        "visibility_limitations": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
        "feedback": {"type": "string"},
    },
    "required": [
        "exercise",
        "errors",
        "visibility_limitations",
        "summary",
        "feedback",
    ],
}

SYSTEM_PROMPT = """You are a careful video analyst specializing in powerlifting.
Return only one JSON object matching the requested schema. Do not include markdown,
commentary, hidden reasoning, or text before or after the JSON."""

def _checklist_text() -> str:
    """Render the error taxonomy as a per-lift checklist for the prompt."""
    display = {"squat": "SQUAT", "bench_press": "BENCH PRESS", "deadlift": "DEADLIFT"}
    blocks = []
    for lift in LIFTS:
        lines = [f"{display[lift]} errors:"]
        for eid, track, desc in TAXONOMY[lift]:
            tag = "IPF rule violation" if track == "ipf" else "technique fault"
            lines.append(f"- {eid} ({tag}): {desc}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


ANALYSIS_PROMPT = """You are given {n} SEPARATE video frames from one clip of a single \
repetition, in chronological order (frame 1 = earliest, frame {n} = latest). These are \
NOT one photograph; they are distinct moments in time. Compare them against each other \
to read the movement over time (descent vs. ascent, depth, lockout). Do not treat this \
as a single static image.

Identify the exercise from the lifter's body position and how the bar is held:
- squat: standing, bar across the upper back/shoulders, lifter bends and stands.
- bench press: lifter lying on a bench, pressing the bar up from the chest.
- deadlift: standing, bar held in hands with arms hanging, lifted from the floor.

Then judge the repetition against the error checklist below. For EVERY error ID
output exactly one value:
- present: the error clearly occurs in the frames.
- absent: the relevant body/bar region is visible across the movement and the
  error does not occur.
- not_visible: the camera angle, framing, or frame timing prevents a judgement.
- not_applicable: the error belongs to a lift other than the one in the clip.
  Every error of the two lifts NOT shown must be not_applicable.

Error checklist ("IPF rule violation" items would make the attempt invalid under
the IPF Technical Rulebook; "technique fault" items are coaching-level faults):

{checklist}

Evidence rules:
- Use only evidence visible in the sampled video frames. Do not infer referee
  commands, audio cues, or body positions hidden by the camera angle.
- The frames are sparse samples: a brief event (a chest pause, a bounce, a
  momentary downward movement) can fall between frames. Judge such items from
  bar position changes across consecutive frames, and use not_visible when the
  timing genuinely cannot be established.
- Prefer not_visible over guessing, but do not use it as a default: commit to
  present or absent whenever the frames give clear evidence.
- List camera/framing constraints that affected your judgement in
  visibility_limitations, as short items.

summary: 2-3 sentences describing what happens in the clip and your overall
assessment. feedback: one or two sentences of concrete coaching advice the
lifter could act on next session; empty string if nothing to improve is visible.

All confidence values must be numbers from 0.0 through 1.0. other_name must be a
short exercise name only when label is other; otherwise it must be null.""".replace(
    "{checklist}", _checklist_text()
)


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------


def extract_frames(video_path: str, fps: float) -> list[bytes]:
    """Sample frames from a video and return them as a list of JPEG bytes.

    The frame count is driven by --fps (duration * fps), capped at
    MAX_FRAMES_CAP. Frames are picked evenly across the whole video so they cover
    the full movement. Each frame is downscaled to MAX_FRAME_SIZE before encoding
    for reliable delivery to the model.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if total_frames <= 0:
        # Some containers do not report the frame count - read them all manually.
        total_frames = _count_frames(cap)
        cap.release()
        cap = cv2.VideoCapture(video_path)

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    # How many frames we would take at the requested sampling rate...
    if video_fps > 0:
        duration_s = total_frames / video_fps
        wanted = max(1, int(duration_s * fps))
    else:
        wanted = MAX_FRAMES_CAP

    # ...but never more than the hard cap or the number of available frames.
    wanted = min(wanted, MAX_FRAMES_CAP, total_frames)

    # Evenly spaced frame indices across the whole video.
    if wanted == 1:
        indices = [total_frames // 2]
    else:
        step = (total_frames - 1) / (wanted - 1)
        indices = [round(i * step) for i in range(wanted)]

    frames: list[bytes] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = _resize_frame(frame)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            frames.append(buf.tobytes())

    cap.release()

    if not frames:
        raise RuntimeError(f"No frame could be extracted from: {video_path}")

    return frames


def _resize_frame(frame: "cv2.typing.MatLike") -> "cv2.typing.MatLike":
    """Downscale a frame so its longest side does not exceed MAX_FRAME_SIZE.

    Returns the original if it is already small enough (small frames are not
    upscaled).
    """
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= MAX_FRAME_SIZE:
        return frame
    scale = MAX_FRAME_SIZE / longest
    return cv2.resize(
        frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )


def _count_frames(cap: "cv2.VideoCapture") -> int:
    """Fallback frame count when container metadata is unreliable."""
    count = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        count += 1
    return count


# ---------------------------------------------------------------------------
# Model interaction
# ---------------------------------------------------------------------------


class AnalysisError(RuntimeError):
    """Raised when the model did not actually analyze the frames."""


def analyze(
    frames: list[bytes],
    model: str,
    host: str = "http://localhost:11434",
) -> dict:
    """Send frames to the model and return the parsed result as a dict.

    Uses Ollama structured output (format=ANALYSIS_SCHEMA) which guarantees valid
    JSON matching the schema. Raises AnalysisError if the model's reply shows it
    did not receive/analyze the images (it sometimes returns an empty label or a
    "no image provided" message when the payload is too large).
    """
    client = ollama.Client(host=host)
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": ANALYSIS_PROMPT.format(n=len(frames)),
                "images": frames,
            },
        ],
        format=ANALYSIS_SCHEMA,
        # temperature 0 for deterministic, repeatable classification.
        # num_predict: large headroom. "Thinking" models (e.g. qwen3-vl) spend
        # tokens on internal reasoning before emitting the JSON; with too small a
        # budget they run out and return an empty string. On a handful of clips
        # qwen's reasoning deterministically overran 8192, so the cap is 16384;
        # models that don't think (gemma, minicpm) stop early and are unaffected.
        options={"temperature": 0.0, "num_predict": 16384},
    )
    result = _parse_result(response["message"]["content"])
    if not _has_analysis(result):
        raise AnalysisError(
            "The model did not return a usable analysis (it likely did not "
            "receive the images). Try a lower --fps so fewer frames are sent."
        )
    return result


def _has_analysis(result: dict) -> bool:
    """True if the result actually contains an exercise classification.

    Guards against the model returning structurally-valid-but-empty JSON (null
    or blank label) when it failed to see the frames.
    """
    label = (result.get("exercise") or {}).get("label")
    return bool(label)


def _parse_result(content: str) -> dict:
    """Parse the model's JSON output; fall back to raw text on failure.

    Ollama's format=ANALYSIS_SCHEMA guarantees a clean JSON object, so a plain
    json.loads is enough; the fallback only guards against truncation/errors.
    """
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"raw_response": content.strip()}


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

# Map the schema's enum values to the labels shown in the console output.
_IPF_LABELS = {
    "valid": "VALID (good lift)",
    "invalid": "INVALID (no lift)",
    "uncertain": "uncertain",
    "not_applicable": "not applicable",
}


def _format_conf(conf: object) -> str:
    """Render a confidence value as ' (confidence 95%)', or '' if not a number."""
    return f" (confidence {conf:.0%})" if isinstance(conf, (int, float)) else ""


def _format_list(lines: list[str], title: str, items: list | None) -> None:
    """Append a titled, bulleted list to `lines`, but only if `items` is non-empty."""
    if items:
        lines.append(f"{title}:")
        for item in items:
            lines.append(f"  - {item}")


def format_result(result: dict) -> str:
    """Human-readable rendering of the result (nested schema)."""
    if "raw_response" in result:
        return (
            "Model did not return structured JSON. Raw response:\n\n"
            + result["raw_response"]
        )

    lines: list[str] = []

    exercise = result.get("exercise") or {}
    label = exercise.get("label", "uncertain")
    if label == "other" and exercise.get("other_name"):
        label = f"other ({exercise['other_name']})"
    lines.append(f"Exercise: {label}{_format_conf(exercise.get('confidence'))}")

    errors = result.get("errors") or {}
    # Group by the model's verdict; errors of non-identified lifts (whether
    # marked not_applicable or not) are only shown when marked present.
    by_value: dict[str, list[str]] = {}
    for eid in ERROR_IDS:
        by_value.setdefault(errors.get(eid, ""), []).append(eid)
    _format_list(lines, "Errors present", by_value.get("present"))
    _format_list(lines, "Not visible", [
        eid for eid in by_value.get("not_visible", [])
        if exercise.get("label") == LIFT_OF[eid]
    ])
    absent = [
        eid for eid in by_value.get("absent", [])
        if exercise.get("label") == LIFT_OF[eid]
    ]
    if absent:
        lines.append(f"Checked and absent: {len(absent)} errors")

    # The IPF verdict is not a model output - it is derived from the model's
    # own error marks so it can never contradict them.
    if exercise.get("label") in LIFTS:
        verdict = derive_ipf_verdict(errors, exercise["label"])
        lines.append(f"IPF assessment (derived): {_IPF_LABELS[verdict]}")

    _format_list(lines, "Visibility limitations",
                 result.get("visibility_limitations"))

    summary = result.get("summary")
    if summary:
        lines.append(f"Summary: {summary}")
    feedback = result.get("feedback")
    if feedback:
        lines.append(f"Feedback: {feedback}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the pipeline, and print or save the result.

    Returns a process exit code: 0 on success, 1 for video read errors, 2 for
    Ollama connection/response errors, 3 when the model returned no usable
    analysis.
    """
    parser = argparse.ArgumentParser(
        description="Analyze a powerlifting video with a vision-language model (Ollama)."
    )
    parser.add_argument("video", help="Path to the video file")
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Frames per second to sample; drives the number of images sent to "
        f"the model (default: 1.0, max {MAX_FRAMES_CAP})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Save the result as JSON to <video>-output.json instead of printing",
    )
    args = parser.parse_args(argv)

    try:
        frames = extract_frames(args.video, args.fps)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"Error reading video: {e}", file=sys.stderr)
        return 1

    if not args.json:
        print(f"Extracted {len(frames)} frames, sending to model '{args.model}'...",
              file=sys.stderr)

    try:
        result = analyze(frames, args.model)
    except AnalysisError as e:
        print(f"Analysis failed: {e}", file=sys.stderr)
        return 3
    except ollama.ResponseError as e:
        print(
            f"Ollama error: {e}\n"
            f"Make sure the model is pulled: ollama pull {args.model}",
            file=sys.stderr,
        )
        return 2
    except ConnectionError:
        print(
            "Cannot connect to Ollama. Is the service running? (ollama serve)",
            file=sys.stderr,
        )
        return 2

    if args.json:
        video_path = Path(args.video)
        out_path = video_path.with_name(f"{video_path.stem}-output.json")
        out_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Result saved to: {out_path}", file=sys.stderr)
    else:
        print(format_result(result))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
