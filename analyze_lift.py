#!/usr/bin/env python3
"""Analyze powerlifting videos with Gemma 4 via Ollama.

The script samples frames from a video, sends them to a multimodal model, and
reports which exercise is shown and whether it is performed with correct form,
plus an observable IPF competition-validity assessment.

Pipeline (one model call):
    extract_frames()  -> sample + downscale frames to JPEG bytes
    analyze()         -> send frames to the model, get structured JSON back
    format_result()   -> render that JSON as human-readable text

Prerequisites:
    1. Ollama installed and running, model pulled:  ollama pull gemma4:e4b
    2. pip install ollama opencv-python

Examples:
    python analyze_lift.py squat.mp4
    python analyze_lift.py deadlift.mp4 --fps 2 --json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import ollama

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
# model) and when rendering output (see _TECHNIQUE_LABELS / _IPF_LABELS below).
EXERCISE_LABELS = {"squat", "bench_press", "deadlift", "other", "uncertain"}
TECHNIQUE_VERDICTS = {"correct", "needs_correction", "uncertain"}
IPF_VERDICTS = {"valid", "invalid", "uncertain", "not_applicable"}

# JSON schema passed to Ollama (format=) to guarantee valid, structured output
# matching exactly these fields.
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
        "technique": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "verdict": {"type": "string", "enum": sorted(TECHNIQUE_VERDICTS)},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "strengths": {"type": "array", "items": {"type": "string"}},
                "issues": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["verdict", "confidence", "strengths", "issues"],
        },
        "ipf_assessment": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "verdict": {"type": "string", "enum": sorted(IPF_VERDICTS)},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "passed_criteria": {"type": "array", "items": {"type": "string"}},
                "failed_criteria": {"type": "array", "items": {"type": "string"}},
                "unverifiable_criteria": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": [
                "verdict",
                "confidence",
                "passed_criteria",
                "failed_criteria",
                "unverifiable_criteria",
            ],
        },
        "visibility_limitations": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": [
        "exercise",
        "technique",
        "ipf_assessment",
        "visibility_limitations",
        "summary",
    ],
}

SYSTEM_PROMPT = """You are a careful video analyst specializing in powerlifting.
Return only one JSON object matching the requested schema. Do not include markdown,
commentary, hidden reasoning, or text before or after the JSON."""

ANALYSIS_PROMPT = """You are given {n} SEPARATE video frames from one clip of a single \
repetition, in chronological order (frame 1 = earliest, frame {n} = latest). These are \
NOT one photograph; they are distinct moments in time. Compare them against each other \
to read the movement over time (descent vs. ascent, depth, lockout). Do not treat this \
as a single static image.

Identify the exercise from the lifter's body position and how the bar is held:
- squat: standing, bar across the upper back/shoulders, lifter bends and stands.
- bench press: lifter lying on a bench, pressing the bar up from the chest.
- deadlift: standing, bar held in hands with arms hanging, lifted from the floor.

Then analyze the clip as one primary exercise.

Make two separate assessments:
1. General exercise technique based only on visible movement.
2. Observable competition validity under the IPF Technical Rulebook, version 3,
   effective March 1, 2026.

Evidence rules:
- Use only evidence visible in the sampled video frames.
- Do not infer referee commands, audio cues, equipment approval, measurements, or
  body positions hidden by the camera angle.
- Put every relevant hidden, obscured, command-dependent, audio-dependent, or
  angle-dependent rule in unverifiable_criteria and make the IPF verdict uncertain
  unless a separately visible failure proves the lift invalid.
- A visible failed criterion makes the IPF verdict invalid.
- Use valid only when all criteria relevant to the observed clip are clearly visible
  and passed. This will be uncommon for non-competition footage.
- Use not_applicable only when the exercise is visibly not squat, bench press, or
  deadlift. If exercise identity is uncertain, use an uncertain IPF verdict.
- Keep general technique separate from IPF validity. Do not provide medical advice.
- Keep list items short and evidence-specific.

Observable IPF criteria to consider:
- Squat: upright locked-knee start and finish; one descent; hip joint below the top
  of the knees; no double bounce or downward movement during ascent; no foot steps;
  no assistance; no supportive elbow/arm contact with legs; controlled re-rack.
- Bench press: head, shoulders, and buttocks remain on the bench; feet remain flat;
  legal-looking grip only if clearly visible; locked-elbow start and finish; bar
  touches chest or abdominal area, not belt; both elbows reach shoulder level or
  below; motionless pause only if visually clear; no heave/sink, upper-body thrust,
  whole-bar downward movement, assistance, or deliberate contact with uprights.
- Deadlift: continuous ascent without downward movement; no thigh support; no foot
  steps; erect finish with shoulders back and knees locked; bar held motionless at
  finish; controlled return with both hands. The Down command itself is unverifiable
  without clear audible evidence and must not be inferred.

All confidence values must be numbers from 0.0 through 1.0. other_name must be a
short exercise name only when label is other; otherwise it must be null."""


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
        # budget they run out and return an empty string. 8192 covers that; models
        # that don't think (gemma, minicpm) just stop early and are unaffected.
        options={"temperature": 0.0, "num_predict": 8192},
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
_TECHNIQUE_LABELS = {
    "correct": "CORRECT",
    "needs_correction": "NEEDS CORRECTION",
    "uncertain": "uncertain",
}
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

    technique = result.get("technique") or {}
    verdict = _TECHNIQUE_LABELS.get(technique.get("verdict"), "not assessed")
    lines.append(f"Technique: {verdict}{_format_conf(technique.get('confidence'))}")
    _format_list(lines, "  Strengths", technique.get("strengths"))
    _format_list(lines, "  Issues", technique.get("issues"))

    ipf = result.get("ipf_assessment") or {}
    ipf_verdict = _IPF_LABELS.get(ipf.get("verdict"), "unknown")
    lines.append(f"IPF assessment: {ipf_verdict}{_format_conf(ipf.get('confidence'))}")
    _format_list(lines, "  Passed", ipf.get("passed_criteria"))
    _format_list(lines, "  Failed", ipf.get("failed_criteria"))
    _format_list(lines, "  Unverifiable", ipf.get("unverifiable_criteria"))

    _format_list(lines, "Visibility limitations",
                 result.get("visibility_limitations"))

    summary = result.get("summary")
    if summary:
        lines.append(f"Summary: {summary}")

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
        description="Analyze powerlifting videos with Gemma 4 (Ollama)."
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
