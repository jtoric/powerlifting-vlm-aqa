# Powerlifting video analysis (Gemma 4)

A Python script that detects **which exercise** is shown in a powerlifting video
and assesses **whether the form is correct**, using the multimodal Gemma 4 model
locally via [Ollama](https://ollama.com). Results are printed to the console.

## Current status

The script works with the **`gemma4:e4b`** model using **default parameters** (no
extra options) and prints the analysis to the console. Run:

```bash
python analyze_lift.py data\squat.mp4 --model gemma4:e4b
```

Example console output:

```
Extracted 5 frames, sending to model 'gemma4:e4b'...
Exercise: squat (confidence 95%)
Technique: NEEDS CORRECTION (confidence 85%)
  Strengths:
  - Maintains a generally upright torso throughout the lift.
  Issues:
  - Visible knee valgus (knees caving inward) during the ascent.
IPF assessment: INVALID (no lift) (confidence 90%)
  Failed:
  - The hips did not descend below the top of the knees.
  Unverifiable:
  - Whether the re-rack was controlled.
Visibility limitations:
  - Camera angle makes depth assessment difficult.
Summary: The lift exhibits technical flaws that would likely lead to an
invalid call under IPF rules.
```

The analysis has two parts: **general technique** (`technique`) is kept separate
from the **IPF validity assessment** (`ipf_assessment`, IPF Technical Rulebook v3).
Anything that cannot be reliably seen from the frames ends up under "Unverifiable"
/ "Visibility limitations".

> Note: `gemma4:e2b` is smaller and faster, but in practice often misclassifies
> the exercise (its vision is too weak). Use `gemma4:e4b` for more reliable
> results.

## How it works

LLMs look at images, not video. The script samples frames from the video (~1 fps
by default, evenly across the whole clip), sends them to the model as a sequence of
images, and requests structured JSON output, which it then formats and prints to
the console.

## Installation

1. Install Ollama: https://ollama.com
2. Pull the model:
   ```
   ollama pull gemma4:e4b
   ```
3. Python dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

```bash
# Recommended: default parameters + e4b model
python analyze_lift.py data\squat.mp4 --model gemma4:e4b

# JSON output saved to a file (data\bench-output.json)
python analyze_lift.py data\bench.mp4 --model gemma4:e4b --json
```

> Tip: stick to the default `--fps` (1.0). High values (e.g. `--fps 10`) pile up
> too many similar frames and can degrade the result.

### Options

| Option     | Default      | Description                                       |
|------------|--------------|---------------------------------------------------|
| `video`    | (required)   | Path to the video file                            |
| `--fps`    | `1.0`        | Frames/sec; drives the number of images (max 12)  |
| `--model`  | `gemma4:e4b` | Ollama model name                                 |
| `--json`   | (off)        | Save result to `<video>-output.json` next to video |

> The number of frames sent to the model is driven by `--fps` (duration x fps),
> with an internal hard cap of 12 images. Keep `--fps` low (1.0): a high `--fps`
> sends more densely sampled frames, which can **reduce recognition accuracy** on
> small models.

## Notes

- Gemma 4 models are **multimodal** (text + image), designed for local execution.
  (Note: `gemma3n:e2b` is text-only via Ollama and does NOT accept images.)
- These are relatively small local models: exercise recognition is usually solid,
  while the form assessment is approximate and does not replace a qualified coach.
- More frames = slower analysis and larger context; 5-8 frames is usually enough
  for a single repetition.
```
