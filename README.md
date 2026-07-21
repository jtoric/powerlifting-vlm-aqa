# Powerlifting video analysis (Gemma 4)

A Python script that detects **which exercise** is shown in a powerlifting video
and assesses **whether the form is correct**, using the multimodal Gemma 4 model
locally via [Ollama](https://ollama.com). Results are printed to the console.

## Paper abstract
Personalized strength coaching is expensive and lacks scalability. Automate action quality assessment (AQA) could change that, helping lifters train safely when a coach is not in the room. Yet the field has been held back by two persistent problems: there are very few realistic datasets, and most existing work depends on motion-capture rigs that simply do not survive contact with an ordinary gym. We address this with a dataset of real-world videos of the three competition lifts, squat, bench press and deadlift, recorded in the wild across different gyms, camera angles, lighting, and lifters of every skill level. Every video carries movement-specific quality labels that capture the technical faults and execution standards a coach actually looks for. We use this dataset to evaluate a range of open-source vision-language models on AQA, testing how well the models recognize each lift, catch technical errors, and generate feedback a lifter could use, all without any task-specific fine-tuning. We map out where current open-source models do well and where they fall short on fine-grained, domain-specific motion, and we show how wide the gap still is between general visual reasoning and the precision real technique assessment demands.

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

> Note on model choice: the default is `gemma4:e4b`, but a benchmark (see below)
> found better options. For **accuracy** use `--model qwen3-vl:8b` (6/6, but slower);
> for **speed** use `--model minicpm-v:8b` (4/6, ~2x faster). The Gemma models tend
> to default to a single exercise rather than truly recognising the movement.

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

## Benchmark (models x fps x videos)

`benchmark.py` runs a grid of models and `--fps` values over the labelled videos in
`data/ground_truth.csv`, records predicted exercise vs. ground truth plus timing, and
writes `benchmark_results/summary.csv` + one full JSON per run.

### Results summary

Run **locally on an AMD Radeon RX 7900 GRE (16 GB, Ollama on ROCm, 100% GPU)** over
3 videos (squat / deadlift / bench press), with `num_predict=8192`.

Final grid — 3 videos x 2 fps (1.0, 3.0) = 6 runs per model:

| Model          | Accuracy | Avg time | Notes |
|----------------|----------|----------|-------|
| **qwen3-vl:8b** | **6/6** | ~186 s | Best accuracy — all three exercises correct at both fps. Slowest (a "thinking" model; needs the large `num_predict`). |
| minicpm-v:8b   | 4/6      | ~89 s    | Fastest. Gets deadlift & bench reliably; misses squat (calls it deadlift). |
| gemma4:e4b     | 2/6      | ~111 s   | Always predicts `squat`, so only squat is right. |

An earlier wider grid (also adding `gemma4:e2b`, `gemma4:12b`, `qwen3-vl:4b` and
fps 5.0) showed:
- **`gemma4:12b` was the worst (0/9)** — never saw the images, and slowest (~147 s):
  bigger ≠ better.
- **Gemma models default to a single label** (e4b → always squat, e2b → always
  deadlift) rather than truly recognising the movement.
- **fps 5.0 is less reliable** — payload grows and models start returning
  `no_analysis`/errors.

**Takeaways:**
- **Accuracy: `qwen3-vl:8b` (6/6).** Speed: `minicpm-v:8b` (~2x faster, 4/6). Pick
  per priority — `--model qwen3-vl:8b` for accuracy, `minicpm-v:8b` for speed.
- **qwen3-vl is a "thinking" model**: it spends `num_predict` tokens on internal
  reasoning before the JSON. With too small a budget it returns an empty string;
  with `num_predict=8192` (now the default in `analyze_lift.py`) it works perfectly.
- **Architecture beats parameter count**: the video-oriented qwen3-vl / minicpm-v
  far outperform the larger general-purpose Gemma models.

### Running it

Locally:
```bash
python benchmark.py        # pulls any missing models, then runs the grid
```

On a remote GPU server (via Docker), from your machine:
```powershell
# One-time: install an SSH key so you never type the password again.
.\setup_ssh_key.ps1 user@host    # enter the server password ONCE here

# Then run the benchmark (no password prompts):
.\run_on_server.ps1 user@host
```
```bash
# Linux / macOS (uses rsync):
./run_on_server.sh user@host
```
Both copy the code, run it in Docker on the server, and fetch results back to
`.\benchmark_results\`. The server needs Docker + the NVIDIA driver + the NVIDIA
Container Toolkit. The `docker-compose.yml` starts a GPU-accelerated `ollama` service
and the `benchmark` container.

## Notes

- Gemma 4 models are **multimodal** (text + image), designed for local execution.
  (Note: `gemma3n:e2b` is text-only via Ollama and does NOT accept images.)
- These are relatively small local models: exercise recognition is usually solid,
  while the form assessment is approximate and does not replace a qualified coach.
- More frames = slower analysis and larger context; 5-8 frames is usually enough
  for a single repetition.
```
