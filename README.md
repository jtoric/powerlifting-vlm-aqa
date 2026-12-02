# A Pilot Study of Action Quality Assessment with Vision-Language Models on Powerlifting Video Data

**Repository:** <https://github.com/jtoric/powerlifting-vlm-aqa>

Code and dataset for the MIPRO paper (to appear). We evaluate open-source
vision-language models (via [Ollama](https://ollama.com), zero-shot, no
fine-tuning) on technique assessment of the three competition powerlifts —
squat, bench press and deadlift — from real gym videos. Instead of free-form
quality commentary, every model answer is forced into a **closed set of 19
observable, binary error items** grounded in the IPF technical rules and
common coaching practice, so standard multi-label detection metrics
(precision / recall / F1) apply directly.

**Headline result:** the strongest models identify the performed lift
perfectly, yet detect almost none of the annotated technique errors in the
very same clips — they default to declaring technique clean. Scaling from 4B
to 32B parameters changes nothing about that. See the paper in `paper/` for
the full analysis.

| Model | Lift accuracy | Error macro-F1 | s/video |
|---|---|---|---|
| Qwen3-VL 4B | 1.00 | 0.02 | 17 |
| Qwen3-VL 8B | 0.99 | 0.02 | 20 |
| Qwen3-VL 32B | 1.00 | 0.02 | 772 |
| MiniCPM-V 8B | 0.71 | 0.12 (fault-spamming) | 4 |
| Gemma 4 E4B | 0.65 | 0.04 | 8 |

## Dataset

- `data/` — 100 single-repetition clips (33 squat / 35 bench press /
  32 deadlift), 1080p/30fps H.264 mp4, from 20 consenting lifters in 17 gyms.
  One video = exactly one repetition. Spontaneous training footage is numbered
  `sq001..sq021`, `bp001..bp021`, `dl001..dl020`; repetitions with
  deliberately demonstrated faults follow at the end of each lift's range as
  `sqstaged022..033`, `bpstaged022..035`, `dlstaged021..032`.
- `data/labels.csv` — ground truth in wide format:
  `video,label,angle,staged` + one column per error item
  (`present` / `absent` / `not_visible`; blank = item belongs to another
  lift). A competition-validity verdict is never annotated — it is **derived**
  from the item marks (`taxonomy.derive_ipf_verdict`), identically for ground
  truth and model predictions.

All lifters consented to the recording and publication of these clips for
research. If you appear in a clip and want it removed, open an issue or
contact the first author.

**Faces are blurred.** In the public clips and figures the head of every
person in view (lifters, spotters, people in the background, mirror
reflections) is blurred with `anonymize.py`; the lifter's body, the bar and
the bench stay untouched, so the error items remain visible (in a few bench
press clips filmed from the lifter's feet the head lies right behind the chest,
so the blur can reach the top of the chest). The results in
`benchmark_results/` and in the paper were computed on the original,
unblurred clips. `benchmark.py` checks each clip's content hash, so on the
blurred clips it re-runs the models instead of reusing those saved answers;
`evaluate.py` reproduces the paper's numbers from the saved answers either way.

## Repository layout

| File | Purpose |
|---|---|
| `taxonomy.py` | **Single source of truth** for the 19 error items (IDs, IPF/tech level, descriptions). Generates the prompt checklist, the output-schema keys, the labels.csv columns and the paper-table rows, so they cannot diverge. `python taxonomy.py init` adds blank annotation rows for new videos. |
| `analyze_lift.py` | One-clip pipeline: uniform frame sampling (fps-driven, capped at 20 frames, max 896 px) → a single Ollama chat call with schema-constrained output (all 19 items required, enum `present/absent/not_visible/not_applicable`). |
| `benchmark.py` | Grid of models × fps × videos, parallel across `OLLAMA_HOSTS`. Resumes interrupted runs; re-runs automatically when the prompt/schema or a video file changed (content hashes in each result's meta). CLI: `--models --fps --videos --force`. |
| `evaluate.py` | All metrics (per-error P/R/F1, macro-F1, degeneracy diagnostics, derived-verdict agreement, staged-vs-spontaneous recall) → CSVs + the LaTeX tables/macros the paper `\input`s + figures. |
| `annotate.py` | Local web UI for annotation (`localhost:8765`, stdlib only): video on top, keyboard-driven error toggles below; writes labels.csv directly. |
| `prep_videos.ps1` | Normalizes new clips in `data/` to 1080p/30 H.264 mp4; originals go to `raw_videos/` (gitignored). |
| `anonymize.py` | Blurs the head of every person in the clips before release (head boxes from YOLO11 pose on every frame, held across neighbouring frames; on the bench press, where pose is unreliable, a manual head region and a protected torso region per clip from `anonymize_regions.csv`), rebuilds the figures from the blurred clips and makes contact sheets for the manual check. Needs `ultralytics` and YOLO11-pose weights, which are not part of `requirements.txt`. |
| `run_on_server.ps1` / `server_run.sh` | Deploy + run the benchmark on a remote GPU server (Apptainer or native Ollama, auto-detected), with `-Detach` / `-Status` / `-Fetch` / `-CleanRemote`. |
| `benchmark.def` | Apptainer definition for the benchmark container (used only in Apptainer mode). |
| `tests/` | Synthetic metric checks and an annotation-server integration test (stdlib only). |
| `paper/` | MIPRO LaTeX sources; `make` builds the PDF. Tables and in-text numbers regenerate from `benchmark_results/eval/`. |

## Setup

```bash
git clone https://github.com/jtoric/powerlifting-vlm-aqa
cd powerlifting-vlm-aqa
pip install -r requirements.txt        # ollama, opencv-python, matplotlib
# plus: an Ollama server with the models you want, e.g.
ollama pull qwen3-vl:8b
```

Windows is the tested development platform (PowerShell scripts for video prep
and deployment); the Python code is platform-independent.

## Usage

**Analyze one clip:**

```bash
python analyze_lift.py data/sq001.mp4 --model qwen3-vl:8b --fps 3
```

**Add and annotate new videos:**

```powershell
.\prep_videos.ps1            # normalize formats, move originals away
python taxonomy.py init      # add blank rows to data/labels.csv
python annotate.py           # annotate in the browser (Q/W/E lift, 1-7 errors, Enter)
```

**Run the full benchmark** (locally, or set `OLLAMA_HOSTS` for multiple GPUs):

```bash
python benchmark.py                                   # full grid, resumes if interrupted
python benchmark.py --models qwen3-vl:8b --fps 1 5    # subsets
```

Remotely (deploy + run + fetch; see the script header for details):

```powershell
.\setup_ssh_key.ps1 user@gpu-server                   # one-time key setup
.\run_on_server.ps1 user@gpu-server -Detach           # run in background
.\run_on_server.ps1 user@gpu-server -Status           # check progress
.\run_on_server.ps1 user@gpu-server -Fetch            # download results
```

**Evaluate and regenerate the paper's tables/figures:**

```bash
python evaluate.py --fps 3.0 --figures
```

Outputs land in `benchmark_results/eval/`: metric CSVs, `table_*.tex`,
`stats.tex` (numeric macros used in the paper's running text) and
`figure_diagnostics.pdf`. Rebuilding the paper (`cd paper && make`) then picks
up the fresh numbers automatically.

**Tests:**

```bash
python tests/test_evaluate.py
python tests/test_annotate.py
```

## Reproducing the paper

The shipped `benchmark_results/` contains every per-run model answer used in
the paper (500 runs at 3 fps across 5 models, plus the frame-rate subset at
1 and 5 fps), so `evaluate.py` + `make` reproduce all tables, figures and
in-text numbers without any GPU time. To re-run the models themselves, delete
`benchmark_results/` (or pass `--force`) and run `benchmark.py` against your
own Ollama hosts; per-clip latency and the occasional unterminated-reasoning
failure of the smaller Qwen models will vary with hardware, but the metrics
are deterministic given the saved answers.

## Side experiment: a frontier model on the same protocol

`claude_experiment/` holds an exploratory run **not included in the paper**:
Claude (Anthropic) judged all 100 clips through the identical frame-sampling
protocol and checklist, via blind fresh-context sessions. Per-video answers
are stored in the benchmark's JSON format; `claude_experiment/protocol.md`
documents parity, blindness, caveats and the results (macro-F1 0.29 vs.
0.02–0.12 for the open models; the gap narrows but does not close).

## License

Code is released under the MIT License (see `LICENSE`). The video clips in
`data/` are provided for research use with the recorded lifters' consent; do
not redistribute them outside this repository or reuse them to identify the
individuals shown.
