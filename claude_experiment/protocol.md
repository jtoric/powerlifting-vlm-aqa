# Claude as a sixth model — side experiment protocol

**Status:** exploratory / future work. Not part of the paper. The paper's
thesis concerns *open-weight, locally deployable* models; this experiment
probes what a frontier model reached over an API does on the identical task,
which the paper's Limitations section names as future work.

## Model

- `claude-fable-5-1` — Claude Fable 5.1 (Anthropic), run September 2026,
  100/100 videos (squat 33, bench 35, deadlift 32).
- `claude-fable-5` — Claude Fable 5 (predecessor), partial run of 49 videos
  (35 bench + 14 deadlift) kept for a model-version comparison.

## Parity with the benchmark

- **Frames:** extracted with the same rule as `analyze_lift.extract_frames`
  (3 fps, cap 20, uniform indices, longest side ≤ 896 px, JPEG). Frame counts
  match the saved benchmark meta (`n_frames`) for 98/100 videos; `dl002` and
  `sq004` differ by one frame because they were re-encoded from HEVC after
  the original runs.
- **Checklist and rules:** the judge instructions embed the same 19-item
  checklist rendered from `taxonomy.py` (`_checklist_text()`), the same
  four-value vocabulary (present / absent / not_visible / not_applicable),
  the same evidence and abstention rules as the Ollama prompt. Frames were
  presented as individual images in chronological order, as in the benchmark.
- **Output:** the same JSON shape (exercise label + all 19 keys + summary +
  feedback), validated for completeness and enum values, stored in the
  benchmark's `{"meta": ..., "result": ...}` format so `evaluate.py`'s
  metrics apply unchanged.

## Blindness

Judging was done exclusively by **fresh-context subagents**, each assigned a
batch of ≤ 7 videos. Each judge could read only the instruction file, its
batch list and the listed frame images; reading any other file (in
particular `labels.csv`) or running any command was forbidden. The
orchestrating session (which had seen ground-truth statistics) did not judge
any video.

## Differences from the benchmark (caveats)

- No temperature control or schema-constrained decoding: output validity was
  enforced by instruction + post-hoc validation instead of a grammar.
- Judges had a tool loop (one image read per call) rather than a single
  multi-image request; latency/cost are therefore not comparable and
  `seconds` is left empty.
- Frontier model over an API: does not serve the local, privacy-preserving
  use case that motivates the paper.

## Results (100 videos, 3 fps; open models restricted to the same videos)

| Model | Acc | macro-F1 | IPF-F1 | tech-F1 | present % | not_vis % | cross-lift | verdict agr. | recall staged / spont. |
|---|---|---|---|---|---|---|---|---|---|
| claude-fable-5-1 | 1.00 | **0.29** | 0.36 | 0.21 | 9.0 | 12.0 | 0.000 | **0.74** | 0.43 / 0.16 |
| claude-fable-5 (49 videos) | 1.00 | 0.14 | 0.11 | 0.17 | 3.6 | 5.5 | 0.000 | 0.74 | 0.18 / 0.08 |
| qwen3-vl:32b | 1.00 | 0.02 | 0.04 | 0.00 | 4.7 | 6.5 | 0.000 | 0.56 | 0.06 / 0.13 |
| qwen3-vl:8b | 0.99 | 0.02 | 0.04 | 0.00 | 5.0 | 0.5 | 0.011 | 0.60 | 0.07 / 0.16 |
| qwen3-vl:4b | 1.00 | 0.02 | 0.04 | 0.00 | 5.0 | 1.2 | 0.015 | 0.58 | 0.07 / 0.17 |
| minicpm-v:8b | 0.71 | 0.12 | 0.15 | 0.09 | 41.7 | 42.2 | 0.998 | 0.43 | 0.43 / 0.26 |
| gemma4:e4b | 0.65 | 0.04 | 0.04 | 0.04 | 3.3 | 2.2 | 0.177 | 0.57 | 0.06 / 0.13 |

Per-item highlights for claude-fable-5-1 (F1, precision): squat depth 0.42
(P 0.57; the only model with any true positive on this item), squat
downward movement 0.67 (P 1.00), bench no-pause 0.46 (P 0.60 vs. ~0.26 for
the Qwen models' prior-driven flagging), bench downward movement 0.67
(P 1.00), deadlift hitching 0.67, deadlift hip shoot 0.43, deadlift rounded
back 0.40 (R 1.00, over-flagged). Blind spots: knee valgus 0/7, butt lift
0/4, bounce 0/3, uneven bar (squat) 0/3, bar drift 0/2, lockouts 1/10.

Interpretation: the frontier model judges *selectively* (few flags, zero
cross-lift confusion, meaningful abstention) and is the only model whose
derived verdicts clearly beat the majority-class baseline; unlike the open
models it catches staged (exaggerated) faults more often than spontaneous
ones, consistent with genuine perception rather than a prior. It still
misses most faults (macro-F1 0.29), so the gap described in the paper
narrows but does not close.

## Judge self-correction

One judge (deadlift batch 04) reported after writing its file that for
`dlstaged030.mp4` it had recorded `dl_tech_hip_shoot` as `absent` while its
own summary described the fault; it stated the intended value was `present`.
The stored value was set to `present` accordingly, before any comparison
with ground truth. No other outputs were edited.

## Files

- `claude-fable-5-1__fps3.0__<video>.json`, `claude-fable-5__fps3.0__<video>.json`
  — per-video judgements.
- Comparison is computed in-memory (scratch `compare.py`) on the videos the
  focus model judged; nothing under `benchmark_results/eval/` is written.
