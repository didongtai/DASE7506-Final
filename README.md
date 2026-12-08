# Two Knobs, One Agent: How Harness Components and LoRA Weights Interact in a 0.6B SQL-Repair Agent

DASE7506 final project (individual; Di Dongtai, 3036709171).
Repository: https://github.com/didongtai/DASE7506-Final

An agent's score depends on its weights and on
the harness around them, `score = J(theta, H)` (Lecture 10). This repository measures
that coupling exhaustively for a small agent:

- **theta, 5 policies** on `Qwen/Qwen3-0.6B`: the base model (`base`), a single-seed LoRA SFT
  adapter (`sft_v9`), two weight-space interpolations between them that scale the SFT update
  by 1/4 and 1/2 (`sft_a25`, `sft_a50`: the same LoRA matrices with `lora_alpha` 16 and 32
  instead of 64), and a 14-checkpoint LoRA "soup" (`soup14`).
- **H, 64 harnesses**: every on/off combination of six components (shared hints, DB-value
  probing, deterministic AST repair, execution-feedback revision, multi-view voting,
  structural audit) around a fixed core loop.
- **Task**: the DASE7506 Spider-derived SQL-repair benchmark (120 validation / 240 test
  tasks, disjoint schemas; a task is correct only if the submitted query is right on all
  three grading databases), run through the official tools, budget and scorer.

All 5 x 64 x (120 + 240) = 115,200 episodes are reproducible **exactly, on CPU, in minutes**
from the shipped completion cache, or regenerated live on a GPU.

## Repository layout

| Path | Content |
|---|---|
| `harness/agent.py` | The modular harness (6 switchable components), official `create_agent` entry point |
| `harness/llm.py` | Local model backend with an exact content-addressed completion cache |
| `harness/weights.py` | The five weight settings and where their files live |
| `harness/sql_utils.py` | SQL parsing, repair and audit helpers (reused from my MP3 code) |
| `mp3_sql/` | Unchanged official DASE7506 MP3 environment, data and scorer (CC BY-SA 4.0, see `NOTICE_MP3_BENCHMARK`) |
| `scripts/run_grid.py` | Runs (weights x harness) cells with the official tools and scorer |
| `scripts/analyze.py` | Effects, interactions, harness search, transfer, cost; writes figures and tables |
| `scripts/extra_stats.py` | Oracle, feedback/failure statistics, costs used in the text |
| `scripts/attribution.py` | Exact Shapley values, pairwise interactions, weights-vs-harness Shapley split |
| `scripts/feedback_variants.py` | Follow-up experiment: greedy vs sampled (Fs) vs re-sampled (Rs) Feedback |
| `scripts/draw_pipeline.py` | Draws the harness pipeline figure |
| `scripts/compare_grids.py` | Checks a replayed grid against the shipped one, cell by cell and trace by trace |
| `scripts/fetch_checkpoints.py` | Downloads the two LoRA adapters, derives the two interpolated ones, verifies SHA-256 |
| `results/llm_cache/*.jsonl` | Every model completion used in the paper (prompt, output, tokens) |
| `results/grid/<split>/<weights>/<harness>.json` | Per-cell official score, per-task outcome, costs, official prediction document |
| `results/grid_fs/`, `results/grid_rs/` | The 32 Feedback cells per policy and split with sampled (Fs) and re-sampled (Rs) revisions |
| `results/analysis/` | `summary.json`, `all_cells.csv`, `extra_stats.json`, `attribution.json`, `feedback_variants.json` |
| `report/` | Paper source (`build_report.py`), figures, final PDF |
| `checkpoints/PROVENANCE.md` | How the adapters were trained (train split only) |

## Environment

Tested on Windows 11 and Python 3.12.10. Replay mode needs no GPU and no model files.

| Package | Version | Needed for |
|---|---|---|
| sqlglot | 27.29.0 | everything |
| numpy | 2.x | analysis |
| scipy | 1.15.3 | analysis (Kendall tau, McNemar) |
| matplotlib | 3.10.3 | figures |
| reportlab | 4.x | building the PDF |
| torch | 2.7.1 (CUDA 12.8 build used) | live generation only |
| transformers | 4.53.2 | live generation only |
| peft | 0.17.1 | live generation only |
| accelerate, safetensors, huggingface-hub | 1.10.1, 0.8.0, 0.36.2 | live generation only |

```bash
git clone https://github.com/didongtai/DASE7506-Final.git
cd DASE7506-Final
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt            # replay + analysis + report
pip install -r requirements-live.txt       # only for live generation
python -m mp3_sql.check_data               # verifies the benchmark hashes
```

## Reproduce all results (CPU, replay: ~20 min main grid + ~40 min follow-up, single process)

```bash
# 1. All 5 weights x 64 harnesses on validation and test, from the completion cache,
#    written next to the shipped results (measured: ~7 min validation + ~14 min
#    test on a laptop CPU, single process); --weights defaults to all five policies
python scripts/run_grid.py --split validation --harness all --out results/replay
python scripts/run_grid.py --split test       --harness all --out results/replay
# 2. Check that every cell, task outcome and tool trace equals the shipped grid
python scripts/compare_grids.py results/grid results/replay
# 3. Effects, interactions, harness search/transfer, figures and tables (reads results/grid)
python scripts/analyze.py
python scripts/extra_stats.py
python scripts/attribution.py
# 4. Feedback follow-up (paper Sec. IV-G): replay the sampled variants, check, analyse
for v in sample resample; do
  for s in validation test; do
    python scripts/run_grid.py --split $s --harness allF --feedback $v --out results/replay_$v
  done
done
python scripts/compare_grids.py results/grid_fs results/replay_sample
python scripts/compare_grids.py results/grid_rs results/replay_resample
python scripts/feedback_variants.py
# 5. (optional) rebuild the paper PDF
python scripts/draw_pipeline.py
python report/build_report.py
```

On Windows PowerShell, run the loop in step 4 as eight explicit `run_grid.py` commands.

Expected output of step 2:
`reference cells 640  missing 0  outcome mismatches 0  trace-only mismatches 0`
(and 320 for each of the two follow-up checks).
In replay mode every completion must be found in `results/llm_cache/`; a missing
completion is counted in the `llm_err` field printed for each cell. All shipped runs have
`llm_err = 0`. To analyse your own replay instead of the shipped grid, run it with the
default `--out results/grid` (this overwrites the shipped copies).

Headline numbers to compare with the paper are printed by `analyze.py` and stored in
`results/analysis/summary.json` and `results/analysis/all_cells.csv`.

Any single cell can also be run through the **unchanged official predictor and scorer**:

```bash
echo {"harness": "HPRA", "weights": "soup14", "llm_mode": "replay"} > cell.json
python -m mp3_sql.predict --split test --method harness/agent.py --checkpoint cell.json --workers 1 --output outputs/test.json
python -m mp3_sql.score   --split test --predictions outputs/test.json --output outputs/test-score.json
```

## Regenerate completions live (GPU, optional)

1. Download the base model at the pinned revision:
   `huggingface-cli download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir checkpoints/Qwen3-0.6B`
2. Download the adapters: `python scripts/fetch_checkpoints.py` (from this repository's GitHub release; verifies SHA-256).
   The same script derives `sft_a25` and `sft_a50` locally from `sft_v9` (identical weights,
   `lora_alpha` 16 and 32 in `adapter_config.json`) and checks their config hashes.
3. Move or delete `results/llm_cache/` and run with `--llm-mode live`, e.g.
   `python scripts/run_grid.py --split validation --harness all --llm-mode live`.

   The follow-up cells were generated the same way, e.g.
   `python scripts/run_grid.py --split test --harness allF --feedback sample --llm-mode live --out results/grid_fs`
   (and `--feedback resample --out results/grid_rs`); this took 2 h 20 min for the 384 cells of
   `base`, `sft_v9` and `soup14` and 1 h 35 min for the 256 cells of `sft_a25` and `sft_a50`.
   The interpolated policies' main grid (256 cells) took 1 h live.

Live generation used bf16 on an RTX 5060 Laptop GPU (8 GB), at most 256 new tokens and at most
6 completions per task. The main grid uses greedy decoding; the follow-up samples at T=0.8,
top-p 0.95 with a seed derived from the prompt and the draw index (stored in the cache). On different hardware a small number of greedy
completions can differ in the last bits, so the replay cache is the reference for exact numbers.

## Data, compliance and disclosure

- Benchmark: Spider-derived data with course modifications, CC BY-SA 4.0 (`NOTICE_MP3_BENCHMARK`).
  Only the official tool interface is used to access databases; grading references are used
  only by the official scorer.
- Adapters were trained only on the 480 training tasks (`checkpoints/PROVENANCE.md`); the
  validation split selects harnesses; the test split is reported, never tuned on.
- AI assistance: Claude Code (Anthropic) helped write the harness refactor, experiment
  scripts, analysis and report drafts; I checked the design, results and text.
