# Checkpoint provenance

Base model: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`
(`model.safetensors` SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`,
596,049,920 parameters). It is not redistributed here; download it at that revision.

Both adapters are LoRA A/B matrices only (all 7 attention/MLP projections, no bias,
no embeddings or `lm_head`). I trained them earlier, for DASE7506 Mini-project 3, using only
the 480 **training** tasks of the benchmark (118 schemas), their reference SQL and the
public single-instance tools. No validation or test task, extra grading database or
grading fingerprint was used. They are reused here unchanged as two points on a
"policy competence" axis. This project trains no new weights; it studies how fixed
weights interact with the harness.

| id | Adapter | Training | Files (SHA-256) |
|---|---|---|---|
| `base` | none | none | none |
| `sft_v9` | r=32, alpha=64, dropout 0.08, 20,185,088 params | Single seed (7506), 3 epochs, lr 1.5e-4, grad-accum 8, max length 2048, ~2,276 SFT views per epoch built from the train split (direct-SQL "repair view" prompts: question, expected columns/row count/sample rows, compact schema, draft and its execution feedback -> gold SQL), hard tasks up-weighted; 855 optimizer steps, 82 min on one RTX 5060 Laptop GPU, peak 3.1 GB | `adapter_model.safetensors` a14b18bbd9a8fde6ec47148c90a8bac66aa4f3ad4e7cc8e323f854e201a50871; `adapter_config.json` 936f087670a7258dab34d83b87c16457d4707fdf1f58872f59fbe75c82961bfc |
| `soup14` | r=96, alpha=64, 60,555,264 params | 7 SFT runs (seeds 7506-7511, ranks 32/48/64, AdamW and LoRA+) on the same train-split views plus 207 on-policy failure trajectories mined with 2-fold **schema-disjoint** out-of-fold inference on the train split; the 14 checkpoints (epochs 2 and 3 of each run) are merged exactly as one concatenated low-rank update and projected to rank 96 by QR + SVD (89.8% spectral energy) | `adapter_model.safetensors` 132dbef81156db0174aacefad46357d6f7d97661e6141380e7bf44793a20e7a9; `adapter_config.json` 18dbcc15dcbce826b237e25a4ecde4f155cf52a9c6f59ce7f24b9d5a2bf9b288 |

The adapters use the same prompt format as `harness/agent.py` (`HarnessAgent._prompt`),
so every harness in the grid talks to every policy in the format it was trained on.

Download: `python scripts/fetch_checkpoints.py` places them in `checkpoints/adapters/{sft_v9,soup14}/`
and verifies the hashes above. They are needed **only** for live regeneration; the paper's
numbers replay from `results/llm_cache/`.
