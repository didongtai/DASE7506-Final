# Checkpoint provenance

Base model: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`
(`model.safetensors` SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`,
596,049,920 parameters). It is not redistributed here; download it at that revision.

The two trained adapters are LoRA A/B matrices only (all 7 attention/MLP projections, no bias,
no embeddings or `lm_head`). I trained them earlier, for DASE7506 Mini-project 3, using only
the 480 **training** tasks of the benchmark (118 schemas), their reference SQL and the
public single-instance tools. No validation or test task, extra grading database or
grading fingerprint was used. They are reused here unchanged. Two further policies are
**weight interpolations** between the base model and `sft_v9` (as in WiSE-FT):
theta_alpha = theta_base + alpha * Delta_SFT with alpha = 0.25 and 0.5. Because a LoRA update
is Delta = (lora_alpha / r) * B A, they use `sft_v9`'s weight file unchanged and only set
`lora_alpha` to 16 or 32 (instead of 64). Together the five policies form an ordered
"policy competence" axis. This project trains no new weights; it studies how fixed weights
interact with the harness.

| id | Adapter | Training | Files (SHA-256) |
|---|---|---|---|
| `base` | none | none | none |
| `sft_v9` | r=32, alpha=64, dropout 0.08, 20,185,088 params | Single seed (7506), 3 epochs, lr 1.5e-4, grad-accum 8, max length 2048, ~2,276 SFT views per epoch built from the train split (direct-SQL "repair view" prompts: question, expected columns/row count/sample rows, compact schema, draft and its execution feedback -> gold SQL), hard tasks up-weighted; 855 optimizer steps, 82 min on one RTX 5060 Laptop GPU, peak 3.1 GB | `adapter_model.safetensors` a14b18bbd9a8fde6ec47148c90a8bac66aa4f3ad4e7cc8e323f854e201a50871; `adapter_config.json` 936f087670a7258dab34d83b87c16457d4707fdf1f58872f59fbe75c82961bfc |
| `sft_a25` | `sft_v9` with lora_alpha=16 (alpha = 0.25) | none (interpolation) | `adapter_model.safetensors` = `sft_v9`'s; `adapter_config.json` 13f7445977cb0cc55de8ba2cf55a98c41a908172a2cf99e4f9d1d2af8098cc90 |
| `sft_a50` | `sft_v9` with lora_alpha=32 (alpha = 0.5) | none (interpolation) | `adapter_model.safetensors` = `sft_v9`'s; `adapter_config.json` 60380693943b192d204dadb709a0d7d7afd053c6cd5536cbc126cf20dc5fffcd |
| `soup14` | r=96, alpha=64, 60,555,264 params | 7 SFT runs (seeds 7506-7511, ranks 32/48/64, AdamW and LoRA+) on the same train-split views plus 207 on-policy failure trajectories mined with 2-fold **schema-disjoint** out-of-fold inference on the train split; the 14 checkpoints (epochs 2 and 3 of each run) are merged exactly as one concatenated low-rank update and projected to rank 96 by QR + SVD (89.8% spectral energy) | `adapter_model.safetensors` 132dbef81156db0174aacefad46357d6f7d97661e6141380e7bf44793a20e7a9; `adapter_config.json` 18dbcc15dcbce826b237e25a4ecde4f155cf52a9c6f59ce7f24b9d5a2bf9b288 |

The adapters use the same prompt format as `harness/agent.py` (`HarnessAgent._prompt`),
so every harness in the grid talks to every policy in the format it was trained on.

Download: `python scripts/fetch_checkpoints.py` places them in `checkpoints/adapters/{sft_v9,soup14}/`,
derives `sft_a25` and `sft_a50` from `sft_v9`, and verifies the hashes above. They are needed **only** for live regeneration; the paper's
numbers replay from `results/llm_cache/`.
