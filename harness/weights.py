"""The policy weights theta compared in this study (all share base Qwen/Qwen3-0.6B).

  base     the unchanged base model, no adapter
  sft_a25  weight interpolation theta_base + 0.25 * Delta(sft_v9) (sft_v9 with lora_alpha 16)
  sft_a50  weight interpolation theta_base + 0.50 * Delta(sft_v9) (sft_v9 with lora_alpha 32)
  sft_v9   a single-seed LoRA (r=32, 3 epochs) supervised on train-split repair views
  soup14  a QR-SVD merge (r=96) of 14 LoRA checkpoints (7 SFT runs x 2 epochs)

All adapters were trained only on the 480 training tasks (see checkpoints/PROVENANCE.md).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ("base", "sft_a25", "sft_a50", "sft_v9", "soup14")
ADAPTER_DIRS = {"base": None, "sft_a25": "sft_a25", "sft_a50": "sft_a50", "sft_v9": "sft_v9",
                "soup14": "soup14"}


def resolve_weights(weights_id, mode="replay", cache_dir=None):
    if weights_id not in WEIGHTS:
        raise ValueError(f"Unknown weights '{weights_id}', expected one of {WEIGHTS}")
    base_dir = os.environ.get("FP_BASE_MODEL", str(ROOT / "checkpoints" / "Qwen3-0.6B"))
    adapters = Path(os.environ.get("FP_ADAPTERS", str(ROOT / "checkpoints" / "adapters")))
    sub = ADAPTER_DIRS[weights_id]
    cache_dir = Path(cache_dir or os.environ.get("FP_CACHE_DIR", str(ROOT / "results" / "llm_cache")))
    return {"weights_id": weights_id, "base_dir": base_dir,
            "adapter_dir": str(adapters / sub) if sub else None,
            "cache_path": str(cache_dir / f"{weights_id}.jsonl"), "mode": mode}
