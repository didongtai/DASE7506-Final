"""Download the two LoRA adapters from this repository's GitHub release, derive the two
weight-interpolated policies from the SFT adapter, and verify every file.

    python scripts/fetch_checkpoints.py [--release-url URL]

sft_a25 / sft_a50 are theta_base + alpha * Delta(sft_v9) with alpha = 0.25 / 0.5. With LoRA,
Delta = (lora_alpha / r) * B A, so they reuse sft_v9's weight file unchanged and only scale
lora_alpha (64 -> 16 / 32) in adapter_config.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RELEASE = "https://github.com/didongtai/DASE7506-Final/releases/download/v1.0"
FILES = {
    "sft_v9/adapter_config.json": "936f087670a7258dab34d83b87c16457d4707fdf1f58872f59fbe75c82961bfc",
    "sft_v9/adapter_model.safetensors": "a14b18bbd9a8fde6ec47148c90a8bac66aa4f3ad4e7cc8e323f854e201a50871",
    "soup14/adapter_config.json": "18dbcc15dcbce826b237e25a4ecde4f155cf52a9c6f59ce7f24b9d5a2bf9b288",
    "soup14/adapter_model.safetensors": "132dbef81156db0174aacefad46357d6f7d97661e6141380e7bf44793a20e7a9",
}
INTERPOLATED = {"sft_a25": 0.25, "sft_a50": 0.5}
DERIVED_CONFIG_SHA256 = {
    "sft_a25": "13f7445977cb0cc55de8ba2cf55a98c41a908172a2cf99e4f9d1d2af8098cc90",
    "sft_a50": "60380693943b192d204dadb709a0d7d7afd053c6cd5536cbc126cf20dc5fffcd",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-url", default=DEFAULT_RELEASE)
    args = ap.parse_args()
    for rel, digest in FILES.items():
        dest = ROOT / "checkpoints" / "adapters" / rel
        if dest.exists() and sha256(dest) == digest:
            print("ok (cached)", rel)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        asset = rel.replace("/", "__")  # release assets are flat: sft_v9__adapter_model.safetensors
        url = f"{args.release_url}/{asset}"
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)
        got = sha256(dest)
        if got != digest:
            dest.unlink()
            raise SystemExit(f"SHA-256 mismatch for {rel}: {got}")
        print("ok", rel)
    derive_interpolated()


def derive_interpolated():
    src = ROOT / "checkpoints" / "adapters" / "sft_v9"
    for name, scale in INTERPOLATED.items():
        dest = ROOT / "checkpoints" / "adapters" / name
        dest.mkdir(parents=True, exist_ok=True)
        model = dest / "adapter_model.safetensors"
        if not (model.exists() and sha256(model) == FILES["sft_v9/adapter_model.safetensors"]):
            shutil.copyfile(src / "adapter_model.safetensors", model)
        cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
        cfg["lora_alpha"] = cfg["lora_alpha"] * scale
        with open(dest / "adapter_config.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(cfg, fh, indent=2)
        got = sha256(dest / "adapter_config.json")
        if got != DERIVED_CONFIG_SHA256[name]:
            raise SystemExit(f"SHA-256 mismatch for derived {name} config: {got}")
        print("ok (derived)", name, f"lora_alpha={cfg['lora_alpha']}")


if __name__ == "__main__":
    main()
