"""Download the two LoRA adapters from this repository's GitHub release and verify them.

    python scripts/fetch_checkpoints.py [--release-url URL]
"""
from __future__ import annotations

import argparse
import hashlib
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


if __name__ == "__main__":
    main()
