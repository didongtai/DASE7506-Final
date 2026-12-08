"""Compare two grid directories cell by cell (e.g. a fresh replay against the shipped results).

    python scripts/compare_grids.py results/grid results/replay_check

Every field of every cell is compared, including each task's submitted SQL and full tool
trace; only wall-clock timings (prediction_seconds) are ignored. Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IGNORED = {"prediction_seconds"}


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in IGNORED}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("candidate")
    args = ap.parse_args()
    ref, cand = Path(args.reference), Path(args.candidate)
    files = sorted(ref.rglob("*.json"))
    missing, acc_diff, other_diff = [], [], []
    for f in files:
        rel = f.relative_to(ref)
        g = cand / rel
        if not g.exists():
            missing.append(str(rel))
            continue
        a = json.loads(f.read_text(encoding="utf-8"))
        b = json.loads(g.read_text(encoding="utf-8"))
        if a.get("accuracy") != b.get("accuracy") or a.get("passed") != b.get("passed"):
            acc_diff.append(f"{rel}: {a.get('accuracy')} vs {b.get('accuracy')}")
        elif strip(a) != strip(b):
            other_diff.append(str(rel))
    print(f"reference cells {len(files)}  missing {len(missing)}  "
          f"outcome mismatches {len(acc_diff)}  trace-only mismatches {len(other_diff)}")
    for line in (acc_diff + other_diff)[:20]:
        print("  ", line)
    return 1 if (missing or acc_diff or other_diff) else 0


if __name__ == "__main__":
    sys.exit(main())
