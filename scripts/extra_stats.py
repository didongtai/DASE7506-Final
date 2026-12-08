"""Secondary statistics quoted in the paper (failure analysis, costs, conditional effects).

    python scripts/extra_stats.py   -> results/analysis/extra_stats.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.agent import COMPONENTS, harness_name  # noqa: E402

W = ("base", "sft_a25", "sft_a50", "sft_v9", "soup14")


def load(split, w, h):
    return json.loads((ROOT / "results" / "grid" / split / w / f"{h}.json").read_text(encoding="utf-8"))


def acc(split, w, h):
    return load(split, w, h)["accuracy"]


def conditional_effect(split, w, c, given, value):
    """Main effect of c averaged only over settings where component `given` == value."""
    others = [x for x in COMPONENTS if x not in (c, given)]
    diffs = []
    for bits in itertools.product((0, 1), repeat=len(others)):
        cfg = dict(zip(others, bits), **{given: value})
        diffs.append(acc(split, w, harness_name({**cfg, c: 1})) - acc(split, w, harness_name({**cfg, c: 0})))
    return sum(diffs) / len(diffs)


def main():
    out = {}
    # oracle over all harnesses
    for split in ("validation", "test"):
        for w in W:
            rs = [json.loads(f.read_text(encoding="utf-8"))
                  for f in (ROOT / "results" / "grid" / split / w).glob("*.json")]
            ids = list(rs[0]["passed"])
            out[f"oracle:{split}:{w}"] = sum(any(r["passed"][i] for r in rs) for i in ids)
    # feedback: triggered, repeated, fixed/broken vs core
    for w in W:
        rf, rc = load("test", w, "F"), load("test", w, "core")
        calls_core = {c["id"]: c["tool_calls"] for c in rc["costs"]}
        trig = [c for c in rf["costs"] if c["completions"] > 1]
        out[f"feedback:{w}"] = {
            "triggered": len(trig),
            "repeated_query": sum(c["tool_calls"] == calls_core[c["id"]] for c in trig),
            "fixed_vs_core": sum(rf["passed"][i] and not rc["passed"][i] for i in rf["passed"]),
            "broken_vs_core": sum(rc["passed"][i] and not rf["passed"][i] for i in rf["passed"])}
    # failures: passed the public check but failed hidden instances
    for w in W:
        for h in ("core", "HPRA", "HPRFVA"):
            r = load("test", w, h)
            fp = other = 0
            for p in r["document"]["predictions"]:
                if r["passed"][p["id"]]:
                    continue
                m = None
                for e in p["trace"]:
                    if e["tool"] == "check" and e["sql"] == p["sql"]:
                        m = e["observation"].get("matches_example")
                if m:
                    fp += 1
                else:
                    other += 1
            out[f"failures:{w}:{h}"] = {"false_pass": fp, "no_public_match": other}
    # costs
    for w in W:
        for h in ("core", "HPRA", "HPRFVA"):
            r = load("test", w, h)
            out[f"cost:{w}:{h}"] = {"tool_calls": round(r["mean_tool_calls"], 3),
                                    "completions": round(r["mean_completions"], 3)}
    # Vote conditional on Hint (validation and test, base)
    for split in ("validation", "test"):
        for w in W:
            out[f"vote_given_hint:{split}:{w}"] = {
                "hint_off": round(conditional_effect(split, w, "V", "H", 0), 2),
                "hint_on": round(conditional_effect(split, w, "V", "H", 1), 2)}
    # greedy-search diagnostic for SFT (why it stops at HRF)
    summary = json.loads((ROOT / "results" / "analysis" / "summary.json").read_text())
    out["greedy_paths"] = {w: summary["search"][w]["greedy_path"] for w in W}
    path = ROOT / "results" / "analysis" / "extra_stats.json"
    path.write_text(json.dumps(out, indent=1), newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
