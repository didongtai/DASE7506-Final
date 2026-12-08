"""Follow-up experiment on the Feedback component (report Sec. IV-G).

    python scripts/feedback_variants.py   # reads results/grid, results/grid_fs, results/grid_rs

For every policy, the main effect of Feedback is recomputed with the 32 F-on cells taken from
each variant (greedy = main grid; Fs = sampled revisions with feedback; Rs = sampled re-draws
without feedback) and the same 32 F-off cells from the main grid. Paired differences
between variants use the same task bootstrap (B=2000, seed 7506) as analyze.py.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.agent import COMPONENTS, harness_name  # noqa: E402

WEIGHTS = ("base", "sft_a25", "sft_a50", "sft_v9", "soup14")
VARIANTS = {"greedy": ROOT / "results" / "grid", "sample": ROOT / "results" / "grid_fs",
            "resample": ROOT / "results" / "grid_rs"}
OUT = ROOT / "results" / "analysis" / "feedback_variants.json"
B = 2000


def load_cell(root, split, w, h):
    f = root / split / w / f"{h}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def pairs():
    others = [c for c in COMPONENTS if c != "F"]
    for bits in itertools.product((0, 1), repeat=len(others)):
        cfg = dict(zip(others, bits))
        yield harness_name({**cfg, "F": 0}), harness_name({**cfg, "F": 1})


def main():
    rng = np.random.default_rng(7506)
    res = {}
    for split in ("validation", "test"):
        ids, idx = None, None
        res[split] = {}
        for w in WEIGHTS:
            per_variant, info = {}, {}
            for v, root in VARIANTS.items():
                diffs, compl, rev_sub, rev_ok, n_cells = [], [], 0, 0, 0
                for off, on in pairs():
                    a = load_cell(VARIANTS["greedy"], split, w, off)
                    b = load_cell(root, split, w, on)
                    if a is None or b is None:
                        continue
                    if ids is None:
                        ids = list(a["passed"])
                        idx = rng.integers(0, len(ids), size=(B, len(ids)))
                    diffs.append(np.array([b["passed"][i] - a["passed"][i] for i in ids], float))
                    compl.append(b["mean_completions"] - a["mean_completions"])
                    for c in b["costs"]:
                        # submitted candidate was *created* by a revision (first source)
                        if c["submit_sources"] and c["submit_sources"][0].startswith("llm_rev"):
                            rev_sub += 1
                            rev_ok += int(b["passed"][c["id"]])
                    n_cells += 1
                if n_cells != 32:
                    continue
                per_task = np.mean(diffs, axis=0)
                per_variant[v] = per_task
                stats = per_task[idx].mean(axis=1)
                info[v] = {"effect": round(100 * float(per_task.mean()), 2),
                           "ci": [round(100 * float(np.percentile(stats, q)), 2) for q in (2.5, 97.5)],
                           "extra_completions": round(float(np.mean(compl)), 3),
                           "submitted_from_revision_per_cell": round(rev_sub / n_cells, 2),
                           "of_which_correct_per_cell": round(rev_ok / n_cells, 2)}
            for a_, b_ in (("sample", "greedy"), ("resample", "sample"), ("resample", "greedy")):
                if a_ in per_variant and b_ in per_variant:
                    d = per_variant[a_] - per_variant[b_]
                    stats = d[idx].mean(axis=1)
                    info[f"{a_}-{b_}"] = {
                        "diff": round(100 * float(d.mean()), 2),
                        "ci": [round(100 * float(np.percentile(stats, q)), 2) for q in (2.5, 97.5)]}
            # Best-harness view: HPRA vs HPRFA under each variant.
            for v, root in VARIANTS.items():
                c = load_cell(root, split, w, "HPRFA")
                if c is not None:
                    info.setdefault("HPRFA_acc", {})[v] = round(c["accuracy"], 2)
            base_cell = load_cell(VARIANTS["greedy"], split, w, "HPRA")
            if base_cell is not None:
                info["HPRA_acc"] = round(base_cell["accuracy"], 2)
            res[split][w] = info
    res["mechanism_test_core_F"] = mechanism("test")
    OUT.write_text(json.dumps(res, indent=1), newline="\n")
    print(json.dumps(res, indent=1))


def mechanism(split, harness="F"):
    """Replay the core+F harness from the cache and count what the revision step produced."""
    from harness.agent import HarnessAgent, parse_harness
    from harness.llm import LLM
    from harness.weights import resolve_weights
    from mp3_sql.common import load_bank
    from mp3_sql.environment import Tools, rollout

    rows, manifest, folder = load_bank(split)
    tools = Tools(folder, manifest, cache={})
    out = {}
    for w in WEIGHTS:
        llm = LLM(**resolve_weights(w, mode="replay"))
        out[w] = {}
        for v, root in VARIANTS.items():
            cell = load_cell(root, split, w, harness)
            if cell is None:
                continue
            m = {"triggered": 0, "revision_calls": 0, "repeats": 0, "new_candidates": 0,
                 "new_match_public": 0, "submitted_new_correct": 0, "submitted_new": 0}
            for row in rows:
                agent = HarnessAgent(parse_harness(harness), llm, feedback=v)
                rollout(row, tools, agent)
                rev = [c for c in agent.cands if c.sources[0].startswith("llm_rev")]
                full = [c for c in agent.cands if "llm_full" in c.sources]
                # F runs iff the model's first answer was checked and did not match
                pre_match = any(c.fb and c.fb.get("matches_example") for c in agent.cands
                                if not c.sources[0].startswith("llm_rev"))
                trig = bool(full) and full[0].fb is not None and not pre_match
                if not trig:
                    continue
                m["triggered"] += 1
                calls = agent.completions - 1
                m["revision_calls"] += calls
                m["repeats"] += calls - len(rev)
                m["new_candidates"] += len(rev)
                m["new_match_public"] += sum(bool(c.fb and c.fb.get("matches_example")) for c in rev)
                src = agent.events[-1]["sources"] if agent.events else []
                if src and src[0].startswith("llm_rev"):
                    m["submitted_new"] += 1
                    m["submitted_new_correct"] += int(cell["passed"][row["id"]])
            out[w][v] = m
            print(split, w, v, m, flush=True)
    return out


if __name__ == "__main__":
    main()
