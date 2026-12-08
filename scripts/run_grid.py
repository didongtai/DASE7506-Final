"""Run every (weights, harness) cell on a split with the official tools and scorer.

Example (exact replay from the shipped completion cache, CPU only, no model needed):
    python scripts/run_grid.py --split validation --weights base sft_v9 soup14 --harness all
Live generation (GPU, writes new completions into results/llm_cache/*.jsonl):
    python scripts/run_grid.py --split validation --weights soup14 --harness all --llm-mode live

Each cell writes results/grid/<split>/<weights>/<harness>.json with the official score
summary, per-task pass/fail, cost counters and the official prediction document.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.agent import COMPONENTS, HarnessAgent, harness_name, parse_harness  # noqa: E402
from harness.llm import LLM  # noqa: E402
from harness.weights import WEIGHTS, resolve_weights  # noqa: E402
from mp3_sql.common import BUDGET, PROTOCOL, digest, load_bank, write_json  # noqa: E402
from mp3_sql.environment import Tools, rollout  # noqa: E402
from mp3_sql.score import load_cases, score_document  # noqa: E402


def all_harnesses():
    names = []
    for bits in itertools.product((0, 1), repeat=len(COMPONENTS)):
        names.append(harness_name({c: b for c, b in zip(COMPONENTS, bits)}))
    return sorted(names, key=lambda n: (len(n.replace("core", "")), n))


def run_cell(rows, manifest, folder, tools, cases, case_root, llm, hname, split, score_cache,
             feedback="greedy"):
    cfg = parse_harness(hname)
    started = time.perf_counter()
    predictions, costs = [], []
    for row in rows:
        agent = HarnessAgent(cfg, llm, feedback=feedback)
        pred = rollout(row, tools, agent)
        predictions.append(pred)
        s = agent.summary()
        costs.append({"id": row["id"], "tool_calls": pred["tool_calls"],
                      "completions": s["completions"], "llm_tokens": s["llm_tokens"],
                      "llm_errors": s["llm_errors"],
                      "submit_sources": s["events"][-1]["sources"] if s["events"] else []})
    seconds = time.perf_counter() - started
    document = {"protocol": PROTOCOL, "split": split, "budget": BUDGET,
                "bank_sha256": digest(folder / f"{split}.jsonl"),
                "manifest_sha256": digest(folder / "manifest.json"),
                "predictions": predictions, "prediction_seconds": seconds}
    scored = score_document(document, rows, manifest, folder, cases, case_root,
                            workers=1, cache=score_cache)
    passed = {r["id"]: bool(r["passed"]) for r in scored["per_question"]}
    extra = {} if feedback == "greedy" else {"feedback": feedback}  # main-grid format unchanged
    return {
        **extra,
        "split": split, "weights": llm.weights_id, "harness": hname,
        "components": cfg, "n": scored["n"], "correct": scored["correct"],
        "accuracy": scored["accuracy"], "mean_tool_calls": scored["mean_tool_calls"],
        "mean_completions": sum(c["completions"] for c in costs) / len(costs),
        "mean_llm_tokens": sum(c["llm_tokens"] for c in costs) / len(costs),
        "llm_errors": sum(c["llm_errors"] for c in costs),
        "prediction_seconds": seconds,
        "passed": passed, "costs": costs, "document": document,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "validation", "test"), required=True)
    ap.add_argument("--weights", nargs="+", default=list(WEIGHTS))
    ap.add_argument("--harness", nargs="+", default=["all"],
                    help="'all' for the 64-cell factorial, 'allF' for the 32 cells with Feedback, "
                         "or names such as core HPRFVA")
    ap.add_argument("--feedback", choices=("greedy", "sample", "resample"), default="greedy",
                    help="Feedback variant (greedy = main grid; sample/resample = Sec. IV-G)")
    ap.add_argument("--llm-mode", choices=("replay", "live"), default="replay")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "grid")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N tasks")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    rows, manifest, folder = load_bank(args.split)
    if args.limit:
        rows = rows[: args.limit]
    cases, case_root = load_cases(args.split, folder)
    if args.limit:
        cases = {**cases, "ids": [r["id"] for r in rows]}
    tools = Tools(folder, manifest, cache={})
    score_cache = {}
    if args.harness == ["all"]:
        harnesses = all_harnesses()
    elif args.harness == ["allF"]:
        harnesses = [h for h in all_harnesses() if "F" in h]
    else:
        harnesses = args.harness

    for w in args.weights:
        llm = LLM(**resolve_weights(w, mode=args.llm_mode))
        for h in harnesses:
            path = args.out / args.split / w / f"{h}.json"
            if args.skip_existing and path.exists():
                continue
            res = run_cell(rows, manifest, folder, tools, cases, case_root, llm, h,
                           args.split, score_cache, feedback=args.feedback)
            write_json(path, res)
            print(json.dumps({"weights": w, "harness": h, "correct": res["correct"],
                              "n": res["n"], "acc": round(res["accuracy"], 2),
                              "calls": round(res["mean_tool_calls"], 2),
                              "compl": round(res["mean_completions"], 2),
                              "llm_err": res["llm_errors"],
                              "sec": round(res["prediction_seconds"], 1),
                              "cache": dict(llm.stats)}), flush=True)


if __name__ == "__main__":
    main()
