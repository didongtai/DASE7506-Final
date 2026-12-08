"""Exact Shapley attribution over the full 2^6 factorial, pairwise interactions, and a
two-player (weights, harness) Shapley split.

    python scripts/attribution.py      # reads results/grid, writes results/analysis/attribution.json
                                       # and report/figures/interactions_<split>.{pdf,png}

Shapley value of component c for policy w (accuracy game v(S) = accuracy of harness S):
    phi_c = sum_{S not containing c} |S|!(n-|S|-1)!/n! * (v(S+c) - v(S)).
It is linear in v, so it is computed per task and bootstrapped over tasks (B=2000, seed 7506),
like the main effects in analyze.py. The main effect used in the paper is the Banzhaf value
(uniform weights over S); Shapley instead splits v(all) - v(core) exactly among components.
"""
from __future__ import annotations

import os
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # reproducible PDF timestamps

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from analyze import CNAME, FIG, OUT, WEIGHTS, WLABEL, load, vectors  # noqa: E402
from harness.agent import COMPONENTS, harness_name  # noqa: E402

B = 2000
N = len(COMPONENTS)


def name(subset):
    return harness_name({c: (c in subset) for c in COMPONENTS})


def shapley_per_task(P, w):
    out = {}
    for c in COMPONENTS:
        others = [x for x in COMPONENTS if x != c]
        acc = 0.0
        for k in range(N):
            wt = math.factorial(k) * math.factorial(N - k - 1) / math.factorial(N)
            for S in itertools.combinations(others, k):
                acc = acc + wt * (P[(w, name(set(S) | {c}))] - P[(w, name(set(S)))])
        out[c] = acc
    return out


def interaction_per_task(P, w, c, d):
    """Average 2-way interaction of c and d over the 16 settings of the other components."""
    others = [x for x in COMPONENTS if x not in (c, d)]
    terms = []
    for bits in itertools.product((0, 1), repeat=len(others)):
        base = {x for x, b in zip(others, bits) if b}
        terms.append(P[(w, name(base | {c, d}))] - P[(w, name(base | {c}))]
                     - P[(w, name(base | {d}))] + P[(w, name(base))])
    return np.mean(terms, axis=0)


def ci(per_task, idx):
    stats = per_task[idx].mean(axis=1)
    return [round(100 * float(np.percentile(stats, 2.5)), 2),
            round(100 * float(np.percentile(stats, 97.5)), 2)]


def main():
    res = {}
    rng = np.random.default_rng(7506)
    for split in ("validation", "test"):
        data = load(split)
        if not data:
            continue
        ids, P, _ = vectors(data, split)
        n = len(ids)
        idx = rng.integers(0, n, size=(B, n))
        r = {"shapley": {}, "interactions": {}, "two_player": {}}
        for w in WEIGHTS:
            sh = shapley_per_task(P, w)
            r["shapley"][w] = {c: {"value": round(100 * float(sh[c].mean()), 2), "ci": ci(sh[c], idx)}
                               for c in COMPONENTS}
            total = 100 * (P[(w, "HPRFVA")].mean() - P[(w, "core")].mean())
            r["shapley"][w]["_total"] = round(float(total), 2)
            r["interactions"][w] = {}
            for c, d in itertools.combinations(COMPONENTS, 2):
                it = interaction_per_task(P, w, c, d)
                r["interactions"][w][c + d] = {"value": round(100 * float(it.mean()), 2),
                                               "ci": ci(it, idx)}
        # Two-player game: weights in {base, trained} x harness in {core, target}.
        for tw in [w for w in WEIGHTS if w != "base"]:
            for th in ("HPRFVA", "HPRA"):
                v0 = P[("base", "core")].mean()
                vw = P[(tw, "core")].mean()
                vh = P[("base", th)].mean()
                vwh = P[(tw, th)].mean()
                phi_w = 0.5 * ((vw - v0) + (vwh - vh))
                phi_h = 0.5 * ((vh - v0) + (vwh - vw))
                r["two_player"][f"{tw}:{th}"] = {
                    "total": round(100 * float(vwh - v0), 2),
                    "weights": round(100 * float(phi_w), 2),
                    "harness": round(100 * float(phi_h), 2),
                    "interaction": round(100 * float(vwh - vw - vh + v0), 2)}
        res[split] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "attribution.json").write_text(json.dumps(res, indent=1), newline="\n")
    make_figure(res)
    for split, r in res.items():
        print(split)
        for w in WEIGHTS:
            s = r["shapley"][w]
            print("  shapley", w, {c: s[c]["value"] for c in COMPONENTS}, "total", s["_total"])
        for k, v in r["two_player"].items():
            print("  2p", k, v)
        for w in WEIGHTS:
            top = sorted(r["interactions"][w].items(), key=lambda kv: -abs(kv[1]["value"]))[:4]
            print("  int", w, [(k, v["value"], v["ci"]) for k, v in top])


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5})
    for split, r in res.items():
        fig, axes = plt.subplots(1, len(WEIGHTS), figsize=(3.45, 1.05))
        mats = []
        for w in WEIGHTS:
            m = np.full((N, N), np.nan)
            for i, c in enumerate(COMPONENTS):
                for j, d in enumerate(COMPONENTS):
                    if i < j:
                        m[j, i] = r["interactions"][w][c + d]["value"]
            mats.append(m[1:, :-1])  # drop the empty first row / last column
        lim = max(np.nanmax(np.abs(m)) for m in mats)
        for ax, w, m in zip(axes, WEIGHTS, mats):
            im = ax.imshow(m, cmap="RdBu", vmin=-lim, vmax=lim)
            for i in range(N - 1):
                for j in range(N - 1):
                    if not np.isnan(m[i, j]) and abs(m[i, j]) >= 1.5:
                        ax.text(j, i, f"{m[i, j]:+.0f}", ha="center", va="center", fontsize=3.8,
                                color="white" if abs(m[i, j]) > 0.6 * lim else "black")
            ax.set_xticks(range(N - 1))
            ax.set_yticks(range(N - 1))
            ax.set_xticklabels(COMPONENTS[:-1], fontsize=4.6)
            ax.set_yticklabels(COMPONENTS[1:] if w == "base" else [], fontsize=4.6)
            ax.tick_params(length=0, pad=1)
            ax.set_title(WLABEL[w], fontsize=6, pad=1.5)
            for s in ax.spines.values():
                s.set_visible(False)
        cax = fig.add_axes([0.92, 0.14, 0.012, 0.68])
        cb = fig.colorbar(im, cax=cax, ticks=[-4, 0, 4])
        cb.ax.tick_params(labelsize=5, length=1.5)
        cb.outline.set_linewidth(0.3)
        fig.subplots_adjust(left=0.04, right=0.91, top=0.86, bottom=0.1, wspace=0.06)
        fig.savefig(FIG / f"interactions_{split}.pdf")
        fig.savefig(FIG / f"interactions_{split}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
