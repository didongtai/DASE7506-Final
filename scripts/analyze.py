"""Analyse the (weights x harness) grid: effects, interactions, search, transfer, cost.

    python scripts/analyze.py            # reads results/grid, writes results/analysis + report/
"""
from __future__ import annotations

import os
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # reproducible PDF timestamps

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.agent import COMPONENTS, harness_name, parse_harness  # noqa: E402

GRID = ROOT / "results" / "grid"
OUT = ROOT / "results" / "analysis"
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"
WEIGHTS = ("base", "sft_a25", "sft_a50", "sft_v9", "soup14")
WLABEL = {"base": "Base", "sft_a25": "SFT/4", "sft_a50": "SFT/2", "sft_v9": "SFT", "soup14": "Soup"}
WCOLOR = {"base": "#9aa5b1", "sft_a25": "#a6c8e8", "sft_a50": "#6f9fd0", "sft_v9": "#2f5d8f",
          "soup14": "#e45756"}
CCOLOR = {"H": "#f2b134", "P": "#7fb7be", "R": "#9c89b8", "F": "#ef6f6c", "V": "#68b684",
          "A": "#5b8def"}
CNAME = {"H": "Hint", "P": "Probe", "R": "Repair", "F": "Feedback", "V": "Vote", "A": "Audit"}
B = 2000
RNG = np.random.default_rng(7506)
GREEDY_LOG = {}


def load(split):
    data = {}
    for w in WEIGHTS:
        d = GRID / split / w
        if not d.exists():
            continue
        for f in sorted(d.glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            data[(w, r["harness"])] = r
    return data


def vectors(data, split):
    ids = None
    P, cost = {}, {}
    for (w, h), r in data.items():
        if ids is None:
            ids = list(r["passed"])
        P[(w, h)] = np.array([r["passed"][i] for i in ids], dtype=float)
        cost[(w, h)] = (r["mean_tool_calls"], r["mean_completions"], r["mean_llm_tokens"])
    return ids, P, cost


def full_factorial(P, w):
    return all((w, harness_name(dict(zip(COMPONENTS, bits)))) in P
               for bits in itertools.product((0, 1), repeat=len(COMPONENTS)))


def pairs(c):
    """All (harness without c, harness with c) pairs of the factorial."""
    others = [x for x in COMPONENTS if x != c]
    out = []
    for bits in itertools.product((0, 1), repeat=len(others)):
        cfg = dict(zip(others, bits))
        off = harness_name({**cfg, c: 0})
        on = harness_name({**cfg, c: 1})
        out.append((off, on))
    return out


def effect_per_task(P, w, c):
    return np.mean([P[(w, on)] - P[(w, off)] for off, on in pairs(c)], axis=0)


def boot_ci(per_task, idx):
    stats = per_task[idx].mean(axis=1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def kendall(a, b):
    from scipy.stats import kendalltau
    t, p = kendalltau(a, b)
    return float(t), float(p)


def mcnemar(a, b):
    from scipy.stats import binomtest
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def search_exhaustive(P, w, ids_mask=None):
    best = None
    for (ww, h), v in P.items():
        if ww != w:
            continue
        acc = v[ids_mask].mean() if ids_mask is not None else v.mean()
        key = (acc, -len(h.replace("core", "")), h)
        if best is None or key > best[0]:
            best = (key, h)
    return best[1]


def search_greedy(P, w, held_in, held_out):
    """Self-Harness style: add one component at a time; accept only if held-in improves
    strictly and held-out does not drop. Returns the accepted path."""
    cur = {c: 0 for c in COMPONENTS}
    path = [harness_name(cur)]
    log = []
    while True:
        h0 = harness_name(cur)
        base_in, base_out = P[(w, h0)][held_in].sum(), P[(w, h0)][held_out].sum()
        best = None
        step = {"from": h0, "held_in": int(base_in), "held_out": int(base_out), "tried": {}}
        for c in COMPONENTS:
            if cur[c]:
                continue
            h = harness_name({**cur, c: 1})
            gin, gout = P[(w, h)][held_in].sum(), P[(w, h)][held_out].sum()
            step["tried"][c] = [int(gin - base_in), int(gout - base_out)]
            if gin > base_in and gout >= base_out and (best is None or gin > best[0]):
                best = (gin, c)
        log.append(step)
        if best is None:
            GREEDY_LOG[w] = log
            return path
        cur[best[1]] = 1
        path.append(harness_name(cur))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    summary = {}
    splits = {}
    for split in ("validation", "test"):
        data = load(split)
        if data:
            splits[split] = vectors(data, split)
    if "validation" not in splits:
        raise SystemExit("No validation grid found")

    # ---------------------------------------------------------- accuracy table
    rows = []
    for split, (ids, P, cost) in splits.items():
        for (w, h), v in sorted(P.items()):
            rows.append({"split": split, "weights": w, "harness": h, "n": len(ids),
                         "correct": int(v.sum()), "accuracy": 100 * v.mean(),
                         "tool_calls": cost[(w, h)][0], "completions": cost[(w, h)][1],
                         "llm_tokens": cost[(w, h)][2]})
    (OUT / "all_cells.json").write_text(json.dumps(rows, indent=1), newline="\n")
    with (OUT / "all_cells.csv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("split,weights,harness,n,correct,accuracy,tool_calls,completions,llm_tokens\n")
        for r in rows:
            fh.write(f"{r['split']},{r['weights']},{r['harness']},{r['n']},{r['correct']},"
                     f"{r['accuracy']:.2f},{r['tool_calls']:.3f},{r['completions']:.3f},{r['llm_tokens']:.1f}\n")

    # ----------------------------------------- main effects and interactions
    for split, (ids, P, cost) in splits.items():
        n = len(ids)
        idx = RNG.integers(0, n, size=(B, n))
        ws = [w for w in WEIGHTS if full_factorial(P, w)]
        eff = {}
        for w in ws:
            for c in COMPONENTS:
                pt = effect_per_task(P, w, c)
                lo, hi = boot_ci(pt, idx)
                eff[f"{w}:{c}"] = {"effect": 100 * pt.mean(), "ci": [100 * lo, 100 * hi]}
        inter = {}
        for a, b in itertools.combinations(ws, 2):
            for c in COMPONENTS:
                d = effect_per_task(P, b, c) - effect_per_task(P, a, c)
                lo, hi = boot_ci(d, idx)
                inter[f"{b}-{a}:{c}"] = {"diff": 100 * d.mean(), "ci": [100 * lo, 100 * hi]}
        # weight gain as a function of the harness
        gain = {}
        for a, b in itertools.combinations(ws, 2):
            hs = sorted({h for (w, h) in P if w == a} & {h for (w, h) in P if w == b})
            g = np.array([P[(b, h)].mean() - P[(a, h)].mean() for h in hs]) * 100
            base_acc = np.array([P[(a, h)].mean() for h in hs]) * 100
            r = float(np.corrcoef(base_acc, g)[0, 1]) if len(hs) > 2 else float("nan")
            gain[f"{b}-{a}"] = {"mean": float(g.mean()), "min": float(g.min()),
                                "max": float(g.max()), "corr_with_weak_acc": r,
                                "core": float(g[hs.index("core")]) if "core" in hs else None,
                                "all": float(g[hs.index("HPRFVA")]) if "HPRFVA" in hs else None}
        # rank agreement of the 64 harnesses across weights
        ranks = {}
        for a, b in itertools.combinations(ws, 2):
            hs = sorted({h for (w, h) in P if w == a} & {h for (w, h) in P if w == b})
            ranks[f"{a}~{b}"] = kendall([P[(a, h)].mean() for h in hs],
                                        [P[(b, h)].mean() for h in hs])
        competence = {}
        for w in ws:
            accs = {h: 100 * P[(w2, h)].mean() for (w2, h) in P if w2 == w}
            competence[w] = {"core": accs["core"], "all": accs["HPRFVA"],
                             "best": max(accs.values()), "worst": min(accs.values()),
                             "harness_gain_all": accs["HPRFVA"] - accs["core"],
                             "harness_gain_best": max(accs.values()) - accs["core"]}
        summary[split] = {"main_effects": eff, "interactions": inter,
                          "weight_gain_by_harness": gain, "kendall_across_weights": ranks,
                          "competence": competence}

    # ------------------------------------------------------ harness search
    ids_v, Pv, _ = splits["validation"]
    n_v = len(ids_v)
    order = RNG.permutation(n_v)
    held_in, held_out = np.sort(order[: n_v // 2]), np.sort(order[n_v // 2:])
    search = {}
    for w in [w for w in WEIGHTS if full_factorial(Pv, w)]:
        search[w] = {"exhaustive": search_exhaustive(Pv, w),
                     "greedy_path": search_greedy(Pv, w, held_in, held_out)}
        search[w]["greedy"] = search[w]["greedy_path"][-1]
        search[w]["greedy_log"] = GREEDY_LOG.get(w)
    summary["search"] = search
    if "test" in splits:
        ids_t, Pt, cost_t = splits["test"]
        transfer = {}
        for kind in ("exhaustive", "greedy"):
            mat = {}
            for src in search:
                h = search[src][kind]
                for tgt in WEIGHTS:
                    if (tgt, h) in Pt:
                        mat[f"{src}->{tgt}"] = {"harness": h, "acc": 100 * Pt[(tgt, h)].mean()}
            transfer[kind] = mat
        summary["transfer_test"] = transfer
        # validation->test rank agreement per weights (is harness selection overfit?)
        vt = {}
        for w in WEIGHTS:
            hs = sorted({h for (ww, h) in Pv if ww == w} & {h for (ww, h) in Pt if ww == w})
            if len(hs) > 2:
                vt[w] = kendall([Pv[(w, h)].mean() for h in hs], [Pt[(w, h)].mean() for h in hs])
        summary["kendall_val_test"] = vt
        # key paired tests on test
        tests = {}
        for w in WEIGHTS:
            if (w, "core") in Pt and (w, "HPRFVA") in Pt:
                tests[f"{w}: core vs all"] = mcnemar(Pt[(w, "core")], Pt[(w, "HPRFVA")])
        for h in ("core", "HPRFVA"):
            if ("base", h) in Pt and ("soup14", h) in Pt:
                tests[f"{h}: base vs soup14"] = mcnemar(Pt[("base", h)], Pt[("soup14", h)])
        summary["mcnemar_test"] = tests

    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), newline="\n")
    print(json.dumps(summary, indent=1)[:6000])
    try:
        make_figures(splits, summary)
        make_tables(splits, summary)
    except Exception as exc:  # figures are optional for the numbers above
        print("figure/table generation failed:", exc)


# ----------------------------------------------------------------- figures
def make_figures(splits, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "figure.dpi": 200})
    colors = WCOLOR
    for split in splits:
        eff = summary[split]["main_effects"]
        comp = summary[split]["competence"]
        ws = [w for w in WEIGHTS if f"{w}:H" in eff]
        fig, ax = plt.subplots(figsize=(3.4, 2.2))
        xs = np.arange(len(ws))
        ends = {}
        for c in COMPONENTS:
            ys = np.array([eff[f"{w}:{c}"]["effect"] for w in ws])
            lo = np.array([eff[f"{w}:{c}"]["ci"][0] for w in ws])
            hi = np.array([eff[f"{w}:{c}"]["ci"][1] for w in ws])
            ax.fill_between(xs, lo, hi, color=CCOLOR[c], alpha=0.12, lw=0)
            ax.plot(xs, ys, "-o", color=CCOLOR[c], ms=2.5, lw=1.1)
            ends[c] = ys[-1]
        # end labels, spread vertically so that they do not overlap
        span = max(ends.values()) - min(min(ends.values()), 0) + 1e-9
        gap = 0.075 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        placed = []
        for c in sorted(COMPONENTS, key=lambda k: ends[k]):
            y = ends[c] if not placed else max(ends[c], placed[-1] + gap)
            placed.append(y)
            ax.annotate(CNAME[c], (xs[-1], ends[c]), xytext=(xs[-1] + 0.12, y),
                        textcoords="data", fontsize=6.0, va="center", color=CCOLOR[c])
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{WLABEL[w]}\n{comp[w]['core']:.0f}%" for w in ws], fontsize=6.5)
        ax.set_xlim(-0.2, len(ws) - 0.15)
        ax.set_xlabel("Policy (core-loop accuracy)", fontsize=7)
        ax.set_ylabel("Main effect (acc. points)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG / f"main_effects_{split}.pdf")
        fig.savefig(FIG / f"main_effects_{split}.png", dpi=300)
        plt.close(fig)

        ids, P, cost = splits[split]
        if all(full_factorial(P, w) for w in ("base", "soup14")):
            hs = sorted({h for (w, h) in P if w == "base"})
            fig, ax = plt.subplots(figsize=(3.4, 2.3))
            for w in [w for w in WEIGHTS if w != "base"]:
                if not full_factorial(P, w):
                    continue
                x = [100 * P[("base", h)].mean() for h in hs]
                y = [100 * (P[(w, h)].mean() - P[("base", h)].mean()) for h in hs]
                ax.scatter(x, y, s=7, color=colors[w], label=f"{WLABEL[w]} $-$ Base", alpha=0.85,
                           edgecolor="none")
            for h in ("core", "HPRFVA"):
                top = max(100 * (P[(w, h)].mean() - P[("base", h)].mean())
                          for w in WEIGHTS if w != "base" and (w, h) in P)
                ax.annotate("core" if h == "core" else "all", (100 * P[("base", h)].mean(), top),
                            fontsize=6, xytext=(0, 4), textcoords="offset points", ha="center")
            ax.set_xlabel("Base-model accuracy with harness $H$ (%)")
            ax.set_ylabel("Gain from the weights (points)")
            ax.legend(frameon=False, fontsize=6.3, ncol=1, loc="center", bbox_to_anchor=(0.64, 0.6))
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(FIG / f"weight_gain_{split}.pdf")
            fig.savefig(FIG / f"weight_gain_{split}.png", dpi=300)
            plt.close(fig)

            # cost-accuracy plane
            fig, ax = plt.subplots(figsize=(3.4, 2.2))
            for w in WEIGHTS:
                if not full_factorial(P, w):
                    continue
                xs = [cost[(w, h)][0] for h in hs]
                ys = [100 * P[(w, h)].mean() for h in hs]
                ax.scatter(xs, ys, s=8, color=colors[w], label=WLABEL[w], alpha=0.8, edgecolor="none")
            ax.set_xlabel("Mean charged tool calls per task")
            ax.set_ylabel("Accuracy (%)")
            ax.legend(frameon=False, fontsize=6.3, ncol=2)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(FIG / f"cost_{split}.pdf")
            fig.savefig(FIG / f"cost_{split}.png", dpi=300)
            plt.close(fig)


def fmt_ci(e):
    return f"{e['effect']:+.1f} [{e['ci'][0]:+.1f}, {e['ci'][1]:+.1f}]"


def make_tables(splits, summary):
    # Table: selected cells
    sel = ["core", "H", "P", "R", "F", "V", "A", "HPRFVA"]
    lines = []
    for split, (ids, P, cost) in splits.items():
        for h in sel:
            cells = []
            for w in WEIGHTS:
                v = P.get((w, h))
                cells.append(f"{100 * v.mean():.1f}" if v is not None else "--")
            lines.append((split, h, cells))
    with (TAB / "selected_cells.tex").open("w", encoding="utf-8", newline="\n") as fh:
        for split, h, cells in lines:
            label = "core" if h == "core" else ("all six" if h == "HPRFVA" else f"core + {CNAME[h]}")
            fh.write(f"{split} & {label} & " + " & ".join(cells) + r" \\" + "\n")
    with (TAB / "main_effects.tex").open("w", encoding="utf-8", newline="\n") as fh:
        for split in splits:
            eff = summary[split]["main_effects"]
            for c in COMPONENTS:
                cells = [fmt_ci(eff[f"{w}:{c}"]) if f"{w}:{c}" in eff else "--" for w in WEIGHTS]
                fh.write(f"{split} & {CNAME[c]} & " + " & ".join(cells) + r" \\" + "\n")


if __name__ == "__main__":
    main()
