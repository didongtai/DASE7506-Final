"""Draw the harness pipeline figure (report Fig. 1): python scripts/draw_pipeline.py"""
from __future__ import annotations

import os
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # reproducible PDF timestamps

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

FIG = Path(__file__).resolve().parent.parent / "report" / "figures"
COL = {"core": "#d9dde2", "H": "#f2b134", "P": "#7fb7be", "R": "#9c89b8", "F": "#ef6f6c",
       "V": "#68b684", "A": "#5b8def"}
# (component, text, cost)
STEPS = [
    ("core", "check(draft); schema()", "2 tool"),
    ("H", "repair_hint(); check(suggestion 1)", "+2 tool"),
    ("P", "execute(DISTINCT values of filtered string cols)", "+1 tool"),
    ("core", "LLM(task, schema, draft + its feedback); check", "1 LLM, 1 tool"),
    ("V", "LLM(same, without the draft); check", "+1 LLM, +1 tool"),
    ("F", "no match: LLM(+ attempt, feedback); check (≤2x)", "+2 LLM, +2 tool"),
    ("R", "no match: AST repairs of failing candidates; check", "remaining"),
    ("H", "no match: check(suggestion 2)", "+1 tool"),
    ("core", "select best candidate [+A audit, +V votes]; submit", "1 submit"),
]


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 6.3})
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    n = len(STEPS)
    h, gap = 0.82, 0.18
    for i, (c, text, cost) in enumerate(STEPS):
        y = (n - 1 - i) * (h + gap)
        tag = "core" if c == "core" else c
        ax.add_patch(FancyBboxPatch((0.0, y), 0.55, h, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=COL[c], ec="none"))
        ax.text(0.275, y + h / 2, tag, ha="center", va="center", fontsize=4.6 if c == "core" else 7,
                weight="bold", color="black" if c == "core" else "white")
        ax.add_patch(FancyBboxPatch((0.65, y), 7.0, h, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="white", ec=COL[c], lw=0.8))
        ax.text(0.78, y + h / 2, text, ha="left", va="center")
        ax.text(9.95, y + h / 2, cost, ha="right", va="center", fontsize=5.6, color="#444444",
                style="italic")
        if i < n - 1:
            ax.annotate("", xy=(0.275, y - gap + 0.02), xytext=(0.275, y),
                        arrowprops={"arrowstyle": "-|>", "lw": 0.5, "color": "#666666",
                                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4})
    ax.text(9.95, n * (h + gap) - 0.05, "cost", ha="right", va="bottom", fontsize=5.6,
            color="#444444")
    ax.text(0.65, n * (h + gap) - 0.05,
            "budget: 8 charged tool calls, ≤6 LLM completions, no repeated call",
            ha="left", va="bottom", fontsize=5.6, color="#444444")
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.1, n * (h + gap) + 0.45)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(FIG / "pipeline.pdf")
    fig.savefig(FIG / "pipeline.png", dpi=300)


if __name__ == "__main__":
    main()
