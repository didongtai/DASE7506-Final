"""Build the paper PDF from results/analysis/summary.json and the figures.

    python report/build_report.py   (needs reportlab; figures from scripts/analyze.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "report"))
from pdfkit import COL_W, PAGE_W, MARGIN_X, Paper  # noqa: E402

S = json.loads((ROOT / "results" / "analysis" / "summary.json").read_text())
CELLS = json.loads((ROOT / "results" / "analysis" / "all_cells.json").read_text())
_FV = ROOT / "results" / "analysis" / "feedback_variants.json"
FV = json.loads(_FV.read_text()) if _FV.exists() else None
from meta import CFG  # noqa: E402
FIG = ROOT / "report" / "figures"
OUTPDF = ROOT / "report" / CFG["pdf_name"]

W = ("base", "sft_v9", "soup14")
WL = {"base": "Base", "sft_v9": "SFT", "soup14": "Soup"}
CN = {"H": "Hint", "P": "Probe", "R": "Repair", "F": "Feedback", "V": "Vote", "A": "Audit"}
COMP = ("H", "P", "R", "F", "V", "A")


def acc(split, w, h):
    for r in CELLS:
        if r["split"] == split and r["weights"] == w and r["harness"] == h:
            return r["accuracy"]
    return float("nan")


def cell(split, w, h, key):
    for r in CELLS:
        if r["split"] == split and r["weights"] == w and r["harness"] == h:
            return r[key]
    return float("nan")


def hl(h):
    return "core" if h == "core" else "+".join(h)


def eff(split, w, c):
    return S[split]["main_effects"][f"{w}:{c}"]


def f1(x):
    return f"{x:.1f}"


def sgn(x):
    return f"{x:+.1f}"


def ci(e):
    return f"{sgn(e['effect'])} [{sgn(e['ci'][0])}, {sgn(e['ci'][1])}]"


if __name__ == "__main__":
    import content  # noqa: E402  (report/content.py holds the prose)
    paper = Paper(str(OUTPDF))
    content.write(paper, globals())
    paper.build()
    print("wrote", OUTPDF)
