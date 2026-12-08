"""Paper prose. Numbers are read from results/analysis via the helpers in build_report.py."""
from content_static import (COMPONENT_ROWS, CONTRIB, INTRO, REFS, RELATED, REPRO, RQS,
                            SETUP_HARNESS, SETUP_POLICIES, SETUP_STATS, SETUP_TASK)


def write(P, g):
    S, acc, cell, eff, ci, sgn, f1, hl = (g[k] for k in
                                          ("S", "acc", "cell", "eff", "ci", "sgn", "f1", "hl"))
    W, WL, CN, COMP, CFG = g["W"], g["WL"], g["CN"], g["COMP"], g["CFG"]
    COL_W, FIG = g["COL_W"], g["FIG"]
    T = "test"
    V = "validation"
    srch = S["search"]
    tr = S.get("transfer_test", {})
    gain_t = S[T]["weight_gain_by_harness"]
    gain_v = S[V]["weight_gain_by_harness"]
    kv = S[T]["kendall_across_weights"]
    kvt = S.get("kendall_val_test", {})
    best = {w: srch[w]["exhaustive"] for w in W}

    def a(split, w, h):
        return f1(acc(split, w, h))

    def ci2(e):  # two-line cell: effect, then [lo, hi] in small type
        return (f"{sgn(e['effect'])}<br/><font size='5.3'>[{sgn(e['ci'][0])}, "
                f"{sgn(e['ci'][1])}]</font>")
    hdr = [WL[w] for w in W]

    # ------------------------------------------------------------- title
    abstract = (
        "An LLM agent's success depends on its weights and on the harness around them, but the two "
        "are usually tuned separately. We measure their coupling exhaustively for a 0.6B-parameter "
        "SQL-repair agent that acts through real tools under an 8-call budget. Six harness "
        "components (hints, value probing, AST repair, feedback revision, multi-view voting, "
        "structural audit) are switched independently, giving 64 harnesses, each run with five "
        "policies: the base Qwen3-0.6B, a LoRA SFT adapter, two interpolations between them and "
        f"a 14-checkpoint LoRA soup (115,200 graded episodes). Test accuracy ranges from {f1(acc(T, 'base', 'core'))}% "
        f"(base, core loop) to {f1(max(r['accuracy'] for r in g['CELLS'] if r['split'] == T))}%. "
        + CFG["abstract_findings"] +
        " All completions are cached so every number replays exactly on a CPU. Code, data and "
        f"checkpoints: <font color='blue'>{CFG['repo_url']}</font>."
    )
    P.title_block("Two Knobs, One Agent: How Harness Components and LoRA Weights Interact "
                  "in a Small SQL-Repair Agent",
                  [CFG["author_line"], CFG["affil_line"]], abstract,
                  "LLM agents, harness engineering, LoRA, tool use, text-to-SQL, factorial design")

    # ------------------------------------------------------------- intro
    P.section("Introduction")
    for i, t in enumerate(INTRO):
        P.p(t)
    P.bullets(RQS)
    P.p(CFG["intro_answers"])
    P.p(CONTRIB)

    P.section("Related Work")
    for t in RELATED:
        P.p(t)

    # ------------------------------------------------------------- setup
    P.section("Experimental Setup")
    P.subsection("Task and protocol")
    P.p(SETUP_TASK)
    P.subsection("Policies (the weights knob)")
    P.p(SETUP_POLICIES)
    P.subsection("Harness components (the harness knob)")
    P.p(SETUP_HARNESS)
    P.figure(str(FIG / "pipeline.png"),
             "Order of actions in the harness. Grey steps form the core loop; coloured steps run "
             "only when their component is switched on. All steps share one budget.",
             height=COL_W * 0.652)
    P.table(COMPONENT_ROWS, "Harness components. All share one budget of 8 charged tool calls and "
            "6 model completions per task.",
            col_widths=[0.55 * 72, 0.62 * 72, 1.55 * 72, 0.68 * 72], font=6.9,
            align_left_cols=(0, 1, 2))
    P.subsection("Design, statistics and search")
    P.p(SETUP_STATS)

    # ------------------------------------------------------------- results
    P.section("Results")
    P.subsection("Overview")
    rows = [["Harness"] + hdr + ["calls"]]
    show = ["core", "H", "P", "R", "F", "V", "A", "HPRA", "HPRFVA"]
    for w in W:
        if best[w] not in show:
            show.append(best[w])
    for h in show:
        rows.append([hl(h)] + [a(T, w, h) for w in W]
                    + [f"{cell(T, 'soup14', h, 'tool_calls'):.1f}"])
    P.table(rows, "Test accuracy (%, n=240; one task = 0.42 points) of selected harnesses for the "
            "five policies, ordered by competence. <i>calls</i>: mean charged tool calls with "
            "Soup. Validation numbers for all 320 cells are in the repository.",
            col_widths=[1.0 * 72] + [0.4 * 72] * 5 + [0.38 * 72], font=7.0, rules=[1, 7])
    for t in CFG["results_overview"]:
        P.p(t)

    P.subsection("RQ1: component effects depend on the policy")
    P.figure(str(FIG / "main_effects_test.png"),
             "Main effect of each component on test accuracy (points; averaged over the 32 "
             "settings of the other components) for the five policies, ordered by their "
             "core-loop accuracy. Bands: 95% bootstrap intervals over tasks.",
             height=COL_W * 0.647)
    er = [["Component"] + hdr]
    for c in COMP:
        er.append([CN[c]] + [ci2(eff(T, w, c)) for w in W])
    P.table(er, "Test main effects in accuracy points, with 95% CI.",
            col_widths=[0.62 * 72] + [0.56 * 72] * 5, font=6.9)
    for t in CFG["results_rq1"]:
        P.p(t)
    P.figure(str(FIG / "interactions_test.png"),
             "Pairwise interactions between components on test (accuracy points, averaged over the "
             "16 settings of the other four components). Values of at least 1.5 points are printed. "
             "Red: the pair is worth less than the sum of its parts.",
             height=COL_W * 0.304)
    for t in CFG["results_rq1_attr"]:
        P.p(t)

    P.subsection("RQ2: harness and weights substitute")
    P.figure(str(FIG / "weight_gain_test.png"),
             "Each point is one of the 64 harnesses. x: accuracy of the base model with that "
             "harness; y: accuracy gained by swapping in each of the four other policies. Stronger "
             "harnesses leave less for the weights to add.", height=COL_W * 0.66)
    for t in CFG["results_rq2"]:
        P.p(t)

    P.subsection("RQ3: harness search and transfer")
    mat = [["Selected for ↓ / run with →"] + hdr]
    for src in W:
        h = srch[src]["exhaustive"]
        mat.append([f"{WL[src]}: {hl(h)}"] + [a(T, tgt, h) for tgt in W])
    for src in W:
        h = srch[src]["greedy"]
        mat.append([f"{WL[src]} (greedy): {hl(h)}"] + [a(T, tgt, h) for tgt in W])
    P.table(mat, "Test accuracy of the harness selected on validation for one policy (rows) when "
            "run with each policy (columns). Upper block: exhaustive search; lower block: greedy "
            "search with the held-in/held-out acceptance rule.",
            col_widths=[1.3 * 72] + [0.42 * 72] * 5, font=6.7, rules=[len(W)])
    for t in CFG["results_rq3"]:
        P.p(t)

    P.subsection("RQ4: selection reliability and cost")
    P.figure(str(FIG / "cost_test.png"),
             "Test accuracy versus mean charged tool calls for all 320 cells.",
             height=COL_W * 0.62)
    for t in CFG["results_rq4"]:
        P.p(t)

    P.subsection("Failure analysis")
    for t in CFG["results_failures"]:
        P.p(t)

    fv = g.get("FV")
    if fv:
        P.subsection("Follow-up: can sampling rescue Feedback?")
        P.p(CFG["results_followup"][0])
        rows = [[""] + hdr]
        names = {"greedy": "F (greedy)", "sample": "Fs (sampled + feedback)",
                 "resample": "Rs (sampled, no feedback)"}
        for v in ("greedy", "sample", "resample"):
            rows.append([names[v]] + [ci2(fv[T][w][v]) for w in W])
        for k, lab in (("sample-greedy", "Fs &#8722; F"), ("resample-sample", "Rs &#8722; Fs")):
            rows.append([lab] + [ci2({"effect": fv[T][w][k]["diff"], "ci": fv[T][w][k]["ci"]})
                                 for w in W])
        rows.append(["extra LLM calls per task (Fs / Rs)"] + [
            f"{fv[T][w]['sample']['extra_completions']:.2f}<br/>"
            f"{fv[T][w]['resample']['extra_completions']:.2f}" for w in W])
        P.table(rows, "Main effect of the Feedback slot on test (points [95% CI]) when it is filled "
                "by greedy revision, sampled revision with feedback, or sampled re-drawing without "
                "feedback, averaged over the 32 settings of the other components.",
                col_widths=[0.95 * 72] + [0.5 * 72] * 5, font=6.6, rules=[3])
        for t in CFG["results_followup"][1:]:
            P.p(t)

    # ---------------------------------------------------------- discussion
    P.section("Discussion and Limitations")
    for t in CFG["discussion"]:
        P.p(t)
    P.section("Conclusion")
    P.p(CFG["conclusion"])
    P.unnumbered("Reproducibility and AI Assistance")
    P.p(REPRO)
    P.p(CFG["ai_disclosure"])
    P.references(REFS)
