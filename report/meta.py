"""Author details and result-dependent prose. Every number below is produced by
scripts/analyze.py (results/analysis/summary.json, all_cells.csv) or by
scripts/extra_stats.py (results/analysis/extra_stats.json); see README."""

STUDENT_ID = "3036709171"
FULL_NAME = "Di Dongtai"
REPO_URL = "https://github.com/didongtai/DASE7506-Final"

CFG = {
    "pdf_name": f"DASE7506_{STUDENT_ID}_{FULL_NAME}.pdf",
    "repo_url": REPO_URL,
    "author_line": f"{FULL_NAME} (Student ID {STUDENT_ID})",
    "affil_line": "DASE7506 Advanced Machine Learning Methods, The University of Hong Kong",

    "abstract_findings": (
        "Three findings stand out. (1) Harness and weights <i>substitute</i>, and the "
        "substitution is graded. Along a path that scales the LoRA update by 0, 1/4, 1/2 and 1, "
        "the full harness adds 33.3, 21.7, 17.9 and 15.0 points and the shared-hint component "
        "+22.4, +14.1, +10.9 and +8.8; across the 64 harnesses the gain from the weights falls "
        "almost linearly with the base model's accuracy (r &#8804; &#8722;0.98 for every trained "
        "policy). (2) Despite this, harness <i>rankings</i> are stable (Kendall &#964; = 0.80-0.94 "
        "across the five policies), and the harness selected on validation with either "
        "interpolated policy is within 0.4 points of the best test cell of every policy. "
        "(3) Execution-feedback revision almost never helps a 0.6B model: in 85-90% of triggered "
        "cases it re-emits a query it has already tried. A controlled "
        "follow-up shows that sampling does not fix this (87-94% of sampled revisions still "
        "repeat a tried query) and that plain re-sampling <i>without</i> the feedback works about "
        "as well or better, so the failed attempt in context acts as an anchor rather than as "
        "information."
    ),

    "intro_answers": (
        "In brief: harness components and weight training are strong <b>substitutes</b>, and "
        "the substitution grows smoothly with the size of the weight update (RQ2), most visibly "
        "for the component that injects an external model's suggestions (RQ1); yet the "
        "<b>ordering</b> of harnesses barely changes, so a harness searched with one policy "
        "transfers to the others at a cost of at most 2.1 points (RQ3), and validation-based "
        "selection is stable (RQ4). Components that ask the small model to reason about its own "
        "errors contribute almost nothing for any of the five policies, and a controlled "
        "follow-up traces this to the failed attempt anchoring the model, not to greedy decoding."
    ),

    "results_overview": [
        "Table II and the McNemar tests confirm that both knobs matter a great deal. Moving from the "
        "core loop to all six components gains 33.3 points for Base on test (80 tasks fixed, 0 "
        "broken, p &lt; 10<super>-23</super>), 21.7 for SFT/4 (54 vs 2), 17.9 for SFT/2 (45 vs 2), "
        "15.0 for SFT (37 vs 1) and 16.3 for Soup (41 vs 2). Swapping Base for Soup gains 29.2 "
        "points under the core loop (72 vs 2) but only 12.1 under all six components (31 vs 2). "
        "The best harness reaches 74.2, 77.9, 82.5, 85.4 and 85.8% on test; an oracle that picks "
        "the best of the 64 harnesses per task would reach 78.8, 80.8, 84.2, 86.3 and 87.1%, so "
        "selection inside one harness leaves little on the table. The interpolated policies fall "
        "between Base and SFT as intended, and the path is concave: with the core loop, a quarter "
        "of the update buys 53% of SFT's gain and half of it 82%. Soup's 3.3-point validation "
        "lead over SFT (averaged over the 64 harnesses) shrinks to +0.4 on test, so SFT and Soup "
        "behave as two samples of the same competence level and the weights axis has four "
        "distinct levels.",
    ],

    "results_rq1": [
        "Fig. 2 and Table III give the main effects on test. <b>Hint</b> dominates for every policy "
        "but shrinks steadily along the interpolation path: +22.4 (Base), +14.1 (SFT/4), +10.9 "
        "(SFT/2), +8.8 (SFT) and +9.0 (Soup). The Base-to-SFT interaction is &#8722;13.7 points "
        "[&#8722;18.2, &#8722;9.5], the largest in the study, and a quarter of the update already "
        "accounts for &#8722;8.4 [&#8722;11.7, &#8722;5.1]. The hints are fixed outputs of a larger "
        "untrained model, so this component imports competence from outside and is worth most "
        "where the policy has least. <b>Repair</b> drops from +5.4 to +3.2 with a quarter of the "
        "update (&#8722;2.2 [&#8722;3.6, &#8722;1.0]) and then stays at +2.3 to +3.9. <b>Vote</b> "
        "behaves differently: it holds at +2.6 to +3.3 up to SFT/2 and falls to +0.9/+1.1 only for "
        "the fully trained policies, so a second, draft-free view stops paying off only once the "
        "model's first view is good. <b>Probe</b> adds 0.9-2.1 points with overlapping intervals "
        "for all policies, which fits its role as information no policy can know (the exact "
        "spelling of values in an unseen database). <b>Audit</b> is positive for Base on "
        "validation (+1.8) but indistinguishable from zero on test for all policies, and "
        "<b>Feedback</b> is essentially zero everywhere (at most +0.5).",
        "Interactions <i>between</i> components matter as well. For Base, Vote adds +7.1 points on "
        "validation when Hint is off but &#8722;1.7 on average when Hint is on (on test: +6.0 vs "
        "+0.3); e.g., HPR scores 72.5% and HPRV 69.2% on validation. Once a good external "
        "candidate exists, a second view from a weak model mostly adds confident, wrong votes. "
        "On test the gap narrows as the weights improve (+4.3 vs +0.9 for SFT/4, +4.1 vs +2.5 for "
        "SFT/2, +1.7 vs +0.2 for SFT). Such conditional effects, and sign flips, are exactly what "
        "a one-at-a-time ablation would miss.",
    ],

    "results_rq1_attr": [
        "<b>Exact attribution.</b> The Shapley values on test differ from the main effects by at "
        "most 0.2 points, so effects of order three and higher are small. They split the gain "
        "from the core loop to the full harness exactly (values rounded): for Base 33.3 = Hint "
        "22.3 + Repair 5.4 + Vote 3.0 + Probe 2.1 + Audit 0.6 + Feedback 0.0; for SFT/4 21.7 = "
        "14.1 + 3.2 + 2.6 + 0.9 + 0.2 + 0.5; for SFT/2 17.9 = 10.9 + 2.3 + 3.2 + 0.8 + 0.6 + 0.1; "
        "for SFT 15.0 = 8.8 + 3.3 + 0.8 + 1.8 + 0.1 + 0.2; for Soup 16.3 = 9.1 + 4.0 + 1.2 + 1.5 + "
        "0.0 + 0.6. Hint's share of the harness gain falls from 67% (Base) to 65%, 61%, 58% and "
        "56%.",
        "Fig. 3 shows that the large pairwise interactions are all <i>negative</i>. The largest, "
        "Hint &#215; Vote, shrinks steadily with the weights: &#8722;5.7 [&#8722;8.5, &#8722;3.1] "
        "for Base, &#8722;3.3 [&#8722;5.5, &#8722;1.4] for SFT/4, &#8722;1.6 [&#8722;3.1, "
        "&#8722;0.4] for SFT/2 and &#8722;1.5 [&#8722;2.9, &#8722;0.3] for SFT. Repair &#215; Vote "
        "is &#8722;2.1 [&#8722;3.8, &#8722;0.6] for Base and &#8722;1.4 [&#8722;2.7, &#8722;0.2] "
        "for SFT/4, and Hint &#215; Repair is &#8722;3.1 [&#8722;5.6, &#8722;0.8] for Soup. The "
        "only positive pair whose interval excludes zero is Probe &#215; Repair for SFT (+1.4 "
        "[+0.1, +2.9]), and every other pair lies within &#177;1.9 points. Components that propose "
        "candidates (Hint, Repair, Vote) overlap: each fixes some of the same tasks, so together "
        "they are worth less than the sum of their parts. The same substitution therefore appears "
        "twice, between components and between harness and weights, and the interactions shrink "
        "as the weights improve because there are fewer failures left to compete over.",
    ],

    "results_rq2": [
        "Fig. 4 plots, for every harness, Base's accuracy against the gain obtained by replacing "
        "it with each trained policy. The relation is almost perfectly linear and negative for all "
        "four (Pearson r = &#8722;0.99, &#8722;0.99, &#8722;0.99 and &#8722;0.98 for SFT/4, SFT/2, "
        "SFT and Soup on test; &#8722;0.65, &#8722;0.93, &#8722;0.92 and &#8722;0.97 on "
        "validation, where SFT/4's gains span only 2-12 points). The points form two clusters, "
        "harnesses without and with Hint, and the lines are ordered by the size of the update: "
        "the weights are worth 15.8, 24.2, 29.6 and 29.2 points with the bare core loop and 4.2, "
        "8.7, 11.2 and 12.1 with all six components. The full harness thus absorbs 74%, 64%, 62% "
        "and 59% of what each weight update buys, the most for the smallest update. A two-player "
        "Shapley split makes this precise. Going from Base with the core loop to SFT with all six "
        "components gains 44.6 points on test, of which the weights contribute 20.4 and the "
        "harness 24.2. Their interaction is &#8722;18.3: training alone gains 29.6 and the harness "
        "alone 33.3, but 18.3 points of each are the <i>same</i> points (SFT/4: 37.5 = 10.0 + "
        "27.5, interaction &#8722;11.7; SFT/2: 42.1 = 16.5 + 25.6, &#8722;15.4; Soup: 45.4 = 20.6 + "
        "24.8, &#8722;17.1). As the update grows, the weights' share rises from 27% to 46% and "
        "the overlap grows with it. Neither knob saturates the task: even the best cell fails on "
        "34 of 240 test tasks.",
    ],

    "results_rq3": [
        "Table IV shows harness search and transfer. Exhaustive search on validation selects HPRA "
        "for Base and Soup, HPRVA for both interpolated policies and HPRFA for SFT. The winners "
        "differ only in Vote and Feedback, and the ranking of the 64 harnesses is highly "
        "correlated across policies (Kendall &#964; = 0.80-0.94 on test for all ten pairs), so "
        "transfer costs little. HPRA, found with the <i>weakest</i> policy, is also the best test "
        "cell for SFT/4 and SFT and 1.3 points below the best for Soup; its largest loss is 2.1 "
        "points (5 tasks) for SFT/2, which still profits from Vote. HPRVA, found with either "
        "interpolated policy, is within 0.4 points (one task) of the best test cell for every "
        "policy. The greedy search with the held-in/held-out acceptance rule recovers the "
        "exhaustive winner for Base, SFT/4 and Soup but stops early for SFT/2 (HPR, 79.2% on "
        "test) and SFT (HRF, 82.1%), 3.3 points below their best: the next useful component left "
        "the held-in half unchanged or lowered it by one task while gaining on the held-out half, "
        "and the rule demands a strict held-in gain. With only 60 tasks per half, a conservative "
        "acceptance rule rejects useful edits as easily as harmful ones.",
        "So at this scale, &#8220;harness updating&#8221; and &#8220;harness benefit&#8221; "
        "disagree about <i>magnitude</i> (how much a component helps) but agree about "
        "<i>direction</i> (which components help). This differs from reports on frontier models, "
        "where the best edits were model-specific [4], [8]. One explanation is that our five "
        "policies share one base model and one prompt format (three of them even one LoRA "
        "direction), so they fail in similar ways and differ mainly in how often they fail.",
    ],

    "results_rq4": [
        "Validation-based selection is reliable here. The rank correlation between validation and "
        "test accuracy over the 64 harnesses is &#964; = 0.90 (Base), 0.84 (SFT/4), 0.87 (SFT/2), "
        "0.87 (SFT) and 0.83 (Soup); the validation winner is also the test winner for four "
        "policies and 1.3 points below it for Soup. Cost separates harnesses with equal accuracy "
        "(Fig. 5). Full harnesses use 5.3-5.6 charged calls and 2.1-2.2 model completions per "
        "task, while HPRA uses one completion and 4.7-5.1 calls for the same or higher accuracy. "
        "Vote and Feedback double the number of model calls for at most 3.3 points of accuracy, "
        "and for at most one point once the policy is fully trained. Because completions are "
        "cached, all 320 test cells replay in about 15 minutes on a laptop CPU; generating them "
        "took about 1 s per completion on a laptop GPU.",
    ],

    "results_failures": [
        "<b>Why feedback fails.</b> Feedback revision triggered on 122, 84, 59, 62 and 62 test "
        "tasks for Base, SFT/4, SFT/2, SFT and Soup (whenever no candidate matched the public "
        "example). In 110, 71, 53, 55 and 56 of these cases the revision reproduced a query that "
        "had already been checked, so no new evidence was gathered; the net gain over the core "
        "loop was 0, 3, 1, 1 and 3 tasks. With greedy decoding, a 0.6B model that sees its own "
        "failed query and a compact error message tends to copy the query: the context does not "
        "move its argmax. This matches the course's observation that self-refinement helps "
        "strong models far more than weak ones [16]. Two explanations remain: greedy decoding "
        "(the model would say something new if allowed to) or the context itself (the failed "
        "attempt anchors the model). Sec. IV-G separates them.",
        "<b>What remains.</b> With Soup and HPRA, 19 of the 37 failed test tasks submit a query "
        "that <i>passes</i> the public check on one database but fails on the other two, and 18 "
        "never find a query that matches the public example. The first group grows as harnesses "
        "get stronger (21 false passes for Base with the core loop, 32 with HPRA), because more "
        "candidates are selected only because they match one example, and it shrinks only with "
        "the full update (32, 30, 28, 17 and 19 with HPRA from Base to Soup). Typical cases are "
        "empty or single-row examples that cannot distinguish GROUP BY keys, ORDER BY columns or "
        "a missing DISTINCT. Our Audit component was meant to catch these but does not move test "
        "accuracy. Catching them is the clearest target for future harness or weight work.",
    ],

    "results_followup": [
        "We re-ran the 32 Feedback cells of every policy and split (640 cells, about 6,800 new "
        "completions) with two replacements for the greedy revision step, keeping its trigger, "
        "its two revisions and the 6-completion budget. <b>Fs</b> samples the revision prompt "
        "(attempt + execution feedback) at temperature 0.8, top-p 0.95, and redraws whenever a "
        "sample repeats a query that is already a candidate. <b>Rs</b> is a control that does the "
        "same with the <i>core</i> prompt, i.e., without the failed attempt and its feedback. Seeds "
        "are derived from the prompt and the draw index, and every sample is cached, so these "
        "cells also replay exactly. Fs isolates decoding; Rs &#8722; Fs measures what the feedback "
        "itself contributes once diversity is equal.",
        "Table V gives the answer. Sampling makes Feedback slightly positive (+0.1 to +0.8 points "
        "on test, at 0.7-1.4 extra completions per task). Re-sampling without feedback is never "
        "significantly worse (lowest: Base on test, &#8722;0.2 [&#8722;1.1, +0.7]) and is clearly "
        "better for Soup on test (+2.6 vs +0.8; Rs &#8722; Fs = +1.7 [+0.4, +3.2]), for SFT/2 on "
        "test (+1.1 [+0.1, +2.2]) and on validation for SFT/2 (+0.9 [+0.1, +2.0]) and SFT (+1.6 "
        "[+0.2, +3.1]). Counting the draws in the core+F harness on test explains why. With the "
        "attempt and its feedback in context, 87% (Base) to 94% (SFT) of sampled revisions "
        "reproduce a query that was already tried, almost the same rate as greedy revision "
        "(86-91%). Without them, the rate drops to 83% for Base and 66-71% for the other "
        "policies; Rs produces up to four times as many new candidates (71 vs 21 for SFT/2, 73 vs "
        "17 for SFT) and, for every trained policy, more that match the public example (13, 14, "
        "10 and 18 vs 7, 2, 7 and 9). The gap between the two repeat rates widens as the weights "
        "get stronger (4, 17, 27, 25 and 18 points from Base to Soup), so the anchoring is "
        "strongest for the trained policies, plausibly because fine-tuning sharpened their "
        "output distribution.",
        "So for a 0.6B model, execution feedback acts as an <i>anchor</i>, not as information: "
        "seeing its own failed query makes the model more likely to copy it, even when sampling "
        "is on. A cheap harness change (re-sample instead of revise) recovers what little the slot "
        "can offer. It does not change the overall picture, though: the best harnesses gain at "
        "most two tasks (Soup HPRA + Rs: 85.4% vs 84.6%), so the conclusions of RQ1-RQ4 stand.",
    ],

    "discussion": [
        "<b>Implications.</b> For a small agent, harness work and weight work are largely "
        "interchangeable ways to buy the same accuracy. Harness work is cheaper to iterate, "
        "readable and reversible, and it transfers across policies with little loss, so "
        "searching the harness first with a cheap policy and training afterwards is a sound order. "
        "Training is most valuable where the harness is weakest; once a strong external source "
        "(the hints) is in the loop, the trained adapter adds about 11 points instead of 30, and a "
        "quarter of the update, which buys half of the core-loop gain, buys only 4 points. "
        "Components that rely on the model reasoning about its own failures (Feedback, partly Vote) "
        "do not pay off at this scale, and Sec. IV-G shows that a different decoding regime is "
        "not enough: the failed attempt itself anchors the model. For small agents, diversity "
        "should be bought by re-sampling fresh views, and feedback should be used by the "
        "harness (to filter and rank candidates) rather than shown to the model.",
        "<b>Limitations.</b> (i) One task family and one base model. The two interpolated "
        "policies move along the SFT direction only, and SFT and Soup coincide on test, so the "
        "weights axis has four distinct levels along essentially one direction in weight space. "
        "(ii) 120 validation and 240 test tasks give intervals of several points; effects below "
        "about 2 points are not resolved, and we report intervals rather than claim them. "
        "(iii) The six components were written by hand in one fixed order and share one budget, "
        "so some effects (e.g., Repair) partly reflect which component gets the remaining calls. "
        "(iv) The adapters were trained with a different, more elaborate harness (from my "
        "Mini-project 3) and are reused unchanged; co-training weights inside each harness, as "
        "in co-evolution methods [6], [7], might change the substitution pattern. (v) The main "
        "grid uses greedy decoding, which makes every cell deterministic but hides sampling "
        "variance; we studied sampling only for the Feedback slot, at one temperature.",
    ],

    "conclusion": (
        "Running all 64 combinations of six harness components with five policies shows that the "
        "two knobs of an LLM agent are strong substitutes in magnitude but agree on which harness "
        "is best. For a 0.6B SQL-repair agent, LoRA training is worth about 30 points without "
        "scaffolding and about 11 points with it; along an interpolation of the update the "
        "substitution grows smoothly, and the external-hint component loses 37% of its value with "
        "a quarter of the update and 61% with all of it. A harness chosen with any one policy "
        "transfers to the others at a cost of at most 2.1 points. Self-revision from feedback, a "
        "staple of larger agents, contributes nothing at this scale; sampling does not rescue it, "
        "because the failed attempt in context anchors the model, and plain re-sampling does "
        "better. The full grid, every completion and an exact CPU replay are released to support "
        "further analysis."
    ),

    "ai_disclosure": (
        "Claude Code (Anthropic) helped write the modular harness, the experiment and analysis "
        "scripts and drafts of this report. I designed the study, checked the code paths and the "
        "statistics against the raw per-task outcomes, and edited the text. The LoRA adapters "
        "come from my own Mini-project 3 and were trained only on the training split."
    ),
}
