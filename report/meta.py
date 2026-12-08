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
        "Three findings stand out. (1) Harness and weights <i>substitute</i>: training adds 29.6 "
        "points under the bare core loop but only 11.2 under the full harness, and across the 64 "
        "harnesses the gain from training falls almost linearly with the base model's accuracy "
        "(r = &#8722;0.99). The shared-hint component is worth +22.4 points to the base model "
        "but +8.8 to the trained one. (2) Despite this, harness <i>rankings</i> are stable "
        "(Kendall &#964; = 0.88-0.94 across policies), and the harness selected on validation for "
        "the base model is also the best or within 1.3 points of the best for both trained "
        "policies on test. (3) Execution-feedback revision almost never helps a 0.6B model: in "
        "about 90% of triggered cases it re-emits a query it has already tried. A controlled "
        "follow-up shows that sampling does not fix this (87-94% of sampled revisions still repeat "
        "a tried query) and that plain re-sampling <i>without</i> the feedback works about as well "
        "or better, so the failed attempt in context acts as an anchor rather than as information."
    ),

    "intro_answers": (
        "In brief: harness components and weight training are strong <b>substitutes</b> "
        "(RQ2), most visibly for the component that injects an external model's suggestions "
        "(RQ1); yet the <b>ordering</b> of harnesses barely changes, so a harness searched with "
        "the weakest policy transfers to the stronger ones (RQ3), and validation-based selection "
        "is stable (RQ4). Components that ask the small model to reason about its own errors "
        "contribute almost nothing at any of the three competence levels, and a controlled "
        "follow-up traces this to the failed attempt anchoring the model, not to greedy decoding."
    ),

    "results_overview": [
        "Table II and the McNemar tests confirm that both knobs matter a great deal. Moving from the "
        "core loop to all six components gains 33.3 points for the base model on test (80 tasks "
        "fixed, 0 broken, p &lt; 10<super>-23</super>), 15.0 for SFT (37 vs 1) and 16.3 for Soup "
        "(41 vs 2). Swapping the base model for Soup gains 29.2 points under the core loop (72 vs 2) "
        "but only 12.1 under all six components (31 vs 2). The best harness reaches 74.2% (base), "
        "85.4% (SFT) and 85.8% (Soup) on test. An oracle that picks the best of all 64 harnesses per "
        "task would reach 78.8%, 86.3% and 87.1%, so selection inside one harness leaves little on "
        "the table. Note that the Soup's 3.3-point validation lead over SFT does not survive on "
        "test (+0.4 on average over the 64 harnesses), so SFT and Soup behave as two samples of "
        "the same competence level, and the main contrast is base versus trained.",
    ],

    "results_rq1": [
        "Fig. 2 and Table III give the main effects on test. <b>Hint</b> dominates for every policy "
        "but shrinks from +22.4 points for the base model to +8.8 (SFT) and +9.0 (Soup); the "
        "base-to-SFT interaction is &#8722;13.7 points [&#8722;18.2, &#8722;9.5], the largest in "
        "the study. The hints are fixed outputs of a larger untrained model, so this component "
        "imports competence from outside and is worth most where the policy has least. "
        "<b>Repair</b> (+5.4 &#8594; +3.3/+3.9; interaction &#8722;2.1 [&#8722;4.2, &#8722;0.0]) and "
        "<b>Vote</b> (+3.2 &#8594; +0.9/+1.1) follow the same pattern with smaller magnitude: "
        "deterministic fixes and a second, draft-free view catch errors that training also "
        "removes. <b>Probe</b> adds a stable 1.4-2.1 points regardless of policy, which fits its "
        "role as information no policy can know (the exact spelling of values in an unseen "
        "database). <b>Audit</b> is positive for the base model on validation (+1.8) but "
        "indistinguishable from zero on test for all policies, and <b>Feedback</b> is "
        "essentially zero everywhere (at most +0.5).",
        "Interactions <i>between</i> components matter as well. For the base model, Vote adds "
        "+7.1 points on validation when Hint is off but &#8722;1.7 on average when Hint is on (on "
        "test: +6.0 vs +0.3); e.g., HPR scores 72.5% and HPRV 69.2% on validation. Once a good "
        "external candidate exists, a second view from a weak model mostly adds confident, wrong "
        "votes. Such conditional effects, and sign flips, are exactly what a one-at-a-time "
        "ablation would miss.",
    ],

    "results_rq1_attr": [
        "<b>Exact attribution.</b> The Shapley values on test differ from the main effects by at "
        "most 0.2 points, so effects of order three and higher are small. They split the gain "
        "from the core loop to the full harness exactly: for the base model 33.3 points = Hint 22.3 "
        "+ Repair 5.4 + Vote 3.0 + Probe 2.1 + Audit 0.6 + Feedback 0.0; for SFT 15.0 = 8.8 + 3.3 + "
        "0.8 + 1.8 + 0.1 + 0.2; for Soup 16.3 = 9.1 + 4.0 + 1.2 + 1.5 + 0.0 + 0.6. Hint therefore "
        "carries 67% of the harness gain for the base model and 56-58% for the trained ones.",
        "Fig. 3 shows that the pairwise interactions that matter are all <i>negative</i>: Hint "
        "&#215; Vote for the base model (&#8722;5.7 [&#8722;8.5, &#8722;3.1]), Repair &#215; Vote "
        "for the base model (&#8722;2.1 [&#8722;3.8, &#8722;0.6]) and Hint &#215; Repair for Soup "
        "(&#8722;3.1 [&#8722;5.6, &#8722;0.8]). The next largest are also Hint &#215; Repair "
        "(&#8722;1.9 base, &#8722;1.7 SFT), and every other pair lies within &#177;1.5 points. "
        "Components that propose candidates (Hint, Repair, Vote) overlap: each fixes some of the "
        "same tasks, so together they are worth less than the sum of their parts. The same "
        "substitution therefore appears twice, between components and between harness and weights, "
        "and the interactions shrink for the trained policies because there are fewer failures "
        "left for components to compete over.",
    ],

    "results_rq2": [
        "Fig. 4 plots, for every harness, the base model's accuracy against the gain obtained by "
        "replacing it with a trained adapter. The relation is almost perfectly linear and negative "
        "(Pearson r = &#8722;0.99 for SFT and &#8722;0.98 for Soup on test; &#8722;0.92 and "
        "&#8722;0.97 on validation). The points form two clusters, which correspond to harnesses "
        "without and with Hint. Within each cluster the slope is still negative. Training is worth "
        "29-30 points with the bare core loop and 10-12 points with the strongest harnesses. Put "
        "differently, roughly 60% of what LoRA training buys for this agent can be bought instead "
        "by harness components that never touch the weights, and vice versa. A two-player Shapley "
        "split makes this precise. Going from the base model with the core loop to SFT with all six "
        "components gains 44.6 points on test, of which the weights contribute 20.4 and the harness "
        "24.2. Their interaction is &#8722;18.3: training alone gains 29.6 and the harness alone "
        "33.3, but 18.3 points of each are the <i>same</i> points (for Soup: 45.4 = 20.6 + 24.8, "
        "interaction &#8722;17.1). Neither knob "
        "saturates the task: even the best cell fails on 34 of 240 test tasks.",
    ],

    "results_rq3": [
        "Table IV shows harness search and transfer. Exhaustive search on validation selects "
        "HPRA for the base model and for Soup and HPRFA for SFT. Because the ranking of the 64 "
        "harnesses is highly correlated across policies (Kendall &#964; = 0.92 base~SFT, "
        "0.88 base~Soup, 0.94 SFT~Soup on test), the harness found with the <i>weakest</i> policy "
        "transfers without loss: HPRA reaches 85.4% with SFT, equal to SFT's own best test cell, "
        "and 84.6% with Soup, 1.3 points (3 tasks) below Soup's best test cell. The greedy search with "
        "the held-in/held-out acceptance rule recovers HPRA for base and Soup but stops early at HRF "
        "for SFT (82.1% on test, 3.3 points worse): adding Probe left the held-in half unchanged "
        "and gained two held-out tasks, but the rule demands a strict held-in gain. With only 60 "
        "tasks per half, a conservative acceptance rule rejects useful edits as easily as harmful "
        "ones.",
        "So at this scale, “harness updating” and “harness benefit” disagree "
        "about <i>magnitude</i> (how much a component helps) but agree about <i>direction</i> "
        "(which components help). This differs from reports on frontier models, where the best "
        "edits were model-specific [4], [8]. One explanation is that our three policies share one "
        "base model and one prompt format, so they fail in similar ways and differ mainly in how "
        "often they fail.",
    ],

    "results_rq4": [
        "Validation-based selection is reliable here. The rank correlation between validation and "
        "test accuracy over the 64 harnesses is &#964; = 0.90 (base), 0.87 (SFT) and 0.83 (Soup), "
        "and the validation winner is within 1.3 points of the test winner for every policy. Cost "
        "separates harnesses with equal accuracy (Fig. 5). Full harnesses use 5.3-5.6 charged calls "
        "and 2.1-2.2 model completions per task, while HPRA uses one completion and 4.7-5.1 calls "
        "for the same or higher accuracy. Vote and Feedback double the number of model calls for "
        "at most one point of accuracy. Because completions are cached, all 192 test cells replay "
        "in about ten minutes on a laptop CPU; generating them took about 1 s per completion on a laptop "
        "GPU.",
    ],

    "results_failures": [
        "<b>Why feedback fails.</b> Feedback revision triggered on 122 test tasks for the base "
        "model and 62 for each trained policy (whenever no candidate matched the public example). "
        "In 110, 55 and 56 of these cases the revision reproduced a query that had already been "
        "checked, so no new evidence was gathered; the net gain over the core loop was 0, 1 and 3 "
        "tasks. With greedy decoding, a 0.6B model that sees its own failed query and a compact "
        "error message tends to copy the query: the context does not move its argmax. This "
        "matches the course's observation that self-refinement helps strong models far more than "
        "weak ones. Two explanations remain: greedy decoding (the model would say something new "
        "if allowed to) or the context itself (the failed attempt anchors the model). Sec. IV-G "
        "separates them.",
        "<b>What remains.</b> With Soup and HPRA, 19 of the 37 failed test tasks submit a query "
        "that <i>passes</i> the public check on one database but fails on the other two, and 18 "
        "never find a query that matches the public example. The first group grows as harnesses "
        "get stronger (21 false passes for base/core, 32 for base/HPRA), because more candidates "
        "are selected only because they match one example. Typical cases are empty or single-row "
        "examples that cannot distinguish GROUP BY keys, ORDER BY columns or a missing DISTINCT. "
        "Our Audit component was meant to catch these but does not move test accuracy. Catching "
        "them is the clearest target for future harness or weight work.",
    ],

    "results_followup": [
        "We re-ran the 32 Feedback cells of every policy and split (384 cells, about 4,200 new "
        "completions) with two replacements for the greedy revision step, keeping its trigger, "
        "its two revisions and the 6-completion budget. <b>Fs</b> samples the revision prompt "
        "(attempt + execution feedback) at temperature 0.8, top-p 0.95, and redraws whenever a "
        "sample repeats a query that is already a candidate. <b>Rs</b> is a control that does the "
        "same with the <i>core</i> prompt, i.e., without the failed attempt and its feedback. Seeds "
        "are derived from the prompt and the draw index, and every sample is cached, so these "
        "cells also replay exactly. Fs isolates decoding; Rs &#8722; Fs measures what the feedback "
        "itself contributes once diversity is equal.",
        "Table V gives the answer. Sampling makes Feedback slightly positive (+0.6 to +0.8 "
        "points, at 0.75-1.4 extra completions per task). Re-sampling without feedback is never "
        "significantly worse (base on test: &#8722;0.2 [&#8722;1.1, +0.7]) and is clearly "
        "better for Soup on test (+2.6 vs +0.8; Rs &#8722; Fs = +1.7 [+0.4, +3.2]) and for SFT "
        "on validation (+1.6 [+0.2, +3.1]). "
        "Counting the draws in the core+F harness on test explains why. With the attempt and "
        "its feedback in context, 87% (base), 94% (SFT) and 89% (Soup) of sampled revisions "
        "reproduce a query that was already tried, almost the same rate as greedy revision "
        "(89-91%). Without them, the rate drops to 83%, 69% and 71%, and Rs produces up to four "
        "times as many new candidates (93/73/69 vs 73/17/30) and twice as many that match the "
        "public example for Soup (18 vs 9). The anchoring is strongest for the trained policies, "
        "plausibly because fine-tuning sharpened their output distribution.",
        "So for a 0.6B model, execution feedback acts as an <i>anchor</i>, not as information: "
        "seeing its own failed query makes the model more likely to copy it, even when sampling "
        "is on. A cheap harness change (re-sample instead of revise) recovers what little the slot "
        "can offer. It does not change the overall picture, though: the best harnesses gain at "
        "most two tasks (Soup HPRA + Rs: 85.4% vs 84.6%), so the conclusions of RQ1-RQ4 stand.",
    ],

    "discussion": [
        "<b>Implications.</b> For a small agent, harness work and weight work are largely "
        "interchangeable ways to buy the same accuracy. Harness work is cheaper to iterate, "
        "readable and reversible, and it transfers across policies with almost no loss, so "
        "searching the harness first with a cheap policy and training afterwards is a sound order. "
        "Training is most valuable where the harness is weakest; once a strong external source "
        "(the hints) is in the loop, the trained adapter adds about 11 points instead of 30. "
        "Components that rely on the model reasoning about its own failures (Feedback, partly Vote) "
        "do not pay off at this scale, and Sec. IV-G shows that a different decoding regime is "
        "not enough: the failed attempt itself anchors the model. For small agents, diversity "
        "should be bought by re-sampling fresh views, and feedback should be used by the "
        "harness (to filter and rank candidates) rather than shown to the model.",
        "<b>Limitations.</b> (i) One task family, one base model and three policies; SFT and Soup "
        "turned out to be one competence level on test, so the weights axis has effectively two "
        "levels. (ii) 120 validation and 240 test tasks give intervals of several points; effects "
        "below about 2 points are not resolved, and we report intervals rather than claim them. "
        "(iii) The six components were written by hand in one fixed order and share one budget, "
        "so some effects (e.g., Repair) partly reflect which component gets the remaining calls. "
        "(iv) The adapters were trained with a different, more elaborate harness (from my "
        "Mini-project 3) and are reused unchanged; co-training weights inside each harness, as "
        "in co-evolution methods [6], [7], might change the substitution pattern. (v) The main "
        "grid uses greedy decoding, which makes every cell deterministic but hides sampling "
        "variance; we studied sampling only for the Feedback slot, at one temperature.",
    ],

    "conclusion": (
        "Running all 64 combinations of six harness components with three policies shows that the "
        "two knobs of an LLM agent are strong substitutes in magnitude but agree on which harness "
        "is best. For a 0.6B SQL-repair agent, LoRA training is worth about 30 points without "
        "scaffolding and about 11 points with it, the external-hint component loses more than half "
        "its value once the model is trained, and a harness chosen with the untrained model "
        "transfers to the trained ones. Self-revision from feedback, a staple of larger agents, "
        "contributes nothing at this scale; sampling does not rescue it, because the failed "
        "attempt in context anchors the model, and plain re-sampling does better. The full grid, every completion and an exact CPU "
        "replay are released to support further analysis."
    ),

    "ai_disclosure": (
        "Claude Code (Anthropic) helped write the modular harness, the experiment and analysis "
        "scripts and drafts of this report. I designed the study, checked the code paths and the "
        "statistics against the raw per-task outcomes, and edited the text. The LoRA adapters "
        "come from my own Mini-project 3 and were trained only on the training split."
    ),
}
