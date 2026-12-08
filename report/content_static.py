"""Result-independent prose of the paper (introduction, related work, setup)."""

INTRO = [
    "An LLM agent is a model inside a loop. Its score depends on two things that are usually "
    "improved by different people with different tools: the policy weights &#952; and the "
    "<i>harness</i> <i>H</i>, the code that decides what the model sees, which tools it may call and "
    "what checks its output [1], [2]. Writing this as <i>J</i>(&#952;, <i>H</i>) makes a question "
    "explicit that most agent papers leave implicit: are the two knobs <i>additive</i>, or does the "
    "value of a harness component depend on the weights it wraps? Recent work suggests the latter. "
    "Harnesses discovered for one model transfer unevenly to others and mid-tier models gain the most "
    "[3], [4], and production teams retune harnesses for every new model and remove scaffolds "
    "that stronger models no longer need [5]. Co-evolution methods therefore alternate harness edits "
    "and weight updates [6], [7]. These observations come from large models and expensive "
    "benchmarks, so they are usually reported for a handful of harness variants.",

    "This paper measures the coupling <i>exhaustively</i> in a setting small enough to do so. We take "
    "a 0.6B-parameter SQL-repair agent that works through real tools under a strict budget, isolate "
    "six harness components (shared hints, database-value probing, deterministic AST repair, "
    "execution-feedback revision, multi-view voting and a structural audit) around a fixed core loop, "
    "and evaluate all 2<super>6</super> = 64 harnesses with each of five policies: the base model, "
    "a single-seed LoRA SFT adapter, two interpolations between them (a quarter and a half of the "
    "LoRA update) and a 14-checkpoint LoRA soup. Every one of the "
    "320 &#215; 360 = 115,200 episodes runs through the official tools and is graded on three "
    "database instances. The full factorial lets us estimate each component's average effect "
    "<i>per policy</i> with paired confidence intervals, rather than one ablation path. We ask:",
]

RQS = [
    "<b>RQ1 (component value).</b> How much does each component add, and does its effect change as "
    "the weights improve?",
    "<b>RQ2 (substitution).</b> Is the gain from training smaller under a strong harness, that is, do "
    "harness components and weight updates substitute for each other?",
    "<b>RQ3 (transfer).</b> Does a harness selected for one policy remain good for another?",
    "<b>RQ4 (reliability and cost).</b> Is harness selection on a 120-task validation split stable "
    "on the 240-task test split, and what does each component cost in tool calls and model calls?",
]

CONTRIB = (
    "Our contributions are (i) a modular, budget-compliant harness whose six components can be "
    "switched independently; (ii) a complete 5 &#215; 64 factorial on validation and test with "
    "per-task outcomes, costs and every model completion released; (iii) an analysis of main "
    "effects, exact Shapley attributions, policy &#215; component interactions, harness search with "
    "a held-out acceptance rule and cross-policy transfer; (iv) a controlled follow-up (640 more "
    "cells) showing <i>why</i> execution feedback fails for a small model; and (v) an exact replay "
    "mechanism that reproduces all numbers on a CPU in minutes."
)

RELATED = [
    "<b>Harness engineering and search.</b> Hand-tuned harness changes alone moved a fixed model "
    "from 52.8% to 66.5% on Terminal-Bench 2.0 [5]. Automatic methods treat the harness as the "
    "parameter of an optimization with frozen weights: prompts (OPRO, TextGrad, GEPA), workflows "
    "(ADAS, AFlow) and whole harness programs (Meta-Harness [1], AHE [3], Self-Harness [8]). "
    "Self-Harness promotes an edit only if held-in and held-out results do not drop; we use the same "
    "acceptance rule. Lin et al. [4] report that updating a harness is not the same as benefiting "
    "from it, and that benefit depends on the model. Our study isolates this dependence with a full "
    "factorial instead of a search trajectory.",
    "<b>Training inside the harness.</b> Agents are increasingly post-trained in the harness they "
    "ship with, and harness and policy are co-evolved [6], [7]. These works report that removing "
    "either loop hurts; we instead measure <i>how</i> the value of each harness part changes as the "
    "policy changes, with the policy trained once (LoRA [9]) and held fixed.",
    "<b>Inference-time scaling and self-correction.</b> Our components instantiate standard "
    "techniques: tool-grounded acting (ReAct [10]), self-consistency voting [11], revision from "
    "feedback (self-refine [12]) and verifier-based selection. Self-refinement is known to accept "
    "confident mistakes and to help some models more than others; we quantify this per policy. "
    "The benchmark derives from Spider [13].",
]

COMPONENT_ROWS = [
    ["Comp.", "Category (L10)", "What it does", "Max. calls"],
    ["core", "plumbing", "check draft; read schema; one model completion (draft + feedback in "
     "context); check it; select and submit", "3 tool / 1 LLM"],
    ["H Hint", "tool / guide", "call <font face='Courier'>repair_hint</font> (fixed outputs of an "
     "untrained 8B model); check the first suggestion, a second one if nothing matches", "+3 tool"],
    ["P Probe", "context", "one DISTINCT-value query for string literals; values enter the prompt "
     "and literal repair", "+1 tool"],
    ["R Repair", "tool", "AST repairs (column order, extra columns, DISTINCT, GROUP BY, HAVING, "
     "execution errors, FK join paths, literals) of failing candidates", "rest of budget"],
    ["F Feedback", "sensor &#8594; loop", "if the model's SQL fails the check, re-prompt with "
     "attempt + execution feedback (up to 2 revisions)", "+2 tool / +2 LLM"],
    ["V Vote", "inference scaling", "second, draft-free model view; semantic-signature voting "
     "across independent sources in selection", "+1 tool / +1 LLM"],
    ["A Audit", "sensor", "schema-grounded structural audit (bad joins, missing ORDER BY, "
     "hallucinated literals, ...) penalizes candidates in selection", "0"],
]

SETUP_TASK = (
    "Each task gives a natural-language question, the database schema (via a tool), a flawed SQLite "
    "draft and one public example result. The agent may call <i>schema</i>, <i>execute</i>, "
    "<i>check</i> (execute and compare with the public example), <i>retrieve</i> and "
    "<i>repair_hint</i>, at most 8 charged calls per task with no repeated identical call, and "
    "then submits one query. A task counts as correct only if the submission returns the expected "
    "result on <b>all three</b> grading databases, so passing the public check is necessary but not "
    "sufficient: many failures pass the public check on one instance and fail on the others. "
    "Splits use disjoint schemas: 480 train, 120 validation and 240 test tasks. We use the unchanged "
    "official environment, trace replay and scorer, and allow at most 6 model completions per task."
)

SETUP_POLICIES = (
    "All policies share <font face='Courier'>Qwen/Qwen3-0.6B</font> [14] at a pinned revision, "
    "greedy decoding, thinking disabled and at most 256 new tokens. <b>Base</b> is the unchanged "
    "model. <b>SFT</b> adds a single-seed rank-32 LoRA adapter (20M parameters) trained for 3 epochs "
    "on repair views of the training split. <b>Soup</b> adds a rank-96 adapter (61M parameters) "
    "obtained by merging 14 LoRA checkpoints (7 runs &#215; 2 epochs, some trained on on-policy failure "
    "trajectories mined with schema-disjoint folds of the training split) through an exact QR-SVD "
    "projection. Both adapters were trained earlier, only on training tasks, in the prompt format the "
    "harness uses, and are held fixed here. To place policies <i>between</i> Base and SFT we "
    "scale the SFT update: <b>SFT/4</b> and <b>SFT/2</b> reuse its LoRA matrices with "
    "&#945; = 16 and 32 instead of 64, i.e. &#952; = &#952;<sub>0</sub> + &#955;&#916;<sub>SFT</sub> "
    "with &#955; = 1/4 and 1/2, a weight-space interpolation in the spirit of WiSE-FT [15]. "
    "The five policies form an ordered competence axis (40.4, 56.2, 64.6, 70.0 and 69.6% "
    "with the core loop on test) without any training inside this study."
)

SETUP_HARNESS = (
    "Table I lists the components and Fig. 1 shows the order in which they act. The core loop is always present, so every harness uses the model "
    "at least once. Components only add behaviour, in a fixed order (hint, probe, model, vote view, "
    "feedback revisions, repairs, second hint), and all of them draw on the same 8-call budget. "
    "Selection ranks candidates by agreement with the public example (exact match 100, partial credit "
    "for matching row count, column count and rows), plus the audit score if A is on and +4 per "
    "additional independent source agreeing on the AST signature if V is on. Ties prefer non-draft "
    "candidates and then model outputs. Each harness is named by its active components, e.g. "
    "<i>HPRA</i>; <i>core</i> has none and <i>HPRFVA</i> has all six."
)

SETUP_STATS = (
    "Because the design is a full factorial, the <b>main effect</b> of component <i>c</i> under "
    "policy &#952; is the accuracy difference with and without <i>c</i>, averaged over the 32 "
    "settings of the other five components. We compute it per task and report 95% bootstrap "
    "intervals over tasks (2,000 resamples, seed 7506), which keeps the pairing of the 64 cells. A "
    "policy &#215; component <b>interaction</b> is the difference of two main effects under the same "
    "resample. Because the factorial is complete we can also compute two exact attributions. The "
    "<b>Shapley value</b> of <i>c</i> weights the marginal contribution of <i>c</i> to each subset "
    "S of the other components by |S|!(5&#8722;|S|)!/6!; unlike the main effect (which weights all "
    "subsets equally), the six Shapley values add up exactly to the gain from the core loop to the "
    "full harness. The <b>pairwise interaction</b> of <i>c</i> and <i>d</i> is "
    "v(S+c+d) &#8722; v(S+c) &#8722; v(S+d) + v(S), averaged over the 16 settings S of the other "
    "four components. Both are linear in per-task outcomes and get the same bootstrap intervals. "
    "Paired comparisons of two cells use exact McNemar tests. Harness <b>search</b> is "
    "done on validation only: (a) exhaustive argmax over the 64 cells, ties broken toward fewer "
    "components; (b) greedy forward selection that accepts a component only if accuracy rises on a "
    "random half of validation (held-in) and does not fall on the other half (held-out), the "
    "Self-Harness rule [8]. Test is used once, for reporting."
)

REPRO = (
    "Every completion is stored in a content-addressed cache keyed by the weights identifier, the "
    "exact chat messages and the decoding parameters (sampled completions also store the seed). "
    "In <i>replay</i> mode the harness reads completions from this cache, so the whole grid (all "
    "640 cells, all official traces and scores) is rebuilt on a laptop CPU without the model in "
    "about 20 minutes, and a script checks that every cell, task outcome and tool trace equals the "
    "shipped grid. This check exposed, and we fixed, one dependence on Python's hash order (a "
    "set iteration in the foreign-key join repair); after the fix, replays under different hash "
    "seeds are identical. In <i>live</i> mode the completions are regenerated on a GPU. The "
    "repository gives the exact commands, package versions, adapter hashes and a download script "
    "for the adapters."
)

REFS = [
    "Y. Lee <i>et al.</i>, “Meta-Harness,” arXiv:2603.28052, 2026.",
    "B. Böckeler, “Harness engineering for coding agent users,” martinfowler.com, Apr. 2026.",
    "J. Lin <i>et al.</i>, “Agentic harness engineering,” arXiv:2604.25850, 2026.",
    "M. Lin <i>et al.</i>, “Harness updating is not harness benefit,” arXiv:2605.30621, 2026.",
    "V. Trivedy, “Improving Deep Agents with harness engineering,” LangChain blog, Feb. 2026; "
    "S. Heule and J. Katz, “Continually improving our agent harness,” Cursor blog, Apr. 2026.",
    "J. Chen <i>et al.</i>, “CoHARL: one policy, many harnesses,” arXiv:2610.36469, 2026.",
    "M. Chen <i>et al.</i>, “HarnessForge,” arXiv:2606.01779, 2026.",
    "H. Zhang <i>et al.</i>, “Self-Harness,” arXiv:2606.09498, 2026.",
    "E. J. Hu <i>et al.</i>, “LoRA: Low-rank adaptation of large language models,” in <i>Proc. ICLR</i>, 2022.",
    "S. Yao <i>et al.</i>, “ReAct: Synergizing reasoning and acting in language models,” in <i>Proc. ICLR</i>, 2023.",
    "X. Wang <i>et al.</i>, “Self-consistency improves chain of thought reasoning in language models,” in <i>Proc. ICLR</i>, 2023.",
    "A. Madaan <i>et al.</i>, “Self-Refine: Iterative refinement with self-feedback,” in <i>Proc. NeurIPS</i>, 2023.",
    "T. Yu <i>et al.</i>, “Spider: A large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL,” in <i>Proc. EMNLP</i>, 2018.",
    "Qwen Team, “Qwen3 technical report,” arXiv:2505.09388, 2025.",
    "M. Wortsman <i>et al.</i>, “Robust fine-tuning of zero-shot models,” in <i>Proc. CVPR</i>, 2022.",
    "S. Raschka, <i>Build a Reasoning Model (From Scratch)</i>. Manning, 2025.",
]
