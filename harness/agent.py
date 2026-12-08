"""A modular SQL-repair harness H around a fixed policy theta (Qwen3-0.6B +/- LoRA).

The harness is a set of six switchable components, following the guides / sensors /
plumbing taxonomy of Lecture 10:

  H  hint      tool:     call the shared `repair_hint` tool and check its first suggestion
  P  probe     context:  execute one DB-value probe for string literals; show values to the
                         model and use them for literal repair
  R  repair    tool:     deterministic AST repairs (column order, extra columns, DISTINCT,
                         execution-error, FK join, literal) on candidates that fail the check
  F  feedback  sensor->loop: if the model's SQL fails the public check, ask it to revise with
                         the execution feedback in context (up to 2 revisions)
  V  vote      inference-time scaling: a second, draft-free view of the task and
                         semantic-signature consensus voting in final selection
  A  audit     sensor:   schema-grounded structural audit used to rank final candidates

Feedback variants (only used in the follow-up experiment, Sec. IV-G of the report):
  feedback="greedy"    the main grid: greedy revisions, stop when the model repeats itself
  feedback="sample"    Fs: the same revision prompt, sampled (T=0.8, top-p 0.95); a draw that
                       repeats an already-known candidate is redrawn within the completion budget
  feedback="resample"  Rs (control): like Fs but the prompt carries no attempt/feedback, so any
                       gain comes from extra diverse samples rather than from the feedback itself

The core loop is always present: check the draft, read the schema, ask the model once,
check its answer, then select and submit. Every component only adds behaviour on top.
The agent obeys the official protocol: 8 charged tool calls, no repeated identical calls,
at most 6 model completions per task.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
import sys
from pathlib import Path

try:
    from harness import sql_utils as su
except ImportError:  # loaded as a file by mp3_sql.predict
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from harness import sql_utils as su

COMPONENTS = ("H", "P", "R", "F", "V", "A")
MAX_COMPLETIONS = 6
MAX_SQL_BYTES = 16000
FEEDBACK_MODES = ("greedy", "sample", "resample")
SAMPLE_TEMPERATURE = 0.8
SAMPLE_TOP_P = 0.95


def harness_name(cfg):
    on = "".join(c for c in COMPONENTS if cfg.get(c))
    return on or "core"


def parse_harness(name):
    name = "" if name == "core" else name
    bad = set(name) - set(COMPONENTS)
    if bad:
        raise ValueError(f"Unknown harness components: {bad}")
    return {c: (c in name) for c in COMPONENTS}


# ------------------------------------------------------------------ helpers
def canonical_sql(sql):
    s = re.sub(r"\s+", " ", (sql or "").strip()).rstrip(";").strip()
    parts = re.split(r"('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")", s)
    out = []
    for p in parts:
        if not p:
            continue
        if len(p) >= 2 and p[0] in "'\"" and p[-1] == p[0]:
            out.append("'" + p[1:-1] + "'")
        else:
            low = re.sub(r"\s*([,=()])\s*", r"\1", p.lower())
            out.append(low)
    return "".join(out)


def extract_sql(text):
    text = (text or "").strip()
    m = re.search(r"(?is)\bSQL\s*:\s*(.+)$", text)
    if m:
        text = m.group(1).strip()
    text = re.sub(r"^```(?:sql)?\s*|\s*```$", "", text, flags=re.I).strip()
    if ";" in text:
        first = text.split(";")[0].strip()
        if first.lower().startswith(("select", "with")):
            text = first
    return text.strip()


def compact_feedback(fb):
    if not isinstance(fb, dict):
        return "{}"
    out = {"ok": fb.get("ok"), "cols": fb.get("columns", []),
           "row_count": fb.get("row_count", 0), "rows": fb.get("rows", [])[:4]}
    if "matches_example" in fb:
        out["matches_example"] = fb["matches_example"]
    if fb.get("error"):
        err = fb["error"]
        out["error"] = (err.get("message", str(err)) if isinstance(err, dict) else str(err))[:180]
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def quality(fb, example):
    """Agreement of a checked candidate with the public example (higher is better)."""
    if not isinstance(fb, dict) or not fb.get("ok"):
        return -100.0
    if fb.get("matches_example"):
        return 100.0
    score = 0.0
    if fb.get("row_count") == example.get("row_count"):
        score += 10.0
    if len(fb.get("columns", [])) == len(example.get("columns", [])):
        score += 6.0
    expected = {tuple(r) for r in example.get("rows", [])}
    score += 2.0 * sum(tuple(r) in expected for r in fb.get("rows", []))
    return score


def unique_suggestions(suggestions, draft):
    counts, first = Counter(), {}
    dcanon = canonical_sql(draft)
    for sql in suggestions or []:
        if not isinstance(sql, str) or not sql.strip() or len(sql.encode()) > MAX_SQL_BYTES:
            continue
        c = canonical_sql(sql)
        if c == dcanon:
            continue
        counts[c] += 1
        first.setdefault(c, sql.strip())
    return [first[c] for c, _ in counts.most_common()]


SOURCE_RANK = {"llm_rev2": 0, "llm_rev1": 1, "llm_full": 2, "llm_pure": 3, "repair": 4,
               "hint": 5, "hint2": 6, "draft": 9}


class Candidate:
    __slots__ = ("sql", "sources", "fb", "order")

    def __init__(self, sql, source, order):
        self.sql, self.sources, self.fb, self.order = sql, [source], None, order


# -------------------------------------------------------------------- agent
class HarnessAgent:
    def __init__(self, cfg, llm, feedback="greedy"):
        if feedback not in FEEDBACK_MODES:
            raise ValueError(f"feedback must be one of {FEEDBACK_MODES}")
        self.cfg = {c: bool(cfg.get(c)) for c in COMPONENTS}
        self.llm = llm
        self.feedback = feedback
        self.draws = Counter()  # per-prompt sample counter -> deterministic seeds
        self._gen = None
        self.obs = None
        self.cands, self.by_canon = [], {}
        self.used_actions = set()
        self.remaining = 0
        self.schema, self.sidx = None, None
        self.probed, self.probed_complete = {}, set()
        self.completions = 0
        self.llm_tokens = 0
        self.llm_errors = 0
        self.events = []  # harness-side log (which component did what)

    # ------------------------------------------------------------ protocol
    def act(self, observation):
        self.obs = observation
        if self._gen is None:
            self.remaining = observation["remaining"]
            self._gen = self._policy()
            return next(self._gen)
        last = observation["history"][-1].get("observation")
        return self._gen.send(last)

    def _tool(self, action):
        """Spend one charged call if budget allows and the call is new; return feedback."""
        ident = json.dumps(action, sort_keys=True)
        if self.remaining <= 0 or ident in self.used_actions:
            return None
        self.used_actions.add(ident)
        fb = yield action
        self.remaining -= 1
        return fb

    def _add(self, sql, source):
        if not isinstance(sql, str):
            return None
        sql = sql.strip()
        if not sql or len(sql.encode("utf-8")) > MAX_SQL_BYTES:
            return None
        c = canonical_sql(sql)
        cand = self.by_canon.get(c)
        if cand is None:
            cand = Candidate(sql, source, len(self.cands))
            self.cands.append(cand)
            self.by_canon[c] = cand
        elif source not in cand.sources:
            cand.sources.append(source)
        return cand

    def _check(self, sql, source):
        cand = self._add(sql, source)
        if cand is None:
            return None
        if cand.fb is None:
            fb = yield from self._tool({"tool": "check", "sql": cand.sql})
            if fb is not None:
                cand.fb = fb
        return cand

    # --------------------------------------------------------------- model
    def _prompt(self, include_draft, draft_fb, previous=None):
        o = self.obs
        ex = o["example"]
        parts = [f"Question: {o['task']['question']}",
                 f"Ordered: {'yes' if o.get('ordered') else 'no'}",
                 f"Expected columns: {json.dumps(ex.get('columns', []), ensure_ascii=False)}",
                 f"Expected row_count: {ex.get('row_count', 0)}"]
        if ex.get("rows"):
            parts.append("Expected sample rows: " + json.dumps(ex["rows"][:4], ensure_ascii=False,
                                                                separators=(",", ":")))
        parts.append("Schema:\n" + su.format_compact_schema(self.schema or [], include_fk_summary=False))
        if self.cfg["P"] and self.probed:
            lines = []
            for (tbl, col), vals in self.probed.items():
                clean = []
                for v in vals:
                    if v is None:
                        continue
                    if isinstance(v, str):
                        v = re.sub(r"[\r\n\t]+", " ", v)[:80]  # untrusted cell text: flatten + clip
                    clean.append(v)
                    if len(clean) >= 6:
                        break
                if clean:
                    lines.append(f"{tbl}.{col}={json.dumps(clean, ensure_ascii=False)}")
            if lines:
                parts.append("Observed DB values: " + "; ".join(lines))
        if include_draft and draft_fb is not None:
            parts.append(f"Draft: {o['issue_sql'].strip()}")
            parts.append(f"Draft feedback: {compact_feedback(draft_fb)}")
        for i, (sql, fb) in enumerate(previous or [], start=1):
            parts.append(f"Attempt {i}: {sql.strip()}")
            parts.append(f"Attempt {i} feedback: {compact_feedback(fb)}")
        parts.append("SQL:")
        return "\n".join(parts)

    def _ask(self, include_draft, draft_fb, previous=None, sample=False):
        if self.completions >= MAX_COMPLETIONS:
            return None
        self.completions += 1
        prompt = self._prompt(include_draft, draft_fb, previous)
        sampling = None
        if sample:
            # The seed depends only on the prompt and on how often this prompt was sampled in
            # this episode, so harnesses that build the same prompt share completions.
            h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            k = self.draws[h]
            self.draws[h] += 1
            sampling = {"temperature": SAMPLE_TEMPERATURE, "top_p": SAMPLE_TOP_P,
                        "seed": (int(h[:8], 16) + 7919 * k) % (2 ** 31)}
        try:
            text, n = self.llm.complete(prompt, sampling=sampling)
        except Exception as exc:  # cache miss or runtime failure: record, keep going
            self.llm_errors += 1
            self.events.append({"event": "llm_error", "error": str(exc)[:200]})
            return None
        self.llm_tokens += n
        sql = extract_sql(text)
        return sql if su._safe_parse(sql) is not None else (sql or None)

    # ------------------------------------------------------------- repairs
    def _repairs_for(self, cand):
        o = self.obs
        ex, q, ordered = o["example"], o["task"]["question"], o.get("ordered", False)
        fb = cand.fb
        out = []
        if fb and fb.get("ok") and not fb.get("matches_example"):
            out += [su.repair_column_order(cand.sql, fb, ex, ordered),
                    su.repair_extra_columns(cand.sql, fb, ex),
                    su.repair_distinct_mismatch(cand.sql, fb, ex),
                    su.repair_scalar_subquery_groupby(cand.sql),
                    su.repair_having_gte(cand.sql, q)]
            if self.probed:
                out += list(su.repair_with_probed_values(cand.sql, self.probed, q) or [])
        if fb and not fb.get("ok") and self.sidx:
            out += list(su.repair_execution_error(cand.sql, fb, self.sidx) or [])
        if self.sidx and fb is not None and not fb.get("matches_example"):
            out.append(su.repair_invalid_joins_via_fk_bfs(cand.sql, self.sidx))
        seen, uniq = set(self.by_canon), []
        for s in out:
            if isinstance(s, str) and s.strip():
                c = canonical_sql(s)
                if c not in seen:
                    seen.add(c)
                    uniq.append(s)
        return uniq

    def _any_match(self):
        return any(c.fb and c.fb.get("matches_example") for c in self.cands)

    # -------------------------------------------------------------- policy
    def _policy(self):
        o = self.obs
        draft, ex = o["issue_sql"], o["example"]
        cfg = self.cfg

        # Core 1: perceive the draft and the schema.
        dcand = yield from self._check(draft, "draft")
        draft_fb = dcand.fb if dcand else None
        schema = yield from self._tool({"tool": "schema"})
        self.schema = schema or []
        self.sidx = su.build_schema_index(self.schema) if self.schema else None

        # H: shared repair hints (fixed outputs of an untrained 8B model).
        suggestions = []
        if cfg["H"]:
            raw = yield from self._tool({"tool": "repair_hint"})
            suggestions = unique_suggestions(raw if isinstance(raw, list) else [], draft)
            if suggestions:
                yield from self._check(suggestions[0], "hint")

        # P: one DB-value probe for string literals in the checked candidates.
        if cfg["P"] and self.sidx and self.remaining >= 3:
            srcs = [c.sql for c in self.cands]
            try:
                targets = su.extract_filter_probes(srcs[:3], self.sidx)
                queries = su.build_probe_queries(targets, max_queries=1)
            except Exception:
                queries = []
            for tbl, cols, pq in queries:
                fb = yield from self._tool({"tool": "execute", "sql": pq})
                if fb and fb.get("ok"):
                    rows = fb.get("rows", [])
                    complete = (not fb.get("truncated")) and len(rows) < 8
                    for ci, col in enumerate(cols):
                        self.probed[(tbl, col)] = [r[ci] for r in rows if ci < len(r)]
                        if complete:
                            self.probed_complete.add((tbl, col))
                self.events.append({"event": "probe", "table": tbl, "cols": cols})

        # Core 2: ask the model once, with the draft and its feedback, and check.
        full_sql = self._ask(True, draft_fb)
        full = (yield from self._check(full_sql, "llm_full")) if full_sql else None

        # V: a second, draft-free view of the task (independent of the draft's anchoring).
        if cfg["V"]:
            pure_sql = self._ask(False, draft_fb)
            if pure_sql:
                yield from self._check(pure_sql, "llm_pure")

        # F: execution-feedback revision when the model's answer fails the check.
        if cfg["F"] and full is not None and not self._any_match() and self.feedback != "greedy":
            yield from self._sampled_revisions(draft_fb, full)
        elif cfg["F"] and full is not None and not self._any_match():
            attempts = [(full.sql, full.fb)] if full.fb else []
            for tag in ("llm_rev1", "llm_rev2"):
                if not attempts or self._any_match() or self.remaining <= 0:
                    break
                rev_sql = self._ask(True, draft_fb, attempts)
                if not rev_sql:
                    break
                rev = yield from self._check(rev_sql, tag)
                if rev is None or rev.fb is None or canonical_sql(rev.sql) in {
                        canonical_sql(a[0]) for a in attempts}:
                    break
                attempts.append((rev.sql, rev.fb))

        # R: deterministic repairs, model candidates first, then hint, then draft.
        if cfg["R"]:
            order = sorted([c for c in self.cands if c.fb is not None],
                           key=lambda c: min(SOURCE_RANK.get(s, 8) for s in c.sources))
            for c in order:
                if self.remaining <= 0 or self._any_match():
                    break
                for fixed in self._repairs_for(c)[:2]:
                    if self.remaining <= 0:
                        break
                    yield from self._check(fixed, "repair")
                    if self._any_match():
                        break

        # H (cont.): a second shared suggestion if nothing matches yet.
        if cfg["H"] and len(suggestions) > 1 and not self._any_match() and self.remaining > 0:
            yield from self._check(suggestions[1], "hint2")

        best = self._select()
        self.events.append({"event": "submit", "sources": best.sources if best else ["draft"]})
        yield {"tool": "submit", "sql": best.sql if best else draft}

    def _sampled_revisions(self, draft_fb, full):
        """Fs / Rs: up to two new candidates, each the first sampled draw that is not already
        a known candidate; every draw counts against the 6-completion budget."""
        attempts = [(full.sql, full.fb)] if full.fb else []
        if not attempts:
            return
        for tag in ("llm_rev1", "llm_rev2"):
            if self._any_match() or self.remaining <= 0:
                break
            new_sql = None
            while self.completions < MAX_COMPLETIONS:
                prev = attempts if self.feedback == "sample" else None
                sql = self._ask(True, draft_fb, prev, sample=True)
                self.events.append({"event": "draw", "mode": self.feedback,
                                    "new": bool(sql) and canonical_sql(sql) not in self.by_canon})
                if sql and canonical_sql(sql) not in self.by_canon:
                    new_sql = sql
                    break
            if new_sql is None:
                break
            rev = yield from self._check(new_sql, tag)
            if rev is None or rev.fb is None:
                break
            attempts.append((rev.sql, rev.fb))

    # ----------------------------------------------------------- selection
    def _select(self):
        o = self.obs
        ex, q, ordered = o["example"], o["task"]["question"], o.get("ordered", False)
        low = su.is_low_signal_example(ex)
        votes = {}
        if self.cfg["V"]:
            for c in self.cands:
                if c.fb is not None and not c.fb.get("ok"):
                    continue
                try:
                    sig = su.semantic_sql_signature(c.sql, self.sidx)
                except Exception:
                    sig = None
                key = sig or canonical_sql(c.sql)
                # independent perspectives only: the shared hint, the anchored model view,
                # the draft-free model view and the feedback-revised view
                fam = {("hint" if s.startswith("hint") else
                        "llm_rev" if s.startswith("llm_rev") else s)
                       for s in c.sources if s not in ("draft", "repair")}
                votes.setdefault(key, set()).update(fam)
        scored = []
        for c in self.cands:
            s = quality(c.fb, ex) if c.fb is not None else -50.0
            if self.cfg["A"] and self.sidx:
                try:
                    a = su.audit_sql(c.sql, self.sidx, q, ex, ordered, c.fb,
                                     self.probed, self.probed_complete)
                    s += (2.0 if low else 1.0) * a["score"]
                except Exception:
                    pass
            if self.cfg["V"]:
                try:
                    sig = su.semantic_sql_signature(c.sql, self.sidx) or canonical_sql(c.sql)
                except Exception:
                    sig = canonical_sql(c.sql)
                s += 4.0 * max(0, len(votes.get(sig, ())) - 1)
            is_draft_only = c.sources == ["draft"]
            rank = min(SOURCE_RANK.get(x, 8) for x in c.sources)
            scored.append((s, not is_draft_only, -rank, -c.order, c))
        if not scored:
            return None
        scored.sort(key=lambda t: t[:4], reverse=True)
        return scored[0][4]

    def summary(self):
        return {"completions": self.completions, "llm_tokens": self.llm_tokens,
                "llm_errors": self.llm_errors, "events": self.events}


# ------------------------------------------- official mp3_sql.predict entry
_LLM_POOL = {}


def create_agent(checkpoint=None):
    """Entry point for `python -m mp3_sql.predict --method harness/agent.py --checkpoint cfg.json`."""
    import os

    from harness.llm import LLM
    from harness.weights import resolve_weights

    settings = json.loads(Path(checkpoint).read_text()) if checkpoint else {}
    harness = settings.get("harness", "HPRFVA")
    weights = settings.get("weights", "soup14")
    mode = settings.get("llm_mode", os.environ.get("FP_LLM_MODE", "replay"))
    feedback = settings.get("feedback", "greedy")
    key = (weights, mode)
    if key not in _LLM_POOL:
        _LLM_POOL[key] = LLM(**resolve_weights(weights, mode=mode))
    return HarnessAgent(parse_harness(harness), _LLM_POOL[key], feedback=feedback)
