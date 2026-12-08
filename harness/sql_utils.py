"""General SQLite AST analysis, feedback-driven repair, value probing, and auditing utilities."""

from collections import Counter
import itertools
import json
import re

import sqlglot
from sqlglot import exp


def format_compact_schema(schema, include_fk_summary=False):
    """Render official schema tool output into a compact, unambiguous text representation."""
    lines = []
    all_fks = []
    for table in schema:
        cols = []
        for col in table.get("columns", []):
            part = col["name"]
            if col.get("pk"):
                part += " PK"
            col_type = (col.get("type") or "").strip()
            if col_type:
                part += f":{col_type}"
            cols.append(part)
        line = f"{table['name']}({', '.join(cols)})"
        fks = table.get("foreign_keys") or []
        if fks:
            fk_str = ", ".join(f"{fk['from']}->{fk['table']}.{fk['to']}" for fk in fks)
            line += f" | FK: {fk_str}"
            for fk in fks:
                all_fks.append(f"{table['name']}.{fk['from']}={fk['table']}.{fk['to']}")
        lines.append(line)
    if include_fk_summary and all_fks:
        lines.append("Join edges: " + "; ".join(all_fks))
    return "\n".join(lines)


def build_schema_index(schema):
    """Build case-insensitive lookup tables for columns, types, PKs, and FKs."""
    tables = {}
    fk_pairs = set()
    for table in schema:
        t_low = table["name"].lower()
        cols = {}
        pks = set()
        for c in table.get("columns", []):
            c_low = c["name"].lower()
            cols[c_low] = {
                "name": c["name"],
                "type": (c.get("type") or "").upper(),
                "pk": bool(c.get("pk")),
            }
            if c.get("pk"):
                pks.add(c_low)
        tables[t_low] = {"name": table["name"], "columns": cols, "pks": pks}
        for fk in table.get("foreign_keys") or []:
            a = (t_low, fk["from"].lower())
            b = (fk["table"].lower(), fk["to"].lower())
            fk_pairs.add((a, b))
            fk_pairs.add((b, a))
    return {"tables": tables, "fk_pairs": fk_pairs}


def _norm_cell(cell):
    if cell is None:
        return ("null",)
    if isinstance(cell, (int, float)):
        num = str(cell) if isinstance(cell, int) else format(round(cell, 6), ".6f")
        if "." in num:
            num = num.rstrip("0").rstrip(".")
        return ("num", "0" if num == "-0" else num)
    return ("text", str(cell))


def _norm_col_name(name):
    s = str(name or "").strip().lower()
    s = re.sub(r"\s+", "", s)
    # Strip leading table alias inside expressions like avg(t1.age) -> avg(age) or t1.name -> name
    s = re.sub(r"\b[a-z_][a-z0-9_]*\.", "", s)
    return s


def _safe_parse(sql):
    if not isinstance(sql, str) or not sql.strip():
        return None
    try:
        stmts = sqlglot.parse(sql, read="sqlite")
        if len(stmts) == 1 and isinstance(stmts[0], (exp.Select, exp.SetOperation)):
            return stmts[0]
    except Exception:
        return None
    return None


def _get_top_selects(ast):
    """Return all top-level SELECT nodes (1 for Select, 2+ for UNION/INTERSECT/EXCEPT)."""
    if isinstance(ast, exp.Select):
        return [ast]
    if isinstance(ast, exp.SetOperation):
        out = []
        for side in (ast.this, ast.expression):
            if side is not None:
                out.extend(_get_top_selects(side))
        return out
    return []


def _find_column_permutation(feedback, example, ordered):
    """Find a non-identity column permutation that makes actual rows (or column names) match example."""
    if not isinstance(feedback, dict) or not feedback.get("ok"):
        return None
    actual_cols = feedback.get("columns") or []
    ex_cols = example.get("columns") or []
    k = len(actual_cols)
    if k < 2 or k != len(ex_cols) or k > 5:
        return None

    actual_rows = feedback.get("rows") or []
    ex_rows = example.get("rows") or []

    # Method A: Match actual returned rows against expected example rows.
    if (feedback.get("row_count") == example.get("row_count")
            and len(actual_rows) == len(ex_rows)
            and len(actual_rows) > 0
            and not feedback.get("truncated")
            and not example.get("truncated")):
        ex_norm = [tuple(_norm_cell(c) for c in row) for row in ex_rows]
        ex_target = ex_norm if ordered else sorted(ex_norm)
        act_norm = [[_norm_cell(c) for c in row] for row in actual_rows]
        for perm in itertools.permutations(range(k)):
            if perm == tuple(range(k)):
                continue
            permuted = [tuple(row[j] for j in perm) for row in act_norm]
            if (permuted if ordered else sorted(permuted)) == ex_target:
                return perm

    # Method B: Even if truncated or row_count == 0, check if actual rows (untruncated subset)
    # or column names uniquely specify a permutation.
    if len(actual_rows) > 0 and len(ex_rows) > 0:
        ex_set = {tuple(_norm_cell(c) for c in row) for row in ex_rows}
        act_norm = [[_norm_cell(c) for c in row] for row in actual_rows]
        best_perm = None
        best_hits = 0
        id_hits = sum(tuple(row) in ex_set for row in act_norm)
        for perm in itertools.permutations(range(k)):
            if perm == tuple(range(k)):
                continue
            hits = sum(tuple(row[j] for j in perm) in ex_set for row in act_norm)
            if hits > best_hits:
                best_hits = hits
                best_perm = perm
        if best_perm is not None and best_hits > id_hits and best_hits >= max(1, min(len(act_norm), len(ex_set)) - 1):
            return best_perm

    # Method C: Column name permutation match (works even when row_count == 0).
    act_names = [_norm_col_name(c) for c in actual_cols]
    ex_names = [_norm_col_name(c) for c in ex_cols]
    if act_names != ex_names and sorted(act_names) == sorted(ex_names):
        for perm in itertools.permutations(range(k)):
            if perm == tuple(range(k)):
                continue
            if [act_names[j] for j in perm] == ex_names:
                return perm
    return None


def repair_column_order(sql, feedback, example, ordered):
    """If feedback matches example up to a column permutation, reorder SELECT expressions via AST."""
    perm = _find_column_permutation(feedback, example, ordered)
    if perm is None:
        return None
    ast = _safe_parse(sql)
    if ast is None:
        return None
    selects = _get_top_selects(ast)
    if not selects:
        return None
    for sel in selects:
        if len(sel.expressions) != len(perm):
            return None
        new_exprs = [sel.expressions[j].copy() for j in perm]
        sel.set("expressions", new_exprs)
    try:
        out = ast.sql(dialect="sqlite")
        if out and out != sql and len(out.encode("utf-8")) <= 16000:
            return out
    except Exception:
        return None
    return None


def repair_extra_columns(sql, feedback, example):
    """Trim extra SELECT columns (e.g. extra COUNT(*)) when len(actual_cols) > len(example_cols)."""
    if not isinstance(feedback, dict) or not feedback.get("ok"):
        return None
    actual_cols = feedback.get("columns") or []
    ex_cols = example.get("columns") or []
    if len(actual_cols) <= len(ex_cols) or not ex_cols:
        return None
    ast = _safe_parse(sql)
    if not isinstance(ast, exp.Select):
        return None
    exprs = list(ast.expressions)
    if len(exprs) != len(actual_cols):
        return None

    # Map aliases so we can inline dropped aliases in ORDER BY / GROUP BY / HAVING.
    alias_map = {}
    for e in exprs:
        if isinstance(e, exp.Alias) and e.alias:
            alias_map[e.alias.lower()] = e.this.copy()

    ex_norms = [_norm_col_name(c) for c in ex_cols]
    chosen_indices = []
    used = set()
    for target in ex_norms:
        best_idx = None
        for idx, (col_name, e) in enumerate(zip(actual_cols, exprs)):
            if idx in used:
                continue
            cand_names = {_norm_col_name(col_name)}
            inner = e.this if isinstance(e, exp.Alias) else e
            cand_names.add(_norm_col_name(inner.sql(dialect="sqlite")))
            if isinstance(inner, exp.Column):
                cand_names.add(inner.name.lower())
            if target in cand_names:
                best_idx = idx
                break
        if best_idx is None:
            # Fallback: match aggregate type (count/avg/sum/min/max)
            m = re.match(r"^(count|avg|sum|min|max)\(", target)
            if m:
                agg = m.group(1)
                for idx, e in enumerate(exprs):
                    if idx in used:
                        continue
                    inner = e.this if isinstance(e, exp.Alias) else e
                    if inner.sql(dialect="sqlite").lower().startswith(agg + "("):
                        best_idx = idx
                        break
        if best_idx is None:
            return None
        chosen_indices.append(best_idx)
        used.add(best_idx)

    dropped_aliases = set()
    for idx, e in enumerate(exprs):
        if idx not in used and isinstance(e, exp.Alias) and e.alias:
            dropped_aliases.add(e.alias.lower())

    # Replace dropped aliases in ORDER BY / GROUP BY / HAVING
    if dropped_aliases:
        for clause_name in ("order", "group", "having"):
            clause = ast.args.get(clause_name)
            if clause is None:
                continue
            for col_node in list(clause.find_all(exp.Column)):
                if not col_node.table and col_node.name.lower() in dropped_aliases:
                    col_node.replace(alias_map[col_node.name.lower()].copy())

    ast.set("expressions", [exprs[i].copy() for i in chosen_indices])
    try:
        out = ast.sql(dialect="sqlite")
        if out and out != sql and len(out.encode("utf-8")) <= 16000:
            return out
    except Exception:
        return None
    return None


def _table_alias_map(select_node):
    """Return {alias_or_table_lower: real_table_lower} and list of real_table_lower in FROM/JOIN."""
    mapping = {}
    order = []
    for tbl in select_node.find_all(exp.Table):
        t_low = tbl.name.lower()
        if not t_low:
            continue
        order.append(t_low)
        mapping[t_low] = t_low
        if tbl.alias:
            mapping[tbl.alias.lower()] = t_low
    return mapping, order


def repair_execution_error(sql, feedback, schema_idx):
    """Deterministically repair simple schema-resolvable SQLite execution errors (e.g. wrong table alias)."""
    if not isinstance(feedback, dict) or feedback.get("ok"):
        return []
    err = feedback.get("error") or {}
    msg = err.get("message") or ""
    ast = _safe_parse(sql)
    if ast is None:
        return []
    repairs = []

    # 1. no such column: T1.duration  or  no such column: format
    m = re.search(r"no such column:\s*(?:([A-Za-z_][A-Za-z0-9_]*)\.)?([A-Za-z_][A-Za-z0-9_]*)", msg)
    if m:
        bad_qual = m.group(1)
        bad_col = m.group(2)
        bad_col_low = bad_col.lower()
        tables = schema_idx["tables"]
        alias_map = {}
        inv_alias = {}
        for tbl in ast.find_all(exp.Table):
            t_low = tbl.name.lower()
            ref = tbl.alias or tbl.name
            alias_map[ref.lower()] = t_low
            alias_map[t_low] = t_low
            inv_alias.setdefault(t_low, ref)

        # Case 1a: Exact column name exists in another table already referenced in the query!
        # Guard: if bad_qual is specified, ONLY swap if bad_qual is actually an alias in FROM/JOIN
        # (if bad_qual isn't in alias_map, it's a missing JOIN, e.g. p.Name without JOIN people p!).
        if bad_qual and bad_qual.lower() not in alias_map:
            owners = []
        else:
            owners = [t for t in inv_alias if t in tables and bad_col_low in tables[t]["columns"]]
        if len(owners) == 1:
            target_ref = inv_alias[owners[0]]
            new_ast = ast.copy()
            changed = False
            for col in new_ast.find_all(exp.Column):
                if col.name.lower() == bad_col_low and (
                    (bad_qual and col.table.lower() == bad_qual.lower())
                    or (not bad_qual and not col.table)
                ):
                    col.set("table", exp.to_identifier(target_ref))
                    changed = True
            if changed:
                cand = new_ast.sql(dialect="sqlite")
                if cand != sql:
                    repairs.append(cand)

        # Case 1b: Singular/plural column typo (e.g. format -> formats) in referenced tables
        if not owners:
            alt_matches = []
            for t in inv_alias:
                if t not in tables:
                    continue
                for c_low, c_info in tables[t]["columns"].items():
                    if (c_low == bad_col_low + "s" or c_low + "s" == bad_col_low
                            or c_low.replace("_", "") == bad_col_low.replace("_", "")):
                        alt_matches.append((inv_alias[t], c_info["name"]))
            if len(alt_matches) == 1:
                target_ref, real_col = alt_matches[0]
                new_ast = ast.copy()
                changed = False
                for col in new_ast.find_all(exp.Column):
                    if col.name.lower() == bad_col_low:
                        col.set("this", exp.to_identifier(real_col))
                        if bad_qual:
                            col.set("table", exp.to_identifier(target_ref))
                        changed = True
                if changed:
                    cand = new_ast.sql(dialect="sqlite")
                    if cand != sql:
                        repairs.append(cand)

    # 2. ambiguous column name: X -> qualify with first table in FROM that has X
    m2 = re.search(r"ambiguous column name:\s*([A-Za-z_][A-Za-z0-9_]*)", msg)
    if m2:
        amb_col = m2.group(1).lower()
        tables = schema_idx["tables"]
        first_ref = None
        for tbl in ast.find_all(exp.Table):
            t_low = tbl.name.lower()
            if t_low in tables and amb_col in tables[t_low]["columns"]:
                first_ref = tbl.alias or tbl.name
                break
        if first_ref:
            new_ast = ast.copy()
            changed = False
            for col in new_ast.find_all(exp.Column):
                if col.name.lower() == amb_col and not col.table:
                    col.set("table", exp.to_identifier(first_ref))
                    changed = True
            if changed:
                cand = new_ast.sql(dialect="sqlite")
                if cand != sql:
                    repairs.append(cand)

    return [r for r in dict.fromkeys(repairs) if len(r.encode("utf-8")) <= 16000]


def extract_filter_probes(sqls, schema_idx):
    """Extract (table_name, col_name, [literal_strings]) from WHERE/HAVING string comparisons."""
    tables = schema_idx["tables"]
    probes = {}  # (table_name, col_name) -> set of literals

    def add_probe(t_low, c_low, lit):
        if t_low in tables and c_low in tables[t_low]["columns"]:
            key = (tables[t_low]["name"], tables[t_low]["columns"][c_low]["name"])
            probes.setdefault(key, set()).add(lit)

    for sql in sqls:
        ast = _safe_parse(sql)
        if ast is None:
            continue
        for sel in ast.find_all(exp.Select):
            alias_map, tbl_order = _table_alias_map(sel)
            where_and_having = [sel.args.get("where"), sel.args.get("having")]
            for clause in where_and_having:
                if clause is None:
                    continue
                for node in clause.walk():
                    if isinstance(node, (exp.EQ, exp.NEQ, exp.Like, exp.ILike)):
                        left, right = node.this, node.expression
                        col_node, lit_node = None, None
                        if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
                            col_node, lit_node = left, right
                        elif isinstance(right, exp.Column) and isinstance(left, exp.Literal) and left.is_string:
                            col_node, lit_node = right, left
                        if col_node is not None:
                            c_low = col_node.name.lower()
                            t_low = alias_map.get(col_node.table.lower()) if col_node.table else None
                            if t_low is None:
                                matches = [t for t in tbl_order if t in tables and c_low in tables[t]["columns"]]
                                if len(matches) == 1:
                                    t_low = matches[0]
                            if t_low:
                                add_probe(t_low, c_low, lit_node.this)
                    elif isinstance(node, exp.In) and isinstance(node.this, exp.Column):
                        col_node = node.this
                        lits = [e.this for e in (node.expressions or []) if isinstance(e, exp.Literal) and e.is_string]
                        if lits:
                            c_low = col_node.name.lower()
                            t_low = alias_map.get(col_node.table.lower()) if col_node.table else None
                            if t_low is None:
                                matches = [t for t in tbl_order if t in tables and c_low in tables[t]["columns"]]
                                if len(matches) == 1:
                                    t_low = matches[0]
                            if t_low:
                                for lit in lits:
                                    add_probe(t_low, c_low, lit)
                    elif isinstance(node, exp.Is) and isinstance(node.this, exp.Column) and isinstance(node.expression, exp.Null):
                        col_node = node.this
                        c_low = col_node.name.lower()
                        t_low = alias_map.get(col_node.table.lower()) if col_node.table else None
                        if t_low is None:
                            matches = [t for t in tbl_order if t in tables and c_low in tables[t]["columns"]]
                            if len(matches) == 1:
                                t_low = matches[0]
                        if t_low:
                            add_probe(t_low, c_low, "__NULL__")
    return probes


def _norm_val_tokens(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def build_probe_queries(probes, max_queries=2):
    """Group probed columns by table into up to max_queries compact SELECT DISTINCT queries.

    Prioritizes rows matching alphanumeric tokens from the queried string literals via ORDER BY CASE,
    so case/punctuation/substring variants surface in row 0 even on large tables while still returning
    remaining enum values within LIMIT 8.
    """
    by_table = {}
    for (tbl, col), lits in probes.items():
        by_table.setdefault(tbl, []).append((col, sorted(lits)))
    queries = []
    for tbl, col_items in by_table.items():
        cols = [c for c, _ in col_items[:3]]
        col_sql = ", ".join(f'"{c}"' for c in cols)
        like_conds = []
        for col, lits in col_items[:3]:
            for lit in lits:
                if not lit or lit == "__NULL__":
                    continue
                toks = [t for t in re.findall(r"[a-z0-9]+", lit.lower()) if len(t) >= 3]
                if toks:
                    # Pick longest distinctive token (safe alphanumeric only, zero SQL injection risk)
                    best_tok = max(toks, key=len)[:24]
                    like_conds.append(f'LOWER(CAST("{col}" AS TEXT)) LIKE \'%{best_tok}%\'')
                elif len(lit) >= 1 and re.fullmatch(r"[A-Za-z0-9_.-]+", lit):
                    like_conds.append(f'LOWER(CAST("{col}" AS TEXT)) = \'{lit.lower()}\'')
        order_sql = ""
        if like_conds:
            cond_expr = " OR ".join(dict.fromkeys(like_conds[:6]))
            order_sql = f" ORDER BY (CASE WHEN {cond_expr} THEN 0 ELSE 1 END)"
        q = f'SELECT DISTINCT {col_sql} FROM "{tbl}" WHERE "{cols[0]}" IS NOT NULL{order_sql} LIMIT 8'
        queries.append((tbl, cols, q))
        if len(queries) >= max_queries:
            break
    return queries


def repair_with_probed_values(sql, probed_values, question):
    """Generate deterministic SQL repairs when a string literal mismatches observed DB values."""
    ast = _safe_parse(sql)
    if ast is None or not probed_values:
        return []
    repairs = []

    # Map col_lower -> list of observed string values
    col_vals = {}
    for (tbl, col), vals in probed_values.items():
        clean_vals = [str(v) for v in vals if v is not None]
        if clean_vals:
            col_vals[col.lower()] = clean_vals

    def _match_literal(lit, vals):
        if not vals or lit in vals:
            return None
        # Case-insensitive exact match
        ci = [v for v in vals if v.lower() == lit.lower()]
        if len(ci) == 1:
            return ci[0]
        # Punctuation/whitespace-normalized exact match (e.g. 'A, B' vs 'A ,  B')
        n_lit = _norm_val_tokens(lit)
        if n_lit:
            nm = [v for v in vals if _norm_val_tokens(v) == n_lit]
            if len(nm) == 1:
                return nm[0]
        # Unique word/substring match (e.g., 'Orton' in 'Team Orton')
        if len(lit) >= 3:
            subs = [v for v in vals if lit.lower() in v.lower()]
            if len(subs) == 1:
                return subs[0]
        return None

    # 1. Fix exact case / punctuation / unique substring mismatch across EQ, NEQ, and IN
    # 2. Fix prefix colon format (e.g. duration = '4' when DB values are '4:12', '4:30', '3:45' -> LIKE '4:%')
    new_ast = ast.copy()
    changed = False
    for node in list(new_ast.walk()):
        if isinstance(node, (exp.EQ, exp.NEQ)):
            left, right = node.this, node.expression
            if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
                c_low = left.name.lower()
                lit = right.this
                vals = col_vals.get(c_low, [])
                if not vals or lit in vals:
                    continue
                matched = _match_literal(lit, vals)
                if matched is not None:
                    right.set("this", matched)
                    changed = True
                    continue
                # Duration / colon prefix match (e.g., '4' when multiple values start with '4:')
                if isinstance(node, exp.EQ) and lit.isdigit() and any(re.match(r"^\d+:\d+", v) for v in vals):
                    if any(v.startswith(lit + ":") for v in vals):
                        like_node = exp.Like(this=left.copy(), expression=exp.Literal.string(f"{lit}:%"))
                        node.replace(like_node)
                        changed = True
                        continue
        elif isinstance(node, exp.In) and isinstance(node.this, exp.Column):
            c_low = node.this.name.lower()
            vals = col_vals.get(c_low, [])
            if vals:
                for e in node.expressions or []:
                    if isinstance(e, exp.Literal) and e.is_string:
                        matched = _match_literal(e.this, vals)
                        if matched is not None:
                            e.set("this", matched)
                            changed = True
    if changed:
        cand = new_ast.sql(dialect="sqlite")
        if cand != sql and len(cand.encode("utf-8")) <= 16000:
            repairs.append(cand)

    # 3. Handle negation (WHERE col != 'X' or WHERE col = 'X' with 'never'/'not' question)
    # -> SELECT <root_cols> FROM <root_tbl> EXCEPT SELECT <root_cols> FROM <joins> WHERE col = 'X'
    q_low = question.lower()
    if any(w in q_low for w in ("never", "not ", "n't ", "without", "except")):
        for base_sql in ([repairs[0]] if repairs else []) + [sql]:
            b_ast = _safe_parse(base_sql)
            if not isinstance(b_ast, exp.Select):
                continue
            where = b_ast.args.get("where")
            if where is None:
                continue
            cond = where.this
            if isinstance(cond, (exp.NEQ, exp.EQ)):
                sel_all = b_ast.copy()
                sel_all.set("where", None)
                sel_all.set("distinct", None)
                from_clause = sel_all.args.get("from")
                if from_clause is not None and sel_all.args.get("joins"):
                    root_tbl = from_clause.this
                    root_refs = set()
                    if isinstance(root_tbl, exp.Table):
                        root_refs.add(root_tbl.name.lower())
                        if root_tbl.alias:
                            root_refs.add(root_tbl.alias.lower())
                    only_root = True
                    for expr in sel_all.expressions:
                        for c in expr.find_all(exp.Column):
                            if c.table and c.table.lower() not in root_refs:
                                only_root = False
                    if only_root:
                        sel_all.set("joins", None)
                sel_eq = b_ast.copy()
                sel_eq.set("distinct", None)
                sel_eq.set("where", exp.Where(this=exp.EQ(this=cond.this.copy(), expression=cond.expression.copy())))
                except_sql = f"{sel_all.sql(dialect='sqlite')} EXCEPT {sel_eq.sql(dialect='sqlite')}"
                if len(except_sql.encode("utf-8")) <= 16000 and except_sql not in repairs:
                    # If the query had positive EQ on a negation question, prioritize EXCEPT first!
                    if isinstance(cond, exp.EQ):
                        repairs.insert(0, except_sql)
                    else:
                        repairs.append(except_sql)

    return repairs


def repair_distinct_mismatch(sql, feedback, example):
    """Toggle top-level SELECT DISTINCT when execution row_count disagrees with example row_count."""
    if not isinstance(feedback, dict) or not feedback.get("ok") or feedback.get("matches_example"):
        return None
    if len(feedback.get("columns") or []) != len(example.get("columns") or []):
        return None
    rc = feedback.get("row_count", 0)
    ex_rc = example.get("row_count", 0)
    if rc <= 0 or ex_rc <= 0 or rc == ex_rc:
        return None
    ast = _safe_parse(sql)
    if not isinstance(ast, exp.Select):
        return None
    has_distinct = ast.args.get("distinct") is not None
    new_ast = ast.copy()
    if rc > ex_rc and not has_distinct:
        # Mathematical necessary condition: DISTINCT cannot reduce row count below the distinct
        # rows already observed in feedback["rows"], nor change anything if no duplicates exist.
        act_rows = feedback.get("rows") or []
        if act_rows:
            uniq_act = {tuple(_norm_cell(c) for c in r) for r in act_rows}
            if len(uniq_act) > ex_rc:
                return None
            if rc <= 8 and (len(uniq_act) != ex_rc or len(uniq_act) == len(act_rows)):
                return None
        new_ast.set("distinct", exp.Distinct())
    elif rc < ex_rc and has_distinct:
        new_ast.set("distinct", None)
    else:
        return None
    try:
        out = new_ast.sql(dialect="sqlite")
        if out and out != sql and len(out.encode("utf-8")) <= 16000:
            return out
    except Exception:
        return None
    return None


def repair_scalar_subquery_groupby(sql):
    """Fix SQLite anti-pattern: WHERE col > (SELECT avg(col) FROM T GROUP BY g) -> move GROUP BY outside."""
    ast = _safe_parse(sql)
    if not isinstance(ast, exp.Select):
        return None
    where = ast.args.get("where")
    if where is None:
        return None
    changed = False
    new_ast = ast.copy()
    for cmp_node in new_ast.args["where"].find_all((exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ)):
        for side in (cmp_node.this, cmp_node.expression):
            if isinstance(side, exp.Subquery) and isinstance(side.this, exp.Select):
                sub = side.this
                if sub.args.get("group") is not None and sub.args.get("limit") is None:
                    sub_group = sub.args["group"].copy()
                    sub.set("group", None)
                    if new_ast.args.get("group") is None:
                        new_ast.set("group", sub_group)
                    changed = True
    if changed:
        out = new_ast.sql(dialect="sqlite")
        if out != sql and len(out.encode("utf-8")) <= 16000:
            return out
    return None


_COMP_HAVING_RE = re.compile(
    r"\b(at least|more than|greater|above|over|minimum|min |or more|exceed|no fewer|not less|>=)\b",
    re.I,
)


def repair_having_gte(sql, question):
    """If a query has HAVING COUNT(...) >= N without comparative phrasing in the question, rewrite >= to =."""
    if _COMP_HAVING_RE.search(question or ""):
        return None
    ast = _safe_parse(sql)
    if ast is None:
        return None
    changed = False
    for sel in ast.find_all(exp.Select):
        hav = sel.args.get("having")
        if hav is None:
            continue
        for gte in list(hav.find_all(exp.GTE)):
            if any(True for _ in gte.find_all(exp.Count)):
                gte.replace(exp.EQ(this=gte.this.copy(), expression=gte.expression.copy()))
                changed = True
    if not changed:
        return None
    try:
        return ast.sql(dialect="sqlite")
    except Exception:
        return None


def repair_invalid_groupby(sql, schema_idx):
    """Fix SQLite non-deterministic ONLY_FULL_GROUP_BY violation on single-table failing queries:
    SELECT col_A FROM T GROUP BY col_B HAVING ... where col_B is NOT a single-column PK -> GROUP BY col_A.
    Verified 0/600 false positives on train+val gold SQL.
    """
    if not schema_idx:
        return None
    ast = _safe_parse(sql)
    if not isinstance(ast, exp.Select) or ast.args.get("group") is None:
        return None
    if ast.args.get("order") is not None or ast.args.get("limit") is not None:
        return None
    g_exprs = ast.args["group"].expressions or []
    g_cols = [c for e in g_exprs for c in e.find_all(exp.Column)]
    if len(g_exprs) != 1 or len(g_cols) != 1:
        return None
    s_cols = []
    for e in ast.expressions:
        inner = e.this if isinstance(e, exp.Alias) else e
        if isinstance(inner, exp.Column):
            s_cols.append(inner)
    if len(s_cols) != 1:
        return None
    scol, gcol = s_cols[0], g_cols[0]
    if scol.name.lower() == gcol.name.lower():
        return None
    _, tord = _table_alias_map(ast)
    if len(tord) != 1 or tord[0] not in schema_idx["tables"]:
        return None
    pks = [cn for cn, ci in schema_idx["tables"][tord[0]]["columns"].items() if ci.get("is_pk")]
    if pks == [gcol.name.lower()]:
        return None
    new_ast = ast.copy()
    new_ast.args["group"].set("expressions", [scol.copy()])
    try:
        out = new_ast.sql(dialect="sqlite")
        if out and out != sql and len(out.encode("utf-8")) <= 16000:
            return out
    except Exception:
        return None
    return None


def repair_invalid_joins_via_fk_bfs(sql, schema_idx):
    """If a JOIN uses a non-FK invalid key (mismatched IDs or incompatible types),
    find a unique 1-hop or 2-hop FK path in the schema graph and repair the JOIN via AST."""
    ast = _safe_parse(sql)
    if not isinstance(ast, exp.Select):
        return None
    joins = ast.args.get("joins") or []
    if not joins:
        return None
    tables = schema_idx["tables"]
    fk_pairs = schema_idx["fk_pairs"]
    if not fk_pairs:
        return None

    # Build undirected FK adjacency: adj[t1] = list of (t2, c1_real, c2_real)
    adj = {}
    seen_edges = set()
    for (t1, c1), (t2, c2) in sorted(fk_pairs):  # sorted: set order varies with PYTHONHASHSEED
        if t1 == t2:
            continue
        ekey = (t1, c1, t2, c2)
        if ekey in seen_edges:
            continue
        seen_edges.add(ekey)
        c1_real = tables.get(t1, {}).get("columns", {}).get(c1, {}).get("name", c1)
        c2_real = tables.get(t2, {}).get("columns", {}).get(c2, {}).get("name", c2)
        adj.setdefault(t1, []).append((t2, c1_real, c2_real))

    new_ast = ast.copy()
    alias_map, existing_tbls = _table_alias_map(new_ast)
    existing_set = set(existing_tbls)
    new_joins = []
    changed = False

    for join in list(new_ast.args.get("joins") or []):
        on_expr = join.args.get("on")
        repaired_here = False
        if on_expr is not None and isinstance(on_expr, exp.EQ):
            if isinstance(on_expr.this, exp.Column) and isinstance(on_expr.expression, exp.Column):
                c1_node, c2_node = on_expr.this, on_expr.expression
                t1 = alias_map.get(c1_node.table.lower()) if c1_node.table else None
                t2 = alias_map.get(c2_node.table.lower()) if c2_node.table else None
                if t1 and t2 and t1 != t2:
                    col1, col2 = c1_node.name.lower(), c2_node.name.lower()
                    is_fk = ((t1, col1), (t2, col2)) in fk_pairs
                    info1 = tables.get(t1, {}).get("columns", {}).get(col1)
                    info2 = tables.get(t2, {}).get("columns", {}).get(col2)
                    bad_type = info1 and info2 and not _types_compatible(info1["type"], info2["type"])
                    bad_id = (not is_fk) and col1 != col2 and col1.endswith("id") and col2.endswith("id")
                    if bad_type or bad_id:
                        # 1-hop direct FK edge
                        direct = [(k1, k2) for (nb, k1, k2) in adj.get(t1, []) if nb == t2]
                        if len(direct) == 1:
                            k1, k2 = direct[0]
                            c1_node.set("this", exp.to_identifier(k1))
                            c2_node.set("this", exp.to_identifier(k2))
                            new_joins.append(join)
                            repaired_here = True
                            changed = True
                        elif len(direct) == 0:
                            # 2-hop bridge table search (bridge must not already be in query)
                            paths = []
                            for mid, k1, mk1 in adj.get(t1, []):
                                if mid in existing_set:
                                    continue
                                for nb, mk2, k2 in adj.get(mid, []):
                                    if nb == t2:
                                        paths.append((mid, k1, mk1, mk2, k2))
                            # Prefer unique bridge table (dedup by bridge name)
                            unique_bridges = {p[0] for p in paths}
                            if len(unique_bridges) == 1:
                                mid, k1, mk1, mk2, k2 = paths[0]
                                mid_real = tables[mid]["name"]
                                bridge_alias = "_fk_b"
                                # Determine which side (c1_node or c2_node) is the already-present table vs newly joined table
                                joined_tbl = join.this.name.lower() if isinstance(join.this, exp.Table) else t2
                                if joined_tbl == t1:
                                    # Swap roles so ref_prev is t2 and ref_curr is t1
                                    ref_prev, ref_curr = c2_node.table, c1_node.table
                                    prev_col, mid_prev_col, mid_curr_col, curr_col = k2, mk2, mk1, k1
                                else:
                                    ref_prev, ref_curr = c1_node.table, c2_node.table
                                    prev_col, mid_prev_col, mid_curr_col, curr_col = k1, mk1, mk2, k2
                                bridge_join = exp.Join(
                                    this=exp.Table(this=exp.to_identifier(mid_real), alias=exp.TableAlias(this=exp.to_identifier(bridge_alias))),
                                    on=exp.EQ(
                                        this=exp.Column(this=exp.to_identifier(prev_col), table=exp.to_identifier(ref_prev)),
                                        expression=exp.Column(this=exp.to_identifier(mid_prev_col), table=exp.to_identifier(bridge_alias)),
                                    ),
                                )
                                join.set(
                                    "on",
                                    exp.EQ(
                                        this=exp.Column(this=exp.to_identifier(mid_curr_col), table=exp.to_identifier(bridge_alias)),
                                        expression=exp.Column(this=exp.to_identifier(curr_col), table=exp.to_identifier(ref_curr)),
                                    ),
                                )
                                new_joins.append(bridge_join)
                                new_joins.append(join)
                                existing_set.add(mid)
                                repaired_here = True
                                changed = True
        if not repaired_here:
            new_joins.append(join)

    if changed:
        new_ast.set("joins", new_joins)
        try:
            out = new_ast.sql(dialect="sqlite")
            if out and out != sql and len(out.encode("utf-8")) <= 16000:
                return out
        except Exception:
            return None
    return None


def _types_compatible(t1, t2):
    """Check if two SQLite column type strings are plausibly join-compatible."""
    if not t1 or not t2:
        return True
    def kind(t):
        t = t.upper()
        if any(k in t for k in ("INT", "NUM", "REAL", "FLOA", "DOUB", "DEC")):
            return "NUM"
        if any(k in t for k in ("CHAR", "TEXT", "CLOB", "STR", "VAR")):
            return "TEXT"
        if "DATE" in t or "TIME" in t:
            return "DATE"
        return "OTHER"
    k1, k2 = kind(t1), kind(t2)
    if "OTHER" in (k1, k2):
        return True
    return k1 == k2


def audit_sql(sql, schema_idx, question, example, ordered, feedback=None, probed_values=None, probed_complete=None):
    """Compute general structural audit flags and penalty/bonus score for a SQL query."""
    flags = []
    score = 0.0
    ast = _safe_parse(sql)
    if ast is None:
        return {"score": -50.0, "flags": ["parse_error"]}

    tables = schema_idx["tables"]
    fk_pairs = schema_idx["fk_pairs"]
    q_low = question.lower()
    complete_cols = {col.lower() for (_, col) in (probed_complete or set())}

    # 0. Check probed DB values for hallucinated string literals (not in question, not in DB,
    # while an actual DB value IS mentioned in the question — e.g. '07:00' vs 'Morning'),
    # plus missing enum literals in multi-literal IN / OR filters when complete domain is known.
    if probed_values:
        col_vals = {}
        for (_, col), vals in probed_values.items():
            clean = [str(v) for v in vals if v is not None]
            if clean:
                col_vals[col.lower()] = clean
        multi_str_lits = {}
        for node in ast.walk():
            if isinstance(node, (exp.EQ, exp.NEQ)):
                left, right = node.this, node.expression
                if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
                    c_low = left.name.lower()
                    lit = right.this
                    multi_str_lits.setdefault(c_low, set()).add(lit)
                    vals = col_vals.get(c_low)
                    if vals and lit not in vals and lit.lower() not in q_low:
                        if any(v.lower() in q_low for v in vals):
                            flags.append(f"hallucinated_literal:{c_low}={lit}")
                            score -= 15.0
            elif isinstance(node, exp.In) and isinstance(node.this, exp.Column):
                c_low = node.this.name.lower()
                vals = col_vals.get(c_low)
                for e in node.expressions or []:
                    if isinstance(e, exp.Literal) and e.is_string:
                        lit = e.this
                        multi_str_lits.setdefault(c_low, set()).add(lit)
                if vals and any(v.lower() in q_low for v in vals):
                    for e in node.expressions or []:
                        if isinstance(e, exp.Literal) and e.is_string:
                            lit = e.this
                            if lit not in vals and lit.lower() not in q_low:
                                flags.append(f"hallucinated_literal:{c_low}={lit}")
                                score -= 15.0
                                break
        if complete_cols:
            for c_low, lits in multi_str_lits.items():
                if len(lits) >= 2 and c_low in complete_cols:
                    vals = col_vals.get(c_low)
                    if vals:
                        missing = [l for l in sorted(lits) if l not in vals]
                        if missing:
                            flags.append(f"missing_enum_literal:{c_low}={missing[0]}")
                            score -= 12.0

    # 1. Inspect JOIN predicates for invalid join keys (non-FK + different column names or incompatible types)
    for sel in ast.find_all(exp.Select):
        alias_map, _ = _table_alias_map(sel)
        for join in sel.args.get("joins") or []:
            on_expr = join.args.get("on")
            if on_expr is None:
                continue
            for eq in on_expr.find_all(exp.EQ):
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                    c1, c2 = eq.this, eq.expression
                    t1 = alias_map.get(c1.table.lower()) if c1.table else None
                    t2 = alias_map.get(c2.table.lower()) if c2.table else None
                    if not t1 or not t2:
                        continue
                    col1, col2 = c1.name.lower(), c2.name.lower()
                    if t1 == t2 and col1 == col2:
                        flags.append(f"tautology_join:{t1}.{col1}")
                        score -= 25.0
                        continue
                    if t1 == t2:
                        continue
                    is_fk = ((t1, col1), (t2, col2)) in fk_pairs
                    if not is_fk:
                        info1 = tables.get(t1, {}).get("columns", {}).get(col1)
                        info2 = tables.get(t2, {}).get("columns", {}).get(col2)
                        if info1 and info2 and not _types_compatible(info1["type"], info2["type"]):
                            flags.append(f"type_mismatch_join:{t1}.{col1}={t2}.{col2}")
                            score -= 25.0
                        elif col1 != col2:
                            # Joining two differently-named ID columns without an FK (e.g., product_id = order_id)
                            if col1.endswith("id") and col2.endswith("id"):
                                flags.append(f"non_fk_id_join:{t1}.{col1}={t2}.{col2}")
                                score -= 20.0
                            else:
                                flags.append(f"non_fk_join:{t1}.{col1}={t2}.{col2}")
                                score -= 6.0

        # 2. Check for leaf joined tables that are never referenced outside their own JOIN ON
        joins = sel.args.get("joins") or []
        if joins:
            # Count references to each table alias outside JOIN ON clauses
            non_join_refs = Counter()
            for part_name in ("expressions", "where", "group", "having", "order"):
                part = sel.args.get(part_name)
                nodes = part if isinstance(part, list) else ([part] if part is not None else [])
                for node in nodes:
                    for col in node.find_all(exp.Column):
                        if col.table:
                            t_resolved = alias_map.get(col.table.lower())
                            if t_resolved:
                                non_join_refs[t_resolved] += 1
            # Also count references in JOIN ON to detect bridge tables (degree >= 2)
            join_degree = Counter()
            for join in joins:
                on_expr = join.args.get("on")
                if on_expr:
                    seen_in_on = set()
                    for col in on_expr.find_all(exp.Column):
                        if col.table:
                            t_res = alias_map.get(col.table.lower())
                            if t_res:
                                seen_in_on.add(t_res)
                    for t_res in seen_in_on:
                        join_degree[t_res] += 1
            # Any joined table with degree == 1 and 0 non-join refs (and not mentioned in question) is likely extraneous
            for join in joins:
                if isinstance(join.this, exp.Table):
                    jt = join.this.name.lower()
                    if join_degree[jt] <= 1 and non_join_refs[jt] == 0:
                        # Check if query has unqualified columns that belong to jt
                        unqual_belongs = False
                        for part_name in ("expressions", "where", "group", "having", "order"):
                            part = sel.args.get(part_name)
                            nodes = part if isinstance(part, list) else ([part] if part is not None else [])
                            for node in nodes:
                                for col in node.find_all(exp.Column):
                                    if not col.table and col.name.lower() in tables.get(jt, {}).get("columns", {}):
                                        unqual_belongs = True
                        if not unqual_belongs:
                            flags.append(f"unneeded_join:{jt}")
                            score -= 5.0

    # 2b. Detect correlated-subquery missing-column bug in SQLite:
    # e.g. WHERE architect_id IN (SELECT architect_id FROM architect ...) when architect has no architect_id!
    for subq in ast.find_all(exp.Subquery):
        inner = subq.this
        if isinstance(inner, exp.Select):
            sub_alias_map, sub_tbls = _table_alias_map(inner)
            if sub_tbls:
                sub_valid_cols = set()
                for st in sub_tbls:
                    if st in tables:
                        sub_valid_cols.update(tables[st]["columns"].keys())
                if sub_valid_cols:
                    for expr in inner.expressions:
                        col_node = expr.this if isinstance(expr, exp.Alias) else expr
                        if isinstance(col_node, exp.Column) and not col_node.table:
                            if col_node.name.lower() not in sub_valid_cols:
                                flags.append(f"correlated_missing_col:{col_node.name}")
                                score -= 25.0

    # 2c. Detect non-FK ID comparison across tables in WHERE col1 IN/= (SELECT col2 FROM tbl2 ...)
    fk_cols_set = {a for a, _ in fk_pairs}
    def _is_id_or_key(t_name, c_name):
        if c_name == "id" or c_name.endswith("_id"):
            return True
        if (t_name, c_name) in fk_cols_set:
            return True
        cinfo = tables.get(t_name, {}).get("columns", {}).get(c_name)
        return bool(cinfo and cinfo.get("is_pk"))

    def _resolve_col_tbl(col, amap, tord):
        if col.table:
            return amap.get(col.table.lower())
        c_low = col.name.lower()
        cands = [t for t in tord if t in tables and c_low in tables[t]["columns"]]
        return cands[0] if len(cands) == 1 else None

    for sel in ast.find_all(exp.Select):
        where = sel.args.get("where")
        if where is None:
            continue
        amap, tord = _table_alias_map(sel)
        for node in where.walk():
            outer_col = None
            subq_sel = None
            if isinstance(node, exp.In) and isinstance(node.this, exp.Column):
                q = node.args.get("query")
                if isinstance(q, exp.Subquery) and isinstance(q.this, exp.Select):
                    outer_col, subq_sel = node.this, q.this
            elif isinstance(node, (exp.EQ, exp.NEQ)):
                if isinstance(node.this, exp.Column) and isinstance(node.expression, exp.Subquery) and isinstance(node.expression.this, exp.Select):
                    outer_col, subq_sel = node.this, node.expression.this
            if outer_col is None or subq_sel is None or len(subq_sel.expressions) != 1:
                continue
            in_expr = subq_sel.expressions[0]
            if isinstance(in_expr, exp.Alias):
                in_expr = in_expr.this
            if not isinstance(in_expr, exp.Column):
                continue
            t1 = _resolve_col_tbl(outer_col, amap, tord)
            in_amap, in_tord = _table_alias_map(subq_sel)
            t2 = _resolve_col_tbl(in_expr, in_amap, in_tord)
            if not t1 or not t2 or t1 == t2:
                continue
            c1, c2 = outer_col.name.lower(), in_expr.name.lower()
            if c1 != c2 and _is_id_or_key(t1, c1) and _is_id_or_key(t2, c2):
                if ((t1, c1), (t2, c2)) not in fk_pairs:
                    flags.append(f"non_fk_id_subquery:{t1}.{c1}={t2}.{c2}")
                    score -= 20.0

    # 3. Ordered consistency & alphabetical-by-ID check
    has_order = ast.args.get("order") is not None
    has_limit = ast.args.get("limit") is not None
    if ordered and not has_order:
        flags.append("missing_order_by")
        score -= 12.0
    if not ordered and has_limit:
        flags.append("unexpected_limit")
        score -= 15.0
    if has_order and "alphabetical" in q_low:
        order_node = ast.args.get("order")
        alias_map, tbl_order = _table_alias_map(ast) if isinstance(ast, exp.Select) else ({}, [])
        for col in order_node.find_all(exp.Column):
            c_low = col.name.lower()
            t_low = alias_map.get(col.table.lower()) if col.table else None
            if t_low is None:
                matches = [t for t in tbl_order if t in tables and c_low in tables[t]["columns"]]
                t_low = matches[0] if len(matches) == 1 else None
            col_type = tables.get(t_low, {}).get("columns", {}).get(c_low, {}).get("type", "") if t_low else ""
            if c_low.endswith("_id") or c_low == "id" or any(k in col_type for k in ("INT", "NUM", "REAL")):
                flags.append(f"alphabetical_order_by_id:{c_low}")
                score -= 10.0
                break

    # 3b. Scalar subquery with GROUP BY (SQLite anti-pattern)
    if isinstance(ast, exp.Select) and ast.args.get("where") is not None:
        for cmp_node in ast.args["where"].find_all((exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ)):
            for side in (cmp_node.this, cmp_node.expression):
                if isinstance(side, exp.Subquery) and isinstance(side.this, exp.Select):
                    if side.this.args.get("group") is not None and side.this.args.get("limit") is None:
                        flags.append("scalar_subquery_groupby")
                        score -= 10.0

    # 3c. Suspicious HAVING COUNT(...) >= N when question has no comparative phrasing (0/600 gold FP!)
    if not _COMP_HAVING_RE.search(question or ""):
        for sel in ast.find_all(exp.Select):
            hav = sel.args.get("having")
            if hav is not None:
                for gte in hav.find_all(exp.GTE):
                    if any(True for _ in gte.find_all(exp.Count)):
                        flags.append("suspicious_gte_having")
                        score -= 6.0
                        break

    # 4. Unrequested DISTINCT penalty
    if isinstance(ast, exp.Select) and ast.args.get("distinct") is not None:
        ex_cols_str = " ".join(str(c).lower() for c in example.get("columns", []))
        if ("distinct" not in q_low and "unique" not in q_low
                and "different" not in q_low and "distinct" not in ex_cols_str):
            flags.append("unrequested_distinct")
            score -= 2.5

    # 5. Column-name alignment with example["columns"] (tiny tie-breaker only; SQLite aliases are cosmetic)
    ex_cols = example.get("columns") or []
    if feedback and feedback.get("ok"):
        act_cols = feedback.get("columns") or []
        if len(act_cols) == len(ex_cols):
            matches = sum(
                _norm_col_name(a) == _norm_col_name(b)
                for a, b in zip(act_cols, ex_cols)
            )
            score += 0.03 * matches

    return {"score": score, "flags": flags}


def is_low_signal_example(example):
    """Return True when the public example cannot distinguish most broken queries."""
    rc = example.get("row_count", 0)
    rows = example.get("rows", [])
    if rc == 0:
        return True
    if rc == 1 and rows in ([[0]], [[None]]):
        return True
    return False


def semantic_sql_signature(sql, schema_idx=None):
    """AST-based alias- and inner-join-order-invariant SQL signature for cross-model consensus.

    Preserves string literal case, DISTINCT, LEFT/OUTER JOIN, ORDER BY direction, LIMIT,
    and set operations (EXCEPT/INTERSECT/UNION), while resolving table aliases (T1/t1/s -> table)
    and normalizing column aliases, identifier case, <> vs !=, and commutative '=' comparisons.
    """
    ast = _safe_parse(sql)
    if ast is None:
        s = re.sub(r"\s+", " ", (sql or "").strip()).rstrip(";").strip().lower()
        return s.replace('"', "'")

    tables_meta = schema_idx["tables"] if schema_idx else {}

    def _norm_node(node):
        if isinstance(node, exp.Union):
            kind = "UNION"
            if isinstance(node, exp.Except):
                kind = "EXCEPT"
            elif isinstance(node, exp.Intersect):
                kind = "INTERSECT"
            distinct = "ALL" if not node.args.get("distinct", True) else ""
            l = _norm_node(node.this)
            r = _norm_node(node.expression)
            if kind in ("UNION", "INTERSECT"):
                l, r = sorted([l, r])
            return f"({l} {kind}{distinct} {r})"
        if isinstance(node, exp.Subquery):
            return f"({_norm_node(node.this)})"
        if not isinstance(node, exp.Select):
            return re.sub(r"\s+", " ", node.sql(dialect="sqlite")).strip()

        sel = node.copy()
        alias_map, tbl_order = _table_alias_map(sel)

        def _resolve_col(col):
            c_low = col.name.lower()
            t_low = alias_map.get(col.table.lower()) if col.table else None
            if t_low is None and len(tbl_order) == 1:
                t_low = tbl_order[0]
            elif t_low is None and tables_meta:
                cands = [t for t in tbl_order if t in tables_meta and c_low in tables_meta[t]["columns"]]
                if len(cands) == 1:
                    t_low = cands[0]
            return f"{t_low}.{c_low}" if t_low else c_low

        def _fmt_expr(e):
            if e is None:
                return ""
            if not isinstance(e, exp.Expression):
                return str(e)
            if isinstance(e, exp.Alias):
                return _fmt_expr(e.this)
            if isinstance(e, exp.Paren):
                return _fmt_expr(e.this)
            if isinstance(e, exp.Column):
                return _resolve_col(e)
            if isinstance(e, exp.Literal):
                return repr(e.this) if e.is_string else str(e.this)
            if isinstance(e, exp.Star):
                return "*"
            if isinstance(e, exp.Distinct):
                return "DISTINCT(" + ",".join(_fmt_expr(x) for x in e.expressions) + ")"
            if isinstance(e, exp.Subquery):
                return _norm_node(e)
            if isinstance(e, exp.And):
                parts = []
                def _collect_and(n):
                    if isinstance(n, exp.And):
                        _collect_and(n.this); _collect_and(n.expression)
                    elif isinstance(n, exp.Paren):
                        _collect_and(n.this)
                    else:
                        parts.append(_fmt_expr(n))
                _collect_and(e)
                return "(" + " AND ".join(sorted(parts)) + ")"
            if isinstance(e, exp.Or):
                parts = []
                def _collect_or(n):
                    if isinstance(n, exp.Or):
                        _collect_or(n.this); _collect_or(n.expression)
                    elif isinstance(n, exp.Paren):
                        _collect_or(n.this)
                    else:
                        parts.append(_fmt_expr(n))
                _collect_or(e)
                return "(" + " OR ".join(sorted(parts)) + ")"
            if isinstance(e, exp.EQ):
                a, b = sorted([_fmt_expr(e.this), _fmt_expr(e.expression)])
                return f"({a}={b})"
            if isinstance(e, exp.NEQ):
                a, b = sorted([_fmt_expr(e.this), _fmt_expr(e.expression)])
                return f"({a}!={b})"
            if isinstance(e, exp.GT):
                return f"({_fmt_expr(e.this)}>{_fmt_expr(e.expression)})"
            if isinstance(e, exp.GTE):
                return f"({_fmt_expr(e.this)}>={_fmt_expr(e.expression)})"
            if isinstance(e, exp.LT):
                return f"({_fmt_expr(e.expression)}>{_fmt_expr(e.this)})"
            if isinstance(e, exp.LTE):
                return f"({_fmt_expr(e.expression)}>={_fmt_expr(e.this)})"
            if isinstance(e, exp.In):
                lhs = _fmt_expr(e.this)
                q = e.args.get("query")
                if q is not None:
                    return f"({lhs} IN {_norm_node(q)})"
                vals = sorted(_fmt_expr(x) for x in (e.expressions or []))
                return f"({lhs} IN ({','.join(vals)}))"
            if isinstance(e, exp.Not):
                return f"(NOT {_fmt_expr(e.this)})"
            if isinstance(e, exp.Ordered):
                d = "DESC" if e.args.get("desc") else "ASC"
                return f"{_fmt_expr(e.this)} {d}"
            if isinstance(e, exp.Func):
                fname = e.sql_name().upper()
                if isinstance(e, exp.Count) and isinstance(e.this, exp.Star):
                    return "COUNT(*)"
                args = []
                if e.this is not None:
                    args.append(_fmt_expr(e.this))
                for ex_arg in e.expressions or []:
                    args.append(_fmt_expr(ex_arg))
                return f"{fname}({','.join(args)})"
            cp = e.copy()
            for col in cp.find_all(exp.Column):
                resolved = _resolve_col(col)
                if "." in resolved:
                    t_r, c_r = resolved.split(".", 1)
                    col.set("table", exp.to_identifier(t_r))
                    col.set("this", exp.to_identifier(c_r))
                else:
                    col.set("this", exp.to_identifier(resolved))
            return re.sub(r"\s+", " ", cp.sql(dialect="sqlite")).strip()

        joins = sel.args.get("joins") or []
        has_outer = any((j.side or "").upper() in ("LEFT", "RIGHT", "FULL") for j in joins)
        join_ons = []
        for j in joins:
            if j.args.get("on") is not None:
                join_ons.append(_fmt_expr(j.args["on"]))
        if has_outer:
            j_desc = "|".join(
                f"{(j.side or 'INNER').upper()}:{j.this.name.lower() if isinstance(j.this, exp.Table) else _norm_node(j.this)}"
                for j in joins
            )
            from_sig = f"{tbl_order[0] if tbl_order else ''}|{j_desc}|ON:{'|'.join(join_ons)}"
        else:
            from_sig = f"T:{','.join(sorted(tbl_order))}|ON:{'&'.join(sorted(join_ons))}"

        sel_dist = "D:" if sel.args.get("distinct") is not None else ""
        proj = ",".join(_fmt_expr(e) for e in sel.expressions)
        wh = _fmt_expr(sel.args["where"].this) if sel.args.get("where") is not None else ""
        gb = ",".join(sorted(_fmt_expr(e) for e in sel.args["group"].expressions)) if sel.args.get("group") is not None else ""
        hv = _fmt_expr(sel.args["having"].this) if sel.args.get("having") is not None else ""
        ob = ",".join(_fmt_expr(e) for e in sel.args["order"].expressions) if sel.args.get("order") is not None else ""
        lm = _fmt_expr(sel.args["limit"].expression) if sel.args.get("limit") is not None else ""
        return f"SEL[{sel_dist}{proj}]|FROM[{from_sig}]|W[{wh}]|G[{gb}]|H[{hv}]|O[{ob}]|L[{lm}]"

    return _norm_node(ast)


def validate_sql_against_schema(sql, schema_idx):
    """Static local SQLite schema validator (zero tool calls; verified 0/600 gold FP, 100% error recall).

    Returns list of definite schema errors:
      - ('parse_error', 'unparseable')
      - ('no_such_table', table_name)
      - ('no_such_column', col_ref)
      - ('ambiguous_column', col_name)
    """
    ast = _safe_parse(sql)
    if ast is None:
        return [("parse_error", "unparseable")]
    tables = schema_idx["tables"]
    errors = []

    cte_names = set()
    for cte in ast.find_all(exp.CTE):
        if cte.alias:
            cte_names.add(cte.alias.lower())

    def check_select(sel, outer_cols):
        alias_map = {}
        real_tbls = []
        has_derived = False

        def handle_source(src):
            nonlocal has_derived
            if isinstance(src, exp.Table):
                t_low = src.name.lower()
                al = src.alias.lower() if src.alias else t_low
                if t_low in cte_names:
                    has_derived = True
                    return
                if t_low not in tables:
                    errors.append(("no_such_table", src.name))
                else:
                    alias_map[al] = t_low
                    alias_map[t_low] = t_low
                    real_tbls.append(t_low)
            elif isinstance(src, exp.Subquery):
                has_derived = True

        fr = sel.args.get("from")
        if fr is not None:
            handle_source(fr.this)
        for j in sel.args.get("joins") or []:
            handle_source(j.this)

        sel_aliases = set()
        for e in sel.expressions:
            if isinstance(e, exp.Alias) and e.alias:
                sel_aliases.add(e.alias.lower())

        local_cols = set()
        for t in real_tbls:
            local_cols.update(tables[t]["columns"].keys())
        all_visible_cols = local_cols | outer_cols

        def walk_own_columns(node, in_post_select=False):
            if node is None:
                return
            if isinstance(node, (exp.Select, exp.Union, exp.Subquery)):
                return
            if isinstance(node, exp.Column):
                if node.this and getattr(node.this, "quoted", False) and not node.table:
                    return
                c_low = node.name.lower()
                if node.table:
                    q_low = node.table.lower()
                    if has_derived and q_low not in alias_map:
                        return
                    if q_low in alias_map:
                        t_real = alias_map[q_low]
                        if c_low != "*" and c_low not in tables[t_real]["columns"]:
                            errors.append(("no_such_column", f"{node.table}.{node.name}"))
                    else:
                        if not outer_cols:
                            errors.append(("no_such_column", f"{node.table}.{node.name}"))
                else:
                    if has_derived:
                        return
                    if c_low == "*" or c_low in ("rowid", "_rowid_", "oid"):
                        return
                    if in_post_select and c_low in sel_aliases:
                        return
                    if real_tbls:
                        owners = [t for t in real_tbls if c_low in tables[t]["columns"]]
                        if len(owners) == 0:
                            if c_low not in all_visible_cols:
                                errors.append(("no_such_column", node.name))
                        elif len(owners) > 1 and not in_post_select:
                            has_using = any(j.args.get("using") for j in (sel.args.get("joins") or []))
                            if not has_using:
                                errors.append(("ambiguous_column", node.name))
                return
            for child in node.iter_expressions():
                walk_own_columns(child, in_post_select=in_post_select)

        for e in sel.expressions:
            walk_own_columns(e, in_post_select=False)
        for j in sel.args.get("joins") or []:
            walk_own_columns(j.args.get("on"), in_post_select=False)
        walk_own_columns(sel.args.get("where"), in_post_select=False)
        for part in ("group", "having", "order"):
            walk_own_columns(sel.args.get(part), in_post_select=True)

        def recurse_subqueries(node):
            if node is None:
                return
            if isinstance(node, exp.Select):
                check_select(node, all_visible_cols)
                return
            for child in node.iter_expressions():
                recurse_subqueries(child)

        for part_key, part_val in sel.args.items():
            if part_key in ("from", "joins"):
                items = part_val if isinstance(part_val, list) else ([part_val] if part_val is not None else [])
                for it in items:
                    if isinstance(it, exp.From) and isinstance(it.this, exp.Subquery):
                        recurse_subqueries(it.this)
                    elif isinstance(it, exp.Join):
                        if isinstance(it.this, exp.Subquery):
                            recurse_subqueries(it.this)
                        if it.args.get("on") is not None:
                            recurse_subqueries(it.args["on"])
            elif part_key in ("expressions", "where", "group", "having", "order"):
                items = part_val if isinstance(part_val, list) else ([part_val] if part_val is not None else [])
                for it in items:
                    recurse_subqueries(it)

    def walk_root(node):
        if isinstance(node, exp.Select):
            check_select(node, set())
        elif isinstance(node, exp.Union):
            walk_root(node.this)
            walk_root(node.expression)
        elif isinstance(node, exp.Subquery):
            walk_root(node.this)

    for cte in ast.find_all(exp.CTE):
        walk_root(cte.this)
    walk_root(ast)
    return errors


def synthetic_error_feedback(schema_errors):
    """Convert local schema validator errors into an OperationalError feedback dict for repair_execution_error/LLM."""
    if not schema_errors:
        return None
    kind, ref = schema_errors[0]
    if kind == "no_such_table":
        msg = f"no such table: {ref}"
    elif kind == "no_such_column":
        msg = f"no such column: {ref}"
    elif kind == "ambiguous_column":
        msg = f"ambiguous column name: {ref}"
    else:
        msg = f"SQL parse error: {ref}"
    return {"ok": False, "columns": [], "row_count": 0, "rows": [], "matches_example": False, "error": {"type": "OperationalError", "message": msg}}


def count_projected_columns(sql):
    """Return number of top-level projected columns, or None if SELECT * / unparseable."""
    ast = _safe_parse(sql)
    if ast is None:
        return None
    sel = ast
    while isinstance(sel, exp.Union):
        sel = sel.this
    if not isinstance(sel, exp.Select):
        return None
    for e in sel.expressions:
        if isinstance(e, exp.Star) or any(isinstance(n, exp.Star) for n in e.find_all(exp.Star) if not isinstance(n.parent, exp.Count)):
            return None
    return len(sel.expressions)


def has_rc1_fp_risk(sql, question, example):
    """Detect train-validated high-FP-risk SQL patterns on single-row (rc==1) public matches."""
    ast = _safe_parse(sql)
    if ast is None:
        return False
    q_low = (question or "").lower()
    ex_cols_str = " ".join(str(c).lower() for c in (example.get("columns") or []))
    ask_dist = any(w in q_low for w in ("distinct", "unique", "different")) or ("distinct" in ex_cols_str)
    if not ask_dist:
        if isinstance(ast, exp.Select) and ast.args.get("distinct") is not None:
            return True
        if any(isinstance(c.this, exp.Distinct) for c in ast.find_all(exp.Count)):
            return True
    # CAST inside SUM/ORDER BY (often wrong unit/type aggregation instead of COUNT(*))
    for cast_node in ast.find_all(exp.Cast):
        return True
    return False
