"""Finite Decimal DAG over the supplied display only. No I/O or financial defaults."""
from __future__ import annotations

import re
from copy import deepcopy
from .data import displayed_cells
from decimal import Decimal, Context, localcontext, ROUND_HALF_EVEN, Inexact, Rounded, Overflow, Underflow, Subnormal, InvalidOperation, DivisionByZero


class CalcError(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise CalcError(code)


def source_text(ref, view):
    require(isinstance(ref, dict), "source_not_visible")
    if ref.get("source_id") == "claim":
        require("cell_id" not in ref, "source_not_visible")
        text = view["statement"]
    else:
        source = next((s for s in view["sources"] if s["source_id"] == ref.get("source_id")), None)
        require(source is not None, "source_not_visible")
        if "cell_id" in ref:
            cell = next((c for c in displayed_cells(source) if c["cell_id"] == ref["cell_id"]), None)
            require(cell is not None, "source_not_visible")
            text = cell["text"]
        else:
            require("table_index" not in source.get("locator", {}), "table_cell_binding_required")
            text = source["text"]
    return text


def visible(ref, view):
    text = source_text(ref, view)
    a, b = ref.get("start"), ref.get("end")
    require(type(a) is int and type(b) is int and 0 <= a <= b <= len(text) and
            (a < b or "cell_id" in ref), "source_not_visible")
    return text[a:b]


def bind_reference(ref, view, *, purpose, text=None, text_field=None, literal_kind=None):
    """Resolve only a supplied frozen view; keep the model request and resolution separate.

    Literal text comes exclusively from its outer raw_text. Basis/shape text comes
    from ref.quote only when spans are absent; explicit legacy refs need no quote.
    visible stays strict and retains explicit empty-cell geometry for shapes.
    """
    record = {"purpose": purpose, "original_request": {"ref": deepcopy(ref)},
              "display_sha256": view.get("display_sha256"), "status": "error",
              "binding_mode": None, "resolved_ref": None}
    if text_field is not None:
        record["original_request"][text_field] = deepcopy(text)
    if literal_kind is not None:
        record["original_request"]["literal_kind"] = literal_kind
    try:
        require(isinstance(ref, dict) and isinstance(view.get("display_sha256"), str) and view["display_sha256"], "source_not_visible")
        if literal_kind is not None:
            require((ref.get("source_id") == "claim") == (literal_kind == "claim_literal"), "source_not_visible")
            require("quote" not in ref and "raw_text" not in ref, "conflicting_binding_text")
        else:
            require("raw_text" not in ref, "conflicting_binding_text")
            if text_field is None and "quote" in ref:
                text, text_field = ref["quote"], "quote"
        require(purpose != "citation" or ref.get("source_id") != "claim", "claim_not_report_citation")
        supplied = ("start" in ref, "end" in ref)
        if supplied == (True, True):
            record["binding_mode"] = "explicit_span"
            raw = visible(ref, view)  # Do not match or repair an explicit wrong span.
            if text_field is not None:
                require(isinstance(text, str) and raw == text, "raw_text_mismatch" if literal_kind else "quote_mismatch")
            require(bool(raw) or purpose == "shape", "empty_binding_text")
            resolved = {k: ref[k] for k in ("source_id", "cell_id", "start", "end") if k in ref}
        elif supplied == (False, False):
            record["binding_mode"] = "unique_exact_text"
            require(isinstance(text, str) and bool(text), "empty_binding_text")
            target = source_text(ref, view)
            first = target.find(text)
            require(first >= 0, "binding_no_match")
            require(target.find(text, first + 1) < 0, "binding_ambiguous_match")
            resolved = {k: ref[k] for k in ("source_id", "cell_id") if k in ref}
            resolved.update(start=first, end=first + len(text))
            require(visible(resolved, view) == text, "source_not_visible")
            raw = text
        else:
            raise CalcError("partial_binding_span")
        record.update(status="ok", resolved_ref=resolved, resolved_text=raw)
    except (CalcError, KeyError, TypeError, ValueError) as e:
        record["error"] = str(e)
    return record


def parse_number(raw, rule):
    require(isinstance(raw, str), "not_numeric")
    normalized = raw.strip().translate(str.maketrans({"−": "-", "－": "-", "＋": "+"}))
    # Only outer sign/currency/percent whitespace may be removed.
    match = re.fullmatch(r"([+-]?)\s*([$£€¥]?)\s*([+-]?)\s*(.*?)\s*(%?)", normalized)
    require(match is not None, "not_numeric")
    sign1, currency, sign2, core, percent = match.groups()
    require(not (sign1 and sign2), "parse_rule_violation")
    require(len(core) <= 128, "numeric_range_error")
    require(rule in ("plain_decimal_dot", "grouped_comma_decimal_dot"), "parse_rule_violation")
    if "," in core:
        require(rule == "grouped_comma_decimal_dot" and re.fullmatch(
            r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", core), "parse_rule_violation")
    core = (sign1 or sign2) + core.replace(",", "")
    require(len(core) <= 128 and re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", core), "not_numeric")
    if "e" in core.lower():
        require(abs(int(core.lower().split("e")[1])) <= 1000, "numeric_range_error")
    value = Decimal(core)
    return value, {"original": raw, "core": core, "currency_symbol": currency or None,
                   "explicit_percent": bool(percent), "rule": rule,
                   "normalization": "outer whitespace/sign/currency/percent; comma grouping only when selected"}


def decimal_string(value):
    require(isinstance(value, str) and len(value) <= 256 and re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value), "decimal_mismatch")
    if "e" in value.lower():
        require(abs(int(value.lower().split("e")[1])) <= 1000, "decimal_mismatch")
    return Decimal(value)


def accounting_shape(node, literal, view):
    require(literal.get("kind") in ("report_literal", "claim_literal"), "invalid_interpretation_shape")
    refs = node.get("shape", [])
    require(refs and isinstance(node.get("reason"), str) and node["reason"].strip(), "invalid_interpretation_shape")
    parts = [visible(ref, view) for ref in refs]
    sources = {s["source_id"]: s for s in view["sources"]}

    def position(ref):
        # Resolve only already displayed coordinates; aliases do not define geometry.
        if ref["source_id"] == "claim":
            require("cell_id" not in ref, "invalid_interpretation_shape")
            return ("claim",), None, ref["start"], ref["end"]
        source = sources[ref["source_id"]]
        loc = source.get("locator", {})
        require(all(source.get(k) is not None for k in ("report", "report_sha256", "context_id")), "invalid_interpretation_shape")
        identity = (source["report"], source["report_sha256"], source["context_id"])
        if "cell_id" in ref:
            require(type(loc.get("table_index")) is int and type(loc.get("html_entry")) is int, "invalid_interpretation_shape")
            cell = next(c for c in displayed_cells(source) if c["cell_id"] == ref["cell_id"])
            return identity + (loc["html_entry"], loc["table_index"], cell["row"]), cell["cell_id"], ref["start"], ref["end"]
        require(type(loc.get("start")) is int and type(loc.get("end")) is int and
                loc["end"] - loc["start"] == len(source["text"]), "invalid_interpretation_shape")
        return identity, None, loc["start"] + ref["start"], loc["start"] + ref["end"]

    literal_position = position(literal["ref"])
    positions = [position(r) for r in refs]
    identity = literal_position[0]
    require(all(p[0] == identity for p in positions), "invalid_interpretation_shape")
    require(len(set(positions)) == len(positions), "invalid_interpretation_shape")
    if literal_position[1] is None:
        require(all(p[1] is None for p in positions) and
                all(a[3] == b[2] for a, b in zip(positions, positions[1:])) and
                positions[0][2] <= literal_position[2] < literal_position[3] <= positions[-1][3], "invalid_interpretation_shape")
    else:
        # Every production displayed table row retains all its physical cells.
        # Deduplicate overlapping windows, rejecting conflicting cell identities.
        row_cells = {}
        for source in view["sources"]:
            loc = source.get("locator", {})
            table_identity = (source.get("report"), source.get("report_sha256"), source.get("context_id"),
                              loc.get("html_entry"), loc.get("table_index"))
            if table_identity != identity[:-1]:
                continue
            for cell in displayed_cells(source):
                if cell["row"] == identity[-1]:
                    previous = row_cells.setdefault(cell["cell_id"], cell)
                    require(previous == cell, "invalid_interpretation_shape")
        cells = sorted(row_cells.values(), key=lambda c: c["column"])
        require(len({c["column"] for c in cells}) == len(cells), "invalid_interpretation_shape")
        ordinals = {}
        for cell in cells:
            match = re.fullmatch(r"h(\d+)\.t(\d+)\.r(\d+)\.c(\d+)", cell["cell_id"])
            require(match is not None and tuple(map(int, match.groups()[:3])) == identity[-3:], "invalid_interpretation_shape")
            ordinals[cell["cell_id"]] = int(match.group(4))
        order = {c["cell_id"]: i for i, c in enumerate(cells)}
        require(all(p[1] in order for p in positions), "invalid_interpretation_shape")
        for a, b in zip(positions, positions[1:]):
            if a[1] == b[1]:
                require(a[3] == b[2], "invalid_interpretation_shape")
            else:
                require(order[b[1]] == order[a[1]] + 1 and ordinals[b[1]] == ordinals[a[1]] + 1 and
                        a[3] == len(row_cells[a[1]]["text"]) and b[2] == 0,
                        "invalid_interpretation_shape")
        covered = [p for p in positions if p[1] == literal_position[1]]
        require(covered and covered[0][2] <= literal_position[2] < literal_position[3] <= covered[-1][3], "invalid_interpretation_shape")
    combined = "".join(parts)
    require(re.fullmatch(r"\s*\(\s*(?:[$£€¥]\s*)?" + re.escape(literal["raw_text"].strip()) + r"\s*%?\s*\)\s*", combined), "invalid_interpretation_shape")
    # Reject a second currency/percent sign even if one was already in the literal.
    try:
        parse_number(combined.strip()[1:-1], literal["parse_rule"])
    except CalcError:
        raise CalcError("invalid_interpretation_shape") from None
    return {"shape_refs": refs, "shape_text": combined, "reason": node["reason"]}


def calculate(plan, view):
    if plan is None:
        return {"outputs": [], "nodes": [], "bindings": [], "status": "no_calculation"}
    requested = plan.get("outputs", []) if isinstance(plan, dict) else []

    def batch_error(code):
        return {"status": "error", "error": code, "display_sha256": view.get("display_sha256"),
                "outputs": [{"id": i, "status": "error", "error": code, "value": None,
                             "sources": [], "precision_flags": [], "trace": {"stage": "static_batch"}}
                            for i in requested] if isinstance(requested, list) else [], "nodes": [], "bindings": [], "operation_units": 0}
    try:
        require(isinstance(plan, dict), "invalid_graph")
        require(plan.get("display_sha256") == view["display_sha256"], "source_not_visible")
        leaves, nodes, outputs = plan["leaves"], plan["nodes"], plan["outputs"]
        require(isinstance(outputs, list) and 1 <= len(outputs) <= 16, "budget_exceeded")
        require(isinstance(leaves, list) and isinstance(nodes, list), "invalid_graph")
        all_items = leaves + nodes
        require(len(all_items) <= 2000, "budget_exceeded")
        require(all(isinstance(x, dict) and isinstance(x.get("id"), str) for x in all_items) and
                all(isinstance(i, str) for i in outputs), "invalid_graph")
        by_id = {x["id"]: x for x in all_items}
        require(len(by_id) == len(all_items), "invalid_graph")
        leaf_ids = {x["id"] for x in leaves}
        allowed = {"add", "subtract", "multiply", "divide", "ratio", "sum", "min", "max", "abs", "negate",
                   "pow_int", "count_items", "mean", "accounting_negative", "percent_to_ratio", "ratio_to_percent", "unit_scale10"}
        visiting, done, static_errors = [], set(), {}
        costs = {}

        def closure(identifier):
            if identifier not in by_id:
                return set()
            if identifier in visiting:
                for cycle_id in visiting[visiting.index(identifier):]:
                    static_errors[cycle_id] = "cycle"
                return {identifier}
            if identifier in done:
                return costs[identifier][1]
            visiting.append(identifier)
            item = by_id[identifier]
            scope = {identifier}
            cost = 0
            if identifier not in leaf_ids:
                op = item.get("op")
                if op not in allowed:
                    static_errors[identifier] = "unknown_operation"
                args = item.get("inputs", [])
                if not isinstance(args, list) or not 1 <= len(args) <= 51 or any(not isinstance(a, str) for a in args):
                    static_errors[identifier] = "invalid_graph"
                    args = []
                if op in {"add", "subtract", "multiply", "divide", "ratio"}:
                    if len(args) != 2: static_errors[identifier] = "invalid_graph"
                elif op not in {"sum", "min", "max", "mean", "count_items"}:
                    if op in allowed and len(args) != 1: static_errors[identifier] = "invalid_graph"
                for arg in args:
                    if arg not in by_id:
                        static_errors.setdefault(identifier, "invalid_graph")
                    scope |= closure(arg)
                if op in {"sum", "min", "max", "mean"}:
                    cost = max(1, len(args) - 1) + (op == "mean")
                elif op == "count_items":
                    cost = max(1, len(args))
                elif op == "unit_scale10":
                    cost = 2
                else:
                    cost = 1
                if op == "pow_int" and item.get("parameter_kind") == "source_integer":
                    exponent_ref = item.get("exponent_ref")
                    if not isinstance(exponent_ref, str) or exponent_ref not in by_id:
                        static_errors.setdefault(identifier, "invalid_parameter")
                    else:
                        scope |= closure(exponent_ref)
            visiting.pop()
            done.add(identifier)
            costs[identifier] = cost, scope
            return scope

        reachable = set()
        output_errors = {}
        for output in outputs:
            scope = closure(output)
            reachable |= scope
            if output not in by_id:
                output_errors[output] = "invalid_graph"
            elif sum(costs.get(i, (0,))[0] for i in scope) > 50:
                output_errors[output] = "budget_exceeded"
        require(reachable == set(by_id), "invalid_graph")
        require(sum(costs[i][0] for i in reachable) <= 800, "budget_exceeded")
    except (CalcError, KeyError, TypeError, RecursionError) as e:
        return batch_error("invalid_graph" if isinstance(e, RecursionError) else str(e))
    # The original plan/by_id are never rewritten. Bind each reference once even if
    # another dependency later fails, retaining failures and independent branches.
    resolved_items = deepcopy(by_id)
    bindings, binding_errors = [], {}
    for identifier, original in by_id.items():
        item = resolved_items[identifier]
        if identifier in leaf_ids and original.get("kind") in ("report_literal", "claim_literal"):
            binding = bind_reference(original.get("ref"), view, purpose="literal", text=original.get("raw_text"),
                                     text_field="raw_text", literal_kind=original["kind"])
            binding["path"] = ["leaves", identifier, "ref"]
            bindings.append(binding)
            if binding["status"] == "ok": item["ref"] = binding["resolved_ref"]
            else: binding_errors[identifier] = binding["error"]
        if identifier not in leaf_ids:
            for field in ("basis", "shape"):
                refs = original.get(field, [])
                if not isinstance(refs, list):
                    binding_errors[identifier] = "invalid_interpretation_shape" if field == "shape" else "source_not_visible"
                    continue
                for index, ref in enumerate(refs):
                    binding = bind_reference(ref, view, purpose=field)
                    binding["path"] = ["nodes", identifier, field, index]
                    bindings.append(binding)
                    if binding["status"] == "ok": item[field][index] = binding["resolved_ref"]
                    else: binding_errors.setdefault(identifier, binding["error"])
    results = {}

    def execute(identifier):
        if identifier in results:
            return results[identifier]
        item = resolved_items.get(identifier, {})
        result = {"id": identifier, "status": "ok", "value": None, "sources": [],
                  "precision_flags": [], "trace": {}, "math_only": False}
        try:
            if identifier in output_errors or identifier in static_errors:
                result["trace"] = {"stage": "static_node", "parameters": item}
                raise CalcError(output_errors.get(identifier) or static_errors[identifier])
            require(identifier in by_id, "invalid_graph")
            if identifier in binding_errors:
                raise CalcError(binding_errors[identifier])
            if identifier in leaf_ids:
                kind = item.get("kind")
                if kind == "math_constant":
                    require(item.get("constant") in {"ZERO", "ONE"}, "unsupported_constant")
                    value = Decimal(0 if item["constant"] == "ZERO" else 1)
                    result["math_only"] = True
                    result["trace"] = {"constant": item["constant"]}
                else:
                    require(kind in {"report_literal", "claim_literal"}, "unsupported_constant")
                    require((item["ref"].get("source_id") == "claim") == (kind == "claim_literal"), "source_not_visible")
                    raw = visible(item["ref"], view)
                    require(raw == item["raw_text"], "raw_text_mismatch")
                    value, trace = parse_number(raw, item["parse_rule"])
                    require(value == decimal_string(item["decimal_value"]), "decimal_mismatch")
                    result["trace"] = trace
                    result["sources"] = [{"kind": kind, "ref": item["ref"], "raw_text": raw}]
                    result["validation"] = "source_and_parse_valid"
            else:
                deps = [execute(i) for i in item["inputs"]]
                require(all(d["status"] == "ok" for d in deps), "dependency_error")
                args = [Decimal(d["value"]) for d in deps]
                result["sources"] = [s for d in deps for s in d["sources"]]
                result["math_only"] = all(d["math_only"] for d in deps)
                result["trace"] = {"operation": item["op"], "inputs": item["inputs"], "parameters": by_id[identifier]}
                context = Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=-10000, Emax=10000, clamp=0)
                for signal in context.traps:
                    context.traps[signal] = False
                with localcontext(context) as ctx:
                    ctx.clear_flags()
                    op = item["op"]
                    if op == "add": value = args[0] + args[1]
                    elif op == "subtract": value = args[0] - args[1]
                    elif op == "multiply": value = args[0] * args[1]
                    elif op in {"divide", "ratio"}: value = args[0] / args[1]
                    elif op == "sum": value = sum(args[1:], args[0])
                    elif op == "min": value = min(args)
                    elif op == "max": value = max(args)
                    elif op == "abs": value = abs(args[0])
                    elif op == "negate":
                        value = -args[0]
                        require(item.get("reason"), "invalid_parameter")
                    elif op == "count_items": value = Decimal(len(args))
                    elif op == "mean": value = sum(args[1:], args[0]) / Decimal(len(args))
                    elif op == "accounting_negative":
                        require(args[0] >= 0 and not deps[0].get("trace", {}).get("core", "").startswith("-"), "invalid_interpretation_shape")
                        result["trace"]["interpretation"] = accounting_shape(item, resolved_items[item["inputs"][0]], view)
                        value = -args[0]
                    elif op in {"percent_to_ratio", "ratio_to_percent", "unit_scale10"}:
                        require(isinstance(item.get("reason"), str) and item["reason"].strip(), "invalid_parameter")
                        if op in {"percent_to_ratio", "unit_scale10"}:
                            basis = item.get("basis", [])
                            require(basis, "source_not_visible")
                            result["trace"]["basis_text"] = [visible(ref, view) for ref in basis]
                            if op == "percent_to_ratio":
                                require(any(re.search(r"%|percent|百分", text, re.I) for text in result["trace"]["basis_text"]), "invalid_parameter")
                            result["sources"].extend({"kind": "interpretation_basis", "ref": ref} for ref in basis)
                        if op == "percent_to_ratio": value = args[0] / Decimal(100)
                        elif op == "ratio_to_percent": value = args[0] * Decimal(100)
                        else:
                            e = item.get("exponent")
                            require(type(e) is int and -12 <= e <= 12 and item.get("original_unit") and item.get("target_unit"), "invalid_parameter")
                            value = args[0] * Decimal(10) ** e
                    elif op == "pow_int":
                        n = item.get("exponent")
                        require(type(n) is int and -1000 <= n <= 1000, "invalid_parameter")
                        kind = item.get("parameter_kind")
                        require(kind in {"formal_integer", "source_integer"} and item.get("reason"), "invalid_parameter")
                        if kind == "source_integer":
                            e = execute(item["exponent_ref"])
                            require(item["exponent_ref"] in leaf_ids and by_id[item["exponent_ref"]].get("kind") in {"report_literal", "claim_literal"}, "invalid_parameter")
                            require(e["status"] == "ok" and Decimal(e["value"]) == n, "invalid_parameter")
                            result["sources"].extend(e["sources"])
                        require(not (args[0] == 0 and n <= 0), "invalid_numeric_operation")
                        value = args[0] ** n
                    value = +value  # Apply context also to selection and one-item reductions.
                    if ctx.flags[DivisionByZero]: raise CalcError("division_by_zero")
                    if ctx.flags[InvalidOperation]: raise CalcError("invalid_numeric_operation")
                    if any(ctx.flags[x] for x in (Overflow, Underflow, Subnormal)):
                        raise CalcError("numeric_range_error")
                    result["precision_flags"] = [x.__name__ for x in (Inexact, Rounded) if ctx.flags[x]]
                require(value.is_finite() and (value == 0 or abs(value.adjusted()) <= 10000), "numeric_range_error")
            result["value"] = str(value)
        except (CalcError, KeyError, TypeError, ValueError) as e:
            result["status"], result["error"] = "error", str(e)
        results[identifier] = result
        return result

    returned = [execute(i) for i in outputs]
    failed = [x for x in returned if x["status"] != "ok"]
    return {"status": "ok" if not failed else "partial_error" if len(failed) < len(returned) else "error",
            **({"error": failed[0]["error"]} if failed else {}),
            "display_sha256": view["display_sha256"], "outputs": returned,
            "nodes": list(results.values()), "bindings": bindings, "operation_units": sum(c[0] for c in costs.values())}
