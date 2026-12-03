from __future__ import annotations

import json
import re
from copy import deepcopy

from .calculator import bind_reference, calculate
from .data import DESIGN, canonical, digest


def frozen_prompts():
    text = (DESIGN / "PROMPT_CONTRACTS.md").read_text()
    sections = re.split(r"(?m)^## \d+\. ", text)[1:]
    prompts = {}
    for name, index in [("system", 0), ("reader", 1), ("S0", 2), ("S1", 3), ("submit", 5)]:
        prompts[name] = "\n".join(line[2:] for line in sections[index].splitlines() if line.startswith("> "))
    return prompts


CALC_SCHEMA = """Return JSON. Analysis fields: analysis (string), calculation_plan (null or the schema below). S1 also returns source_correspondence, necessary_checks, conflicts, gaps arrays; S0 may return gaps.
This stage proposes interpretations and a calculation plan; a required derived check remains provisional until calculator execution. Copy any original_value or source quotation directly from the named original EVIDENCE text, keeping interpretation separate. A currency symbol or comma grouping indicates currency or numeric syntax, not a thousands/millions scale. Apply a unit multiplier or scope qualifier only when the displayed source explicitly supports its application to that amount; otherwise record the uncertainty.
Default numeric-leaf ref: {source_id, cell_id?}, with no start or end keys. A table numeric leaf requires its existing cell_id; a paragraph leaf has no cell_id. Match only the leaf's exact numeric raw_text inside that named original paragraph or cell. Source.locator bounds and descriptive source-correspondence spans locate evidence blocks; they are not the numeric fragment's offsets. Do not copy them into a numeric ref or use empty/null placeholders. The existing explicit alternative remains available: BOTH exact integer start/end for the numeric fragment itself. When the fragment repeats within the named paragraph/cell, use that strict alternative only if you can determine its exact occurrence; otherwise record the unresolved binding. Explicit wrong spans remain errors and are never repaired.
calculation_plan={display_sha256,leaves:[{id,kind:'report_literal'|'claim_literal',ref:{source_id,cell_id?},raw_text,parse_rule:'plain_decimal_dot'|'grouped_comma_decimal_dot',decimal_value:string} or {id,kind:'math_constant',constant:'ZERO'|'ONE'}],nodes:[{id,op,inputs:[ids],...parameters}],outputs:[ids]}.
Binding modes (same for S0/S1): provide BOTH exact integer start/end, or omit BOTH entirely for unique exact text matching inside the named frozen paragraph/cell. Null/partial/incorrect explicit spans are rejected, never repaired. A literal matches only its outer raw_text; do not add quote/raw_text inside its ref. A basis/shape ref without spans must include quote:exact nonempty original text; an explicit basis/shape ref may omit quote, but if supplied it must equal the exact slice. Do not put raw_text inside basis/shape refs. Zero/multiple/overlapping matches are rejected, no normalization or fuzzy match. claim_literal must use source_id='claim' (fixed statement only, no cell_id); report_literal cannot use claim. Claim text is not report evidence. Source spans are zero-based [start,end) in paragraph source.text, or the statement for claim. For all table literals, basis and parentheses shape refs, cell_id is mandatory; match only that displayed cell's original text. Generated row/column/span/ID/JSON metadata and hidden text are excluded. Explicit empty-cell [0,0) is allowed only as a shape geometry fragment; still include every physical intermediate cell, no omissions/duplicates. Empty text cannot use unique matching or be a number/citation. decimal_value is the original numeric coefficient string, not a converted value; a '%' coefficient is parsed without dividing by 100. Available ops: add,subtract,multiply,divide,ratio,sum,min,max,abs,negate(reason),pow_int(exponent integer -1000..1000,parameter_kind formal_integer|source_integer,reason,exponent_ref if source_integer),mean,count_items,accounting_negative(reason,shape:[visible refs covering complete parentheses and number, continuous original paragraph/claim, same cell or same physical table row; may cross displayed source aliases; boundary partial-cell spans allowed, all intermediate cells fully covered]),percent_to_ratio(reason,basis:[visible refs]),ratio_to_percent(reason),unit_scale10(exponent -12..12,reason,basis:[visible unit refs],original_unit,target_unit). No arbitrary numeric constants. Inputs reference leaves or nodes, no cycles or unused items, <=16 outputs, <=50 operation units/output, <=800 total. Record necessary interpretations; tool checks visibility/parse/arithmetic, not financial meaning. Never read files or retrieve after freeze.
Keep all leaves/nodes reachable from requested outputs. When verification needs a derived numerical value, propose its calculator plan; do not substitute mental arithmetic. Use calculation_plan=null only when no derived numerical check is needed."""
READER_SCHEMA = "Return JSON {requests:[{kind:'query',query:string,reason:string} or {kind:'read',source_id:string,mode:'neighbors'|'full_table',reason:string}]}. At most 3 total; empty requests permitted. No label or judgment summary."
SUBMIT_SCHEMA = "Build the final answer from frozen EVIDENCE and actual CALCULATOR execution. ANALYSIS is a tentative model proposal: its quotations, original_value fields, units, scope assumptions, arithmetic and candidate judgment are not additional evidence. Select citation characters directly from the named original EVIDENCE paragraph or cell, never from ANALYSIS. Recheck any interpretation used in the final against that source. Citations: [{source_id:string,report:existing report filename,context_id:existing context ID string,quote:exact nonempty original text substring,locator:the existing source locator,start?:integer,end?:integer,cell_id?:string}]. Provide BOTH exact zero-based [start,end), or omit BOTH for unique exact quote matching only within the named frozen paragraph/cell. Explicit wrong/partial/null/bool offsets are rejected, never repaired; zero/multiple/overlapping matches are rejected. For tables cell_id is mandatory, original cell text only; cite multiple cells separately. Claim is not a report citation. Generated JSON/row/column/ID metadata, hidden text, fuzzy matching and normalization are excluded. Calculations: [{output_id:string,result:string,expression:string,operand_sources:array,rounding?:string}]. Prefer omitted offsets for unique exact citation quotes; never copy locator bounds. Select a short exact original substring that uniquely identifies the evidence and still supports the point. Optional edge whitespace may remain outside the selected substring. Copy the selected original characters exactly; never trim or normalize a copied quote, substitute whitespace, or reconstruct source text. Preserve necessary signs, units and qualifiers, citing their original fragments separately when needed. For each calculator output, treat its derived value as established only when that output's status is 'ok'; the earlier analysis is a proposal. A batch-level 'partial_error' does not invalidate independent outputs whose own status is 'ok'. List all and only this execution's successful outputs with their exact output IDs and values. If there are no successful outputs, calculations must be []. Do not finish, recompute or verify a failed or missing derived result in explanation, even for simple sums or while saying it is not a tool result. Report-disclosed operands do not make their derived result a report disclosure. You may cite a figure directly disclosed in the displayed report as reported, without recomputing it. When the claim requires a derived check that failed, state that the numerical check remains unverified and explain how this limits the required best binary judgment; do not present that derived claim as numerically established. A value asserted by the claim can be identified as claim text, without treating it as verified. Explain failures and gaps, preserve unexplained source conflicts, and do not invent scope, period or unit reconciliations. Keep the submission concise; no further tools or repair calls. For a required derived output whose own status is not ok, describe the intended operation without evaluating it. Identify the failed output and reason, distinguish any independent successful outputs, and state that the claimed derived value remains unverified. Give one best binary judgment using only established evidence and stated gaps; the binary requirement does not authorize establishing the failed result, and execution failure alone does not imply refuted. The explanation must support the same judgment as the JSON label, without announcing a different label."


def bind_citation(citation, source_map, view):
    ref = {k: citation[k] for k in ("source_id", "cell_id", "start", "end") if k in citation} if isinstance(citation, dict) else None
    source = source_map.get(citation["source_id"]) if isinstance(citation, dict) and isinstance(citation.get("source_id"), str) else None
    identity = bool(source and citation.get("locator") == source["locator"] and
                    citation.get("report") == source["report"] and citation.get("context_id") == source["context_id"])
    if identity:
        record = bind_reference(ref, view, purpose="citation", text=citation.get("quote"), text_field="quote")
    else:
        record = {"purpose": "citation", "original_request": {"ref": deepcopy(ref)}, "status": "error",
                  "error": "citation_source_identity", "binding_mode": None, "resolved_ref": None,
                  "display_sha256": view["display_sha256"]}
    record["original_request"]["citation"] = deepcopy(citation)
    return record


def citation_is_locatable(citation, source_map, view):
    return bind_citation(citation, source_map, view)["status"] == "ok"


def parse_object(raw):
    text = raw.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S)
        if not match:
            raise ValueError("invalid JSON fence")
        text = match.group(1)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("expected unique JSON object")
    return value


def evidence_message(statement, pack):
    # Same exact display string for both S conditions; no acquisition reasoning included.
    return "STATEMENT\n" + statement + "\nDISPLAY_SHA256\n" + pack["display_sha256"] + "\nEVIDENCE\n" + pack["display"]


def solve(task, pack, s, services, prompts):
    pack = json.loads(canonical(pack))  # Detached snapshot, no aliases to report/cache or the other S.
    original_hash = pack["freeze_sha256"]
    if digest(canonical({k: v for k, v in pack.items() if k != "freeze_sha256"})) != original_hash or digest(pack["display"]) != pack["display_sha256"]:
        raise ValueError("frozen evidence identity mismatch")
    displayed = json.loads(pack["display"])
    if displayed["sources"] != pack["sources"]:
        raise ValueError("display/calculator source divergence")
    view = {"statement": task.statement, "display_sha256": pack["display_sha256"], "sources": displayed["sources"]}
    payload = evidence_message(task.statement, pack)
    messages = [{"role": "system", "content": prompts["system"]},
                {"role": "user", "content": prompts[f"S{s}"] + "\n" + CALC_SCHEMA + "\n" + payload}]
    analysis_raw = services.llm("analysis", messages, 4096, {"pack": pack})
    analysis = parse_object(analysis_raw)
    if not isinstance(analysis.get("analysis"), str) or not analysis["analysis"].strip() or "calculation_plan" not in analysis:
        raise ValueError("analysis schema invalid")
    if s == 1 and any(not isinstance(analysis.get(k), list) for k in ("source_correspondence", "necessary_checks", "conflicts", "gaps")):
        raise ValueError("S1 explicit protocol fields missing")
    computation = calculate(analysis["calculation_plan"], view)
    submission_messages = [{"role": "system", "content": prompts["system"]},
                           {"role": "user", "content": prompts["submit"] + "\n" + SUBMIT_SCHEMA + "\n" + payload +
                            "\nANALYSIS\n" + canonical(analysis) + "\nCALCULATOR\n" + canonical(computation)}]
    final_raw = services.llm("submit", submission_messages, 2048, {"pack": pack, "computation": computation})
    answer = parse_object(final_raw)
    if answer.get("label") not in {"entailed", "refuted"} or not isinstance(answer.get("explanation"), str) or not answer["explanation"].strip() or not isinstance(answer.get("citations"), list) or not isinstance(answer.get("calculations"), list):
        raise ValueError("final schema invalid")
    source_map = {source["source_id"]: source for source in pack["sources"]}
    citation_checks = []
    for citation in answer["citations"]:
        binding = bind_citation(citation, source_map, view)
        citation_checks.append({"citation": citation, "locatable": binding["status"] == "ok", "binding": binding, "semantic_support": None})
    # Citations failing mechanical location remain a visible product failure, no answer repair.
    successes = {v["id"]: v["value"] for v in computation.get("outputs", []) if v["status"] == "ok"}
    calc_checks = [{"calculation": c, "matches_executed": isinstance(c, dict) and
                    c.get("output_id") in successes and c.get("result") == successes.get(c.get("output_id"))}
                   for c in answer["calculations"]]
    all_outputs_recorded = set(successes) <= {c.get("output_id") for c in answer["calculations"] if isinstance(c, dict)}
    assert pack["freeze_sha256"] == original_hash
    return {"answer": answer, "analysis": analysis, "calculation_execution": computation,
            "citation_checks": citation_checks, "calculation_checks": calc_checks,
            "display_sha256": pack["display_sha256"], "freeze_sha256": original_hash,
            "evidence_input_sha256": digest(payload),
            "messages_sha256": [digest(canonical(messages)), digest(canonical(submission_messages))],
            "product_valid": bool(citation_checks) and all(c["locatable"] for c in citation_checks) and all(c["matches_executed"] for c in calc_checks) and all_outputs_recorded}
