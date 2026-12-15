"""Common lightweight verification protocol; optional prose never gates a label.

R controls acquisition. Both S conditions use identical executable arithmetic,
output limits and binary submission rules. No rule chooses a financial answer.
"""
from copy import deepcopy

from .._base import protocol as baseline
from ..protocol import ANALYSIS_CAPS

SYSTEM = baseline.SYSTEM
S0 = baseline.S0
OUTPUT_MAX_TOKENS = baseline.OUTPUT_MAX_TOKENS
AnalysisTruncated = baseline.AnalysisTruncated
parse_object = baseline.parse_object
diagnostic = baseline.diagnostic
validate_submission = baseline.validate_submission

S1 = """Check the decisive numerical meaning before choosing operands: align the
entity or segment, metric definition, period, unit and comparison scope in the
statement and delivered original evidence. Distinguish same-basis support,
same-basis conflict, and missing or ambiguous evidence. Matching numbers alone
do not establish matching meaning. Issued and outstanding shares, total and
segment amounts, and book and fair values describe different quantities.
Use the common calculator when a derived check is necessary, then interpret
its successful result with the original headers, units and disclosed precision.
A ratio computed from coarse rounded amounts does not alone contradict a more
precise directly disclosed ratio. Recheck whether the numerical relation
supports the complete statement, preserving direction, negation, qualifiers
and compound conditions. Missing evidence and arithmetic success alone do not
settle that judgment. Keep the reasoning concise; no matrix, tentative label,
status field or fixed field order is required."""

# Preserve S1 above as the frozen prompt-only diagnostic. These checks are
# common to the solver and both review modes; they are not an S intervention.
# They guide the model without adding metadata gates or choosing its label.
COMMON_DECISION_CHECKS = """Before submitting, check that the binary label and
your brief reason express the same judgment of the complete statement. Preserve
increase versus decrease, negation, qualifiers and every compound condition;
a small change does not erase a conflict in direction. Use the statement's
metric in its original context; do not replace it with a different supposedly
more appropriate metric without original evidence supporting that definition.
When a decisive derived numerical value, percentage, ratio or rounding bound is
needed, execute the actual formula with the common calculator during tool-enabled
analysis and inspect its successful result before submitting. A plausible
explanation or mental arithmetic cannot substitute for execution. Direct
same-basis original disclosure can settle a check without unnecessary arithmetic.
Allow a precision exception only with a cited original disclosure of the same
quantity and basis, or a successfully executed error bound justified by the
original units and disclosed precision that actually covers the claimed value.
Do not invent unrounded inputs, a rounding convention or a tolerance to rescue
a discrepancy. If a necessary execution or precision basis is unavailable,
state the unresolved check and do not present a guessed result as established.
Missing evidence alone does not prove a contradiction. Reconcile the final
reason and label yourself; no program will choose or rewrite the label."""

STEP = COMMON_DECISION_CHECKS + "\n" + """Return one JSON object. When ready, return label (entailed or refuted);
reason (brief explanation) and evidence_ids (visible source IDs) are useful but
optional. action:submit is optional. A legal binary answer without pending tool
work ends analysis and becomes a draft for the final response. Cite only delivered
original sources. Put uncertainty in the reason and still choose the best
supported binary label; missing evidence alone is not a contradiction.
To use tools, return action:continue, brief analysis, requests (optional list)
and calculation_plan (optional PLAN or null). The calculator and its limits are
identical in both S conditions. Inspect executed results in the next response
before submitting; do not repeat a completed calculation. Keep only decisive
outputs and dependencies. Reuse visible literals and ZERO/ONE leaves; use the
existing percent_to_ratio, ratio_to_percent or unit_scale10 operators with the
required original basis for explicit conversions. Do not synthesize constants
through long chains. If no short valid plan fits, state the unresolved check.
Acquisition belongs to R and is available only when LIMITS permits it, equally
for both S conditions. Request a missing fact with a neutral reason, never a
desired label or value. A query is {kind:query,query:string,reason:string}; a read
is {kind:read,source_id:visible source ID,mode:neighbors|full_table|table_headers|
table_rows,rows:optional physical row integers,reason:string}. At most one query
and two reads per allowed round, only at advertised coordinates. table_rows
allows at most 32 distinct rows. Optional constraints may describe entity,
segment, metric, period, unit, scope or logic. Acquisition delivers original
bytes; reassess their meaning yourself. To end analysis without a draft, return
action:submit without a label."""
REQUIRED_EVIDENCE_REQUEST = """If a decisive original fact is missing and acquisition
is available, return action:continue with a specific request in this response.
In reason and constraints name the missing entity, metric, period or basis that
matters. Read the advertised table location when known; otherwise query for the
missing fact. If you declare a missing_source alignment gap, link this request
with request_indices. When the facts are already visible and only arithmetic is
missing, use the calculator. If LIMITS shows acquisition_retry, use the reported
outcomes to change the query, constraints or read target, or submit if the
current evidence suffices."""

FINAL = COMMON_DECISION_CHECKS + "\n" + """Return one JSON object starting with label (entailed or refuted), followed by
an optional brief reason and evidence_ids (visible source IDs). No matrix, status fields,
repeated tool ledger or per-number explanation binding is required.
Choose the best supported binary judgment from delivered original evidence and
successful executed results. Earlier analysis may be wrong. Recheck period,
unit, precision, negation and compound conditions; a failed tool or missing fact
alone does not prove refutation. State material uncertainty honestly. Do not
include pending tools."""
S1_FINAL = S1 + "\n" + FINAL

PLAIN_CHECK = """Independently read the statement, all delivered original evidence
and supplied successful calculation results once. Identify only decisive facts
and specific problems supported by those inputs. This is an ordinary second
reading; do not invent a problem or recommend a binary label. If no reliable
problem is found, return no issues. Follow the shared facts/issues output schema
and source-location requirements. You have no candidate answer or prior
reasoning to follow; do not infer one. You cannot acquire evidence or execute
tools, and an unperformed calculation is not an observed result."""
PLAIN_CHECK_TASK = PLAIN_CHECK

SEMANTIC_REVIEW = """Review the candidate_answer once using the complete delivered
original evidence and successful executed results. Grounded verifier issues are
fallible interpretations to inspect, not additional report evidence or an
instruction to change the label. Check each material issue against its quoted
original context, headers and actual execution; a valid source location alone
does not certify its financial meaning. Retain the candidate judgment when no
specific supported correction is established, including when the verifier is
uncertain or merely suggests a possible alternative definition. A changed label
needs a brief concrete explanation and delivered evidence supporting the change.
Use only the evidence and execution already supplied. This review cannot acquire
sources, request tools or execute a new calculation. Do not invent a missing
execution or turn an unresolved binding into a contradiction. No further review
follows this response.
""" + FINAL + " Keep the complete object within 1024 tokens."

PLAIN_REVIEW = """Read the candidate_answer, complete delivered original evidence
and successful executed results once more. Retain the candidate judgment when no
specific supported correction is established. A changed label needs a brief
concrete explanation and delivered evidence supporting the change. Use only
the evidence and execution already supplied. This review cannot acquire sources,
request tools or execute a new calculation. Do not invent a missing execution
or treat missing evidence alone as a contradiction. No further review follows
this response.
""" + FINAL

CONSTRAINT_FIELDS = frozenset(("entity", "segment", "metric", "period", "unit", "scope", "logic"))


def has_pending_work(value):
    """Nonempty tool intent must be handled before any direct binary answer."""
    requests, plan = value.get("requests"), value.get("calculation_plan")
    return requests not in (None, []) or plan not in (None, {})


def direct_submission(value):
    if (not isinstance(value, dict) or value.get("action", "submit") != "submit"
            or not isinstance(value.get("label"), str)
            or value["label"] not in baseline.LABELS or has_pending_work(value)):
        return None
    # Preserve the model's original label and optional metadata verbatim. The
    # common final validator diagnoses metadata independently of label validity.
    return deepcopy(value)


def validate_step(raw, s, claim_ids, view, fragments):
    if isinstance(raw, AnalysisTruncated):
        return baseline.validate_step(raw, s, claim_ids, view, fragments)
    try:
        original = parse_object(raw)
    except (ValueError, TypeError, RecursionError):
        return baseline.validate_step(raw, s, claim_ids, view, fragments)
    value = deepcopy(original)
    # A binary answer is an action, even when optional action is omitted.
    if "action" not in value and "label" in value:
        value["action"] = "submit"
    # An answer with work cannot bypass its calculator or source request. The
    # current response's label is never delivered before that work and feedback.
    pending = has_pending_work(value)
    if value.get("action") == "submit" and pending:
        value["action"] = "continue"
    if value.get("calculation_plan") == {}:
        value["calculation_plan"] = None
    result, warnings = baseline.validate_step(value, s, claim_ids, view, fragments)
    if original.get("action", "submit") == "submit" and pending:
        warnings.append(diagnostic("submission_has_pending_tools"))
    original_requests = original.get("requests")
    for decision in result.get("_program", {}).get("request_decisions", []):
        index = decision["original_index"]
        item = original_requests[index] if isinstance(original_requests, list) else None
        if isinstance(item, dict):
            decision["requested"] = {key: deepcopy(item[key]) for key in
                ("kind", "query", "source_id", "mode", "rows", "reason", "constraints") if key in item}
        if decision.get("status") != "admitted":
            continue
        request = result["requests"][decision["normalized_index"]]
        clean = {}
        for key, field in request.get("constraints", {}).items():
            if key in CONSTRAINT_FIELDS and isinstance(field, str) and field.strip():
                clean[key] = field.strip()
            else:
                warnings.append(diagnostic("constraint_not_neutral_dimension", request_index=index, field=key))
        request["constraints"] = clean
        decision.setdefault("requested", {})["constraints"] = deepcopy(clean)
    answer = direct_submission(original)
    if answer is not None:
        result["_submission"] = answer
        result["action"] = "submit"
    return result, warnings


def normalize_submission(answer, view, fragments):
    warnings = []
    if has_pending_work(answer):
        warnings.append(diagnostic("final_tools_not_executed"))
    return deepcopy(answer), warnings

# Opt-in 026 instructions. Existing STEP/FINAL bytes and 025 behavior stay fixed.
ALIGNMENT_STEP = """Include a concise alignment object in this same analysis
response; use only decisive dimensions entity, metric, period, unit_scope,
relation. Each dimension is {status:matched|conflict|unresolved|not_applicable, claim:short text,
evidence:short text, references:[{source_id,quote}], critical:boolean,
resolution:pending|resolved|not_resolvable_from_current_evidence,
request_indices:[indices into this response's requests]}. References must quote
actual delivered original text or a single original table cell; cell_id/start/end
may identify its location. Cite earlier successful calculations with
calculations:[{id,value}] only when the actual ID/value was shown. Keep only
material fields, update prior status after new evidence, and preserve the full
statement's direction, negation and qualifiers. A conflict or unresolved status
is your interpretation, never a program-certified fact or an automatic label.
Use existing R1 requests for neutral missing facts when LIMITS permits; link the
relevant dimension's request_indices. R0 cannot acquire evidence. New source
arrival does not itself resolve a semantic gap. For each decisive calculator
report_literal input optionally declare bindings:[{leaf_id,fragment_id}] in the
alignment object; these must match the actual calculation_plan selectors.
Interpret original headers/entity/period/unit before choosing operands. A
non-matched field does not prohibit unrelated valid calculations. Missing
alignment does not invalidate a binary answer. Reuse at most the existing three
analysis rounds."""
ALIGNMENT_FINAL = """Inspect ALIGNMENT_STATE with original evidence and actual
executed results. Its statuses and conflicts are fallible model interpretations;
physical reference checks do not certify financial meaning. Reassess unresolved
critical conditions, direction, precision and compound logic before choosing the
binary label. A rejected binding means the proposed computation was not executed;
do not present it as a result or treat it as a contradiction. Preserve material
uncertainty in the reason. Do not create pending tools or new calculations."""
