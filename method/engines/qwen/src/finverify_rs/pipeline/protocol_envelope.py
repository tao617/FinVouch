"""029 model-facing protocol; local candidate, with no semantic label gate.

Behavioral prompt changes are separate from deterministic grounding/feedback fixes.
The single binary label remains authoritative; no second decision is requested.
"""
from . import protocol_common as common

STEP = """Use top-level alignment for only decisive entity, metric, period,
unit_scope and relation interpretations. For each material dimension write
{status:matched|conflict|unresolved|not_applicable,claim:short interpretation of
the statement,evidence:short interpretation of the original basis,
references:[SELECTOR],critical?:boolean,resolution?:pending|resolved|
not_resolvable_from_current_evidence,request_indices?:[original request indices]}.
Keep claim/evidence to one brief concrete distinction; do not repeat five checks
when only one matters. SELECTOR is {source_id,start,end} for a paragraph,
{source_id,cell_id} for a table cell, or {source_id,cell_id,start,end} for a
subspan of a cell. Copy visible IDs/coordinates. Entity or other nonnumeric
meaning can cite its actual words; it need not cite a numeric span. {source_id}
is only context and does not establish a particular value or interpretation.
Omit unused keys. On later responses update only changed dimensions;
alignment:{} explicitly retains the previously visible interpretations, not a
completed check. An inherited interpretation marked stale must be reassessed
against the current originals before treating it as current. Missing metadata
is diagnostic and never blocks a legal binary answer or grants another call.
Missing a necessary component is unresolved evidence, not a positive conflict.
R1 may link a neutral permitted request to that gap via request_indices; R0
cannot acquire sources. Arrival alone is not resolution: update the relevant
dimension and cite the actual delivered basis. Status, role and resolution are
model interpretations, not program-certified financial facts or automatic labels.
A conflict can be relevant to refuting the statement and does not ban arithmetic.
Read metric definitions/footnotes, period, entity and units before selecting
inputs. Different periods may be required by a change formula. Missing evidence,
a failed plan or arithmetic success alone does not decide the complete statement.
Use only the existing rounds."""

FINAL = """Use the one top-level label for your final judgment, and one brief
reason explaining that same judgment without an abandoned verdict or a second
final label. Reassess decisive interpretations using current delivered evidence
and actual successful results. Update top-level alignment only where it changes;
{} explicitly inherits prior interpretations. A proposed or deferred output was
not executed. Do not present it as a result or treat its rejection as financial
contradiction. Missing evidence alone is not refutation. No new tools or extra
rounds are available here; a valid binary label is never changed by metadata."""

_ANALYSIS_ENVELOPE = """OUTPUT_CONTRACT: return one top-level JSON object.
For a draft answer that ends analysis use {label:entailed|refuted,reason?:brief basis,
evidence_ids?:[visible source IDs],alignment:ALIGNMENT}; action:submit is optional.
Give one proposed label and a reason that explains it.
For tools use {action:continue,analysis?:brief string,calculation_plan?:PLAN,
requests?:[REQUEST],alignment:ALIGNMENT}. Calculator capability and limits are
identical for R0/R1 and S0/S1. R0 prohibits new-source acquisition only; R0 CAN
continue with a calculation_plan over delivered originals, with no requests.
When a decisive derived check is necessary, submit its actual plan and inspect
successful execution in the next existing response. Direct same-basis disclosure
can settle a non-derived claim without calculation. Do not invent calculations.
To request the already allocated final response use action:submit without label.
ALIGNMENT is an object keyed by only decisive dimensions described below, never
an alignment_delta field or a string containing JSON. Include it for both tools
and direct answers. {} is only an explicitly unchanged later delta.
Generic pure-calculation example, legal in BOTH R conditions (replace every
VISIBLE_* placeholder with the actual catalog IDs/coordinates; these are not
literal IDs). There is no query in this example:
{"action":"continue","alignment":{"relation":{"status":"unresolved","claim":"The statement requires the change between these two values.","evidence":"Delivered originals supply the two comparable operands.","references":[{"source_id":"VISIBLE_SOURCE_ID","start":0,"end":3}]}},"calculation_plan":{"leaves":[{"id":"later","kind":"report_literal","fragment_id":"VISIBLE_LATER_FRAGMENT","grounding":{"role":"later value","reference":{"source_id":"VISIBLE_SOURCE_ID","start":0,"end":3},"alignment_fields":["relation"]}},{"id":"earlier","kind":"report_literal","fragment_id":"VISIBLE_EARLIER_FRAGMENT","grounding":{"role":"earlier value","reference":{"source_id":"VISIBLE_SOURCE_ID","start":4,"end":7},"alignment_fields":["relation"]}}],"nodes":[{"id":"delta","op":"subtract","inputs":["later","earlier"]}],"outputs":["delta"]}}
After the actual result is shown, submit one binary label with a brief reason
using that real result. Do not copy assumed numbers or a label from an example.
Separate acquisition example, R1 ONLY when LIMITS permits the neutral query:
{"action":"continue","alignment":{"metric":{"status":"unresolved","claim":"The comparison requires a component total.","evidence":"A necessary original component has not been delivered.","references":[],"critical":true,"request_indices":[0]}},"requests":[{"kind":"query","query":"Original disclosure of the metric components and definitions","reason":"Locate the missing original component basis."}]}
A legal binary answer without pending tools ends analysis and becomes a draft
for the final response. Cite only delivered originals. Put material uncertainty
in the reason.
"""

_FINAL_ENVELOPE = """OUTPUT_CONTRACT: return one top-level JSON object with
label (entailed or refuted) first, followed by optional brief reason and
evidence_ids, then alignment (the sparse dimension object). Label is the only final decision;
reason explains it without competing final verdicts. Do not add decision fields.
Include alignment even for direct disclosure. Use {} only for an explicitly
unchanged later delta. Missing alignment is diagnosed but does not reject a
legal binary answer. Cite only delivered original evidence and real successful
outputs; no pending tools or unexecuted results. Keep the entire JSON within
1024 tokens."""


def response_contract(original, *, final=False):
    """Replace the common envelope, preserving one authoritative contract."""
    expected = common.FINAL if final else common.STEP
    if original != expected:
        raise ValueError("aligned029_unknown_common_response_contract")
    if final:
        return common.COMMON_DECISION_CHECKS + "\n" + _FINAL_ENVELOPE
    tail = original[original.index("Inspect executed results in the next response"):]
    return common.COMMON_DECISION_CHECKS + "\n" + _ANALYSIS_ENVELOPE + tail


def calculator_schema(original):
    """Same executable calculator; operand interpretations remain fallible."""
    old = '{id,kind:"report_literal"|"claim_literal",fragment_id}'
    new = ('{id,kind:"report_literal",fragment_id,grounding:{role:string,'
           'reference:{source_id,cell_id?,start?,end?},context_refs?:[SELECTOR],'
           'alignment_fields?:[entity|metric|period|unit_scope|relation]}} or '
           '{id,kind:"claim_literal",fragment_id}')
    if old not in original:
        raise ValueError("aligned029_unknown_common_calculator_schema")
    return original.replace(old, new, 1) + "\n" + (
        "Each report_literal used by an output needs a short role and an independent "
        "grounding.reference OBJECT selecting its actual unique catalog number: "
        "paragraph {source_id,start,end}; table {source_id,cell_id}; a cell with "
        "multiple number positions needs {source_id,cell_id,start,end} narrowed "
        "to that number. Copy actual visible coordinates, never guessed offsets. "
        "Omit irrelevant optional keys, including paragraph cell_id; do not emit "
        "null. Any accepted irrelevant-null normalization is logged, not semantic "
        "approval. Keep broad original headers in context_refs, not PRIMARY. "
        "Link the applicable decisive interpretations using alignment_fields, "
        "e.g. [\"metric\",\"period\"] for a period-specific metric operand; "
        "omit inapplicable links rather than inventing them. Unknown dimension "
        "names are invalid. Source-only or fragment_id-only is context and cannot "
        "replace independent numeric grounding. Exact positions do not certify "
        "metric, unit, period, scope or role meaning. Missing/invalid grounding "
        "defers only dependent outputs; legal independent branches can execute. "
        "Claim literals and constants follow the unchanged common rules. The "
        "calculator is available under BOTH R values and BOTH S values; only "
        "source acquisition is restricted by R. No metadata creates a result, "
        "chooses a label, adds a round or requires an unnecessary calculation.")
