"""027-only sparse alignment and inline operand grounding instructions."""

STEP = """Use a sparse alignment delta: include only decisive new or changed
entity/metric/period/unit_scope/relation fields as {status:matched|conflict|
unresolved|not_applicable, references:[SELECTOR], critical?:boolean,
request_indices?:[indices into this response's requests]}. Short claim/evidence
text is optional. Reuse current fields; do not repeat five matched descriptions.
SELECTOR is {fragment_id}, {source_id}, {source_id,cell_id}, or
{source_id,cell_id?,start,end};
select actual delivered original text, never invent a quote or guessed offset.
A source-only selection is context, never numeric PRIMARY. Ambiguous copied
quotes are not selectors.
When a derived check is necessary use the inline report_literal grounding
required by TOOLS.plan_schema: give the operand's short role and an independent
primary original location. Choose the correct entity/metric/period/unit before
using that number. Add context_refs for decisive headers if needed. A conflict
or unresolved semantic status is fallible guidance, not an automatic label or a
ban on unrelated arithmetic. Resolve a local physical input rejection using the
next existing analysis turn; do not treat an unexecuted output as established.
For a genuine gap link an existing neutral R1 request; R0 cannot acquire sources.
Direct disclosure and a legal binary answer need no calculation or grounding.
Keep the response concise."""

FINAL = """Use the compact alignment and tool feedback with original evidence.
Role/status interpretations are not certified. Only successful executed outputs
exist; a rejected input or unresolved gap alone does not prove refutation."""


def calculator_schema(schema):
    """Change the actual report-literal grammar, preserving operators/limits."""
    old = '{id,kind:"report_literal"|"claim_literal",fragment_id}'
    new = ('{id,kind:"report_literal",fragment_id,grounding:{role:string,reference:PRIMARY,'
           'context_refs?:[SELECTOR],alignment_fields?:[dimension]}} or '
           '{id,kind:"claim_literal",fragment_id}')
    if old not in schema:
        raise ValueError("grounded027_unknown_base_calculator_schema")
    return schema.replace(old, new, 1) + "\n" + (
        "Each report_literal participating in a requested output requires grounding: "
        "a short operand role and PRIMARY {source_id,cell_id} for an original table cell "
        "or {source_id,start,end} for an exact paragraph span containing its number. "
        "PRIMARY cannot be only fragment_id/source_id. The independent primary location "
        "must isolate this leaf's actual catalog number location. If a cell/span "
        "contains several number locations, narrow start/end to the chosen number; "
        "put surrounding headers in context_refs. Other leaf kinds retain the "
        "common rules. A role's financial meaning remains your interpretation. "
        "Do not add a separate alignment.bindings list. Do not create a calculation "
        "only to populate grounding. Invalid/missing required physical grounding may "
        "defer only dependent outputs; other valid outputs remain usable.")
