"""Sparse identity/action contract with decisive operand-role checks for S1."""
from . import protocol_envelope as prior

_OLD_FIELDS = "not_resolvable_from_current_evidence,request_indices?:[original request indices]}"
_NEW_FIELDS = """not_resolvable_from_current_evidence,action_state?:pending_calculation|
missing_source|definition_or_attribution_unclear|located_conflict|no_action_available,
request_indices?:[current original indices],gap_id?:visible full ID,
request_ids?:[visible full IDs]}"""
_OLD_LINK = """R1 may link a neutral permitted request to that gap via request_indices; R0
cannot acquire sources. Arrival alone is not resolution: update the relevant
dimension and cite the actual delivered basis."""
_NEW_LINK = """For a material action distinction declare action_state; it describes your
reason for acting, not a compulsory tool call. When an issued request addresses
that gap, include its original index in request_indices in this response.
Ordinary context requests may remain unlinked. R0 cannot acquire sources.
The controller supplies stable gap_id/request_id. Later updates must copy the
full visible gap_id (or gap_ids for several) and, when linking acquisition, full
request_ids; a previous step's bare index is not a later identity. An update
without a prior gap ID never silently replaces that old target. Update only
changed gaps, reusing brief claim/evidence. State whether actual delivered
references or verified calculations:[{id,value}] answer that target. Arrival,
citation and successful arithmetic alone do not resolve it. resolution is your
claim; physical_pending/basis observations are physical checks, not a financial
verdict. Keep IDs exact; omitted feedback does not imply a resolved gap."""

DECISIVE_RELATION_CHECKS = """For a decisive derived relation, use the existing
relation claim/evidence fields to name operand roles and the comparison, briefly:
growth uses (current-base)/base, with the base-period denominator; a share uses
the component/whole for the same period and scope; a difference uses the claimed
order and signed direction; a sum uses comparable units and disjoint components.
Check the original definitions, headers and units for those roles. Distinguish
a signed change from its magnitude: a change of -100% can mean a decrease of
100%. For a negative or zero base, use the disclosed convention or leave that
interpretation unresolved; do not invent one. After successful execution,
interpret the actual output against the claimed relation, then explain the one
final label using that decisive comparison. For a compound statement, name the
decisive clause and how its connective affects the complete judgment. A direct
same-basis disclosure needs only its decisive fact and direction check; omit
irrelevant dimensions and unnecessary plans. Choose from the statement and
visible evidence, never dataset task categories. Keep the existing JSON schema
and rounds; these interpretations remain fallible."""

STEP = (prior.STEP.replace(_OLD_FIELDS, _NEW_FIELDS).replace(_OLD_LINK, _NEW_LINK)
        + "\n" + DECISIVE_RELATION_CHECKS)
FINAL = prior.FINAL + """ For changed known gaps, copy full visible gap_id/request_ids
and cite actual references or verified calculations; do not invent tool results.""" + "\n" + DECISIVE_RELATION_CHECKS


def response_contract(original, *, final=False):
    result = prior.response_contract(original, final=final)
    if not final:
        # Modify only action/identity declarations in existing generic examples;
        # no new judgment example, precision rule, round or tool is introduced.
        result = result.replace('"relation":{"status":"unresolved","claim":',
                                '"relation":{"status":"unresolved","action_state":"pending_calculation","claim":', 1)
        result = result.replace('"critical":true,"request_indices":[0]',
                                '"critical":true,"action_state":"missing_source","request_indices":[0]', 1)
    return result


def calculator_schema(original):
    return prior.calculator_schema(original) + (
        " Use grounding.role to name the operand's actual function, e.g. current "
        "period value, base-period denominator, component numerator or whole "
        "denominator; name the applicable metric/period/scope concisely. A role "
        "string is an interpretation to check against originals, not proof.")
