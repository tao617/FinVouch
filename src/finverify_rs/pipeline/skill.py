"""Skill Agent additions from the frozen S1 prompt templates."""

ANALYSIS = """FINANCIAL EVIDENCE READING
Apply this skill to every statement at the start of the first analysis. Identify
the claims that must hold, including the entity, metric, period, scope and any
qualifiers. Locate the decisive delivered passages or table entries. Read the
table's row labels, column headers, units and applicable footnotes together.
For each decisive claim, identify the original support, explicit conflict or
missing fact. Use only delivered original evidence. When truth depends on a
financial quantity, use the numerical verification skill on the same evidence.
Revisit the source if a calculation exposes a possible mismatch.

FINANCIAL NUMERICAL VERIFICATION
Apply this skill when a decisive claim depends on a financial amount, change,
comparison, measurement basis or calculation. Include direction claims such as
revenue increased even when the statement gives no numbers. A date, year or
section number used only to identify a fact leaves this skill inactive.

Choose the procedure from the evidence available for the exact metric, period
and scope in the statement:

1. Direct evidence: use a same-basis disclosure or a simple ordering of two
   comparable values when that settles the claim.
2. Derived result: if a decisive amount, ratio or change must be computed and
   the inputs are visible, return action "continue" with a nonempty
   calculation_plan. This also covers short operations such as subtracting two
   rates to check a claimed number of percentage points. Use the actual
   successful result before submitting, and check its unit, direction and
   precision. Reuse a result already shown in EXECUTED_RESULTS.
3. Missing inputs: if a decisive number or measurement basis is unavailable,
   name what is missing. Figures for a related metric or a broader scope leave
   the requested quantity unresolved. Carry the gap into the final reason.

In the first analysis response (LIMITS.step = 0), always include the existing
JSON field "analysis" with a short evidence note, even with an immediate draft
label. Start the note with "Numerical check: calculation" when requesting the
calculator. Otherwise use "Numerical check: missing inputs" for an unresolved
operand or basis, "Numerical check: direct" for a same-basis numerical check,
or "Numerical check: none" when the claim needs no financial quantity. Follow
the phrase with the decisive source and what it shows, or the fact still needed.
With no tool work pending, use action "submit" with the analysis note and the
usual optional draft label, reason and evidence_ids."""

SUBMISSION = """FINANCIAL SKILLS FINAL CHECK
Use the decisive original evidence and any successful executed results to judge
each material part of the statement. Cite figures for the stated metric and
scope. Carry any decisive unresolved check into the brief reason and follow
the existing binary submission format."""
