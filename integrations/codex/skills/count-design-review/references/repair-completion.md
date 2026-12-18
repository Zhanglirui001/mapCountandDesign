# Repair continuation and completion

Apply this procedure only when drawing repair is authorized. Explanation, status and workflow-improvement requests do not authorize drawing writes.

## Continue from published results

For multi-Node/page work, follow [repair-planning.md](repair-planning.md): keep the full inventory and combine all ready, evidence-backed groups in one submission. Use further client rounds only for missing evidence, generated IDs or result-dependent decisions. Verify receipt summaries and blocked groups when the plan finishes; read detailed effects only as needed. Preserve committed work, refresh remaining changed scopes, and continue authorized actionable repairs. A saved batch or lower issue count does not establish completion.

Track requested targets as:

- Verified repair: source evidence and published checks support the corrected behavior.
- Actionable: an in-scope operation or a targeted evidence read can still advance it. Continue working.
- Source discrepancy or insufficient evidence: identify the exact page/entity and conflicting readings or missing symbol/connection. Record which relevant crop/context was checked and what evidence would resolve it.
- Capability blocker: identify the specific unsupported representation or failed operation, what supported alternative was checked, and what additional capability is needed. Continue unaffected targets.

A generic label such as “MATCHLINE”, “complex geometry”, “manual follow-up”, or “tool limitation” is not a blocker diagnosis. A per-issue retry limit prevents repeating an unsuccessful operation; it does not end independent work on other targets. Retain the skill's three-attempt limit unless new evidence warrants another attempt.

## Check the claimed limitation

Consult live `supported_operations` before declaring an edit unsupported. Decompose a compound problem: naming, parent assignment, duplicate regions, Tracker classification, physical Rows, Box positions and offsets can have different repair paths. A missing stitching operation does not imply that a visually established parent assignment is impossible.

For MATCHLINE, read the continuation captions and corresponding boundaries to establish whether the continuation is on this page or another page. Use labels, connections and column order to verify identity; colors or totals alone are insufficient. Check whether the drawing shows separate complete Trackers or fragments of the same Tracker before reparenting or deleting anything. Never move source bboxes into fabricated positions to simulate an unrolled drawing. When live set_continuation_layout is available, use [semantic-edits.md](semantic-edits.md) for explicit cross-page rotation/uniform-scale views; do not apply the old same-page operation outside its limits.

If live supported_operations includes set_matchline_layout, use it for explicitly verified same-page, parallel equal-scale MATCHLINE pairs. Provide both captions, matching boundary endpoints and disjoint source regions; the application derives a virtual translation and keeps original evidence unchanged. Explicit tracker_pairs are only for confirmed parts of one physical Tracker, not separate complete Trackers. Check physical Row order, offsets and Box position plus matchline_nodes/logical_detected_trackers after preview and publish. A dashed border, large Row number or count mismatch alone never enables this operation. Cross-page, rotation, scale changes or ambiguous identity require separate handling; do not label these cases repaired by this operation.

Reparenting may fix ownership and totals while leaving the wrong number/order of physical Rows, offsets or Box positions. Inspect those outputs separately. A manual review note preserves unresolved work; adding that note does not repair the underlying structure. Do not resolve such a target merely because its original warning disappeared.

Use supported operations or an available editor within the authorized scope. Do not silently extend drawing repair into source-code changes, restart an unsaved project, bypass revision/evidence checks, or invent geometry to force completion. If that additional work is essential, explain the concrete blocker and needed scope to the user after completing unaffected repairs.

## End state

Use the published receipt and one compact summary to close the target ledger.
Reopen a target only for a residual/new finding, failed check, or specific visual
uncertainty. Do not reread full comparison trees or healthy scopes merely to
repeat verification. This does not replace the required physical/visual checks.
Resolved label diagnostics may be archived only after their explicit targets
pass the application's checks; the audit remains available. Other execution
failures are not automatically resolved by passing totals or an empty issue list.

Before ending an authorized repair, account for all requested targets, including later pages of the issue list, and verify that none remains actionable within the available scope. Review warnings as well as errors. Check structure/Node strings, Node strings/overall strings and Tracker quantities/overall quantities separately; equal totals do not prove physical arrangement.

Report one of these outcomes truthfully:

- Completed within the requested scope: the actual published checks pass and requested visual/structural targets have been verified. State any coverage limit.
- Incomplete with specific blockers: provide current counts and page/entity-level reasons, the attempted or inspected alternative, and the evidence/capability needed next. Explicitly state that validation or repair remains incomplete.

Do not require the user to say “continue” for work already authorized and still actionable. If the user interrupts or changes scope, stop the affected work immediately and disclose any already-published changes.
