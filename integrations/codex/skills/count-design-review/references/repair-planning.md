# Preview complete dependencies before publication

For authorized element repairs, combine all ready groups in one submission.
Use another client round only when evidence or decisions are still missing.
Issue count and suggested `rounds` alone do not justify separate submissions.

For one coherent plan within `correction_batch_max`, use `preview_corrections`
before publishing. Request `detail="full"` when generated structure needs inspection,
or read `details_path` for that same preview_id; compact omits candidate structure.
For a completed scale preview, read `get_job_status(job_id, detail="full").job.preview`
without restarting recognition. On an older server without detail support, read the saved
preview file. A repeated preview call creates a new candidate requiring inspection.
Inspect changed paths, Box associations, physical Rows and
new/worsened checks together. Geometry/ownership repairs can expose previously
uncomputed Rows; revise their dependent edits in the preview while the revision
and inspected evidence remain stable. Apply the sound preview once. Do not use
partial background publications to discover incomplete dependencies.

## Inventory and readiness

Read compact stage-2 context once and retain the complete issue inventory,
including warnings and unlocalized findings. `rounds` describes dependency
boundaries for inspection, not mandatory client requests. Inspect required
originals and useful overlays in independent batches; narrow only unreadable
details. Do not inspect clean pages without a specific dependency or doubt.

Use `repair_worklist.groups` as the complete scope inventory. Compact
`causal_groups` summarizes shared causes and affected scopes without duplicating
every independent finding or derived observation. Cause links are optional
diagnostic context, not a mandatory root-first review pass. Get targeted `list_review_issues` details only
when a code/count is insufficient for a concrete decision; full context expands
all causal records. Keep independent findings even when root-cause counts are zero.
These hints do not add atomic boundaries or reorder edits.
For an older server without this inventory, use grouped `list_review_issues` if
its live schema supports it; otherwise retain the existing Node/page worklist.

Do not plan one correction per derived observation. Include evidenced related
Box/CAB/Row work when the decision is already known; defer only decisions that
depend on the upstream result. An execution/provider failure may need service
recovery or a separately justified rerun, not a structural edit to erase its log.

A group is ready only when its original evidence has actually been inspected
and remains valid, target IDs and parameters are known, operations are supported,
all related Box/CAB/Rows/continuations are included, and no choice depends on a
previous publication or generated entity ID. Reusable evidence IDs alone do not
establish that an image was inspected. Do not guess geometry to make a group ready.

Collect ready groups into one reviewed plan. If all groups are ready, submit the
whole plan once. If a concrete unknown blocks some groups, submit the known
independent groups together and revisit only those unknowns later. Keep atomic
Node/page and cross-page dependencies intact. A newly discovered dependency
requires expanding its group, not splitting it to bypass the safety checks.

## Background execution when needed

Use `start_repair_plan` for multiple batches or long/resumable work after the
complete dependent changes have been previewed. Use its native or advertised same-window CLI route. Preserve
project/revision, inspected evidence and a stable request ID. The 300-operation
batch limit is a protocol bound, not a reason for per-page client submissions.
The app packs normal groups. Only a precheck rejection causes splitting at
established dependency boundaries: an unsafe atomic group is kept unpublished,
while independent successors continue. Guard/operational failures still stop.
Older running EXEs may stop at the first blocker; check actual capabilities and
never restart a live project merely to enable a workflow optimization.

Poll the job without refreshing the entire context after each internal batch.
When the user requests cancellation, verify the selected window/current job and call
`cancel_recognition()` without arguments. It stops the current plan between batches;
already published batches remain published.
At completion inspect `receipt_summary`, `completed_operations`, `blocked_batches`,
`pending_operation_count`, `deferred_operation_count` and `execution_metrics`.
Read full `latest_effects`, audit/report files or checks only for a specific
preservation question or blocker. Final global checks run once per execution.
Backend execution time excludes client reasoning, image inspection and tool
transport; do not claim it measures total end-to-end repair time.

Use one compact `get_review_summary` for the final comparison: `differences`
contains mismatched Nodes, `inv_comparisons` contains affected INVs,
`missing_ocr_nodes` preserves unreadable references, and `tracker_comparisons`
retains total checks. The full export remains at `result_path`; request
`detail=full` only when a specific missing detail is necessary. Retain the parsed
response and print needed fields instead of repeatedly printing large objects.

After publication, carry forward inspected evidence and the target ledger.
Recheck residual/new issues and concrete visual concerns; do not restart a broad
name/path review merely because a submission finished. Include known label edits
in the ready plan. A second plan is justified by a newly confirmed defect, a new
entity ID, or a result-dependent decision. This does not waive structural or
visual checks of the requested repair.

Check MCP `isError` and parsed `ok:false` before using a preview ID. Application
preview rejections preserve `error.code/message/details` in JSON. Read a protocol
error's text as text; do not blindly JSON-parse it or resubmit unchanged operations
to discover its message. Revise only the rejected targets using that error.

A blocked job may contain successful publications. Keep their receipts and never
replay them. Each `blocked_batches` item gives unpublished target pages and a
report path. Inspect only affected originals, revise all related operations
together, and submit changed operations with a new request ID. Do not repeatedly
resume unchanged operations that already failed validation. Explicit resume of
still-valid saved work never replays committed batches; lost write responses
must be reconciled before any new request.

Refresh remaining work once the submitted ready plan finishes, then target only
unresolved/new findings. Keep one ledger of issue dispositions, inspected crops,
evidence, pending operations and published receipts. A successful plan or reduced
issue count is a checkpoint, not proof the drawing repair is complete.

Inspect `repair_effects.causality_changes` and `issue_counts_by_level_before/after`
when deciding residual work. A persistent issue promoted from derived impact to
independent review/root cause is still unresolved; a cause-link change is not a
cleared issue. `introduced_root_cause_count` counts new identities, while
`escalated_root_cause_count` counts existing identities promoted to root cause.
Refresh only residual or changed scopes after a submitted plan; reuse accepted
original evidence for unchanged scopes and do not replay completed repairs.

## Evidence and client route

A global revision bump alone does not require rereading unaffected originals.
Use accepted inspected evidence for unchanged scopes; refresh changed targets,
missing coverage or source/parameter changes. Keep all normal guards. For stale
evidence inspect structured missing pages/invalid IDs before fetching more images.

If native tools are omitted, use `repair_plan_client.cli.argv_prefix` exactly,
plus the advertised submit/wait/inspect commands and JSON argument files. Preserve
the window ID, project and working directory. Check exit status and JSON `ok`.
Bound waits to keep progress visible. When both routes are unavailable, use the
supported preview/apply path for coherent groups and state the actual limitation.
Model-based scale recognition runs separately and requires reviewing its preview.

Finish authorized work using [repair-completion.md](repair-completion.md).
Compare the same frozen recognition result and record client submissions,
evidence reads, retries and total elapsed time before claiming a speedup.


## Bulk name review, reusable rendering and compact feedback

When INV catalog/page labels need correction, prefer `preview_inv_names` followed
by `apply_corrections`. Supply exact old/new mappings and inspected evidence for
the changed catalog and layout pages. It preserves equipment, Rows, CAB and saved
continuations; ordinary replacement of Agent2 extractions may invalidate them.
Check the running tool catalog before using it; source/skill changes do not
upgrade an already-open EXE. Avoid per-name GUI edits when this API is available.

Identical evidence requests at an unchanged revision can return the same evidence
ID. Source renders are cached by PDF fingerprint and recognition dimensions;
overlays and claims are refreshed after edits. This is not permission to reuse
uninspected evidence or stale target scopes. Ask only for necessary crops/sizes.

Preview/plan feedback is compact by default. Prepare a preview with detail="full"
when its generated Rows, semantic pages, continuation layouts or detailed checks need
inspection. For an existing compact preview read details_path for the same preview_id.
Read audit_path,
latest_effects_path or final_report_path for full details when a particular
change or blocker requires them. Introduced issues and publication guards remain
visible; reduced payload size does not establish repair acceptance.

For a verified continuation, set_node_cab_path can explicitly use
coordinate_space="measurement" for normalized reference-page calculation
coordinates outside 0..1. Routes must still follow reviewed CAB segments and
connect an evidenced transformed Node Row connection or supported boundary point
to its associated Box; inspect measured lengths and Row order. Page coordinates
remain within 0..1. Do not invent seam bridges or lengths to pass a preview.
