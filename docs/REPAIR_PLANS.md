# Repair plans: combine ready work and isolate precheck blockers

The default client policy is one submission for all ready groups. Readiness
requires inspected valid evidence, known target IDs/parameters, supported
operations, complete dependency groups, and no unresolved generated IDs or
decisions dependent on earlier execution. Suggested worklist rounds are
inspection/dependency boundaries, not compulsory client submissions.

Normal execution retains packed batches. If a packed candidate fails prechecks,
it is split only at the same dependency boundaries used for batching. An atomic
rejected group moves into a guarded deferred queue without publication; independent
groups continue. Source, parameter, target-guard, unknown publication and other
operational failures still stop execution. New downstream errors are not waived.

`completed_operations` counts published operations only. `deferred_operation_count`
and `blocked_batches` identify unpublished work. `pending_operation_count` is work
not attempted yet. `next_batch` remains a cursor over the executable queue;
deferred groups are stored separately and included in operation-count and approval
integrity checks. Explicit resume appends deferred work without replaying the
published prefix. Changed operations require a new reviewed request.

`receipt_summary` reports publication consistency and audit paths. Full effects
remain available for compatibility. `execution_metrics` records candidate checks,
fallback splits and accumulated backend execution seconds, excluding client
reasoning/inspection/transport. Global validation runs once after independent
execution finishes. A plan with any deferred groups stays `blocked`, even when
other publications succeeded; the failed job returns its plan summary.

Precheck failures use a nonmodal status notice. Detailed unique blocked report
paths remain available through job/plan tools. Normal guards, append-only journals,
delta audits, pending-publication reconciliation and cancellation remain active.

Readiness policy and performance must be evaluated on the same frozen result.
Count client submissions, evidence reads and total elapsed time, not issue count
alone. No fixed end-to-end speedup is implied by backend metrics.
