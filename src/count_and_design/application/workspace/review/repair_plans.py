"""Durable application-owned repair execution; batches are not client round trips."""

from dataclasses import fields
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path
import re
from uuid import uuid4
from time import monotonic

from pydantic import TypeAdapter

from ...ai_statistics.element_recognition.debug_export import json_safe
from ...ai_statistics.element_recognition.contracts import RecognitionIssueLevel
from .continuation_edits import affected_evidence_pages
from .correction_schema import CorrectionOperation
from .corrections import correct_result
from .repair_scope import (batch_operations, digest, operation_scope, parameter_binding,
                           scope_fingerprint, scoped_result, describe_dependencies)
from ..contracts import CORRECTION_BATCH_MAX
from .verification import current_issues, issue_changes, result_checks
from .repair_effects import repair_effects


def source_digest(review):
    with Path(review.recognition.snapshot.pdf_path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def delta(before, after):
    """Bidirectional changes over json_safe dataclass checkpoints, without full snapshots."""
    changes = []

    def append(path, old, new):
        if old != new:
            changes.append({"path": path, "before": json_safe(old), "after": json_safe(new)})

    old_pages = {p.page_number: p for p in before.pages}
    new_pages = {p.page_number: p for p in after.pages}
    for number in old_pages.keys() | new_pages.keys():
        append(["pages", number], old_pages.get(number), new_pages.get(number))
    for index in range(max(len(before.reviewed_tree.invs), len(after.reviewed_tree.invs))):
        old = before.reviewed_tree.invs[index] if index < len(before.reviewed_tree.invs) else None
        new = after.reviewed_tree.invs[index] if index < len(after.reviewed_tree.invs) else None
        path = ["reviewed_tree", "invs", index]
        if old is None or new is None:
            append(path, old, new)
            continue
        for field in fields(old):
            if field.name != "nodes":
                append([*path, field.name], getattr(old, field.name), getattr(new, field.name))
        for node_index in range(max(len(old.nodes), len(new.nodes))):
            append([*path, "nodes", node_index], old.nodes[node_index] if node_index < len(old.nodes) else None,
                   new.nodes[node_index] if node_index < len(new.nodes) else None)
    for field in fields(before.reviewed_tree):
        if field.name != "invs":
            append(["reviewed_tree", field.name], getattr(before.reviewed_tree, field.name),
                   getattr(after.reviewed_tree, field.name))
    for field in fields(before):
        if field.name not in {"pages", "reviewed_tree", "raw"}:
            append([field.name], getattr(before, field.name), getattr(after, field.name))
    for key in before.raw.keys() | after.raw.keys():
        if key == "workflow_timeline":
            continue
        # Presence flags distinguish a removed key from a JSON null value.
        if (key not in before.raw or key not in after.raw or
                (before.raw[key] is not after.raw[key] and digest(before.raw[key]) != digest(after.raw[key]))):
            changes.append({"path": ["raw", key], "before": json_safe(before.raw.get(key)),
                            "after": json_safe(after.raw.get(key)),
                            "before_present": key in before.raw, "after_present": key in after.raw})
    return changes


def scoped_checks(review, before, candidate, operations):
    pages = affected_evidence_pages(operations, candidate.raw.get("matchline_layouts", {}))
    old, new = scoped_result(before, pages), scoped_result(candidate, pages)
    old_report = review.workflow.validate_element_result(old)
    new_report = review.workflow.validate_element_result(new)
    request = review.workflow.element_recognition_request_metadata
    old_checks, checks = result_checks(old, old_report, request), result_checks(new, new_report, request)
    changes = issue_changes(old, new)
    old_roots = {i.key for i in current_issues(old) if i.level == RecognitionIssueLevel.ROOT_CAUSE}
    escalated = [
        i.code for i in current_issues(new)
        if i.level == RecognitionIssueLevel.ROOT_CAUSE and i.key not in old_roots
    ]

    def mismatch_score(check):
        return {n["entity_id"]: abs(n["detected_trackers"] - n["derived_trackers"])
                + abs(n["cached_trackers"] - n["derived_trackers"]) for n in check["node_count_mismatches"]}

    old_scores = mismatch_score(old_checks)
    worsened = [key for key, score in mismatch_score(checks).items() if score > old_scores.get(key, 0)]

    def string_gaps(report):
        return {n.recognition_id: abs(n.calculated_total - n.ocr_total)
                for inv in report.inv_comparisons for n in inv.nodes if n.ocr_total_present}

    old_gaps = string_gaps(old_report)
    worse_strings = [key for key, score in string_gaps(new_report).items() if score > old_gaps.get(key, 0)]
    accepted = not (changes["introduced_records"] or escalated or worsened or worse_strings)
    return {"scope": "affected_invs", "page_numbers": [p.page_number for p in new.pages],
            "repair_effects": repair_effects(old, new, request, operations),
            "accepted": accepted, "issue_changes": changes, "repair_checks": checks,
            "worsened_node_counts": worsened, "worsened_string_counts": worse_strings,
            "escalated_root_causes": escalated,
            "note": "Global totals are checked once after all batches; this is not final project validation."}


class RepairBatchBlocked(ValueError):
    """Expected pre-publication rejection with an actionable saved report."""


class RepairPlans:
    def __init__(self, review):
        self.review = review
        self.store = review.store
        self._saved = {}

    def path(self, plan_id):
        if not isinstance(plan_id, str) or re.fullmatch(r"[0-9a-f]{32}", plan_id) is None:
            raise ValueError("Invalid repair plan ID")
        return self.store.resolve(f"repair-plans/{plan_id}/plan.json")

    def save(self, plan):
        path = self.path(plan["plan_id"])
        if not path.exists():
            self.store.write_json(path, json_safe(plan))
            self._saved[plan["plan_id"]] = (deepcopy(plan), digest(plan), 0)
            return
        previous, head, sequence = self._saved.get(plan["plan_id"]) or self.read_path(path)
        changes = {key: value for key, value in plan.items() if key not in previous or previous[key] != value}
        removed = sorted(previous.keys() - plan.keys())
        if not changes and not removed:
            return
        event = {"sequence": sequence + 1, "previous_digest": head, "changes": changes, "removed": removed}
        event["digest"] = digest(event)
        # Unique append-only files avoid replacing a manifest held open by an
        # indexer/reader on Windows, and never rewrite all operations per batch.
        target = path.parent / "events" / f"{sequence + 1:08d}.json"
        if target.exists():
            raise ValueError("Repair progress advanced concurrently; reload before writing")
        self.store.write_json(target, json_safe(event))
        self._saved[plan["plan_id"]] = (deepcopy(plan), event["digest"], sequence + 1)

    def read_path(self, path):
        path = Path(path)
        plan = json.loads(path.read_text(encoding="utf-8"))
        head, sequence = digest(plan), 0
        for event_path in sorted((path.parent / "events").glob("*.json")):
            event = json.loads(event_path.read_text(encoding="utf-8"))
            signature = event.pop("digest")
            if (event["sequence"] != sequence + 1 or event["previous_digest"] != head
                    or signature != digest(event)):
                raise ValueError("Repair plan progress journal is inconsistent")
            plan.update(event["changes"])
            for key in event["removed"]:
                plan.pop(key, None)
            sequence, head = event["sequence"], signature
        return plan, head, sequence

    def load(self, plan_id):
        plan, head, sequence = self.read_path(self.path(plan_id))
        self.validate(plan)
        if plan["project_id"] != self.review.project_id:
            raise ValueError("Repair plan project mismatch")
        self._saved[plan_id] = (deepcopy(plan), head, sequence)
        return plan

    def validate(self, plan):
        if plan.get("schema_version") != "repair-plan-v1" or digest(plan["batches"]) != plan["operations_digest"]:
            raise ValueError("Repair plan format or approved operations changed")
        if plan.get("approval_digest") != self.approval_digest(plan):
            raise ValueError("Repair plan approved scopes or guards changed")
        adapter = TypeAdapter(CorrectionOperation)
        if type(plan["batch_size"]) is not int or not 1 <= plan["batch_size"] <= CORRECTION_BATCH_MAX:
            raise ValueError("Invalid repair plan batch limit")
        if not 0 <= plan["next_batch"] <= len(plan["batches"]):
            raise ValueError("Invalid repair plan cursor")
        if len(plan["batch_scopes"]) != len(plan["batches"]):
            raise ValueError("Invalid repair plan scopes")
        deferred = plan.get("deferred_groups", [])
        if any(not group["operations"] or len(group["operations"]) > plan["batch_size"] for group in deferred):
            raise ValueError("Invalid deferred repair group")
        for group in deferred:
            for operation in group["operations"]:
                adapter.validate_python(operation)
        if (plan["batch_count"] != len(plan["batches"])
                or plan["operation_count"] != sum(map(len, plan["batches"])) + sum(len(g["operations"]) for g in deferred)
                or plan["completed_operations"] != sum(map(len, plan["batches"][:plan["next_batch"]]))
                or len(plan["receipts"]) != plan["next_batch"]):
            raise ValueError("Repair plan progress does not match its batches")
        for batch in plan["batches"]:
            if not 1 <= len(batch) <= plan["batch_size"]:
                raise ValueError("Invalid repair plan batch size")
            for operation in batch:
                adapter.validate_python(operation)

    def approval_digest(self, plan):
        approved = (plan["batches"], plan["batch_scopes"], plan["guards"],
                    plan["source_sha256"], plan["parameters"])
        # Preserve legacy manifests while binding isolated operations as strictly
        # as operations still waiting in the executable queue.
        deferred = plan.get("deferred_groups", [])
        if deferred:
            approved += ([(g["operations"], g["scopes"]) for g in deferred],)
        return digest(approved)

    def summary(self, plan):
        summary = {key: plan[key] for key in ("plan_id", "project_id", "status", "next_batch",
                "batch_count", "operation_count", "completed_operations", "revision", "job_id",
                "error", "final_checks", "plan_path", "blocked_batch") if key in plan}
        summary["final_report_path"] = str(self.store.resolve(f"repair-plans/{plan['plan_id']}/final.json")) if plan.get("final_checks") else None
        summary["latest_effects_path"] = plan["receipts"][-1]["audit_path"] if plan.get("receipts") else None
        deferred = plan.get("deferred_groups", [])
        summary["blocked_batches"] = [g["blocker"] for g in deferred]
        summary["deferred_operation_count"] = sum(len(g["operations"]) for g in deferred)
        summary["pending_operation_count"] = sum(map(len, plan["batches"][plan["next_batch"]:]))
        summary["execution_metrics"] = plan.get("execution_metrics", {})
        summary["receipt_summary"] = {
            "published_batches": len(plan["receipts"]),
            "preview_matches_published": all(r["preview_matches_published"] for r in plan["receipts"]),
            "audit_paths": [r["audit_path"] for r in plan["receipts"]],
        }
        if deferred:
            summary["blocked_batch"] = deferred[-1]["blocker"]
        if plan.get("receipts") and "repair_effects" in plan["receipts"][-1]:
            summary["latest_effects"] = plan["receipts"][-1]["repair_effects"]
        return summary

    def create(self, project_id, revision, operations, evidence_ids, batch_size):
        review = self.review
        review._check(project_id, revision)
        self.store = review.store
        result = review.result()
        if not isinstance(operations, list) or not operations:
            raise ValueError("Supply a nonempty repair plan")
        adapter = TypeAdapter(CorrectionOperation)
        operations = [adapter.validate_python(op).model_dump(exclude_unset=True) for op in operations]
        if any(op["op"] == "recognize_scale_region" for op in operations):
            raise ValueError("Recognize scale regions separately before creating a deterministic repair plan")
        batches = batch_operations(result, operations, batch_size)
        for batch in batches:
            review.check_preview_evidence(project_id, revision, batch, evidence_ids)
        plan_id = uuid4().hex
        baseline = review.store.write_json(f"repair-plans/{plan_id}/baseline.json", {
            "schema_version": "repair-checkpoint-v1", "state": json_safe(result)})
        keys = {key for op in operations for key in operation_scope(result, op)}
        plan = {"schema_version": "repair-plan-v1", "plan_id": plan_id, "project_id": project_id,
                "source_sha256": source_digest(review), "parameters": parameter_binding(review),
                "status": "ready", "next_batch": 0, "batch_count": len(batches),
                "operation_count": len(operations), "completed_operations": 0,
                "revision": review.revision, "batches": batches, "batch_size": batch_size,
                "operations_digest": digest(batches),
                "batch_scopes": [sorted({key for op in batch for key in operation_scope(result, op)}) for batch in batches],
                "guards": {key: scope_fingerprint(result, key) for key in keys},
                "evidence_ids": evidence_ids, "baseline_path": str(baseline),
                "receipts": [], "pending": None, "error": None, "final_checks": None,
                "plan_path": str(self.path(plan_id))}
        plan["approval_digest"] = self.approval_digest(plan)
        self.save(plan)
        return plan

    def adopt(self, plan_path):
        plan, _, _ = self.read_path(plan_path)
        self.validate(plan)
        self.path(plan["plan_id"])
        self.check_source(plan, reopening=True)
        destination = self.path(plan["plan_id"])
        if destination.exists() and destination.resolve() != Path(plan_path).resolve():
            existing = self.load(plan["plan_id"])
            if existing["operations_digest"] != plan["operations_digest"]:
                raise ValueError("A different repair plan already uses this ID")
            if existing["next_batch"] >= plan["next_batch"]:
                return existing
        # Restart recovery never imports an old result over the user's current drawing.
        # Pending/remaining target guards must still match before execution.
        plan["resumed_from_project_id"] = plan["project_id"]
        plan["project_id"] = self.review.project_id
        plan["plan_path"] = str(self.path(plan["plan_id"]))
        self.save(plan)
        return plan

    def check_source(self, plan, *, reopening=False):
        self.review.result()
        if not reopening and self.review.project_id != plan["project_id"]:
            raise ValueError("The active project changed during repair")
        if plan["source_sha256"] != source_digest(self.review):
            raise ValueError("Repair plan source PDF changed")
        if plan["parameters"] != parameter_binding(self.review):
            raise ValueError("Repair plan recognition parameters or upstream results changed")

    def guards(self, result, scopes):
        return {key: scope_fingerprint(result, key) for key in scopes}

    def check_guards(self, plan, result, operations):
        values = self.guards(result, plan["batch_scopes"][plan["next_batch"]])
        changed = [key for key, value in values.items() if plan["guards"].get(key) != value]
        if changed:
            raise ValueError(f"Reviewed target changed; refresh its evidence before resuming: {changed}")
        return values

    def prepare_resume(self, plan):
        """Retry only deferred work; committed queue prefixes remain untouched."""
        deferred = plan.pop("deferred_groups", [])
        if not deferred:
            return
        plan["batches"].extend(g["operations"] for g in deferred)
        plan["batch_scopes"].extend(g["scopes"] for g in deferred)
        plan.pop("blocked_batch", None)
        self.rebind_queue(plan)

    def rebind_queue(self, plan):
        plan["batch_count"] = len(plan["batches"])
        plan["operations_digest"] = digest(plan["batches"])
        plan["approval_digest"] = self.approval_digest(plan)
        self.save(plan)

    def isolate_blocked(self, plan):
        """Split a rejected packed batch only at established dependency boundaries.

        A complete atomic group is deferred without publication. Its independent
        successors can then execute; operational/guard failures never use this path.
        """
        index = plan["next_batch"]
        operations = plan["batches"][index]
        result = self.review.result()
        groups = describe_dependencies(result, operations)
        if len(groups) > 1:
            batches = [[operations[i] for i in group["operation_indices"]] for group in groups]
            scopes = [group["scopes"] for group in groups]
            plan["batches"][index:index + 1] = batches
            plan["batch_scopes"][index:index + 1] = scopes
            metrics = plan.setdefault("execution_metrics", {})
            metrics["split_batches"] = metrics.get("split_batches", 0) + 1
        else:
            plan.setdefault("deferred_groups", []).append({
                "operations": plan["batches"].pop(index),
                "scopes": plan["batch_scopes"].pop(index),
                "blocker": plan["blocked_batch"],
            })
        self.rebind_queue(plan)

    def refresh(self, plan, evidence_ids):
        self.prepare_resume(plan)
        review = self.review
        result = review.result()
        operations = [op for batch in plan["batches"][plan["next_batch"]:] for op in batch]
        changed = [op for op in operations if any(plan["guards"].get(key) != scope_fingerprint(result, key)
                   for key in operation_scope(result, op))]
        for index in range(0, len(changed), CORRECTION_BATCH_MAX):
            review.check_preview_evidence(review.project_id, review.revision,
                                          changed[index:index + CORRECTION_BATCH_MAX], evidence_ids)
        remaining = batch_operations(result, operations, plan["batch_size"])
        scopes = [sorted({key for op in batch for key in operation_scope(result, op)}) for batch in remaining]
        plan["batches"][plan["next_batch"]:] = remaining
        plan["batch_scopes"][plan["next_batch"]:] = scopes
        plan["batch_count"] = len(plan["batches"])
        plan["operations_digest"] = digest(plan["batches"])
        for group in scopes:
            plan["guards"].update(self.guards(result, group))
        plan["evidence_ids"] = list(dict.fromkeys([*plan["evidence_ids"], *evidence_ids]))
        plan["approval_digest"] = self.approval_digest(plan)
        self.save(plan)

    def finish_batch(self, plan, receipt):
        batch = plan["batches"][plan["next_batch"]]
        if self.store.receipt(receipt["request_id"]) is None:
            self.store.add_receipt(receipt["request_id"], ("repair_plan", plan["plan_id"], plan["next_batch"]), receipt)
            self.store.add_history({"receipt": receipt, "operations": batch, "plan_id": plan["plan_id"]})
        plan["receipts"].append(receipt)
        plan["completed_operations"] += len(batch)
        plan["next_batch"] += 1
        plan["revision"] = self.review.revision
        plan["pending"] = None
        plan["error"] = None
        if not plan.get("deferred_groups"):
            plan.pop("blocked_batch", None)
        self.save(plan)

    def recover_pending(self, plan):
        pending = plan["pending"]
        if not pending:
            return
        result = self.review.result()
        current = self.guards(result, plan["batch_scopes"][plan["next_batch"]])
        if current == pending["after_guards"]:
            # Publication may have succeeded before the response/history save failed.
            self.review._save_history()
            receipt = {"batch_index": plan["next_batch"], "recovered": True,
                       "request_id": pending["request_id"], "audit_path": pending["audit_path"],
                       "preview_matches_published": True, "revision": self.review.revision}
            if "repair_effects" in pending:
                receipt["repair_effects"] = pending["repair_effects"]
            if not Path(pending["receipt_path"]).exists():
                self.store.write_json(pending["receipt_path"], receipt)
            self.finish_batch(plan, receipt)
        elif current == pending["before_guards"]:
            plan["pending"] = None
            self.save(plan)
        else:
            raise ValueError("Interrupted publication differs from both prepared states; inspect before resuming")

    def apply_batch(self, plan):
        review = self.review
        before = review.result()
        if review.project_id != plan["project_id"]:
            raise ValueError("The active project changed during repair")
        operations = plan["batches"][plan["next_batch"]]
        required = {key for op in operations for key in operation_scope(before, op)}
        if not required <= set(plan["batch_scopes"][plan["next_batch"]]):
            raise ValueError("Repair dependency scope changed; refresh evidence and rebuild the plan")
        before_guards = self.check_guards(plan, before, operations)
        request = review.workflow.element_recognition_request_metadata
        candidate = correct_result(before, request, operations)
        candidate = review.workflow.prepare_element_result_review(candidate)
        metrics = plan.setdefault("execution_metrics", {})
        metrics["candidate_checks"] = metrics.get("candidate_checks", 0) + 1
        checks = scoped_checks(review, before, candidate, operations)
        if not checks["accepted"]:
            report_path = self.store.write_json(
                f"repair-plans/{plan['plan_id']}/blocked-{plan['next_batch']}-{uuid4().hex}.json", json_safe(checks))
            plan["blocked_batch"] = {
                "batch_index": plan["next_batch"], "page_numbers": checks["page_numbers"],
                "report_path": str(report_path), "published": False,
                "introduced_records": checks["issue_changes"]["introduced_records"],
                "escalated_root_causes": checks["escalated_root_causes"],
                "worsened_node_counts": checks["worsened_node_counts"],
                "worsened_string_counts": checks["worsened_string_counts"],
                "next_action": "Inspect the blocked report and original evidence; revise dependent Box/CAB/Row operations together. Do not retry the same operations unchanged. Unrelated dependency rounds may proceed separately.",
            }
            pages = ", ".join(map(str, checks["page_numbers"]))
            raise RepairBatchBlocked(
                f"Batch introduces or worsens issues on pages {pages}; no changes from this batch were published. Inspect blocked_batch.report_path.")
        folder = f"repair-plans/{plan['plan_id']}/batch-{plan['next_batch']}"
        attempts = [int(p.stem[1:]) for p in self.store.resolve(folder).glob("p*.json") if p.stem[1:].isdigit()]
        attempt = max(attempts, default=0) + 1
        receipt_path = self.store.resolve(f"{folder}/r{attempt}.json")
        request_id = f"repair-{plan['plan_id']}-{plan['next_batch']}"
        audit_path = self.store.write_json(f"{folder}/p{attempt}.json", json_safe({
            "schema_version": "repair-delta-v1", "request_id": request_id,
            "baseline_path": plan["baseline_path"], "previous_receipts": plan["receipts"][-1:],
            "operations": operations, "evidence_ids": plan["evidence_ids"],
            "review_revision": review.revision, "scope_checks": checks, "changes": delta(before, candidate)}))
        plan["pending"] = {"request_id": request_id, "audit_path": str(audit_path),
                           "repair_effects": checks["repair_effects"],
                           "receipt_path": str(receipt_path),
                           "before_guards": before_guards,
                           "after_guards": self.guards(candidate, plan["batch_scopes"][plan["next_batch"]])}
        self.save(plan)
        # The workspace holds its write lock from guard check through publication.
        review.recognition.publish_prepared_repair(candidate)
        review._save_history()
        review.sync()
        actual = review.result()
        matched = (actual.reviewed_tree == candidate.reviewed_tree and actual.pages == candidate.pages
                   and actual.issues == candidate.issues and actual.raw == candidate.raw)
        receipt = {"request_id": request_id, "batch_index": plan["next_batch"],
                   "repair_effects": checks["repair_effects"],
                   "revision": review.revision, "preview_matches_published": matched,
                   "audit_path": str(audit_path), "scope": checks["scope"], "accepted": checks["accepted"]}
        self.store.write_json(receipt_path, receipt)
        if not matched:
            raise ValueError("Published repair differs from the prepared candidate")
        self.finish_batch(plan, receipt)

    def run(self, workspace, plan_id, job):
        plan = self.load(plan_id)
        started = monotonic()
        previous_seconds = plan.get("execution_metrics", {}).get("execution_seconds", 0)
        plan.pop("blocked_batch", None)
        try:
            with workspace.write_lock:
                self.check_source(plan)
                self.recover_pending(plan)
                self.prepare_resume(plan)
            while plan["next_batch"] < plan["batch_count"]:
                job.raise_if_cancelled()
                with workspace.write_lock:
                    review = self.review
                    review.result()
                    if review.project_id != plan["project_id"]:
                        raise ValueError("The active project changed during repair")
                    if plan["parameters"] != parameter_binding(review):
                        raise ValueError("Recognition parameters changed during repair")
                    job.raise_if_cancelled()
                    try:
                        self.apply_batch(plan)
                    except RepairBatchBlocked:
                        self.isolate_blocked(plan)
                deferred_count = len(plan.get("deferred_groups", []))
                job.progress(plan["next_batch"] + deferred_count, plan["batch_count"] + deferred_count,
                             f"Published {plan['completed_operations']}/{plan['operation_count']} operations; {deferred_count} groups blocked")
            job.raise_if_cancelled()
            with workspace.write_lock:
                result = self.review.result()
                if self.review.project_id != plan["project_id"] or plan["parameters"] != parameter_binding(self.review):
                    raise ValueError("Project or recognition parameters changed before final validation")
                report = self.review.workflow.validate_element_result(result)
                plan["final_checks"] = self.review.repair_checks(
                    result, report, self.review.workflow.element_recognition_request_metadata)
                plan["status"] = ("blocked" if plan.get("deferred_groups") else
                                  "completed" if plan["final_checks"]["status"] == "checks_passed" else "completed_needs_review")
                plan.setdefault("execution_metrics", {})["execution_seconds"] = round(previous_seconds + monotonic() - started, 3)
                if plan.get("deferred_groups"):
                    plan["error"] = f"{len(plan['deferred_groups'])} dependency groups blocked; independent groups were processed. Inspect blocked_batches."
                self.store.write_json(f"repair-plans/{plan_id}/final.json", {
                    "state": json_safe(result), "checks": json_safe(plan["final_checks"])})
                self.save(plan)
            if plan.get("deferred_groups"):
                from ..jobs import JobFailed
                raise JobFailed(plan["error"], self.summary(plan))
            return self.summary(plan)
        except Exception as exc:
            from ..jobs import JobCancelled, JobFailed
            plan["status"] = "cancelled" if isinstance(exc, JobCancelled) else "blocked"
            plan["error"] = str(exc)
            plan.setdefault("execution_metrics", {})["execution_seconds"] = round(previous_seconds + monotonic() - started, 3)
            self.save(plan)
            if isinstance(exc, RepairBatchBlocked):
                raise JobFailed(str(exc), self.summary(plan)) from exc
            raise
