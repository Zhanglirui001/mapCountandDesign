"""Evidence-backed batch plans over the existing stdio MCP API.

Run ``python -m count_and_design.integration.batch_corrections --help``.
No GUI state is changed by snapshot, plan or preview.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from datetime import timedelta
import json
from pathlib import Path
import sys
from uuid import uuid4

from ..application.workspace.contracts import CORRECTION_BATCH_MAX


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def require_state(context, project_id, revision=None):
    if context.get("project_id") != project_id:
        raise ValueError("Project mismatch; select the original window")
    if context.get("running") or context.get("source_pdf_changed"):
        raise ValueError("Project is running or its source PDF changed")
    if revision is not None and context.get("revision") != revision:
        raise ValueError("Stale revision; export and inspect fresh evidence, then rebuild the plan")


def build_plan(snapshot, rules, reviewed_evidence, batch_size=CORRECTION_BATCH_MAX):
    """Exact-match selectors only; no image judgment or fuzzy global replacement."""
    from pydantic import TypeAdapter
    from ..application.workspace.review.correction_schema import CorrectionOperation

    if type(batch_size) is not int or not 1 <= batch_size <= CORRECTION_BATCH_MAX:
        raise ValueError(f"batch_size must be 1..{CORRECTION_BATCH_MAX}")
    context = snapshot["context"]
    require_state(context, context["project_id"], context["revision"])
    if not isinstance(rules, list) or not rules:
        raise ValueError("Supply a nonempty JSON rule list")
    reviewed = set(reviewed_evidence)
    evidence = snapshot["evidence"]
    known = {e["evidence_id"] for e in evidence}
    if not reviewed or not reviewed <= known:
        raise ValueError("Explicitly list inspected evidence IDs from this snapshot")
    pages = {}
    for e in evidence:
        require_state(e, context["project_id"], context["revision"])
        page = e["page"]["page_number"]
        if page in pages:
            raise ValueError("Duplicate evidence page in snapshot")
        pages[page] = e
    supported = {s.split()[0] for s in context["supported_operations"]}
    adapter = TypeAdapter(CorrectionOperation)
    operations, matches, targets = [], [], set()
    actions = {
        "nodes": {"rename_node", "update_node_properties"},
        "detections": {"update_detection", "delete_detection", "merge_trackers"},
    }
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict) or set(rule) != {"source", "where", "action"}:
            raise ValueError("Each rule needs exactly source, where and action")
        source, where, action = rule["source"], rule["where"], rule["action"]
        if source not in actions or not isinstance(where, dict) or not where:
            raise ValueError("Use nodes/detections and a nonempty exact-match selector")
        if set(where) - {"page_number", "entity_id", "name", "kind", "parent_id"}:
            raise ValueError("Unsupported selector field")
        if not isinstance(action, dict) or action.get("op") not in actions[source]:
            raise ValueError("Action is not supported for this source")
        if {"page_number", "entity_id"} & action.keys():
            raise ValueError("Actions cannot override selected identity/page")
        if action["op"] not in supported:
            raise ValueError("Running MCP server does not support this action")
        count = 0
        for page, e in pages.items():
            for record in e["nodes"] if source == "nodes" else e["page"]["detections"]:
                candidate = {**record, "page_number": page}
                if not all(k in candidate and candidate[k] == v for k, v in where.items()):
                    continue
                if e["evidence_id"] not in reviewed:
                    raise ValueError(f"Matched page {page} has not been explicitly reviewed")
                if source == "detections" and record.get("kind") not in {"Tracker", "Box"}:
                    raise ValueError("Detection rules may only edit Trackers or Boxes")
                op = adapter.validate_python({**action, "page_number": page,
                                              "entity_id": record["entity_id"]}).model_dump(exclude_unset=True)
                if not op["reason"].strip():
                    raise ValueError("Every action requires an evidence-based reason")
                # Idempotent rules skip values already corrected; deletions have no values.
                changed = {k: v for k, v in action.items() if k not in {"op", "reason"}}
                if action["op"] in {"update_node_properties", "update_detection"} and not changed:
                    raise ValueError("Update action requires at least one changed property")
                current = {**record}
                if source == "nodes" and "special_row" in record:
                    current["box_position"] = record["special_row"]
                if changed and all(k in current and current[k] == v for k, v in changed.items()):
                    continue
                affected = {(page, record["entity_id"])}
                if action["op"] == "merge_trackers":
                    if record.get("kind") != "Tracker":
                        raise ValueError("Merge rules may only select Trackers")
                    affected.add((page, op["other_entity_id"]))
                if affected & targets:
                    raise ValueError(f"Overlapping rules for {affected}; combine the action or separate the plans")
                targets.update(affected)
                operations.append(op)
                count += 1
        matches.append({"rule_index": index, "operation_count": count})
    from ..application.workspace.review.repair_scope import pack_scopes
    ownership = {(page, node["entity_id"]): node["entity_id"]
                 for page, e in pages.items() for node in e["nodes"]}
    ownership.update({(page, d["entity_id"]): d.get("parent_id") or d["entity_id"]
                      for page, e in pages.items() for d in e["page"]["detections"]})
    scopes = []
    for op in operations:
        page = op["page_number"]
        scopes.append({f"node:{page}:{ownership.get((page, key), key)}"
                       for key in (op.get("entity_id"), op.get("other_entity_id"), op.get("parent_id")) if key})
    batches = pack_scopes(operations, scopes, batch_size)
    return {"schema_version": 1, "project_id": context["project_id"], "revision": context["revision"],
            "window_id": snapshot["window_id"], "rules": rules, "matches": matches,
            "operation_count": len(operations), "batches": batches,
            "evidence": [{"evidence_id": e["evidence_id"], "page_number": p}
                         for p, e in pages.items() if e["evidence_id"] in reviewed],
            "continuation": "Use execute for application-owned batching/resume, or preview/apply for one batch."}


def check_preview(preview):
    if not preview.get("preview_id"):
        raise ValueError("Expected a synchronous preview; no changes submitted")
    changes = preview.get("issue_changes", {})
    if "introduced_records" not in changes or changes["introduced_records"]:
        raise ValueError("Preview introduces issues or lacks issue checks; inspect the report")
    if preview.get("validation", {}).get("passed") is not True:
        raise ValueError("Preview validation did not pass; inspect and repair before batch submission")
    if not isinstance(preview.get("repair_checks"), dict):
        raise ValueError("Preview lacks repair checks")


async def preview_plan(call, plan, batch_index, report_path):
    if Path(report_path).exists():
        raise ValueError("Report already exists; use a new path to preserve submission history")
    context = await call("get_project_context", detail="compact", stage=2)
    require_state(context, plan["project_id"], plan["revision"])
    if batch_index < 0 or batch_index >= len(plan["batches"]):
        raise ValueError("Batch index is out of range (zero-based)")
    operations = plan["batches"][batch_index]
    pages = {op["page_number"] for op in operations}
    selected = [e for e in plan["evidence"] if e["page_number"] in pages]
    available = {(e["evidence_id"], e["page_number"]) for e in context["available_evidence"]}
    if {e["page_number"] for e in selected} != pages or any(
            (e["evidence_id"], e["page_number"]) not in available for e in selected):
        raise ValueError("Missing/stale inspected evidence; export and review again")
    report = {"schema_version": 1, "window_id": plan["window_id"], "project_id": plan["project_id"],
              "base_revision": plan["revision"], "operations": operations, "batch_index": batch_index,
              "remaining_operation_count": plan["operation_count"] - len(operations),
              "status": "preview_requested"}
    save_json(report_path, report)
    try:
        preview = await call("preview_corrections", project_id=plan["project_id"],
                             base_revision=plan["revision"], operations=operations,
                             evidence_ids=[e["evidence_id"] for e in selected])
        report["preview"] = preview
        if (preview.get("project_id"), preview.get("revision")) != (plan["project_id"], plan["revision"]):
            raise ValueError("Preview identity/revision mismatch")
        check_preview(preview)
        report["status"] = "preview_ready"
    except Exception as exc:
        report.update(status="preview_blocked", error=str(exc))
        raise
    finally:
        save_json(report_path, report)
    return report


async def apply_report(call, report, report_path):
    if report["status"] not in {"preview_ready", "submission_pending", "submission_unknown"}:
        raise ValueError("Report is not eligible for submission")
    check_preview(report["preview"])
    context = await call("get_project_context", detail="compact", stage=2)
    retry = report["status"] in {"submission_pending", "submission_unknown"}
    require_state(context, report["project_id"], None if retry else report["base_revision"])
    report.setdefault("request_id", uuid4().hex)
    report["status"] = "submission_pending"
    # Journal exact submission before sending. A lost response may already have published.
    save_json(report_path, report)
    try:
        receipt = await call("apply_corrections", project_id=report["project_id"],
                             base_revision=report["base_revision"], preview_id=report["preview"]["preview_id"],
                             request_id=report["request_id"])
    except Exception as exc:
        report.update(status="submission_unknown", error=str(exc))
        save_json(report_path, report)
        raise
    report["receipt"] = receipt
    verified = (receipt.get("project_id") == report["project_id"]
                and receipt.get("request_id") == report["request_id"]
                and receipt.get("preview_matches_published") is True
                and type(receipt.get("revision")) is int and receipt["revision"] > report["base_revision"]
                and receipt.get("repair_checks", {}).get("validation_passed") is True
                and receipt.get("issue_changes", {}).get("introduced_records") == [])
    report["status"] = "published" if verified else "published_needs_investigation"
    report["next_revision"] = receipt.get("revision")
    report["repair_status"] = receipt.get("repair_checks", {}).get("status", "unknown")
    report.pop("error", None)
    save_json(report_path, report)
    if not verified:
        raise ValueError("Publication receipt did not match preview; inspect state before further writes")
    return report


async def submit_complete_plan(call, plan, output):
    from ..application.workspace.review.repair_scope import digest
    signature = digest(plan)
    previous = read_json(output) if Path(output).exists() else None
    if previous is not None and previous.get("plan_digest") != signature:
        raise ValueError("Submission output belongs to a different plan")
    if previous is not None and previous["status"] == "submitted":
        return previous["result"]
    record = previous or {"schema_version": 1, "plan_digest": signature,
                          "request_id": uuid4().hex, "status": "submission_pending"}
    record["status"] = "submission_pending"
    save_json(output, record)
    try:
        result = await call("start_repair_plan", project_id=plan["project_id"], base_revision=plan["revision"],
            operations=[op for batch in plan["batches"] for op in batch],
            evidence_ids=[e["evidence_id"] for e in plan["evidence"]], request_id=record["request_id"])
    except Exception as exc:
        record.update(status="submission_unknown", error=str(exc))
        save_json(output, record)
        raise
    record.update(status="submitted", result=result)
    record.pop("error", None)
    save_json(output, record)
    return result


class MCPConnection:
    def __init__(self, session):
        self.session = session

    async def raw(self, name, **arguments):
        result = await self.session.call_tool(name, arguments)
        if result.isError:
            raise RuntimeError("; ".join(c.text for c in result.content if c.type == "text"))
        return result

    async def __call__(self, name, **arguments):
        result = await self.raw(name, **arguments)
        if result.structuredContent is not None:
            return result.structuredContent
        return json.loads(next(c.text for c in result.content if c.type == "text"))


async def run_connected(args):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    settings = read_json(args.connection)
    # JSON args, never shell interpolation. Same command/args as the Codex MCP config.
    parameters = StdioServerParameters(**settings)
    async with stdio_client(parameters) as streams:
        async with ClientSession(*streams, read_timeout_seconds=timedelta(seconds=180)) as session:
            await session.initialize()
            call = MCPConnection(session)
            document = (read_json(args.plan) if args.command in {"preview", "execute"} else
                        read_json(args.report) if args.command == "apply" else None)
            selected_window = args.window_id if document is None else document["window_id"]
            # Refuse to create or auto-launch a GUI window from a script.
            sessions = (await call("list_sessions"))["sessions"]
            if selected_window not in {s["window_id"] for s in sessions}:
                raise ValueError("Target window is not live; open the project and list sessions first")
            await call("start_session", window_id=selected_window)
            if args.command == "execute":
                return await submit_complete_plan(call, document, args.output)
            if args.command == "resume":
                context = await call("get_project_context", detail="compact", stage=2)
                require_state(context, context["project_id"])
                result = await call("resume_repair_plan", project_id=context["project_id"], plan_path=args.plan_path,
                                    evidence_ids=args.evidence_ids or [])
                save_json(args.output, result)
                return result
            if args.command == "preview":
                return await preview_plan(call, document, args.batch, args.report)
            if args.command == "apply":
                return await apply_report(call, document, args.report)
            context = await call("get_project_context", detail="compact", stage=2)
            require_state(context, context["project_id"], context["revision"])
            if not context.get("has_result"):
                raise ValueError("Batch rules require an existing Agent3 recognition result")
            evidence = []
            for page in sorted(set(args.pages)):
                raw = await call.raw("get_review_evidence", page_number=page, max_size=2400, bbox=args.bbox)
                metadata = json.loads(next(c.text for c in raw.content if c.type == "text"))
                require_state(metadata, context["project_id"], context["revision"])
                local_images = []
                for index, content in enumerate(c for c in raw.content if c.type == "image"):
                    path = Path(args.output).resolve().parent / "images" / f"{metadata['evidence_id']}-{index}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(base64.b64decode(content.data))
                    local_images.append(str(path))
                metadata["local_images"] = local_images
                evidence.append(metadata)
            latest = await call("get_project_context", detail="compact", stage=2)
            require_state(latest, context["project_id"], context["revision"])
            snapshot = {"schema_version": 1, "window_id": selected_window, "context": latest, "evidence": evidence}
            save_json(args.output, snapshot)
            return {"snapshot": args.output, "evidence": [e["evidence_id"] for e in evidence],
                    "message": "Inspect original/overlay images before listing reviewed evidence in a plan."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    snapshot = sub.add_parser("snapshot", help="Export selected pages and images for review")
    snapshot.add_argument("--window-id", required=True)
    snapshot.add_argument("--pages", nargs="+", type=int, required=True)
    snapshot.add_argument("--bbox", nargs=4, type=float)
    snapshot.add_argument("--output", required=True)
    plan = sub.add_parser("plan", help="Build exact-match batches offline after image review")
    plan.add_argument("--snapshot", required=True)
    plan.add_argument("--rules", required=True)
    plan.add_argument("--reviewed-evidence", nargs="+", required=True)
    plan.add_argument("--batch-size", type=int, default=CORRECTION_BATCH_MAX)
    plan.add_argument("--output", required=True)
    preview = sub.add_parser("preview", help="Preview one zero-based batch; does not publish")
    preview.add_argument("--plan", required=True)
    preview.add_argument("--batch", type=int, default=0)
    preview.add_argument("--report", required=True)
    apply = sub.add_parser("apply", help="Publish the exact preview stored in a report")
    apply.add_argument("--report", required=True)
    execute = sub.add_parser("execute", help="Submit the complete plan to the application background runner")
    execute.add_argument("--plan", required=True)
    execute.add_argument("--output", required=True)
    resume = sub.add_parser("resume", help="Resume a persisted application plan after interruption")
    resume.add_argument("--window-id", required=True)
    resume.add_argument("--plan-path", required=True)
    resume.add_argument("--evidence-ids", nargs="+")
    resume.add_argument("--output", required=True)
    for command in (snapshot, preview, apply, execute, resume):
        command.add_argument("--connection", required=True, help="JSON with MCP command, args, optional cwd/env")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            result = build_plan(read_json(args.snapshot), read_json(args.rules), args.reviewed_evidence, args.batch_size)
            save_json(args.output, result)
            print(json.dumps({"plan": args.output, "operation_count": result["operation_count"],
                              "batch_count": len(result["batches"]), "matches": result["matches"]}, ensure_ascii=False))
        else:
            result = asyncio.run(run_connected(args))
            print(json.dumps({k: v for k, v in result.items() if k not in {"preview", "operations", "receipt"}}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"Batch correction stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
