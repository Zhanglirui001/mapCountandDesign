"""Deterministic correction checks; issue counts alone are not acceptance."""

from collections import Counter
from ...ai_statistics.element_recognition.debug_export import json_safe
from .other_block_regions import EXCLUSIONS_KEY, other_block_candidates
from ...ai_statistics.element_recognition.review import summarize_node_rows
from ...ai_statistics.element_recognition.issue_review import missing_node_issues
from ...ai_statistics.element_recognition.box_review import current_box_issues, BOX_REVIEW_CODES
from ...ai_statistics.element_recognition.matchline import LAYOUTS_KEY, node_geometry
from ...ai_statistics.element_recognition.contracts import RecognitionIssueLevel
from ...ai_statistics.element_recognition.issue_causality import build_issue_groups, resolve_issue_causality


def current_issues(result):
    from ...ai_statistics.element_recognition.polarity_review import current_polarity_issues
    from ...ai_statistics.element_recognition.continuation import consumed_trackers
    consumed = consumed_trackers(result)
    issues = {i.key: i for i in result.all_issues if i.code != "table_node_not_detected"}
    issues.update((i.key, i) for i in missing_node_issues(result))
    current = tuple(i for i in current_polarity_issues(result, current_box_issues(result, issues.values()))
                    if not (i.code == "unassigned_tracker" and i.entity_id in consumed))
    return resolve_issue_causality(current)


def result_checks(result, report, request):
    nodes = {n.recognition_id: n for inv in result.reviewed_tree.invs for n in inv.nodes
             if n.recognition_id}
    assigned = Counter(d.parent_id for p in result.pages for d in p.detections if d.kind == "Tracker")
    from ...ai_statistics.element_recognition.continuation import consumed_trackers
    owners = consumed_trackers(result)
    logical_owners = {d.entity_id:owners.get(d.entity_id,d.parent_id)
                      for p in result.pages for d in p.detections if d.kind == "Tracker"}
    logical_assigned = Counter(logical_owners.values())
    matchline_nodes = []
    for key, node in nodes.items():
        if key in result.raw.get(LAYOUTS_KEY, {}):
            geometry = node_geometry(result, node)
            logical_assigned[key] = len(geometry.trackers)
            matchline_nodes.append({"entity_id": key, "page_number": node.source.page_number,
                                   "source_tracker_fragments": sum(len(ids) for ids in geometry.source_ids.values()), "physical_trackers": logical_assigned[key],
                                   "tracker_sources": geometry.source_ids})
    mismatches = []
    derived_total = 0
    for key, node in nodes.items():
        _, quantities = summarize_node_rows(node, tracker_definitions=request.tracker_definitions)
        derived = sum(q.tracker_count for q in quantities)
        cached = sum(q.tracker_count for q in node.tracker_counts)
        derived_total += derived
        if logical_assigned[key] != derived or cached != derived:
            mismatches.append({"page_number": node.source.page_number, "entity_id": key,
                               "name": node.name, "detected_trackers": logical_assigned[key],
                               "source_tracker_fragments": assigned[key],
                               "derived_trackers": derived,
                               "cached_trackers": cached,
                               "row_count": len(node.rows),
                               "row_entry_count": sum(len(r.racking_entries) for r in node.rows)})
    issues = current_issues(result)
    groups = build_issue_groups(issues)
    unresolved = [group.root for group in groups]
    root_causes = [issue for issue in unresolved if issue.level == RecognitionIssueLevel.ROOT_CAUSE]
    causes = Counter(i.code for i in issues)
    box_issues = [i for i in issues if i.code in BOX_REVIEW_CODES]
    missing_nodes = [{"page_number": i.page_number, "candidate_id": i.entity_id,
                      "name": i.params["name"], "status": "needs_manual_confirmation",
                      "reason": "table_entry_without_matching_node",
                      "bbox": None, "counted_in_structure": False}
                     for i in missing_node_issues(result)]
    blockers = []
    if not report.passed:
        blockers.append("validation_failed")
    if unresolved:
        blockers.append("remaining_unresolved_issues")
    if mismatches:
        blockers.append("detection_structure_count_mismatch")
    unassigned = sum(count for key, count in Counter(logical_owners.values()).items() if key not in nodes)
    if unassigned:
        blockers.append("unassigned_tracker_detections")
    if request.default_panel_orientation.value == "unknown":
        blockers.append("panel_orientation_unknown")
    if causes["inv_name_not_in_agent2"]:
        blockers.append("inv_reference_incomplete_or_mismatched")
    if missing_nodes:
        blockers.append("unresolved_missing_node_candidates")
    if box_issues:
        blockers.append("unresolved_box_review")
    manual = [{"page_number": i.page_number, "candidate_id": i.entity_id,
               "name": i.params.get("name"), "reason": i.params.get("detail"),
               "status": "needs_manual_confirmation", "counted_in_structure": False,
               "bbox_pixels": ({k: getattr(i.bbox, k) for k in ("x1", "y1", "x2", "y2")}
                               if i.bbox else None)}
              for i in result.all_issues if i.code == "manual_node_review_required"]
    if manual:
        blockers.append("pending_manual_node_review")
    return {"status": "needs_follow_up" if blockers else "checks_passed",
            "page_scales": [s.to_dict() for s in result.reviewed_tree.page_scales],
            "cab_nodes": [{"entity_id": n.recognition_id, "page_number": n.source.page_number,
                           "status": n.cab_status, "total_cab_length": json_safe(n.total_cab_length),
                           "associated_box_id":n.associated_box_id,"cab_path":json_safe(n.cab_path),
                           "manual_fields": list(n.manual_fields)}
                          for n in nodes.values()] if result.reviewed_tree.project_type == "LYNX" else [],
            "blockers": blockers, "validation_passed": report.passed,
            "detected_trackers": sum(assigned.values()),
            "logical_detected_trackers": sum(logical_assigned.values()),
            "matchline_nodes": matchline_nodes,
            "derived_trackers": derived_total, "unassigned_trackers": unassigned,
            "node_count_mismatches": mismatches, "issue_counts_by_code": dict(causes),
            "remaining_root_cause_count": len(root_causes),
            "detected_boxes": sum(d.kind == "Box" for p in result.pages for d in p.detections),
            "box_review_queue": [{"page_number": i.page_number, "entity_id": i.entity_id,
                                  "code": i.code, "reason": i.message} for i in box_issues],
            "missing_node_candidates": missing_nodes,
            "manual_review_queue": manual,
            "other_block_region_candidates": other_block_candidates(result),
            "excluded_other_block_regions": result.raw.get(EXCLUSIONS_KEY, []),
            "scope": "Structural/count checks only; not proof of visual correctness."}


def issue_reference(issue):
    """Small, stable issue identity plus its current causal role."""
    return {"code": issue.code, "page_number": issue.page_number,
            "entity_id": issue.entity_id, "level": issue.level.value,
            "stage": issue.stage.value,
            "cause_key": list(issue.cause_key) if issue.cause_key is not None else None}


def issue_changes(before, after):
    def resolved(result):
        return {
            issue.key: issue
            for group in build_issue_groups(current_issues(result))
            for issue in (group.root, *group.derived)
        }

    old = resolved(before)
    new = resolved(after)
    def describe(keys, items):
        return [issue_reference(items[k]) for k in sorted(keys, key=str)]
    changed = [key for key in sorted(old.keys() & new.keys(), key=str)
               if (old[key].level, old[key].stage, old[key].cause_key)
               != (new[key].level, new[key].stage, new[key].cause_key)]
    def level_counts(items):
        counts = Counter(i.level.value for i in items.values())
        return {level.value: counts[level.value] for level in RecognitionIssueLevel}
    return {"cleared_records": describe(old.keys() - new.keys(), old),
            "persistent_records": describe(old.keys() & new.keys(), new),
            "introduced_records": describe(new.keys() - old.keys(), new),
            "causality_changes": [{"before": issue_reference(old[key]), "after": issue_reference(new[key])}
                                  for key in changed],
            "issue_counts_by_level_before": level_counts(old),
            "issue_counts_by_level_after": level_counts(new),
            "escalated_root_cause_count": sum(
                new[key].level == RecognitionIssueLevel.ROOT_CAUSE
                and old[key].level != RecognitionIssueLevel.ROOT_CAUSE for key in changed),
            "introduced_root_cause_count": sum(
                new[k].level == RecognitionIssueLevel.ROOT_CAUSE for k in new.keys() - old.keys()
            )}
