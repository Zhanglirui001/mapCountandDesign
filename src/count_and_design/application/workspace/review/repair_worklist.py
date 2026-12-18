"""Read-only, dependency-aware repair targets; no rendering or proposed edits."""

from collections import Counter
from copy import deepcopy

from ...ai_statistics.element_recognition.matchline import LAYOUTS_KEY
from ...ai_statistics.element_recognition.contracts import RecognitionIssueLevel
from ...ai_statistics.element_recognition.issue_causality import build_issue_groups
from ...ai_statistics.element_recognition.issues import IssueCode
from .continuation_edits import affected_evidence_pages
from .node_edits import row_identity
from .repair_scope import scope_fingerprint
from .verification import current_issues, issue_reference


def compact_worklist(work):
    """Keep the complete scope inventory, expanding only shared causal links."""
    value = {**work, "detail": "compact"}
    value["groups"] = [
        {key: item for key, item in group.items()
         if key not in {"issue_counts_by_level", "causal_group_keys", "depends_on_scope_keys"}
         or key == "depends_on_scope_keys" and item}
        for group in work["groups"]
    ]
    value["groups"].sort(key=lambda group: (group["page_number"] is None, group["page_number"] or 0,
                                            group["node_id"] is not None, group["scope_key"]))
    value["strategy"] = (
        "Inspect the required evidence and co-plan related Node/Box/CAB/Row edits. "
        "Preview the complete dependent plan before publishing; inspect newly exposed paths/Rows "
        "and revise it without changing the project; issue count alone does not justify splitting submissions. "
        "Causal links are optional diagnostics, not a mandatory review order.")
    value["execution"] = (
        "For a coherent plan within correction_batch_max, preview_corrections then apply_corrections "
        "once after verifying the candidate has no unexplained new/worsened issues or counts. "
        "Use start_repair_plan for multiple batches or long/resumable work, with dependent edits already previewed. "
        "Do not submit incomplete dependencies merely to discover their consequences through partial publications.")
    causal = work.get("causal_groups", [])
    value["total_causal_group_count"] = len(causal)
    value["causal_groups"] = [
        {"root": {key: item for key, item in group["root"].items() if key not in {"message", "params", "cause_key"}},
         "derived_count": group["derived_count"], "scope_keys": group["scope_keys"]}
        for group in causal
        if group["derived_count"] and group["root"]["code"] != IssueCode.MATCHLINE_DETECTED.value
    ]
    value["causal_detail_policy"] = (
        "groups covers every observation in page/Node order; causal_groups is optional shared-cause context. "
        "Read list_review_issues for targeted details or full context for every causal record.")
    return value


def _dependency_rounds(pages, groups):
    """Read-only suggested scopes; independent pages need not wait for each other."""
    components = []
    for page in pages:
        numbers = set(page["related_page_numbers"]) | {page["page_number"]}
        overlapping = [component for component in components if component & numbers]
        for component in overlapping:
            numbers |= component
            components.remove(component)
        components.append(numbers)
    rounds = []
    for numbers in sorted(components, key=min):
        selected = [group for group in groups if group["page_number"] in numbers]
        rounds.append({"page_numbers": sorted(numbers),
                       "group_ids": [group["scope_key"] for group in selected],
                       "issue_count": sum(group["issue_count"] for group in selected)})
    unlocalized = [group for group in groups if group["page_number"] is None]
    if unlocalized:
        rounds.append({"page_numbers": [],
                       "group_ids": [group["scope_key"] for group in unlocalized],
                       "issue_count": sum(group["issue_count"] for group in unlocalized)})
    return rounds


def repair_worklist(result, *, claims, binding):
    """Group existing issues by actual ownership, never guessed proximity/names.

    Reusable original evidence is advertised only for an unchanged dependency
    scope. It remains the client's responsibility to have inspected that image;
    publication still runs the normal per-operation evidence guards.
    """
    if result is None:
        return {"status": "awaiting_result", "issue_count": 0, "pages": [], "groups": [], "rounds": [],
                "causal_groups": [], "issue_counts_by_level": {level.value: 0 for level in RecognitionIssueLevel}}
    nodes = {n.recognition_id: n for inv in result.reviewed_tree.invs for n in inv.nodes
             if n.recognition_id}
    owners = {key: {key} for key in nodes}
    for key, node in nodes.items():
        for index, row in enumerate(node.rows):
            owners.setdefault(row_identity(node, row, index), set()).add(key)
        if node.associated_box_id:
            owners.setdefault(node.associated_box_id, set()).add(key)
    for page in result.pages:
        for detection in page.detections:
            if detection.parent_id in nodes:
                owners.setdefault(detection.entity_id, set()).add(detection.parent_id)

    causal_groups = build_issue_groups(current_issues(result))
    matchline_impacts = {
        issue.key
        for group in causal_groups if group.root.code == IssueCode.MATCHLINE_DETECTED.value
        for issue in group.derived
    }
    observations = [issue for group in causal_groups for issue in (group.root, *group.derived)]
    groups, issue_scopes = {}, {}
    for issue in observations:
        number = issue.page_number
        targets = {key for key in owners.get(issue.entity_id, ())
                   if nodes[key].source.page_number == number}
        # Legacy row issues can lack a persisted Row ID. Recognized Node IDs
        # delimit their row suffixes; don't confuse e.g. n1 with n10.
        if not targets and issue.entity_id and ":row:" in issue.entity_id:
            targets = {key for key, node in nodes.items()
                       if node.source.page_number == number and issue.entity_id.startswith(key + ":row:")}
        grouped_by_matchline = issue.key in matchline_impacts
        node_id = next(iter(targets)) if len(targets) == 1 and not grouped_by_matchline else None
        key = f"node:{number}:{node_id}" if node_id else f"page:{number}"
        group = groups.setdefault(key, {
            "scope_key": key, "page_number": number, "node_id": node_id,
            "node_name": nodes[node_id].name if node_id else None,
            "issue_count": 0, "issue_codes": Counter(), "entity_ids": set(),
            "issue_counts_by_level": Counter(), "causal_group_keys": [],
            "depends_on_scope_keys": set(),
        })
        issue_scopes[issue.key] = key
        group["issue_count"] += 1
        group["issue_codes"][issue.code] += 1
        group["issue_counts_by_level"][issue.level.value] += 1
        if issue.entity_id and not grouped_by_matchline:
            group["entity_ids"].add(issue.entity_id)

    def reference(issue):
        return {**issue_reference(issue), "scope_key": issue_scopes[issue.key]}

    causal_work = []
    for causal in causal_groups:
        affected = sorted({issue_scopes[i.key] for i in (causal.root, *causal.derived)})
        if causal.root.code == IssueCode.MATCHLINE_DETECTED.value:
            groups[issue_scopes[causal.root.key]]["matchline_review"] = {
                "message": causal.root.message,
                "derived_count": len(causal.derived),
                "requires_user_confirmation": True,
            }
        for key in affected:
            groups[key]["causal_group_keys"].append(list(causal.root.key))
        for issue in causal.derived:
            own_scope, cause_scope = issue_scopes[issue.key], issue_scopes[issue.cause_key]
            if own_scope != cause_scope:
                groups[own_scope]["depends_on_scope_keys"].add(cause_scope)
        causal_work.append({
            "root": {**reference(causal.root), "message": causal.root.message, "params": deepcopy(causal.root.params)},
            "derived": [reference(i) for i in causal.derived], "derived_count": len(causal.derived),
            "scope_keys": affected,
            "page_numbers": sorted({groups[key]["page_number"] for key in affected
                                    if groups[key]["page_number"] is not None}),
            "node_ids": sorted({groups[key]["node_id"] for key in affected if groups[key]["node_id"]}),
        })

    pages = {}
    fingerprints = {}
    for group in groups.values():
        number, key = group["page_number"], group["scope_key"]
        group["issue_codes"] = dict(sorted(group["issue_codes"].items()))
        group["entity_ids"] = sorted(group["entity_ids"])
        group["issue_counts_by_level"] = {
            level.value: group["issue_counts_by_level"][level.value] for level in RecognitionIssueLevel}
        group["depends_on_scope_keys"] = sorted(group["depends_on_scope_keys"])
        group["reusable_evidence_ids"] = []
        for evidence_id, claim in claims.items():
            if (binding is None or claim.get("context") != binding or claim.get("page_number") != number
                    or key not in claim.get("scopes", {})):
                continue
            if key not in fingerprints:
                fingerprints[key] = scope_fingerprint(result, key)
            if claim["scopes"][key] == fingerprints[key]:
                group["reusable_evidence_ids"].append(evidence_id)
        if number is not None:
            page = pages.setdefault(number, {"page_number": number, "issue_count": 0, "group_ids": [],
                                            "related_page_numbers": sorted(affected_evidence_pages(
                                                [{"page_number": number}], result.raw.get(LAYOUTS_KEY, {})))})
            page["issue_count"] += group["issue_count"]
            page["group_ids"].append(key)
    ordered = sorted(groups.values(), key=lambda g: (
        not g["issue_counts_by_level"]["root_cause"],
        not g["issue_counts_by_level"]["review_finding"],
        g["page_number"] is None, g["page_number"] or 0,
        g["node_id"] is not None, g["scope_key"]))
    ordered_pages = [pages[number] for number in sorted(pages)]
    return {"status": "ready", "issue_count": sum(g["issue_count"] for g in ordered),
            "pages": ordered_pages, "groups": ordered,
            "causal_groups": causal_work,
            "issue_counts_by_level": {level.value: sum(g["issue_counts_by_level"][level.value] for g in ordered)
                                      for level in RecognitionIssueLevel},
            "rounds": _dependency_rounds(ordered_pages, ordered),
            "planning_order": ["source_geometry_and_scale", "box_ownership", "continuation_and_cab", "reviewed_rows", "validation"],
            "submission_policy": {
                "default": "combine_ready_groups",
                "isolates_precheck_blocked_groups": True,
                "readiness_checks": ["original_evidence_inspected_and_valid", "targets_and_parameters_known", "supported_operations", "dependency_group_complete", "no_pending_generated_ids_or_result_dependent_decisions"],
                "use_another_round_when": ["missing_or_uncertain_evidence", "needs_generated_ids", "decision_depends_on_prior_result"],
                "rounds_are": "dependency boundaries, not mandatory client submissions",
            },
            "strategy": "Inspect causal roots and independent review findings first. Derived impacts are follow-up targets, not separate repair instructions. Combine all evidence-backed ready groups in one plan, including known related Node/Box/CAB/Row edits. Defer a derived edit only when its decision depends on the upstream result, then recheck remaining impacts. Scope dependencies are inspection hints, not new atomic boundaries or automatic operation reordering; issue count alone is not a reason to split.",
            "evidence_policy": "Reuse only originals you already inspected. Listed IDs have unchanged target scopes; overlays may be stale. The normal operation-specific guards still apply.",
            "execution": "Submit ready groups once with start_repair_plan. The app packs normal work and isolates a precheck-blocked dependency group while continuing independent groups. Verify receipt_summary and blocked_batches at plan completion; refresh only unresolved or changed scopes. Never replay published work."}
