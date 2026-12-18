"""Small transport views; full preview feedback and applied audits remain on disk."""


def compact_validation(validation):
    """Retain actionable comparisons without repeating the entire Count tree."""
    if validation.get("detail") == "mismatches":
        return dict(validation)
    compact = {key: validation[key] for key in
               ("passed", "calculated_grand_total", "ocr_grand_total") if key in validation}
    compact["detail"] = "mismatches"
    differences = validation.get("differences", ())
    if "differences" in validation:
        compact["differences"] = [item for item in differences
                                  if item["calculated_total"] != item["ocr_total"]]
        compact["differing_nodes"] = len(compact["differences"])
        compact["compared_nodes"] = len(differences)
    if "inv_comparisons" in validation:
        missing_ocr = [node for item in validation["inv_comparisons"] for node in item.get("nodes", ())
                       if node.get("ocr_total_present") is False]
        compact["missing_ocr_nodes"] = [
            {key: node[key] for key in ("inv_name", "node_name", "recognition_id", "source") if key in node}
            for node in missing_ocr]
        compact["inv_comparisons"] = [
            {key: item[key] for key in ("inv_name", "page", "recognition_id", "calculated_total", "ocr_total")
             if key in item}
            for item in validation["inv_comparisons"]
            if item["calculated_total"] != item["ocr_total"]
            or any(node["calculated_total"] != node["ocr_total"] or node.get("ocr_total_present") is False
                   for node in item.get("nodes", ()))
        ]
        compact["compared_invs"] = len(validation["inv_comparisons"])
    if "tracker_comparisons" in validation:
        compact["tracker_comparisons"] = [
            {key: item[key] for key in ("tracker_type", "structure_total", "ocr_total") if key in item}
            for item in validation["tracker_comparisons"]]
    return compact


def compact_feedback(value):
    if not isinstance(value,dict):
        return value
    compact = {k:v for k,v in value.items() if k not in {
        "changed_node_details","semantic_pages","continuation_layouts","issues","corrections"}}
    if "corrections" in value:
        compact["correction_count"] = len(value["corrections"])
    for key in ("repair_effects","latest_effects"):
        if key not in compact:
            continue
        effects = compact[key]
        compact[key] = {k:v for k,v in effects.items() if k not in {
            "nodes","boxes","cab_segments","diagnostics_before","diagnostics_after","dependency_groups"}}
        compact[key]["nodes"] = [{"entity_id":n["entity_id"],"page_number":n["page_number"],
            "changes":n["changes"],"row_change_count":n.get("row_change_count",len(n.get("row_changes",{})))} for n in effects.get("nodes",[])]
        compact[key]["detail_counts"] = {**effects.get("detail_counts",{}),
            **{k:len(effects[k]) for k in ("boxes","cab_segments","diagnostics_before","diagnostics_after","dependency_groups") if k in effects}}
    for key in ("repair_checks","final_checks"):
        checks = compact.get(key)
        if isinstance(checks,dict):
            compact[key] = {k:v for k,v in checks.items() if k in {"status","blockers","issue_counts_by_code"}
                            or not isinstance(v,(list,tuple,dict))}
            compact[key]["detail_counts"] = {**checks.get("detail_counts",{}),
                **{k:len(v) for k,v in checks.items() if isinstance(v,(list,tuple,dict))
                   and k != "detail_counts" and k not in compact[key]}}
    for key in ("validation","validation_before"):
        validation = compact.get(key)
        if isinstance(validation,dict):
            compact[key] = compact_validation(validation)
    for key in ("repair_plan","preview"):
        if isinstance(compact.get(key),dict):
            compact[key] = compact_feedback(compact[key])
    job = compact.get("job")
    if isinstance(job,dict) and any(k in job for k in ("repair_plan","preview")):
        compact["job"] = compact_feedback(job)
    compact["full_details_available"] = True
    return compact
