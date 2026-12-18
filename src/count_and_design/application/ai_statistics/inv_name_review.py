"""Pure preparation of catalog and page renames, preserving physical results."""
from dataclasses import replace
from collections import Counter


def prepare_inv_names(workflow, renames):
    from .element_recognition.agent2_adapter import inv_string_counts_from_overall_site
    from .element_recognition.issue_review import refresh_review_issues
    from .element_recognition.inv_name_matching import match_inv_names
    from .element_recognition.polarity_review import annotate_row_polarity
    snapshot = workflow.snapshot
    before = snapshot.element_recognition_result
    if before is None:
        raise ValueError("INV review requires an existing element result")
    if not isinstance(renames, dict) or not renames or any(
            not isinstance(k,str) or not k.strip() or not isinstance(v,str) or not v.strip()
            or k != k.strip() or v != v.strip() for k,v in renames.items()):
        raise ValueError("Supply exact nonempty old-name to new-name mappings")
    names = workflow.agent2_inv_names
    known = set(names) | {inv.name for inv in before.reviewed_tree.invs}
    if set(renames) - known:
        raise ValueError("Unknown old INV name")
    updated_names = tuple(renames.get(n,n) for n in names)
    if len(updated_names) != len(set(updated_names)):
        raise ValueError("INV renames would create duplicate catalog names")
    old_counts = Counter(inv.name for inv in before.reviewed_tree.invs)
    new_counts = Counter(renames.get(inv.name,inv.name) for inv in before.reviewed_tree.invs)
    if any(count > max(old_counts.get(name,0),1) for name,count in new_counts.items()):
        raise ValueError("INV renames would merge distinct layout branches")
    extractions = tuple(replace(e, inv_list=tuple(renames.get(n,n) for n in e.inv_list),
        inv_rows=tuple(replace(row,identifier=renames.get(row.identifier,row.identifier)) for row in e.inv_rows))
        for e in snapshot.overall_site_extractions)
    after = replace(before, reviewed_tree=replace(before.reviewed_tree,invs=tuple(
        replace(inv,name=renames.get(inv.name,inv.name)) for inv in before.reviewed_tree.invs)),
        pages=tuple(replace(p,inv_name=renames.get(p.inv_name,p.inv_name)) for p in before.pages),
        raw={**before.raw, "agent2_inv_names": [
            renames.get(name, name) for name in before.raw.get("agent2_inv_names", names)
        ]})
    after = refresh_review_issues(after,before,tracker_definitions=workflow._tracker_definitions,
                                 expected_inv_names=updated_names)
    after = annotate_row_polarity(replace(after,inv_name_matches=match_inv_names(
        updated_names,(inv.name for inv in after.reviewed_tree.invs))))
    return {"result":after,"extractions":extractions,"expected_names":updated_names,
            "expected_counts": inv_string_counts_from_overall_site(extractions) if extractions else tuple(
                replace(c,inv_name=renames.get(c.inv_name,c.inv_name)) for c in workflow._agent2_inv_string_counts),
            "settings":tuple(replace(s,inv_name=renames.get(s.inv_name,s.inv_name)) for s in workflow._inv_recognition_settings)}
