"""Audited, evidence-bound bulk catalog/page name correction."""
from uuid import uuid4
from ...ai_statistics.inv_name_review import prepare_inv_names
from .verification import issue_changes


class InvNameReview:
    def preview_inv_names(self, project_id, base_revision, renames, evidence_ids, reason):
        self._check(project_id,base_revision)
        if not isinstance(reason,str) or not reason.strip():
            raise ValueError("Supply an evidence-based reason")
        prepared = prepare_inv_names(self.workflow,renames)
        before = self.result()
        pages = {p.page_number for p in before.pages if p.inv_name in renames}
        pages.update(e.page_number for e in self.workflow.snapshot.overall_site_extractions
                     if any(n in renames for n in e.inv_list) or any(row.identifier in renames for row in e.inv_rows))
        if not pages:
            raise ValueError("No catalog or layout page contains the requested names")
        operations = [{"op":"rename_inv","page_number":p,"name":"evidence-only","reason":reason} for p in sorted(pages)]
        self.check_preview_evidence(project_id,base_revision,operations,evidence_ids)
        token = uuid4().hex
        self.store.add_preview(token,(self.revision,"inv_names",prepared,dict(renames),list(evidence_ids),reason))
        return {"preview_id":token,"project_id":project_id,"revision":self.revision,
                "renames":renames,"page_numbers":sorted(pages),"preserves_geometry_and_rows":True,
                "issue_changes":issue_changes(before,prepared["result"])}

    def apply_inv_names(self, preview, project_id, base_revision, preview_id, request_id):
        _,_,prepared,renames,evidence_ids,reason = preview
        before = self.result()
        path = self.store.resolve(f"corrections/{uuid4().hex}.json")
        record = {"kind":"inv_names","request_id":request_id,"renames":renames,"reason":reason,
                  "evidence_ids":evidence_ids,"before":self.workflow.history_payload()}
        self.store.write_json(path,{**record,"status":"prepared"})
        self.recognition.publish_prepared_inv_names(prepared)
        self._save_history()
        self.sync()
        actual = self.result()
        receipt = {"project_id":project_id,"revision":self.revision,"request_id":request_id,
            "audit_path":str(path),"renames":renames,
            "preview_matches_published":actual==prepared["result"] and self.workflow.snapshot.overall_site_extractions==prepared["extractions"],
            "preserved_geometry_and_rows": all(a.nodes==b.nodes and a.clusters==b.clusters for a,b in zip(before.reviewed_tree.invs,actual.reviewed_tree.invs)),
            "issue_changes":issue_changes(before,actual)}
        self.store.add_receipt(request_id,(project_id,base_revision,preview_id),receipt)
        self.store.add_history({"receipt":receipt,"kind":"inv_names"})
        for stage in ("1","2"):
            self._stage_reviews.pop(stage,None)
        self.store.write_json(path,{**record,"status":"applied","after":self.workflow.history_payload(),"receipt":receipt})
        return receipt
