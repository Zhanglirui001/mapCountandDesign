"""Audited, revision-bound project metadata correction without PDF replacement."""

from dataclasses import asdict
from uuid import uuid4

from .drawing_context import drawing_context_input


class ProjectContextReview:
    def preview_project_context(self, project_id, base_revision, project_type, eor, reason):
        self._check(project_id,base_revision)
        if self.workflow.snapshot.pdf_path is None:
            raise ValueError("Import a PDF before correcting its context")
        if drawing_context_input(project_type,eor):
            raise ValueError("Supply explicit valid project_type and eor selections")
        if not isinstance(reason,str) or not reason.strip():
            raise ValueError("Supply the user's reason for correcting project metadata")
        before = asdict(self.workflow.snapshot.drawing_context)
        after = {"project_type":project_type,"eor":eor}
        if before == after:
            raise ValueError("Project context already matches these selections")
        token = uuid4().hex
        self._previews[token] = (self.revision,"context",before,after,reason)
        return {"preview_id":token,"project_id":project_id,"revision":self.revision,
                "context_before":before,"context_after":after,"preserves_pdf_and_results":True,
                "invalidates_stage_reviews":[0,1,2],"recognition_recheck_required":True,
                "warning":"Existing outputs are preserved, not rerun or certified for the corrected context. Review required pipeline steps before confirming stages."}

    def apply_project_context(self, preview, project_id, base_revision, preview_id, request_id):
        _,_,before,after,reason = preview
        snapshot = self.workflow.snapshot
        path = self.directory/project_id/"corrections"/(uuid4().hex+".json")
        record = {"kind":"project_context","project_id":project_id,"base_revision":base_revision,
                  "request_id":request_id,"reason":reason,"context_before":before,"context_after":after,
                  "source_pdf":str(snapshot.pdf_path),"before":self.workflow.history_payload()}
        self.store.write_json(path,{**record,"status":"prepared"})
        try:
            self.recognition.update_drawing_context(**after)
            self._save_history()
        except Exception:
            self.store.write_json(path,{**record,"status":"failed"})
            raise
        self.sync()
        self._stage_reviews.clear()
        actual = self.workflow.snapshot
        matches = (asdict(actual.drawing_context)==after and actual.pdf_path==snapshot.pdf_path
                   and actual.element_recognition_result is snapshot.element_recognition_result
                   and actual.page_classification is snapshot.page_classification
                   and actual.overall_site_extractions is snapshot.overall_site_extractions)
        receipt = {"project_id":project_id,"revision":self.revision,"request_id":request_id,
                   "context_before":before,"context_after":asdict(actual.drawing_context),
                   "preview_matches_published":matches,"preserved_results":matches,
                   "recognition_recheck_required":True,"invalidated_stage_reviews":[0,1,2],
                   "audit_path":str(path.resolve())}
        self._receipts[request_id]=((project_id,base_revision,preview_id),receipt)
        self._history.append({"receipt":receipt,"kind":"project_context"})
        self.store.write_json(path,{**record,"status":"applied","after":self.workflow.history_payload(),"receipt":receipt})
        self._emit_change()
        return receipt
