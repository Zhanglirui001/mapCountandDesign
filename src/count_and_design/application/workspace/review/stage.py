"""Evidence-backed review gates for classification and overall-site OCR.

Mixed into :class:`ReviewService`: the host supplies ``recognition``, ``store``,
``revision``, ``_stage_reviews`` and the query helpers declared in
:mod:`count_and_design.application.workspace.review.service`.
"""

from dataclasses import asdict
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4
from hashlib import sha256
import base64

from PIL import Image

from ...ai_statistics.models import DrawingPageType
from ...ai_statistics.pdf_rendering import render_high_resolution_page
from ...ai_statistics.info_recognition.overall_site import (
    OverallSiteExtraction, TrackerOcrFields, TrackerFieldValue, NumStrDetail,
    InvOcrRow, InvStringCount, TRACKER_PARAMETER_METADATA,
)
from ...ai_statistics.element_recognition.agent2_adapter import Agent2ElementContract
from ...ai_statistics.element_recognition.issues import is_execution_issue
from ..contracts import EVIDENCE_SIZE_MAX, EVIDENCE_SIZE_MIN
from ..errors import ArgumentValidationError
from .corrections import pixel_box


class StageReview:
    def require_classification_review(self):
        """Require a current review of any remaining Array Layout gaps."""
        if self.classification_review()["layout_gaps"] and self._stage_reviews.get("0", {}).get("classification_review_policy") != 2:
            raise ValueError("Agent1 requires classification re-review: inspect and resolve the remaining layout gaps")

    def correction_base(self):
        s = self.sync()
        if self._source_changed:
            raise ValueError("Source PDF changed; reimport")
        if s.element_recognition_result is not None:
            return self.result()
        if not {"0", "1"} <= self._stage_reviews.keys():
            raise ValueError("Review Agent1 and Agent2 before recovering Agent3")
        from ...ai_statistics.models import ReviewedTree
        from ...ai_statistics.element_recognition.contracts import ElementRecognitionResult
        return ElementRecognitionResult(ReviewedTree())

    def classification_review(self, margin: float | None = None, *, compact=False):
        from count_and_design.application.config import GeometryConfig
        margin = GeometryConfig.from_env().classification_review_margin if margin is None else margin
        s = self.recognition.snapshot
        pages = []
        for p in s.page_classification.pages if s.page_classification else ():
            raw = p.source.raw or {}
            scores = raw.get("category_scores", [])
            score = max((v.get("score", -1) for v in scores), default=p.source.confidence)
            threshold = raw.get("min_score")
            pages.append({"page_number": p.page_number, "page_type": p.page_type,
                          "score": score, "threshold": threshold,
                          "category_scores": sorted(scores, key=lambda v: v.get("score", -1), reverse=True)[:3] if compact else scores,
                          "near_threshold": threshold is not None and score is not None
                          and abs(score - threshold) <= margin})
        overall = [p["page_number"] for p in pages if p["page_type"] == "Overall Layout"]
        layout = [p["page_number"] for p in pages if p["page_type"] == "Array Layout"]
        gaps = [n for n in range(min(layout), max(layout) + 1) if n not in layout] if layout else []
        neighbors = {n + d for n in overall + layout for d in (-1, 1)
                     if 1 <= n + d <= s.page_count}
        suspicious = [{"page_number": p["page_number"],
                       "reasons": (["near_threshold"] if p["near_threshold"] else []) +
                                  (["layout_gap"] if p["page_number"] in gaps else [])}
                      for p in pages if p["near_threshold"] or p["page_number"] in gaps]
        return {"overall_pages": overall, "layout_pages": layout, "pages": pages,
                "category_scores_truncated": compact,
                "layout_gaps": gaps, "boundary_neighbors": sorted(neighbors - set(layout)),
                "mandatory_review_pages": gaps,
                "optional_review_pages": sorted(p["page_number"] for p in pages
                                                if p["near_threshold"] and p["page_number"] not in gaps),
                "threshold_review_choice_required": False,
                "near_threshold_margin": margin,
                "suspicious_pages": suspicious,
                "review_pages": sorted(p["page_number"] for p in suspicious),
                "review_policy": "Layout gaps require original-image review and correction before continuing. For genuine non-layout gap pages, supply current evidence and a per-page reason in gap_resolutions. Near-threshold pages are optional review targets. Record reviewed only with current evidence for those pages.",
                "rule": "Scores are embedding similarities, not probabilities. Discontinuity mandates review, not forced Array Layout classification. Do not inspect clean pages."}

    def information_review(self):
        rows = self.recognition.snapshot.overall_site_extractions
        from ...ai_statistics.info_recognition import build_agent4_input
        findings = []
        for r in rows:
            if r.raw.get("extraction_status") == "failed":
                findings.append({"page_number": r.page_number, "code": "table_extraction_failed"})
                continue
            if not r.tracker_ocr_fields:
                findings.append({"page_number": r.page_number, "code": "missing_tracker_fields"})
            if not r.inv_list or not r.inv_rows:
                findings.append({"page_number": r.page_number, "code": "incomplete_inv_structure"})
            if r.inv_count != len(set(r.inv_list)) or len(r.inv_list) != len(set(r.inv_list)):
                findings.append({"page_number": r.page_number, "code": "inv_count_or_duplicate_mismatch"})
            if set(r.inv_list) != {v.identifier for v in r.inv_rows}:
                findings.append({"page_number": r.page_number, "code": "inv_list_row_mismatch"})
        return {"extractions": [asdict(r) for r in rows], "findings": findings,
                "derived_totals": build_agent4_input(rows) if rows else {},
                "tracker_definitions": [asdict(t) for t in self.recognition.workflow.agent2_tracker_definitions],
                "checks": ["Triage the existing extracted fields, warnings and totals first; list concrete missing or inconsistent items.",
                           "Fetch original crops only for a specific doubt or correction; do not reread all overall tables by default.",
                           "INV rows are the available Agent2 structure; do not invent Node hierarchy absent from the drawing."]}

    def diagnostics(self):
        s = self.recognition.snapshot
        result = s.element_recognition_result
        expected = [p.page_number for p in s.page_classification.pages
                    if p.page_type == "Array Layout"] if s.page_classification else []
        returned = [p.page_number for p in result.pages] if result else []
        return {"error": s.error_message, "stage_statuses": [v.value for v in s.stage_statuses],
                "last_step": s.element_progress_current_step,
                "last_page_number": s.element_progress_page_number,
                "last_detail": s.element_progress_detail,
                "active_tasks": [asdict(t) for t in s.element_progress_active_tasks],
                "last_failure": s.element_failure_context,
                "expected_layout_pages": expected, "returned_pages": returned,
                "missing_result_pages": sorted(set(expected) - set(returned)),
                "execution_issues": [self._execution_issue_payload(i) for i in result.all_issues
                                     if is_execution_issue(i)] if result else [],
                "raw": result.raw if result else {},
                "failure_localization": "Use last_step/page/detail and active tasks as failure context. With parallel tasks these are candidates, not proof of the failing page. Original evidence is available even without output."}

    @staticmethod
    def _execution_issue_payload(issue):
        return {
            **asdict(issue),
            "stage": issue.stage.value,
            "level": issue.level.value,
            "cause_key": list(issue.cause_key) if issue.cause_key is not None else None,
        }

    def original_evidence(self, page_number, bbox, max_size, *, native=False):
        if type(max_size) is not int or not EVIDENCE_SIZE_MIN <= max_size <= EVIDENCE_SIZE_MAX:
            raise ValueError(f"max_size must be in {EVIDENCE_SIZE_MIN}..{EVIDENCE_SIZE_MAX}")
        data = render_high_resolution_page(self.recognition.snapshot.pdf_path, page_number - 1,
                                           width=3200, height=3200)
        img = Image.open(BytesIO(data)).convert("RGB")
        size = SimpleNamespace(image_width=img.width, image_height=img.height)
        native_bounds = None
        if native:
            from .evidence_images import native_pdf_crop
            detailed, native_bounds = native_pdf_crop(self.recognition.snapshot.pdf_path, page_number,
                size, pixel_box(bbox, size), max_size)
            img.close()
            img = detailed
        elif bbox is not None:
            img = img.crop(pixel_box(bbox, size).to_tuple())
        img.thumbnail((max_size, max_size))
        stream = BytesIO()
        img.save(stream, "PNG")
        evidence_id = uuid4().hex
        directory = self.store.evidence_directory(evidence_id)
        path = self.store.write_bytes(directory / "original.png", stream.getvalue())
        metadata = {"evidence_id": evidence_id, "project_id": self.project_id,
                    "revision": self.revision, "page_number": page_number,
                    "bbox": bbox or [0, 0, 1, 1], "source_pdf": str(self.recognition.snapshot.pdf_path),
                    "source_image_sha256": sha256(data).hexdigest(),
                    "has_element_output": False,
                    "image_width": size.image_width, "image_height": size.image_height,
                    "classification": next((p for p in self.classification_review(compact=True)["pages"]
                                            if p["page_number"] == page_number), None),
                    "agent2": [asdict(r) for r in self.recognition.snapshot.overall_site_extractions
                               if page_number in self._extraction_pages(r)]}
        if native_bounds is not None:
            metadata.update(requested_bbox=bbox, bbox=self._normalized_box(asdict(native_bounds), size),
                image_frame={"source": "pdf_native_crop", "recognition_bbox": asdict(native_bounds),
                             "width": img.width, "height": img.height},
                source_image_sha256=sha256(stream.getvalue()).hexdigest())
        self.store.write_json(directory / "evidence.json", metadata)
        self.store.add_evidence(evidence_id, self.revision, page_number)
        return {"metadata": metadata, "images": [{"type": "image", "mimeType": "image/png",
                "path": str(path.resolve()), "data": base64.b64encode(stream.getvalue()).decode()}]}

    def _covered(self, evidence_ids):
        covered = set()
        for key in evidence_ids:
            item = self.store.evidence_entry(key) if isinstance(key, str) else None
            if item is None or item[0] != self.revision:
                raise ArgumentValidationError("Evidence missing or stale; fetch fresh evidence", details={
                    "field": "evidence_ids", "reason": "evidence_required", "invalid_evidence_ids": [key],
                    "review_revision": self.revision, "next_action": "get_project_context",
                    "recovery": {"kind": "refresh_evidence", "op": "get_project_context"},
                })
            covered.add(item[1])
        return covered

    @staticmethod
    def _extraction_pages(row):
        return {row.page_number, *row.raw.get("consolidated_page_numbers", ())}

    def preview_stage_corrections(self, project_id, base_revision, stage, changes, evidence_ids, reason, *, partial=False):
        self._check(project_id, base_revision)
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Supply an evidence-grounded reason")
        covered = self._covered(evidence_ids)
        if type(stage) is not int or stage not in (0, 1) or not isinstance(changes, list) or not changes:
            raise ValueError("stage must be 0/1 with nonempty changes")
        s = self.recognition.snapshot
        impact = {}
        if stage == 0:
            if partial:
                raise ValueError("partial applies to Overall extractions only")
            known = {p.page_number for p in s.page_classification.pages} if s.page_classification else set()
            for c in changes:
                if set(c) != {"page_number", "page_type"} or type(c["page_number"]) is not int or c["page_number"] not in known or c["page_type"] not in {kind.value for kind in DrawingPageType}:
                    raise ValueError("Classification changes require valid page_number and page_type")
            candidate = changes
            numbers = {c["page_number"] for c in changes}
        else:
            # Accept the same full extraction schema returned by information_review.
            candidate = tuple(self._extraction(c) for c in changes)
            if len({r.page_number for r in candidate}) != len(candidate):
                raise ValueError("Duplicate extraction pages")
            overall = set(self.classification_review()["overall_pages"])
            groups = [self._extraction_pages(r) for r in candidate]
            represented = set().union(*groups)
            numbers = represented
            if partial:
                existing = {frozenset(self._extraction_pages(row)): row for row in s.overall_site_extractions}
                replacements = {frozenset(self._extraction_pages(row)): row for row in candidate}
                if len(replacements) != len(candidate) or not replacements.keys() <= existing.keys():
                    raise ValueError("Partial corrections must preserve each edited Overall page group")
                existing.update(replacements)
                candidate = tuple(existing.values())
                groups = list(existing)
                represented = set().union(*groups)
            if represented != overall or sum(map(len, groups)) != len(represented):
                raise ValueError("Supply complete extractions for every Overall Site page")
            contract = Agent2ElementContract.from_overall_site(candidate)
            from ...ai_statistics.info_recognition import build_agent4_input

            impact = {"tracker_definitions": [asdict(t) for t in contract.tracker_definitions],
                      "inv_names": list(contract.inv_names),
                      "remaining_page_groups": [sorted(group) for group in groups],
                      "derived_totals_before": build_agent4_input(s.overall_site_extractions),
                      "derived_totals": build_agent4_input(candidate)}
        if not numbers <= covered:
            raise ArgumentValidationError("Every edited page requires current evidence", details={
                "field": "evidence_ids", "reason": "evidence_required", "review_revision": self.revision,
                "required_pages": sorted(numbers), "missing_pages": sorted(numbers - covered),
                "next_action": "get_review_evidence", "recovery": {"kind": "read_evidence", "op": "get_review_evidence"},
            })
        token = uuid4().hex
        self.store.add_preview(token, (self.revision, "stage", stage, candidate, changes, evidence_ids, reason))
        return {"preview_id": token, "stage": stage, "changes": changes,
                "invalidates": [1, 2, 3] if stage == 0 else [2, 3],
                "tracker_definitions": [], **impact}

    @staticmethod
    def _extraction(c):
        if type(c.get("page_number")) is not int or type(c.get("inv_count", 0)) is not int or c.get("inv_count", 0) < 0:
            raise ValueError("Invalid extraction page/count")
        fields = []
        for t in c.get("tracker_ocr_fields", []):
            fields.append(TrackerOcrFields(**{k: TrackerFieldValue(**t[k]) for k in
                          ("module_model", "module_stc_dc_rating_w", "string_count", "num_str")},
                          **{k: TrackerFieldValue(**t[k]) for k in TRACKER_PARAMETER_METADATA if k in t},
                          num_str_details=tuple(NumStrDetail(**d) for d in t.get("num_str_details", []))))
        return OverallSiteExtraction(**{**c, "tracker_ocr_fields": tuple(fields),
            "inv_list": tuple(c.get("inv_list", [])), "warnings": tuple(c.get("warnings", [])),
            "inv_rows": tuple(InvOcrRow(r["identifier"], tuple(InvStringCount(**v) for v in r.get("string_counts", [])))
                              for r in c.get("inv_rows", []))})

    def apply_stage_preview(self, preview, project_id, base_revision, preview_id, request_id):
        _, _, stage, candidate, changes, evidence_ids, reason = preview
        before = self.classification_review() if stage == 0 else self.information_review()
        path = self.store.resolve(f"corrections/{uuid4().hex}.json")
        record = {"stage": stage, "before": before, "changes": changes,
                  "reason": reason, "evidence_ids": evidence_ids, "request_id": request_id}
        self.store.write_json(path, {**record, "status": "prepared"})
        revision_before_commit = self.revision
        if stage == 0:
            for c in candidate:
                self.recognition.update_page_classification(c["page_number"], c["page_type"])
        else:
            snapshot = self.recognition.snapshot
            if snapshot.element_recognition_result is None:
                self.recognition.replace_overall_site_extractions(candidate)
            else:
                self.recognition.update_overall_site_review(candidate, snapshot.overall_site_orientation)
        self._save_history()
        self.sync()
        receipt = {"project_id": project_id, "revision": self.revision,
                   "request_id": request_id, "audit_path": str(path.resolve())}
        if stage == 0:
            pages = self.classification_review(compact=True)["pages"]
            receipt["applied_changes"] = changes
            receipt["classification_counts"] = {
                kind: sum(p["page_type"] == kind for p in pages)
                for kind in (page_type.value for page_type in DrawingPageType)
            }
        self.store.add_receipt(request_id, (project_id, base_revision, preview_id), receipt)
        self.store.add_history({"receipt": receipt, "stage": stage, "changes": changes})
        after = self.classification_review() if stage == 0 else self.information_review()
        self.store.write_json(path, {**record, "after": after, "status": "applied", "receipt": receipt})
        # sync() already announced a revision change; otherwise announce the commit.
        if self.revision == revision_before_commit:
            self._emit_change()
        return receipt

    def confirm_stage_review(self, project_id, base_revision, stage, evidence_ids, notes,
                             panel_orientation=None, gap_resolutions=None,
                             threshold_review_decision=None, accept_layout_gaps=False):
        self._check(project_id, base_revision)
        if type(accept_layout_gaps) is not bool or (accept_layout_gaps and stage != 0):
            raise ValueError("accept_layout_gaps is a boolean classification-only confirmation")
        if type(stage) is not int or stage not in (0, 1, 2) or not isinstance(notes, str) or not notes.strip():
            raise ValueError("Supply stage 0/1/2 and review notes")
        if panel_orientation is not None and (stage != 1 or panel_orientation not in
                {"P-N", "P-S", "P-E", "P-W", "P-B", "N-B"}):
            raise ValueError("Supply panel_orientation P-N/P-S/P-E/P-W/P-B/N-B for stage 1 only")
        inspected = self._covered(evidence_ids)
        if stage == 0:
            review = self.classification_review()
            gaps = set(review["layout_gaps"])
            resolutions = gap_resolutions or []
            if not isinstance(resolutions, list) or any(
                not isinstance(r, dict) or set(r) != {"page_number", "reason"}
                or type(r["page_number"]) is not int or not isinstance(r["reason"], str)
                or not r["reason"].strip() for r in resolutions
            ):
                raise ValueError("gap_resolutions requires page_number and a nonempty original-image reason")
            resolved = {r["page_number"] for r in resolutions}
            if (not accept_layout_gaps or resolutions) and (
                len(resolved) != len(resolutions) or resolved != gaps or not gaps <= inspected
            ):
                raise ValueError("Layout gaps require original-image review and correction; every remaining non-layout gap needs current evidence and a gap_resolutions reason")
            if threshold_review_decision not in (None, "reviewed", "declined"):
                raise ValueError("threshold_review_decision must be reviewed, declined, or omitted")
            optional = set(review["optional_review_pages"])
            if threshold_review_decision == "reviewed" and not optional <= inspected:
                raise ValueError("Reviewed near-threshold pages require current original-image evidence")
        elif gap_resolutions is not None or threshold_review_decision is not None:
            raise ValueError("Classification review options apply to stage 0 only")
        if stage == 1:
            snapshot = self.recognition.snapshot
            if snapshot.overall_site_retry_pending:
                raise ValueError("Finish Agent2 recognition before confirming")
            Agent2ElementContract.from_overall_site(snapshot.overall_site_extractions)
        if stage == 2:
            result = self.result()
            self.workflow.require_consistent_row_polarity()
            diagnostics = self.diagnostics()
            required = set(diagnostics["expected_layout_pages"])
            if diagnostics["missing_result_pages"]:
                raise ValueError("Cannot confirm while layout pages lack output")
            if any(not any(d.kind == "Node" for d in p.detections) for p in result.pages
                   if p.page_number in required):
                raise ValueError("Cannot confirm empty layout pages; recover Nodes or correct classification")
        from ...ai_statistics.models import AIStatisticsStageStatus
        if self.recognition.snapshot.stage_statuses[stage] not in {AIStatisticsStageStatus.RESULT_READY,
                AIStatisticsStageStatus.NEEDS_CONFIRM, AIStatisticsStageStatus.CONFIRMED}:
            raise ValueError("Stage is not ready for review")
        revision_before_commit = self.revision
        if stage == 1:
            if panel_orientation is not None:
                self.recognition.update_overall_site_review(
                    self.recognition.snapshot.overall_site_extractions, panel_orientation)
            self.recognition.workflow.require_panel_orientation()
        snapshot = self.recognition.snapshot
        if (
            snapshot.stage_statuses[stage] != AIStatisticsStageStatus.CONFIRMED
            or snapshot.selected_stage.index == stage
        ):
            self.recognition.set_current_stage(stage)
            self.recognition.confirm_current_stage()
        self.sync()
        self._stage_reviews[str(stage)] = {"revision": self.revision, "notes": notes,
                                          "evidence_ids": evidence_ids,
                                          "review_mode": "result_triage",
                                          "inspected_pages": sorted(inspected)}
        if stage == 0:
            self._stage_reviews["0"].update(classification_review_policy=2,
                gap_resolutions=resolutions, threshold_review_decision=threshold_review_decision)
            self._stage_reviews["0"]["user_accepted_layout_gaps"] = sorted(gaps) if accept_layout_gaps else []
        self.store.write_json("stage-reviews.json", self._stage_reviews)
        status = self.status()
        # sync() already announced a revision change; otherwise announce the commit.
        if self.revision == revision_before_commit:
            self._emit_change()
        return status
