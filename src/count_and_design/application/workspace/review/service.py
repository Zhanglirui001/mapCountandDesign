"""Authoritative review state for one workspace project.

The service owns the review revision, the evidence/preview/receipt bookkeeping
and the correction and stage-review gates.  Recognition is reached through
:class:`~count_and_design.application.workspace.ports.RecognitionPort` and files
go through :class:`~count_and_design.application.workspace.store.ReviewStore`,
so the core stays free of Qt and of the GUI view model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import base64
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

from ...ai_statistics.element_recognition.debug_export import json_safe
from ...ai_statistics.element_recognition.contracts import _issue_dict
from ...ai_statistics.element_recognition.matchline import LAYOUTS_KEY
from ...ai_statistics.element_recognition.issue_causality import build_issue_groups
from ...ai_statistics.element_recognition.issues import ISSUE_DEFINITIONS, ISSUE_STAGES, IssueCode
from ...ai_statistics.element_recognition.reviewed_cab_path import ReviewedCabPathError
from ...ai_statistics.models import AIStatisticsStageStatus
from ...ai_statistics.pdf_rendering import render_high_resolution_page
from ...ai_statistics.validation.service import validation_report_to_export_payload
from ...config import RenderConfig
from ..contracts import CORRECTION_BATCH_MAX, EVIDENCE_SIZE_MAX, EVIDENCE_SIZE_MIN, REVIEW_PAGE_LIMIT_MAX
from ..errors import ArgumentValidationError, CorrectionValidationError
from ..ports import RecognitionPort
from ..store import ReviewStore
from .corrections import correct_result, pixel_box
from .node_edits import row_identity
from .other_block_regions import EXCLUSIONS_KEY, OTHER_BLOCK_RULE, other_block_candidates
from .stage import StageReview
from .project_context_review import ProjectContextReview
from .inv_names import InvNameReview
from .drawing_context import drawing_context_input
from .verification import issue_changes, result_checks, current_issues
from .repair_diagnostics import repair_diagnostics
from .repair_effects import repair_effects


def validation_data(report):
    """Expose comparisons as well as the existing Count-import payload."""
    return {
        "passed": report.passed,
        "calculated_grand_total": report.calculated_grand_total,
        "ocr_grand_total": report.ocr_grand_total,
        "differences": [asdict(item) for item in report.differences],
        "inv_comparisons": [asdict(item) for item in report.inv_comparisons],
        "tracker_comparisons": [asdict(item) for item in report.tracker_comparisons],
        "count_import": validation_report_to_export_payload(report),
    }


def validate_review_pagination(offset, limit):
    if type(offset) is not int or offset < 0:
        raise ArgumentValidationError("offset must be a non-negative integer",
                                      details={"field": "offset", "minimum": 0})
    if type(limit) is not int or not 1 <= limit <= REVIEW_PAGE_LIMIT_MAX:
        raise ArgumentValidationError(f"limit must be an integer in 1..{REVIEW_PAGE_LIMIT_MAX}",
                                      details={"field": "limit", "minimum": 1, "maximum": REVIEW_PAGE_LIMIT_MAX})


class ReviewService(InvNameReview, ProjectContextReview, StageReview):
    """Single writer of review state (workspace write-serial domain)."""

    on_change: Callable[[frozenset[str]], None] | None = None

    def __init__(
        self,
        recognition: RecognitionPort,
        store: ReviewStore | None = None,
        directory: Path | None = None,
        project_id: str | None = None,
    ) -> None:
        self.recognition = recognition
        if store is not None:
            if project_id is not None and project_id != store.project_id:
                raise ValueError("project_id does not match the supplied ReviewStore")
            if directory is not None and Path(directory).resolve() != store.directory:
                raise ValueError("directory does not match the supplied ReviewStore")
            self._store = store
        else:
            self._store = ReviewStore(directory=directory, project_id=project_id)
        self.revision = 0
        # Set by the owning workspace session (event bus hook); a coarse
        # "review state changed" hint, never a state mutation.
        self.on_change = None
        self._signature = None
        self._state_refs = ()
        self._source_fingerprint = None
        self._source_changed = False
        self._stage_reviews = {}
        self._input_revision = getattr(recognition, "input_revision", None)

    @property
    def store(self):
        return self._store

    @property
    def project_id(self):
        return self._store.project_id

    @property
    def directory(self):
        return self._store.directory

    @property
    def source_pdf_changed(self):
        return self._source_changed

    @property
    def workflow(self):
        """Recognition workflow backing this project (read-only view)."""
        return self.recognition.workflow

    @property
    def stage_reviews(self):
        """Confirmed stage reviews keyed by stage index ("0".."2")."""
        return {key: dict(value) for key, value in self._stage_reviews.items()}

    @property
    def _previews(self):
        """Compatibility view of the store's pending previews."""
        return self._store.previews

    @property
    def _evidence(self):
        """Compatibility view of the store's evidence index."""
        return self._store.evidence

    @property
    def _receipts(self):
        """Compatibility view of the store's idempotency receipts."""
        return self._store.receipts

    @property
    def _history(self):
        """Compatibility view of the store's applied-correction history."""
        return self._store.history

    def _emit_change(self):
        """Announce a review commit to the owning workspace."""
        callback = self.on_change
        if callback is not None:
            callback(frozenset({"review"}))

    def sync(self):
        input_revision = getattr(self.recognition, "input_revision", None)
        if input_revision != self._input_revision:
            self._store = ReviewStore(directory=self.directory)
            self._input_revision = input_revision
            self._signature = None
            self._source_fingerprint = None
            self._source_changed = False
            self._stage_reviews = {}
        snapshot = self.recognition.snapshot
        request = self.recognition.workflow.element_recognition_request_metadata
        fingerprint = None
        if snapshot.pdf_path is not None:
            try:
                stat = snapshot.pdf_path.stat()
                fingerprint = (str(snapshot.pdf_path), stat.st_size, stat.st_mtime_ns)
            except OSError:
                fingerprint = (str(snapshot.pdf_path), "unavailable")
        if snapshot.element_recognition_result is None or self._source_fingerprint is None:
            self._source_fingerprint = fingerprint
            self._source_changed = False
        elif fingerprint != self._source_fingerprint:
            self._source_changed = True
        # Progress notifications do not invalidate evidence. Human edits,
        # classification, metadata and model reruns do.
        result = snapshot.element_recognition_result
        # Stage transitions annotate the existing result with a timing trace.
        # Agent4 finishing must preserve Agent3's already confirmed evidence.
        result_signature = None if result is None else (
            id(result.reviewed_tree), id(result.pages), id(result.issues), id(result.inv_name_matches),
            result.recognition_version, result.equipment_family,
            tuple((key, id(value)) for key, value in result.raw.items() if key != "workflow_timeline"),
        )
        request_signature = repr(replace(request, workflow_timeline=())) if request is not None else None
        signature = (snapshot.pdf_path, id(snapshot.page_classification),
                     result_signature, (id(snapshot.overall_site_extractions), snapshot.overall_site_orientation),
                     request_signature, snapshot.drawing_context, fingerprint)
        if signature != self._signature:
            old = self._signature
            invalid_from = (0 if old is None or signature[0:2] != old[0:2] or fingerprint != old[-1] or signature[-2] != old[-2]
                            else 1 if signature[3] != old[3] else 2)
            self.revision += 1
            self._signature = signature
            self._state_refs = (snapshot.page_classification, snapshot.element_recognition_result,
                                snapshot.overall_site_extractions)
            # Human edits, classification, metadata and model reruns invalidate
            # every preview and evidence image bound to the previous revision.
            self.store.invalidate_before(self.revision)
            self._stage_reviews = {k: v for k, v in self._stage_reviews.items() if int(k) < invalid_from}
            self._emit_change()
        return snapshot

    def status(self):
        s = self.sync()
        return {
            "project_id": self.project_id, "revision": self.revision,
            "pdf_path": str(s.pdf_path) if s.pdf_path else None, "page_count": s.page_count,
            "project_type": s.drawing_context.project_type,
            "eor": s.drawing_context.eor,
            "recognition_recheck_required": s.drawing_context_requires_review,
            "running": self.recognition.is_running,
            "selected_stage": s.selected_stage.value,
            "stages": [v.value for v in s.stage_statuses],
            "error": s.error_message,
            "progress": {"classification": [s.classification_progress_completed, s.classification_progress_total],
                         "information": [s.information_progress_completed, s.information_progress_total],
                         "elements": [s.element_progress_completed, s.element_progress_total]},
            "has_result": s.element_recognition_result is not None,
            "source_pdf_changed": self._source_changed,
            "stage_reviews": dict(self._stage_reviews),
            "panel_orientation": self.recognition.workflow.panel_orientation.value,
            "required_user_input": drawing_context_input(s.drawing_context.project_type, s.drawing_context.eor) or ({
                "field": "panel_orientation", "stage": 1,
                "options": ["P-N", "P-S", "P-E", "P-W", "P-B", "N-B"],
                "option_labels": {
                    "P-N": "P-N：正极朝北", "P-S": "P-S：正极朝南",
                    "P-E": "P-E：正极朝东", "P-W": "P-W：正极朝西",
                    "P-B": "P-B：正极朝汇流箱 Box", "N-B": "N-B：负极朝汇流箱 Box",
                },
                "message": (
                    "Agent2 has finished. Supply the drawing's panel installation direction "
                    "in confirm_stage_review(stage=1, panel_orientation=...) before Agent3. "
                    "Use the project setting or drawing evidence to select a listed value."
                ),
            } if self.recognition.workflow.panel_orientation.value == "unknown"
            and s.stage_statuses[1] in {
                AIStatisticsStageStatus.RESULT_READY,
                AIStatisticsStageStatus.NEEDS_CONFIRM,
                AIStatisticsStageStatus.CONFIRMED,
            } else None),
        }

    def context(self, detail="compact", stage=None):
        if detail not in ("compact", "full"):
            raise ValueError("detail must be compact or full")
        if stage is not None and (type(stage) is not int or stage not in (0, 1, 2)):
            raise ValueError("stage must be 0, 1, 2 or null")
        s = self.sync()
        request = self.recognition.workflow.element_recognition_request_metadata
        context = {
            **self.status(),
            "detail": detail,
            "available_evidence": [{"evidence_id": key, "page_number": item[1]}
                                   for key, item in self.store.evidence_for(self.revision).items()],
            "repair_plan_tools": ["start_repair_plan", "get_repair_plan", "resume_repair_plan"],
            "correction_batch_max": CORRECTION_BATCH_MAX,
            "goal": "Extract INV > Node > Rows, Tracker quantities/string counts and Box positions from electrical/PV drawings.",
            "coordinates": "1-based PDF page; normalized xyxy, top-left origin on the aspect-preserving rendered page after PDF rotation; no preview padding. Returned detection boxes are normalized too.",
            "rules": [OTHER_BLOCK_RULE, "Use original drawing evidence; OCR totals can also be wrong.",
                      "Do not invent detections to force totals to match.",
                      "Only Nodes with changed geometry/count inputs are rebuilt; inspect their preview.",
                      "A cleared issue record is not proof of correctness; verify the targeted repair checks."],
            "tracker_definitions": [asdict(d) for d in request.tracker_definitions] if request else [],
            "expected_inv_names": list(request.expected_inv_names) if request else [],
            "panel_orientation": self.recognition.workflow.panel_orientation.value,
            "page_classification": [dict(page_number=p.page_number, page_type=p.page_type)
                                    for p in s.page_classification.pages] if s.page_classification else [],
            "supported_operations": ["initialize_page (missing layout output)", "add_detection (Node/Tracker/Box)", "update_detection (bbox/parent_id)",
                                     "delete_detection (Tracker/Box)", "merge_trackers (two evidence-confirmed horizontal fragments, same Node)",
                                     "delete_node (reparent children first)",
                                     "delete_other_block_region (evidence-confirmed unnamed region and owned Trackers)",
                                     "rename_node", "rename_inv (single-page INV)", "replace_table_rows"],
        }
        context["supported_operations"].extend(["mark_node_for_review (name, optional bbox, reason)",
                                                "resolve_node_review (entity_id, reason)"])
        context["supported_operations"].extend([
            "set_page_scale (exactly one: feet_per_inch or feet_per_pixel; recalculates page CAB lengths)",
            "recognize_scale_region (normalized bbox; background preview job, poll get_job_status for preview)",
            "update_node_properties (entity_id, box_position/panel_orientation/offset_snap_step_strings)",
            "replace_node_rows (entity_id, complete rows [{row_id?, name, entries [{rackings, length_str}]}])",
            "update_racking (entity_id, row_id, zero-based entry_index, rackings/length_str)",
            "set_matchline_layout (explicit MATCHLINE captions/paired boundaries/regions; optional Tracker fragment pairs; same-page translation only)",
            "clear_matchline_layout (entity_id; restore original-page geometry)",
        ])
        context["matchline_layouts"] = (s.element_recognition_result.raw.get(LAYOUTS_KEY, {})
                                        if s.element_recognition_result else {})
        context["page_scales"] = ([scale.to_dict() for scale in s.element_recognition_result.reviewed_tree.page_scales]
                                  if s.element_recognition_result else [])
        context["supported_operations"].extend([
            "replace_cab_segments (complete normalized line list)",
            "add_cab_segment (normalized start/end)",
            "delete_cab_segment (zero-based segment_index from current evidence)",
            "set_node_cab_path (explicit route constrained to reviewed CAB linework)",
            "clear_node_cab_path (return to automatic routing)",
            "replace_lynx_clusters (complete page Cluster/Label-Box list; stable IDs)",
            "add_lynx_box (cluster_id, box, optional node_entity_id; atomic creation and assignment)",
            "update_lynx_box (semantic entity_id, name/label/bbox/label_bbox; other Boxes preserved)",
            "delete_lynx_box (semantic entity_id; clear/reassign referencing Nodes in the same batch)",
            "set_node_box (semantic associated_box_id, empty string clears it)",
            "set_continuation_layout (cross-page rotation/uniform-scale/translation, explicit anchors and Tracker IDs)",
            "clear_continuation_layout (restore original geometry view)",
        ])
        context["inv_name_correction"] = {"preview_tool":"preview_inv_names", "apply_tool":"apply_corrections",
                                           "preserves_geometry_and_rows":True}
        context["project_context_correction"] = {"preview_tool":"preview_project_context",
            "apply_tool":"apply_corrections","preserves_pdf_and_results":True}
        if detail == "compact":
            context["supported_operations"] = [operation.split()[0] for operation in context["supported_operations"]]
        if stage in (None, 0):
            context["agent1_review"] = self.classification_review(compact=detail == "compact")
        if stage in (None, 1):
            context["agent2_review"] = self.information_review()
        if stage in (None, 2):
            result = s.element_recognition_result
            from .repair_scope import context_binding
            from .repair_worklist import repair_worklist, compact_worklist
            claims = self.store.evidence_claims()
            context["repair_worklist"] = repair_worklist(
                result, claims=claims if not self._source_changed else {},
                binding=context_binding(self) if result is not None and claims and not self._source_changed else None,
            )
            if detail == "compact":
                context["repair_worklist"] = compact_worklist(context["repair_worklist"])
            context["other_block_region_candidates"] = other_block_candidates(result) if result else []
            diagnostics = self.diagnostics()
            if detail == "compact":
                diagnostics.pop("raw", None)
            context["diagnostics"] = diagnostics
            context["issue_catalog"] = {
                code.value: {
                    "stage": ISSUE_STAGES[code].value,
                    "level": d.level.value,
                    "lifetime": d.lifetime.value,
                    "meaning": d.template,
                }
                for code, d in ISSUE_DEFINITIONS.items()
                if detail == "full" or any(code.value in group["issue_codes"]
                                           for group in context["repair_worklist"]["groups"])
            }
        return context

    def result(self):
        s = self.sync()
        if s.element_recognition_result is None:
            raise ValueError("No element recognition result is available")
        if self._source_changed:
            raise ValueError("Source PDF changed since recognition; reimport and rerun recognition")
        return s.element_recognition_result

    def require_idle(self):
        if self.recognition.is_running:
            raise ValueError("Wait for the active recognition task to finish")

    def issues(self, page_number=None, level=None, stage=None, view="groups", offset=0, limit=50, *, include_state=False):
        s = self.sync()
        result = s.element_recognition_result
        levels = ["root_cause", "derived_impact", "review_finding"]
        stages = ["detection", "table", "node_name", "geometry", "lynx_input",
                  "lynx_relation", "cab_geometry", "scale", "project", "manual"]
        if level not in (None, *levels):
            raise ArgumentValidationError("level must be root_cause, derived_impact or review_finding",
                                          details={"field": "level", "options": levels})
        if stage not in (None, *stages):
            raise ArgumentValidationError("stage must be a recognized issue stage",
                                          details={"field": "stage", "options": stages})
        if view not in ("groups", "flat"):
            raise ArgumentValidationError("view must be groups or flat",
                                          details={"field": "view", "options": ["groups", "flat"]})
        if page_number is not None and (type(page_number) is not int or page_number < 1):
            raise ArgumentValidationError("page_number must be a positive integer", details={"field": "page_number"})
        validate_review_pagination(offset, limit)
        observations = current_issues(result) if result else ()
        groups = build_issue_groups(observations)

        def matches(issue):
            return ((page_number is None or issue.page_number == page_number)
                    and (level is None or issue.level.value == level)
                    and (stage is None or issue.stage.value == stage))

        if view == "flat":
            resolved = {
                issue.key: issue
                for group in groups
                for issue in (group.root, *group.derived)
            }
            matching = [resolved[issue.key] for issue in observations if matches(resolved[issue.key])]
            total = len(matching)
            total_observations = total
            items = [self._issue_payload(issue, result) for issue in matching[offset:offset + limit]]
        else:
            matching = []
            total_observations = 0
            for group in groups:
                root_matches = matches(group.root)
                derived = tuple(issue for issue in group.derived if matches(issue))
                if not root_matches and not derived:
                    continue
                total_observations += int(root_matches) + len(derived)
                matching.append((group.root, derived))
            total = len(matching)
            items = [
                {
                    "root": self._issue_payload(root, result),
                    "derived": (
                        [] if root.code == IssueCode.MATCHLINE_DETECTED.value
                        else [self._issue_payload(issue, result) for issue in derived]
                    ),
                    "derived_count": len(derived),
                }
                for root, derived in matching[offset:offset + limit]
            ]
        value = {"project_id": self.project_id, "revision": self.revision,
                 "total": total, "total_observations": total_observations, "items": items,
                 "diagnostics": {k: v for k, v in self.diagnostics().items() if k != "raw"}}
        if include_state:
            result_stage = s.stage_statuses[2]
            if (self.recognition.recognition_queued
                    or AIStatisticsStageStatus.RUNNING in s.stage_statuses[:3]
                    or result is not None and result_stage in {AIStatisticsStageStatus.FAILED, AIStatisticsStageStatus.WAITING}):
                state = "provisional"
            else:
                state = "complete" if result is not None else "unavailable"
            next_offset = offset + len(items)
            value.update(scope="agent3_elements", stage=2, result_state=state, stage_status=result_stage.value,
                         offset=offset, limit=limit,
                         next_offset=next_offset if next_offset < total else None)
        return value

    def _issue_payload(self, issue, result):
        item = asdict(issue)
        item["stage"] = issue.stage.value
        item["level"] = issue.level.value
        item["cause_key"] = list(issue.cause_key) if issue.cause_key is not None else None
        if item["bbox"] is not None:
            page = next((p for p in result.pages if p.page_number == item["page_number"]), None) if result else None
            item["bbox"] = self._normalized_box(item["bbox"], page) if page else None
        return item

    @staticmethod
    def _normalized_box(box, page):
        return [box["x1"] / page.image_width, box["y1"] / page.image_height,
                box["x2"] / page.image_width, box["y2"] / page.image_height]

    def evidence(self, page_number, bbox=None, max_size=None, *, native=False):
        self.require_idle()
        if max_size is None:
            max_size = RenderConfig.from_env().review_evidence_max_size
        s = self.sync()
        if type(page_number) is not int or not 1 <= page_number <= s.page_count:
            raise ValueError("Unknown PDF page")
        if self._source_changed:
            raise ValueError("Source PDF changed; reimport before reviewing")
        if type(native) is not bool or native and bbox is None:
            raise ArgumentValidationError("native must be boolean and native crops require bbox", details={"field": "native"})
        result = s.element_recognition_result
        page = next((p for p in result.pages if p.page_number == page_number), None) if result else None
        if page is None:
            return self.original_evidence(page_number, bbox, max_size, native=native)
        if type(max_size) is not int or not EVIDENCE_SIZE_MIN <= max_size <= EVIDENCE_SIZE_MAX:
            raise ValueError(f"max_size must be in {EVIDENCE_SIZE_MIN}..{EVIDENCE_SIZE_MAX}")
        s = self.recognition.snapshot
        cache_epoch = (self.project_id,self.revision,self._source_fingerprint)
        if getattr(self,"_evidence_cache_epoch",None) != cache_epoch:
            self._evidence_cache_epoch = cache_epoch
            self._evidence_request_cache = {}
        cache_key = (page_number,tuple(bbox) if bbox is not None else None,max_size,native)
        cached_id = self._evidence_request_cache.get(cache_key)
        if cached_id:
            import json
            assets = self.store.evidence_directory(cached_id,create=False)
            try:
                metadata = json.loads((assets/"evidence.json").read_text(encoding="utf-8"))
                images = [{"type":"image","data":base64.b64encode((assets/f"{name}.png").read_bytes()).decode(),
                           "mimeType":"image/png","path":str(assets/f"{name}.png")} for name in ("original","overlay")]
            except FileNotFoundError:
                self._evidence_request_cache.pop(cache_key,None)
            else:
                metadata["cache_hit"] = True
                return {"metadata":metadata,"images":images}
        evidence_id = uuid4().hex
        if native:
            return self._native_evidence(page, bbox, max_size, cache_key)
        # Match recognition image dimensions.
        source_key = sha256(repr((self._source_fingerprint, page_number,
                                 page.image_width, page.image_height)).encode()).hexdigest()
        source_path = self.store.resolve(f"source-images/{source_key}.png")
        if source_path.exists():
            data = source_path.read_bytes()
        else:
            data = render_high_resolution_page(s.pdf_path, page_number - 1,
                                               width=page.image_width, height=page.image_height)
            self.store.write_bytes(source_path, data)
        original = Image.open(BytesIO(data)).convert("RGB")
        if original.size != (page.image_width, page.image_height):
            # PDFium rounds raster dimensions, and Agent3 may subsequently
            # thumbnail a 6001px edge to 6000px. Correct that rounding only.
            if (abs(original.width - page.image_width) > 2
                    or abs(original.height - page.image_height) > 2):
                raise ValueError("Rendered dimensions differ from recognition; rerun recognition")
            original = original.resize((page.image_width, page.image_height), Image.Resampling.LANCZOS)
        crop = pixel_box(bbox, page).to_tuple() if bbox is not None else (0, 0, *original.size)
        display_scale = max(1.0, max(crop[2] - crop[0], crop[3] - crop[1]) / max_size)
        font = ImageFont.load_default(size=round(13 * display_scale))
        annotated = original.copy()
        draw = ImageDraw.Draw(annotated)
        for d in page.detections:
            color = {"Node": "red", "Tracker": "blue", "Box": "green"}.get(d.kind, "orange")
            draw.rectangle(d.bbox.to_tuple(), outline=color, width=round(2 * display_scale))
            draw.text((d.bbox.x1, d.bbox.y1), d.entity_id, fill=color, font=font)
        assets = self.store.evidence_directory(evidence_id)
        images = []
        for name, img in (("original", original), ("overlay", annotated)):
            img = img.crop(crop)
            img.thumbnail((max_size, max_size))
            stream = BytesIO()
            img.save(stream, format="PNG")
            path = self.store.write_bytes(assets / f"{name}.png", stream.getvalue())
            images.append({"type": "image", "data": base64.b64encode(stream.getvalue()).decode(),
                           "mimeType": "image/png", "path": str(path.resolve())})
        snapshot_path = self.store.resolve(f"evidence-snapshots/r{self.revision}.json")
        if not snapshot_path.exists():
            self.store.write_json(snapshot_path, result.to_dict())
        # Convert just the displayed page; do not serialize every other page
        # again for each crop at the same revision.
        payload = replace(result, pages=(page,),
                          reviewed_tree=replace(result.reviewed_tree,invs=()),raw={}).to_dict()
        page_data = payload["pages"][0]
        for d in page_data["detections"]:
            d["bbox"] = self._normalized_box(d["bbox"], page)
        page_data["issues"] = [
            self._issue_payload(issue, result)
            for issue in current_issues(result)
            if issue.page_number == page_number
        ]
        # Other page geometry remains explicitly pixel-space in the full snapshot.
        metadata = {"evidence_id": evidence_id, "project_id": self.project_id,
                    "revision": self.revision, "page": page_data,
                    "other_block_region_candidates": [c for c in other_block_candidates(result) if c["page_number"] == page_number],
                    "nodes": [{"entity_id": n.recognition_id, "name": n.name,
                               "ocr_string_count": n.ocr_string_count,
                               "has_ocr_string_count": n.has_ocr_string_count,
                               "tracker_counts": [asdict(q) for q in n.tracker_counts],
                               "panel_orientation": n.panel_orientation,
                               "offset_snap_step_strings": n.offset_snap_step_strings,
                               "matchline_layout": result.raw.get(LAYOUTS_KEY, {}).get(n.recognition_id),
                               "special_row": n.special_row,
                               "box_position": n.box_position,
                               "associated_box": n.associated_box,
                               "associated_box_id": n.associated_box_id,
                               "cab_status": n.cab_status,
                               "total_cab_length": n.total_cab_length,
                               "total_horizontal_cab_length": n.total_horizontal_cab_length,
                               "total_vertical_cab_length": n.total_vertical_cab_length,
                               "rows_crossed": n.rows_crossed,
                               "manual_fields": list(n.manual_fields),
                               "rows": [{"row_id": row_identity(n, r, ri), "name": r.name, "rackings": list(r.rackings),
                                         "entries": [{"rackings": e.rackings, "length_str": e.length_str}
                                                     for e in r.racking_entries]} for ri, r in enumerate(n.rows)]}
                              for inv in result.reviewed_tree.invs for n in inv.nodes
                              if n.source.page_number == page_number],
                    "bbox": bbox or [0, 0, 1, 1],
                    "coordinates": "detections and issues: normalized xyxy; table_bbox/table_bboxes: recognition pixels",
                    "source_pdf": str(s.pdf_path),
                    "source_image_sha256": sha256(data).hexdigest(),
                    "result_path": str((assets / "result.json").resolve())}
        metadata["cab_segments"] = [{"segment_index":i,
            "start":[s.start[0]/page.image_width,s.start[1]/page.image_height],
            "end":[s.end[0]/page.image_width,s.end[1]/page.image_height]}
            for i,s in enumerate(page.cab_segments)]
        metadata["clusters"] = [{"entity_id":c.recognition_id,"name":c.name,
            "bbox":self._normalized_box(asdict(c.source.bbox),page) if c.source.bbox else None,
            "boxes":[{"entity_id":b.recognition_id,"name":b.name,"label":b.label,
                "bbox":self._normalized_box(asdict(b.source.bbox),page) if b.source.bbox else None,
                "label_bbox":self._normalized_box(asdict(b.label_bbox),page) if b.label_bbox else None}
                for b in c.boxes]} for inv in result.reviewed_tree.invs if inv.page==page_number for c in inv.clusters]
        metadata["continuation_layouts"] = {key:layout for key,layout in result.raw.get("matchline_layouts",{}).items()
            if layout.get("type")=="continuation" and page_number in {
                layout["page_number"],*(p["page_number"] for p in layout["parts"])}}
        from ...ai_statistics.element_recognition.continuation import consumed_trackers
        owners = consumed_trackers(result)
        metadata["logical_tracker_owners"] = {d.entity_id:owners[d.entity_id] for d in page.detections if d.entity_id in owners}
        metadata["manual_cab_paths"] = {n.recognition_id:[[x/page.image_width,y/page.image_height] for x,y in n.cab_path]
            for inv in result.reviewed_tree.invs for n in inv.nodes if n.source.page_number==page_number and "cab_path" in n.manual_fields}
        metadata["repair_diagnostics"] = repair_diagnostics(result, page_numbers={page_number})
        metadata["result_path"] = str(snapshot_path.resolve())
        self.store.write_json(assets / "evidence.json", metadata)
        self.store.add_evidence(evidence_id, self.revision, page_number)
        from .repair_scope import evidence_claim
        self.store.bind_evidence(evidence_id, evidence_claim(self, result, page_number))
        self._evidence_request_cache[cache_key] = evidence_id
        return {"metadata": metadata, "images": images}

    def _native_evidence(self, page, bbox, max_size, cache_key):
        """Reuse normal metadata/claims but replace raster crops with native detail."""
        from .evidence_images import native_pdf_crop
        bounds = pixel_box(bbox, page)
        # Normal metadata and proof bindings remain authoritative; this request
        # is cached separately from the native image to preserve both views.
        standard = self.evidence(page.page_number, bbox, max_size)
        original, actual = native_pdf_crop(self.recognition.snapshot.pdf_path, page.page_number, page, bounds, max_size)
        annotated = original.copy()
        draw = ImageDraw.Draw(annotated)
        sx, sy = original.width / (actual.x2 - actual.x1), original.height / (actual.y2 - actual.y1)
        font = ImageFont.load_default(size=13)
        for detection in page.detections:
            box = detection.bbox
            if box.x2 <= actual.x1 or box.x1 >= actual.x2 or box.y2 <= actual.y1 or box.y1 >= actual.y2:
                continue
            rectangle = ((box.x1-actual.x1)*sx, (box.y1-actual.y1)*sy,
                         (box.x2-actual.x1)*sx, (box.y2-actual.y1)*sy)
            color = {"Node": "red", "Tracker": "blue", "Box": "green"}.get(detection.kind, "orange")
            draw.rectangle(rectangle, outline=color, width=2)
            draw.text(rectangle[:2], detection.entity_id, fill=color, font=font)
        evidence_id = uuid4().hex
        assets = self.store.evidence_directory(evidence_id)
        metadata = {**standard["metadata"], "evidence_id": evidence_id,
                    "cache_hit": False,
                    "requested_bbox": bbox, "bbox": self._normalized_box(asdict(actual), page),
                    "image_frame": {"source": "pdf_native_crop", "recognition_bbox": asdict(actual),
                                    "width": original.width, "height": original.height}}
        images = []
        for name, img in (("original", original), ("overlay", annotated)):
            stream = BytesIO()
            img.save(stream, "PNG")
            data = stream.getvalue()
            path = self.store.write_bytes(assets / f"{name}.png", data)
            if name == "original":
                metadata["source_image_sha256"] = sha256(data).hexdigest()
            images.append({"type": "image", "mimeType": "image/png", "path": str(path.resolve()),
                           "data": base64.b64encode(data).decode()})
            img.close()
        self.store.write_json(assets / "evidence.json", metadata)
        self.store.add_evidence(evidence_id, self.revision, page.page_number)
        from .repair_scope import evidence_claim
        self.store.bind_evidence(evidence_id, evidence_claim(self, self.result(), page.page_number))
        self._evidence_request_cache[cache_key] = evidence_id
        return {"metadata": metadata, "images": images}

    def _check(self, project_id, base_revision):
        self.require_idle()
        self.sync()
        if project_id != self.project_id:
            raise ValueError("Project mismatch")
        if type(base_revision) is not int or base_revision != self.revision:
            raise ValueError(f"Revision conflict: current revision is {self.revision}; fetch fresh evidence")

    def check_preview_evidence(self, project_id, base_revision, operations, evidence_ids):
        self._check(project_id, base_revision)
        self.recognition.workflow.require_panel_orientation()
        if (not isinstance(operations, list) or not 1 <= len(operations) <= CORRECTION_BATCH_MAX
                or any(not isinstance(op, dict) for op in operations)):
            raise ArgumentValidationError(f"Supply between 1 and {CORRECTION_BATCH_MAX} correction operations",
                                          details={"field": "operations"})
        from .continuation_edits import affected_evidence_pages

        result = self.workflow.snapshot.element_recognition_result
        layouts = result.raw.get(LAYOUTS_KEY, {}) if result else {}
        pages = affected_evidence_pages(operations, layouts)
        supplied_ids = evidence_ids if isinstance(evidence_ids, list) else []
        covered = set()
        invalid_ids = []
        for key in supplied_ids:
            evidence = self.store.evidence_entry(key) if isinstance(key, str) else None
            if evidence is not None and evidence[0] == self.revision:
                covered.add(evidence[1])
                continue
            from .repair_scope import claim_valid
            claim = self.store.evidence_claim(key) if isinstance(key, str) and hasattr(self.store, "evidence_claim") else None
            reusable = result is not None and claim_valid(self, result, claim, operations)
            if (evidence is None or evidence[0] != self.revision) and not reusable:
                invalid_ids.append(key)
            else:
                covered.add(evidence[1] if evidence is not None else claim["page_number"])
        missing = pages - covered
        if supplied_ids and not invalid_ids and not missing:
            return

        affected_operations = []
        for index, operation in enumerate(operations):
            missing_for_operation = affected_evidence_pages([operation], layouts) & missing
            if missing_for_operation:
                affected_operations.append({
                    "operation_index": index, "op": operation.get("op"), "page_number": operation.get("page_number"),
                    **({"entity_id": operation["entity_id"]} if "entity_id" in operation else {}),
                    "missing_pages": sorted(missing_for_operation),
                })
        if not supplied_ids:
            message = "Supply evidence_ids from inspected images"
        elif invalid_ids:
            message = "Evidence missing or stale; fetch fresh evidence"
        else:
            message = "Every edited page requires current evidence"
        next_action = "get_review_evidence" if missing or not supplied_ids else "preview_corrections"
        raise ArgumentValidationError(message, details={
            "field": "evidence_ids", "reason": "evidence_required",
            "project_id": project_id, "review_revision": self.revision,
            "required_pages": sorted(pages), "missing_pages": sorted(missing),
            "invalid_evidence_ids": invalid_ids, "affected_operations": affected_operations,
            "next_action": next_action,
            "recovery": {"kind": "read_evidence" if next_action == "get_review_evidence" else "remove_invalid_evidence",
                         "op": next_action},
        })

    def scale_tasks(self, project_id, base_revision, operations, evidence_ids):
        self.check_preview_evidence(project_id, base_revision, operations, evidence_ids)
        from pydantic import TypeAdapter
        from .correction_schema import CorrectionOperation
        TypeAdapter(list[CorrectionOperation]).validate_python(operations)
        pages = {p.page_number: p for p in self.correction_base().pages}
        tasks = []
        numbers = set()
        for op in operations:
            if op.get("op") not in {"set_page_scale", "recognize_scale_region"}:
                continue
            number = op.get("page_number")
            if number not in pages or number in numbers:
                raise ValueError("Scale edits require distinct existing pages")
            numbers.add(number)
            if op["op"] == "recognize_scale_region":
                page = pages[number]
                tasks.append((number, str(self.workflow.snapshot.pdf_path), page.image_width,
                              page.image_height, pixel_box(op["bbox"], page)))
        return tasks

    def preview(self, project_id, base_revision, operations, evidence_ids, *, scale_results=None):
        self.check_preview_evidence(project_id, base_revision, operations, evidence_ids)
        before = self.correction_base()
        request = self.recognition.workflow.element_recognition_request_metadata
        if request is None:
            raise ValueError("Recognition metadata is unavailable")
        for op in operations:
            if op.get("op") == "initialize_page":
                data = render_high_resolution_page(self.recognition.snapshot.pdf_path, op["page_number"] - 1,
                                                   width=3200, height=3200)
                if Image.open(BytesIO(data)).size != (op.get("image_width"), op.get("image_height")):
                    raise ValueError("Initialize dimensions must match original evidence")
        try:
            candidate = correct_result(before, request, operations, scale_results=scale_results)
        except ReviewedCabPathError as exc:
            raise CorrectionValidationError(
                str(exc), page_number=exc.page_number, entity_id=exc.entity_id, field="cab_path",
            ) from exc
        except CorrectionValidationError as exc:
            if exc.details.get("field") == "associated_box_id":
                diagnoses = repair_diagnostics(
                    before, node_ids={exc.details["entity_id"]}, include_candidates=True)
                for diagnosis in diagnoses:
                    diagnosis["candidate_state"] = "before_preview"
                    diagnosis["failure_detail"] = exc.message
                    diagnosis["association_failure_reasons"] = [exc.details.get("reason", "association_validation_failed")]
                attempted = next((op for op in reversed(operations) if op.get("op") == "set_node_box"
                                  and op.get("entity_id") == exc.details["entity_id"]), None)
                if attempted is not None:
                    for diagnosis in diagnoses:
                        requested = attempted["associated_box_id"]
                        diagnosis["requested_box_id"] = requested
                exc.details["repair_diagnostics"] = diagnoses
            raise
        candidate = self.recognition.workflow.prepare_element_result_review(candidate)
        expected_nodes = {n.recognition_id for inv in before.reviewed_tree.invs for n in inv.nodes}
        expected_nodes -= {op["entity_id"] for op in operations if op["op"] in {"delete_node", "delete_other_block_region"}}
        actual_nodes = {n.recognition_id for inv in candidate.reviewed_tree.invs for n in inv.nodes}
        expected_pages = {p.page_number for p in before.pages}
        expected_pages.update(op["page_number"] for op in operations if op["op"] == "initialize_page")
        if not expected_nodes <= actual_nodes or expected_pages != {p.page_number for p in candidate.pages}:
            raise ValueError("Correction preview would lose unrelated pages or Nodes")
        report = self.recognition.workflow.validate_element_result(candidate)
        token = uuid4().hex
        old_nodes = {n.recognition_id: n for inv in before.reviewed_tree.invs for n in inv.nodes}
        preview = {"preview_id": token, "project_id": self.project_id, "revision": self.revision,
                "deleted_node_ids": sorted(old_nodes.keys() - actual_nodes),
                "deleted_tracker_ids": sorted(
                    {d.entity_id for p in before.pages for d in p.detections if d.kind == "Tracker"}
                    - {d.entity_id for p in candidate.pages for d in p.detections if d.kind == "Tracker"}),
                "changed_nodes": [n.recognition_id for inv in candidate.reviewed_tree.invs for n in inv.nodes
                                  if n != old_nodes.get(n.recognition_id)],
                "changed_node_details": [json_safe(n) for inv in candidate.reviewed_tree.invs for n in inv.nodes
                                         if n != old_nodes.get(n.recognition_id)],
                "issues_before": len(current_issues(before)), "issues_after": len(current_issues(candidate)),
                "issues": [_issue_dict(i) for i in candidate.issues] + [_issue_dict(i) for p in candidate.pages for i in p.issues],
                "validation_before": validation_data(self.recognition.workflow.validate_element_result(before)),
                "validation": validation_data(report),
                "issue_changes": issue_changes(before, candidate),
                "repair_effects": repair_effects(before, candidate, request, operations),
                "repair_checks": self.repair_checks(candidate, report, request),
                "page_scales": [s.to_dict() for s in candidate.reviewed_tree.page_scales],
                "scale_recognition": {str(n): data[2] for n, data in (scale_results or {}).items()},
                "semantic_pages": [{"page_number":p.page_number,"cab_segments":json_safe(p.cab_segments),
                    "clusters":[json_safe(c) for inv in candidate.reviewed_tree.invs if inv.page==p.page_number for c in inv.clusters]}
                    for p in candidate.pages if p.page_number in {op["page_number"] for op in operations}],
                "continuation_layouts":candidate.raw.get("matchline_layouts",{}),
                "warning": "Only Nodes with changed geometry/count inputs are rebuilt. Counts and unresolved errors require follow-up even if issue totals fall."}
        self.store.add_preview(token, (self.revision, candidate, operations, evidence_ids))
        preview["details_path"] = str(self.store.resolve(f"previews/{token}.json"))
        self.store.write_json(preview["details_path"],preview)
        return preview

    def apply(self, project_id, base_revision, preview_id, request_id):
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ValueError("request_id must contain 1..128 characters")
        fingerprint = (project_id, base_revision, preview_id)
        previous = self.store.receipt(request_id)
        if previous:
            if previous[0] != fingerprint:
                raise ValueError("request_id was already used for another correction")
            return previous[1]
        self._check(project_id, base_revision)
        preview = self.store.preview(preview_id)
        if preview is None or preview[0] != self.revision:
            raise ValueError("Preview missing or stale")
        if len(preview) > 4 and preview[1] == "inv_names":
            return self.apply_inv_names(preview, project_id, base_revision, preview_id, request_id)
        if len(preview) > 4 and preview[1] == "context":
            return self.apply_project_context(preview, project_id, base_revision, preview_id, request_id)
        if len(preview) > 4 and preview[1] == "stage":
            return self.apply_stage_preview(preview, project_id, base_revision, preview_id, request_id)
        _, candidate, operations, evidence_ids = preview
        before = self.correction_base()
        # Persist business-result before/after snapshots before publishing.
        record = {"schema_version": "codex-review-v1", "request_id": request_id,
                  "timestamp": datetime.now(timezone.utc).isoformat(),
                  "project_id": project_id, "base_revision": base_revision,
                  "source_pdf": str(self.recognition.snapshot.pdf_path),
                  "diagnostics_before": self.diagnostics(),
                  "operations": operations, "evidence_ids": evidence_ids,
                  "before": before.to_dict(), "after": candidate.to_dict()}
        path = self.store.resolve(f"corrections/{uuid4().hex}.json")
        self.store.write_json(path, {**record, "status": "prepared"})
        revision_before_commit = self.revision
        try:
            if self.recognition.snapshot.element_recognition_result is None:
                self.recognition.recover_element_result(candidate)
            else:
                self.recognition.replace_element_result(candidate)
            self._save_history()
        except Exception:
            self.store.write_json(path, {**record, "status": "failed"})
            raise
        self.sync()
        actual = self.result()
        actual_report = self.recognition.workflow.validate_element_result(actual)
        verification = self.repair_checks(actual, actual_report, self.recognition.workflow.element_recognition_request_metadata)
        receipt = {"project_id": project_id, "revision": self.revision,
                   "request_id": request_id, "audit_path": str(path.resolve()),
                   "remaining_issues": len(actual.all_issues),
                   "preview_matches_published": (
                       actual.reviewed_tree == candidate.reviewed_tree and actual.pages == candidate.pages
                       and actual.raw.get(EXCLUSIONS_KEY) == candidate.raw.get(EXCLUSIONS_KEY)
                       and actual.raw.get(LAYOUTS_KEY) == candidate.raw.get(LAYOUTS_KEY)),
                   "repair_checks": verification,
                   "issue_changes": issue_changes(before, actual),
                   "repair_effects": repair_effects(before, actual,
                       self.recognition.workflow.element_recognition_request_metadata, operations)}
        self.store.add_receipt(request_id, fingerprint, receipt)
        self.store.add_history({"receipt": receipt, "operations": operations})
        # The prepared record remains recoverable even if receipt persistence fails.
        self.store.write_json(path, {**record, "after": actual.to_dict(), "status": "applied", "receipt": receipt})
        # sync() already announced a revision change; otherwise announce the commit.
        if self.revision == revision_before_commit:
            self._emit_change()
        return receipt

    def _save_history(self):
        save = getattr(self, "save_history", None)
        if save is not None:
            save()

    def repair_checks(self, result, report, request):
        checks = result_checks(result, report, request)
        if self.workflow.snapshot.drawing_context_requires_review:
            checks["status"] = "needs_follow_up"
            checks["blockers"].append("project_context_requires_recheck")
        return checks

    def summary(self):
        self.require_idle()
        status = self.status()
        status["review_complete"] = {"0", "1", "2"} <= self._stage_reviews.keys()
        if not status["has_result"]:
            return {**status, "corrections": self._history}
        result = self.result()
        report = self.recognition.workflow.validate_element_result(result)
        checks = self.repair_checks(result, report, self.recognition.workflow.element_recognition_request_metadata)
        manual_path = self.store.write_json("manual-review.json", {"project_id": self.project_id, "revision": self.revision,
                   "source_pdf": str(self.recognition.workflow.snapshot.pdf_path),
                   "missing_node_candidates": checks["missing_node_candidates"],
                   "manual_review_queue": checks["manual_review_queue"],
                   "box_review_queue": checks["box_review_queue"],
                   "scope": "Candidates only; not counted as devices. A Node absent from both table and detections may remain undiscovered."})
        path = self.store.write_json("reviewed-result.json", {"project_id": self.project_id, "revision": self.revision,
                          "result": result.to_dict(),
                          "stage_reviews": self._stage_reviews,
                          "review_complete": status["review_complete"],
                          "repair_checks": checks,
                          "validation": validation_data(report)})
        return {**status, "remaining_issues": len(current_issues(result)),
                "manual_review_path": str(manual_path.resolve()),
                "repair_complete": checks["status"] == "checks_passed",
                "repair_checks": checks,
                "corrections": self._history, "result_path": str(path.resolve()),
                "warnings": (["Panel orientation is unknown; polarity/offset interpretation needs review"]
                             if self.recognition.workflow.element_recognition_request_metadata.default_panel_orientation.value == "unknown" else []),
                "validation": validation_data(report)}
