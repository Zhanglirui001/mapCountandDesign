"""File-backed diagnostics and candidate recognition for the workspace."""

from dataclasses import asdict
from copy import deepcopy
from hashlib import file_digest
from io import BytesIO
import logging
from math import ceil, floor, isfinite
from pathlib import Path
from time import monotonic
from uuid import uuid4

from PIL import Image

from ..ai.types import BoundingBox
from ..ai_statistics.element_recognition.debug_export import json_safe
from ..ai_statistics.pdf_rendering import render_high_resolution_page
from ..ai_statistics.process_task import ProcessTask, RemoteTaskError, TaskCancelled
from ..ai_statistics.validation.service import validation_report_to_export_payload
from ..config import RecognitionTimeouts
from . import contracts
from .errors import InvalidArgument, RevisionConflict, WorkspaceBusy
from .jobs import JobCancelled, JobFailed
from .review.service import validate_review_pagination, validation_data

logger = logging.getLogger(__name__)

PROBES = {
    contracts.ProbeYolo: "probe_yolo",
    contracts.ProbeBlockTable: "probe_block_table",
    contracts.ProbeNodeName: "probe_node_name",
    contracts.ProbeOverallPage: "probe_overall_page",
}
PROBE_KINDS = frozenset(PROBES.values())
REVIEW_STAGES = {"0", "1", "2"}


def _unavailable(message):
    return InvalidArgument(message, code="data_unavailable")


def _page(snapshot, number):
    if type(number) is not int or not 1 <= number <= snapshot.page_count:
        raise InvalidArgument("page_number must identify a page of the current PDF")
    result = snapshot.element_recognition_result
    return next((page for page in result.pages if page.page_number == number), None) if result else None


def _drawing(review):
    status = review.status()
    if status["source_pdf_changed"]:
        raise RevisionConflict("The source PDF changed. Reimport the drawing.")
    return review.recognition.snapshot


def _identity(review):
    return {"project_id": review.project_id, "review_revision": review.revision}


def _file(path, mime_type, **metadata):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "mime_type": mime_type, "size_bytes": path.stat().st_size,
            "sha256": digest, **metadata}


def _render(path, number, dimensions=None):
    if dimensions is None:
        return render_high_resolution_page(path, number - 1)
    width, height = dimensions
    data = render_high_resolution_page(path, number - 1, width=width, height=height)
    with Image.open(BytesIO(data)) as image:
        if image.size == dimensions:
            return data
        if abs(image.width - width) > 2 or abs(image.height - height) > 2:
            raise _unavailable("Rendered dimensions differ from the recognition image. Rerun recognition.")
        output = BytesIO()
        image.resize(dimensions, Image.Resampling.LANCZOS).save(output, "PNG")
        return output.getvalue()


def get_artifact(workspace, query, _ctx):
    review = workspace.review
    snapshot = _drawing(review)
    identity = _identity(review)
    if not snapshot.pdf_path:
        raise _unavailable("Import a PDF first")
    directory = f"artifacts/{uuid4().hex}"
    if query.kind == "source_pdf":
        if query.page_number is not None or query.stage is not None or query.resolution != "page":
            raise InvalidArgument("source_pdf takes no page, stage or resolution")
        artifact = _file(snapshot.pdf_path, "application/pdf", **identity)
    elif query.kind == "page_png":
        if query.stage is not None or query.resolution not in {"page", "recognition"}:
            raise InvalidArgument("page_png takes a page and page or recognition resolution")
        page = _page(snapshot, query.page_number)
        dimensions = None
        if query.resolution == "recognition":
            if page is None:
                raise _unavailable("No recognition image dimensions are available for this page")
            dimensions = page.image_width, page.image_height
        data = _render(snapshot.pdf_path, query.page_number, dimensions)
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
        path = review.store.write_bytes(f"{directory}/page-{query.page_number}.png", data)
        artifact = _file(path, "image/png", **identity, page_number=query.page_number, width=width, height=height)
    elif query.kind == "stage_json":
        if query.page_number is not None or query.resolution != "page":
            raise InvalidArgument("stage_json takes only a stage")
        data = _stage_data(review, snapshot, query.stage)
        path = review.store.write_json(f"{directory}/stage-{query.stage}.json",
                                       {"artifact_version": 1, "stage": query.stage, **identity, "data": json_safe(data)})
        artifact = _file(path, "application/json", **identity, stage=query.stage, artifact_version=1)
    else:
        raise InvalidArgument("Unknown artifact kind")
    review.sync()
    if _identity(review) != identity:
        raise RevisionConflict("The drawing changed while the file was prepared", details=_identity(review))
    return contracts.Result.success({"artifact": artifact})


def _stage_data(review, snapshot, stage):
    if type(stage) is not int or stage not in range(4):
        raise InvalidArgument("stage must be an integer from 0 to 3")
    if stage == 0 and snapshot.page_classification is not None:
        return {"pages": [asdict(page) for page in snapshot.page_classification.pages],
                "review": review.classification_review()}
    if stage == 1 and snapshot.overall_site_extractions:
        return review.information_review()
    if stage == 2 and snapshot.element_recognition_result is not None:
        return {"recognition": snapshot.element_recognition_result.to_dict(), "diagnostics": review.diagnostics()}
    if stage == 3 and snapshot.validation_report is not None:
        return validation_data(snapshot.validation_report)
    raise _unavailable(f"Stage {stage} has no result")


def get_validation_diff(workspace, query, _ctx):
    snapshot = _drawing(workspace.review)
    report = snapshot.validation_report
    if report is None:
        raise _unavailable("Agent4 has no completed validation report")
    if query.page_number is not None:
        _page(snapshot, query.page_number)
    validate_review_pagination(query.offset, query.limit)
    rows = []
    inv_rows = []
    for inv in report.inv_comparisons:
        if query.inv is not None and query.inv not in {inv.inv_name, inv.recognition_id}:
            continue
        selected_node = False
        for node in inv.nodes:
            page = node.source.page_number or inv.page
            if query.page_number is not None and query.page_number != page:
                continue
            if query.node is not None and query.node not in {node.node_name, node.recognition_id}:
                continue
            selected_node = True
            if not node.passed or query.node is not None:
                rows.append({**asdict(node), "page_number": page, "inv_id": inv.recognition_id,
                             "diff": node.diff if node.ocr_total_present else None,
                             "calculated_present": bool(node.recognition_id or node.source.source != "agent3:table-row")})
        if not selected_node and (query.node is not None or query.page_number not in (None, inv.page)):
            continue
        if not inv.passed or any(value is not None for value in (query.inv, query.node, query.page_number)):
            inv_rows.append({"inv_name": inv.inv_name, "inv_id": inv.recognition_id, "page_number": inv.page,
                             "calculated_total": inv.calculated_total, "ocr_total": inv.ocr_total,
                             "diff": inv.diff, "passed": inv.passed})
    tracker_diffs = [asdict(item) | {"diff": item.diff} for item in report.tracker_comparisons if not item.passed]
    return contracts.Result.success(json_safe({
        **_identity(workspace.review), "passed": report.passed,
        "calculated_grand_total": report.calculated_grand_total, "ocr_grand_total": report.ocr_grand_total,
        "tracker_differences": tracker_diffs, "total": len(rows), "offset": query.offset,
        "rows": rows[query.offset:query.offset + query.limit],
        "inv_total": len(inv_rows), "inv_comparisons": inv_rows[query.offset:query.offset + query.limit],
    }))


def _count_handoff(workspace, snapshot, *, replace_existing=False, expected_project_revision=None):
    blockers = []
    if not snapshot.pdf_path:
        blockers.append({"code": "pdf_required"})
    if workspace.review.source_pdf_changed:
        blockers.append({"code": "source_pdf_changed"})
    if workspace.recognition.is_running:
        blockers.append({"code": "recognition_running"})
    missing = sorted(int(stage) for stage in REVIEW_STAGES - workspace.review.stage_reviews.keys())
    if missing:
        blockers.append({"code": "stage_review_required", "missing_stages": missing})
    if snapshot.validation_report is None:
        blockers.append({"code": "validation_not_ready", "stage_status": snapshot.stage_statuses[3].value})
    if workspace.project.project.invs and not (replace_existing and expected_project_revision is not None):
        blockers.append({"code": "replacement_required", "replace_existing": True,
                         "expected_project_revision": workspace.project_revision})
    warnings = []
    if snapshot.validation_report is not None and not snapshot.validation_report.passed:
        warnings.append("validation_differences")
    return {"ready": not blockers, "blockers": blockers, "warnings": warnings}


def agent4_status(workspace, *, job=None):
    """Read the job's verdict and the current project's import requirements."""
    snapshot = workspace.recognition.snapshot
    current = snapshot.validation_report
    if job is None:
        report = current
    elif job.status == "succeeded":
        report = workspace.recognition.jobs.result(job.operation_id)
    else:
        report = None
    return {
        "validation": {"passed": report.passed if report is not None else None,
                       "stage_status": snapshot.stage_statuses[3].value,
                       "current": report is not None and report is current},
        "count_import": _count_handoff(workspace, snapshot),
    }


def import_reviewed_to_count(workspace, command, _ctx):
    from ..ai_statistics import import_agent4_payload_to_project

    review = workspace.review
    review.require_idle()
    snapshot = _drawing(review)
    if command.project_id != review.project_id:
        raise RevisionConflict("The current drawing is different", details=_identity(review))
    if type(command.replace_existing) is not bool:
        raise InvalidArgument("replace_existing must be a boolean")
    session = workspace.project
    # The owner thread serializes GUI changes with the final version check and publication.
    if command.expected_project_revision is not None and command.expected_project_revision != workspace.project_revision:
        raise RevisionConflict("The Count project changed", details={"project_revision": workspace.project_revision})
    handoff = _count_handoff(workspace, snapshot, replace_existing=command.replace_existing,
                             expected_project_revision=command.expected_project_revision)
    if not handoff["ready"]:
        blockers = handoff["blockers"]
        if len(blockers) == 1 and blockers[0]["code"] == "replacement_required":
            raise InvalidArgument("Replacing a Count tree requires replace_existing and expected_project_revision",
                                  code="replacement_required", details={"project_revision": workspace.project_revision,
                                                                        "count_import": handoff})
        raise InvalidArgument("Complete stage review and Agent4 validation before importing", code="review_required",
                              details={"count_import": handoff, "next_action": "get_status"})
    payload = validation_report_to_export_payload(snapshot.validation_report)
    candidate = deepcopy(session.project)
    import_agent4_payload_to_project(candidate, payload)
    session.commit_replacement(candidate, "version.import_ai_statistics")
    return contracts.Result.success({
        **_identity(review), "project_revision": workspace.project_revision, "invs": len(candidate.invs),
        "nodes": sum(len(inv.nodes) for inv in candidate.invs),
        "warnings": handoff["warnings"],
    })


def retry_validation(workspace, _command, ctx):
    review = workspace.review
    review.require_idle()
    _drawing(review)
    if not REVIEW_STAGES <= review.stage_reviews.keys():
        raise InvalidArgument("Complete stage review before retrying validation", code="review_required",
                              details={"next_action": "get_status"})
    status = workspace.recognition.retry_validation()
    job = status.to_dict()
    if ctx.principal.id == "CLI":
        job.update(agent4_status(workspace, job=status))
    return contracts.Result.success({"job_id": status.operation_id, "job": job},
                                    operation_id=status.operation_id)


def _region(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 4
            or any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1 for v in value)):
        raise InvalidArgument("A region must contain four normalized xyxy coordinates")
    x1, y1, x2, y2 = value
    if x1 >= x2 or y1 >= y2:
        raise InvalidArgument("A region must have positive width and height")
    return tuple(value)


def submit_probe(workspace, command, _ctx):
    review = workspace.review
    review.require_idle()
    if any(job.kind in PROBE_KINDS for job in workspace.jobs.snapshot() if job.status in {"queued", "running"}):
        raise WorkspaceBusy("A local recognition probe is already running in this workspace")
    snapshot = _drawing(review)
    page_number = command.page_number
    image_path = getattr(command, "image_path", None)
    if (page_number is None) == (image_path is None):
        raise InvalidArgument("Supply exactly one of page_number and image_path")
    page = _page(snapshot, page_number) if page_number is not None else None
    if image_path is not None:
        image_path = Path(image_path)
        if not image_path.is_absolute() or not image_path.is_file():
            raise InvalidArgument("image_path must name an existing absolute local file")
    kind = PROBES[type(command)]
    details = {}
    if isinstance(command, contracts.ProbeYolo):
        from ..ai.yolo.runtime import BOX_MODEL_TYPE, TRACKER_MODEL_TYPE

        registered_models = (TRACKER_MODEL_TYPE, BOX_MODEL_TYPE)
        if command.model_type not in registered_models:
            raise InvalidArgument("Unknown YOLO model type", details={"options": registered_models})
        details.update(model_type=command.model_type, bbox=_region(command.bbox) if command.bbox is not None else None)
    elif isinstance(command, contracts.ProbeBlockTable):
        if not isinstance(command.regions, (list, tuple)):
            raise InvalidArgument("regions must be an array of normalized rectangles")
        details["regions"] = [_region(box) for box in command.regions]
    elif isinstance(command, contracts.ProbeNodeName):
        if (command.bbox is None) == (command.entity_id is None):
            raise InvalidArgument("Supply exactly one of entity_id and bbox")
        if command.entity_id is not None:
            node = next((item for item in page.detections if item.kind == "Node"
                         and item.entity_id == command.entity_id), None) if page else None
            if node is None:
                raise _unavailable("No matching Node on this page")
            bbox = _normalize(node.bbox.to_tuple(), page.image_width, page.image_height)
        else:
            bbox = _region(command.bbox)
        details.update(bbox=bbox, table_rows=page.table_rows if page else ())
    else:
        classification = snapshot.page_classification
        if not classification or not any(p.page_number == page_number and p.page_type == "Overall Layout" for p in classification.pages):
            raise InvalidArgument("Select a page classified as Overall Layout")
        details["overall_group"] = next((sorted(review._extraction_pages(row)) for row in snapshot.overall_site_extractions
                                         if page_number in review._extraction_pages(row)), [page_number])
    store = review.store
    identity = _identity(review)
    task = ProcessTask()
    budget = RecognitionTimeouts.from_env().cli_yolo_probe if kind == "probe_yolo" else None

    def run(job):
        relative = f"probes/{job.job_id}/result.json"
        path = store.resolve(relative)
        deadline = monotonic() + budget if budget is not None else None

        def check_cancelled():
            if job.is_cancelled():
                return True
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("YOLO probe exceeded its configured time budget")
            return False

        try:
            payload = {
                "kind": kind, "path": image_path or snapshot.pdf_path, "page_number": page_number,
                "dimensions": (page.image_width, page.image_height) if page else None,
                "directory": path.parent, **details,
            }
            candidate = task.run(_run_probe, payload, is_cancelled=check_cancelled)
        except TaskCancelled as exc:
            raise JobCancelled("Recognition probe cancelled") from exc
        except RemoteTaskError as exc:
            logger.exception("Recognition probe failed")
            raise RuntimeError(exc.message) from exc
        path = store.write_json(relative, {"artifact_version": 1, **identity, **json_safe(candidate)})
        artifact = _file(path, "application/json", **identity, artifact_version=1)
        error = candidate["candidate"].get("extraction_error")
        if error:
            raise JobFailed(error, artifact)
        return artifact

    status = workspace.jobs.submit(kind, run, cancel=task.cancel)
    return contracts.Result.success({"job_id": status.operation_id, "job": status.to_dict(), **identity},
                                    operation_id=status.operation_id)


def _pixels(box, width, height):
    x1, y1, x2, y2 = box
    return floor(x1 * width), floor(y1 * height), ceil(x2 * width), ceil(y2 * height)


def _normalize(box, width, height, x_offset=0, y_offset=0):
    x1, y1, x2, y2 = box
    return [min(1.0, max(0.0, value)) for value in
            ((x1 + x_offset) / width, (y1 + y_offset) / height, (x2 + x_offset) / width, (y2 + y_offset) / height)]


def _run_probe(payload, _send):
    kind = payload["kind"]
    path = payload["path"]
    page_number = payload["page_number"]
    data = _render(path, page_number, payload["dimensions"]) if page_number is not None else path.read_bytes()
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
        if kind == "probe_yolo":
            from ..ai.yolo.client import YoloClient

            box = _pixels(payload["bbox"], width, height) if payload["bbox"] else (0, 0, width, height)
            with image.crop(box) as cropped:
                result = YoloClient.from_defaults().detect(cropped, model_type=payload["model_type"])
            result_data = {"model_type": result.model_type, "detections": [
                {"label": item.label, "confidence": item.confidence, "class_id": item.class_id,
                 "bbox": _normalize(item.box.to_tuple(), width, height, box[0], box[1]), "source": item.source}
                for item in result.detections]}
        elif kind == "probe_node_name":
            from ..ai_statistics.element_recognition.node_label.recognizer import NodeNameRecognizer

            box = BoundingBox(*_pixels(payload["bbox"], width, height))
            name, confidence = NodeNameRecognizer().read_crop(image, box, page_number, 0, payload["table_rows"])
            result_data = {"name": name, "confidence": confidence, "bbox": payload["bbox"],
                           "table_candidates": [row.node for row in payload["table_rows"]]}
        elif kind == "probe_block_table":
            from ..ai_statistics.element_recognition.block_diagram_table import BlockDiagramTableRecognizer
            from ..ai_statistics.element_recognition.block_diagram_table.common import BlockDiagramTableError, TableLocation, TableRegion

            recognizer = BlockDiagramTableRecognizer.from_env(temp_dir=payload["directory"])
            if image.format != "PNG":
                output = BytesIO()
                image.convert("RGB").save(output, "PNG")
                data = output.getvalue()
            if payload["regions"]:
                regions = tuple(TableRegion(BoundingBox(*_pixels(box, width, height)), "explicit") for box in payload["regions"])
                location = TableLocation(regions[0].bbox, "explicit", regions=regions)
            else:
                location = recognizer.locate(None, data)
            try:
                table = recognizer.extract_table_from_location(None, data, location, strategy=recognizer.config.strategy)
            except BlockDiagramTableError as exc:
                result_data = {"extraction_error": str(exc), "location_source": location.source}
            else:
                result_data = table.to_dict()
            result_data["regions"] = [_normalize(region.bbox.to_tuple(), width, height) for region in location.regions]
        else:
            from ..ai_statistics.info_recognition.overall_site import Agent2OverallSiteRecognizer

            extraction = Agent2OverallSiteRecognizer().recognize_page(page_number, data)
            result_data = {"extraction": asdict(extraction), "overall_group": payload["overall_group"]}
    return {"kind": kind, "page_number": page_number, "width": width, "height": height, "candidate": result_data}
