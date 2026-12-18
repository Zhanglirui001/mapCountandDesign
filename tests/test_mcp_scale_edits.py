"""Scale recovery must measure real geometry and preserve reviewed/manual work."""

from concurrent.futures import Future
from dataclasses import replace
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from pydantic import TypeAdapter, ValidationError

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import CabSegment
from count_and_design.application.ai_statistics.element_recognition.contracts import ElementRecognitionRequest, ElementRecognitionResult
from count_and_design.application.ai_statistics.element_recognition.lynx_service import prepare_lynx_page, refresh_lynx_issues
from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
from count_and_design.application.ai_statistics.element_recognition.issue_review import with_issues, refresh_review_issues
from count_and_design.application.ai_statistics.models import ReviewedTree
from count_and_design.application.workspace.review.correction_schema import CorrectionOperation
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.scale_edits import manual_scale, recognize_regions
from count_and_design.models.drawing_scale import DrawingScale
from test_lynx_row_routes import drawing, evidence, DEFINITIONS

pytestmark = pytest.mark.unit


def sample():
    page, inv = drawing()
    page, inv, _ = prepare_lynx_page(page, inv, replace(evidence((CabSegment((0, 50), (200, 50)),)), scale=None), DEFINITIONS)
    untouched = replace(inv, name="INV2", page=2, nodes=())
    result = refresh_lynx_issues(ElementRecognitionResult(
        ReviewedTree(project_type="LYNX", invs=(inv, untouched)), pages=(page, replace(page, page_number=2))), DEFINITIONS)
    return result, ElementRecognitionRequest((), DEFINITIONS)


def operation(**values):
    return dict(op="set_page_scale", page_number=1, reason="Measured scale on original page", **values)


def test_manual_scale_recalculates_cab_and_clears_missing_scale_without_touching_other_page():
    result, request = sample()
    assert result.reviewed_tree.invs[0].nodes[0].cab_status == "scale_missing"
    updated = correct_result(result, request, [operation(feet_per_pixel=.5)])
    node = updated.reviewed_tree.invs[0].nodes[0]
    assert node.cab_status == "auto"
    assert node.total_cab_length == "65ft"
    assert not any(i.code == "page_scale_missing" and i.page_number == 1 for i in updated.all_issues)
    assert updated.reviewed_tree.invs[1] == result.reviewed_tree.invs[1]
    assert not result.reviewed_tree.page_scales
    doubled = correct_result(updated, request, [operation(feet_per_pixel=1.)])
    assert doubled.reviewed_tree.invs[0].nodes[0].total_cab_length == "130ft"


def test_manual_values_and_rows_survive_scale_edit():
    result, request = sample()
    inv = result.reviewed_tree.invs[0]
    node = replace(inv.nodes[0], total_cab_length="123ft", manual_fields=("total_cab_length", "rows"))
    result = replace(result, reviewed_tree=replace(result.reviewed_tree, invs=(replace(inv, nodes=(node,)),)))
    updated = correct_result(result, request, [operation(feet_per_pixel=.5)])
    actual = updated.reviewed_tree.invs[0].nodes[0]
    assert actual.total_cab_length == "123ft"
    assert actual.rows == node.rows


@pytest.mark.parametrize("regional", [False, True])
def test_scale_repair_archives_only_resolved_page_scale_failures(regional):
    result, request = sample()
    failure = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1,
        entity_id="p1:provider:scale", component="scale", error_type="service",
        detail="Scale OCR failed", occurrences=("Scale OCR failed",))
    mismatch = create_issue(IssueCode.PAGE_SCALE_COORDINATES_MISMATCH,
        page_number=1, entity_id="p1:scale", page=1, frame="scale")
    retained = (
        replace(failure, page_number=2, entity_id="p2:provider:scale"),
        replace(failure, entity_id="p1:provider:cab", params={**failure.params, "component":"cab"}),
        replace(failure, entity_id="p1:provider:unknown", params={"detail":"Unknown provider failed"}),
        replace(mismatch, entity_id="p1:evidence", params={**mismatch.params, "frame":"evidence"}),
    )
    result = with_issues(result, [failure, mismatch, *retained])
    scale = DrawingScale(1, .5, 300, 200, source="auto:scale-bar:mcp-region")
    region = BoundingBox(30, 20, 270, 60)
    ops = ([dict(op="recognize_scale_region", page_number=1, bbox=[.1,.1,.9,.3],
                 reason="Measured graphic scale")] if regional else [operation(feet_per_pixel=.5)])
    updated = correct_result(result, request, ops,
        scale_results={1:(scale, region, {})} if regional else None)
    assert failure not in updated.all_issues and mismatch not in updated.all_issues
    assert all(issue in updated.all_issues for issue in retained)
    archived = updated.raw["resolved_execution_issues"]
    assert {item["entity_id"] for item in archived} == {failure.entity_id, mismatch.entity_id}
    assert archived[0]["params"] == failure.params
    assert updated.reviewed_tree.invs[0].nodes[0].total_cab_length == "65ft"
    assert any(i.code == "page_ppi_missing" and i.page_number == 1 for i in updated.all_issues)
    again = correct_result(updated, request, [operation(feet_per_pixel=.5)])
    assert again.raw["resolved_execution_issues"] == archived
    assert "resolved_execution_issues" not in result.raw


def test_existing_scale_failure_requires_explicit_confirmation_and_matching_dimensions():
    result, request = sample()
    result = correct_result(result, request, [operation(feet_per_pixel=.5)])
    failure = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1,
        entity_id="p1:provider:scale", component="scale", detail="Old scale failure")
    result = with_issues(result, [failure])
    unchanged = refresh_review_issues(result, result)
    assert failure in unchanged.all_issues
    mismatched = replace(result, reviewed_tree=replace(result.reviewed_tree,
        page_scales=(DrawingScale(1, .5, 999, 200),)))
    invalid = refresh_review_issues(mismatched, result, reviewed_scale_pages={1})
    assert failure in invalid.all_issues
    confirmed = correct_result(result, request, [operation(feet_per_pixel=.5)])
    assert failure not in confirmed.all_issues
    assert confirmed.raw["resolved_execution_issues"][0]["entity_id"] == failure.entity_id


@pytest.mark.parametrize("values", [{}, {"feet_per_inch":80., "feet_per_pixel":1.},
    {"feet_per_pixel":0.}, {"feet_per_pixel":-1.}, {"feet_per_pixel":float("nan")},
    {"feet_per_pixel":float("inf")}, {"feet_per_pixel":True}, {"feet_per_pixel":"1"}])
def test_reject_invalid_or_ambiguous_scale(values):
    result, request = sample()
    with pytest.raises(ValueError):
        correct_result(result, request, [operation(**values)])


def test_feet_per_inch_uses_pdf_size_and_does_not_guess_ppi(monkeypatch):
    result, _ = sample()
    page = result.pages[0]
    with pytest.raises(ValueError, match="PDF page size"):
        manual_scale(operation(feet_per_inch=80.), page, "")
    monkeypatch.setattr("count_and_design.application.workspace.review.scale_edits.page_pixels_per_inch", lambda *args: 200.)
    scale = manual_scale(operation(feet_per_inch=80.), page, "drawing.pdf")
    assert scale.feet_per_pixel == .4
    assert scale.to_scale_dict()["feet_per_inch"] == 80.


def test_region_requires_recognized_matching_measurement_and_updates_overlay():
    result, request = sample()
    op = dict(op="recognize_scale_region", page_number=1, bbox=[.1,.1,.9,.3], reason="Visible scale missed by YOLO")
    with pytest.raises(ValueError, match="background preview"):
        correct_result(result, request, [op])
    scale = DrawingScale(1,.5,300,200,source="auto:scale-bar:mcp-region")
    region = BoundingBox(30,20,270,60)
    updated = correct_result(result, request, [op], scale_results={1:(scale,region,{"runs":[]})})
    assert updated.pages[0].scale_bbox == region
    assert updated.reviewed_tree.invs[0].nodes[0].total_cab_length == "65ft"
    assert updated.raw["scale_repair_diagnostics"] == {"1":{"runs":[]}}
    with pytest.raises(ValueError, match="match requested"):
        correct_result(result, request, [op], scale_results={1:(scale,BoundingBox(0,0,10,10),{})})


def test_region_worker_bypasses_yolo_but_uses_production_tick_and_number_validation(monkeypatch):
    from count_and_design.application.ai_statistics.element_recognition import scale_recognition as sr
    from count_and_design.application.ai_statistics.element_recognition import drawing_ocr
    from count_and_design.application.workspace.review import scale_edits
    data = BytesIO()
    Image.new("RGB", (300,200), "white").save(data, format="PNG")
    monkeypatch.setattr(scale_edits, "render_high_resolution_page", lambda *a, **kw:data.getvalue())
    monkeypatch.setattr(sr, "render_page_crop", lambda *a, **kw:SimpleNamespace(
        image=Image.new("RGB",(300,100)), bounds=BoundingBox(0,0,300,100)))
    monkeypatch.setattr(sr, "detect_scale_bars", lambda image:(sr.ScaleBar((0.,100.,200.),20,40),))
    monkeypatch.setattr(sr.GraphicScaleProvider, "_page_dpi", lambda *a:200.)
    class OCR:
        def read_scale(self, image, *, validate, **kw):
            labels = ((0.,0.),(100.,50.),(200.,100.))
            validate(labels)
            return labels
    monkeypatch.setattr(drawing_ocr,"DrawingOcr",OCR)
    tasks = [(1,"drawing.pdf",300,200,BoundingBox(0,0,300,100))]
    scale, _, diagnostics = recognize_regions(tasks)[1]
    assert scale.feet_per_pixel == pytest.approx(.5)
    assert len(scale.reference_ticks) == 3
    json.dumps(diagnostics)
    monkeypatch.setattr(OCR,"read_scale", lambda *a, **kw:((0.,0.),(100.,90.),(200.,100.)))
    with pytest.raises(ValueError, match="recognition failed"):
        recognize_regions(tasks)


def test_schema_exposes_both_operations_and_rejects_extra_fields():
    schema = TypeAdapter(CorrectionOperation)
    assert schema.validate_python(operation(feet_per_pixel=.5)).op == "set_page_scale"
    with pytest.raises(ValidationError):
        schema.validate_python(operation(feet_per_pixel=.5, source="invented"))


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel", "stale"])
def test_workspace_background_scale_preview_is_pollable_and_rejects_late_results(tmp_path, monkeypatch, outcome):
    from threading import Event
    from support_workspace import make_workspace, BridgeHarness
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider

    recognition, review, workspace, gateway = make_workspace(
        AIStatisticsWorkflow(FakePageClassificationProvider()), tmp_path / "review")
    harness = BridgeHarness(gateway, workspace, review)
    entered, release = Event(), Event()
    review.scale_tasks = Mock(return_value=["immutable-page-task"])
    review.preview = Mock(return_value={"preview_id": "p"})

    def measure(tasks):
        assert tasks == ["immutable-page-task"]
        entered.set()
        assert release.wait(5)
        if outcome == "failure":
            raise ValueError("OCR numbers disagree")
        return {1: "validated"}

    monkeypatch.setattr("count_and_design.application.workspace.review.scale_edits.recognize_regions", measure)
    args = dict(project_id=review.project_id, base_revision=review.revision, evidence_ids=["e"],
        operations=[dict(op="recognize_scale_region", page_number=1, bbox=[0.,0.,1.,1.], reason="Verified scale")])
    try:
        response = harness.dispatch("preview_corrections", args)
        assert entered.wait(5)
        json.dumps(response)
        review.preview.assert_not_called()
        if outcome == "cancel":
            harness.dispatch("cancel_recognition")
        if outcome == "stale":
            review.preview.side_effect = ValueError("Revision conflict")
        release.set()
        status = workspace.jobs.wait(response["job_id"], 5)
        assert status.status == {"success": "succeeded", "failure": "failed",
                                 "cancel": "cancelled", "stale": "failed"}[outcome]
        job = harness.dispatch("get_job_status", {"job_id": response["job_id"]})["job"]
        json.dumps(job)
        if outcome == "success":
            assert job["preview"] == {"preview_id": "p"}
        else:
            assert "preview" not in job
        if outcome in {"cancel", "failure"}:
            review.preview.assert_not_called()
    finally:
        release.set()
        recognition.shutdown()
