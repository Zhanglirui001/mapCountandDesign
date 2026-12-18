"""Classification admission policy without GUI windows or model processes."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import sample_agent2_extraction
from support_workspace import make_workspace
from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
from count_and_design.application.ai_statistics.models import (
    AIStatisticsStage, AIStatisticsStageStatus, PageClassification, PageClassificationResult, SourceReference,
)
from count_and_design.application.ai_statistics.page_classification import placeholder_thumbnail_png
from count_and_design.application.workspace import (
    CommandContext, ConfirmStageReview, GetProjectContext, Principal, UpdatePageClassification,
)
from count_and_design.application.workspace.review.stage import StageReview

pytestmark = pytest.mark.unit


def session(tmp_path, *, gap=False, near=False):
    review = StageReview()
    pages = tuple(PageClassification(n, "Other" if gap and n == 2 else "Array Layout",
        source=SourceReference(confidence=.49 if near else .9, raw={"min_score": .5}))
        for n in range(1, 4))
    snapshot = SimpleNamespace(page_count=3, page_classification=PageClassificationResult(pages=pages),
        stage_statuses=[AIStatisticsStageStatus.RESULT_READY],
        selected_stage=AIStatisticsStage.PAGE_CLASSIFICATION, overall_site_retry_pending=False)
    review.workflow = SimpleNamespace(snapshot=snapshot)
    review.recognition = SimpleNamespace(snapshot=snapshot, workflow=review.workflow, set_current_stage=lambda stage: None,
        confirm_current_stage=lambda: snapshot.stage_statuses.__setitem__(0, AIStatisticsStageStatus.CONFIRMED))
    review.project_id, review.revision, review.directory = "project", 1, tmp_path
    review._stage_reviews = {}
    review.store = SimpleNamespace(write_json=lambda *a: None)
    review._emit_change = lambda *a: None
    review._evidence = {f"e{n}": (1, n) for n in range(1, 4)}
    review.store.evidence_entry = review._evidence.get
    review._check = lambda *args: None
    review.sync = lambda: None
    review.status = lambda: review._stage_reviews
    return review


def confirm(review, evidence=(), **kwargs):
    return review.confirm_stage_review("project", 1, 0, list(evidence), "Classification checked", **kwargs)


def test_typical_dc_wiring_can_be_reviewed_with_page_evidence(tmp_path):
    review = session(tmp_path)
    review.store.add_preview = lambda token, value: None
    preview = review.preview_stage_corrections("project", 1, 0,
        [{"page_number": 2, "page_type": "Typical DC Wiring"}], ["e2"],
        "The original page contains a typical DC wiring diagram")
    assert preview["changes"] == [{"page_number": 2, "page_type": "Typical DC Wiring"}]
    assert preview["invalidates"] == [1, 2, 3]


def test_gap_requires_evidence_and_per_page_resolution(tmp_path):
    review = session(tmp_path, gap=True)
    assert review.classification_review()["mandatory_review_pages"] == [2]
    for evidence, resolutions in (([], []), (["e2"], []),
            ([], [{"page_number": 2, "reason": "Original is a notes sheet"}])):
        with pytest.raises(ValueError, match="Layout gaps require"):
            confirm(review, evidence, gap_resolutions=resolutions)
    assert review._stage_reviews == {}
    result = confirm(review, ["e2"], gap_resolutions=[
        {"page_number": 2, "reason": "Original is a notes sheet, retain Other"}])
    assert result["0"]["inspected_pages"] == [2]
    assert result["0"]["classification_review_policy"] == 2


def test_declining_threshold_review_cannot_bypass_gap(tmp_path):
    with pytest.raises(ValueError, match="Layout gaps require"):
        confirm(session(tmp_path, gap=True, near=True), threshold_review_decision="declined")


def test_explicit_human_acceptance_records_gaps_without_claiming_image_review(tmp_path):
    review = session(tmp_path, gap=True)
    result = confirm(review, accept_layout_gaps=True)["0"]
    assert result["user_accepted_layout_gaps"] == [2]
    assert result["inspected_pages"] == []
    assert result["gap_resolutions"] == []
    review.require_classification_review()


@pytest.mark.parametrize("principal,allowed", [
    (Principal(kind="user", id="gui"), True),
    (Principal(kind="agent", id="MCP"), False),
    (Principal(kind="agent", id="CLI"), False),
])
def test_only_gui_user_can_accept_uninspected_gaps(tmp_path, principal, allowed):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 3, project_type="Harness or IBEX", eor="EVS")
    workflow.complete_page_classification(PageClassificationResult(pages=tuple(
        PageClassification(n, "Other" if n == 2 else "Array Layout") for n in range(1, 4))))
    recognition, review, _, gateway = make_workspace(workflow, tmp_path / "review")
    try:
        assert gateway.query(GetProjectContext(stage=0), CommandContext()).ok
        result = gateway.execute(ConfirmStageReview(project_id=review.project_id,
            stage=0, notes="Keep current classifications", accept_layout_gaps=True),
            CommandContext(principal=principal))
        assert result.ok is allowed, result.error
        if allowed:
            assert workflow.snapshot.selected_stage == AIStatisticsStage.INFO_RECOGNITION
            assert review.stage_reviews["0"]["user_accepted_layout_gaps"] == [2]
        else:
            assert not review.stage_reviews
    finally:
        recognition.shutdown()


def test_threshold_only_can_continue_without_a_review_decision(tmp_path):
    review = session(tmp_path, near=True)
    assert review.classification_review()["optional_review_pages"] == [1, 2, 3]
    assert not review.classification_review()["threshold_review_choice_required"]
    recorded = confirm(review)["0"]
    assert recorded["inspected_pages"] == []
    assert recorded["threshold_review_decision"] is None
    review.require_classification_review()


def test_threshold_reviewed_requires_all_target_evidence(tmp_path):
    review = session(tmp_path, near=True)
    with pytest.raises(ValueError, match="require current original-image"):
        confirm(review, ["e1"], threshold_review_decision="reviewed")
    confirm(review, ["e1", "e2", "e3"], threshold_review_decision="reviewed")


def test_clean_classification_passes_without_question_or_images(tmp_path):
    confirm(session(tmp_path))


def test_correction_removes_gap_and_requires_no_exception(tmp_path):
    review = session(tmp_path, gap=True)
    review.workflow.snapshot.page_classification = PageClassificationResult(pages=tuple(
        PageClassification(n, "Array Layout") for n in range(1, 4)))
    assert not review.classification_review()["mandatory_review_pages"]
    confirm(review)


def test_gap_rejects_stale_evidence(tmp_path):
    review = session(tmp_path, gap=True)
    review._evidence["e2"] = (0, 2)
    with pytest.raises(ValueError, match="stale"):
        confirm(review, ["e2"], gap_resolutions=[{"page_number": 2, "reason": "Notes"}])


def test_legacy_triage_cannot_start_downstream_stage_with_gaps(tmp_path):
    review = session(tmp_path, gap=True)
    review._stage_reviews["0"] = {"notes": "Suspects recorded", "inspected_pages": []}
    with pytest.raises(ValueError, match="classification re-review"):
        review.require_classification_review()


def test_resumed_near_threshold_triage_can_continue(tmp_path):
    review = session(tmp_path, near=True)
    review._stage_reviews["0"] = {"notes": "Suspects recorded", "inspected_pages": []}
    review.require_classification_review()


def test_explicit_threshold_decline_allows_downstream_stage(tmp_path):
    review = session(tmp_path, near=True)
    confirm(review, threshold_review_decision="declined")
    review.require_classification_review()


@pytest.mark.parametrize(("stage", "selected", "advances"), [
    (1, AIStatisticsStage.INFO_RECOGNITION, True),
    (2, AIStatisticsStage.ELEMENT_RECOGNITION, True),
    (2, AIStatisticsStage.VALIDATION, False),
])
def test_confirming_an_earlier_stage_receipt_keeps_the_selected_stage(tmp_path, stage, selected, advances):
    review = session(tmp_path)
    snapshot = review.recognition.snapshot
    snapshot.stage_statuses = [AIStatisticsStageStatus.CONFIRMED] * 4
    snapshot.selected_stage = selected
    snapshot.overall_site_extractions = (sample_agent2_extraction(),)
    review.workflow.require_panel_orientation = Mock()
    review.workflow.require_consistent_row_polarity = Mock()
    review.diagnostics = lambda: {"expected_layout_pages": [], "missing_result_pages": []}
    review.result = lambda: SimpleNamespace(pages=())
    review.recognition.confirm_current_stage = Mock()

    review.confirm_stage_review("project", 1, stage, [], "Checked")

    assert review.recognition.confirm_current_stage.call_count == int(advances)


@pytest.mark.parametrize("legacy_confirmed", [False, True])
def test_reconfirm_after_editing_agent1_returns_to_agent2(tmp_path, legacy_confirmed):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 4, project_type="Harness or IBEX", eor="EVS")
    workflow.complete_page_classification(PageClassificationResult(
        pages=tuple(PageClassification(number, page_type) for number, page_type in enumerate(
            ("Overall Layout", "Array Layout", "Array Layout", "Array Layout"), start=1,
        )),
        page_images={1: placeholder_thumbnail_png()},
    ))
    agent1 = AIStatisticsStage.PAGE_CLASSIFICATION
    agent2 = AIStatisticsStage.INFO_RECOGNITION
    recognition, review, _, gateway = make_workspace(workflow, tmp_path / "review")
    context = CommandContext()
    command = ConfirmStageReview(project_id=review.project_id, stage=agent1.index, notes="Checked")
    try:
        assert gateway.query(GetProjectContext(stage=agent1.index), context).ok
        assert gateway.execute(command, context).ok
        workflow.complete_overall_site_recognition((sample_agent2_extraction(),))
        recognition.set_current_stage(agent1.index)

        assert gateway.execute(UpdatePageClassification(page_number=4, page_type="Other"), context).ok
        assert workflow.status_for(agent1) == AIStatisticsStageStatus.NEEDS_CONFIRM
        assert workflow.status_for(agent2) == AIStatisticsStageStatus.WAITING
        assert not workflow.snapshot.overall_site_extractions
        if legacy_confirmed:
            workflow._snapshot = replace(workflow.snapshot, stage_statuses=(
                AIStatisticsStageStatus.CONFIRMED, *workflow.snapshot.stage_statuses[1:],
            ))

        assert gateway.query(GetProjectContext(stage=agent1.index), context).ok
        result = gateway.execute(command, context)
        assert result.ok, result.error
        assert workflow.status_for(agent1) == AIStatisticsStageStatus.CONFIRMED
        assert workflow.snapshot.selected_stage == agent2
        assert workflow.is_overall_site_run_enabled()
        assert "0" in review.stage_reviews
    finally:
        recognition.shutdown()
