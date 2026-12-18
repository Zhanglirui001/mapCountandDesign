"""Electrical project isolation and one-ended CBX row consistency."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from count_and_design.application.ai import BoundingBox
from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
from count_and_design.application.ai_statistics.models import (
    AIStatisticsStage, AIStatisticsStageStatus, InvDraft, NodeDraft, RackingEntryDraft,
    ReviewedTree, RowDraft, SourceReference,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection, ElementPageResult, ElementRecognitionResult, InvRecognitionSettings,
    PanelOrientation, TrackerDefinition,
)
from count_and_design.application.ai_statistics.element_recognition.polarity_review import (
    annotate_row_polarity, current_polarity_issues,
)
from count_and_design.application.ai_statistics.element_recognition.review import recalculate_node
from count_and_design.application.ai_statistics.element_recognition.issue_review import refresh_review_issues
from count_and_design.application.workspace.recognition import RecognitionSession
from count_and_design.application.workspace.review.verification import current_issues

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("same_path", [False, True])
def test_new_drawing_clears_electrical_settings(same_path):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf("A.pdf", 1, project_type="Harness or IBEX", eor="EVS")
    workflow.configure_element_recognition((TrackerDefinition("3-string", 3),),
        default_panel_orientation=PanelOrientation.POSITIVE_EAST)
    workflow._agent2_inv_names = ("INV1",)
    workflow._default_offset_snap_step_strings = 2.0
    workflow._inv_recognition_settings = (InvRecognitionSettings("INV1",
        panel_orientation=PanelOrientation.POSITIVE_WEST),)
    workflow.load_pdf("A.pdf" if same_path else "B.pdf", 1,
        project_type="Harness or IBEX", eor="Revamp")
    assert workflow.panel_orientation == PanelOrientation.UNKNOWN
    assert workflow._inv_recognition_settings == ()
    assert workflow._tracker_definitions == ()
    assert workflow._agent2_inv_names == ()
    assert workflow._default_offset_snap_step_strings == 1.0
    assert workflow.snapshot.overall_site_orientation is None
    with pytest.raises(RuntimeError, match="Panel installation direction is required"):
        workflow.require_panel_orientation()


def test_failed_import_keeps_previous_direction_and_inv_overrides():
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf("A.pdf", 1)
    workflow.update_overall_site_orientation("P-N")
    workflow._inv_recognition_settings = (InvRecognitionSettings("INV1",
        panel_orientation=PanelOrientation.POSITIVE_WEST),)
    recognition = RecognitionSession(workflow)
    before = workflow.snapshot
    settings = {k: getattr(workflow, k) for k in workflow._HISTORY_SETTINGS}
    original = workflow.load_pdf
    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("save failed")
    workflow.load_pdf = fail
    with pytest.raises(OSError, match="save failed"):
        recognition.load_pdf("B.pdf", 1)
    assert workflow.snapshot is before
    assert settings == {k: getattr(workflow, k) for k in workflow._HISTORY_SETTINGS}
    assert recognition.input_revision == 0


def result(*, box_y=150, horizontal=False, mixed=True, project_type="IBEX"):
    rows = tuple(RowDraft(name=f"Row{i + 1}", direction="y", racking_entries=(
        RackingEntryDraft(rackings=f"3 {'P' if i == 0 and mixed else 'N'}",
            string_pattern="3", north_side=True, east_side=i > 0),)) for i in range(2))
    node = NodeDraft("CBX1", recognition_id="n", rows=rows, panel_orientation="P-E",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 180)))
    boxes = [BoundingBox(10, 10, 20, 110), BoundingBox(30, 10, 40, 110),
             BoundingBox(20, box_y - 2, 25, box_y + 2)]
    if horizontal:
        boxes = [BoundingBox(b.y1, b.x1, b.y2, b.x2) for b in boxes]
    detections = tuple(ElementDetection(str(i), "Tracker" if i < 2 else "Box", .9,
        b, 1, parent_id="n") for i, b in enumerate(boxes))
    return ElementRecognitionResult(ReviewedTree(project_type=project_type,
        invs=(InvDraft("INV1", nodes=(node,)),)), pages=(ElementPageResult(1, "INV1", 200, 200,
        detections=detections),))


@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize("box_y", [0, 150])
def test_mixed_polarities_on_one_box_end_are_errors(horizontal, box_y):
    source = result(horizontal=horizontal, box_y=box_y)
    checked = annotate_row_polarity(source)
    assert len(checked.all_issues) == 1
    issue = checked.all_issues[0]
    assert issue.code == "node_row_polarity_inconsistent" and issue.level.value == "review_finding"
    assert "Row1: P" in issue.message and "Row2: N" in issue.message
    assert issue.code in checked.reviewed_tree.invs[0].nodes[0].issues
    assert [r.racking_entries for r in checked.reviewed_tree.invs[0].nodes[0].rows] == [
        r.racking_entries for r in source.reviewed_tree.invs[0].nodes[0].rows]
    assert any(i.code == issue.code for i in current_issues(source))


@pytest.mark.parametrize("kwargs", [{"mixed": False}, {"box_y": 60}, {"project_type": "LYNX"}])
def test_consistent_and_two_ended_layouts_are_not_flagged(kwargs):
    assert not list(current_polarity_issues(result(**kwargs), ()))


def test_orientation_correction_clears_issue_on_recalculation():
    original = annotate_row_polarity(result())
    node = original.reviewed_tree.invs[0].nodes[0]
    fixed = recalculate_node(node, PanelOrientation.POSITIVE_NORTH, 1.0)
    candidate = replace(original, reviewed_tree=replace(original.reviewed_tree,
        invs=(replace(original.reviewed_tree.invs[0], nodes=(fixed,)),)))
    updated = refresh_review_issues(candidate, original)
    assert not any(i.code == "node_row_polarity_inconsistent" for i in updated.all_issues)
    assert "node_row_polarity_inconsistent" not in updated.reviewed_tree.invs[0].nodes[0].issues


def test_confirmation_blocks_mixed_rows_and_accepts_correction():
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf("A.pdf", 1)
    workflow.complete_element_recognition(result())
    workflow._snapshot = replace(workflow.snapshot, selected_stage=AIStatisticsStage.ELEMENT_RECOGNITION)
    assert any(i.code == "node_row_polarity_inconsistent" for i in workflow.snapshot.element_recognition_result.all_issues)
    with pytest.raises(RuntimeError, match="mixed P/N"):
        workflow.confirm_current_stage(defer_validation=True)
    assert workflow.snapshot.stage_statuses[2] == AIStatisticsStageStatus.RESULT_READY
    workflow.complete_element_recognition(result(mixed=False))
    workflow.require_consistent_row_polarity()
