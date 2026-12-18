"""Node row-pitch checks use current tree membership and an INV-wide baseline."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from conftest import png_bytes
from count_and_design.application.ai import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.common import (
    BlockDiagramTableResult,
    BlockDiagramTableRow,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput,
    ElementDetection,
    ElementPageResult,
    ElementRecognitionRequest,
    ElementRecognitionResult,
    RecognitionIssueLevel,
    TrackerDefinition,
)
from count_and_design.application.ai_statistics.element_recognition.issue_review import (
    annotate_node_row_pitch_outliers,
    refresh_review_issues,
)
from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode
from count_and_design.application.ai_statistics.element_recognition.service import (
    Agent3ElementRecognizer,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    ReviewedTree,
    RowDraft,
    SourceReference,
)


pytestmark = pytest.mark.regression


def _result(pitches, *, page_numbers=None, inv_names=None):
    """Each measurable Node has three columns of two vertical Trackers."""

    page_numbers = page_numbers or [1] * len(pitches)
    inv_names = inv_names or ["INV1"] * len(pitches)
    inv_nodes = {}
    page_detections = {}
    for index, (pitch, page, inv_name) in enumerate(
        zip(pitches, page_numbers, inv_names), start=1
    ):
        node_id = f"p{page}:node:{index}"
        x = 20 + (index - 1) * 300
        columns = 1 if pitch is None else 3
        node_box = BoundingBox(x - 10, 10, x + (pitch or 0) * 2 + 10, 200)
        node = NodeDraft(
            name=f"{inv_name}-CBX-{index:02d}",
            recognition_id=node_id,
            source=SourceReference(page_number=page, bbox=node_box),
        )
        inv_nodes.setdefault(inv_name, []).append(node)
        detections = page_detections.setdefault(page, [])
        detections.append(
            ElementDetection(node_id, "Node", 0.9, node_box, page)
        )
        for column in range(columns):
            for segment in range(2):
                center_x = x + column * (pitch or 0)
                y = 20 + segment * 90
                detections.append(
                    ElementDetection(
                        entity_id=f"{node_id}:tracker:{column}:{segment}",
                        kind="Tracker",
                        confidence=0.9,
                        bbox=BoundingBox(center_x - 2, y, center_x + 2, y + 80),
                        page_number=page,
                        parent_id=node_id,
                    )
                )
    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=tuple(
                InvDraft(
                    name=name,
                    page=nodes[0].source.page_number,
                    recognition_id=f"inv:{name}",
                    nodes=tuple(nodes),
                )
                for name, nodes in inv_nodes.items()
            )
        ),
        pages=tuple(
            ElementPageResult(page, "", 2000, 250, detections=tuple(detections))
            for page, detections in page_detections.items()
        ),
    )


def _outliers(result):
    return [
        issue
        for issue in result.all_issues
        if issue.code == IssueCode.NODE_ROW_PITCH_OUTLIER.value
    ]


@pytest.mark.unit
def test_small_yolo_jitter_does_not_flag_normal_row_pitch():
    result = _result([44.5, 45.0, 45.5, 46.0])
    page = result.pages[0]
    jittered = tuple(
        replace(
            detection,
            bbox=replace(
                detection.bbox,
                x1=detection.bbox.x1 + (0.3 if index % 2 else -0.3),
                x2=detection.bbox.x2 + (0.3 if index % 2 else -0.3),
            ),
        )
        if detection.kind == "Tracker"
        else detection
        for index, detection in enumerate(page.detections)
    )
    result = replace(result, pages=(replace(page, detections=jittered),))

    assert _outliers(annotate_node_row_pitch_outliers(result)) == []


@pytest.mark.unit
@pytest.mark.parametrize("abnormal_pitch", [13.5, 100.0])
def test_only_abnormal_node_is_flagged_against_the_inv_median(abnormal_pitch):
    result = _result([45.0] * 5 + [abnormal_pitch])
    abnormal = result.reviewed_tree.invs[0].nodes[-1]

    updated = annotate_node_row_pitch_outliers(result)

    issues = _outliers(updated)
    assert len(issues) == 1
    issue = issues[0]
    expected_pitch = 45.0
    assert issue.entity_id == abnormal.recognition_id
    assert issue.page_number == abnormal.source.page_number
    assert issue.bbox == abnormal.source.bbox
    assert issue.level == RecognitionIssueLevel.REVIEW_FINDING
    assert issue.params == {
        "name": abnormal.name,
        "measured": pytest.approx(abnormal_pitch),
        "expected_pitch": pytest.approx(expected_pitch),
        "deviation": pytest.approx(abs(abnormal_pitch - expected_pitch) / expected_pitch),
        "inv_name": "INV1",
    }
    assert updated.reviewed_tree.invs[0].nodes[-1].issues == (issue.code,)
    node_detection = next(
        detection
        for detection in updated.pages[0].detections
        if detection.entity_id == abnormal.recognition_id
    )
    assert node_detection.issues == (issue.code,)


@pytest.mark.unit
@pytest.mark.parametrize("pitches, expected_count", [([70.0, 130.0], 0), ([69.0, 131.0], 2)])
def test_deviation_must_exceed_thirty_percent(pitches, expected_count):
    assert len(_outliers(annotate_node_row_pitch_outliers(_result(pitches)))) == expected_count


@pytest.mark.unit
def test_merged_inv_uses_normal_nodes_from_other_pages_as_reference():
    result = _result([45.0] * 5 + [13.5], page_numbers=[1] * 5 + [2])

    issues = _outliers(annotate_node_row_pitch_outliers(result))

    assert [(issue.page_number, issue.entity_id) for issue in issues] == [
        (2, "p2:node:6")
    ]
    assert issues[0].params["expected_pitch"] == pytest.approx(45)


@pytest.mark.unit
def test_other_inv_pitch_does_not_change_the_reference():
    result = _result(
        [45.0] * 5 + [13.5] + [100.0] * 3,
        inv_names=["INV1"] * 6 + ["INV2"] * 3,
    )

    updated = annotate_node_row_pitch_outliers(result)
    issues = _outliers(updated)

    assert [issue.entity_id for issue in issues] == ["p1:node:6"]
    assert issues[0].params["expected_pitch"] == pytest.approx(45)
    assert IssueCode.NODE_ROW_PITCH_OUTLIER.value in updated.reviewed_tree.invs[0].issues
    assert updated.reviewed_tree.invs[1].issues == ()


@pytest.mark.unit
def test_same_name_page_branches_keep_separate_pitch_references():
    result = _result([45.0] * 3 + [13.5] * 3, page_numbers=[1] * 3 + [2] * 3)
    inv = result.reviewed_tree.invs[0]
    result = replace(
        result,
        reviewed_tree=replace(
            result.reviewed_tree,
            invs=(
                replace(inv, page=1, recognition_id="p1:inv", nodes=inv.nodes[:3]),
                replace(inv, page=2, recognition_id="p2:inv", nodes=inv.nodes[3:]),
            ),
        ),
    )

    assert _outliers(annotate_node_row_pitch_outliers(result)) == []


@pytest.mark.unit
@pytest.mark.parametrize("pitches", [[45.0], [45.0, None], [None, None]])
def test_single_row_nodes_do_not_supply_a_pitch_or_satisfy_minimum_sample_count(pitches):
    assert _outliers(annotate_node_row_pitch_outliers(_result(pitches))) == []


@pytest.mark.unit
def test_single_row_does_not_distort_an_existing_inv_reference():
    result = _result([45.0] * 5 + [13.5, None])

    issues = _outliers(annotate_node_row_pitch_outliers(result))

    assert [issue.entity_id for issue in issues] == ["p1:node:6"]
    assert issues[0].params["expected_pitch"] == pytest.approx(45)


@pytest.mark.unit
def test_reannotation_replaces_old_issues_and_respects_custom_tolerance():
    once = annotate_node_row_pitch_outliers(_result([45.0] * 5 + [13.5]))

    twice = annotate_node_row_pitch_outliers(once)

    assert _outliers(twice) == _outliers(once)
    assert len(_outliers(twice)) == 1
    relaxed = annotate_node_row_pitch_outliers(twice, tolerance=1.0)
    assert _outliers(relaxed) == []
    assert all(
        IssueCode.NODE_ROW_PITCH_OUTLIER.value not in node.issues
        for node in relaxed.reviewed_tree.invs[0].nodes
    )


@pytest.mark.unit
def test_refresh_after_deletion_recalculates_reference_despite_retained_detections():
    previous = annotate_node_row_pitch_outliers(_result([45.0] * 5 + [13.5, 100.0]))
    assert len(_outliers(previous)) == 2
    inv = previous.reviewed_tree.invs[0]
    edited = replace(
        previous,
        reviewed_tree=replace(
            previous.reviewed_tree,
            invs=(replace(inv, nodes=inv.nodes[:-1]),),
        ),
    )

    updated = refresh_review_issues(edited, previous)

    issues = _outliers(updated)
    assert [issue.entity_id for issue in issues] == ["p1:node:6"]
    assert issues[0].params["expected_pitch"] == pytest.approx(45)
    assert all(
        IssueCode.NODE_ROW_PITCH_OUTLIER.value not in detection.issues
        for page in updated.pages
        for detection in page.detections
        if detection.entity_id == "p1:node:7"
    )


@pytest.mark.unit
def test_renaming_rows_does_not_clear_the_original_detection_pitch_warning():
    result = _result([45.0] * 5 + [13.5])
    inv = result.reviewed_tree.invs[0]
    abnormal = replace(
        inv.nodes[-1], rows=tuple(RowDraft(f"Row{i}") for i in (1, 4, 7))
    )
    result = replace(
        result,
        reviewed_tree=replace(
            result.reviewed_tree,
            invs=(replace(inv, nodes=(*inv.nodes[:-1], abnormal)),),
        ),
    )
    previous = annotate_node_row_pitch_outliers(result)
    edited_node = replace(
        abnormal,
        rows=tuple(replace(row, name=f"Row{i}") for i, row in enumerate(abnormal.rows, 1)),
    )
    edited = replace(
        previous,
        reviewed_tree=replace(
            previous.reviewed_tree,
            invs=(replace(inv, nodes=(*inv.nodes[:-1], edited_node)),),
        ),
    )

    updated = refresh_review_issues(edited, previous)

    assert _outliers(updated) == _outliers(previous)
    assert IssueCode.NODE_ROW_PITCH_OUTLIER.value in updated.reviewed_tree.invs[0].nodes[-1].issues


@pytest.mark.integration
def test_recognition_finalization_runs_the_inv_wide_row_pitch_check():
    """Run actual page recognition with only the model responses replaced."""

    geometry = _result([45.0] * 5 + [13.5])
    nodes = geometry.reviewed_tree.invs[0].nodes

    class Yolo:
        def detect(self, _image, *, model_type):
            detections = ()
            if model_type == "tracker":
                detections = tuple(
                    DetectionResult(d.kind, d.confidence, d.bbox)
                    for d in geometry.pages[0].detections
                )
            return SimpleNamespace(detections=detections)

    class Table:
        def recognize(self, _png_bytes):
            return BlockDiagramTableResult(
                project_type="IBEX",
                equipment_family="CBX",
                string_info=tuple(BlockDiagramTableRow(node.name, 6) for node in nodes),
            )

    class Ocr:
        def parse_file(self, _png_bytes, *, filename, **_kwargs):
            node_index = int(filename.removesuffix(".png").split("-")[-1])
            return SimpleNamespace(markdown=nodes[node_index - 1].name)

    recognizer = Agent3ElementRecognizer(
        yolo=Yolo(),
        table_recognizer=Table(),
        node_ocr=Ocr(),
        page_workers=1,
        io_workers=2,
    )
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, png_bytes(2000, 250)),),
        tracker_definitions=(TrackerDefinition("1-string", 1),),
        expected_inv_names=("INV1",),
    )

    result = recognizer.recognize(request)

    assert len(result.reviewed_tree.invs) == 1
    assert len(result.reviewed_tree.invs[0].nodes) == 6
    assert [issue.entity_id for issue in _outliers(result)] == ["p1:node:6"]
    assert _outliers(result)[0].params["expected_pitch"] == pytest.approx(45)
