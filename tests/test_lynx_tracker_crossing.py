from dataclasses import replace

import pytest
from conftest import png_bytes
from PySide6.QtWidgets import QMessageBox

from count_and_design.application.ai.types import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import (
    CabSegment,
    LynxPageEvidence,
    MatchedBox,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput,
    ElementDetection,
    ElementPageResult,
    ElementRecognitionRequest,
    ElementRecognitionResult,
    PanelOrientation,
    TrackerDefinition,
)
from count_and_design.application.ai_statistics.element_recognition.geometry import (
    format_offset,
)
from count_and_design.application.ai_statistics.element_recognition.lynx_rows import (
    _build_lynx_entries,
)
from count_and_design.application.ai_statistics.element_recognition.lynx_service import (
    prepare_lynx_page,
    remeasure_lynx_inv,
)
from count_and_design.application.ai_statistics.element_recognition.review import (
    recalculate_node,
    summarize_node_rows,
)
from count_and_design.application.ai_statistics.element_recognition.service import (
    _build_node,
)
from count_and_design.application.ai_statistics.models import InvDraft, ReviewedTree
from count_and_design.application.ai_statistics.validation.service import (
    reviewed_tree_to_export_payload,
)
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    ElementRecognitionPage,
)
from count_and_design.models.drawing_scale import DrawingScale

pytestmark = pytest.mark.integration


DEFINITIONS = (TrackerDefinition("3-STR", 3),)


def crossing_drawing(
    cab=20,
    *,
    step=1,
    axis="y",
    orientation=PanelOrientation.POSITIVE_NORTH,
    second_row=False,
    segments=None,
):
    def box(x1, y1, x2, y2):
        return (
            BoundingBox(x1, y1, x2, y2) if axis == "y" else BoundingBox(y1, x1, y2, x2)
        )

    trackers = [
        ElementDetection(
            f"t{i}", "Tracker", 1, box(x - 3, y, x + 3, y + 90), 1, parent_id="n1"
        )
        for i, (x, y) in enumerate(
            [(10, y) for y in (0, 120, 240)]
            + ([(30, y) for y in (120, 240)] if second_row else [])
        )
    ]
    node, _ = _build_node(
        ArrayLayoutPageInput(1, b""),
        "n1",
        "INV1-LBD1",
        "",
        DetectionResult("Node", 1, box(0, 0, 80, 360)),
        trackers,
        [],
        3 * len(trackers),
        DEFINITIONS,
        ("str_a",),
        orientation,
        step,
        lynx_mode=True,
    )
    inv = InvDraft("INV1", page=1, nodes=(node,))
    lines = segments if segments is not None else (CabSegment((0, cab), (200, cab)),)
    if axis == "x":
        lines = tuple(
            CabSegment(tuple(reversed(s.start)), tuple(reversed(s.end))) for s in lines
        )
    page = ElementPageResult(1, "INV1", 400, 400, detections=tuple(trackers))
    evidence = LynxPageEvidence(
        1,
        400,
        400,
        boxes=(MatchedBox("b1", box(196, cab - 4, 204, cab + 4), "INV1-LBD1"),),
        cluster_regions=(box(190, cab - 10, 210, cab + 10),),
        cab_segments=lines,
        scale=DrawingScale(1, 0.5, 400, 400),
    )
    page, inv, scale = prepare_lynx_page(page, inv, evidence, DEFINITIONS)
    return page, inv, scale


@pytest.mark.parametrize(
    "axis,orientation,polarity",
    [
        ("y", PanelOrientation.POSITIVE_NORTH, "N"),
        ("y", PanelOrientation.POSITIVE_SOUTH, "P"),
        ("x", PanelOrientation.POSITIVE_EAST, "P"),
        ("x", PanelOrientation.POSITIVE_WEST, "N"),
    ],
)
def test_crossed_tracker_uses_negative_near_end_offset_and_each_tracker_has_own_entry(
    axis, orientation, polarity
):
    page, inv, _ = crossing_drawing(axis=axis, orientation=orientation)
    node = inv.nodes[0]
    entries = node.rows[0].racking_entries
    assert [e.string_pattern for e in entries] == ["3", "3", "3"]
    assert [e.length_str for e in entries] == ["-1str_a", "3str_a", "7str_a"]
    assert entries[0].rackings == f"3 {polarity}"
    assert entries[0].offset_ratio_strings == pytest.approx(-20 / 30)
    assert summarize_node_rows(node, tracker_definitions=DEFINITIONS)[0] == 9
    assert node.tracker_counts[0].tracker_count == 3
    assert not any(i.code == "cab_row_unreachable" for i in page.issues)
    payload = reviewed_tree_to_export_payload(
        ReviewedTree(project_type="LYNX", invs=(inv,))
    )
    assert (
        payload["invs"][0]["nodes"][0]["rows"][0]["racking_entries"][0]["offset"][
            "length_str"
        ]
        == "-1str_a"
    )


def test_near_south_end_decides_crossed_tracker_polarity_instead_of_tracker_center():
    _, inv, _ = crossing_drawing(cab=70)
    crossed = inv.nodes[0].rows[0].racking_entries[0]
    assert crossed.rackings == "3 P"
    assert crossed.north_side is False
    assert crossed.length_str == "-1str_a"


@pytest.mark.parametrize(
    "cab,entry_count,offset",
    [(0, 1, "0mm"), (1, 1, "0mm"), (14.9, 1, "0mm"), (15, 3, "-1str_a")],
)
def test_zero_quantized_penetration_uses_normal_grouping_and_half_step_is_symmetric(
    cab, entry_count, offset
):
    page, inv, _ = crossing_drawing(cab=cab)
    entries = inv.nodes[0].rows[0].racking_entries
    assert len(entries) == entry_count
    assert entries[0].length_str == offset
    if entry_count == 1:
        assert entries[0].rackings == "3+3+3 P"
        assert entries[0].offset_ratio_strings == 0
    assert not any(i.code == "cab_row_unreachable" for i in page.issues)


def test_equal_near_ends_keep_crossed_row_pending():
    page, inv, _ = crossing_drawing(cab=45)
    assert not inv.nodes[0].rows[0].racking_entries
    assert any(i.code == "cab_row_unreachable" for i in page.issues)
    assert inv.nodes[0].tracker_counts[0].tracker_count == 3


def test_other_rows_keep_normal_grouping():
    _, inv, _ = crossing_drawing(second_row=True)
    assert [e.rackings for e in inv.nodes[0].rows[0].racking_entries] == ["3+3 P"]
    assert len(inv.nodes[0].rows[1].racking_entries) == 3
    assert summarize_node_rows(inv.nodes[0], tracker_definitions=DEFINITIONS)[0] == 15


def test_disconnected_cab_inside_tracker_does_not_trigger_negative_offsets():
    _, inv, _ = crossing_drawing(
        cab=100,
        segments=(CabSegment((0, 100), (200, 100)), CabSegment((0, 20), (80, 20))),
    )
    entries = inv.nodes[0].rows[0].racking_entries
    assert [e.rackings for e in entries] == ["3 N", "3+3 P"]
    assert all(e.offset_ratio_strings >= 0 for e in entries)


def test_remeasurement_can_switch_both_ways_between_normal_and_individual_entries():
    page, inv, scale = crossing_drawing(cab=10)
    assert len(inv.nodes[0].rows[0].racking_entries) == 1
    inv = replace(inv, nodes=(replace(inv.nodes[0], offset_snap_step_strings=0.5),))
    inv = remeasure_lynx_inv(inv, page, scale, DEFINITIONS)
    assert [e.length_str for e in inv.nodes[0].rows[0].racking_entries] == [
        "-0.5str_a",
        "3.5str_a",
        "7.5str_a",
    ]
    inv = replace(inv, nodes=(replace(inv.nodes[0], offset_snap_step_strings=1),))
    inv = remeasure_lynx_inv(inv, page, scale, DEFINITIONS)
    assert [e.rackings for e in inv.nodes[0].rows[0].racking_entries] == ["3+3+3 P"]


def test_signed_offset_survives_orientation_and_threshold_recalculation():
    _, inv, _ = crossing_drawing()
    node = recalculate_node(
        inv.nodes[0],
        PanelOrientation.POSITIVE_SOUTH,
        0.5,
        tracker_definitions=DEFINITIONS,
    )
    entry = node.rows[0].racking_entries[0]
    assert entry.rackings == "3 P"
    assert entry.length_str == "-0.5str_a"
    assert entry.offset_ratio_strings == pytest.approx(-20 / 30)


def test_targeted_remeasurement_preserves_unrelated_nodes():
    page, inv, scale = crossing_drawing(cab=10)
    sibling = replace(inv.nodes[0], name="INV1-LBD2", recognition_id="n2")
    inv = replace(
        inv, nodes=(replace(inv.nodes[0], offset_snap_step_strings=0.5), sibling)
    )
    updated = remeasure_lynx_inv(inv, page, scale, DEFINITIONS, target_node_ids={"n1"})
    assert len(updated.nodes[0].rows[0].racking_entries) == 3
    assert updated.nodes[1] is sibling


@pytest.mark.parametrize(
    "ratio,expected",
    [(-1.5, "-2str_a"), (-0.5, "-1str_a"), (-0.49, "0mm"), (1.5, "2str_a")],
)
def test_signed_offset_formatting_preserves_sign_without_negative_zero(ratio, expected):
    assert format_offset(ratio, 1, "str_a") == expected


def test_individual_entries_keep_each_tracker_type_length_identifier():
    trackers = [
        ElementDetection("a", "Tracker", 1, BoundingBox(7, 0, 13, 90), 1),
        ElementDetection("b", "Tracker", 1, BoundingBox(7, 120, 13, 180), 1),
    ]
    entries = _build_lynx_entries(
        (0, 1),
        trackers,
        (0, 1),
        (TrackerDefinition("3-STR", 3), TrackerDefinition("2-STR", 2)),
        ("str_a", "str_b"),
        (10, 20),
        "y",
        30,
        PanelOrientation.POSITIVE_NORTH,
        1,
    )
    assert [e.rackings for e in entries] == ["3 N", "2 P"]
    assert [e.length_str for e in entries] == ["-1str_a", "3str_b"]


@pytest.mark.parametrize("scope", ["node", "inv", "project"])
def test_ui_threshold_changes_rebuild_crossing_rows_without_remote_inference(
    qapp, monkeypatch, scope
):
    result_page, inv, scale = crossing_drawing(cab=10)
    image = png_bytes(400, 400)
    page = ElementRecognitionPage()
    page.set_request(
        ElementRecognitionRequest(
            (ArrayLayoutPageInput(1, image),),
            DEFINITIONS,
            project_type="LYNX",
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        )
    )
    page.set_result(
        ElementRecognitionResult(
            ReviewedTree(project_type="LYNX", invs=(inv,), page_scales=(scale,)),
            pages=(result_page,),
        ),
        {1: image},
    )
    path = (0, 0) if scope == "node" else (0,)
    page._render_tree(select_path=path)
    published = []
    page.review_changed.connect(published.append)
    page.result_review_changed.connect(lambda result: published.append(result.reviewed_tree))
    if scope == "project":
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
        )
        page.project_orientation.setCurrentIndex(
            page.project_orientation.findData(PanelOrientation.POSITIVE_NORTH)
        )
        page.project_snap_step.setValue(0.5)
        page._apply_project_settings()
    else:
        page.orientation_combo.setCurrentIndex(
            page.orientation_combo.findData(PanelOrientation.POSITIVE_NORTH)
        )
        page.snap_step.setValue(0.5)
        page._apply_settings()
    entries = page._tree.invs[0].nodes[0].rows[0].racking_entries
    assert len(entries) == 3
    assert entries[0].length_str == "-0.5str_a"
    assert "rows" not in page._tree.invs[0].nodes[0].manual_fields
    assert [tree.invs[0].nodes[0].rows[0].racking_entries for tree in published] == [entries]
    if scope == "project":
        page.project_snap_step.setValue(1)
        page._apply_project_settings()
    else:
        page.snap_step.setValue(1)
        page._apply_settings()
    assert [
        e.rackings for e in page._tree.invs[0].nodes[0].rows[0].racking_entries
    ] == ["3+3+3 P"]
    page.close()
