from dataclasses import replace

import pytest

from count_and_design.application.ai.types import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import (
    CabSegment,
    LynxPageEvidence,
    MatchedBox,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput,
    ElementDetection,
    ElementPageResult,
    ElementRecognitionResult,
    PanelOrientation,
    TrackerDefinition,
)
from count_and_design.application.ai_statistics.element_recognition.lynx_service import (
    prepare_lynx_page,
    refresh_lynx_issues,
    remeasure_lynx_inv,
)
from count_and_design.application.ai_statistics.element_recognition.review import (
    recalculate_node,
    summarize_node_rows,
)
from count_and_design.application.ai_statistics.element_recognition.service import (
    _build_node,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    ReviewedTree,
)
from count_and_design.application.ai_statistics.validation.service import reviewed_tree_to_validation_payload
from count_and_design.models.drawing_scale import DrawingScale

pytestmark = pytest.mark.unit


DEFINITIONS = (TrackerDefinition("one", 1),)


def drawing(*, lynx=True, node_bbox=BoundingBox(0, 0, 80, 100), tracker_positions=None):
    if tracker_positions is None:
        tracker_positions = [(x, y) for x in (10, 30, 50, 70) for y in (10, 60)]
    trackers = [
        ElementDetection(
            f"t{i}",
            "Tracker",
            1,
            BoundingBox(x - 3, y, x + 3, y + 30),
            1,
            parent_id="n1",
        )
        for i, (x, y) in enumerate(tracker_positions)
    ]
    node, _ = _build_node(
        ArrayLayoutPageInput(1, b""),
        "n1",
        "INV1-LBD1",
        "",
        DetectionResult("Node", 1, node_bbox),
        trackers,
        [],
        len(trackers),
        DEFINITIONS,
        ("s",),
        PanelOrientation.POSITIVE_NORTH,
        1,
        lynx_mode=lynx,
    )
    return ElementPageResult(1, "INV1", 300, 200, detections=tuple(trackers)), InvDraft(
        "INV1", page=1, nodes=(node,)
    )


def evidence(segments, box_y=50, *, box=None):
    if box is None:
        box = BoundingBox(196, box_y - 4, 204, box_y + 4)
        region = BoundingBox(190, box_y - 10, 210, box_y + 10)
    else:
        region = BoundingBox(box.x1 - 10, box.y1 - 10, box.x2 + 10, box.y2 + 10)
    return LynxPageEvidence(
        1,
        300,
        200,
        boxes=(MatchedBox("b1", box, "INV1-LBD1"),),
        cab_segments=segments,
        cluster_regions=(region,),
        scale=DrawingScale(1, 0.5, 300, 200),
    )


def test_lynx_initial_rows_never_use_ibex_fallback_and_preserve_detected_counts():
    _, inv = drawing()
    node = inv.nodes[0]
    assert len(node.rows) == 4
    assert all(not r.rackings and not r.racking_entries for r in node.rows)
    assert node.tracker_counts[0].tracker_count == 8
    _, ibex = drawing(lynx=False)
    assert all(row.racking_entries for row in ibex.nodes[0].rows)


def test_no_cab_clears_legacy_entries_and_keeps_tracker_counts_after_settings():
    page, inv = drawing(lynx=False)
    page, inv, _ = prepare_lynx_page(page, inv, evidence(()), DEFINITIONS)
    result = refresh_lynx_issues(
        ElementRecognitionResult(
            ReviewedTree(project_type="LYNX", invs=(inv,)), pages=(page,)
        ),
        DEFINITIONS,
    )
    node = result.reviewed_tree.invs[0].nodes[0]
    assert all(not r.racking_entries and not r.rackings for r in node.rows)
    # The Node-level cause is reported once, not repeated for each of its Rows.
    assert not any(i.code == "cab_row_unreachable" for i in result.all_issues)
    unreachable = [i for i in result.all_issues if i.code == "cab_path_unreachable"]
    assert len(unreachable) == 1 and unreachable[0].level.value == "derived_impact"
    assert unreachable[0].cause_key == ("lynx_provider_unavailable", 1, "p1:provider:cab:missing_input")
    updated = recalculate_node(
        node, PanelOrientation.POSITIVE_SOUTH, 1, tracker_definitions=DEFINITIONS
    )
    assert updated.tracker_counts[0].tracker_count == 8
    assert summarize_node_rows(updated, tracker_definitions=DEFINITIONS)[0] == 8

    from count_and_design.application.ai_statistics.validation.service import (
        _parse_reviewed_tree,
        reviewed_tree_to_validation_payload,
    )

    restored = _parse_reviewed_tree(
        reviewed_tree_to_validation_payload(result.reviewed_tree)
    )
    assert (
        summarize_node_rows(restored.invs[0].nodes[0], tracker_definitions=DEFINITIONS)[
            0
        ]
        == 8
    )


@pytest.mark.parametrize("manual", [False, True])
def test_workflow_checks_balance_after_clearing_automatic_rows_without_cab(manual):
    page, inv = drawing()
    page, inv, scale = prepare_lynx_page(
        page, inv, evidence((CabSegment((0, 50), (200, 50)),)), DEFINITIONS
    )
    tree = ReviewedTree(project_type="LYNX", invs=(inv,), page_scales=(scale,))
    result = ElementRecognitionResult(tree, pages=(page,))
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.configure_element_recognition(DEFINITIONS)
    workflow.complete_element_recognition(result)
    node = inv.nodes[0]
    last_row = replace(node.rows[-1], racking_entries=(), rackings=())
    revised = replace(node, cab_path=(), cab_status="unreachable", rows=(*node.rows[:-1], last_row),
                      manual_fields=("rows",) if manual else ())
    tree = replace(tree, invs=(replace(inv, nodes=(revised,)),))

    updated = workflow.replace_element_review(tree).element_recognition_result
    actual = updated.reviewed_tree.invs[0].nodes[0]
    assert any(row.racking_entries for row in actual.rows) == manual
    assert any(i.code == "tracker_string_balance_failed" for i in updated.all_issues) == manual


@pytest.mark.parametrize("y", [8.5, 102])
def test_cab_just_outside_node_keeps_real_route_and_row_positions(y):
    page, inv = drawing(node_bbox=BoundingBox(0, 10, 80, 100))
    inputs = evidence((CabSegment((0, y), (200, y)),), box_y=y)
    page, inv, scale = prepare_lynx_page(page, inv, inputs, DEFINITIONS)
    for result in (inv, remeasure_lynx_inv(inv, page, scale, DEFINITIONS)):
        node = result.nodes[0]
        assert node.cab_internal_path[0] == (10, y)
        assert node.cab_path[0] == (70, y)
        assert node.total_cab_length == "65ft"
        assert all(row.racking_entries for row in node.rows)


def test_local_cab_only_accepts_small_node_gaps_and_prefers_inside():
    for runs, count in [([102], 1), ([103], 0), ([50, 102], 2)]:
        page, inv = drawing()
        inputs = evidence(tuple(CabSegment((0, y), (200, y)) for y in runs))
        inputs = replace(inputs, boxes=(), cluster_regions=())
        _, measured, _ = prepare_lynx_page(page, inv, inputs, DEFINITIONS)
        assert [len(row.racking_entries) for row in measured.nodes[0].rows] == [count] * 4


def test_straight_cab_splits_at_outermost_row_crossings():
    page, inv = drawing()
    _, inv, _ = prepare_lynx_page(
        page, inv, evidence((CabSegment((0, 50), (200, 50)),)), DEFINITIONS
    )
    node = inv.nodes[0]
    assert node.cab_internal_path[0] == (10, 50)
    assert node.cab_internal_path[-1] == node.cab_path[0] == (70, 50)
    assert all(
        [e.rackings for e in r.racking_entries] == ["1 N", "1 P"] for r in node.rows
    )
    assert all(len(r.racking_entries) == 2 for r in node.rows)


@pytest.mark.parametrize("has_box", [False, True])
def test_local_cab_places_rows_for_review_without_measuring_a_box_path(has_box):
    page, inv = drawing()
    inputs = evidence((CabSegment((25, 50), (75, 50)),))
    if not has_box:
        inputs = replace(inputs, boxes=(), cluster_regions=())
    page, inv, scale = prepare_lynx_page(page, inv, inputs, DEFINITIONS)
    result = refresh_lynx_issues(ElementRecognitionResult(
        ReviewedTree(project_type="LYNX", invs=(inv,), page_scales=(scale,)), pages=(page,)
    ), DEFINITIONS)
    node = result.reviewed_tree.invs[0].nodes[0]
    assert node.cab_status == ("unreachable" if has_box else "unmatched")
    assert not node.cab_path and not node.cab_internal_path
    assert node.rows_crossed is None and node.special_row == 0 and not node.total_cab_length
    assert [[(e.rackings, e.length_str) for e in row.racking_entries] for row in node.rows] == [
        [("1 N", "0mm"), ("1 P", "0mm")],
    ] * 4  # Row1 uses the extension of the segment crossing Rows 2 through 4.
    assert "cab_rows_from_local_geometry" in node.issues
    assert all("cab_rows_from_local_geometry" in row.issues for row in node.rows)
    cause = "cab_path_unreachable" if has_box else "node_box_unmatched"
    assert cause in node.issues
    local = next(i for i in result.all_issues if i.code == "cab_rows_from_local_geometry")
    assert local.level.value == "derived_impact"
    assert local.cause_key == (cause, 1, node.recognition_id)


def test_local_cab_does_not_extrapolate_from_inferred_rows():
    page, inv = drawing()
    page, inv, _ = prepare_lynx_page(page, inv, evidence((CabSegment((47, 50), (75, 50)),)), DEFINITIONS)
    assert [bool(row.racking_entries) for row in inv.nodes[0].rows] == [False, True, True, True]
    assert "cab_row_unreachable" in inv.nodes[0].rows[0].issues


@pytest.mark.parametrize("segments", [
    (CabSegment((0, 50), (80, 50)), CabSegment((0, 95), (80, 95))),
    (CabSegment((0, 50), (35, 50)), CabSegment((45, 95), (80, 95))),
    (
        CabSegment((0, 50), (35, 50)), CabSegment((35, 50), (35, 110)),
        CabSegment((35, 110), (45, 110)), CabSegment((45, 110), (45, 95)),
        CabSegment((45, 95), (80, 95)),
    ),
])
def test_ambiguous_or_disconnected_local_cab_does_not_place_rows(segments):
    page, inv = drawing()
    page, inv, _ = prepare_lynx_page(page, inv, evidence(segments), DEFINITIONS)
    assert all(not row.racking_entries for row in inv.nodes[0].rows)
    assert not any(issue.code == "cab_rows_from_local_geometry" for issue in page.issues)


def test_remeasurement_switches_between_local_and_box_connected_placement():
    page, inv = drawing()
    connected_inputs = evidence((CabSegment((0, 50), (200, 50)),))
    page, inv, scale = prepare_lynx_page(page, inv, connected_inputs, DEFINITIONS)
    local_page = replace(page, cab_segments=(CabSegment((0, 95), (75, 95)),))
    local = remeasure_lynx_inv(inv, local_page, scale, DEFINITIONS)
    local_node = local.nodes[0]
    assert local_node.cab_status == "unreachable" and not local_node.cab_path
    assert [[e.rackings for e in row.racking_entries] for row in local_node.rows] == [["1+1 N"]] * 4
    assert all("cab_rows_from_local_geometry" in row.issues for row in local_node.rows)

    reconnected = remeasure_lynx_inv(local, page, scale, DEFINITIONS)
    assert reconnected.nodes[0] == inv.nodes[0]
    cleared = remeasure_lynx_inv(local, replace(page, cab_segments=()), scale, DEFINITIONS)
    assert all(not row.racking_entries and row.issues == ("cab_row_unreachable",)
               for row in cleared.nodes[0].rows)


def test_disconnected_cab_nearer_node_center_does_not_place_row_entries():
    page, inv = drawing()
    segments = (CabSegment((0, 95), (200, 95)), CabSegment((0, 50), (80, 50)))
    _, inv, _ = prepare_lynx_page(page, inv, evidence(segments, 95), DEFINITIONS)
    # Only y=95 is connected to the Box. y=50 must never split these Rows.
    assert all(
        [e.rackings for e in r.racking_entries] == ["1+1 N"] for r in inv.nodes[0].rows
    )


def test_equal_tracker_end_distances_have_no_guessed_side_or_offset():
    page, inv = drawing()
    page, inv, _ = prepare_lynx_page(
        page, inv, evidence((CabSegment((0, 25), (200, 25)),), 25), DEFINITIONS
    )
    assert inv.nodes[0].cab_status == "auto"
    assert all(not r.racking_entries for r in inv.nodes[0].rows)
    assert sum(i.code == "cab_row_unreachable" for i in page.issues) == 4


@pytest.mark.parametrize("manual", [False, True])
def test_lost_route_clears_automatic_entries_but_keeps_explicit_manual_rows(manual):
    page, inv = drawing()
    page, inv, scale = prepare_lynx_page(
        page, inv, evidence((CabSegment((0, 50), (200, 50)),)), DEFINITIONS
    )
    original = inv.nodes[0].rows
    if manual:
        inv = replace(inv, nodes=(replace(inv.nodes[0], manual_fields=("rows",)),))
    updated = remeasure_lynx_inv(
        inv, replace(page, cab_segments=()), scale, DEFINITIONS
    )
    assert updated.nodes[0].cab_status == "unreachable"
    assert (updated.nodes[0].rows == original) is manual
    assert all(bool(r.racking_entries) is manual for r in updated.nodes[0].rows)


def test_cab_run_ending_inside_the_node_frame_still_places_every_row():
    page, inv = drawing()
    page, inv, _ = prepare_lynx_page(
        page, inv, evidence((CabSegment((6, 50), (200, 50)),)), DEFINITIONS
    )
    node = inv.nodes[0]
    # All Row crossings are real even though the run misses the far border.
    assert all(
        [e.rackings for e in r.racking_entries] == ["1 N", "1 P"] for r in node.rows
    )
    assert not any(i.code == "cab_row_unreachable" for i in page.issues)


def test_row_beyond_the_box_junction_keeps_its_own_cab_crossing():
    page, inv = drawing()
    box = BoundingBox(8, -24, 16, -16)
    segments = (CabSegment((-50, 50), (150, 50)), CabSegment((12, 50), (12, -20)))
    page, inv, _ = prepare_lynx_page(page, inv, evidence(segments, box=box), DEFINITIONS)
    node = inv.nodes[0]
    # Row at x=10 has its own crossing on the other arm of the connected CAB.
    assert all(len(r.racking_entries) == 2 for r in node.rows)
    assert not any(i.code == "cab_row_unreachable" for i in page.issues)


def test_disconnected_crossing_cannot_override_virtual_placement():
    page, inv = drawing(node_bbox=BoundingBox(0, 0, 100, 100))
    box = BoundingBox(56, 91, 64, 99)
    segments = (CabSegment((0, 95), (60, 95)), CabSegment((-10, 50), (110, 50)))
    page, inv, _ = prepare_lynx_page(page, inv, evidence(segments, box=box), DEFINITIONS)
    node = inv.nodes[0]
    assert [[e.rackings for e in row.racking_entries] for row in node.rows] == [["1+1 N"]] * 4
    assert node.cab_path[0] == (50, 95)
    assert any(i.code == "cab_special_row_unaligned" for i in page.issues)


@pytest.mark.parametrize(
    "trackers, vertices, center, expected_counts, special, cut, length",
    [
        pytest.param(
            [(x, y) for x in (10, 30) for y in (10, 70)],
            ((5, 55), (90, 55), (90, 15)), (98, 15),
            (2, 2), 0, (30, 55), "50ft", id="1-outside-turn-two-sides",
        ),
        pytest.param(
            [(x, y) for x in (10, 30, 50) for y in (10, 70)],
            ((5, 55), (30, 55), (30, 7)), (39, 7),
            (2, 2, 2), 2, (30, 55), "24ft", id="2-inside-turn-virtual-row",
        ),
        pytest.param(
            [(x, y) for x in (10, 30, 50) for y in (10, 70)],
            ((5, 110), (90, 110), (90, 15)), (98, 15),
            (1, 1, 1), 0, (50, 110), "67.5ft", id="3-outside-turn-one-side",
        ),
        pytest.param(
            [(x, y) for x in (10, 30, 50) for y in (10, 70)],
            ((5, 110), (48, 110), (48, 7)), (57, 7),
            (1, 1, 1), 1, (48, 110), "51.5ft", id="4-near-row-turn-uses-legacy-tolerance",
        ),
        pytest.param(
            [(x, 10) for x in (10, 30, 50)],
            ((5, 110), (90, 110)), (87, 121),
            (1, 1, 1), 0, (50, 110), "18.5ft", id="5-straight-through-node",
        ),
        pytest.param(
            [(x, 10) for x in (10, 30, 50)],
            ((5, 110), (30, 110)), (30, 121),
            (1, 1, 1), 2, (30, 110), "0ft", id="6-straight-stop-at-projection",
        ),
        pytest.param(
            [(10, 10), (10, 70), (30, 70)],
            ((5, 55), (30, 55), (30, 7)), (39, 7),
            (1, 2), 1, (30, 55), "24ft", id="7-inside-turn-missing-tracker",
        ),
        pytest.param(
            [(x, y) for x in (10, 50) for y in (10, 70)],
            ((5, 110), (28, 110), (28, 55), (90, 55)), (90, 44),
            (2, 1), 0, (50, 55), "20ft", id="8-internal-z",
        ),
    ],
)
def test_illustrated_lynx_cab_layouts(trackers, vertices, center, expected_counts, special, cut, length):
    page, inv = drawing(node_bbox=BoundingBox(0, 0, 70, 130), tracker_positions=trackers)
    segments = tuple(CabSegment(start, end) for start, end in zip(vertices, vertices[1:]))
    x, y = center
    box = BoundingBox(x - 4, y - 4, x + 4, y + 4)
    page, inv, scale = prepare_lynx_page(page, inv, evidence(segments, box=box), DEFINITIONS)

    node = inv.nodes[0]
    assert node.cab_status == "auto"
    assert tuple(len(row.racking_entries) for row in node.rows) == expected_counts
    assert [row.name for row in node.rows] == [f"Row{i}" for i in range(1, len(expected_counts) + 1)]
    assert [row.recognition_id for row in node.rows] == [
        f"n1:row:{i}" for i in range(len(expected_counts), 0, -1)
    ]
    assert node.special_row == special
    assert node.cab_internal_path[-1] == node.cab_path[0] == cut
    assert node.total_cab_length == length
    if (28, 110) in vertices:
        assert (28, 110) in node.cab_internal_path and (28, 55) in node.cab_internal_path
        payload = reviewed_tree_to_validation_payload(ReviewedTree(project_type="LYNX", invs=(inv,)))
        exported = payload["invs"][0]["nodes"][0]
        assert exported["total_cab_length"] == length
        assert exported["special_row"] == special
        assert [row["name"] for row in exported["rows"]] == ["Row1", "Row2"]
        assert [len(row["racking_entries"]) for row in exported["rows"]] == [2, 1]
    assert inv.clusters[0].boxes[0].cab_match == node.cab_path[-1]
    assert remeasure_lynx_inv(inv, page, scale, DEFINITIONS) == inv
    assert not any(issue.code.startswith("cab_") for issue in page.issues)


def test_equally_near_cab_runs_with_different_extensions_leave_row_pending():
    trackers = [(x, y) for x in (15, 35, 55) for y in (10, 70)]
    page, inv = drawing(node_bbox=BoundingBox(0, 0, 70, 130), tracker_positions=trackers)
    vertices = ((5, 110), (25, 110), (25, 140), (45, 140), (45, 55), (90, 55))
    segments = tuple(CabSegment(start, end) for start, end in zip(vertices, vertices[1:]))
    page, inv, _ = prepare_lynx_page(
        page, inv, evidence(segments, box=BoundingBox(86, 41, 94, 49)), DEFINITIONS
    )

    node = inv.nodes[0]
    assert [len(row.racking_entries) for row in node.rows] == [2, 0, 1]
    assert any(issue.code == "cab_row_unreachable" for issue in page.issues)
