"""Old project saves must retain their exact LYNX measurements and offsets."""

from copy import deepcopy
from dataclasses import replace

import pytest

from count_and_design.models import Project, Node
from count_and_design.models.drawing_scale import DrawingScale
from count_and_design.application.ai_statistics.models import (
    ReviewedTree,
    InvDraft,
    NodeDraft,
)
from count_and_design.application.ai_statistics.validation.service import (
    _parse_reviewed_tree,
    reviewed_tree_to_validation_payload,
)
from count_and_design.application.ai_statistics.validation.import_to_count import (
    import_agent4_payload_to_project,
)

pytestmark = pytest.mark.unit


def test_old_project_migrates_fractional_position_and_measured_cab_losslessly():
    old = {
        "schema_version": 2,
        "project_type": "LYNX",
        "invs": [
            {
                "name": "INV1",
                "nodes": [
                    {
                        "name": "LBD1",
                        "box_position": 2.5,
                        "cluster_length": {"length_str": "120ft"},
                        "rows": [],
                    }
                ],
            }
        ],
    }
    original = deepcopy(old)
    project = Project.from_dict(old)
    node = project.invs[0].nodes[0]
    assert node.special_row == 2.5
    assert node.total_cab_length.to_ft() == pytest.approx(120)
    saved = project.to_dict()
    assert saved["schema_version"] == 3
    assert "box_position" not in saved["invs"][0]["nodes"][0]
    assert "cluster_length" not in saved["invs"][0]["nodes"][0]
    assert Project.from_dict(saved).to_dict() == saved
    assert old == original


def test_current_fields_win_over_legacy_fields_in_history_snapshot():
    node = Node.from_dict(
        {
            "name": "N",
            "special_row": 0.5,
            "box_position": 9,
            "total_cab_length": {"length_str": "10ft"},
            "cluster_length": {"length_str": "99ft"},
        }
    )
    assert node.special_row == 0.5
    assert node.total_cab_length.to_ft() == pytest.approx(10)


def test_agent4_round_trip_retains_page_scale_and_cab_fields_without_buffers():
    scale = DrawingScale(12, 0.32, 6000, 9000, 250)
    node = NodeDraft(
        "LBD1",
        special_row=1.5,
        associated_box="Cluster1/Box1",
        total_cab_length="120ft",
        total_horizontal_cab_length="80ft",
        total_vertical_cab_length="40ft",
        rows_crossed=4.5,
        cab_path=((0.0, 0.0), (100.0, 0.0)),
        cab_status="auto",
    )
    tree = ReviewedTree(
        project_type="LYNX",
        invs=(InvDraft("INV1", page=12, nodes=(node,)),),
        page_scales=(scale,),
    )
    payload = reviewed_tree_to_validation_payload(tree)
    restored = _parse_reviewed_tree(payload)
    assert restored.invs[0].nodes[0].total_cab_length == "120ft"
    assert restored.invs[0].nodes[0].special_row == 1.5
    expected_scale = scale if scale.feet_per_inch is not None else replace(
        scale, feet_per_inch=scale.scale_ratio_denominator()
    )
    assert restored.page_scales == (expected_scale,)
    project = Project()
    import_agent4_payload_to_project(project, payload)
    actual = project.invs[0].nodes[0]
    assert actual.total_cab_length.to_ft() == pytest.approx(120)
    assert actual.special_row == 1.5
    assert actual.rows_crossed == 4.5
    assert actual.drawing_page == 12
    assert project.page_scales == [expected_scale]


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_physical_scales_are_rejected(value):
    with pytest.raises(ValueError):
        DrawingScale(1, value)
