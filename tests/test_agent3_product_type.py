"""Agent3 exports Row-derived product types and the design-document INV scale."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from count_and_design.application.ai_statistics.element_recognition.lynx_debug import (
    lynx_result_debug_dict,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    RackingEntryDraft,
    ReviewedTree,
    RowDraft,
)
from count_and_design.application.ai_statistics.product_type import (
    node_product_type,
    row_product_type,
)
from count_and_design.application.ai_statistics.validation.service import (
    Agent4ValidationService,
    reviewed_tree_to_export_payload,
    reviewed_tree_to_validation_payload,
    validation_report_to_export_payload,
)
from count_and_design.application.ai_statistics.validation.import_to_count import (
    import_agent4_payload_to_project,
)
from count_and_design.models import Project
from count_and_design.models.drawing_scale import DrawingScale, ScalePpiUnavailable


pytestmark = pytest.mark.unit


def _row(name: str, *rackings: str) -> RowDraft:
    return RowDraft(
        name,
        racking_entries=tuple(
            RackingEntryDraft(rackings=value) for value in rackings
        ),
    )


def _tree(node: NodeDraft, scale: DrawingScale | None = None) -> ReviewedTree:
    return ReviewedTree(
        project_type="LYNX",
        invs=(InvDraft("INV1", page=scale.page_number if scale else 12, nodes=(node,)),),
        page_scales=(scale,) if scale else (),
    )


def test_row_product_type_sums_entries_without_offsets() -> None:
    row = RowDraft(
        "Row1",
        racking_entries=(
            RackingEntryDraft(rackings="3+3 N", length_str="12str"),
            RackingEntryDraft(rackings="2S", length_str="1str_a"),
        ),
    )

    assert row_product_type(row) == "(3+3)N+2S"


def test_node_product_type_folds_only_consecutive_identical_rows() -> None:
    node = NodeDraft(
        "Node1",
        rows=(
            _row("Row1", "2N", "3S"),
            _row("Row2", "2N", "3S"),
            _row("Row3", "3+3 N", "2S"),
            _row("Row4", "3+3 N", "2S"),
            _row("Row5", "3+3 N", "2S"),
            _row("Row6", "3+3 N", "2S"),
            _row("Row7", "3+3 N", "2S"),
        ),
    )

    assert node_product_type(node.rows) == "(2N+3S)*2+((3+3)N+2S)*5"


def test_non_adjacent_identical_rows_are_not_folded() -> None:
    node = NodeDraft(
        "Node1",
        rows=(
            _row("Row1", "2N"),
            _row("Row2", "3S"),
            _row("Row3", "2N"),
        ),
    )

    assert node_product_type(node.rows) == "(2N)*1+(3S)*1+(2N)*1"


def test_row_product_type_uses_legacy_row_names_when_entries_are_absent() -> None:
    row = RowDraft("Row1", rackings=("3N", "3S"))

    assert row_product_type(row) == "3N+3S"


def test_empty_row_breaks_adjacency_instead_of_being_skipped() -> None:
    node = NodeDraft(
        "Node1",
        rows=(
            _row("Row1", "2N"),
            RowDraft("Row2"),
            _row("Row3", "2N"),
        ),
    )

    assert node_product_type(node.rows) == "(2N)*1+(2N)*1"


def test_agent3_export_adds_product_type_and_per_inv_scale() -> None:
    scale = DrawingScale(12, 0.5, 6000, 4000, 200)
    tree = _tree(NodeDraft("Node1", rows=(_row("Row1", "3N", "3S"),)), scale)

    payload = reviewed_tree_to_export_payload(tree)

    # 郑立达's document places scale at the top level; the agreed Agent4
    # contract keeps it on each INV instead.
    assert "scale" not in payload
    assert payload["invs"][0]["scale"] == {
        "pixels_per_inch": 200,
        "feet_per_pixel": 0.5,
        "feet_per_inch": 100.0,
    }
    assert payload["invs"][0]["nodes"][0]["product_type"] == "(3N+3S)*1"


def test_export_rejects_scale_without_page_ppi() -> None:
    """没有 PDF 页面尺寸时不得猜 250 PPI，而是显式报错。"""

    scale = DrawingScale(1, 0.32)
    tree = _tree(NodeDraft("Node1"), scale)

    with pytest.raises(ScalePpiUnavailable, match="page 1"):
        reviewed_tree_to_export_payload(tree)


def test_agent4_round_trip_keeps_product_type_and_inv_scale() -> None:
    scale = DrawingScale(12, 0.48, 6000, 4000, 166.66666666666666)
    tree = _tree(
        NodeDraft("Node1", rows=(_row("Row1", "3 N"), _row("Row2", "3 P"))),
        scale,
    )
    structure = reviewed_tree_to_validation_payload(tree)

    assert structure["invs"][0]["nodes"][0]["product_type"] == "(3N)*1+(3P)*1"
    assert structure["invs"][0]["scale"] == {
        "pixels_per_inch": pytest.approx(166.66666666666666),
        "feet_per_pixel": pytest.approx(0.48),
        "feet_per_inch": pytest.approx(80.0),
    }

    report = Agent4ValidationService().validate(
        {"tracker_totals": [], "grand_total": 0},
        structure,
    )
    exported = validation_report_to_export_payload(report)

    assert report.inv_comparisons[0].nodes[0].product_type == "(3N)*1+(3P)*1"
    assert exported["invs"][0]["nodes"][0]["product_type"] == "(3N)*1+(3P)*1"
    assert exported["invs"][0]["scale"] == {
        "pixels_per_inch": pytest.approx(166.66666666666666),
        "feet_per_pixel": pytest.approx(0.48),
        "feet_per_inch": pytest.approx(80.0),
    }


def test_agent4_accepts_design_scale_when_page_scales_are_absent() -> None:
    structure = {
        "project_type": "LYNX",
        "invs": [
            {
                "name": "INV1",
                "page": 5,
                "scale": {
                    "pixels_per_inch": 250,
                    "feet_per_pixel": 0.32,
                    "feet_per_inch": 80,
                },
                "nodes": [],
            }
        ],
    }

    report = Agent4ValidationService().validate(
        {"tracker_totals": [], "grand_total": 0},
        structure,
    )
    exported = validation_report_to_export_payload(report)

    assert exported["invs"][0]["scale"] == {
        "pixels_per_inch": 250.0,
        "feet_per_pixel": 0.32,
        "feet_per_inch": 80.0,
    }


def test_agent3_debug_export_always_carries_the_three_scale_values() -> None:
    page = SimpleNamespace(
        cab_segments=(),
        detections=(),
        issues=(),
        region_images=(),
    )

    data = lynx_result_debug_dict(
        page,
        (),
        DrawingScale(1, 0.32, pixels_per_inch=250),
        {},
    )

    scale = data["current"]["scale"]
    assert scale["pixels_per_inch"] == 250.0
    assert scale["feet_per_pixel"] == 0.32
    assert scale["feet_per_inch"] == 80.0


def test_agent3_debug_export_reports_missing_page_ppi() -> None:
    """调试导出保持可用，但明确标记无法换算 ft/in。"""

    page = SimpleNamespace(
        cab_segments=(),
        detections=(),
        issues=(),
        region_images=(),
    )

    data = lynx_result_debug_dict(page, (), DrawingScale(1, 0.32), {})

    scale = data["current"]["scale"]
    assert scale["feet_per_pixel"] == 0.32
    assert scale["feet_per_inch"] is None
    assert "no PDF page size" in scale["feet_per_inch_error"]


def test_count_import_accepts_per_inv_scale_without_page_scales() -> None:
    project = Project()
    import_agent4_payload_to_project(
        project,
        {
            "project_type": "LYNX",
            "invs": [
                {
                    "name": "INV1",
                    "page": 5,
                    "scale": {
                        "pixels_per_inch": 250,
                        "feet_per_pixel": 0.32,
                        "feet_per_inch": 80,
                    },
                    "nodes": [],
                }
            ],
        },
    )

    assert project.page_scales == [
        DrawingScale(5, 0.32, pixels_per_inch=250.0, feet_per_inch=80.0)
    ]
