"""LYNX Plus layout table rows from Agent3 structure; demo JSON helpers for tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from typing import Any

from ..info_recognition import (
    NumStrDetail,
    OverallSiteExtraction,
    TrackerFieldValue,
    TrackerOcrFields,
    build_agent4_validation_input,
)
from ..models import NodeDraft, ReviewedTree
from .drawing_scale import LynxPlusLayoutScale
from .lynx_plus_measurements import (
    cab_field_shows_auto,
    cab_metric_value,
    format_cab_measurement_display,
    format_special_row_display,
    node_has_lynx_plus_layout,
)
from .service import Agent4ValidationService

_LYNX_PLUS_DEMO_STRUCTURE_JSON = Path(__file__).with_name(
    "lynx_plus_demo_structure.json"
)


def sample_lynx_plus_drawing_scale() -> LynxPlusLayoutScale:
    """Placeholder scale until Agent3 reads it from the drawing."""

    return LynxPlusLayoutScale(
        pixels_per_inch=250,
        feet_per_pixel=0.63,
        feet_per_inch=80,
    )


def sample_lynx_plus_structure_payload() -> dict[str, Any]:
    """Agent4 structure demo; edit ``lynx_plus_demo_structure.json`` in this folder."""

    with _LYNX_PLUS_DEMO_STRUCTURE_JSON.open(encoding="utf-8") as handle:
        return json.load(handle)


def sample_lynx_plus_demo_agent2_validation_payload() -> dict[str, object]:
    """Minimal Agent2 totals paired with ``sample_lynx_plus_structure_payload``."""

    def field(label: str, value: str) -> TrackerFieldValue:
        return TrackerFieldValue(label=label, meaning="", value=value)

    extraction = OverallSiteExtraction(
        page_number=1,
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=field("MODULE MODEL", "Panel"),
                module_stc_dc_rating_w=field("POWER", "605W"),
                string_count=field("STRING COUNT", "0"),
                num_str=field("Num-STR", "9-STR, 13-STR"),
                num_str_details=(
                    NumStrDetail("9-STR", "19"),
                    NumStrDetail("13-STR", "21"),
                ),
            ),
        ),
    )
    return build_agent4_validation_input((extraction,))


def sample_lynx_plus_demo_reviewed_tree() -> ReviewedTree:
    """Parsed demo tree: every Node includes LYNX Plus layout fields."""

    report = Agent4ValidationService().validate(
        sample_lynx_plus_demo_agent2_validation_payload(),
        sample_lynx_plus_structure_payload(),
    )
    assert report.reviewed_tree is not None
    return report.reviewed_tree


def _name_key(value: str) -> str:
    return value.strip().casefold()


def total_cab_matches_horizontal_plus_vertical(
    total: float | None,
    horizontal: float | None,
    vertical: float | None,
) -> bool:
    """True when total CAB length equals horizontal + vertical (Box Position column)."""

    if total is None or horizontal is None or vertical is None:
        return False
    return isclose(
        total,
        horizontal + vertical,
        rel_tol=1e-5,
        abs_tol=0.001,
    )


@dataclass(frozen=True)
class LynxPlusLayoutValidationRow:
    """One Node row in the LYNX Plus layout validation table."""

    inv_name: str
    node_name: str
    associated_box: str
    box_position_text: str
    horizontal_cab_text: str
    vertical_cab_text: str
    total_cab_length_ft: float
    total_horizontal_cab_length_ft: float
    total_vertical_cab_length_ft: float
    rows_crossed: int
    special_row: str
    passed: bool
    total_cab_auto: bool = True
    horizontal_cab_auto: bool = True
    vertical_cab_auto: bool = True


def _layout_row_from_node(inv_name: str, node: NodeDraft) -> LynxPlusLayoutValidationRow:
    total_value, total_cab_auto = cab_metric_value(
        node.total_cab_length if node.total_cab_length else None,
        cab_auto=cab_field_shows_auto(node, "total_cab_length"),
    )
    horizontal_value, horizontal_cab_auto = cab_metric_value(
        node.total_horizontal_cab_length if node.total_horizontal_cab_length else None,
        cab_auto=cab_field_shows_auto(node, "total_horizontal_cab_length"),
    )
    vertical_value, vertical_cab_auto = cab_metric_value(
        node.total_vertical_cab_length if node.total_vertical_cab_length else None,
        cab_auto=cab_field_shows_auto(node, "total_vertical_cab_length"),
    )
    return LynxPlusLayoutValidationRow(
        inv_name=inv_name,
        node_name=node.name,
        associated_box=node.associated_box,
        box_position_text=format_cab_measurement_display(node.total_cab_length or None),
        horizontal_cab_text=format_cab_measurement_display(
            node.total_horizontal_cab_length or None
        ),
        vertical_cab_text=format_cab_measurement_display(
            node.total_vertical_cab_length or None
        ),
        total_cab_length_ft=total_value if total_value is not None else 0.0,
        total_horizontal_cab_length_ft=(
            horizontal_value if horizontal_value is not None else 0.0
        ),
        total_vertical_cab_length_ft=(
            vertical_value if vertical_value is not None else 0.0
        ),
        rows_crossed=int(node.rows_crossed or 0),
        special_row=format_special_row_display(node.special_row),
        passed=total_cab_matches_horizontal_plus_vertical(
            total_value,
            horizontal_value,
            vertical_value,
        ),
        total_cab_auto=total_cab_auto,
        horizontal_cab_auto=horizontal_cab_auto,
        vertical_cab_auto=vertical_cab_auto,
    )


def lynx_plus_layout_rows_from_tree(
    tree: ReviewedTree | None,
) -> tuple[LynxPlusLayoutValidationRow, ...]:
    if tree is None:
        return ()
    rows: list[LynxPlusLayoutValidationRow] = []
    for inv in tree.invs:
        for node in inv.nodes:
            if not node_has_lynx_plus_layout(node):
                continue
            rows.append(_layout_row_from_node(inv.name, node))
    return tuple(rows)


def lynx_plus_layout_rows_for_inv(
    tree: ReviewedTree | None,
    inv_name: str,
    *,
    node_names: tuple[str, ...] = (),
) -> tuple[LynxPlusLayoutValidationRow, ...]:
    """Layout rows for one INV from the reviewed Agent3 tree only."""

    inv_key = _name_key(inv_name)
    rows = tuple(
        row
        for row in lynx_plus_layout_rows_from_tree(tree)
        if _name_key(row.inv_name) == inv_key
    )
    if not node_names:
        return rows
    allowed = {_name_key(name) for name in node_names if name.strip()}
    return tuple(row for row in rows if _name_key(row.node_name) in allowed)


def sample_lynx_plus_layout_validation_rows() -> tuple[LynxPlusLayoutValidationRow, ...]:
    """All demo layout rows (one per Node in ``sample_lynx_plus_demo_reviewed_tree``)."""

    return lynx_plus_layout_rows_from_tree(sample_lynx_plus_demo_reviewed_tree())
