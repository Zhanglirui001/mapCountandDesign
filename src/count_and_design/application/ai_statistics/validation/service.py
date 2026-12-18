"""Agent4 validation calculation for AI Statistics."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from ...ai.types import BoundingBox
from ....models.drawing_scale import DrawingScale, ScalePpiUnavailable
from ....models.migrations import migrate_node_data
from ..counts import Count, parse_count, sum_counts
from ..product_type import node_product_type

from .auto_metric import AutoMetricError, auto_metric_to_dict, parse_auto_metric
from .drawing_scale import (
    DrawingScaleError,
    LynxPlusLayoutScale,
    drawing_scale_to_dict,
    parse_drawing_scale,
)

from ..models import (
    AutoMetric,
    BoxDraft,
    CabMeasurement,
    ClusterDraft,
    InvDraft,
    NodeDraft,
    OcrField,
    RackingEntryDraft,
    ReviewedTree,
    RowDraft,
    SourceReference,
    TrackerOcrTotal,
    TrackerQuantity,
    ValidationDifference,
    ValidationInvComparison,
    ValidationNodeComparison,
    ValidationReport,
    ValidationTrackerComparison,
)

if TYPE_CHECKING:
    from ..element_recognition.contracts import ElementRecognitionResult


class Agent4ValidationError(ValueError):
    """Raised when Agent4 receives malformed validation input."""


class Agent4ValidationService:
    """Build validation reports from Agent2 and Agent3 JSON payloads."""

    def validate(
        self,
        tracker_totals_payload: Mapping[str, Any],
        structure_payload: Mapping[str, Any],
    ) -> ValidationReport:
        tracker_totals = _parse_tracker_totals(tracker_totals_payload)
        reviewed_tree = _parse_reviewed_tree(structure_payload)
        table_rows_by_inv = _table_rows_by_inv(structure_payload)
        inv_name_counts = Counter(inv.name for inv in reviewed_tree.invs)
        tracker_types = _collect_tracker_types(tracker_totals, reviewed_tree)

        inv_comparisons: list[ValidationInvComparison] = []
        validated_invs: list[InvDraft] = []
        legacy_differences: list[ValidationDifference] = []
        structure_tracker_totals: Counter[str] = Counter()

        for inv in reviewed_tree.invs:
            table_rows = tuple(
                row for row in table_rows_by_inv.get(inv.name, ())
                if row.belongs_to(inv, inv_name_counts[inv.name])
            )
            if table_rows:
                rows_by_name: dict[str, list[_ReviewedTableRow]] = defaultdict(list)
                for row in table_rows:
                    rows_by_name[_name_key(row.node)].append(row)
                nodes = []
                for node in inv.nodes:
                    matches = rows_by_name.get(_name_key(node.name), ())
                    cable_type = matches[0].cable_type if len(matches) == 1 else None
                    nodes.append(node if cable_type is None else replace(node, cable_type=cable_type))
                inv = replace(inv, nodes=tuple(nodes))
            validated_invs.append(inv)
            inv_tracker_counts: Counter[str] = Counter()
            node_comparisons: list[ValidationNodeComparison] = []
            inv_calculated_total = 0
            inv_ocr_total = 0
            for node in inv.nodes:
                node_tracker_counts = _tracker_counter(node.tracker_counts)
                calculated_total = _calculated_string_total(node_tracker_counts)
                ocr_total = node.ocr_string_count
                ocr_total_present = node.has_ocr_string_count
                inv_tracker_counts.update(node_tracker_counts)
                structure_tracker_totals.update(node_tracker_counts)
                inv_calculated_total += calculated_total
                if ocr_total_present:
                    inv_ocr_total += ocr_total
                comparison = ValidationNodeComparison(
                    inv_name=inv.name,
                    node_name=node.name,
                    tracker_counts=_quantities_for_types(
                        tracker_types,
                        node_tracker_counts,
                    ),
                    calculated_total=calculated_total,
                    ocr_total=ocr_total,
                    ocr_total_present=ocr_total_present,
                    source=SourceReference(page_number=inv.page),
                    recognition_id=node.recognition_id,
                    product_type=node.product_type or node_product_type(node.rows),
                )
                node_comparisons.append(comparison)
                legacy_differences.append(
                    ValidationDifference(
                        page_number=inv.page,
                        inv_name=inv.name,
                        node_name=node.name,
                        calculated_total=calculated_total,
                        ocr_total=ocr_total,
                    )
                )

            # Node Details must show the union of the reviewed table and the
            # reviewed structure. A table row that no Node consumed (YOLO
            # missed it or review deleted the Node) has no structure total,
            # so it would otherwise disappear from Agent4's comparison.
            consumed_names = {_name_key(node.name) for node in inv.nodes}
            for table_row in table_rows:
                if _name_key(table_row.node) in consumed_names:
                    continue
                comparison = ValidationNodeComparison(
                    inv_name=inv.name,
                    node_name=table_row.node,
                    tracker_counts=_quantities_for_types(
                        tracker_types,
                        Counter(),
                    ),
                    calculated_total=0,
                    ocr_total=table_row.string_number,
                    ocr_total_present=True,
                    source=SourceReference(
                        page_number=table_row.page,
                        source="agent3:table-row",
                    ),
                )
                node_comparisons.append(comparison)
                inv_ocr_total += table_row.string_number
                legacy_differences.append(
                    ValidationDifference(
                        page_number=table_row.page,
                        inv_name=inv.name,
                        node_name=table_row.node,
                        calculated_total=0,
                        ocr_total=table_row.string_number,
                    )
                )

            inv_comparisons.append(
                ValidationInvComparison(
                    inv_name=inv.name,
                    page=inv.page,
                    node_count=len(inv.nodes),
                    tracker_counts=_quantities_for_types(
                        tracker_types,
                        inv_tracker_counts,
                    ),
                    calculated_total=inv_calculated_total,
                    ocr_total=inv_ocr_total,
                    nodes=tuple(node_comparisons),
                    recognition_id=inv.recognition_id,
                )
            )

        ocr_by_type = {item.tracker_type: item.total for item in tracker_totals}
        tracker_comparisons = tuple(
            ValidationTrackerComparison(
                tracker_type=tracker_type,
                structure_total=structure_tracker_totals[tracker_type],
                ocr_total=ocr_by_type.get(tracker_type, 0),
            )
            for tracker_type in tracker_types
        )
        ocr_grand_total = _to_count(
            tracker_totals_payload.get(
                "grand_total",
                sum_counts(item.total for item in tracker_totals),
            ),
            "grand_total",
        )

        return ValidationReport(
            differences=tuple(legacy_differences),
            source=SourceReference(source="agent4:validation"),
            tracker_totals=tracker_totals,
            reviewed_tree=replace(reviewed_tree, invs=tuple(validated_invs)),
            inv_comparisons=tuple(inv_comparisons),
            tracker_comparisons=tracker_comparisons,
            calculated_grand_total=sum(structure_tracker_totals.values()),
            ocr_grand_total=ocr_grand_total,
        )


def validation_report_to_export_payload(report: ValidationReport) -> dict[str, Any]:
    """Return the final Agent4 JSON payload used by Download/Import."""

    if report.reviewed_tree is None:
        return {
            "project_type": "",
            "length_identifiers": [],
            "invs": [],
        }
    return reviewed_tree_to_export_payload(report.reviewed_tree)


def reviewed_tree_to_export_payload(tree: ReviewedTree) -> dict[str, Any]:
    """Serialize reviewed Agent3 structure to the Count import JSON shape.

    The design contract places the scale object on each INV as
    ``{pixels_per_inch, feet_per_pixel, feet_per_inch}``.  ``page_scales``
    remains alongside it for the per-page provenance Count needs to round-trip
    the project.
    """

    scales_by_page = {scale.page_number: scale for scale in tree.page_scales}
    payload: dict[str, Any] = {
        "project_type": tree.project_type,
        "page_scales": [scale.to_dict() for scale in tree.page_scales],
        "length_identifiers": [
            {
                "name": identifier.name,
                "label": identifier.value,
            }
            for identifier in tree.length_identifiers
        ],
        "invs": [
            _inv_export_payload(inv, scales_by_page) for inv in tree.invs
        ],
    }
    if tree.lynx_plus_layout_scale is not None:
        payload["scale"] = drawing_scale_to_dict(tree.lynx_plus_layout_scale)
    return payload


def _inv_export_payload(
    inv: InvDraft,
    scales_by_page: Mapping[int, DrawingScale],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": inv.name,
        "page": inv.page,
    }
    if inv.rtr_distance_ft is not None:
        payload["rtr_distance_ft"] = inv.rtr_distance_ft
    scale = _scale_for_inv(inv, scales_by_page)
    if scale is not None:
        try:
            payload["scale"] = scale.to_scale_dict()
        except ScalePpiUnavailable as exc:
            # The design contract cannot be produced without a real page PPI;
            # name the INV so the reviewer knows which page must be re-imported.
            raise ScalePpiUnavailable(
                f"INV {inv.name!r} (page {scale.page_number}) has no PDF page "
                "size; feet per inch cannot be derived."
            ) from exc
    payload["clusters"] = [
        {
            "name": cluster.name, "recognition_id": cluster.recognition_id,
            "boxes": [
                {"name": box.name, "recognition_id": box.recognition_id,
                 "label": box.label, "manual": box.manual,
                 "xyxy": [box.source.bbox.x1, box.source.bbox.y1, box.source.bbox.x2, box.source.bbox.y2] if box.source.bbox else None,
                 "label_xyxy": [box.label_bbox.x1, box.label_bbox.y1, box.label_bbox.x2, box.label_bbox.y2] if box.label_bbox else None}
                for box in cluster.boxes
            ],
        }
        for cluster in inv.clusters
    ]
    payload["nodes"] = [
        {
            "name": node.name,
            "special_row": node.special_row,
            "associated_box": node.associated_box,
            "associated_box_id": node.associated_box_id,
            "total_cab_length": _serialize_cab_measurement(
                node.total_cab_length if node.total_cab_length else None
            ),
            "total_horizontal_cab_length": _serialize_cab_measurement(
                node.total_horizontal_cab_length
                if node.total_horizontal_cab_length
                else None
            ),
            "total_vertical_cab_length": _serialize_cab_measurement(
                node.total_vertical_cab_length
                if node.total_vertical_cab_length
                else None
            ),
            "rows_crossed": node.rows_crossed,
            "cab_path": [list(point) for point in node.cab_path],
            "cab_status": node.cab_status,
            "manual_fields": list(node.manual_fields),
            "product_type": node.product_type or node_product_type(node.rows),
            **({"cable_type": node.cable_type} if node.cable_type else {}),
            "rows": [
                {
                    "name": row.name,
                    "racking_entries": [
                        {
                            "rackings": entry.rackings,
                            "offset": {
                                "length_str": entry.length_str or "0mm",
                            },
                        }
                        for entry in _export_row_entries(row)
                    ],
                }
                for row in node.rows
            ],
        }
        for node in inv.nodes
    ]
    return payload


def _scale_for_inv(
    inv: InvDraft,
    scales_by_page: Mapping[int, DrawingScale],
) -> DrawingScale | None:
    page = inv.page if inv.page is not None else inv.source.page_number
    if page is not None:
        scale = scales_by_page.get(page)
        if scale is not None:
            return scale
    # Legacy pages without an anchor still have an unambiguous scale when the
    # drawing was recognized with a single page scale.
    if len(scales_by_page) == 1:
        return next(iter(scales_by_page.values()))
    return None


def reviewed_tree_to_validation_payload(tree: ReviewedTree) -> dict[str, Any]:
    """Serialize the reviewed Agent3 tree including Agent4-only totals.

    ``recognition_id`` values are carried through so every Agent4 row keeps
    the entity link needed to navigate back to its Agent3 page and Node.
    """

    payload = reviewed_tree_to_export_payload(tree)
    for inv_payload, inv in zip(payload["invs"], tree.invs):
        inv_payload["page"] = inv.page
        inv_payload["recognition_id"] = inv.recognition_id
        for node_payload, node in zip(inv_payload["nodes"], inv.nodes):
            for row_payload, row in zip(node_payload["rows"], node.rows):
                if row.issues:
                    row_payload["issues"] = list(row.issues)
            node_payload["recognition_id"] = node.recognition_id
            node_payload["ocr_string_count"] = node.ocr_string_count
            node_payload["has_ocr_string_count"] = node.has_ocr_string_count
            node_payload["tracker_num"] = [
                {
                    "tracker_type": quantity.tracker_type,
                    "tracker_count": quantity.tracker_count,
                }
                for quantity in node.tracker_counts
            ]
    return payload


def element_review_to_validation_payload(
    result: ElementRecognitionResult,
) -> dict[str, Any]:
    """Serialize a reviewed Agent3 result for Agent4, table rows included.

    ``reviewed_tree_to_validation_payload`` alone carries only the Nodes the
    reviewed structure kept, so it hides every reviewed table row that no
    Node consumed. Attaching each page's reviewed table rows to the INV
    branch that owns the page lets Agent4 compare the union of table
    recognition and reviewed structure instead of their intersection.
    """

    payload = reviewed_tree_to_validation_payload(result.reviewed_tree)
    payload["table_rows"] = _agent4_table_rows(result)
    return payload


def _agent4_table_rows(result: ElementRecognitionResult) -> list[dict[str, Any]]:
    inv_by_page = _inv_by_page(result.reviewed_tree)
    rows: list[dict[str, Any]] = []
    for page in result.pages:
        # Page anchors survive INV renames and retain empty page branches.
        # The page's own name is only a fallback for unanchored legacy trees.
        inv = inv_by_page.get(page.page_number) or _unanchored_inv_for_page(
            result.reviewed_tree,
            page.inv_name,
        )
        if inv is None or not inv.name.strip():
            # The INV branch that owned this page was deleted; there is no
            # comparison row left to attach the table OCR reference to.
            continue
        for row in page.table_rows:
            node = row.node.strip()
            if not node:
                continue
            rows.append(
                {
                    "inv_name": inv.name,
                    "inv_recognition_id": inv.recognition_id,
                    "page": page.page_number,
                    "node": node,
                    "string_number": row.string_number,
                    **({"cable_type": row.cable_type} if row.cable_type else {}),
                }
            )
    return rows


def _inv_by_page(tree: ReviewedTree) -> dict[int, InvDraft]:
    """Map owned pages to branches without collapsing equal INV names."""

    owners: dict[int, InvDraft] = {}
    for inv in tree.invs:
        if inv.page is not None:
            owners.setdefault(inv.page, inv)
        if inv.source.page_number is not None:
            owners.setdefault(inv.source.page_number, inv)
        for node in inv.nodes:
            if node.source.page_number is not None:
                owners.setdefault(node.source.page_number, inv)
    return owners


def _unanchored_inv_for_page(tree: ReviewedTree, page_inv_name: str) -> InvDraft | None:
    """Keep name-only legacy payloads usable without adopting deleted pages.

    An anchored branch on another page must never consume this page's table,
    even when both branches originally had the same name.
    """

    key = _name_key(page_inv_name)
    if not key:
        return None
    matches = [
        inv for inv in tree.invs
        if _name_key(inv.name) == key
        and inv.page is None
        and inv.source.page_number is None
        and not any(node.source.page_number is not None for node in inv.nodes)
    ]
    return matches[0] if len(matches) == 1 else None


def _export_row_entries(row: RowDraft) -> tuple[RackingEntryDraft, ...]:
    if row.racking_entries:
        return row.racking_entries
    return tuple(
        RackingEntryDraft(rackings=racking, length_str="0mm")
        for racking in row.rackings
    )


@dataclass(frozen=True)
class _ReviewedTableRow:
    """One reviewed table row carried into the Agent4 comparison."""

    page: int | None
    node: str
    string_number: int
    inv_recognition_id: str = ""
    cable_type: str | None = None

    def belongs_to(self, inv: InvDraft, inv_name_count: int) -> bool:
        if self.inv_recognition_id:
            return self.inv_recognition_id == inv.recognition_id
        # Older payloads use the page to distinguish equal INV names.
        return inv_name_count == 1 or (self.page is not None and self.page == inv.page)


def _table_rows_by_inv(
    payload: Mapping[str, Any],
) -> dict[str, tuple[_ReviewedTableRow, ...]]:
    grouped: dict[str, list[_ReviewedTableRow]] = {}
    rows = _sequence(payload.get("table_rows", ()), "table_rows")
    for index, item in enumerate(rows):
        data = _mapping(item, f"table_rows[{index}]")
        inv_name = str(data.get("inv_name", "")).strip()
        node = str(data.get("node", "")).strip()
        if not inv_name or not node:
            raise Agent4ValidationError(
                f"table_rows[{index}] requires inv_name and node"
            )
        grouped.setdefault(inv_name, []).append(
            _ReviewedTableRow(
                page=_optional_int(
                    data.get("page"),
                    f"table_rows[{index}].page",
                ),
                node=node,
                string_number=_to_int(
                    data.get("string_number", 0),
                    f"table_rows[{index}].string_number",
                ),
                inv_recognition_id=str(data.get("inv_recognition_id", "")),
                cable_type=str(data["cable_type"] or "").strip() if "cable_type" in data else None,
            )
        )
    return {name: tuple(items) for name, items in grouped.items()}


def _parse_tracker_totals(payload: Mapping[str, Any]) -> tuple[TrackerOcrTotal, ...]:
    rows = _sequence(payload.get("tracker_totals", ()), "tracker_totals")
    parsed: list[TrackerOcrTotal] = []
    for index, row in enumerate(rows):
        data = _mapping(row, f"tracker_totals[{index}]")
        tracker_type = str(data.get("tracker_type", "")).strip()
        if not tracker_type:
            raise Agent4ValidationError(f"tracker_totals[{index}].tracker_type is required")
        power_counts = _mapping(data.get("power_counts", {}), "power_counts")
        fields = tuple(
            OcrField(name=str(name), value=str(_to_count(value, str(name))))
            for name, value in power_counts.items()
        )
        total = _to_count(
            data.get("total", sum_counts(_to_count(field.value, field.name) for field in fields)),
            f"tracker_totals[{index}].total",
        )
        parsed.append(
            TrackerOcrTotal(
                tracker_type=tracker_type,
                total=total,
                fields=fields,
            )
        )
    return tuple(parsed)


def _parse_reviewed_tree(payload: Mapping[str, Any]) -> ReviewedTree:
    length_identifiers = tuple(
        OcrField(
            name=str(_mapping(item, "length_identifiers[]").get("name", "")),
            value=str(_mapping(item, "length_identifiers[]").get("label", "")),
        )
        for item in _sequence(payload.get("length_identifiers", ()), "length_identifiers")
    )
    invs = []
    page_scales = [
        DrawingScale.from_dict(item) for item in payload.get("page_scales", ())
    ]
    for inv_index, inv_item in enumerate(_sequence(payload.get("invs", ()), "invs")):
        inv_data = _mapping(inv_item, f"invs[{inv_index}]")
        inv_page = _optional_int(inv_data.get("page"), f"invs[{inv_index}].page")
        _merge_scale(page_scales, inv_data.get("scale"), inv_page)
        nodes = []
        for node_index, node_item in enumerate(_sequence(inv_data.get("nodes", ()), "nodes")):
            node_data = migrate_node_data(_mapping(node_item, f"nodes[{node_index}]"))
            rows = []
            for row_item in _sequence(node_data.get("rows", ()), "rows"):
                row_data = _mapping(row_item, "rows[]")
                entries: list[RackingEntryDraft] = []
                for entry_index, entry_item in enumerate(
                    _sequence(row_data.get("racking_entries", ()), "racking_entries")
                ):
                    entry_data = _mapping(
                        entry_item,
                        f"racking_entries[{entry_index}]",
                    )
                    offset_data = _mapping(
                        entry_data.get("offset", {}),
                        f"racking_entries[{entry_index}].offset",
                    )
                    entries.append(
                        RackingEntryDraft(
                            rackings=str(entry_data.get("rackings", "")),
                            length_str=str(offset_data.get("length_str", "0mm")),
                        )
                    )
                rows.append(
                    RowDraft(
                        name=str(row_data.get("name", "")),
                        rackings=tuple(entry.rackings for entry in entries),
                        racking_entries=tuple(entries),
                        issues=tuple(str(code) for code in row_data.get("issues", ())),
                    )
                )
            tracker_counts = tuple(
                TrackerQuantity(
                    tracker_type=str(
                        _mapping(item, "tracker_num[]").get("tracker_type", "")
                    ),
                    tracker_count=_to_int(
                        _mapping(item, "tracker_num[]").get("tracker_count", 0),
                        "tracker_count",
                    ),
                )
                for item in _sequence(node_data.get("tracker_num", ()), "tracker_num")
            )
            try:
                total_cab = _parse_cab_measurement(
                    node_data.get("total_cab_length"),
                    f"nodes[{node_index}].total_cab_length",
                )
                horizontal_cab = _parse_cab_measurement(
                    node_data.get("total_horizontal_cab_length"),
                    f"nodes[{node_index}].total_horizontal_cab_length",
                )
                vertical_cab = _parse_cab_measurement(
                    node_data.get("total_vertical_cab_length"),
                    f"nodes[{node_index}].total_vertical_cab_length",
                )
            except AutoMetricError as exc:
                raise Agent4ValidationError(str(exc)) from exc
            nodes.append(
                NodeDraft(
                    name=str(node_data.get("name", "")),
                    special_row=_parse_special_row(node_data.get("special_row")),
                    associated_box=str(node_data.get("associated_box", "")),
                    associated_box_id=str(node_data.get("associated_box_id", "")),
                    total_cab_length=total_cab,
                    total_horizontal_cab_length=horizontal_cab,
                    total_vertical_cab_length=vertical_cab,
                    rows_crossed=float(node_data["rows_crossed"]) if node_data.get("rows_crossed") is not None else None,
                    cab_path=tuple(tuple(float(v) for v in point) for point in node_data.get("cab_path", ())),
                    cab_status=str(node_data.get("cab_status", "pending")),
                    manual_fields=tuple(node_data.get("manual_fields", ())),
                    rows=tuple(rows),
                    ocr_string_count=_to_int(
                        node_data.get("ocr_string_count", 0),
                        "ocr_string_count",
                    ),
                    has_ocr_string_count=_parse_has_ocr_string_count(node_data),
                    tracker_counts=tracker_counts,
                    recognition_id=str(node_data.get("recognition_id", "")),
                    product_type=str(
                        node_data.get("product_type") or ""
                    ) or node_product_type(tuple(rows)),
                    cable_type=str(node_data.get("cable_type") or "").strip(),
                )
            )
        invs.append(
            InvDraft(
                name=str(inv_data.get("name", "")),
                page=inv_page,
                nodes=tuple(nodes),
                recognition_id=str(inv_data.get("recognition_id", "")),
                clusters=_parse_clusters(inv_data),
                rtr_distance_ft=(
                    float(_to_count(inv_data["rtr_distance_ft"], "rtr_distance_ft"))
                    if inv_data.get("rtr_distance_ft") is not None else None
                ),
            )
        )
    layout_scale: LynxPlusLayoutScale | None = None
    try:
        layout_scale = parse_drawing_scale(payload.get("scale"))
    except DrawingScaleError as exc:
        raise Agent4ValidationError(str(exc)) from exc
    return ReviewedTree(
        invs=tuple(invs),
        project_type=str(payload.get("project_type", "")),
        length_identifiers=length_identifiers,
        page_scales=tuple(sorted(page_scales, key=lambda scale: scale.page_number)),
        lynx_plus_layout_scale=layout_scale,
    )


def _serialize_cab_measurement(measurement: CabMeasurement) -> object | None:
    if not measurement:
        return None
    if isinstance(measurement, AutoMetric):
        return auto_metric_to_dict(measurement)
    return measurement


def _parse_cab_measurement(data: object, label: str) -> CabMeasurement:
    if data is None or data == "":
        return ""
    if isinstance(data, str):
        return data
    metric = parse_auto_metric(data, label)
    return metric if metric is not None else ""


def _parse_special_row(value: object) -> float | str:
    if value in (None, ""):
        return 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    raise Agent4ValidationError("special_row must be a number or string label")


def _lynx_plus_layout_scale(tree: ReviewedTree) -> LynxPlusLayoutScale | None:
    if tree.lynx_plus_layout_scale is not None:
        return tree.lynx_plus_layout_scale
    if not tree.page_scales:
        return None
    scale = tree.page_scales[0]
    if scale.pixels_per_inch is None:
        return None
    ratio = scale.scale_ratio_denominator()
    if ratio is None:
        return None
    return LynxPlusLayoutScale(
        pixels_per_inch=scale.pixels_per_inch,
        feet_per_pixel=scale.feet_per_pixel,
        feet_per_inch=ratio,
    )


def lynx_plus_scale_ratio_denominator(
    tree: ReviewedTree,
    page: int | None,
) -> float | None:
    """Return the scale denominator written into the Excel export."""

    if page is not None:
        for scale in tree.page_scales:
            if scale.page_number == page:
                return scale.scale_ratio_denominator()
    if tree.lynx_plus_layout_scale is not None:
        return tree.lynx_plus_layout_scale.feet_per_inch
    if page is None:
        layout = _lynx_plus_layout_scale(tree)
        return layout.feet_per_inch if layout is not None else None
    return None


def format_lynx_plus_scale_text(denominator: float | None) -> int | float | None:
    """Excel scale cell value, e.g. ``75`` rather than ``1:75``."""
    if denominator is None:
        return None
    if denominator.is_integer():
        return int(denominator)
    return denominator


def _parse_scales(
    payload: Mapping[str, Any],
) -> tuple[tuple[DrawingScale, ...], LynxPlusLayoutScale | None]:
    parsed = tuple(
        DrawingScale.from_dict(_mapping(item, "page_scales[]"))
        for item in _sequence(payload.get("page_scales", ()), "page_scales")
    )
    if parsed:
        layout_scale: LynxPlusLayoutScale | None = None
        try:
            layout_scale = parse_drawing_scale(payload.get("scale"))
        except DrawingScaleError as exc:
            raise Agent4ValidationError(str(exc)) from exc
        return parsed, layout_scale
    try:
        layout_scale = parse_drawing_scale(payload.get("scale"))
    except DrawingScaleError as exc:
        raise Agent4ValidationError(str(exc)) from exc
    if layout_scale is None:
        return (), None
    page_number = 1
    for inv_item in _sequence(payload.get("invs", ()), "invs"):
        inv_data = _mapping(inv_item, "invs[]")
        page = _optional_int(inv_data.get("page"), "invs[].page")
        if page is not None:
            page_number = page
            break
    return (
        (
            DrawingScale(
                page_number=page_number,
                feet_per_pixel=layout_scale.feet_per_pixel,
                pixels_per_inch=layout_scale.pixels_per_inch,
                feet_per_inch=layout_scale.feet_per_inch,
            ),
        ),
        layout_scale,
    )


def _merge_scale(
    page_scales: list[DrawingScale],
    value: object,
    page: int | None,
) -> None:
    """Accept the design-document INV scale when ``page_scales`` is absent.

    Agent4 receives the current payload that carries both the per-page list
    and the per-INV object, but older or external producers may send only the
    latter.  Converting it back into the internal per-page provenance keeps
    the final export lossless.
    """

    if page is None or not isinstance(value, Mapping):
        return
    if any(scale.page_number == page for scale in page_scales):
        return
    data = dict(value)
    data["page"] = page
    page_scales.append(DrawingScale.from_dict(data))


def _parse_clusters(inv_data: Mapping) -> tuple[ClusterDraft, ...]:
    return tuple(
        ClusterDraft(
            name=str(cluster.get("name", "")),
            recognition_id=str(cluster.get("recognition_id", "")),
            source=SourceReference(page_number=inv_data.get("page")),
            boxes=tuple(
                BoxDraft(
                    name=str(box.get("name", "")),
                    recognition_id=str(box.get("recognition_id", "")),
                    label=str(box.get("label", "")),
                    manual=bool(box.get("manual", False)),
                    source=SourceReference(page_number=inv_data.get("page"), bbox=BoundingBox(*box["xyxy"]) if box.get("xyxy") else None),
                    label_bbox=BoundingBox(*box["label_xyxy"]) if box.get("label_xyxy") else None,
                )
                for box in cluster.get("boxes", ())
            ),
        )
        for cluster in inv_data.get("clusters", ())
    )


def _collect_tracker_types(
    tracker_totals: tuple[TrackerOcrTotal, ...],
    reviewed_tree: ReviewedTree,
) -> tuple[str, ...]:
    ordered: list[str] = []
    for row in tracker_totals:
        _append_unique(ordered, row.tracker_type)
    for inv in reviewed_tree.invs:
        for node in inv.nodes:
            for quantity in node.tracker_counts:
                _append_unique(ordered, quantity.tracker_type)
    return tuple(ordered)


def _append_unique(items: list[str], item: str) -> None:
    if item and item not in items:
        items.append(item)


def _name_key(value: str) -> str:
    """Fold case and separators so table and structure names compare equal."""

    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def _tracker_counter(quantities: tuple[TrackerQuantity, ...]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for quantity in quantities:
        counter[quantity.tracker_type] += quantity.tracker_count
    return counter


def _quantities_for_types(
    tracker_types: tuple[str, ...],
    counts: Counter[str],
) -> tuple[TrackerQuantity, ...]:
    return tuple(
        TrackerQuantity(tracker_type=tracker_type, tracker_count=counts[tracker_type])
        for tracker_type in tracker_types
    )


def _calculated_string_total(counts: Counter[str]) -> int:
    return sum(_tracker_width(tracker_type) * count for tracker_type, count in counts.items())


def _tracker_width(tracker_type: str) -> int:
    match = re.search(r"\d+", tracker_type)
    if match is None:
        raise Agent4ValidationError(f"Tracker type has no numeric string count: {tracker_type}")
    return int(match.group(0))


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Agent4ValidationError(f"{label} must be an object")
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise Agent4ValidationError(f"{label} must be a list")
    return value


def _to_int(value: Any, label: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise Agent4ValidationError(f"{label} must be an integer") from exc


def _to_count(value: Any, label: str) -> Count:
    count = parse_count(value)
    if count is None:
        raise Agent4ValidationError(f"{label} must be a finite, non-negative number")
    return count


def _optional_int(value: Any, label: str) -> int | None:
    if value in (None, ""):
        return None
    return _to_int(value, label)


def _parse_has_ocr_string_count(node_data: Mapping[str, Any]) -> bool:
    if "has_ocr_string_count" in node_data:
        return bool(node_data["has_ocr_string_count"])
    return "ocr_string_count" in node_data
