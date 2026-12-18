"""Explicit MCP schemas. Business validation remains in the correction service."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    page_number: int = Field(ge=1)
    reason: str = Field(min_length=1)


class EntityOperation(Operation):
    entity_id: str = Field(min_length=1)


BBox = Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=4, max_length=4)]
Orientation = Literal["P-N", "P-S", "P-E", "P-W", "P-B", "N-B"]


class InitializePage(Operation):
    op: Literal["initialize_page"]
    inv_name: str
    image_width: int = Field(ge=1, le=20000)
    image_height: int = Field(ge=1, le=20000)


class AddChild(Operation):
    op: Literal["add_detection"]
    kind: Literal["Tracker", "Box"]
    bbox: BBox
    parent_id: str = Field(min_length=1)


class AddNode(Operation):
    op: Literal["add_detection"]
    kind: Literal["Node"]
    bbox: BBox
    name: str = Field(min_length=1)
    inv_name: str = None


class UpdateDetection(EntityOperation):
    op: Literal["update_detection"]
    bbox: BBox = None
    parent_id: str = None


class DeleteDetection(EntityOperation):
    op: Literal["delete_detection"]


class MergeTrackers(EntityOperation):
    op: Literal["merge_trackers"]
    other_entity_id: str = Field(min_length=1)
    fragments_confirmed: Literal[True]


class DeleteNode(EntityOperation):
    op: Literal["delete_node"]


class DeleteOtherBlock(EntityOperation):
    op: Literal["delete_other_block_region"]
    other_block_confirmed: Literal[True]


class RenameNode(EntityOperation):
    op: Literal["rename_node"]
    name: str = Field(min_length=1)


class RenameInv(Operation):
    op: Literal["rename_inv"]
    name: str = Field(min_length=1)


class TableRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    node: str = Field(min_length=1)
    string_number: int = Field(ge=0)
    cable_type: str = ""


class ReplaceTableRows(Operation):
    op: Literal["replace_table_rows"]
    rows: list[TableRow]


class MarkNode(Operation):
    op: Literal["mark_node_for_review"]
    name: str = Field(min_length=1)
    bbox: BBox = None


class ResolveNode(EntityOperation):
    op: Literal["resolve_node_review"]


class UpdateNodeProperties(EntityOperation):
    op: Literal["update_node_properties"]
    box_position: float = Field(default=None, description="Legacy input name: updates special_row, not the detection bbox.")
    panel_orientation: Orientation = None
    offset_snap_step_strings: Annotated[float, Field(gt=0)] = None


class RackingEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    rackings: str
    length_str: str


class NodeRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1)
    # Omit for a new Row; retain the ID when editing/reordering an existing Row.
    row_id: str = None
    entries: list[RackingEntry]


class ReplaceNodeRows(EntityOperation):
    op: Literal["replace_node_rows"]
    rows: list[NodeRow]


class UpdateRacking(EntityOperation):
    op: Literal["update_racking"]
    row_id: str = Field(min_length=1)
    entry_index: int = Field(ge=0)
    rackings: str = None
    length_str: str = None


class SetMatchlineLayout(EntityOperation):
    op: Literal["set_matchline_layout"]
    matchline_confirmed: Literal[True]
    reference_label: str = Field(min_length=1)
    continuation_label: str = Field(min_length=1)
    reference_line: BBox
    continuation_line: BBox
    reference_region: BBox
    continuation_region: BBox
    # Each pair explicitly identifies two fragments of ONE physical Tracker.
    tracker_pairs: list[Annotated[list[str], Field(min_length=2, max_length=2)]] = Field(default_factory=list)


class ClearMatchlineLayout(EntityOperation):
    op: Literal["clear_matchline_layout"]


class SetPageScale(Operation):
    op: Literal["set_page_scale"]
    # Supply exactly one unit; ft/in requires the original PDF page size.
    feet_per_inch: Annotated[float, Field(gt=0)] = None
    feet_per_pixel: Annotated[float, Field(gt=0)] = None


class RecognizeScaleRegion(Operation):
    op: Literal["recognize_scale_region"]
    bbox: BBox


Point = Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=2, max_length=2)]
Line = Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=4, max_length=4)]


class CabLine(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    start: Point
    end: Point


class ReplaceCabSegments(Operation):
    op: Literal["replace_cab_segments"]
    segments: list[CabLine]


class AddCabSegment(Operation):
    op: Literal["add_cab_segment"]
    start: Point
    end: Point


class DeleteCabSegment(Operation):
    op: Literal["delete_cab_segment"]
    segment_index: int = Field(ge=0)


class SetNodeCabPath(EntityOperation):
    op: Literal["set_node_cab_path"]
    points: Annotated[list[Annotated[list[float], Field(min_length=2, max_length=2)]], Field(min_length=2)]
    coordinate_space: Literal["page", "measurement"] = "page"

    @model_validator(mode="after")
    def validate_points(self):
        from math import isfinite
        if any(not isfinite(v) for p in self.points for v in p):
            raise ValueError("CAB coordinates must be finite")
        if self.coordinate_space == "page" and any(not 0 <= v <= 1 for p in self.points for v in p):
            raise ValueError("Page CAB coordinates must be normalized to 0..1")
        return self


class ClearNodeCabPath(EntityOperation):
    op: Literal["clear_node_cab_path"]


class LynxBox(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    entity_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    bbox: BBox
    label: str = ""
    label_bbox: BBox = None


class LynxCluster(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    entity_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    bbox: BBox
    boxes: list[LynxBox]


class ReplaceLynxClusters(Operation):
    op: Literal["replace_lynx_clusters"]
    clusters: list[LynxCluster]


class SetNodeBox(EntityOperation):
    op: Literal["set_node_box"]
    associated_box_id: str


class AddLynxBox(Operation):
    op: Literal["add_lynx_box"]
    cluster_id: str = Field(min_length=1)
    box: LynxBox
    node_entity_id: str = None


class UpdateLynxBox(EntityOperation):
    op: Literal["update_lynx_box"]
    name: str = Field(default=None, min_length=1)
    label: str = None
    bbox: BBox = None
    label_bbox: BBox | None = None


class DeleteLynxBox(EntityOperation):
    op: Literal["delete_lynx_box"]


class ContinuationPart(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    page_number: int = Field(ge=1)
    source_label: str = Field(min_length=1)
    reference_label: str = Field(min_length=1)
    source_line: Line
    reference_line: Line
    source_region: BBox
    tracker_ids: list[str]
    cab_segment_indices: list[Annotated[int, Field(ge=0)]] = Field(default_factory=list)


class SetContinuationLayout(EntityOperation):
    op: Literal["set_continuation_layout"]
    alignment_confirmed: Literal[True]
    parts: Annotated[list[ContinuationPart], Field(min_length=1)]
    tracker_pairs: list[Annotated[list[str], Field(min_length=2, max_length=2)]] = Field(default_factory=list)


class ClearContinuationLayout(EntityOperation):
    op: Literal["clear_continuation_layout"]


# AddNode/AddChild share an op and are distinguished by kind.
CorrectionOperation = (
    InitializePage | AddNode | AddChild | UpdateDetection | DeleteDetection | MergeTrackers
    | DeleteNode | DeleteOtherBlock | RenameNode | RenameInv | ReplaceTableRows
    | MarkNode | ResolveNode | UpdateNodeProperties | ReplaceNodeRows | UpdateRacking
    | SetMatchlineLayout | ClearMatchlineLayout
    | SetPageScale | RecognizeScaleRegion
    | ReplaceCabSegments | AddCabSegment | DeleteCabSegment | SetNodeCabPath | ClearNodeCabPath
    | ReplaceLynxClusters | SetNodeBox | AddLynxBox | UpdateLynxBox | DeleteLynxBox
    | SetContinuationLayout | ClearContinuationLayout
)
