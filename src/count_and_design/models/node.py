from __future__ import annotations

import copy
import re
from math import isfinite
from dataclasses import dataclass, field

from .length import Length
from .row import Row
from .wire import Wire
from .migrations import migrate_node_data



@dataclass
class Node:
    name: str
    racking_pitch: Length | None = None
    cluster_wire: Wire | None = None
    lynx_preset: str | None = None
    total_cab_length: Length | None = None
    special_row: float = 0.0
    rows: list[Row] = field(default_factory=list)
    associated_box: str = ""
    total_horizontal_cab_length: Length | None = None
    total_vertical_cab_length: Length | None = None
    rows_crossed: float | None = None
    drawing_page: int | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.special_row):
            raise ValueError("Special Row must be finite.")
        # Special Row is a non-negative layout offset and cannot represent
        # additional cable length.  Keep the model invariant in one place so
        # project loading and version-history checkout cannot reintroduce
        # legacy negative values.
        if self.special_row < 0:
            self.special_row = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "racking_pitch": self.racking_pitch.to_dict() if self.racking_pitch else None,
            "cluster_wire": self.cluster_wire.to_dict() if self.cluster_wire else None,
            "lynx_preset": self.lynx_preset,
            "total_cab_length": self.total_cab_length.to_dict() if self.total_cab_length else None,
            "special_row": self.special_row,
            "rows": [row.to_dict() for row in self.rows],
            "associated_box": self.associated_box,
            "total_horizontal_cab_length": self.total_horizontal_cab_length.to_dict() if self.total_horizontal_cab_length else None,
            "total_vertical_cab_length": self.total_vertical_cab_length.to_dict() if self.total_vertical_cab_length else None,
            "rows_crossed": self.rows_crossed,
            "drawing_page": self.drawing_page,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object], identifiers: list[object] | None = None) -> "Node":
        data = migrate_node_data(data)
        return cls(
            name=str(data["name"]),
            racking_pitch=Length.from_dict(data.get("racking_pitch"), identifiers),  # type: ignore[arg-type]
            cluster_wire=Wire.from_dict(data.get("cluster_wire")),  # type: ignore[arg-type]
            lynx_preset=str(data["lynx_preset"]) if data.get("lynx_preset") else None,
            total_cab_length=Length.from_dict(data.get("total_cab_length"), identifiers),  # type: ignore[arg-type]
            special_row=float(data.get("special_row", 0.0)),
            associated_box=str(data.get("associated_box", "")),
            total_horizontal_cab_length=Length.from_dict(data.get("total_horizontal_cab_length"), identifiers),
            total_vertical_cab_length=Length.from_dict(data.get("total_vertical_cab_length"), identifiers),
            rows_crossed=float(data["rows_crossed"]) if data.get("rows_crossed") is not None else None,
            drawing_page=int(data["drawing_page"]) if data.get("drawing_page") is not None else None,
            rows=[
                Row.from_dict(item, identifiers)  # type: ignore[arg-type]
                for item in data.get("rows", [])
            ],
        )

    @staticmethod
    def sequence_name(previous_name: str | None) -> str:
        if not previous_name:
            return "Node1"
        match = re.search(r"(\d+)$", previous_name)
        if not match:
            return "Node1"
        num_str = match.group(1)
        prefix = previous_name[: match.start()]
        new_num = int(num_str) + 1
        new_num_str = str(new_num).zfill(len(num_str))
        return prefix + new_num_str

    @classmethod
    def new(cls, previous_name: str | None = None) -> "Node":
        return cls(name=cls.sequence_name(previous_name))

    def clone(self) -> "Node":
        return copy.deepcopy(self)

    def swap(self, index1: int, index2: int) -> None:
        self.rows[index1], self.rows[index2] = self.rows[index2], self.rows[index1]
