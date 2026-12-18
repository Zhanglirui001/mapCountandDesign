"""Typed commands for Count-tab project edits.

The Count surface is deliberately not a wire protocol yet: item, collection
and selected-sibling arguments stay as live model object references, matching
what the GUI and a future in-process adapter already hold.  They are therefore
not serialisable through a JSON envelope; exposing Count over MCP/JSON is a
later phase.

Every command is handled by CountEditor and records exactly one project version
through ProjectSession.commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..workspace.contracts import Command


@dataclass(frozen=True, kw_only=True)
class UpdateProjectField(Command):
    """Set one project property (name, address, pitch, preset, ...)."""

    field_name: str
    value: str = ""


@dataclass(frozen=True, kw_only=True)
class UpdateItemField(Command):
    """Set one property of an INV, node or row object reference."""

    item_type: str
    item: Any
    field_name: str
    value: str = ""


@dataclass(frozen=True, kw_only=True)
class SetLynxPreset(Command):
    """Select an existing LYNX preset on the project, an INV or a node."""

    target: Any = None
    value: str = ""


@dataclass(frozen=True, kw_only=True)
class CreateLynxPreset(Command):
    """Create a registered LYNX preset and select it on the target."""

    target: Any = None


@dataclass(frozen=True, kw_only=True)
class AddRackingEntry(Command):
    """Append an empty racking entry to a row."""

    row: Any


@dataclass(frozen=True, kw_only=True)
class RemoveRackingEntry(Command):
    """Remove one racking entry from a row (at least one stays)."""

    row: Any
    index: int


@dataclass(frozen=True, kw_only=True)
class CreateChild(Command):
    """Create the next hierarchy level below item."""

    item_type: str
    item: Any = None


@dataclass(frozen=True, kw_only=True)
class PasteItem(Command):
    """Paste a copied hierarchy object below item."""

    item_type: str
    item: Any = None
    clipboard: Any = None


@dataclass(frozen=True, kw_only=True)
class DeleteItem(Command):
    """Delete a hierarchy object and report the fallback selection."""

    item_type: str
    item: Any = None


@dataclass(frozen=True, kw_only=True)
class MoveItems(Command):
    """Move selected siblings as one block before/after target."""

    collection: Any
    selected: tuple[Any, ...] = ()
    target: Any = None
    after: bool = False


@dataclass(frozen=True, kw_only=True)
class SortItems(Command):
    """Sort selected siblings in place by a Count-tab sort field."""

    collection: Any
    selected: tuple[Any, ...] = ()
    field: str = ""
    descending: bool = False
    voltage_report: Any = None


@dataclass(frozen=True, kw_only=True)
class RenumberItems(Command):
    """Renumber selected siblings from the first selected number."""

    collection: Any
    selected: tuple[Any, ...] = ()


__all__ = [
    "AddRackingEntry",
    "CreateChild",
    "CreateLynxPreset",
    "DeleteItem",
    "MoveItems",
    "PasteItem",
    "RemoveRackingEntry",
    "RenumberItems",
    "SetLynxPreset",
    "SortItems",
    "UpdateItemField",
    "UpdateProjectField",
]
