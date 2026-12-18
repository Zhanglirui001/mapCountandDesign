"""In-process dispatcher for Count commands used by the GUI and tests.

The GUI deliberately does not execute Count commands through WorkspaceGateway:
CountTabViewModel owns the versionable decorator and the selection/refresh
choreography.  This bus keeps the command objects as the only mutation entry
point while the gateway exposes the same commands to future adapters.
"""

from __future__ import annotations

from typing import Any

from ...models import Project

from .commands import (
    AddRackingEntry,
    CreateChild,
    CreateLynxPreset,
    DeleteItem,
    MoveItems,
    PasteItem,
    RemoveRackingEntry,
    RenumberItems,
    SetLynxPreset,
    SortItems,
    UpdateItemField,
    UpdateProjectField,
)
from .editor import CountEditResult, CountEditor


class CountCommandBus:
    """Execute a Count Command against the currently bound project."""

    def __init__(self, editor: CountEditor | None = None) -> None:
        self._editor = editor or CountEditor()
        self._project: Project | None = None

    @property
    def project(self) -> Project | None:
        return self._project

    def bind(self, project: Project | None) -> None:
        self._project = project

    def execute(self, command: Any) -> CountEditResult:
        project = self._project
        editor = self._editor

        if isinstance(command, UpdateProjectField):
            if project is None:
                return CountEditResult()
            return editor.update_project_field(
                project, command.field_name, command.value
            )
        if isinstance(command, UpdateItemField):
            if command.item is None:
                return CountEditResult()
            if command.item_type == "inv":
                return editor.update_inv_field(
                    command.item,
                    command.field_name,
                    command.value,
                    project=project,
                )
            if command.item_type == "node":
                return editor.update_node_field(
                    command.item,
                    command.field_name,
                    command.value,
                    project=project,
                )
            if command.item_type == "row":
                if project is None:
                    return CountEditResult()
                return editor.update_row_field(
                    project, command.item, command.field_name, command.value
                )
            return CountEditResult()
        if isinstance(command, SetLynxPreset):
            if project is None or command.target is None:
                return CountEditResult()
            return editor.set_lynx_preset(project, command.target, command.value)
        if isinstance(command, CreateLynxPreset):
            if project is None:
                return CountEditResult()
            return editor.create_lynx_preset(project, command.target)
        if isinstance(command, AddRackingEntry):
            return editor.add_racking_entry(command.row)
        if isinstance(command, RemoveRackingEntry):
            return editor.remove_racking_entry(command.row, command.index)
        if isinstance(command, CreateChild):
            if project is None or command.item is None:
                return CountEditResult()
            return editor.create_child(
                project, command.item_type, command.item
            )
        if isinstance(command, PasteItem):
            if project is None or command.item is None or command.clipboard is None:
                return CountEditResult()
            return editor.paste_item(
                project, command.item_type, command.item, command.clipboard
            )
        if isinstance(command, DeleteItem):
            if project is None or command.item is None:
                return CountEditResult()
            return editor.delete_item(project, command.item_type, command.item)
        if isinstance(command, MoveItems):
            return editor.move_items(
                command.collection,
                command.selected,
                command.target,
                after=command.after,
            )
        if isinstance(command, SortItems):
            if project is None:
                return CountEditResult()
            return editor.sort_items(
                command.collection,
                command.selected,
                command.field,
                command.descending,
                project,
                command.voltage_report,
            )
        if isinstance(command, RenumberItems):
            return editor.renumber_items(command.collection, command.selected)
        return CountEditResult()
