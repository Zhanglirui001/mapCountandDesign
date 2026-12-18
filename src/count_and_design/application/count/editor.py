"""Project edits behind the Count tab, expressed without Qt.

CountTabViewModel used to own both the mutation of the project and its
presentation side-effects.  CountEditor keeps the mutation half: every method
updates a Project in place and returns what happened.  It does not emit Qt
signals, does not talk to a workspace gateway and never commits a version by
itself.

Version bookkeeping stays with the caller:

* CountTabViewModel keeps its @versionable decorators, so the GUI path records
  one version exactly as before.
* A workspace command handler wraps one editor call and calls
  ProjectSession.commit(pre, description) exactly once.

Length parsing, rename/renumber error text, natural ordering keys and the
voltage/cluster sort keys intentionally mirror the view model implementation so
moving an edit onto this class does not change user-visible behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any

from ...i18n import tr
from ...models import Inv, Length, Node, Project, RackingEntry, Row
from ...models.length import LengthError
from ..catalog import ProductPresetService, RackingsService
from ..ordering import (
    move_selected_items,
    optional_natural_text_key,
    sort_selected_slots,
)
from ..project import ProjectTreeService


_RENUMBER_SUFFIX_RE = re.compile(r"(.*?)(\d+)")

_RENUMBER_TITLE_KEY = "ordering.renumber_failed_title"
_RENUMBER_TITLE_DEFAULT = "Renumber Failed"
_RENUMBER_SUFFIX_KEY = "ordering.renumber_requires_suffix"
_RENUMBER_SUFFIX_DEFAULT = "Every selected name must end with a number."
_RENUMBER_CONFLICT_KEY = "ordering.renumber_name_conflict"
_RENUMBER_CONFLICT_DEFAULT = "Renumbering would create a duplicate sibling name."

_SPECIAL_ROW_TITLE_KEY = "special_row.negative_title"
_SPECIAL_ROW_TITLE_DEFAULT = "Invalid Special Row"
_SPECIAL_ROW_MESSAGE_KEY = "special_row.negative_message"
_SPECIAL_ROW_MESSAGE_DEFAULT = (
    "Special Row cannot be negative and has been set to 0."
)


def _translated(key: str, default: str, **params: object) -> str:
    """Return a translation, formatting named parameters when supplied."""

    text = tr(key, default)
    return text.format(**params) if params else text


def _length_error_messages(exc: LengthError) -> tuple[str, str]:
    """Map a length failure onto the same title/message pair the VM emits."""

    title = tr(
        f"length.error.{exc.code}_title",
        tr("length_identifiers_tab.dimension_error_title", "Error"),
    )
    message = tr(f"length.error.{exc.code}", str(exc)).format(**exc.params)
    return title, message


class CountEditError(Exception):
    """A Count edit the caller should report through error_occurred.

    The GUI adapter emits title/message; title_key/message_key keep the
    original i18n keys available for callers that translate later.
    """

    def __init__(
        self,
        title: str,
        message: str,
        *,
        title_key: str = "",
        message_key: str = "",
    ) -> None:
        super().__init__(message)
        self.title = title
        self.message = message
        self.title_key = title_key
        self.message_key = message_key


@dataclass(frozen=True, kw_only=True)
class CountEditResult:
    """Outcome of one project mutation.

    error_title/error_message carry a non-fatal problem the user must still be
    told about (a rejected length expression or a negative Special Row that was
    clamped to zero).  The mutation itself may still have changed the project,
    so changed and the error fields are independent.
    """

    changed: bool = False
    created: object | None = None
    fallback: object | None = None
    names: tuple[str, ...] = ()
    error_title: str = ""
    error_message: str = ""

    @property
    def has_error(self) -> bool:
        return bool(self.error_message)


class CountEditor:
    """Qt-free editor for the Count tab project hierarchy."""

    def __init__(
        self,
        tree_service: ProjectTreeService | None = None,
        rackings_service: RackingsService | None = None,
        product_preset_service: ProductPresetService | None = None,
    ) -> None:
        self._tree_service = tree_service or ProjectTreeService()
        self._rackings_service = rackings_service or RackingsService()
        self._product_preset_service = (
            product_preset_service or ProductPresetService()
        )

    # ------------------------------------------------------------------
    # Property edits
    # ------------------------------------------------------------------

    def update_project_field(
        self,
        project: Project,
        field_name: str,
        value: str,
    ) -> CountEditResult:
        """Set one project property (same fields as the view model)."""

        if field_name == "name":
            return self._assign(project, "name", value)
        if field_name == "address":
            return self._assign(project, "address", value)
        if field_name == "client_name":
            return self._assign(project, "client_name", value)
        if field_name == "project_type":
            return self._assign(project, "project_type", value)
        if field_name == "racking_pitch":
            return self._set_optional_length(project, project, "racking_pitch", value)
        if field_name == "lynx_preset":
            return self._assign(project, "lynx_preset", value if value else None)
        return CountEditResult()

    def update_inv_field(
        self,
        inv: Inv,
        field_name: str,
        value: str,
        *,
        project: Project | None = None,
    ) -> CountEditResult:
        """Set one inverter property.

        Pass project to resolve length identifiers exactly like the view model
        does; without it plain unit expressions still parse but identifier
        references cannot be resolved.
        """

        if field_name == "name":
            return self._assign(inv, "name", value)
        if field_name == "racking_pitch":
            return self._set_optional_length(project, inv, "racking_pitch", value)
        return CountEditResult()

    def update_node_field(
        self,
        node: Node,
        field_name: str,
        value: str,
        *,
        project: Project | None = None,
    ) -> CountEditResult:
        """Set one node property, including the clamped Special Row."""

        if field_name == "name":
            return self._assign(node, "name", value)
        if field_name == "racking_pitch":
            return self._set_optional_length(project, node, "racking_pitch", value)
        if field_name == "total_cab_length":
            return self._set_optional_length(project, node, "total_cab_length", value)
        if field_name == "special_row":
            try:
                special_row = float(value)
            except (TypeError, ValueError):
                return CountEditResult()
            if special_row < 0:
                changed = node.special_row != 0.0
                node.special_row = 0.0
                return CountEditResult(
                    changed=changed,
                    error_title=_translated(
                        _SPECIAL_ROW_TITLE_KEY, _SPECIAL_ROW_TITLE_DEFAULT
                    ),
                    error_message=_translated(
                        _SPECIAL_ROW_MESSAGE_KEY, _SPECIAL_ROW_MESSAGE_DEFAULT
                    ),
                )
            return self._assign(node, "special_row", special_row)
        return CountEditResult()

    def update_row_field(
        self,
        project: Project,
        row: Row,
        field_name: str,
        value: str,
    ) -> CountEditResult:
        """Set a row name, racking entry name or racking entry offset.

        Like the view model, this always re-synchronises product presets from
        the rackings definitions, because a new racking name may introduce a
        product preset.
        """

        presets_before = self._preset_names(project)
        result = CountEditResult()
        if field_name == "name":
            result = self._assign(row, "name", value)
        elif field_name.startswith("rackings_entry_name:"):
            index = int(field_name.split(":", 1)[1])
            if 0 <= index < len(row.racking_entries):
                entry = row.racking_entries[index]
                changed = entry.rackings != value
                entry.rackings = value
                self._rackings_service.ensure_rackings_exists(project, value)
                result = CountEditResult(changed=changed)
        elif field_name.startswith("rackings_entry_offset:"):
            index = int(field_name.split(":", 1)[1])
            if 0 <= index < len(row.racking_entries):
                parsed, title, message = self._parse_length(value, project)
                offset = parsed or Length(
                    "0mm", registry=project.identifier_registry
                )
                entry = row.racking_entries[index]
                changed = entry.offset != offset
                entry.offset = offset
                result = CountEditResult(
                    changed=changed,
                    error_title=title,
                    error_message=message,
                )

        self._product_preset_service.sync_product_presets_from_rackings(project)
        if self._preset_names(project) != presets_before and not result.changed:
            result = replace(result, changed=True)
        return result

    # ------------------------------------------------------------------
    # LYNX presets
    # ------------------------------------------------------------------

    def set_lynx_preset(
        self,
        project: Project,
        target: Project | Inv | Node | None,
        value: str,
    ) -> CountEditResult:
        """Select an existing LYNX preset on the project, an INV or a node."""

        target = project if target is None else target
        if not isinstance(target, (Project, Inv, Node)):
            return CountEditResult()
        return self._assign(target, "lynx_preset", value if value else None)

    def create_lynx_preset(
        self,
        project: Project,
        target: Project | Inv | Node | None = None,
    ) -> CountEditResult:
        """Create a registered LYNX preset and select it on the target."""

        target = project if target is None else target
        if not isinstance(target, (Project, Inv, Node)):
            return CountEditResult()
        preset = self._product_preset_service.create_lynx_preset(project)
        target.lynx_preset = preset.name
        return CountEditResult(changed=True, created=preset)

    # ------------------------------------------------------------------
    # Racking entries
    # ------------------------------------------------------------------

    def add_racking_entry(self, row: Row) -> CountEditResult:
        """Append an empty racking entry to a row."""

        entry = RackingEntry()
        row.racking_entries.append(entry)
        return CountEditResult(changed=True, created=entry)

    def remove_racking_entry(self, row: Row, index: int) -> CountEditResult:
        """Remove one racking entry, keeping at least one entry per row."""

        if not 0 <= index < len(row.racking_entries):
            return CountEditResult()
        if len(row.racking_entries) <= 1:
            return CountEditResult()
        del row.racking_entries[index]
        return CountEditResult(changed=True)

    # ------------------------------------------------------------------
    # Tree structure
    # ------------------------------------------------------------------

    def create_child(
        self,
        project: Project,
        item_type: str,
        item: object,
    ) -> CountEditResult:
        """Create the next hierarchy level below item."""

        if item is None:
            return CountEditResult()
        created = self._tree_service.create_child(project, item_type, item)
        return CountEditResult(changed=created is not None, created=created)

    def paste_item(
        self,
        project: Project,
        item_type: str,
        item: object,
        clipboard: object,
    ) -> CountEditResult:
        """Paste a copied hierarchy item below item."""

        if item is None or clipboard is None:
            return CountEditResult()
        created = self._tree_service.paste_item(
            project, item_type, item, clipboard
        )
        return CountEditResult(changed=created is not None, created=created)

    def delete_item(
        self,
        project: Project,
        item_type: str,
        item: object,
    ) -> CountEditResult:
        """Delete an item and return the sibling/parent to select instead."""

        if item is None:
            return CountEditResult()
        was_present = self._item_present(project, item_type, item)
        fallback = self._tree_service.delete_item(project, item_type, item)
        removed = was_present and not self._item_present(project, item_type, item)
        return CountEditResult(changed=removed, fallback=fallback)

    # ------------------------------------------------------------------
    # Ordering
    # ------------------------------------------------------------------

    def move_items(
        self,
        collection: list[Any],
        selected: tuple[Any, ...] | list[Any],
        target: Any | None,
        after: bool = False,
    ) -> CountEditResult:
        """Move the selected block before/after target (None means end)."""

        changed = move_selected_items(
            collection, tuple(selected), target, after=after
        )
        return CountEditResult(changed=changed)

    def sort_items(
        self,
        collection: list[Any],
        selected: tuple[Any, ...] | list[Any],
        field: str,
        descending: bool,
        project: Project,
        voltage_report: Any | None,
    ) -> CountEditResult:
        """Sort selected items into their existing slots.

        The supported field/level combinations match
        CountTabViewModel.sort_selected exactly; an unsupported combination
        leaves the collection untouched.
        """

        selected = tuple(selected)
        if not selected:
            return CountEditResult()
        item_type = self._item_type_for(selected, collection)

        if field == "name" and item_type in {"inv", "node", "row"}:
            key = lambda item: optional_natural_text_key(item.name)
        elif field == "racking_pitch" and item_type == "inv":
            key = lambda item: (
                (item.racking_pitch or project.racking_pitch).length_mm
                if (item.racking_pitch or project.racking_pitch) is not None
                else None
            )
        elif field == "voltage_drop_percent" and item_type == "inv":
            if voltage_report is None:
                return CountEditResult()
            key = lambda item: (
                level.voltage_drop_percent
                if (level := voltage_report.for_object(item)) is not None
                else None
            )
        elif field == "cluster_total_length" and item_type == "inv":
            key = lambda item: sum(
                node.total_cab_length.length_mm
                for node in item.nodes
                if node.total_cab_length is not None
            )
        else:
            return CountEditResult()

        changed = sort_selected_slots(
            collection, selected, key, descending=descending
        )
        return CountEditResult(changed=changed)

    def renumber_items(
        self,
        collection: list[Any],
        selected: tuple[Any, ...] | list[Any],
    ) -> CountEditResult:
        """Renumber selected siblings from the first selected item's number.

        Raises CountEditError with the original i18n keys when a name has no
        numeric suffix or renumbering would collide with an unselected sibling.
        The generated names are returned in result.names.
        """

        selected = tuple(selected)
        if len(selected) < 2:
            return CountEditResult()

        parsed: list[tuple[str, int, int]] = []
        for item in selected:
            match = _RENUMBER_SUFFIX_RE.fullmatch(item.name)
            if match is None:
                raise CountEditError(
                    _translated(_RENUMBER_TITLE_KEY, _RENUMBER_TITLE_DEFAULT),
                    _translated(_RENUMBER_SUFFIX_KEY, _RENUMBER_SUFFIX_DEFAULT),
                    title_key=_RENUMBER_TITLE_KEY,
                    message_key=_RENUMBER_SUFFIX_KEY,
                )
            digits = match.group(2)
            parsed.append((match.group(1), int(digits), len(digits)))

        start = parsed[0][1]
        number_width = parsed[0][2]
        generated = [
            f"{prefix}{str(start + index).zfill(number_width)}"
            for index, (prefix, _number, _width) in enumerate(parsed)
        ]
        selected_ids = {id(item) for item in selected}
        unselected_names = {
            item.name for item in collection if id(item) not in selected_ids
        }
        if len(set(generated)) != len(generated) or any(
            name in unselected_names for name in generated
        ):
            raise CountEditError(
                _translated(_RENUMBER_TITLE_KEY, _RENUMBER_TITLE_DEFAULT),
                _translated(_RENUMBER_CONFLICT_KEY, _RENUMBER_CONFLICT_DEFAULT),
                title_key=_RENUMBER_TITLE_KEY,
                message_key=_RENUMBER_CONFLICT_KEY,
            )

        if all(item.name == name for item, name in zip(selected, generated)):
            return CountEditResult(names=tuple(generated))
        for item, name in zip(selected, generated):
            item.name = name
        return CountEditResult(changed=True, names=tuple(generated))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _assign(target: object, field_name: str, value: object) -> CountEditResult:
        previous = getattr(target, field_name)
        setattr(target, field_name, value)
        return CountEditResult(changed=previous != value)

    def _set_optional_length(
        self,
        project: Project | None,
        target: object,
        field_name: str,
        value: str,
    ) -> CountEditResult:
        """Blank clears the field; otherwise parse and assign when valid."""

        if not value.strip():
            changed = getattr(target, field_name) is not None
            setattr(target, field_name, None)
            return CountEditResult(changed=changed)
        parsed, title, message = self._parse_length(value, project)
        if parsed is None:
            return CountEditResult(error_title=title, error_message=message)
        changed = getattr(target, field_name) != parsed
        setattr(target, field_name, parsed)
        return CountEditResult(changed=changed)

    def _parse_length(
        self,
        value: str,
        project: Project | None = None,
    ) -> tuple[Length | None, str, str]:
        """Parse a length, returning the VM-compatible error pair on failure."""

        text = value.strip()
        if not text:
            return None, "", ""
        registry = (
            project.identifier_registry if project is not None else None
        )
        try:
            return Length(text, registry=registry), "", ""
        except LengthError as exc:
            title, message = _length_error_messages(exc)
            return None, title, message

    @staticmethod
    def _preset_names(project: Project) -> tuple[str, ...]:
        return tuple(preset.name for preset in project.product_presets)

    @staticmethod
    def _item_type_for(
        selected: tuple[Any, ...],
        collection: list[Any],
    ) -> str:
        first = selected[0] if selected else next(iter(collection), None)
        if isinstance(first, Inv):
            return "inv"
        if isinstance(first, Node):
            return "node"
        if isinstance(first, Row):
            return "row"
        return ""

    @staticmethod
    def _item_present(project: Project, item_type: str, item: object) -> bool:
        if item_type == "inv":
            return any(candidate is item for candidate in project.invs)
        if item_type == "node":
            return any(
                candidate is item
                for inv in project.invs
                for candidate in inv.nodes
            )
        if item_type == "row":
            return any(
                candidate is item
                for inv in project.invs
                for node in inv.nodes
                for candidate in node.rows
            )
        return False


__all__ = ["CountEditError", "CountEditResult", "CountEditor"]
