"""Unit tests for the Qt-free Count editor and its workspace commands.

These tests protect the Phase A contract: CountTabViewModel keeps the version
decorators and the Qt signals, while application.count owns the actual project
mutation and application.workspace records exactly one version per external
Count command.  No Qt application or widget is involved.
"""

from __future__ import annotations

from typing import Any

import pytest

from count_and_design.application.count import (
    CountEditError,
    CountEditor,
)
from count_and_design.application.count.commands import (
    CreateChild,
    RenumberItems,
    UpdateItemField,
    UpdateProjectField,
)
from count_and_design.application.project import ProjectTreeService
from count_and_design.application.project_session import ProjectSession
from count_and_design.application.workspace import (
    EventBus,
    WorkspaceGateway,
    WorkspaceSession,
)
from count_and_design.application.workspace.registry import build_registry
from count_and_design.models import (
    Inv,
    Length,
    Node,
    ProductPreset,
    Project,
    Rackings,
    Row,
)


pytestmark = pytest.mark.unit


def _project() -> Project:
    row1 = Row("Row1")
    row2 = Row("Row2")
    node1 = Node("Node1", rows=[row1])
    node2 = Node("Node2", rows=[row2])
    return Project(
        name="Project",
        invs=[Inv("INV1", nodes=[node1]), Inv("INV2", nodes=[node2])],
    )


@pytest.fixture()
def editor() -> CountEditor:
    return CountEditor()


# ---------------------------------------------------------------------------
# Property edits
# ---------------------------------------------------------------------------


def test_update_project_fields_and_optional_length(editor: CountEditor) -> None:
    """Project properties and length parsing match the view-model semantics."""

    project = Project(name="Project")
    assert editor.update_project_field(project, "name", "Renamed").changed
    assert editor.update_project_field(project, "address", "Street 1").changed
    assert editor.update_project_field(project, "client_name", "Client").changed
    assert editor.update_project_field(project, "project_type", "LYNX").changed
    assert (project.name, project.address, project.client_name) == (
        "Renamed",
        "Street 1",
        "Client",
    )
    assert project.project_type == "LYNX"

    result = editor.update_project_field(project, "racking_pitch", "10ft")
    assert result.changed
    assert project.racking_pitch is not None
    assert project.racking_pitch.length_mm == pytest.approx(3048.0)

    rejected = editor.update_project_field(project, "racking_pitch", "100mm+")
    assert not rejected.changed
    assert rejected.error_title
    assert rejected.error_message
    assert project.racking_pitch.length_mm == pytest.approx(3048.0)

    cleared = editor.update_project_field(project, "racking_pitch", "   ")
    assert cleared.changed
    assert project.racking_pitch is None

    assert editor.update_project_field(project, "lynx_preset", "LA").changed
    assert project.lynx_preset == "LA"
    assert editor.update_project_field(project, "lynx_preset", "").changed
    assert project.lynx_preset is None

    unknown = editor.update_project_field(project, "unknown", "x")
    assert not unknown.changed
    assert not unknown.error_message


def test_update_inv_and_node_fields(editor: CountEditor) -> None:
    """INV/node fields parse lengths and negative Special Row is clamped."""

    project = _project()
    inv = project.invs[0]
    node = inv.nodes[0]

    assert editor.update_inv_field(inv, "name", "INV9").changed
    assert inv.name == "INV9"

    result = editor.update_inv_field(
        inv, "racking_pitch", "1m", project=project
    )
    assert result.changed
    assert inv.racking_pitch is not None
    assert inv.racking_pitch.length_mm == pytest.approx(1000.0)

    assert editor.update_node_field(
        node, "racking_pitch", "2m", project=project
    ).changed
    assert node.racking_pitch.length_mm == pytest.approx(2000.0)
    assert editor.update_node_field(
        node, "total_cab_length", "3m", project=project
    ).changed
    assert node.total_cab_length.length_mm == pytest.approx(3000.0)

    node.special_row = 2.0
    clamped = editor.update_node_field(node, "special_row", "-3")
    assert clamped.changed
    assert node.special_row == 0.0
    assert "cannot be negative" in clamped.error_message

    invalid = editor.update_node_field(node, "special_row", "not-a-number")
    assert not invalid.changed
    assert node.special_row == 0.0

    assert editor.update_node_field(node, "special_row", "4.5").changed
    assert node.special_row == pytest.approx(4.5)


def test_update_row_fields_offsets_and_rackings(editor: CountEditor) -> None:
    """Row edits create rackings definitions and synchronise product presets."""

    project = _project()
    row = project.invs[0].nodes[0].rows[0]
    project.rackings_list.append(Rackings(name="RP", product_presets="A"))

    assert editor.update_row_field(project, row, "name", "RowA").changed
    assert row.name == "RowA"

    result = editor.update_row_field(
        project, row, "rackings_entry_name:0", "RP"
    )
    assert result.changed
    assert row.racking_entries[0].rackings == "RP"
    assert project.get_rackings("RP") is not None
    # ProductPreset derives IBEX/Homerun/Placeholder from branch_count, so
    # the synced preset is not necessarily typed "IBEX"; it must exist and be
    # a racking product preset rather than a LYNX preset.
    assert any(
        preset.name == "A" and preset.product_type != "LYNX"
        for preset in project.product_presets
    )

    result = editor.update_row_field(
        project, row, "rackings_entry_name:0", "NewRacking"
    )
    assert project.get_rackings("NewRacking") is not None

    result = editor.update_row_field(
        project, row, "rackings_entry_offset:0", "1m"
    )
    assert result.changed
    assert row.racking_entries[0].offset.length_mm == pytest.approx(1000.0)

    rejected = editor.update_row_field(
        project, row, "rackings_entry_offset:0", "100mm+"
    )
    assert rejected.changed
    assert rejected.error_message
    assert row.racking_entries[0].offset.length_mm == pytest.approx(0.0)

    # Out-of-range indices and unknown fields never mutate the row.
    assert not editor.update_row_field(
        project, row, "rackings_entry_name:9", "Ignored"
    ).changed
    assert not editor.update_row_field(project, row, "unknown", "x").changed


# ---------------------------------------------------------------------------
# LYNX presets and racking entries
# ---------------------------------------------------------------------------


def test_create_and_set_lynx_presets(editor: CountEditor) -> None:
    """Creating a preset registers a real LYNX preset and selects it."""

    project = Project(name="Project")
    inv = Inv("INV1")
    node = Node("Node1")
    inv.nodes.append(node)
    project.invs.append(inv)

    project_result = editor.create_lynx_preset(project)
    created = project_result.created
    assert isinstance(created, ProductPreset)
    assert created.product_type == "LYNX"
    assert project.lynx_preset == created.name

    inv_result = editor.create_lynx_preset(project, inv)
    assert inv_result.created is not None
    assert inv_result.created.product_type == "LYNX"
    assert inv.lynx_preset == inv_result.created.name
    assert inv.lynx_preset != project.lynx_preset

    assert editor.set_lynx_preset(project, node, inv.lynx_preset).changed
    assert node.lynx_preset == inv.lynx_preset

    assert editor.set_lynx_preset(project, node, "").changed
    assert node.lynx_preset is None

    assert not editor.set_lynx_preset(project, "not-a-target", "LA").changed


def test_add_and_remove_racking_entries_keep_one(editor: CountEditor) -> None:
    """A row can gain entries, but the last entry cannot be removed."""

    row = Row("Row1")
    assert len(row.racking_entries) == 1

    added = editor.add_racking_entry(row)
    assert added.changed
    assert added.created is row.racking_entries[-1]
    assert len(row.racking_entries) == 2

    assert editor.remove_racking_entry(row, 1).changed
    assert len(row.racking_entries) == 1

    assert not editor.remove_racking_entry(row, 0).changed
    assert len(row.racking_entries) == 1
    assert not editor.remove_racking_entry(row, 5).changed


# ---------------------------------------------------------------------------
# Structure edits
# ---------------------------------------------------------------------------


def test_create_paste_delete_and_fallback(editor: CountEditor) -> None:
    """Create, paste and delete return the object the tree should select."""

    project = _project()
    tree = ProjectTreeService()

    created = editor.create_child(project, "project", project)
    assert created.changed
    assert created.created is project.invs[-1]
    assert created.created.name == "INV3"

    node = editor.create_child(project, "inv", created.created)
    assert node.created is created.created.nodes[-1]
    assert node.created.name == "Node1"

    row = editor.create_child(project, "node", node.created)
    assert row.created is node.created.rows[-1]
    assert row.created.name == "Row1"

    clipboard = tree.copy_item("inv", project.invs[0])
    pasted = editor.paste_item(project, "project", project, clipboard)
    assert pasted.changed
    assert pasted.created is project.invs[-1]
    assert pasted.created.name == "INV4"

    deleted = editor.delete_item(project, "inv", pasted.created)
    assert deleted.changed
    assert pasted.created not in project.invs
    assert deleted.fallback is project.invs[-1]

    assert not editor.create_child(project, "unknown", project).changed
    assert not editor.paste_item(project, "project", project, None).changed
    assert not editor.delete_item(project, "unknown", project).changed


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_move_items_before_and_after(editor: CountEditor) -> None:
    """Moving selected siblings preserves their block order."""

    project = Project(
        name="Project", invs=[Inv("INV1"), Inv("INV2"), Inv("INV3")]
    )
    first, second, third = project.invs

    assert editor.move_items(project.invs, (third,), first, False).changed
    assert [inv.name for inv in project.invs] == ["INV3", "INV1", "INV2"]

    assert editor.move_items(project.invs, (third,), second, True).changed
    assert [inv.name for inv in project.invs] == ["INV1", "INV2", "INV3"]

    assert editor.move_items(project.invs, (first,), None, False).changed
    assert [inv.name for inv in project.invs] == ["INV2", "INV3", "INV1"]

    assert not editor.move_items(project.invs, (first,), first, False).changed
    assert [inv.name for inv in project.invs] == ["INV2", "INV3", "INV1"]


def test_sort_items_by_name_pitch_length_and_voltage(editor: CountEditor) -> None:
    """All Count sort fields use the view-model keys and missing-last rule."""

    project = Project(
        name="Project",
        invs=[Inv("INV10"), Inv("INV2"), Inv("INV1")],
    )
    assert editor.sort_items(
        project.invs, tuple(project.invs), "name", False, project, None
    ).changed
    assert [inv.name for inv in project.invs] == ["INV1", "INV2", "INV10"]

    pitched = Project(
        name="Project",
        invs=[Inv("INV1", racking_pitch=None), Inv("INV2"), Inv("INV3")],
    )
    pitched.invs[0].racking_pitch = None
    pitched.invs[1].racking_pitch = Length("10ft")
    pitched.invs[2].racking_pitch = Length("5ft")
    assert editor.sort_items(
        pitched.invs, tuple(pitched.invs), "racking_pitch", False, pitched, None
    ).changed
    assert [inv.name for inv in pitched.invs] == ["INV3", "INV2", "INV1"]

    assert editor.sort_items(
        pitched.invs, tuple(pitched.invs), "racking_pitch", True, pitched, None
    ).changed
    assert [inv.name for inv in pitched.invs] == ["INV2", "INV3", "INV1"]

    lengths = Project(
        name="Project",
        invs=[
            Inv("INV1", nodes=[Node("N1", total_cab_length=Length("5m"))]),
            Inv("INV2", nodes=[Node("N2", total_cab_length=Length("2m"))]),
        ],
    )
    assert editor.sort_items(
        lengths.invs, tuple(lengths.invs), "cluster_total_length", False,
        lengths, None,
    ).changed
    assert [inv.name for inv in lengths.invs] == ["INV2", "INV1"]

    report = _FakeVoltageReport({id(lengths.invs[0]): 1.5, id(lengths.invs[1]): 0.5})
    assert editor.sort_items(
        lengths.invs, tuple(lengths.invs), "voltage_drop_percent", False,
        lengths, report,
    ).changed
    assert [inv.name for inv in lengths.invs] == ["INV1", "INV2"]

    before = [inv.name for inv in lengths.invs]
    assert not editor.sort_items(
        lengths.invs, tuple(lengths.invs), "voltage_drop_percent", False,
        lengths, None,
    ).changed
    assert [inv.name for inv in lengths.invs] == before


def test_renumber_items_generates_names_and_preserves_error_keys(
    editor: CountEditor,
) -> None:
    """Renumbering mirrors the VM start/width/conflict rules and error keys."""

    rows = [Row("A3"), Row("A9")]
    result = editor.renumber_items(rows, tuple(rows))
    assert result.changed
    assert result.names == ("A3", "A4")
    assert [row.name for row in rows] == ["A3", "A4"]

    padded = [Row("N001"), Row("N009")]
    result = editor.renumber_items(padded, tuple(padded))
    assert result.names == ("N001", "N002")

    already = [Row("INV1"), Row("INV2")]
    result = editor.renumber_items(already, tuple(already))
    assert not result.changed
    assert result.names == ("INV1", "INV2")

    assert not editor.renumber_items(already, (already[0],)).changed

    with pytest.raises(CountEditError) as suffix_error:
        editor.renumber_items([Row("Alpha"), Row("Beta")], (Row("Alpha"), Row("Beta")))
    assert suffix_error.value.message_key == "ordering.renumber_requires_suffix"
    assert suffix_error.value.title_key == "ordering.renumber_failed_title"
    assert suffix_error.value.title
    assert suffix_error.value.message

    first, second, other = Row("A1"), Row("A2"), Row("A5")
    collection = [first, second, other]
    with pytest.raises(CountEditError) as conflict_error:
        editor.renumber_items(collection, (first, other))
    assert conflict_error.value.message_key == "ordering.renumber_name_conflict"
    assert [row.name for row in collection] == ["A1", "A2", "A5"]


# ---------------------------------------------------------------------------
# Workspace command path
# ---------------------------------------------------------------------------


class _FakeRecognition:
    is_running = False
    recognition_queued = False
    queue_position = 0
    active_job_id = None

    def __init__(self) -> None:
        self.on_change: Any = None


class _FakeReview:
    revision = 0

    def __init__(self) -> None:
        self.on_change: Any = None

    def status(self) -> dict[str, Any]:
        return {}


class _FakeJobs:
    def snapshot(self) -> tuple[()]:
        return ()


def _counting_commit(session: ProjectSession) -> list[str]:
    descriptions: list[str] = []
    original = session.commit

    def commit(previous: dict[str, Any], description: str) -> None:
        descriptions.append(description)
        original(previous, description)

    session.commit = commit  # type: ignore[method-assign]
    return descriptions


def _gateway() -> tuple[ProjectSession, WorkspaceSession, WorkspaceGateway]:
    session = ProjectSession(lambda key, default: default)
    workspace = WorkspaceSession(
        workspace_id="count-test",
        project=session,
        recognition=_FakeRecognition(),
        review=_FakeReview(),
        jobs=_FakeJobs(),
        events=EventBus(),
    )
    return session, workspace, WorkspaceGateway(workspace)


def test_count_gateway_command_commits_once_and_bumps_revisions() -> None:
    """One Count command records one version and one project revision."""

    session, workspace, gateway = _gateway()
    descriptions = _counting_commit(session)
    root_version = session.version_manager.current_id
    assert session.revision == 0
    assert workspace.revision == 0

    result = gateway.execute(
        UpdateProjectField(field_name="name", value="Gateway")
    )
    assert result.ok
    assert result.value == {"changed": True}
    assert session.project.name == "Gateway"
    assert session.revision == 1
    assert workspace.revision == 1
    assert result.revision == 1
    assert session.version_manager.current_id != root_version
    assert descriptions == ["version.edit_project_properties"]

    child = gateway.execute(CreateChild(item_type="project"))
    assert child.ok
    assert session.project.invs[0].name == "INV1"
    assert session.revision == 2
    assert workspace.revision == 2
    assert descriptions == [
        "version.edit_project_properties",
        "version.add_item",
    ]

    inv = session.project.invs[0]
    item = gateway.execute(
        UpdateItemField(
            item_type="inv",
            item=inv,
            field_name="racking_pitch",
            value="1m",
        )
    )
    assert item.ok
    assert item.value == {"changed": True}
    assert inv.racking_pitch is not None
    assert inv.racking_pitch.length_mm == pytest.approx(1000.0)
    assert session.revision == 3
    assert workspace.revision == 3
    assert descriptions[-1] == "version.edit_inv_properties"

    # A rejected renumber reports a structured error and records nothing.
    session.project.invs.extend([Inv("Alpha"), Inv("Beta")])
    commits_before = len(descriptions)
    revision_before = session.revision
    rejected = gateway.execute(
        RenumberItems(
            collection=session.project.invs,
            selected=tuple(session.project.invs[-2:]),
        )
    )
    assert not rejected.ok
    assert rejected.error is not None
    assert rejected.error.code == "invalid_argument"
    assert rejected.error.details["message_key"] == (
        "ordering.renumber_requires_suffix"
    )
    assert len(descriptions) == commits_before
    assert session.revision == revision_before


def test_count_operations_are_registered_without_replacing_existing_ops() -> None:
    """The registry gains count_* commands and keeps the existing surface."""

    registry = build_registry()
    assert {
        "import_pdf",
        "start_recognition",
        "apply_corrections",
        "confirm_stage_review",
        "import_to_project",
        "get_status",
        "get_snapshot",
    } <= set(registry)
    count_ops = {name for name in registry if name.startswith("count_")}
    assert count_ops == {
        "count_update_project_field",
        "count_update_item_field",
        "count_set_lynx_preset",
        "count_create_lynx_preset",
        "count_add_racking_entry",
        "count_remove_racking_entry",
        "count_create_child",
        "count_paste_item",
        "count_delete_item",
        "count_move_items",
        "count_sort_items",
        "count_renumber_items",
    }
    assert all(registry[name].kind == "command" for name in count_ops)


class _FakeVoltageReport:
    def __init__(self, percents: dict[int, float]) -> None:
        self._percents = percents

    def for_object(self, item: object) -> Any:
        percent = self._percents.get(id(item))
        if percent is None:
            return None
        return type("Level", (), {"voltage_drop_percent": percent})()
