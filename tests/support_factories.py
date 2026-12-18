"""Factories shared by the product-generation and voltage-drop test modules.

This is deliberately a plain module (not ``conftest.py``): the three suites that
build a single-inverter project from a preset list all used to carry their own
near-identical copy of :func:`project_with_rows`.  Importing it from here keeps
one definition while still letting each module adapt the arguments it needs.
"""

from __future__ import annotations

from count_and_design.models import (
    Inv,
    Length,
    Node,
    PVPanelInfo,
    ProductPreset,
    Project,
    Rackings,
    Row,
)

_SELF_PANEL_PRODUCT_TYPES = {"IBEX", "Homerun_Extender", "LYNX"}


def project_with_rows(
    presets: list[ProductPreset],
    rows: list[Row],
    *,
    rackings: list[Rackings] | None = None,
    project_type: str = "IBEX",
    name: str = "Voltage Test",
) -> Project:
    """Build a single-inverter project wiring ``presets`` to ``rows``.

    Presets that require a PV panel get the shared ``"Test Panel"`` so callers
    can focus on the attribute under test.  When ``rackings`` is omitted a
    single ``"R"`` rackings entry references every preset by name.
    """

    for preset in presets:
        if (
            preset.product_type in _SELF_PANEL_PRODUCT_TYPES
            and not preset.pv_panel
        ):
            preset.pv_panel = "Test Panel"
    if rackings is None:
        rackings = [Rackings("R", "".join(preset.name for preset in presets))]
    return Project(
        name=name,
        project_type=project_type,
        pv_panels=[
            PVPanelInfo(vmp=40.0, imp=10.0, module_per_string=20, name="Test Panel")
        ],
        racking_pitch=Length("0ft"),
        product_presets=presets,
        rackings_list=rackings,
        invs=[Inv("INV1", nodes=[Node("Node1", special_row=1, rows=rows)])],
    )
