"""EVS drawing and table abbreviations identify the same combiner boxes."""

import pytest

from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.common import (
    normalize_equipment_family,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    NodeStringTableRow,
)
from count_and_design.application.ai_statistics.element_recognition.node_label.recognizer import (
    _equipment_signature,
    _extract_equipment_name,
    _match_table_name,
    _normalize_name,
)
from count_and_design.application.ai_statistics.element_recognition.service import (
    _equipment_family,
    _infer_page_inv_name,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("token", ["CB", "CMB", "CBX"])
def test_combiner_aliases_recover_the_complete_numeric_inv(token):
    names = (f"INV1105.02-{token}01", f"INV1105.02-{token}02")
    name, _, issue = _infer_page_inv_name(names, ("INV1105-02", "INV1104-03"), 3)
    assert name == "INV 110502"
    assert issue is None
    assert _equipment_family(None, names) == "CBX"
    assert normalize_equipment_family(token) == "CBX"
    assert _extract_equipment_name(names[0]) == names[0]


@pytest.mark.parametrize(
    "label", ["INV1105.02-CB01", "INV1105.02-CMB01", "CBX-INV1105.02 01"]
)
def test_combiner_identity_keeps_the_full_inv_suffix(label):
    assert _equipment_signature(label) == ("110502", "CBX", 1)


def test_map_label_cb_matches_table_cmb_without_rewriting_table_name():
    row = NodeStringTableRow("INV1105.02-CMB01", 20)
    other = NodeStringTableRow("INV1105.03-CMB01", 18)
    rows = {_normalize_name(item.node): item for item in (row, other)}
    assert _match_table_name("INV1105.02-CB01", rows, set()) == row.node
    assert _match_table_name("INV1105.03-CB01", rows, set()) == other.node
