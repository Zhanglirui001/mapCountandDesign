import json

import pytest

from count_and_design.application.ai_statistics import (
    InvOcrRow, InvStringCount, NumStrDetail, OverallSiteExtraction,
    TrackerFieldValue, TrackerOcrFields, build_agent4_input, build_agent4_json,
    build_agent4_validation_input,
)
from count_and_design.application.ai_statistics.counts import parse_count
from count_and_design.application.ai_statistics.element_recognition.agent2_adapter import Agent2ElementContract
from count_and_design.application.ai_statistics.validation.service import Agent4ValidationError, Agent4ValidationService

pytestmark = pytest.mark.unit


def _extraction():
    def field(value):
        return TrackerFieldValue("", "", value)
    return OverallSiteExtraction(
        page_number=14,
        tracker_ocr_fields=tuple(
            TrackerOcrFields(
                field("Panel"), field("585W"), field(strings), field("3-STR, 2-STR"),
                (NumStrDetail("3-STR", three), NumStrDetail("2-STR", two)),
            )
            for strings, three, two in (("1,000.1", "0.1", "2.5"), ("2.2", "0.2", "---"))
        ),
        inv_list=("INV1",),
        inv_rows=(InvOcrRow("INV1", (
            InvStringCount(1, "First", "1.1"), InvStringCount(2, "Second", "2.2"),
        )),),
    )


def test_decimal_counts_flow_through_review_json_agent3_and_agent4_without_truncation(qapp):
    extraction = _extraction()
    review = build_agent4_input((extraction,))
    assert review["string_count_total"] == 1002.3
    assert [col["tracker_count"] for col in review["module_columns"]] == [2.6, 0.2]
    assert review["tracker_totals"][0]["total"] == 0.3
    assert review["tracker_totals"][1]["module_counts"]["module_2"] == {}
    assert review["grand_total"] == 2.8
    assert json.loads(build_agent4_json((extraction,))) == review
    json.dumps(review, allow_nan=False)

    contract = Agent2ElementContract.from_overall_site((extraction,))
    assert [item.total_count for item in contract.tracker_definitions] == [0.3, 2.5]
    assert contract.tracker_definitions[0].panel_label == "Panel"
    assert contract.inv_string_counts[0].total == 3.3
    mapped = Agent2ElementContract.from_mapping({"tracker_definitions": [
        {"code": "3-string", "strings_per_tracker": 3, "total_count": 1.25},
    ]})
    assert mapped.tracker_definitions[0].total_count == 1.25

    payload = build_agent4_validation_input((extraction,))
    assert payload["tracker_totals"][0]["power_counts"] == {"585W": 0.3}
    assert payload["inv_string_counts"][0]["total"] == 3.3
    report = Agent4ValidationService().validate(payload, {"project_type": "LYNX", "invs": []})
    assert report.ocr_grand_total == 2.8
    assert report.tracker_totals[0].total == 0.3
    assert report.tracker_totals[0].fields[0].value == "0.3"
    assert report.tracker_comparisons[0].diff == -0.3
    assert not report.passed
    from count_and_design.gui.views.ai_statistics.pages.validation import ValidationPage

    page = ValidationPage()
    try:
        page.set_report(report)
        assert page._tracker_table.item(0, 2).text() == "0.3"
        assert page._tracker_table.item(0, 3).text() == "-0.3"
    finally:
        page.close()


@pytest.mark.parametrize("value", ["-1.5", "NaN", True, "---", "1,2.3"])
def test_invalid_or_missing_counts_do_not_turn_into_zero_or_truncated_values(value):
    assert parse_count(value) is None


@pytest.mark.parametrize("value", [-1.5, float("nan"), float("inf"), True])
def test_agent4_rejects_non_finite_or_negative_ocr_baselines(value):
    with pytest.raises(Agent4ValidationError):
        Agent4ValidationService().validate({"tracker_totals": [
            {"tracker_type": "3-string", "power_counts": {"585W": value}, "total": value},
        ], "grand_total": value}, {"invs": []})
