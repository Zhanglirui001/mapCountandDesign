"""Engineering parameter fields survive OCR, review and saved projects."""
from dataclasses import asdict, replace
import json
from unittest.mock import patch

import pytest
from PySide6.QtCore import Qt

from count_and_design.application.ai_statistics.info_recognition.overall_site import (
    EXTRACTION_SCOPE, NumStrDetail, OverallSiteExtraction, TrackerFieldValue,
    TrackerOcrFields, _consolidate_duplicate_overall_pages, _parse_extraction,
)
from count_and_design.application.project_history import decode, encode
from count_and_design.application.workspace.review.stage import StageReview
from count_and_design.gui.views.ai_statistics.pages.info_recognition import InfoRecognitionPage

pytestmark = pytest.mark.unit


def _field(label, value):
    return TrackerFieldValue(label, "", value, f"{label}: {value}")


def _result():
    return OverallSiteExtraction(page_number=1, tracker_ocr_fields=tuple(
        TrackerOcrFields(
            module_model=_field("PV PANEL TYPE", "BYD NLBK-36"),
            module_stc_dc_rating_w=_field("MODULE STC DC RATING (W)", power),
            string_count=_field("STRING COUNT", "100"),
            num_str=_field("Num-STR", "4-STR"),
            num_str_details=(NumStrDetail("4-STR", "25"),),
            modules_per_string=_field("PANELS / STRING", "27"),
            racking_system=_field("SUPPORT/TRACKER TYPE", "ATI"),
            row_to_row_spacing=_field("ROW PITCH (L.F.)", "20.76"),
        ) for power in ("585W", "590W", "595W")), inv_list=("INV1",), inv_count=1)


def test_variable_source_labels_and_shared_values_survive_multicolumn_parsing():
    source = _result()
    payload = json.loads(json.dumps(asdict(source)))
    payload["extraction_scope"] = EXTRACTION_SCOPE
    parsed = _parse_extraction(1, "", payload)
    assert len(parsed.tracker_ocr_fields) == 3
    for tracker in parsed.tracker_ocr_fields:
        assert tracker.modules_per_string.value == "27"
        assert tracker.racking_system.label == "SUPPORT/TRACKER TYPE"
        assert tracker.racking_system.value == "ATI"
        assert tracker.row_to_row_spacing.label == "ROW PITCH (L.F.)"
        assert tracker.row_to_row_spacing.value == "20.76"
        assert tracker.row_to_row_spacing.source == "ROW PITCH (L.F.): 20.76"
    assert [t.module_stc_dc_rating_w.value for t in parsed.tracker_ocr_fields] == ["585W", "590W", "595W"]


def test_scalar_parameter_values_and_missing_legacy_fields_are_supported():
    payload = json.loads(json.dumps(asdict(_result())))
    tracker = payload["tracker_ocr_fields"][0]
    tracker["modules_per_string"] = 6
    tracker["racking_system"] = "GAMECHANGE 1P TRACKER\n(1 PORTRAIT)"
    tracker.pop("row_to_row_spacing")
    parsed = _parse_extraction(1, "", payload).tracker_ocr_fields[0]
    assert parsed.modules_per_string.value == "6"
    assert parsed.racking_system.value == "GAMECHANGE 1P TRACKER\n(1 PORTRAIT)"
    assert parsed.row_to_row_spacing.value is None


def test_parameters_round_trip_through_review_corrections_and_history():
    source = _result()
    assert StageReview._extraction(asdict(source)) == source
    assert decode(encode(source)) == source
    legacy = encode(source.tracker_ocr_fields[0])
    for key in ("modules_per_string", "racking_system", "row_to_row_spacing"):
        legacy["fields"].pop(key)
    restored = decode(legacy)
    assert restored.modules_per_string.value is None
    assert restored.racking_system.value is None
    assert restored.row_to_row_spacing.value is None


def test_duplicate_page_selection_retains_parameters_without_losing_count_data():
    source = _result()
    legacy = replace(source, tracker_ocr_fields=tuple(
        TrackerOcrFields(t.module_model, t.module_stc_dc_rating_w, t.string_count,
                         t.num_str, t.num_str_details)
        for t in source.tracker_ocr_fields))
    enhanced = replace(source, page_number=2)
    merged, = _consolidate_duplicate_overall_pages((legacy, enhanced))
    assert merged.page_number == 2
    assert len(merged.tracker_ocr_fields) == 3
    assert merged.tracker_ocr_fields[0].row_to_row_spacing.value == "20.76"
    incomplete = replace(enhanced, tracker_ocr_fields=tuple(
        replace(t, num_str_details=()) for t in enhanced.tracker_ocr_fields))
    merged, = _consolidate_duplicate_overall_pages((legacy, incomplete))
    assert merged.page_number == 1
    assert merged.tracker_ocr_fields[0].num_str_details[0].count == "25"


@pytest.mark.parametrize("finish", ["save", "cancel"])
def test_parameter_review_preserves_units_and_does_not_sum_or_validate_as_counts(qapp, finish):
    page = InfoRecognitionPage()
    try:
        page.show_results({}, (_result(),), status="result ready")
        table = page._tracker_table
        # One count row: power, string count, 4-STR, tracker total, then parameters.
        assert table.item(3, 4).text() == "75"
        assert table.item(4, 1).text() == "27"
        assert table.item(5, 2).text() == "ATI"
        assert table.item(6, 0).text() == "ROW PITCH (L.F.)"
        assert table.item(6, 3).text() == "20.76"
        assert [table.item(row, 4).text() for row in (4, 5, 6)] == ["/", "/", "/"]
        page._begin_tracker_edit()
        assert table.item(6, 1).flags() & Qt.ItemFlag.ItemIsEditable
        assert not table.item(3, 1).flags() & Qt.ItemFlag.ItemIsEditable
        with patch("count_and_design.gui.views.ai_statistics.pages.info_recognition.QMessageBox.critical") as error:
            table.item(4, 1).setText("6")
            table.item(5, 1).setText("GAMECHANGE 1P TRACKER (1 PORTRAIT)")
            table.item(6, 1).setText("17.85 ft")
            if finish == "save":
                page._save_tracker_edit()
            else:
                page._cancel_tracker_edit()
            error.assert_not_called()
        result = page.edited_extractions()[0]
        first = result.tracker_ocr_fields[0]
        assert first.modules_per_string.value == ("6" if finish == "save" else "27")
        assert first.row_to_row_spacing.value == ("17.85 ft" if finish == "save" else "20.76")
        assert first.row_to_row_spacing.label == "ROW PITCH (L.F.)"
        assert result.tracker_ocr_fields[1].racking_system.value == "ATI"
        assert len(first.num_str_details) == 1
        assert first.num_str_details[0].count == "25"
        assert table.item(3, 4).text() == "75"
    finally:
        page.close()
