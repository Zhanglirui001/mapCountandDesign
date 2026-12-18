from unittest.mock import patch

import pytest
from PySide6.QtCore import Qt

from count_and_design.application.ai_statistics import (
    NumStrDetail, OverallSiteExtraction, TrackerFieldValue, TrackerOcrFields,
)
from count_and_design.gui.views.ai_statistics.pages.info_recognition import InfoRecognitionPage


pytestmark = pytest.mark.unit
_ERROR = "count_and_design.gui.views.ai_statistics.pages.info_recognition.QMessageBox.critical"


def _source_result():
    return OverallSiteExtraction(
        page_number=14,
        tracker_ocr_fields=(TrackerOcrFields(
            module_model=TrackerFieldValue("MODULE MODEL", "", "WAAREE"),
            module_stc_dc_rating_w=TrackerFieldValue("W", "", "585W"),
            string_count=TrackerFieldValue("STRING COUNT", "", "3522.3"),
            num_str=TrackerFieldValue("Num-STR", "", "3-STR, 2-STR"),
            num_str_details=(NumStrDetail("3-STR", "856.1"), NumStrDetail("2-STR", "477")),
        ),),
    )


@pytest.mark.parametrize("finish", ["save", "cancel"])
def test_decimal_ocr_values_survive_display_edit_mode_and_save_or_cancel(qapp, finish):
    page = InfoRecognitionPage()
    try:
        with patch(_ERROR) as errors:
            page.show_results({}, (_source_result(),), status="result ready")
            table = page._tracker_table
            assert table.item(1, 1).text() == "3522.3"
            assert table.item(2, 1).text() == "856.1"
            assert table.item(1, 2).text() == "3,522.3"
            assert table.item(4, 2).text() == "1,333.1"
            page._begin_tracker_edit()
            # These writes emit itemChanged but do not edit the value.
            table.item(2, 1).setToolTip("Check against source drawing")
            table.item(2, 1).setData(Qt.ItemDataRole.UserRole + 99, "diagnostic")
            if finish == "save":
                page._save_tracker_edit()
            else:
                table.item(2, 1).setText("856")
                page._cancel_tracker_edit()
            errors.assert_not_called()
            edited = page.edited_extractions()[0].tracker_ocr_fields[0]
            assert edited.string_count.value == "3522.3"
            assert edited.num_str_details[0].count == "856.1"
    finally:
        page.close()


@pytest.mark.parametrize("invalid", ["-0.5", "1,2.3"])
def test_user_edits_still_reject_invalid_counts_and_restore_previous_text(qapp, invalid):
    page = InfoRecognitionPage()
    try:
        with patch(_ERROR) as errors:
            page.show_results({}, (_source_result(),), status="result ready")
            page._begin_tracker_edit()
            cell = page._tracker_table.item(2, 1)
            cell.setText("856.5")
            cell.setText(invalid)
            assert cell.text() == "856.5"
            errors.assert_called_once()
    finally:
        page.close()


def test_decimal_edits_preserve_source_text_and_sum_without_float_artifacts(qapp):
    page = InfoRecognitionPage()
    try:
        with patch(_ERROR) as errors:
            page.show_results({}, (_source_result(),), status="result ready")
            page._begin_tracker_edit()
            table = page._tracker_table
            table.item(1, 1).setText("1,000.250")
            table.item(2, 1).setText("0.1")
            table.item(3, 1).setText("0.2")
            page._save_tracker_edit()
            errors.assert_not_called()
            assert table.item(1, 2).text() == "1,000.25"
            assert table.item(4, 2).text() == "0.3"
            tracker = page.edited_extractions()[0].tracker_ocr_fields[0]
            assert tracker.string_count.value == "1,000.250"
            assert [detail.count for detail in tracker.num_str_details] == ["0.1", "0.2"]
    finally:
        page.close()
