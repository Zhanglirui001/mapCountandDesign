from __future__ import annotations

from dataclasses import replace

import pytest
from openpyxl import load_workbook

from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementPageResult,
    ElementRecognitionResult,
    NodeStringTableRow,
)
from count_and_design.application.ai_statistics.models import (
    AutoMetric,
    InvDraft,
    NodeDraft,
    ReviewedTree,
    RowDraft,
    TrackerQuantity,
    ValidationReport,
)
from count_and_design.application.ai_statistics.validation.lynx_plus_export import (
    export_lynx_plus_statistics,
)
from count_and_design.application.ai_statistics.validation.service import (
    Agent4ValidationService,
    element_review_to_validation_payload,
)
from count_and_design.models.drawing_scale import DrawingScale

pytestmark = pytest.mark.unit


def test_lynx_plus_statistics_export_links_reviewed_inv_and_lbd_data(tmp_path) -> None:
    inv_name = "INV2'west"
    first = NodeDraft(
        "LBD-2",
        rows=(RowDraft("Row1", rackings=("3N", "2P")), RowDraft("Row2", rackings=("3N",))),
        special_row="2r",
        tracker_counts=(TrackerQuantity("3-STR", 2), TrackerQuantity("2-STR", 1)),
        total_horizontal_cab_length="3.048m",
        total_vertical_cab_length=AutoMetric(4.25),
    )
    second = NodeDraft("LBD-10", rows=(RowDraft("Row1", rackings=("3N",)),), cable_type="750 KCMIL AL")
    tree = ReviewedTree(
        project_type="LYNX",
        page_scales=(
            DrawingScale(3, 0.5, pixels_per_inch=100),
            DrawingScale(7, 0.4, pixels_per_inch=200),
        ),
        invs=(
            InvDraft(name="INV10", page=7, nodes=(second,)),
            InvDraft(name=inv_name, page=3, nodes=(second, first), rtr_distance_ft=5),
        ),
    )
    recognition = ElementRecognitionResult(
        reviewed_tree=tree,
        pages=(ElementPageResult(
            page_number=3, inv_name=inv_name, image_width=120, image_height=120,
            table_rows=(NodeStringTableRow("lbd 2", 8, "500 KCMIL"),),
        ),),
    )
    report = Agent4ValidationService().validate(
        {"tracker_totals": [
            {"tracker_type": "3-STR", "total": 105},
            {"tracker_type": "2-STR", "total": 51},
            {"tracker_type": "1-STR", "total": 55},
        ]},
        element_review_to_validation_payload(recognition),
    )
    target = tmp_path / "lynx-plus.xlsx"
    export_lynx_plus_statistics(report, target)

    workbook = load_workbook(target)
    assert workbook.sheetnames == ["总表1", "总表2", inv_name, "INV10"]
    assert workbook.calculation.fullCalcOnLoad is True
    detail = workbook[inv_name]
    assert (detail.max_row, detail.max_column, detail.freeze_panes) == (19, 3, "B3")
    assert [cell.value for cell in detail["A"]] == [
        None, None, "产品类型", "特殊Row", "串数", "线号", "横向长度", "纵向长度", "总长度",
        "带余量总长度", "横向跨Row数", None, "总串数", "Cluster总长度", "RTR距离", "比例尺",
        "横向余量乘数", "纵向余量乘数", "附加长度",
    ]
    assert detail["B1"].value == inv_name
    assert [detail[key].value for key in ("B2", "C2")] == ["LBD-2", "LBD-10"]
    assert [detail[key].value for key in ("B3", "B4", "B5", "B6")] == [
        "(3N+2P)*1+(3N)*1", "2r", 8, "500MCM",
    ]
    assert detail["B7"].value == pytest.approx(10)
    assert detail["B8"].value == 4.25
    assert detail["C6"].value == "750MCM"
    assert detail["B9"].value == '=IF(COUNT(B7:B8)=2,B7+B8,"")'
    assert detail["B10"].value == '=IF(COUNT(B7:B8,$B$17:$B$19)=5,B7*$B$17+B8*$B$18+$B$19,"")'
    assert detail["C10"].value == '=IF(COUNT(C7:C8,$B$17:$B$19)=5,C7*$B$17+C8*$B$18+$B$19,"")'
    assert detail["B11"].value == '=IF(AND(ISNUMBER(B7),ISNUMBER($B$15),$B$15>0),ROUND(B7/$B$15*2,0)/2,"")'
    assert detail["B13"].value == "=SUM(B5:C5)"
    assert detail["B14"].value == '=IF(COUNT(B9:C9)=COLUMNS(B9:C9),SUM(B9:C9),"")'
    assert (detail["B15"].value, detail["B16"].value, workbook["INV10"]["B16"].value) == (5, 50, 80)
    assert [detail[f"B{row}"].value for row in (17, 18, 19)] == [1.03, 1.03, 0]
    assert [workbook["INV10"][f"B{row}"].value for row in (17, 18, 19)] == [
        f'''=IF(ISBLANK('INV2''west'!$B${row}),"",'INV2''west'!$B${row})''' for row in (17, 18, 19)
    ]

    summary = workbook["总表1"]
    assert [cell.value for cell in summary[1]] == [
        "INV名称", "总串数", "Cluster总长度", "3-STR", "2-STR", "1-STR", "3N", "3N+2P", "RTR距离", "比例尺",
    ]
    assert [cell.value for cell in summary[2]] == [
        "='INV2''west'!B1", "='INV2''west'!B13", "='INV2''west'!B14", 2, 1, 0, 2, 1,
        '''=IF(ISBLANK('INV2''west'!B15),"",'INV2''west'!B15)''',
        '''=IF(ISBLANK('INV2''west'!B16),"",'INV2''west'!B16)''',
    ]
    assert [summary[key].value for key in ("D3", "E3", "F3", "G3", "H3")] == [0, 0, 0, 1, 0]
    lbd_summary = workbook["总表2"]
    assert [cell.value for cell in lbd_summary[1]] == ["产品类型", "特殊Row", "线号", "横向长度", "纵向长度", "总长度"]
    assert [cell.value for cell in lbd_summary[2]] == [
        f'''=IF(ISBLANK('INV2''west'!B{row}),"",'INV2''west'!B{row})''' for row in (3, 4, 6, 7, 8, 9)
    ]
    assert lbd_summary["F3"].value == '''=IF(ISBLANK('INV2''west'!C9),"",'INV2''west'!C9)'''
    assert lbd_summary["F4"].value == '''=IF(ISBLANK('INV10'!B9),"",'INV10'!B9)'''


def test_export_supports_large_and_empty_invs_with_duplicate_names(tmp_path) -> None:
    node = NodeDraft("LBD-1", product_type="legacy type", total_horizontal_cab_length="0ft")
    inv = InvDraft("INV1", nodes=tuple(replace(node, name=f"LBD-{i}") for i in range(40, 0, -1)))
    report = ValidationReport(reviewed_tree=ReviewedTree(invs=(inv, InvDraft("INV1"))))
    target = tmp_path / "large-inv.xlsx"
    export_lynx_plus_statistics(report, target)

    workbook = load_workbook(target)
    assert workbook.sheetnames == ["总表1", "总表2", "INV1", "INV1 (2)"]
    assert workbook["INV1"].max_column == 41
    assert workbook["INV1"]["AO2"].value == "LBD-40"
    assert workbook["INV1"]["B3"].value == "legacy type"
    assert workbook["INV1"]["B7"].value == 0
    assert workbook["INV1"]["B13"].value == "=SUM(B5:AO5)"
    assert workbook["INV1 (2)"]["B13"].value == "=0"
    assert workbook["总表1"]["A3"].value == "='INV1 (2)'!B1"
    assert workbook["总表2"].max_row == 41


def test_export_centers_data_and_fits_long_text_in_both_views(tmp_path) -> None:
    inv_name = "INV长名称用于检验表头尺寸及两张表中的公式引用"
    product_type = "+".join(f"({count}N+2P)*1" for count in range(1, 24))
    cable_type = "500MCM"
    node = NodeDraft(
        "INV1101-LBD-01",
        product_type=product_type,
        special_row="复核后的特殊标记" * 5,
        cable_type=cable_type,
        total_horizontal_cab_length=AutoMetric(208.37),
        total_vertical_cab_length=AutoMetric(301.99),
    )
    inv = InvDraft(inv_name, nodes=(node,), rtr_distance_ft=18.82)
    report = ValidationReport(reviewed_tree=ReviewedTree(invs=(inv,)))
    target = tmp_path / "formatted-export.xlsx"
    export_lynx_plus_statistics(report, target)

    workbook = load_workbook(target)
    inv_summary, lbd_summary, detail = workbook.worksheets
    assert detail["B1"].fill.fgColor.rgb == "FFFFC000"
    assert detail["B2"].fill.fgColor.rgb == "FF00B050"
    assert detail["B13"].fill.fgColor.rgb == "FF92D050"
    assert inv_summary["A1"].fill.fgColor.rgb == "FFFFC000"
    assert lbd_summary["A1"].fill.fgColor.rgb == "FF00B050"
    assert lbd_summary["F1"].fill.fgColor.rgb == "FF92D050"
    for sheet, addresses in (
        (detail, ("B1", "B2", "B3", "B6", "B7", "B9", "B10", "B13", "B15", "B17", "B19")),
        (inv_summary, ("A1", "A2", "B2", "C2")),
        (lbd_summary, ("A1", "A2", "B2", "C2", "D2", "F2")),
    ):
        for address in addresses:
            assert sheet[address].alignment.horizontal == "center"
            assert sheet[address].alignment.vertical == "center"
    assert detail["A3"].alignment.horizontal == "left"
    assert detail["B3"].value == product_type
    assert detail["B6"].value == cable_type
    assert detail["B3"].alignment.wrap_text is True
    assert detail["B9"].alignment.shrink_to_fit is True
    assert detail.row_dimensions[3].height > detail.row_dimensions[2].height
    assert detail.row_dimensions[4].height > detail.row_dimensions[2].height
    assert inv_summary.column_dimensions["A"].width > inv_summary.column_dimensions["B"].width
    assert lbd_summary["C2"].alignment.wrap_text is True
    assert lbd_summary.row_dimensions[2].height > lbd_summary.row_dimensions[1].height
