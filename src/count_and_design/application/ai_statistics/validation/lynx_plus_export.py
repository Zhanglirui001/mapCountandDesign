"""Write the Agent4 LYNX Plus detail and summary worksheets."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path
from textwrap import wrap

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter, quote_sheetname
from openpyxl.worksheet.worksheet import Worksheet

from ...ordering import natural_text_key
from ..models import InvDraft, NodeDraft, ReviewedTree, ValidationReport
from ..product_type import node_product_type, row_product_type
from .lynx_plus_measurements import cab_metric_value, format_special_row_display
from .service import (
    _calculated_string_total,
    _collect_tracker_types,
    _tracker_counter,
    format_lynx_plus_scale_text,
    lynx_plus_scale_ratio_denominator,
)


_DETAIL_HEADERS = (
    "产品类型", "特殊Row", "串数", "线号", "横向长度", "纵向长度", "总长度", "带余量总长度", "横向跨Row数",
)
_INV_TOTAL_HEADERS = ("总串数", "Cluster总长度", "RTR距离", "比例尺")
_ALLOWANCE_HEADERS = ("横向余量乘数", "纵向余量乘数", "附加长度")
_LBD_SUMMARY_ROWS = (3, 4, 6, 7, 8, 9)
_FEET_FORMAT = '0.00" ft"'
_GOLD_FILL = PatternFill("solid", fgColor="FFFFC000")
_LIGHT_GREEN_FILL = PatternFill("solid", fgColor="FF92D050")
_GREEN_FILL = PatternFill("solid", fgColor="FF00B050")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FF000000")
_TEXT_ALIGNMENT = Alignment(horizontal="center", vertical="center", wrap_text=True)
_NUMBER_ALIGNMENT = Alignment(horizontal="center", vertical="center", shrink_to_fit=True)
_LABEL_ALIGNMENT = Alignment(horizontal="left", vertical="center", wrap_text=True)


def _sheet_title(name: str, used_titles: set[str]) -> str:
    # Excel limits worksheet titles to 31 characters and compares them case-insensitively.
    base = re.sub(r"[\x00-\x1f\\/*?:\[\]]", "_", name).strip().strip("'") or "INV"
    title = base[:31].rstrip("'")
    index = 2
    while title.casefold() in used_titles:
        suffix = f" ({index})"
        title = base[:31 - len(suffix)] + suffix
        index += 1
    used_titles.add(title.casefold())
    return title


def _put_value(sheet: Worksheet, row: int, col: int, value: str | int | float | None) -> None:
    cell = sheet.cell(row, col, value)
    if isinstance(value, str):
        cell.data_type = "s"


def _header(sheet: Worksheet, row: int, col: int, value: str, fill: PatternFill) -> None:
    if value:
        _put_value(sheet, row, col, value)
    cell = sheet.cell(row, col)
    cell.font = _HEADER_FONT
    cell.fill = fill


def _width_lines(value: str) -> list[str]:
    # Excel column widths are based on digits. Allow extra space for wide glyphs.
    return [
        "".join("00" if unicodedata.east_asian_width(char) in "WF" or char in "MWmw@%&" else char
                for char in line.expandtabs())
        for line in value.split("\n")
    ]


def _format_sheet(
    sheet: Worksheet,
    *,
    linked_text: dict[str, str] | None = None,
    row_labels: bool = False,
) -> None:
    linked_text = linked_text or {}
    for col, cells in enumerate(sheet.columns, 1):
        text_rows = []
        width = 16
        for cell in cells:
            if cell.data_type == "f":
                value = linked_text.get(cell.coordinate)
            else:
                value = cell.value
            if isinstance(value, str):
                cell.alignment = _LABEL_ALIGNMENT if row_labels and col == 1 else _TEXT_ALIGNMENT
                lines = _width_lines(value)
                padding = 7 if cell.row == 1 and sheet.auto_filter.ref else 4
                width = max(width, max(map(len, lines)) + padding)
                text_rows.append((cell.row, lines, padding))
            elif cell.value is not None:
                cell.alignment = _NUMBER_ALIGNMENT
                if isinstance(value, (int, float)):
                    display = f"{value:.2f} ft" if cell.number_format == _FEET_FORMAT else str(value)
                    width = max(width, len(display) + 4)
        width = min(width, 56)
        sheet.column_dimensions[get_column_letter(col)].width = width
        for row, lines, padding in text_rows:
            line_count = sum(max(1, len(wrap(line, width - padding))) for line in lines)
            dimension = sheet.row_dimensions[row]
            dimension.height = max(dimension.height or 0, min(409, line_count * 16 + 4))


def _write_inv_sheet(
    sheet: Worksheet,
    inv: InvDraft,
    tree: ReviewedTree,
    nodes: list[NodeDraft],
    first_inv_sheet: str | None,
) -> None:
    sheet.freeze_panes = "B3"
    for col in range(2, max(1, len(nodes)) + 2):
        _header(sheet, 1, col, inv.name if col == 2 else "", _GOLD_FILL)
    for start_row, headers in ((3, _DETAIL_HEADERS), (13, _INV_TOTAL_HEADERS), (17, _ALLOWANCE_HEADERS)):
        for row, label in enumerate(headers, start_row):
            _header(sheet, row, 1, label, _LIGHT_GREEN_FILL)

    for col, node in enumerate(nodes, 2):
        letter = get_column_letter(col)
        product_type = node_product_type(node.rows) or node.product_type
        special_row = format_special_row_display(node.special_row)
        horizontal_ft, _ = cab_metric_value(node.total_horizontal_cab_length, cab_auto=False)
        vertical_ft, _ = cab_metric_value(node.total_vertical_cab_length, cab_auto=False)
        _header(sheet, 2, col, node.name, _GREEN_FILL)
        for row, value in enumerate((
            product_type or None, special_row or None,
            _calculated_string_total(_tracker_counter(node.tracker_counts)),
            node.cable_type or None, horizontal_ft, vertical_ft,
        ), 3):
            _put_value(sheet, row, col, value)
        sheet.cell(9, col, f'=IF(COUNT({letter}7:{letter}8)=2,{letter}7+{letter}8,"")')
        sheet.cell(
            10, col,
            f'=IF(COUNT({letter}7:{letter}8,$B$17:$B$19)=5,{letter}7*$B$17+{letter}8*$B$18+$B$19,"")',
        )
        sheet.cell(11, col, f'=IF(AND(ISNUMBER({letter}7),ISNUMBER($B$15),$B$15>0),ROUND({letter}7/$B$15*2,0)/2,"")')
        sheet.cell(11, col).number_format = "0.00"
        for row in (7, 8, 9, 10):
            sheet.cell(row, col).number_format = _FEET_FORMAT

    if nodes:
        last = get_column_letter(len(nodes) + 1)
        lengths = f"B9:{last}9"
        sheet["B13"] = f"=SUM(B5:{last}5)"
        sheet["B14"] = f'=IF(COUNT({lengths})=COLUMNS({lengths}),SUM({lengths}),"")'
    else:
        sheet["B13"] = "=0"
        sheet["B14"] = "=0"
    sheet["B14"].number_format = _FEET_FORMAT
    sheet["B15"] = inv.rtr_distance_ft
    sheet["B15"].number_format = _FEET_FORMAT
    page = inv.page if inv.page is not None else inv.source.page_number
    sheet["B16"] = format_lynx_plus_scale_text(lynx_plus_scale_ratio_denominator(tree, page))
    for row, initial in enumerate((1.03, 1.03, 0), 17):
        value = _link(f"{quote_sheetname(first_inv_sheet)}!$B${row}") if first_inv_sheet is not None else initial
        sheet.cell(row, 2, value)
    sheet["B19"].number_format = _FEET_FORMAT
    for row in range(13, 20):
        cell = sheet.cell(row, 2)
        cell.fill = _LIGHT_GREEN_FILL
        cell.font = _HEADER_FONT
    _format_sheet(sheet, row_labels=True)


def _link(ref: str) -> str:
    return f'=IF(ISBLANK({ref}),"",{ref})'


def export_lynx_plus_statistics(report: ValidationReport, target: Path) -> None:
    tree = report.reviewed_tree
    if tree is None:
        raise ValueError("No confirmed structure is available for export")
    if not tree.invs:
        raise ValueError("No INVs are available for export")

    invs = sorted(tree.invs, key=lambda inv: natural_text_key(inv.name))
    trackers = _collect_tracker_types(report.tracker_totals, tree)
    row_counts = [Counter(
        row_type for node in inv.nodes for row in node.rows
        if (row_type := row_product_type(row))
    ) for inv in invs]
    row_types = sorted(dict.fromkeys(key for counts in row_counts for key in counts), key=natural_text_key)

    workbook = Workbook()
    inv_summary = workbook.active
    inv_summary.title = "总表1"
    lbd_summary = workbook.create_sheet("总表2")
    used_titles = {name.casefold() for name in workbook.sheetnames}
    inv_headers = ("INV名称", *_INV_TOTAL_HEADERS[:2], *trackers, *row_types, *_INV_TOTAL_HEADERS[2:])
    lbd_headers = tuple(_DETAIL_HEADERS[row - 3] for row in _LBD_SUMMARY_ROWS)
    inv_fills = (_GOLD_FILL,) * 3 + (_GREEN_FILL,) * (len(trackers) + len(row_types)) + (_LIGHT_GREEN_FILL,) * 2
    lbd_fills = (_GREEN_FILL,) * 5 + (_LIGHT_GREEN_FILL,)
    for summary, headers, fills in ((inv_summary, inv_headers, inv_fills), (lbd_summary, lbd_headers, lbd_fills)):
        summary.freeze_panes = "B2"
        for col, (label, fill) in enumerate(zip(headers, fills), 1):
            _header(summary, 1, col, label, fill)

    inv_text = {}
    lbd_text = {}
    lbd_row = 2
    first_inv_sheet = None
    for inv_row, (inv, counts) in enumerate(zip(invs, row_counts), 2):
        detail = workbook.create_sheet(_sheet_title(inv.name, used_titles))
        nodes = sorted(inv.nodes, key=lambda node: natural_text_key(node.name))
        _write_inv_sheet(detail, inv, tree, nodes, first_inv_sheet)
        if first_inv_sheet is None:
            first_inv_sheet = detail.title
        sheet_ref = quote_sheetname(detail.title)

        tracker_counts: Counter[str] = Counter()
        for node in nodes:
            tracker_counts.update(_tracker_counter(node.tracker_counts))
        inv_values = (
            f"={sheet_ref}!B1", f"={sheet_ref}!B13", f"={sheet_ref}!B14",
            *(tracker_counts[key] for key in trackers), *(counts[key] for key in row_types),
            _link(f"{sheet_ref}!B15"), _link(f"{sheet_ref}!B16"),
        )
        for col, value in enumerate(inv_values, 1):
            inv_summary.cell(inv_row, col, value)
        for col in (3, len(inv_headers) - 1):
            inv_summary.cell(inv_row, col).number_format = _FEET_FORMAT
        inv_text[f"A{inv_row}"] = inv.name

        for col in range(2, len(nodes) + 2):
            letter = get_column_letter(col)
            for output_col, detail_row in enumerate(_LBD_SUMMARY_ROWS, 1):
                ref = f"{sheet_ref}!{letter}{detail_row}"
                lbd_summary.cell(lbd_row, output_col, _link(ref))
            for output_col in (4, 5, 6):
                lbd_summary.cell(lbd_row, output_col).number_format = _FEET_FORMAT
            for letter, detail_row in zip("ABC", (3, 4, 6)):
                lbd_text[f"{letter}{lbd_row}"] = detail.cell(detail_row, col).value or ""
            lbd_row += 1

    for summary, linked_text in ((inv_summary, inv_text), (lbd_summary, lbd_text)):
        summary.auto_filter.ref = summary.dimensions
        _format_sheet(summary, linked_text=linked_text)
    workbook.save(target)
