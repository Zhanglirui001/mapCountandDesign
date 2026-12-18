"""Collect explicit GUI decisions for the shared classification review gate."""

from itertools import groupby

from PySide6.QtWidgets import QMessageBox

from .....i18n import tr


def _format_page_ranges(pages):
    ranges = []
    for _, consecutive in groupby(enumerate(sorted(set(pages))), lambda item: item[1] - item[0]):
        numbers = [number for _, number in consecutive]
        ranges.append(str(numbers[0]) if len(numbers) == 1 else f"{numbers[0]}–{numbers[-1]}")
    return ", ".join(ranges)


def _choose_gap_review(parent, pages):
    box = QMessageBox(parent)
    box.setWindowTitle(tr("ai_statistics.review_classification", "Review Classification"))
    box.setText(tr("ai_statistics.review_layout_gaps",
        "Gaps in the Array Layout classification: PDF pages {pages}.")
        .format(pages=_format_page_ranges(pages)))
    box.setInformativeText(tr("ai_statistics.review_layout_gaps_help",
        "Array Layout pages are usually consecutive. We recommend reviewing the pages listed above."))
    accept = box.addButton(tr("ai_statistics.accept_layout_gaps", "Keep Classifications and Continue"),
                           QMessageBox.ButtonRole.ActionRole)
    cancel = box.addButton(tr("ai_statistics.return_and_check", "Go Back and Review"),
                           QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec()
    selected = box.clickedButton()
    return "accept" if selected is accept else None


def prepare_classification_review(parent, view_model):
    """Continue only after explicit acceptance; otherwise return to Agent1."""
    review = view_model.classification_review()
    confirmation = {"review_project_id": review["project_id"], "review_revision": review["revision"]}
    pages = review["mandatory_review_pages"]
    if not pages:
        return confirmation
    if _choose_gap_review(parent, pages) == "accept":
        return {**confirmation, "accept_layout_gaps": True}
    return None
