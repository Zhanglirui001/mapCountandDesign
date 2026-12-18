"""GUI review decisions reach the shared gate without inventing user consent."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from count_and_design.gui.views.ai_statistics.dialogs import classification_review as dialogs
from count_and_design.gui.views.ai_statistics.tab import AIStatisticsTab
from count_and_design.gui.adapters.ai_statistics import WorkspaceAIStatisticsViewModel, _CommandFailure
from count_and_design.i18n import TranslationManager

pytestmark = pytest.mark.unit


def test_typical_dc_wiring_is_available_in_gui_and_cli_review():
    from count_and_design.gui.views.ai_statistics.pages.classification import _PAGE_TYPES, _page_type_label
    from count_and_design.workspace.cli_schema import ClassificationChange

    assert "Typical DC Wiring" in _PAGE_TYPES
    assert _page_type_label("Typical DC Wiring") == "Typical DC Wiring"
    change = ClassificationChange(page_number=2, page_type="Typical DC Wiring")
    assert change.page_type == "Typical DC Wiring"


def view_model(*, gap=False, near=True):
    vm = Mock()
    vm.classification_review.return_value = {
        "mandatory_review_pages": [2] if gap else [],
        "optional_review_pages": [3] if near else [],
        "project_id": "project", "revision": 2,
        "pages": [{"page_number": 2, "page_type": "Other"}],
    }
    return vm


def test_gap_cancel_stays_on_classification(monkeypatch):
    vm = view_model(gap=True)
    monkeypatch.setattr(dialogs, "_choose_gap_review", Mock(return_value=False))
    assert dialogs.prepare_classification_review(None, vm) is None
    vm.classification_review.assert_called_once_with()


def test_clean_classification_needs_no_dialog(monkeypatch):
    choose = Mock()
    monkeypatch.setattr(dialogs, "_choose_gap_review", choose)
    assert dialogs.prepare_classification_review(None, view_model(near=False)) == {
        "review_project_id": "project", "review_revision": 2,
    }
    choose.assert_not_called()


def test_gap_page_ranges_keep_separate_runs():
    assert dialogs._format_page_ranges([24, 25, 26, 30, 32, 33]) == "24–26, 30, 32–33"


@pytest.mark.parametrize("selected,expected,locale,help_text,back_text", [
    (0, "accept", "zh_CN", "阵列布置图页码通常连续，建议到对应页码进行复核。", "返回并检查"),
    (1, None, "en_US",
     "Array Layout pages are usually consecutive. We recommend reviewing the pages listed above.",
     "Go Back and Review"),
    (None, None, "zh_CN", "阵列布置图页码通常连续，建议到对应页码进行复核。", "返回并检查"),
])
def test_gap_dialog_has_two_localized_choices_and_defaults_to_return(monkeypatch, selected, expected,
                                                                     locale, help_text, back_text):
    buttons = []
    box = Mock()
    def add(*args):
        button = object()
        buttons.append(button)
        return button
    box.addButton.side_effect = add
    box.clickedButton.side_effect = lambda: None if selected is None else buttons[selected]
    factory = Mock(return_value=box)
    factory.ButtonRole = dialogs.QMessageBox.ButtonRole
    monkeypatch.setattr(dialogs, "QMessageBox", factory)
    translations = TranslationManager.instance()
    previous_locale = translations.locale
    try:
        translations.locale = locale
        assert dialogs._choose_gap_review(None, [2]) == expected
    finally:
        translations.locale = previous_locale
    assert len(buttons) == 2
    box.setInformativeText.assert_called_once_with(help_text)
    assert box.addButton.call_args_list[-1].args == (back_text, factory.ButtonRole.RejectRole)
    box.setDefaultButton.assert_called_once_with(buttons[-1])
    box.setEscapeButton.assert_called_once_with(buttons[-1])


def test_accept_noncontiguous_pages_needs_no_preview_or_fabricated_evidence(monkeypatch):
    vm = view_model(gap=True)
    monkeypatch.setattr(dialogs, "_choose_gap_review", Mock(return_value="accept"))
    assert dialogs.prepare_classification_review(None, vm) == {
        "review_project_id": "project", "review_revision": 2, "accept_layout_gaps": True,
    }
    vm.classification_review.assert_called_once_with()




def test_adapter_forwards_explicit_user_choice_to_gate():
    execute = Mock()
    vm = SimpleNamespace(_workspace=SimpleNamespace(review=SimpleNamespace(project_id="p")),
        _current_stage=lambda: 0, _execute=execute, _refresh=Mock())
    WorkspaceAIStatisticsViewModel.confirm_current_stage(vm, threshold_review_decision="declined")
    command = execute.call_args.args[0]
    assert command.threshold_review_decision == "declined"
    assert command.evidence_ids == ()


def test_similarity_only_gui_confirmation_advances_real_workspace(tmp_path, monkeypatch):
    from support_workspace import make_workspace
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
    from count_and_design.application.ai_statistics.models import (
        PageClassification, PageClassificationResult, SourceReference,
    )
    from count_and_design.application.workspace import CommandContext

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 3, project_type="Harness or IBEX", eor="EVS")
    workflow.complete_page_classification(PageClassificationResult(pages=tuple(
        PageClassification(n, "Array Layout", source=SourceReference(
            confidence=.49, raw={"min_score": .5})) for n in range(1, 4))))
    recognition, review, workspace, gateway = make_workspace(workflow, tmp_path / "review")
    vm = SimpleNamespace(_workspace=workspace, _gateway=gateway, _context=CommandContext(), _recognition=recognition,
        _current_stage=lambda: workflow.snapshot.selected_stage.index, _refresh=Mock(),
        file_tasks=SimpleNamespace(running=False, run=lambda action: action()))
    vm._review_query = lambda query: WorkspaceAIStatisticsViewModel._review_query(vm, query)
    vm.classification_review = lambda: WorkspaceAIStatisticsViewModel.classification_review(vm)
    vm._execute = lambda command: WorkspaceAIStatisticsViewModel._execute(vm, command)
    choose = Mock()
    monkeypatch.setattr(dialogs, "_choose_gap_review", choose)
    options = dialogs.prepare_classification_review(None, vm)
    assert WorkspaceAIStatisticsViewModel.confirm_current_stage(vm, **options) == 1
    assert review.stage_reviews["0"]["threshold_review_decision"] is None
    choose.assert_not_called()
    assert review._evidence == {}
    recognition.shutdown()


def test_gate_validation_becomes_a_user_message(monkeypatch):
    vm = SimpleNamespace(_workspace=SimpleNamespace(review=SimpleNamespace(project_id="p")),
        _current_stage=lambda: 0,
        _execute=Mock(side_effect=_CommandFailure("Review required", "invalid_argument")))
    with pytest.raises(ValueError, match="Review required"):
        WorkspaceAIStatisticsViewModel.confirm_current_stage(vm)
    tab = SimpleNamespace(_confirm_reviewed_stage=Mock(side_effect=ValueError("Review required")))
    warning = Mock()
    monkeypatch.setattr("count_and_design.gui.views.ai_statistics.tab.QMessageBox.warning", warning)
    AIStatisticsTab._confirm_current_stage(tab)
    assert warning.call_args.args[-1] == "Review required"


@pytest.mark.parametrize("options", [None, {"threshold_review_decision": "declined"}])
def test_confirm_button_respects_review_choice(monkeypatch, options):
    vm = SimpleNamespace(confirm_current_stage=Mock(return_value=0), state=SimpleNamespace(run_enabled=False))
    tab = SimpleNamespace(current_stage=0, pages=range(4), _FIRST_RUN_STAGE=0,
        _INFO_RECOGNITION_STAGE=1, _ELEMENT_RECOGNITION_STAGE=2, _view_model=vm)
    monkeypatch.setattr("count_and_design.gui.views.ai_statistics.tab.prepare_classification_review",
                        Mock(return_value=options))
    AIStatisticsTab._confirm_reviewed_stage(tab)
    if options is None:
        vm.confirm_current_stage.assert_not_called()
    else:
        vm.confirm_current_stage.assert_called_once_with(**options)
