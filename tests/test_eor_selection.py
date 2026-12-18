"""Upload dialog for Project Type, EOR, and the drawing PDF."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import QMimeData, QPoint, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPainter, QPdfWriter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from count_and_design.application.ai_statistics import (
    AIStatisticsWorkflow,
    DrawingContext,
    FakePageClassificationProvider,
    ValidationReport,
)
from count_and_design.gui.views.ai_statistics.dialogs.upload import (
    EorSelectionDialog,
)
from count_and_design.gui.views.ai_statistics.tab import AIStatisticsTab
from support_workspace import make_gui

pytestmark = pytest.mark.integration


def _write_pdf(path: Path) -> None:
    writer = QPdfWriter(str(path))
    painter = QPainter(writer)
    painter.drawText(100, 100, "Count and Design")
    painter.end()


def _make_tab() -> AIStatisticsTab:
    _view_model, tab, _workspace, _gateway, _review = make_gui(
        AIStatisticsWorkflow(FakePageClassificationProvider()),
        Path(tempfile.mkdtemp()),
    )
    return tab


def _drop_file(dialog: EorSelectionDialog, path: Path) -> None:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    position = QPoint(20, 20)
    actions = Qt.DropAction.CopyAction
    buttons = Qt.MouseButton.LeftButton
    modifiers = Qt.KeyboardModifier.NoModifier
    QApplication.sendEvent(
        dialog._drop_zone,
        QDragEnterEvent(position, actions, mime, buttons, modifiers),
    )
    QApplication.sendEvent(
        dialog._drop_zone,
        QDropEvent(position, actions, mime, buttons, modifiers),
    )


@pytest.mark.integration
def test_eor_dialog_requires_both_choices_and_one_pdf(qapp, tmp_path: Path) -> None:
    """弹窗是单选下拉，Project Type 和 EOR 都未选择时不能确认。

    **1. 目的 / 保护的约定**
    保护 ``EorSelectionDialog``：Project Type 只能是 Harness or IBEX 或
    LYNX Plus Cluster，EOR 只能是 Revamp 或 EVS，两者都是不可编辑的单选；
    缺任一项或没有 PDF 时点 OK 不关闭。拖入一个 PDF 后可以确认，并带回这三项。

    **2. 必要性（出错时的后果）**
    下拉若可多选或可自由输入，工作流会收到值集之外的 Project Type 或 EOR；
    缺必填项仍能确认，则会在没有选择的情况下开始上传。

    **3. 回归背景**
    非回归用例。随 Upload PDF 改为先弹出 EOR Selection 一并加入。

    **4. 与其他测试的关系**
    ``test_upload_button_stores_dialog_selection_for_agents`` 覆盖按钮到工作流
    快照的接线。本用例只保护弹窗本身的值集和必填。

    **5. 何时更新或删除**
    - 更新：值集、必填规则或拖放只接受单个 PDF 的约定变化时同步。
    - 删除：仅当上传不再使用这个弹窗时。
    """
    dialog = EorSelectionDialog()
    dialog.show()
    project_type = dialog._project_type_combo
    eor = dialog._eor_combo

    assert not project_type.isEditable()
    assert not eor.isEditable()
    assert [project_type.itemText(index) for index in range(project_type.count())] == [
        "Harness or IBEX",
        "LYNX Plus Cluster",
    ]
    assert [eor.itemText(index) for index in range(eor.count())] == [
        "Revamp",
        "EVS",
    ]

    QTest.mouseClick(dialog._ok_button, Qt.MouseButton.LeftButton)
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog.isVisible()
    assert dialog._error_label.isVisible()

    text_path = tmp_path / "notes.txt"
    text_path.write_text("not a pdf", encoding="utf-8")
    _drop_file(dialog, text_path)
    assert dialog.file_path == ""

    pdf_path = tmp_path / "drawing.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    _drop_file(dialog, pdf_path)
    assert Path(dialog.file_path) == pdf_path

    project_type.setCurrentIndex(0)
    eor.setCurrentIndex(1)
    QTest.mouseClick(dialog._ok_button, Qt.MouseButton.LeftButton)

    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.project_type == "Harness or IBEX"
    assert dialog.eor == "EVS"
    assert Path(dialog.file_path) == pdf_path
    dialog.close()


@pytest.mark.integration
def test_upload_button_stores_dialog_selection_for_agents(
    qapp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """点击 Upload PDF 后，确认的 Project Type 和 EOR 进入 Agent 共用状态。

    **1. 目的 / 保护的约定**
    保护 AI 统计页的上传按钮：它打开 EOR Selection，而不是直接选文件；用户
    取消时不加载 PDF；用户确认后，所选 Project Type、EOR 和 PDF 写入工作流
    快照，视图状态能读到同一对值。

    **2. 必要性（出错时的后果）**
    按钮若仍直接打开文件框，Project Type 和 EOR 不会被收集，Agent1–4 只能读到
    空选择；取消弹窗若仍然加载文件，用户会在没选必填项时进入识别流程。

    **3. 回归背景**
    非回归用例。随 Upload PDF 改为先收集 Project Type 和 EOR 一并加入。

    **4. 与其他测试的关系**
    ``test_eor_dialog_requires_both_choices_and_one_pdf`` 保护弹窗控件；
    ``tests/test_ai_statistics_workflow.py`` 保护选择在 Agent3 请求和 Agent4
    报告之后仍然保留。本用例保护按钮到快照的接线。

    **5. 何时更新或删除**
    - 更新：上传按钮不再打开该弹窗，或选择改存到别的对象时同步。
    - 删除：仅当 Upload PDF 不再收集这两项时。
    """
    tab = _make_tab()
    pdf_path = tmp_path / "drawing.pdf"
    _write_pdf(pdf_path)

    class _CancelledDialog:
        def __init__(self, parent=None, *, initial_path: str = "") -> None:
            self.initial_path = initial_path

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(
        "count_and_design.gui.views.ai_statistics.tab.EorSelectionDialog",
        _CancelledDialog,
    )
    tab._upload_button.click()
    assert tab._view_model.workflow.snapshot.drawing_context == DrawingContext()
    assert tab.pdf_path is None

    class _AcceptedDialog:
        def __init__(self, parent=None, *, initial_path: str = "") -> None:
            self.initial_path = initial_path

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Accepted

        project_type = "LYNX Plus Cluster"
        eor = "Revamp"
        file_path = str(pdf_path)

    monkeypatch.setattr(
        "count_and_design.gui.views.ai_statistics.tab.EorSelectionDialog",
        _AcceptedDialog,
    )
    monkeypatch.setattr(tab, "_show_upload_ready", lambda *_args: None)
    tab._upload_button.click()

    assert tab._view_model.workflow.snapshot.drawing_context == DrawingContext(
        "LYNX Plus Cluster",
        "Revamp",
    )
    assert tab._view_model.state.project_type == "LYNX Plus Cluster"
    assert tab._view_model.state.eor == "Revamp"
    assert tab.pdf_path == pdf_path
    tab.close()


@pytest.mark.integration
def test_agent4_export_button_only_for_lynx_plus_cluster(
    qapp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent4 右上角的导出按钮只在 LYNX Plus Cluster 时出现。

    **1. 目的 / 保护的约定**
    保护 AI 统计页工具栏：当前阶段是 Validation，且上传时的 Project Type 为
    LYNX Plus Cluster 时，Upload PDF 左侧显示 Export LYNX Plus Statistics。
    其他项目类型或其他阶段不显示。有校验报告时按钮可点，并打开保存对话框。

    **2. 必要性（出错时的后果）**
    Harness or IBEX 若也出现该按钮，用户会导出一套不适用于该项目类型的
    LYNX Plus 统计；有报告时按钮仍不可点，则 LYNX Plus Cluster 无法导出。

    **3. 回归背景**
    非回归用例。随 Agent4 按 Project Type 显示导出按钮一并加入。

    **4. 与其他测试的关系**
    ``test_upload_button_stores_dialog_selection_for_agents`` 保护选择写入
    快照。本用例保护 Agent4 工具栏是否根据这份选择显示导出按钮。

    **5. 何时更新或删除**
    - 更新：按钮改到别的阶段、改文案，或 LYNX Plus Cluster 以外的类型也要导出时同步。
    - 删除：仅当 Agent4 不再提供这个导出入口时。
    """
    tab = _make_tab()
    tab.show()
    button = tab._export_lynx_plus_button
    assert not button.isVisible()
    assert button.text() == "Export LYNX Plus Statistics"

    tab._view_model._state = replace(
        tab._view_model.state,
        current_stage=AIStatisticsTab._VALIDATION_STAGE,
        project_type="Harness or IBEX",
    )
    tab._update_stage_actions()
    assert not button.isVisible()

    tab._view_model._state = replace(
        tab._view_model.state,
        project_type="LYNX Plus Cluster",
    )
    tab._update_stage_actions()
    assert button.isVisible()
    assert not button.isEnabled()

    report = ValidationReport()
    tab.validation_page._report = report
    tab._view_model.workflow._snapshot = replace(
        tab._view_model.workflow.snapshot,
        validation_report=report,
    )
    tab._update_stage_actions()
    assert button.isEnabled()

    with patch(
        "count_and_design.gui.views.ai_statistics.pages.validation.QFileDialog.getSaveFileName",
        return_value=("", ""),
    ) as save_dialog:
        button.click()
    save_dialog.assert_called_once()

    tab._view_model._state = replace(tab._view_model.state, current_stage=0)
    tab._update_stage_actions()
    assert not button.isVisible()
    tab.close()
