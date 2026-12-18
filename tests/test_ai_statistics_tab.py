import json
import tempfile
import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Iterator
from unittest.mock import Mock, patch

import pytest

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QPainter, QPdfWriter, QTextDocument, QWheelEvent
from PySide6.QtPdf import QPdfDocument
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsRectItem,
    QGraphicsSimpleTextItem,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
)

from conftest import sample_agent2_extraction, sample_agent3_reviewed_tree
from count_and_design.application.ai import BoundingBox
from count_and_design.application.ai_statistics import (
    AIStatisticsStage,
    AIStatisticsStageStatus,
    AIStatisticsWorkflow,
    Agent1Cancelled,
    Agent1ProviderError,
    Agent2Cancelled,
    DrawingPageType,
    ElementDetection,
    ElementPageResult,
    ElementRecognitionResult,
    FakePageClassificationProvider,
    InvOcrRow,
    InvStringCount,
    NodeStringTableRow,
    NumStrDetail,
    OverallSiteExtraction,
    PageClassification,
    PageClassificationResult,
    TrackerFieldValue,
    TrackerOcrFields,
    Agent3ProgressUpdate,
    placeholder_thumbnail_png,
)
from count_and_design.i18n import TranslationManager, tr
from count_and_design.application.ai_statistics.models import (
    AIStatisticsActiveTask,
    AIStatisticsProgressStep,
    InvDraft,
    LazyPageImages,
    NodeDraft,
    ReviewedTree,
    TrackerQuantity,
    ValidationInvComparison,
    ValidationNodeComparison,
    ValidationReport,
)
from count_and_design.gui.adapters import WorkspaceAIStatisticsViewModel
from count_and_design.gui.views.ai_statistics.helpers.pdf_upload import (
    PdfUploadError,
    load_pdf_document,
    validate_pdf_path,
)
from count_and_design.gui.views.ai_statistics.pages.classification import (
    PageClassificationCard,
    PageClassificationPage,
    PagePreviewDialog,
)
from count_and_design.gui.views.ai_statistics.pages.info_recognition import (
    InfoRecognitionPage,
)
from count_and_design.gui.views.ai_statistics.pages.orientation_options import (
    PANEL_ORIENTATION_OPTIONS,
    panel_orientation_text,
)
from count_and_design.gui.views.ai_statistics.pages.validation import (
    ValidationPage,
)
from count_and_design.gui.views.ai_statistics.widgets import PageImagePreview
from count_and_design.gui.views.ai_statistics_tab import AIStatisticsTab
from support_workspace import make_gui, make_workspace

pytestmark = [pytest.mark.integration, pytest.mark.slow]

# Assert the header through its translation key: the shipped English value
# ("Moudle Model") is a known typo that all three catalogues carry, so the
# literal must not be baked into the test.
_MODULE_MODEL_HEADER_KEY = "ai_statistics.info_recognition.module_model_header"


def _send_wheel(widget, delta: int) -> None:
    center = widget.rect().center()
    wheel = QWheelEvent(
        QPointF(center),
        QPointF(widget.mapToGlobal(center)),
        QPoint(),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, wheel)


def _assert_preview_gestures(canvas: PageImagePreview) -> None:
    viewport = canvas.viewport()
    center = viewport.rect().center()
    fitted_scale = canvas.transform().m11()
    _send_wheel(viewport, 120)
    assert canvas.transform().m11() == pytest.approx(fitted_scale * 1.2)

    horizontal = canvas.horizontalScrollBar()
    vertical = canvas.verticalScrollBar()
    if horizontal.maximum() > horizontal.minimum():
        bar = horizontal
        drag = QPoint(-20 if bar.value() < bar.maximum() else 20, 0)
    else:
        bar = vertical
        drag = QPoint(0, -20 if bar.value() < bar.maximum() else 20)
    initial_scroll = bar.value()
    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=center)
    assert viewport.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    QTest.mouseMove(viewport, center + drag)
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=center + drag)
    assert bar.value() != initial_scroll
    assert viewport.cursor().shape() == Qt.CursorShape.OpenHandCursor

    _send_wheel(viewport, -120)
    assert canvas.transform().m11() == pytest.approx(fitted_scale)


def _make_tab(
    provider: object | None = None,
    recognizer: object | None = None,
) -> AIStatisticsTab:
    """Build a tab over the workspace adapter with substitutable AI providers."""

    _view_model, tab, _workspace, _gateway, _review = make_gui(
        AIStatisticsWorkflow(
            provider
            if provider is not None
            else FakePageClassificationProvider(),
            recognizer,
        ),
        Path(tempfile.mkdtemp()),
    )
    return tab


def _fake_tab() -> AIStatisticsTab:
    return _make_tab()


def _wait_for_agent1(tab: AIStatisticsTab) -> None:
    for _attempt in range(200):
        QApplication.processEvents()
        if (
            not tab._view_model.state.classification_running
            and not tab._view_model.is_ai_running
        ):
            # The adapter coalesces workspace events; let the projected state
            # catch up with the completed job before the caller reads it.
            QTest.qWait(60)
            QApplication.processEvents()
            return
        QTest.qWait(5)
    raise AssertionError("Agent1 background task did not finish.")


def _wait_for_agent2(tab: AIStatisticsTab, *, status: str = "needs confirm") -> None:
    for _attempt in range(200):
        QApplication.processEvents()
        state = tab._view_model.state
        if (
            state.stage_statuses[1].fallback == status
            and not state.information_recognition_running
            and not tab._view_model.is_ai_running
            and tab._run_button.isEnabled()
        ):
            return
        QTest.qWait(5)
    raise AssertionError(
        f"Agent2 did not settle at {status!r}: "
        f"status={state.stage_statuses[1].fallback!r}, run_enabled={tab._run_button.isEnabled()}"
    )


def _double_click_row(table: QTableWidget, row: int, column: int = 0) -> None:
    item = table.item(row, column)
    assert item is not None
    position = table.visualItemRect(item).center()
    # The offscreen platform only reports the double-click after the view has
    # already registered the row click.
    QTest.mouseClick(
        table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=position,
    )
    QTest.mouseDClick(
        table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=position,
    )


def _load_pdf(tab: AIStatisticsTab, pdf_path: Path) -> None:
    """Write a real one-page PDF and upload it, skipping the file dialog."""

    _write_pdf(pdf_path)
    tab._pending_project_type = "Harness or IBEX"
    tab._pending_eor = "EVS"
    with patch.object(tab, "_show_upload_ready"):
        assert tab.load_pdf(pdf_path)


def _run_agent1(tab: AIStatisticsTab) -> None:
    """Click Run and wait until Agent1's classification finished."""

    QTest.mouseClick(tab._run_button, Qt.MouseButton.LeftButton)
    _wait_for_agent1(tab)


def drive_to(tab: AIStatisticsTab, stage: int) -> None:
    """Confirm the current stage repeatedly until ``tab`` reaches ``stage``."""

    confirm_buttons = {
        0: tab.page_classification_page.confirm_button,
        1: tab.info_recognition_page.confirm_button,
        2: tab.element_recognition_page.confirm_button,
    }
    for expected_stage in range(tab.current_stage + 1, stage + 1):
        QTest.mouseClick(
            confirm_buttons[tab.current_stage],
            Qt.MouseButton.LeftButton,
        )
        QApplication.processEvents()
        assert tab.current_stage == expected_stage


@pytest.fixture
def loaded_tab(qapp, tmp_path: Path) -> Iterator[AIStatisticsTab]:
    """A tab whose PDF was uploaded and whose Agent1 run has finished."""

    tab = _fake_tab()
    _load_pdf(tab, tmp_path / "drawing.pdf")
    _run_agent1(tab)
    yield tab
    tab.close()


@pytest.mark.integration
def test_pdf_upload_has_no_file_size_cap(tmp_path: Path) -> None:
    pdf_path = tmp_path / "large.pdf"
    with pdf_path.open("wb") as handle:
        handle.write(b"%PDF-1.4\n")
        handle.seek(524_288_000)
        handle.write(b"x")

    assert validate_pdf_path(pdf_path) is None


# A structurally valid PDF whose page tree is empty: the document loads
# without a QPdfDocument error, so only the page-count check in
# ``load_pdf_document`` can report it.
_ZERO_PAGE_PDF_BYTES = (
    b"%PDF-1.4\n"
    b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
    b"xref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n"
    b"0000000058 00000 n \n"
    b"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n110\n%%EOF\n"
)


@pytest.mark.integration
def test_pdf_with_zero_pages_is_reported_as_having_no_readable_pages(
    tmp_path: Path,
) -> None:
    """结构合法但页树为空的 PDF 必须报告为「无可读页面」，且页数为 0。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/helpers/pdf_upload.py 中
    load_pdf_document 的文档级约定：文件能被 PDF 引擎正常打开、不报格式或加密错误，
    但实际页数为 0 时，仍然返回「无可读页面」并把页数定为 0。用户上传这类残缺图纸时
    应看到同一个明确的失败提示，而不是进入一个 0 页的工作流。

    **2. 必要性（出错时的后果）**
    这份 PDF 的页树为空却能成功加载，是唯一不会触发引擎错误的畸形输入。若页数检查被
    删掉，标签页会把 0 页当作加载成功：画布显示文件名、Run 按钮可点，但 Agent1 随后
    异常结束，用户既看不到有效结果也无法判断是图纸损坏还是软件故障。

    **3. 回归背景**
    非回归用例。页数守卫自 50cb3ef「refactor: optimize framework」的上传流程存在；
    9e27218「feat: add error handling for blank and irrelevant PDFs in AI statistics
    workflow」统一了这类「无内容」图纸的提示语义。本用例是 2026-10 审计整改中按审计
    建议新增的真实零页 PDF 用例（原用例名不副实，实际被大小守卫拦下），未定位到独立
    的缺陷修复提交。

    **4. 与其他测试的关系**
    与同文件的「零字节」用例互补：那个覆盖加载前的大小守卫，本用例覆盖加载后的页数
    守卫，两者缺一不可。tests/test_ai_statistics_agent1.py 的空白 PDF 用例在识别阶段
    拒绝无内容图纸，属于下游防线；上游 tests/test_ai_statistics_workflow.py 覆盖
    工作流层对无可用页面的处理。

    **5. 何时更新或删除**
    - 更新：写 PDF 字节的手工构造若因引擎版本变化不再被接受，改为等价的真实空页树
      样本；期望的错误分类与页数不变。
    - 删除：仅当页数守卫被移动到别的模块时；那时应把「无页 PDF 不得进入工作流」这条
      约定迁移到新守卫的用例中。
    """

    pdf_path = tmp_path / "zero-pages.pdf"
    pdf_path.write_bytes(_ZERO_PAGE_PDF_BYTES)

    error, page_count = load_pdf_document(QPdfDocument(), pdf_path)

    assert error == PdfUploadError.NO_READABLE_PAGES
    assert page_count == 0


@pytest.mark.integration
def test_agent3_progress_bar_shows_completion_and_elapsed_time(qapp) -> None:
    """Agent3 进度条只展示完成比例与已用时间，步骤明细只出现在悬浮提示里。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 中 Agent3 进度展示的
    对外约定：进度条文本固定按「完成百分比 · 已用时间」组织，不再拼当前活跃步骤名；
    步骤名、活动数量、页码与状态一律由悬浮提示分列展示，与进度条文本互不重复。

    **2. 必要性（出错时的后果）**
    Agent3 并行跑渲染、表格识别、两类检测和命名等多个阶段，活跃步骤在每次进度事件
    之间反复切换。若步骤名留在进度条文本里，文本长度随「Node names」「Table
    Recognition」等名称来回变化，进度条自身的长度随之跳动，反而看不清真实进度；同一
    信息在悬浮提示中已完整给出，重复展示只有干扰。若已用时间被一起去掉，用户又无法
    区分「正在处理第 5 页」与「已经卡死」。

    **3. 回归背景**
    进度展示由 5e32b13「fix: 修复内存泄露问题」随该能力一并加入，最初把活跃步骤拼进
    进度条文本（超过两个时折叠为「+N」）。按现场反馈去掉这段步骤明细的界面调整：
    它随并行步骤来回跳动、改变进度条长度，而悬浮提示已经覆盖同样内容。本用例同时
    锁定「步骤明细不得回到进度条」与「悬浮提示仍带步骤」两条约定。

    **4. 与其他测试的关系**
    同文件的「悬浮提示即时刷新」用例覆盖提示内容的实时刷新，不覆盖文本格式；「进度事件
    不发布完整视图状态」用例覆盖发信号的轻量化，也不断言展示格式。
    tests/test_ai_statistics_workflow.py 的视图状态用例覆盖状态字段本身，不覆盖标签页
    如何把它渲染成进度文本。

    **5. 何时更新或删除**
    - 更新：文本格式或时间格式调整时同步更新期望值；若将来改回在进度条里显示步骤，
      必须同时让文本宽度保持稳定（例如定宽占位），否则不应恢复。
    - 删除：仅当 Agent3 进度改由其它组件渲染（例如统一任务中心）时；删除前应把「比例
      与耗时可读、步骤明细只在悬浮提示中」这条约定迁移到新组件用例。
    """

    tab = _fake_tab()
    tab._view_model._state = replace(
        tab._view_model.state,
        element_running=True,
        element_progress_steps=(
            AIStatisticsProgressStep("rendering", 1, 2, active=1),
            AIStatisticsProgressStep("table_recognition", 0, 2, active=1),
            AIStatisticsProgressStep("box_detection", 0, 2, active=1),
            AIStatisticsProgressStep("qwen_node_names", 0, 2),
        ),
        element_progress_current_step="box_detection",
        element_progress_page_number=2,
        element_progress_active_tasks=(
            AIStatisticsActiveTask(
                "agent3-table_0", "table_recognition", 3
            ),
            AIStatisticsActiveTask(
                "agent3-page_0", "box_detection", 2
            ),
            AIStatisticsActiveTask(
                "agent3-page_1", "tracker_detection", 5
            ),
        ),
    )

    tab.resize(900, 600)
    tab.show()
    QApplication.processEvents()
    tab._update_stage_actions()
    QApplication.processEvents()

    # Inject a fake clock instead of measuring a real monotonic delta: the
    # bar reads its elapsed time through the module-level ``monotonic``.
    fixed_now = 1_000.0
    with patch(
        "count_and_design.gui.views.ai_statistics.tab.monotonic",
        return_value=fixed_now,
    ):
        tab._agent3_started_at = fixed_now - 65
        tab._update_agent3_progress_bar()
        progress_format = tab._agent3_progress.format()
        tooltip = tab._agent3_progress.toolTip()

    assert progress_format == "Agent3 · 5% · Time 01:05"
    # The active step names belong to the tooltip; on the bar they changed the
    # text width on every progress event and made the bar itself jump.
    assert "Node" not in progress_format
    assert "Table Recognition" not in progress_format
    assert _progress_tooltip_rows(tooltip) == [
        ["Stage", "Active", "Pages", "Status"],
        ["Table Recognition", "1", "Page 3", "Processing"],
        ["Node YOLO", "1", "Page 5", "Processing"],
        ["Box YOLO", "1", "Page 2", "Processing"],
    ]
    tab.close()


def test_agent3_lynx_progress_advances_with_cab_tiles_after_common_steps(qapp, tmp_path):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow._snapshot = replace(
        workflow.snapshot,
        selected_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
        drawing_context=replace(workflow.snapshot.drawing_context, project_type="LYNX Plus Cluster"),
    )
    page_numbers = range(1, 20)
    with (
        patch.object(workflow, "require_panel_orientation"),
        patch.object(workflow, "_require_element_request_possible", return_value=tuple(page_numbers)),
    ):
        workflow.begin_element_recognition()

    view_model, tab, *_ = make_gui(workflow, tmp_path)

    def update(step, status, page=None, *, fraction=None):
        workflow.update_element_recognition_step(Agent3ProgressUpdate(step, status, page, fraction=fraction))

    def progress():
        view_model._refresh(notify_unchanged=False)
        tab._update_agent3_progress_bar()
        return tab._agent3_progress.value()

    for page in page_numbers:
        for step in ("rendering", "preparing", "table_recognition", "tracker_detection",
                     "box_detection", "qwen_node_names", "geometry", "scale_recognition", "lynx_regions"):
            update(step, "completed", page)
    assert progress() == 41  # The previous bar was already at 133/134 here.

    update("cab_detection", "running", 1)
    update("cab_detection", "running", 2)
    update("cab_detection", "progress", 1, fraction=0.5)
    update("cab_detection", "progress", 2, fraction=0.5)
    assert progress() == 43
    update("cab_detection", "progress", 2, fraction=0.0)
    assert progress() == 43
    update("cab_detection", "failed", 1)
    assert progress() == 45

    for page in range(2, 20):
        update("cab_detection", "completed", page)
    for page in page_numbers:
        update("lynx_geometry", "completed", page)
    assert progress() == 98
    update("finalizing", "completed")
    assert progress() == 99
    tab.close()


def _progress_tooltip_rows(html):
    document = QTextDocument()
    document.setHtml(html)
    table = document.rootFrame().childFrames()[0]
    return [[table.cellAt(row, column).firstCursorPosition().block().text().replace("\u00a0", " ")
             for column in range(table.columns())] for row in range(table.rows())]


@pytest.mark.integration
def test_agent3_high_concurrency_tooltip_groups_requests_and_bounds_size(qapp):
    """Hundreds of requests remain a few rows without double-counting page coordinators."""
    tab = _fake_tab()
    tasks = [AIStatisticsActiveTask(f"page:{page}", "qwen_node_names", page)
             for page in range(1, 21)]
    tasks += [AIStatisticsActiveTask(f"node:{index}", "node_ocr", index % 20 + 1,
              f"Node {index}: " + ("Waiting for provider quota" if index < 150 else "Calling provider"))
              for index in range(300)]
    tasks += [AIStatisticsActiveTask(f"cab:{page}", "cab_detection", page,
              "7/63 tiles; 4 workers × 2 CPU threads") for page in range(1, 5)]
    tasks += [AIStatisticsActiveTask(f"tile:{page}", "cab_tile", page, "Tile 1,1")
              for page in range(1, 5)]
    tasks.append(AIStatisticsActiveTask("final", "finalizing", None, "<img src='bad'>" + "x" * 5000))
    tab._view_model._state = replace(tab._view_model.state, element_running=True,
        element_progress_active_tasks=tuple(tasks))
    tab._update_agent3_progress_bar()
    tooltip = tab._agent3_progress.toolTip()
    rows = _progress_tooltip_rows(tooltip)
    assert rows[:3] == [
        ["Stage", "Active", "Pages", "Status"],
        ["CAB detection", "4", "Pages 1–4", "Tiles 28/252"],
        ["Node names", "300", "Pages 1–20", "Calling provider ×150 · Waiting for quota ×150"],
    ]
    assert len(rows) == 4
    assert rows[3][:3] == ["Finalize", "1", "Overall task"]
    assert "&lt;img" in tooltip and "<img" not in tooltip
    assert rows[3][3].endswith("…")
    assert len(tooltip) < 2500
    # Step detail lives in the tooltip only: the bar text must stay independent of
    # which activity groups happen to be active.
    assert tab._agent3_progress.format() == "Agent3 · 0% · Time 00:00"
    tab.close()


@pytest.mark.integration
def test_agent3_tooltip_compacts_disjoint_pages_and_unreported_cab_work(qapp):
    from count_and_design.gui.views.ai_statistics.helpers.progress import progress_tooltip
    tasks = [AIStatisticsActiveTask(f"cab:{page}", "cab_detection", page,
              "2/63 tiles; 4 workers × 2 CPU threads" if page == 1 else "")
              for page in (1, 3, 5, 7, 9, 11)]
    rows = _progress_tooltip_rows(progress_tooltip(tasks, {"cab_detection": "CAB"}, "cab_detection"))
    assert rows[1] == ["CAB", "6", "Pages 1, 3, 5, 7 (+2)", "2 tiles completed"]


@pytest.mark.integration
def test_agent3_progress_update_refreshes_visible_tooltip(qapp) -> None:
    """进度事件到达时，已经弹出的悬浮提示必须立刻换成最新内容。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 中 Agent3 进度提示的
    刷新约定：当指针仍停留在进度条上时，每一次进度事件都要把最新文本重新显示出来，
    而不是只更新控件属性、让用户盯着一个不再变化的旧提示。用户依赖它在不移动鼠标的
    情况下持续看到当前处理到哪一页。

    **2. 必要性（出错时的后果）**
    原生悬浮提示一旦弹出就不会自动重绘。若这条刷新被去掉，用户会看到停在某一个页面
    编号上的旧提示，据此判断 Agent3 卡住而中断一次其实仍在推进的识别，白等或白跑
    一轮；反过来，若刷新逻辑与悬浮状态判断出错，提示会在用户已经移开指针后仍被强行
    弹出，干扰其它操作。

    **3. 回归背景**
    非回归用例。证据：本用例由 4c5ebbc「fix: Agent3并发性能提升」随该刷新行为加入；
    该提交是并发性能修复，不是针对悬浮提示的缺陷修复，git 历史中亦无对应缺陷提交。

    **4. 与其他测试的关系**
    同文件的进度条格式用例只读取提示文本，不验证已弹出提示的刷新；「进度事件不发布
    完整视图状态」用例验证信号通道，完全不涉及提示。三者分别覆盖渲染格式、实时刷新和
    事件机制，互不替代。

    **5. 何时更新或删除**
    - 更新：若提示改为自绘控件或统一由新组件管理，应把断言从「已弹出提示的文本被再次
      设置」改为对新组件可观察行为的断言（例如可见文本变化）。
    - 删除：仅当 Agent3 不再使用悬浮提示时；删除前需确认「运行中信息必须实时可见」已由
      其它机制保护。
    """

    tab = _fake_tab()
    tab._view_model._state = replace(
        tab._view_model.state,
        element_running=True,
        element_progress_steps=(
            AIStatisticsProgressStep("rendering", 0, 2, active=1),
        ),
        element_progress_active_tasks=(
            AIStatisticsActiveTask("agent3-render", "rendering", 1),
        ),
    )

    shown_tooltips: list[str] = []
    with (
        patch.object(
            tab._agent3_progress,
            "underMouse",
            return_value=True,
        ),
        patch(
            "count_and_design.gui.views.ai_statistics.tab.QToolTip.showText",
            side_effect=lambda _pos, text, *args, **kwargs: shown_tooltips.append(
                text
            ),
        ),
    ):
        tab._update_agent3_progress_bar()
        assert "Page 1" in tab._agent3_progress.toolTip()
        tab._view_model._state = replace(
            tab._view_model.state,
            element_progress_active_tasks=(
                AIStatisticsActiveTask("agent3-render", "rendering", 2),
            ),
        )
        tab._view_model.element_progress_changed.emit()

    assert "Page 2" in tab._agent3_progress.toolTip()
    # The already-open native tooltip got the refreshed text, not a stale one.
    assert "Page 1" in shown_tooltips[0]
    assert shown_tooltips[-1] == tab._agent3_progress.toolTip()
    tab.close()


@pytest.mark.integration
def test_agent3_progress_events_do_not_publish_full_view_state(qapp) -> None:
    """Agent3 的频繁进度事件只能发轻量信号，不得触发整页状态重建。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/viewmodels/ai_statistics.py 中 Agent3 进度回调的
    对外约定：步骤推进与进度跳动只刷新进度相关状态并发轻量通知，不广播会驱动整页重绘
    的完整视图状态。谁依赖它：AI 统计页在 Agent3 长时间运行时依然保持流畅，预览图不会
    被反复解码重建。

    **2. 必要性（出错时的后果）**
    Agent3 每处理一页就会产生多个步骤事件。若这些事件重新走完整状态广播，标签页会按
    每次事件重建结果视图并重新解码大尺寸预览位图，表现为越跑越卡、内存持续上涨——这正是
    5e32b13 修复的内存泄漏类问题。用户侧的感受是长时间识别时界面卡顿甚至崩溃。

    **3. 回归背景**
    回归用例（无 regression 标记，但锁定已修复缺陷）。缺陷与修复见 5e32b13
    「fix: 修复内存泄露问题」（2026-08-27）：该提交为 Agent3 增加了只发轻量进度信号的
    通道，并加入本用例，确保进度事件不再触发整页状态重建。

    **4. 与其他测试的关系**
    同文件的进度条格式与提示刷新用例只消费轻量信号，不检查状态广播的有无；
    tests/test_ai_statistics_workflow.py 的视图状态用例覆盖正常状态发布路径。本用例是
    唯一断言「进度事件不得发布完整视图状态」的用例。

    **5. 何时更新或删除**
    - 更新：若未来把进度刷新合并回完整状态，但改为带差异比较的增量发布，应把断言改为
      「同一页面不重复重建预览」等等价的可观察行为，而不是直接删除。
    - 删除：仅当 Agent3 进度机制整体重写且不再有高频事件时；删除前需确认有其它用例
      保护「长任务运行期间不得反复重建重资源」。
    """

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    statuses = list(workflow.snapshot.stage_statuses)
    statuses[AIStatisticsStage.ELEMENT_RECOGNITION.index] = (
        AIStatisticsStageStatus.RUNNING
    )
    workflow._snapshot = replace(
        workflow.snapshot,
        selected_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
        active_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
        stage_statuses=tuple(statuses),
        element_progress_total=5,
        element_progress_steps=(
            AIStatisticsProgressStep("rendering", 0, 1),
        ),
    )
    _recognition, _review, workspace, gateway = make_workspace(
        workflow, Path(tempfile.mkdtemp())
    )
    view_model = WorkspaceAIStatisticsViewModel(gateway, workspace)
    state_events = []
    element_progress_events = []
    view_model.state_changed.connect(state_events.append)
    view_model.element_progress_changed.connect(
        lambda: element_progress_events.append(view_model.state)
    )

    # Progress events arrive through the workspace event bus and are drained by
    # the coalescing refresh, which must not publish an unchanged full state.
    def publish_progress() -> None:
        view_model._refresh(notify_unchanged=False)

    workflow.update_element_recognition_step(
        Agent3ProgressUpdate(
            "rendering",
            "running",
            1,
            worker_name="agent3-render",
        )
    )
    publish_progress()
    assert view_model.state.element_progress_steps[0].active == 1
    assert len(view_model.state.element_progress_active_tasks) == 1
    assert view_model.state.element_progress_active_tasks[0].page_number == 1
    workflow.update_element_recognition_step(
        Agent3ProgressUpdate(
            "rendering",
            "completed",
            1,
            worker_name="agent3-render",
        )
    )
    publish_progress()
    workflow.update_element_recognition_progress(1, 5)
    publish_progress()

    assert state_events == []
    # The lightweight signal carried one fresh snapshot per mutation: start,
    # completion of the step, then the progress tick.
    assert [
        event.element_progress_steps[0].active
        for event in element_progress_events
    ] == [1, 0, 0]
    assert [
        event.element_progress_steps[0].completed
        for event in element_progress_events
    ] == [0, 1, 1]
    assert [
        event.progress_completed for event in element_progress_events
    ] == [0, 0, 1]
    assert view_model.state.element_progress_steps[0].completed == 1
    assert view_model.state.element_progress_steps[0].active == 0
    assert view_model.state.element_progress_active_tasks == ()
    assert view_model.state.progress_completed == 1


@pytest.mark.integration
def test_agent2_preview_reuses_pixmap_widgets_and_destroys_replaced_tabs(qapp) -> None:
    """同一张预览图反复显示时复用控件；图片真正更换时旧控件必须被销毁。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/info_recognition.py 中
    预览区更新逻辑的约定：内容未变时不重建标签页，内容变化时先销毁被替换的旧页再建
    新页。用户侧体现为 Agent2 结果刷新时预览不会闪烁，且翻页看到的始终是当前图纸。

    **2. 必要性（出错时的后果）**
    Agent2 结果会随进度和确认多次刷新。若每次都重建预览控件，原生位图资源不断累积，
    长时间使用后内存膨胀（5e32b13 修复的正是这类泄漏）；若反过来在图片变化时仍复用旧
    控件，用户看到的预览与当前 Page 标签不符，会基于过期图纸判断识别是否正确。

    **3. 回归背景**
    回归用例（无 regression 标记，但锁定已修复缺陷）。缺陷与修复见 5e32b13
    「fix: 修复内存泄露问题」（2026-08-27）：修复前每次刷新都清空并重建标签页，位图
    不被释放；该提交改为按内容签名判断并显式销毁被替换的页，并加入本用例。

    **4. 与其他测试的关系**
    同文件的「Agent2 运行并展示整体结果」用例覆盖预览区的显示形态（单页不显示页签、
    缩放与拖动），不覆盖控件复用与销毁；tests/test_ai_statistics_agent3_speed.py 的
    相关用例关注性能度量而非对象生命周期。本用例是该复用/销毁约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：预览区改用新的容器或缓存策略时，应改断言为「相同内容不新增子控件、更换内容
      后旧控件不再挂载」等等价行为。
    - 删除：仅当预览不再持有原生位图（例如改为按需绘制）时；删除前需确认内存增长已有
      其它测试或指标覆盖。
    """

    tab = _fake_tab()
    page = tab.info_recognition_page
    first_png = placeholder_thumbnail_png(320)
    second_png = placeholder_thumbnail_png(240)

    result = OverallSiteExtraction(
        page_number=1,
        raw={
            "table_bboxes": [[10, 20, 60, 35]],
            "table_bbox_labels": ["tracker_table"],
        },
    )
    page.show_results({1: first_png}, (), running=True, status="running")
    first_preview = page.preview_tabs.widget(0)
    for _ in range(12):
        page.show_results({1: first_png}, (), running=True, status="running")
    page.show_results({1: first_png}, (result,), status="result ready")

    assert page.preview_tabs.count() == 1
    assert page.preview_tabs.widget(0) is first_preview
    boxes = [
        item for item in first_preview.scene().items()
        if isinstance(item, QGraphicsRectItem)
    ]
    assert len(boxes) == 1
    assert boxes[0].pos() == QPointF(10, 20)
    assert boxes[0].rect().width() == 50
    (label,) = boxes[0].childItems()
    assert isinstance(label, QGraphicsSimpleTextItem)
    assert label.text() == "tracker table"

    revised = replace(result, raw={**result.raw, "table_bboxes": [[80, 40, 140, 70]]})
    assert revised == result  # The OCR content did not change, only the geometry.
    page.show_results({1: first_png}, (revised,), running=True, status="running")
    assert page.preview_tabs.widget(0) is first_preview
    boxes = [
        item for item in first_preview.scene().items() if isinstance(item, QGraphicsRectItem)
    ]
    assert [item.pos() for item in boxes] == [QPointF(80, 40)]

    page.show_results({1: second_png}, (revised,), status="result ready")
    second_preview = page.preview_tabs.widget(0)
    assert second_preview is not first_preview
    assert first_preview.parent() is None
    assert [
        item.pos() for item in second_preview.scene().items() if isinstance(item, QGraphicsRectItem)
    ] == [QPointF(80, 40)]

    page.clear_results()
    assert page.preview_tabs.count() == 0
    assert second_preview.parent() is None
    tab.close()


@pytest.mark.integration
def test_page_classification_show_result_skips_rebuild_for_the_same_result(qapp) -> None:
    """同一份分类结果重复下发时，页面分类视图不得重建卡片。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/classification.py 中
    结果展示的约定：当收到的结果对象与当前展示的是同一个时直接返回，保持已渲染的卡片
    与用户的选择不动。谁依赖它：标签页在任何状态变化（进度、确认、切换阶段）都会重新
    下发结果，用户正在逐页核对分类时不该被打断。

    **2. 必要性（出错时的后果）**
    若去重判断失效，每次状态刷新都会销毁并重建整组卡片：用户刚在分类下拉框里选好的
    页面类型会被刷回原值，滚动位置也会跳回顶部，逐页复核上百张图纸时几乎无法完成，且
    改动可能在无提示的情况下丢失。

    **3. 回归背景**
    非回归用例。证据：结果去重分支由 cfcb617「refactor: update YOLO fallback
    confidence and enhance overall site recognition workflow」随该视图重构引入，并有
    本用例一并加入；git 历史中没有针对「重复展示重建卡片」的独立缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_agent3_workflow_ui.py 中「画布跳过重建未变化页面负载」的用例是同类约定
    在 Agent3 画布上的保护，与本用例互为镜像但覆盖不同页面组件；同文件的分类编辑用例
    覆盖改动是否写回结果，不覆盖重复下发时的稳定性。

    **5. 何时更新或删除**
    - 更新：结果对象改为按内容比较（而非同一对象）时，把断言改为「等价内容不重建；
      内容变化才重建」。
    - 删除：仅当分类页改为不接收重复结果或整体重写时；删除前应确认「展示刷新不得抹掉
      用户已做的分类选择」有其它保护。
    """

    page = PageClassificationPage(QPdfDocument())
    result = PageClassificationResult(
        pages=(
            PageClassification(
                page_number=1,
                page_type=DrawingPageType.OVERALL_LAYOUT.value,
            ),
        ),
        thumbnails={1: placeholder_thumbnail_png()},
    )
    page.show_result(result)
    first_group = page._group_layout.itemAt(0).widget()
    page.show_result(result)

    assert page._group_layout.itemAt(0).widget() is first_group
    page.close()


def _write_pdf(path: Path) -> None:
    writer = QPdfWriter(str(path))
    painter = QPainter(writer)
    painter.drawText(100, 100, "Count and Design")
    painter.end()


@pytest.mark.integration
def test_ai_statistics_tab_loads_pdf(qapp, tmp_path: Path) -> None:
    """成功上传 PDF 后，标签页必须进入「已就绪待运行」的可观察状态。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 的上传结果约定：记录
    PDF 路径、画布标题显示文件名、运行按钮可用、确认按钮仍不可用、第一阶段状态显示
    「等待」、工作流条尚无当前阶段，并弹出「上传完成」提示。用户上传完成后据此确认文件
    被正确接收。

    **2. 必要性（出错时的后果）**
    若上传后没有真正登记文件，用户点击运行会得到「没有 PDF」之类的失败；若运行按钮仍
    灰着，用户以为上传失败而反复重传；若确认按钮提前亮起，用户可能在未运行识别前就
    确认，跳过了 Agent1 的分类结果。

    **3. 回归背景**
    非回归用例。证据：加载路径由 50cb3ef「refactor: optimize framework」引入并随本
    用例同批加入；14186cf「optimize: upload pdf window」重做了上传对话框与完成提示，
    未改变这里的状态约定。未定位到针对该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的空状态、非 PDF 拒绝、取消上传、运行启用确认等用例分别覆盖上传流程的其它
    分支；tests/test_ai_statistics_agent1.py 覆盖上传后识别引擎如何读取 PDF，属于下游。
    本用例是「上传成功后的界面状态」的唯一保护。

    **5. 何时更新或删除**
    - 更新：上传完成的提示方式或状态徽章措辞变化时同步更新期望值，但保留「文件被记录、
      运行可用、确认仍不可用」这三条业务约定。
    - 删除：仅当上传流程改由其它页面主导时；删除前应把成功状态约定迁移到新流程用例。
    """

    pdf_path = tmp_path / "drawing.pdf"
    _write_pdf(pdf_path)
    tab = _fake_tab()

    tab._pending_project_type = "Harness or IBEX"
    tab._pending_eor = "EVS"
    with patch.object(tab, "_show_upload_ready") as show_ready:
        assert tab.load_pdf(pdf_path)
        show_ready.assert_called_once()

    assert tab.pdf_path == pdf_path
    assert (
        tab._canvas_stack.currentIndex()
        == tab.page_classification_page.CANVAS_EMPTY
    )
    assert tab._run_button.isEnabled()
    assert not tab.page_classification_page.confirm_button.isEnabled()
    assert tab._stage_badges[0].text() == "waiting"
    assert tab._workflow_bar.current_stage is None
    assert tab._canvas_meta.text() == "drawing.pdf"

    tab.close()


@pytest.mark.integration
def test_confirm_button_advances_workflow_stage(loaded_tab: AIStatisticsTab) -> None:
    """点击确认后，第一阶段标记为已确认并推进到信息识别阶段。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 的阶段推进约定：确认
    当前阶段后阶段索引前进、第一阶段徽章显示「已确认」且状态属性一致、运行按钮转为
    不可用、下一阶段的确认按钮启用。用户完成复核后靠它进入 Agent2。

    **2. 必要性（出错时的后果）**
    若推进后没有把第一阶段标记为已确认，用户无法回看该阶段是否已被接受，后续重跑时也
    分不清哪些结果是人工确认过的；若运行按钮仍然可用，用户可能在已确认的状态下再次触发
    Agent1，使下游的 Agent2/Agent4 结果与当前分类不一致。

    **3. 回归背景**
    非回归用例。证据：与 50cb3ef「refactor: optimize framework」同批引入；阶段转换
    本身由 tests/test_ai_statistics_workflow.py 覆盖，本用例锁定的是界面侧的联动。
    未定位到针对该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的运行启用确认用例是它的前置；「工作流条跳转上一阶段」用例覆盖确认之后的
    回退路径；tests/test_ai_statistics_workflow.py 覆盖阶段转换的领域规则。三者层次
    不同、不可互相替代。

    **5. 何时更新或删除**
    - 更新：阶段索引、徽章措辞或按钮启用规则变化时同步更新。
    - 删除：仅当确认入口被移除或阶段数变化时；删除前应把「确认必须标记并可推进」这条
      约定迁移到新的转换用例。
    """

    tab = loaded_tab

    drive_to(tab, 1)

    assert tab.current_stage == 1
    assert tab._stage_badges[0].text() == "confirmed"
    assert tab._stage_badges[0].property("status") == "confirmed"
    assert not tab._run_button.isEnabled()
    assert tab.info_recognition_page.confirm_button.isEnabled()


class OverallPageProvider:
    def classify(self, _pdf_path, _page_count, **_kwargs):
        png = placeholder_thumbnail_png()
        return PageClassificationResult(
            pages=(
                PageClassification(
                    page_number=1,
                    page_type=DrawingPageType.OVERALL_LAYOUT.value,
                ),
            ),
            thumbnails={1: png},
            page_images={1: png},
        )


@pytest.mark.parametrize("auto_run", [False, True])
def test_agent2_preview_shows_recognition_raster(qapp, tmp_path, auto_run):
    class LazyOverallPageProvider(OverallPageProvider):
        def classify(self, pdf_path, page_count, **kwargs):
            result = super().classify(pdf_path, page_count, **kwargs)
            return replace(
                result, page_images=LazyPageImages(pdf_path, page_count, width=1200, height=1600)
            )

    result = replace(_agent2_result(), raw={"table_bboxes": [[400, 100, 600, 200]]})
    release = threading.Event()

    def recognize(_images, **_kwargs):
        assert release.wait(10)
        return (result,)

    recognizer = Mock()
    recognizer.recognize_pages.side_effect = recognize
    tab = _make_tab(LazyOverallPageProvider(), recognizer)
    try:
        _load_pdf(tab, tmp_path / "drawing.pdf")
        _run_agent1(tab)
        if auto_run:
            drive_to(tab, 1)
            assert tab._overall_preview_load is None
        else:
            with patch.object(tab, "_run_ai_model"):
                drive_to(tab, 1)
        classification = tab._view_model.state.page_classification
        assert classification is not None
        for _attempt in range(1000):
            if tab.info_recognition_page.preview_tabs.count():
                break
            QTest.qWait(10)
        canvas = tab.info_recognition_page.preview_tabs.widget(0)
        assert canvas is not None
        assert canvas.sceneRect().width() > 600
        preview_png = classification.cached_images_for_type(DrawingPageType.OVERALL_LAYOUT.value)[1]
        assert preview_png != classification.thumbnails[1]
        if auto_run:
            assert tab._view_model.state.information_recognition_running
        else:
            assert recognizer.recognize_pages.call_count == 0
            QTest.mouseClick(tab._run_button, Qt.MouseButton.LeftButton)

        release.set()
        _wait_for_agent2(tab)
        assert recognizer.recognize_pages.call_count == 1
        assert recognizer.recognize_pages.call_args.args[0][1] is preview_png, "Agent2 received different PNG bytes"
        assert tab.info_recognition_page.preview_tabs.widget(0) is canvas
        assert [
            item.pos() for item in canvas.scene().items() if isinstance(item, QGraphicsRectItem)
        ] == [QPointF(400, 100)]
    finally:
        release.set()
        tab.close()


def _agent2_result() -> OverallSiteExtraction:
    def field(label: str, meaning: str, value: str) -> TrackerFieldValue:
        return TrackerFieldValue(label, meaning, value, f"OCR: {value}")

    return OverallSiteExtraction(
        page_number=1,
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=field(
                    "MODULE MODEL",
                    "board brand/model",
                    "ABC-620",
                ),
                module_stc_dc_rating_w=field(
                    "MODULE STC DC RATING (W)",
                    "module wattage",
                    "620W",
                ),
                string_count=field(
                    "STRING COUNT",
                    "total string count",
                    "9767",
                ),
                num_str=field(
                    "Num-STR",
                    "specific string types",
                    "3-STR, 2-STR",
                ),
                num_str_details=(
                    NumStrDetail("3-STR", "2779", "OCR row"),
                    NumStrDetail("2-STR", "715", "OCR row"),
                ),
            ),
        ),
        inv_list=("INV 1101", "INV 1102"),
        inv_rows=(
            InvOcrRow(
                identifier="INV 1101",
                string_counts=(
                    InvStringCount(1, "JINKO 590W MODULE STRINGS", "0"),
                    InvStringCount(2, "JINKO 595W MODULE STRINGS", "353"),
                ),
            ),
            InvOcrRow(
                identifier="INV 1102",
                string_counts=(
                    InvStringCount(1, "JINKO 590W MODULE STRINGS", "116"),
                    InvStringCount(2, "JINKO 595W MODULE STRINGS", "238"),
                ),
            ),
        ),
        inv_count=2,
    )


@pytest.mark.integration
def test_agent2_ui_runs_and_displays_overall_results(qapp, tmp_path: Path) -> None:
    """Agent2 结果页必须完整呈现识别数据、支持复核编辑，并把修改写回工作流。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/info_recognition.py 的
    复核约定，以及标签页把复核结果写回工作流的行为：整体布局预览（单页隐藏页签、滚轮
    缩放、左键拖动）、组件卡的识别数据表、INV 标识编辑表、安装方向
    下拉框与确认按钮联动，最终把用户编辑后的组件数据、串数明细、INV 标识和安装方向写入
    工作流快照。用户在这里完成 Agent2 的人工复核。

    **2. 必要性（出错时的后果）**
    这是进入 Agent4 校验前唯一的人工修正关口。若表格编辑、串数合计或 INV 编辑没有真正
    落回快照，用户以为修正过的数据会原样用于计算与导入 Count，实际仍按 OCR 原值比较，
    差异被误判为正确或错误；若安装方向没有被记录，Agent3 的极性推断和几何计算会按默认
    方向进行，产出错误的串数与排布。

    **3. 回归背景**
    非回归用例。证据：整体站点结果展示由 2a231b5「feat: Enhance Agent2 overall site
    recognition with progress tracking and improved error handling」引入，可编辑
    复核表格由 9f0c2ff 与 b915661 等后续提交扩展；未定位到针对本用例所覆盖这一整条
    「展示并写回」行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_agent2_overall_site.py 覆盖识别引擎与数据适配（上游），
    tests/test_ai_statistics_workflow.py 的用例覆盖这些数据如何进入 Agent4；同文件的
    「负值/小数拒绝」「表格占位与编辑动作」「结果排序」用例各覆盖本页的一个侧面，本用例
    是唯一把预览、复核、编辑与写回串起来验证的端到端界面用例。

    **5. 何时更新或删除**
    - 更新：复核表格结构、编辑通道或写回字段变化时，优先补断言而不是拆散本用例；若某
      侧面已足够复杂，可另建聚焦用例并把这里压缩成接收路径。
    - 删除：仅当 Agent2 复核被整体重做或合并进其它阶段时；删除前须把「人工编辑与安装
      方向必须写回工作流」这条约定迁移到新页面用例。
    """

    recognizer = Mock()
    recognizer.recognize_pages.return_value = (_agent2_result(),)
    tab = _make_tab(OverallPageProvider(), recognizer)
    _load_pdf(tab, tmp_path / "drawing.pdf")

    _run_agent1(tab)
    drive_to(tab, 1)

    assert tab.current_stage == 1
    _wait_for_agent2(tab)
    tab.resize(1100, 760)
    tab.show()
    QApplication.processEvents()
    assert tab.info_recognition_page.review_title.text() == (
        "Information Recognition"
    )
    assert tab.info_recognition_page.orientation_title.text() == (
        "Panel installation direction"
    )
    assert tab.info_recognition_page.preview_tabs.count() == 1
    assert tab.info_recognition_page.preview_tabs.tabBar().isHidden()
    page_preview = tab.info_recognition_page.preview_tabs.widget(0)
    assert isinstance(page_preview, PageImagePreview)
    assert page_preview.verticalScrollBarPolicy() == (
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    assert page_preview.horizontalScrollBarPolicy() == (
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    _assert_preview_gestures(page_preview)

    assert tab._stage_badges[1].text() == "needs confirm"
    assert tab._run_button.isEnabled()
    assert not tab.info_recognition_page.confirm_button.isEnabled()
    orientation_combo = tab.info_recognition_page.orientation_combo
    initial_orientation = orientation_combo.currentIndex()
    orientation_combo.setFocus()
    _send_wheel(orientation_combo, -120)
    assert orientation_combo.currentIndex() == initial_orientation
    # The combo renders the shared formatter for every Agent2 code; asserting
    # against it keeps this test free of the " · " label layout.
    assert [
        orientation_combo.itemText(index)
        for index in range(1, orientation_combo.count())
    ] == [
        panel_orientation_text(code)
        for code, _english, _chinese in PANEL_ORIENTATION_OPTIONS
    ]
    tab.info_recognition_page.orientation_combo.setCurrentIndex(1)
    assert tab.info_recognition_page.confirm_button.isEnabled()
    tree = tab.info_recognition_page.result_tree
    assert not tree.isHidden()
    cards = tree.findChildren(QFrame, "recognitionCard")
    assert len(cards) == 2
    card_text = [
        label.text()
        for card in cards
        for label in card.findChildren(QLabel)
    ]
    assert any("Tracker OCR Output" in text for text in card_text)
    assert any("INV Tree" in text for text in card_text)
    assert any("2. Tracker OCR Output" in text for text in card_text)
    assert any("3. INV Tree" in text for text in card_text)
    tracker_table = tree.findChild(QTableWidget, "trackerOcrTable")
    assert tracker_table is not None
    assert tracker_table.rowCount() == 8
    assert tracker_table.columnCount() == 3
    assert tracker_table.horizontalHeaderItem(0).text() == tr(_MODULE_MODEL_HEADER_KEY)
    assert tracker_table.horizontalHeaderItem(1).text() == "ABC-620"
    assert tracker_table.horizontalHeaderItem(2).text() == "Total"
    assert tracker_table.item(0, 0).text() == "Module STC DC Rating"
    assert tracker_table.item(0, 1).text() == "620W"
    assert tracker_table.item(0, 2).text() == "/"
    assert tracker_table.item(1, 0).text() == "String Count"
    assert tracker_table.item(1, 1).text() == "9767"
    assert tracker_table.item(2, 0).text() == "3-STR"
    assert tracker_table.item(2, 1).text() == "2779"
    assert tracker_table.item(3, 0).text() == "2-STR"
    assert tracker_table.item(3, 1).text() == "715"
    assert tracker_table.item(4, 0).text() == "Tracker Count"
    assert tracker_table.item(4, 1).text() == "3,494"
    assert tracker_table.item(4, 2).text() == "3,494"
    assert not tracker_table.item(1, 1).flags() & Qt.ItemFlag.ItemIsEditable
    assert not tracker_table.item(4, 1).flags() & Qt.ItemFlag.ItemIsEditable
    edit_button = tree.findChild(QPushButton, "trackerEditButton")
    save_button = tree.findChild(QPushButton, "trackerSaveButton")
    assert edit_button is not None
    assert save_button is not None
    edit_button.click()
    assert tracker_table.item(1, 1).flags() & Qt.ItemFlag.ItemIsEditable
    tracker_table.horizontalHeaderItem(1).setText("EDITED-620")
    assert tracker_table.horizontalHeaderItem(1).text() == "EDITED-620"
    tracker_table.item(2, 1).setText("2800")
    assert tracker_table.item(4, 1).text() == "3,515"
    save_button.click()
    assert not tracker_table.item(1, 1).flags() & Qt.ItemFlag.ItemIsEditable
    inv_table = tree.findChild(QTableWidget, "invEditTable")
    assert inv_table is not None
    assert inv_table.columnCount() == 1
    inv_table.item(0, 0).setText("INV1199")
    edited_inv = tab.info_recognition_page.edited_extractions()[0]
    assert edited_inv.inv_list[0] == "INV1199"
    assert edited_inv.inv_rows[0].string_counts == ()
    tree_text = []
    iterator = tree.invisibleRootItem()

    def collect(item):
        tree_text.extend(item.text(column) for column in range(3))
        for child_index in range(item.childCount()):
            collect(item.child(child_index))

    collect(iterator)
    assert "ABC-620" in tree_text
    assert "9767" in tree_text
    assert "INV 1101" in tree_text
    call = recognizer.recognize_pages.call_args
    assert call.args == ({1: placeholder_thumbnail_png()},)
    assert callable(call.kwargs["on_progress"])
    assert callable(call.kwargs["is_cancelled"])
    assert tab._view_model.state.information_progress_completed == 2
    assert tab._view_model.state.information_progress_total == 2
    assert tab._agent2_progress.format() == "Agent2 %v/%m"
    assert tab._agent2_progress.isHidden()
    QTest.mouseClick(
        tab.info_recognition_page.confirm_button,
        Qt.MouseButton.LeftButton,
    )
    snapshot = tab._view_model.workflow.snapshot
    assert snapshot.overall_site_orientation == "P-B"
    edited = snapshot.overall_site_extractions[0]
    assert edited.tracker_ocr_fields[0].module_model.value == "EDITED-620"
    assert edited.tracker_ocr_fields[0].num_str_details[0].count == "2800"
    assert edited.inv_list[0] == "INV1199"
    tab.close()


class BlockingCancellableAgent2Recognizer:
    """Block until the test releases it, then observe the cancel flag."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def recognize_pages(self, _images, *, on_progress=None, is_cancelled=None):
        self.started.set()
        # The wall-clock sleep loop is gone: the test releases the worker
        # right after pressing Cancel, so the interruption is observed
        # immediately instead of after an arbitrary iteration count.
        self.release.wait(timeout=5.0)
        if is_cancelled is not None and is_cancelled():
            raise Agent2Cancelled("cancelled")
        raise AssertionError("Agent2 recognizer should have been cancelled")


@pytest.mark.integration
def test_agent2_background_task_can_be_cancelled(qapp, tmp_path: Path) -> None:
    """Agent2 运行中点击取消后，必须回到等待状态并恢复可运行。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 与
    src/count_and_design/gui/viewmodels/ai_statistics.py 的取消约定：识别进行时取消
    按钮可见，点击后后台任务被中断，第二阶段徽章回到「等待」，运行按钮重新可用，进度条
    不再显示。用户遇到长时间无响应的远程识别时可以主动中止。

    **2. 必要性（出错时的后果）**
    Agent2 依赖外部视觉服务，网络或服务端异常时可能长时间阻塞。若取消无效，用户只能等
    超时或强退程序，前者浪费大量时间，后者可能丢失已完成的分类工作；若取消后界面没有
    复位，运行按钮一直灰着，用户无法重试。

    **3. 回归背景**
    非回归用例。证据：Agent2 取消能力由 127275c「feat: implement cancellation handling
    for Agent2 processes and update related classes」引入，本用例同批加入；工作流层的
    取消复位另由 tests/test_ai_statistics_workflow.py 覆盖。未定位到针对该行为的独立
    缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_agent2_overall_site.py 里的多个取消用例覆盖识别引擎在 MinerU/Claude
    各阶段的中断点（上游）；tests/test_ai_statistics_workflow.py 的「取消后重置运行
    状态」覆盖工作流状态；同文件的 Agent1 取消用例是同一交互在另一阶段的保护。本用例
    断言的是取消后的界面可用性。

    **5. 何时更新或删除**
    - 更新：取消按钮位置或取消后的状态文案变化时同步更新。
    - 删除：仅当取消入口或运行控件被重构时；删除前应把「用户可中止长任务且界面必须复位」
      迁移到新控件用例。
    """

    recognizer = BlockingCancellableAgent2Recognizer()
    tab = _make_tab(OverallPageProvider(), recognizer)
    _load_pdf(tab, tmp_path / "agent2-cancel-test.pdf")
    tab.show()

    _run_agent1(tab)
    drive_to(tab, 1)
    QApplication.processEvents()
    assert tab._view_model.state.information_recognition_running
    assert tab._cancel_ai_button.isVisible()
    assert recognizer.started.wait(timeout=5.0)

    QTest.mouseClick(tab._cancel_ai_button, Qt.MouseButton.LeftButton)
    recognizer.release.set()
    _wait_for_agent2(tab, status="waiting")

    assert tab._stage_badges[1].text() == "waiting"
    assert tab._run_button.isEnabled()
    assert not tab._agent2_progress.isVisible()
    tab.close()


@pytest.mark.integration
def test_agent2_tracker_counts_accept_decimals_and_reject_negative_values(qapp) -> None:
    """允许非负小数并参与合计，负数输入仍回退到上一个值且只提示一次。"""

    page = InfoRecognitionPage()
    page.show_results({}, (_agent2_result(),), status="result ready")
    table = page._tracker_table
    assert table is not None

    error_path = (
        "count_and_design.gui.views.ai_statistics.pages.info_recognition."
        "QMessageBox.critical"
    )
    with patch(error_path) as show_error:
        table.item(2, 1).setText("2,800")
        table.item(2, 1).setText("-12")
        assert table.item(2, 1).text() == "2,800"
        assert table.item(2, 2).text() == "2,800"
        assert table.item(4, 2).text() == "3,515"
        # The user is warned once; the exact prose is not pinned here so a
        # rewording or translation cannot fail the test.
        show_error.assert_called_once()

        show_error.reset_mock()
        table.item(3, 1).setText("700")
        table.item(3, 1).setText("1.5")
        assert table.item(3, 1).text() == "1.5"
        assert table.item(3, 2).text() == "1.5"
        assert table.item(4, 2).text() == "2,801.5"
        show_error.assert_not_called()

    details = page.edited_extractions()[0].tracker_ocr_fields[0].num_str_details
    assert [(detail.num_str, detail.count) for detail in details] == [
        ("3-STR", "2,800"),
        ("2-STR", "1.5"),
    ]
    page.close()


@pytest.mark.integration
def test_agent2_review_uses_chinese_labels_and_localized_status(qapp) -> None:
    """切换到中文后，复核页的标题、状态与按钮必须本地化，同时保留用户已改的值。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/info_recognition.py 的
    多语言刷新约定：语言切换后复核标题、状态文案、表头与编辑/保存/取消按钮都使用当前
    语言，而用户在表格里改过的数值和 INV 标识保持不变；切回英文同样恢复英文文案。用户
    在中文环境下完成整个复核流程。

    **2. 必要性（出错时的后果）**
    若界面文案不随语言切换，中文用户在关键的复核环节只能靠英文按钮操作，容易误点；
    若刷新时用 OCR 原值重建表格，用户刚输入修正值就会被静默覆盖，且他们不会立即察觉，
    最终错误数据流入校验与导入。

    **3. 回归背景**
    非回归用例。证据：本用例由 3d5af90「feat: add localized status translations and
    update UI labels in InfoRecognitionPage」与本地化文案同批加入；未定位到针对该行为
    的独立缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_orientation_options_ui.py 覆盖安装方向选项在两处页面的文案一致性，
    tests/test_agent3_issue_i18n.py 覆盖 Agent3 侧的多语言；同文件的分类页中文刷新
    用例覆盖另一页面。本用例是「Agent2 复核页切换语言不丢改值」的唯一保护。

    **5. 何时更新或删除**
    - 更新：文案键或界面结构变化时同步更新期望字符串；保留「切换语言保留用户改动」这条
      约定。
    - 删除：仅当该页改为不重建即刷新文案、或用例被并入更完整的本地化矩阵时；删除前应把
      数据保留约定迁移过去。
    """

    translations = TranslationManager.instance()
    previous_locale = translations.locale
    try:
        translations.locale = "zh_CN"
        page = InfoRecognitionPage()
        page.show_results({}, (_agent2_result(),), status="needs confirm")

        table = page._tracker_table
        assert table is not None
        assert page.orientation_title.text() == "组件安装方向"
        assert page.review_meta.text() == "待确认"
        assert table.horizontalHeaderItem(0).text() == tr(_MODULE_MODEL_HEADER_KEY)
        assert page._tracker_edit_button is not None
        assert page._tracker_edit_button.text() == "编辑"
        assert page._tracker_save_button is not None
        assert page._tracker_save_button.text() == "保存表格"
        assert page._tracker_cancel_button is not None
        assert page._tracker_cancel_button.text() == "取消"

        table.item(0, 1).setText("777W")
        chinese_inv_table = page._inv_tables[0]
        assert chinese_inv_table is not None
        chinese_inv_table.item(0, 0).setText("INV-EDITED")

        translations.locale = "en_US"
        page.retranslate()
        table = page._tracker_table
        assert table is not None
        assert page.review_meta.text() == "needs confirm"
        assert table.horizontalHeaderItem(0).text() == tr(_MODULE_MODEL_HEADER_KEY)
        assert table.horizontalHeaderItem(table.columnCount() - 1).text() == "Total"
        assert table.item(0, 0).text() == "Module STC DC Rating"
        assert table.item(0, 1).text() == "777W"
        assert table.item(1, 0).text() == "String Count"
        assert table.item(table.rowCount() - 4, 0).text() == "Tracker Count"
        assert table.item(table.rowCount() - 1, 0).text() == "ROW-TO-ROW SPACING"
        card_titles = [
            label.text()
            for label in page.findChildren(QLabel, "recognitionCardTitle")
        ]
        assert "2. Tracker OCR Output" in card_titles
        assert "3. INV Tree" in card_titles
        inv_table = page._inv_tables[0]
        assert inv_table is not None
        assert inv_table.horizontalHeaderItem(0).text() == "INV Identifier"
        assert inv_table.item(0, 0).text() == "INV-EDITED"
        assert page._tracker_save_button.text() == "Save Table"
        assert page._tracker_cancel_button.text() == "Cancel"
    finally:
        translations.locale = previous_locale
        if "page" in locals():
            page.close()


@pytest.mark.integration
def test_agent2_tracker_table_preserves_ocr_placeholders_and_edit_actions(qapp) -> None:

    """复核表格要如实保留 OCR 占位符，并支持增删行列、取消还原与保存写回。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/info_recognition.py 中
    复核表格的约定：缺失的 OCR 数值以占位符原样显示而不被臆造成数字；编辑模式下可以
    修改品牌、数值、增删行与列；取消操作把表格还原到编辑前的快照；保存后把编辑结果
    重建为识别数据，且表头与列宽保持可读（窄列有下限、宽表出现横向滚动条）。

    **2. 必要性（出错时的后果）**
    OCR 常有识别不到的行列，用户需要据此补全。若占位符被替换成 0 或空串，用户分不清
    「确实为零」和「没有识别到」，会把缺失当成真实数据；若取消无法完整还原，一次误操作
    就会破坏整张表；若保存后列被压得看不清，用户无法核对刚填的内容。

    **3. 回归背景**
    非回归用例。证据：可编辑复核表格由 9f0c2ff「feat: enhance InfoRecognitionPage with
    tracker editing functionality and UI improvements」引入，响应式列宽由 0fd1396
    「feat: implement responsive layout for tracker review table and update tests」
    补充；两者都随对应行为加入测试。未定位到针对该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的「Agent2 运行并展示整体结果」用例覆盖编辑与保存的主路径，「负值/小数拒绝」
    覆盖数值校验；tests/test_agent2_overall_site.py 只覆盖识别侧数据，不涉及表格交互。
    本用例是占位符保真、行列增删与取消快照这几条约定的最完整保护。

    **5. 何时更新或删除**
    - 更新：表格交互（增删触发方式、保存语义、列宽策略）调整时同步更新；保留「占位符
      不得被改写成数字」「取消必须还原」两条业务约定。
    - 删除：仅当复核改为其它控件时；删除前应把这两条约定迁移到新控件用例。
    """

    def field(label: str, value: str) -> TrackerFieldValue:
        return TrackerFieldValue(label, label, value, f"OCR: {value}")

    extraction = OverallSiteExtraction(
        page_number=1,
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=field("MODULE MODEL", "BYD"),
                module_stc_dc_rating_w=field("MODULE STC", "650"),
                string_count=field("STRING COUNT", "---"),
                num_str=field("Num-STR", "3-STR, 2-STR"),
                num_str_details=(
                    NumStrDetail("3-STR", "---", "OCR row"),
                    NumStrDetail("2-STR", "-", "OCR row"),
                ),
            ),
        ),
    )
    page = InfoRecognitionPage()
    page.show_results({}, (extraction,), status="result ready")
    page.show()
    QApplication.processEvents()
    table = page._tracker_table
    assert table is not None
    assert table.horizontalHeaderItem(1).text() == "BYD"
    assert table.item(1, 1).text() == "---"
    assert table.item(2, 1).text() == "---"
    assert table.item(3, 1).text() == "-"
    assert table.item(4, 1).text() == "---"

    assert page._tracker_edit_button is not None
    assert page._tracker_add_button is not None
    assert page._tracker_add_column_button is not None
    assert page._tracker_delete_row_button is not None
    assert page._tracker_delete_column_button is not None
    assert page._tracker_save_button is not None
    assert page._tracker_cancel_button is not None
    page._tracker_edit_button.click()
    assert table._editing
    header = table.horizontalHeader()
    field_boundary = (
        header.sectionViewportPosition(0) + header.sectionSize(0)
    )
    table._show_column_insert_control(field_boundary)
    assert not page._tracker_add_column_button.isHidden()
    assert page._tracker_delete_column_button.isHidden()
    brand_center = (
        header.sectionViewportPosition(1) + header.sectionSize(1) // 2
    )
    table._show_column_insert_control(brand_center)
    assert page._tracker_add_column_button.isHidden()
    assert not page._tracker_delete_column_button.isHidden()
    first_tracker_boundary = table.visualRect(
        table.model().index(2, 0)
    ).bottom()
    table._show_row_controls(first_tracker_boundary)
    assert not page._tracker_add_button.isHidden()
    table.horizontalHeaderItem(1).setText("TRINA")
    assert table.horizontalHeaderItem(1).text() == "TRINA"
    page._tracker_add_button.click()
    assert table.rowCount() == 9
    assert table.item(3, 0).text() == "New type"
    new_row_rect = table.visualRect(table.model().index(3, 0))
    table._show_row_controls(new_row_rect.center().y())
    assert not page._tracker_delete_row_button.isHidden()
    page._tracker_delete_row_button.click()
    assert table.rowCount() == 8
    page._tracker_add_column_button.click()
    assert table.columnCount() == 4
    for column in range(table.columnCount() - 1):
        boundary = (
            header.sectionViewportPosition(column) + header.sectionSize(column)
        )
        table._show_column_insert_control(boundary)
        assert not page._tracker_add_column_button.isHidden()
    page._delete_tracker_row(2)
    page._delete_tracker_column(1)
    assert table.rowCount() == 7
    assert table.columnCount() == 3
    page._tracker_cancel_button.click()
    assert table.rowCount() == 8
    assert table.columnCount() == 3
    assert table.horizontalHeaderItem(1).text() == "BYD"
    assert table.item(2, 1).text() == "---"

    page._tracker_edit_button.click()
    table.horizontalHeaderItem(1).setText("TRINA")
    page._tracker_add_button.click()
    table.item(4, 0).setText("1-STR")
    table.item(4, 1).setText("12")
    page._tracker_add_column_button.click()
    table.item(0, 2).setText("335")
    table.horizontalHeaderItem(2).setText("RISEN")
    table.item(1, 2).setText("197")
    table.item(4, 2).setText("4")
    page._delete_tracker_row(3)
    page._delete_tracker_column(1)
    page._tracker_save_button.click()
    assert table.columnWidth(0) >= 150
    assert sum(
        table.columnWidth(column) for column in range(table.columnCount())
    ) >= table.viewport().width()
    assert table.horizontalScrollBarPolicy() == (
        Qt.ScrollBarPolicy.ScrollBarAsNeeded
    )
    edited_trackers = page.edited_extractions()[0].tracker_ocr_fields
    edited = edited_trackers[0]
    assert edited.module_model.value == "RISEN"
    assert edited.module_stc_dc_rating_w.value == "335"
    assert edited.string_count.value == "197"
    assert [(detail.num_str, detail.count) for detail in edited.num_str_details] == [
        ("3-STR", "---"),
        ("1-STR", "4"),
    ]
    assert len(edited_trackers) == 1
    page.close()


@pytest.mark.integration
def test_agent2_orientation_stays_at_top_and_survives_result_refresh(qapp) -> None:
    """安装方向选择必须固定在复核区顶部，并在结果刷新前后保持不变。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/info_recognition.py 的
    布局与状态约定：安装方向面板固定在复核面板标题下方的固定位置，运行中与结果就绪之间
    的刷新不会重置用户已经选好的方向，也不会把它挤到提示文字下方。用户必须先选定方向
    才能确认进入下一阶段。

    **2. 必要性（出错时的后果）**
    安装方向决定组件极性，直接影响 Agent3 的串数与几何计算。若它在结果刷新时被重置为
    未选择，确认按钮会重新变灰，用户以为界面出错；若用户没注意到被重置，可能带着错误
    方向继续，最终串数统计与实际排布不符——这是难以在界面上察觉的下游错误。

    **3. 回归背景**
    非回归用例。证据：本用例由 d3e5285「feat: add support for positive east and west
    orientations in panel calculations and UI」随方向选择能力加入；未定位到针对布局
    位置或刷新保持的独立缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_orientation_options_ui.py 覆盖方向选项在两处页面的文案一致性与取值，
    tests/test_agent3_workflow_ui.py 覆盖方向成为 Agent3 项目默认值的转换；同文件的
    整体结果用例覆盖选择后确认按钮启用。本用例专门保护「位置固定 + 刷新不重置」。

    **5. 何时更新或删除**
    - 更新：复核区布局调整时同步更新位置断言；保留「刷新不得重置用户选择」这条约定。
    - 删除：仅当方向选择移到独立步骤或其它控件时；删除前应把该约定迁移过去。
    """

    page = InfoRecognitionPage()
    review_layout = page.orientation_panel.parentWidget().layout()
    assert review_layout.indexOf(page.orientation_panel) == 1
    assert review_layout.indexOf(page.review_hint) > 1

    page.orientation_combo.setCurrentIndex(2)
    selected = page.orientation_combo.currentData()
    page.show_results({}, (), running=True, status="running")
    assert page.orientation_combo.currentData() == selected

    page.show_results(
        {},
        (_agent2_result(),),
        running=False,
        status="result ready",
    )
    assert page.orientation_combo.currentData() == selected
    assert review_layout.indexOf(page.orientation_panel) == 1
    page.close()


@pytest.mark.integration
@pytest.mark.parametrize("terminal_status", ["failed", "needs confirm"])
def test_agent2_restores_unchanged_results_after_running(qapp, terminal_status):
    page = InfoRecognitionPage()
    results = (_agent2_result(),)
    page.show_results({}, results, status="needs confirm")
    assert not page.result_tree.isHidden()

    page.show_results({}, results, running=True, status="running")
    assert page.result_tree.isHidden()
    assert not page.review_hint.isHidden()

    page.show_results({}, results, status=terminal_status)
    assert not page.result_tree.isHidden()
    assert page.review_hint.isHidden()
    assert page.result_tree.invisibleRootItem().childCount() > 0
    page.close()


@pytest.mark.integration
def test_agent2_failure_waits_until_workflow_stops_running(loaded_tab: AIStatisticsTab):
    view_model = loaded_tab._view_model
    status = Mock(operation_id="agent2-test", kind="agent2", status="failed", error="Page 3 failed")
    idle = view_model.state
    view_model._state = replace(idle, information_recognition_running=True)
    with (
        patch.object(view_model, "_job_snapshot", return_value=[status]),
        patch.object(view_model, "_report_job_terminal") as report_terminal,
    ):
        view_model._report_job_outcomes()
        report_terminal.assert_not_called()
        view_model._state = idle
        view_model._report_job_outcomes()
        view_model._report_job_outcomes()
        report_terminal.assert_called_once_with("agent2-test", status)


@pytest.mark.parametrize("running_field", [
    "information_recognition_running",
    "upload",
])
def test_agent2_orientation_can_be_selected_during_recognition(qapp, running_field):
    tab = _fake_tab()
    view_model = tab._view_model
    idle = view_model.state
    try:
        if running_field == "upload":
            tab._upload_in_progress = True
        else:
            view_model._state = replace(idle, **{running_field: True})
        tab._update_stage_actions()
        combo = tab.info_recognition_page.orientation_combo
        assert combo.isEnabled()
        combo.setCurrentIndex(combo.findData("P-N"))
        assert view_model.workflow.snapshot.overall_site_orientation == "P-N"

        tab._upload_in_progress = False
        view_model._state = idle
        tab._update_stage_actions()
        assert tab.info_recognition_page.orientation_combo.isEnabled()
    finally:
        tab.close()


@pytest.mark.parametrize("selections, finish", [
    ((None,), "save"),
    (("P-B", "P-S", "P-N", "N-B"), "save"),
    (("P-B",), "reopen"),
    (("P-B",), "clear"),
])
def test_agent2_orientation_busy_saves_latest_selection(qapp, tmp_path, selections, finish):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 1)
    workflow.run_page_classification()
    workflow.update_overall_site_orientation("P-N")
    view_model, tab, workspace, _gateway, _review = make_gui(workflow, tmp_path / "review")
    combo = tab.info_recognition_page.orientation_combo
    combo.setCurrentIndex(combo.findData("P-N"))
    locked = threading.Event()
    release = threading.Event()

    def hold_workspace():
        with workspace.write_lock:
            locked.set()
            release.wait()

    worker = threading.Thread(target=hold_workspace)
    worker.start()
    try:
        assert locked.wait(timeout=5)
        combo = tab.info_recognition_page.orientation_combo
        with patch("count_and_design.gui.views.ai_statistics.tab.QMessageBox.warning") as warning:
            for orientation in selections:
                combo.setCurrentIndex(combo.findData(orientation))
                view_model._drain()
                assert combo.currentData() == orientation
                assert view_model.state.overall_site_orientation == orientation
                assert workflow.snapshot.overall_site_orientation == "P-N"
            warning.assert_not_called()
            release.set()
            worker.join()
            if finish == "reopen":
                workspace.recognition.load_pdf(workflow.snapshot.pdf_path, 1)
            elif finish == "clear":
                workspace.recognition.clear_pdf()
            elif finish == "close":
                tab.close()
            view_model._drain()
            warning.assert_not_called()
        if finish == "save":
            assert workflow.snapshot.overall_site_orientation == selections[-1]
            assert view_model.state.overall_site_orientation == selections[-1]
            assert combo.currentData() == selections[-1]
        else:
            assert workflow.snapshot.overall_site_orientation == ("P-N" if finish == "close" else None)
        assert view_model._pending_orientation is None
    finally:
        release.set()
        worker.join()
        tab.close()


def test_agent2_navigation_busy_restores_committed_value(qapp, tmp_path):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 1)
    workflow.run_page_classification()
    workflow.update_overall_site_orientation("P-N")
    view_model, tab, workspace, _gateway, _review = make_gui(workflow, tmp_path / "review")
    locked = threading.Event()
    release = threading.Event()

    def hold_workspace():
        with workspace.write_lock:
            locked.set()
            release.wait()

    worker = threading.Thread(target=hold_workspace)
    worker.start()
    try:
        assert locked.wait(timeout=5)
        combo = tab.info_recognition_page.orientation_combo
        initial_stage = tab.current_stage
        stage_changed = Mock()
        tab.stage_changed.connect(stage_changed)
        with patch("count_and_design.gui.views.ai_statistics.tab.QMessageBox.warning") as warning:
            tab._workflow_bar.stage_clicked.emit(0)
        warning.assert_called_once()
        assert "Another project operation is running" in warning.call_args.args[2]
        assert tab.current_stage == initial_stage
        stage_changed.assert_not_called()
        assert workflow.snapshot.overall_site_orientation == "P-N"
        release.set()
        worker.join()
        combo.setCurrentIndex(combo.findData("P-B"))
        assert workflow.snapshot.overall_site_orientation == "P-B"
        assert view_model.state.overall_site_orientation == "P-B"
    finally:
        release.set()
        worker.join()
        tab.close()


@pytest.mark.integration
def test_agent2_gui_orientation_survives_agent1_correction_in_codex_context(qapp, tmp_path: Path) -> None:
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 3, project_type="Harness or IBEX", eor="EVS")
    workflow.run_page_classification()
    workflow.confirm_current_stage()
    workflow.complete_overall_site_recognition((_agent2_result(),))
    view_model, tab, _workspace, gateway, _review = make_gui(workflow, tmp_path / "review")
    combo = tab.info_recognition_page.orientation_combo
    combo.setCurrentIndex(combo.findData("P-N"))
    assert workflow.snapshot.overall_site_orientation == "P-N"

    tab.set_current_stage(0)
    view_model.update_page_classification(1, DrawingPageType.OTHER.value)
    workflow.confirm_current_stage()
    workflow.complete_overall_site_recognition((_agent2_result(),))

    result = gateway.execute_envelope({
        "api_version": 1, "op": "get_project_context", "args": {"stage": 1},
    })
    assert result.ok
    assert result.value["panel_orientation"] == "P-N"
    assert result.value["required_user_input"] is None
    workflow.load_pdf(tmp_path / "another.pdf", 1)
    assert workflow.snapshot.overall_site_orientation is None
    assert workflow.panel_orientation.value == "unknown"
    tab.close()


@pytest.mark.integration
def test_agent2_auto_run_failure_can_be_retried(qapp, tmp_path: Path) -> None:
    """Agent2 自动运行失败后必须显示失败状态，并且重试能真正重新识别。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 与视图模型的重试约定：
    确认进入信息识别阶段会自动触发识别，失败时第二阶段徽章显示「失败」、运行按钮恢复
    可用并弹出错误信息；再次运行会真正重新调用识别并在成功后进入「待确认」状态。

    **2. 必要性（出错时的后果）**
    外部大模型服务偶发失败很常见。若失败后没有复位为可重试状态，用户只能重启整个流程，
    前面已确认的分类工作全部白做；若重试按钮只是把徽章改回就绪而并未重新调用识别，
    用户会确认一份空的识别结果，后续校验与导入随之失败。

    **3. 回归背景**
    非回归用例。证据：本用例由 ab462cc「feat: Enhance overall site extraction with
    improved module handling and UI updates」随整体站点识别的错误处理加入；工作流层的
    失败与重试由 tests/test_ai_statistics_workflow.py 覆盖。未定位到针对该行为的独立
    缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的 Agent1 失败重试用例是同一交互在第一阶段的保护；tests/test_agent2_overall_
    site.py 覆盖识别引擎自身的异常与重试（上游）；tests/test_ai_statistics_workflow.py
    的失败用例覆盖状态记录。本用例断言的是「失败 → 可重试 → 成功」的界面闭环。

    **5. 何时更新或删除**
    - 更新：错误提示方式或失败状态文案变化时同步更新；保留「失败后可再次运行且真的会
      重新识别」这条约定。
    - 删除：仅当重试入口被移除或自动运行机制改变时；删除前应把重试约定迁移过去。
    """

    recognizer = Mock()
    recognizer.recognize_pages.side_effect = (
        RuntimeError("Qwen unavailable"),
        (_agent2_result(),),
    )
    tab = _make_tab(OverallPageProvider(), recognizer)
    _load_pdf(tab, tmp_path / "drawing.pdf")

    with patch.object(tab, "_show_agent2_error") as show_error:
        _run_agent1(tab)
        drive_to(tab, 1)
        _wait_for_agent2(tab, status="failed")
        QApplication.processEvents()

    assert recognizer.recognize_pages.call_count == 1
    assert tab._stage_badges[1].text() == "failed"
    assert tab._run_button.isEnabled()
    show_error.assert_called_once_with("Qwen unavailable")

    QTest.mouseClick(tab._run_button, Qt.MouseButton.LeftButton)
    _wait_for_agent2(tab)
    QApplication.processEvents()

    assert recognizer.recognize_pages.call_count == 2
    assert tab._stage_badges[1].text() == "needs confirm"
    assert not tab.info_recognition_page.confirm_button.isEnabled()
    tab.info_recognition_page.orientation_combo.setCurrentIndex(2)
    assert tab.info_recognition_page.confirm_button.isEnabled()
    tab.close()


@pytest.mark.integration
def test_agent2_error_dialog_links_back_to_page_classification(loaded_tab: AIStatisticsTab) -> None:
    message = "Page 2: MinerU returned no table coordinates."
    with (
        patch("count_and_design.gui.views.ai_statistics.tab.QMessageBox") as message_box,
        patch.object(loaded_tab, "set_current_stage") as set_stage,
    ):
        dialog = message_box.return_value
        dialog.clickedButton.return_value = dialog.addButton.return_value
        loaded_tab._show_agent2_error(message)

    assert message_box.call_args.args[2] == message
    set_stage.assert_called_once_with(0)


@pytest.mark.integration
def test_workflow_bar_navigates_to_previous_stage(loaded_tab: AIStatisticsTab) -> None:
    """工作流条必须允许点回已经走过的阶段继续修改。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/workflow_bar.py 的导航约定：
    点击可达的先前阶段卡片会切回该阶段，卡片高亮跟随当前阶段，且该阶段的确认按钮恢复
    可用。用户在看到信息识别结果后，常常需要回头修正页面分类。

    **2. 必要性（出错时的后果）**
    若无法回到上一阶段，用户一旦发现分类错误就只能重来整个流程，已完成的识别结果作废；
    若切回后确认按钮不可用，用户即使看到错误分类也无法修正，同样被卡住。

    **3. 回归背景**
    非回归用例。证据：回退导航由 b9f4ef8「feat: return confirmed workflow to update
    info」引入，本用例与之同批加入；50cb3ef 的前端重构保留了该行为。未定位到针对该行为
    的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的「运行前工作流条不可点击」用例覆盖导航的可用性门槛；tests/test_ai_statistics_
    workflow.py 的「工作流拥有阶段转换」覆盖领域规则。本用例是界面导航行为的唯一保护。

    **5. 何时更新或删除**
    - 更新：阶段数量、可达范围或高亮规则变化时同步更新。
    - 删除：仅当工作流条被替换或导航改由其它入口承担时；删除前应把「可回到已走过的阶段」
      这条约定迁移过去。
    """

    tab = loaded_tab

    drive_to(tab, 1)
    assert tab.current_stage == 1

    QTest.mouseClick(
        tab._workflow_bar.stage_cards[0],
        Qt.MouseButton.LeftButton,
    )

    assert tab.current_stage == 0
    assert tab._workflow_bar.stage_cards[0].property("active")
    assert tab.page_classification_page.confirm_button.isEnabled()

    card = tab.page_classification_page.findChildren(PageClassificationCard)[0]
    combo = card.category_combo
    combo.setCurrentIndex(combo.findData(DrawingPageType.OTHER.value))
    workflow = tab._view_model.workflow
    assert workflow.snapshot.page_classification.pages[0].page_type == DrawingPageType.OTHER.value
    assert workflow.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) == (
        AIStatisticsStageStatus.NEEDS_CONFIRM
    )

    drive_to(tab, 1)
    assert workflow.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) == (
        AIStatisticsStageStatus.CONFIRMED
    )

    tab.close()


@pytest.mark.regression
def test_confirm_agent2_edits_keeps_agent3_draft(loaded_tab: AIStatisticsTab) -> None:
    tab = loaded_tab
    drive_to(tab, 1)
    workflow = tab._view_model.workflow
    workflow.complete_overall_site_recognition((sample_agent2_extraction(),))
    workflow.update_overall_site_orientation("P-N")
    tab._view_model._publish()

    with patch.object(tab, "_run_ai_model") as run:
        drive_to(tab, 2)
        run.assert_called_once()
        workflow.complete_element_recognition(
            ElementRecognitionResult(reviewed_tree=sample_agent3_reviewed_tree())
        )
        tab._view_model._publish()

        tab.set_current_stage(1)
        page = tab.info_recognition_page
        page._begin_tracker_edit()
        page._tracker_table.item(2, 1).setText("20")
        drive_to(tab, 2)

        assert workflow.snapshot.overall_site_extractions[0].tracker_ocr_fields[
            0
        ].num_str_details[0].count == "20"
        assert workflow.snapshot.element_recognition_result is not None
        run.assert_called_once()


@pytest.mark.integration
def test_validation_page_renders_agent4_data(
    loaded_tab: AIStatisticsTab,
    tmp_path: Path,
) -> None:
    """验证页必须正确呈现 Agent4 比对结果，并让下载与导入使用同一份数据。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/validation.py 的验证约定：
    把 Agent4 报告渲染为 OCR 汇总、INV 比对、节点明细与组件合计四张表，列自适应且行高
    紧凑；筛选（全部/不一致/通过）与 INV 搜索只改变可见行；选择 INV 行会切换节点明细；
    下载写入的 JSON 与页面上导出的负载完全一致，导入到 Count 时发出同一份负载。

    **2. 必要性（出错时的后果）**
    这是导入 Count 之前的最后一道人工关口。若页面显示的合计与导出的 JSON 不一致，用户
    核对通过之后导入的却是另一组数字；若筛选或搜索只改了表格显示而没有同步节点明细，
    用户会拿错误的 INV 去排查差异；若下载路径写出的内容与页面不同，问题会在最下游的
    算量环节才暴露。

    **3. 回归背景**
    非回归用例。证据：验证页由 5859ad5「feat: validation for AI statistics」引入，
    49dc6fa「chore: link workflow」把用例从「mock 数据」改名并接入真实工作流链路；未
    定位到针对该页面渲染或导出一致性的独立缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_ai_statistics_workflow.py 的 Agent4 用例覆盖比对结果的领域计算（上游），
    本文件中的列滚动阈值用例覆盖宽表行为、双击用例覆盖跳转信号；本用例是唯一把渲染、
    筛选、搜索、下载与导入串起来验证的端到端页面用例。

    **5. 何时更新或删除**
    - 更新：验证表结构、筛选语义或导出负载格式变化时，优先在本用例内同步；若审计建议的
      拆分落地，可把筛选/搜索独立成聚焦用例，但「页面负载 = 导出负载」这条约定必须保留。
    - 删除：仅当验证阶段被整体重做或导出改为其它通道时；删除前须把该一致性约定迁移到
      新入口用例。
    """

    tab = loaded_tab

    drive_to(tab, 1)
    tab._view_model.workflow.complete_overall_site_recognition(
        (sample_agent2_extraction(),)
    )
    tab._view_model.workflow.update_overall_site_orientation("P-N")
    tab._view_model._publish()
    tab._view_model.confirm_current_stage()
    # The workspace review gate requires every classified layout page to have
    # an element result with a Node before Agent3 can be confirmed.  The shared
    # sample tree describes pages 12/13, so add a page-1 result for this fixture.
    page = ElementPageResult(
        1,
        "INV1",
        1000,
        1000,
        detections=(
            ElementDetection(
                "node-1", "Node", 0.9, BoundingBox(10, 10, 200, 200), 1, label="Node1"
            ),
        ),
    )
    tab._view_model.workflow.complete_element_recognition(
        ElementRecognitionResult(
            reviewed_tree=sample_agent3_reviewed_tree(), pages=(page,)
        )
    )
    tab._view_model._publish()
    QTest.mouseClick(
        tab.element_recognition_page.confirm_button,
        Qt.MouseButton.LeftButton,
    )

    for _ in range(1000):
        QApplication.processEvents()
        if tab._view_model.workflow.snapshot.validation_report is not None:
            break
        QTest.qWait(10)
    assert tab._view_model.workflow.snapshot.validation_report is not None
    # The adapter coalesces workspace events on a 50 ms timer; let the badge
    # state catch up with the completed validation report.
    QTest.qWait(100)
    QApplication.processEvents()

    page = tab.validation_page
    report = tab._view_model.workflow.snapshot.validation_report

    def column_index(table, label: str) -> int:
        for column in range(table.columnCount()):
            if table.horizontalHeaderItem(column).text() == label:
                return column
        raise AssertionError(f"Missing table column: {label}")

    def assert_stretch_columns(table) -> None:
        header = table.horizontalHeader()
        for column in range(table.columnCount()):
            assert header.sectionResizeMode(column) == QHeaderView.ResizeMode.Stretch

    assert tab.current_stage == 3
    assert tab._stage_badges[3].text() == "result ready"
    assert page._ocr_table.rowCount() == len(report.tracker_totals)
    assert page._ocr_table.item(0, 1).text() == report.tracker_totals[0].fields[0].value
    ocr_total_item = page._ocr_table.item(0, page._ocr_table.columnCount() - 1)
    assert not ocr_total_item.font().bold()
    # The total uses the accent colour, distinct from plain cell text.
    assert (
        ocr_total_item.foreground().color()
        != page._ocr_table.item(0, 0).foreground().color()
    )
    assert page._inv_table.rowCount() == len(report.inv_comparisons)
    assert page._tracker_table.rowCount() == len(report.tracker_comparisons)
    inv_headers = [
        page._inv_table.horizontalHeaderItem(column).text()
        for column in range(page._inv_table.columnCount())
    ]
    assert "9-string total" in inv_headers
    assert "13-string total" in inv_headers
    assert page._inv_table.item(0, 0).text() == "INV1"
    assert page._inv_table.item(0, column_index(page._inv_table, "Page")).text() == "P12"
    assert page._inv_table.item(0, column_index(page._inv_table, "Total String")).text() == "125"
    inv_diff_item = page._inv_table.item(
        0,
        column_index(page._inv_table, "Diff"),
    )
    assert inv_diff_item.text() == "+3"
    assert not inv_diff_item.font().bold()
    assert page._node_table.rowCount() == len(report.inv_comparisons[0].nodes)
    assert page._node_table.item(0, column_index(page._node_table, "Total String")).text() == "71"
    assert page._node_table.item(0, column_index(page._node_table, "Diff")).text() == "+3"
    assert page._filter_buttons["all"].isChecked()
    assert page._filter_buttons["mismatch"].text().startswith("\u2022 ")
    assert page._filter_buttons["passed"].text().startswith("\u2022 ")
    assert page._download_button.text() == "Download"
    assert page._download_button.isEnabled()
    assert page._import_button.text() == "Import to Count"
    assert page._import_button.isEnabled()
    assert page._inv_search.placeholderText() == "Search INV..."
    assert page._inv_search.isClearButtonEnabled()
    assert_stretch_columns(page._ocr_table)
    assert_stretch_columns(page._inv_table)
    assert_stretch_columns(page._node_table)
    assert_stretch_columns(page._tracker_table)
    for table in (page._ocr_table, page._inv_table, page._node_table, page._tracker_table):
        assert table.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        # Every row keeps the compact default height; none is expanded.
        default_height = table.verticalHeader().defaultSectionSize()
        for row in range(table.rowCount()):
            assert table.rowHeight(row) == default_height
    for button in page._filter_buttons.values():
        # The pill is at least wide enough for its own label.
        assert (
            button.minimumWidth()
            >= button.fontMetrics().horizontalAdvance(button.text())
        )

    final_payload = page.final_export_payload()
    assert final_payload["invs"][0]["nodes"][0]["rows"][0]["racking_entries"][0] == {
        "rackings": "3N",
        "offset": {"length_str": "12str"},
    }
    target_json = tmp_path / "drawing_20250909_112233.json"
    fixed_now = datetime(2025, 9, 9, 11, 22, 33)
    with patch(
        "count_and_design.gui.views.ai_statistics.pages.validation."
        "QFileDialog.getSaveFileName",
        return_value=(str(target_json), "JSON Files (*.json)"),
    ) as save_dialog, patch(
        "count_and_design.gui.views.ai_statistics.pages.validation.datetime"
    ) as datetime_module:
        datetime_module.now.return_value = fixed_now
        datetime_module.side_effect = lambda *args, **kwargs: datetime(*args, **kwargs)
        with patch(
            "count_and_design.gui.views.ai_statistics.pages.validation."
            "QMessageBox.information",
        ) as info_message:
            QTest.mouseClick(page._download_button, Qt.MouseButton.LeftButton)
    assert save_dialog.call_args.args[2] == "drawing_20250909_112233.json"
    assert json.loads(target_json.read_text(encoding="utf-8")) == final_payload
    info_message.assert_called_once()

    imported_payloads = []
    page.import_to_count_requested.connect(imported_payloads.append)
    QTest.mouseClick(page._import_button, Qt.MouseButton.LeftButton)
    assert imported_payloads == [final_payload]

    QTest.mouseClick(page._filter_buttons["mismatch"], Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert page._filter_buttons["mismatch"].isChecked()
    assert page._inv_table.rowCount() == 1
    assert page._inv_table.item(0, 0).text() == "INV1"
    assert page._node_table.rowCount() == len(report.inv_comparisons[0].nodes)

    QTest.mouseClick(page._filter_buttons["passed"], Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert page._filter_buttons["passed"].isChecked()
    assert page._inv_table.rowCount() == 1
    assert page._inv_table.item(0, 0).text() == "INV2"
    assert page._node_table.item(0, column_index(page._node_table, "Diff")).text() == "0"

    QTest.mouseClick(page._filter_buttons["all"], Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert page._filter_buttons["all"].isChecked()
    assert page._inv_table.rowCount() == len(report.inv_comparisons)

    page._inv_search.setText("INV2")
    QApplication.processEvents()

    assert page._inv_table.rowCount() == 1
    assert page._inv_table.item(0, 0).text() == "INV2"
    assert page._node_table.item(0, column_index(page._node_table, "Total String")).text() == "72"

    page._inv_search.clear()
    QApplication.processEvents()

    assert page._inv_table.rowCount() == len(report.inv_comparisons)

    inv_height = page._inv_table.height()
    node_height = page._node_table.height()
    inv_row_heights = [
        page._inv_table.rowHeight(row)
        for row in range(page._inv_table.rowCount())
    ]
    node_row_heights = [
        page._node_table.rowHeight(row)
        for row in range(page._node_table.rowCount())
    ]

    tab.set_current_stage(2)
    QApplication.processEvents()
    tab.set_current_stage(3)
    QApplication.processEvents()

    assert page._inv_table.height() == inv_height
    assert page._node_table.height() == node_height
    assert [
        page._inv_table.rowHeight(row)
        for row in range(page._inv_table.rowCount())
    ] == inv_row_heights
    assert [
        page._node_table.rowHeight(row)
        for row in range(page._node_table.rowCount())
    ] == node_row_heights

    page._inv_table.selectRow(1)
    QApplication.processEvents()

    assert page._node_table.item(0, 0).text() == "Node1"
    assert page._node_table.item(0, column_index(page._node_table, "Total String")).text() == "72"
    assert page._node_table.item(0, column_index(page._node_table, "Diff")).text() == "0"

    tab.close()


def _agent4_navigation_result() -> ElementRecognitionResult:
    def page_result(
        page_number: int,
        inv_name: str,
        node_ids: tuple[str, ...],
    ) -> ElementPageResult:
        return ElementPageResult(
            page_number=page_number,
            inv_name=inv_name,
            image_width=100,
            image_height=100,
            detections=tuple(
                ElementDetection(
                    node_id,
                    "Node",
                    0.9,
                    BoundingBox(0, 0, 100, 100),
                    page_number,
                )
                for node_id in node_ids
            ),
        )

    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(
                InvDraft(
                    name="INV1",
                    page=12,
                    recognition_id="p12:inv",
                    nodes=(
                        NodeDraft(
                            name="Node1",
                            recognition_id="p12:node:1",
                            ocr_string_count=9,
                            has_ocr_string_count=True,
                            tracker_counts=(TrackerQuantity("9-string", 1),),
                        ),
                    ),
                ),
                InvDraft(
                    name="INV2",
                    page=13,
                    recognition_id="p13:inv",
                    nodes=(
                        NodeDraft(
                            name="Node1",
                            recognition_id="p13:node:1",
                            ocr_string_count=18,
                            has_ocr_string_count=True,
                            tracker_counts=(TrackerQuantity("9-string", 2),),
                        ),
                        # The duplicate name proves navigation relies on the
                        # Agent3 entity link instead of the first name match.
                        NodeDraft(
                            name="Node1",
                            recognition_id="p13:node:2",
                            ocr_string_count=27,
                            has_ocr_string_count=True,
                            tracker_counts=(TrackerQuantity("9-string", 3),),
                        ),
                    ),
                ),
            ),
        ),
        pages=(
            page_result(12, "INV1", ("p12:node:1",)),
            page_result(13, "INV2", ("p13:node:1", "p13:node:2")),
        ),
    )


def _drive_tab_to_agent4(
    tab: AIStatisticsTab,
    result: ElementRecognitionResult,
) -> None:
    workflow = tab._view_model.workflow
    workflow.load_pdf("drawing.pdf", page_count=2)
    workflow.run_page_classification()
    workflow.confirm_current_stage()
    workflow.complete_overall_site_recognition((sample_agent2_extraction(),))
    workflow.update_overall_site_orientation("P-N")
    workflow.confirm_current_stage()
    workflow.complete_element_recognition(result)
    workflow.confirm_current_stage()
    tab._view_model._publish()
    QApplication.processEvents()


@pytest.mark.integration
def test_validation_double_click_emits_row_comparisons(qapp) -> None:
    """双击验证页的 INV 行或节点行，必须发出该行对应的比对对象。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/validation.py 的交互
    约定：双击 INV 表某行发出该行的 INV 比对，双击节点明细某行发出该行的节点比对，行与
    对象的对应关系以当前可见行为准。该信号是「跳回 Agent3 修正差异」的触发点。

    **2. 必要性（出错时的后果）**
    用户在验证页看到不一致后要回到图纸上修正。若发出的不是被双击的那一行，用户会被带到
    另一条 INV 或节点上，在一处本来正确的地方反复修改，而真正的差异始终没被处理；若信号
    根本不发出，用户只能凭记忆手动翻页查找，效率极低且容易改错对象。

    **3. 回归背景**
    非回归用例。证据：双击跳转能力由 cb3229d「fix: 易用性改进，允许用户双击Agent4中的行
    跳转到Agent3中对应页面和Node，允许用户右键消除issue」引入；本用例在后续的
    ec0171e「fix: 测试性能改进」中补入，用事件方式覆盖该触发点。未定位到针对该信号的
    独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的三个 Agent4 跳转用例消费这一信号，覆盖跳转后落点是否正确（下游）；本用例只
    验证信号与行的对应关系。tests/test_ai_statistics_workflow.py 的实体链接用例覆盖
    比对对象自身携带的定位信息，不涉及界面双击。

    **5. 何时更新或删除**
    - 更新：表格增删列或行过滤语义变化时，确认行到对象的映射仍然正确并同步调整。
    - 删除：仅当跳转交互改为右键菜单或按钮时；删除前应把「触发对象必须是被操作的那一行」
      迁移到新交互用例。
    """

    page = ValidationPage()
    node = ValidationNodeComparison(
        inv_name="INV1",
        node_name="Node1",
        recognition_id="p12:node:1",
        calculated_total=120,
        ocr_total=120,
    )
    inv = ValidationInvComparison(
        inv_name="INV1",
        page=12,
        recognition_id="p12:inv",
        node_count=1,
        calculated_total=120,
        ocr_total=120,
        nodes=(node,),
    )
    page.set_report(ValidationReport(inv_comparisons=(inv,)))
    page.resize(900, 700)
    page.show()
    QApplication.processEvents()

    inv_rows: list[ValidationInvComparison] = []
    node_rows: list[ValidationNodeComparison] = []
    page.inv_activated.connect(inv_rows.append)
    page.node_activated.connect(node_rows.append)

    _double_click_row(page._inv_table, 0)
    QApplication.processEvents()
    _double_click_row(page._node_table, 0)
    QApplication.processEvents()

    assert inv_rows == [inv]
    assert node_rows == [node]
    page.close()


@pytest.mark.integration
def test_agent4_double_click_returns_to_agent3_inv_page(qapp) -> None:
    """双击验证页的 INV 行，必须回到 Agent3 并定位到该 INV 所在的图纸页。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 的返回导航约定：双击 INV
    比对行后切回元素识别阶段，图纸页切换到该 INV 所在页，左侧结构树选中对应 INV。用户
    据此前去修正不一致。

    **2. 必要性（出错时的后果）**
    若只切回阶段却没有切到正确图纸页，用户会在错误页面上找该 INV，找不到而误判数据错误；
    若结构树没有选中目标 INV，用户需要在一棵可能上百节点的树里手动检索，跳转功能形同
    虚设。

    **3. 回归背景**
    非回归用例。证据：该跳转由 cb3229d「fix: 易用性改进，允许用户双击Agent4中的行跳转
    到Agent3中对应页面和Node，允许用户右键消除issue」引入；本用例在 ec0171e「fix: 测试
    性能改进」中补入。未定位到针对该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的节点跳转与仅表格行跳转用例覆盖另外两种落点（同名节点、无结构节点）；
    本用例依赖的前置信号由同文件的「验证页双击发出比对对象」用例保护；
    tests/test_agent3_workflow_ui.py 覆盖 Agent3 自身的页面切换，但不覆盖从验证页跳回。

    **5. 何时更新或删除**
    - 更新：阶段索引或 Agent3 定位接口变化时同步更新。
    - 删除：仅当验证页不再提供跳转时；删除前应把「差异必须能一键定位到源图纸」这条约定
      迁移到新的排查入口用例。
    """

    tab = _fake_tab()
    _drive_tab_to_agent4(tab, _agent4_navigation_result())

    assert tab.current_stage == 3
    agent3 = tab.element_recognition_page
    # Agent3 starts on page 12; activating INV2 must land on page 13.
    assert agent3.page_combo.currentData() == 12

    _double_click_row(tab.validation_page._inv_table, 1)
    QApplication.processEvents()

    assert tab.current_stage == 2
    assert agent3.page_combo.currentData() == 13
    assert agent3.structure_tree.currentItem().text(0) == "INV2"
    tab.close()


@pytest.mark.integration
def test_agent4_double_click_returns_to_agent3_node(qapp) -> None:
    """双击节点明细行，必须按实体链接定位到 Agent3 中那一个节点，而非同名节点。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 的节点导航约定：双击节点
    比对行后切回元素识别阶段、切到该节点所在页，并在结构树中选中被双击的那一个节点；
    即使同一 INV 下存在多个同名节点，也要选中正确的那一个。

    **2. 必要性（出错时的后果）**
    同名节点在同一 INV 中很常见（例如多页重复的节点名）。若定位退化为按名称取第一个
    匹配，用户会反复修改错误节点，真正的差异节点始终未改；在用户看来，改完数据后差异
    依然存在，进而怀疑整套校验结果不可信。

    **3. 回归背景**
    非回归用例。证据：跳转能力由 cb3229d「fix: 易用性改进，允许用户双击Agent4中的行
    跳转到Agent3中对应页面和Node，允许用户右键消除issue」引入，本用例在 ec0171e
    「fix: 测试性能改进」中补入；工作流侧实体链接由 tests/test_ai_statistics_workflow.py
    的用例保护。未定位到针对该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的 INV 跳转与仅表格行跳转用例覆盖其它落点；tests/test_ai_statistics_workflow.py
    的实体链接用例确保比对对象携带定位信息（上游）；tests/test_agent3_workflow_ui.py
    覆盖 Agent3 树选中行为本身。本用例专门锁定「同名节点必须按实体区分」。

    **5. 何时更新或删除**
    - 更新：若节点命名规则改变或实体标识被替换，验证定位仍能区分同名节点并同步调整。
    - 删除：仅当验证页不再提供节点级跳转时；删除前应把「同名节点不得混淆」迁移到新的
      定位用例。
    """

    tab = _fake_tab()
    _drive_tab_to_agent4(tab, _agent4_navigation_result())

    page = tab.validation_page
    assert page._inv_table.rowCount() == 2
    page._inv_table.selectRow(1)
    QApplication.processEvents()
    assert page._node_table.rowCount() == 2

    agent3 = tab.element_recognition_page
    inv2_item = agent3.structure_tree.topLevelItem(1)
    _double_click_row(page._node_table, 1)
    QApplication.processEvents()

    assert tab.current_stage == 2
    assert agent3.page_combo.currentData() == 13
    # Both INV2 Nodes share the name "Node1"; the entity link must pick the
    # activated row, not the first name match.
    assert agent3.structure_tree.currentItem() is inv2_item.child(1)
    tab.close()


@pytest.mark.integration
def test_agent4_table_only_row_opens_source_page(qapp) -> None:
    """只存在于 OCR 表格、没有结构节点的行，双击后仍要打开其来源图纸页。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 的节点跳转兜底约定：节点
    明细里既有结构节点，也有识别到、但 YOLO 未建出结构节点的表格行；双击后者时无法选中
    树节点，但仍要切到产生该表格行的图纸页。用户据此查看被漏建的节点在原图上的位置。

    **2. 必要性（出错时的后果）**
    这些表格行恰恰是识别遗漏的证据，也是用户最需要核对的对象。若没有页码兜底，双击这类
    行可能毫无反应或跳到默认页，用户无法在原图上确认该行是否真实存在，Agent4 报出的差异
    就成了无法解释的悬案，最终可能导致误判为 OCR 错误而直接忽略。

    **3. 回归背景**
    回归用例（无 regression 标记，但锁定已修复缺陷）。缺陷与修复见 5cad0ea
    「fix: 修复未将OCR识别表格中的Node完整传到Agent4的问题」：修复前 OCR 表格里、
    没有对应结构节点的行没有完整传到 Agent4，用户在验证页看不到这些行；该提交把它们
    带入比对并在节点明细中作为并集展示，同时加入本用例。

    **4. 与其他测试的关系**
    tests/test_ai_statistics_workflow.py 的「只表格节点的保留」与「表格行与结构节点的
    并集」用例覆盖领域层（上游，确保这些行确实进入比对）；同文件的节点跳转用例覆盖有
    结构节点时的定位。本用例是「无结构节点的表格行也能打开来源页」的唯一保护。

    **5. 何时更新或删除**
    - 更新：节点比对对象来源信息的结构变化时同步更新；保留「表格行必须能定位到来源页」
      这条约定。
    - 删除：仅当 Agent4 不再包含无结构节点的表格行时；删除前需确认该场景已被其它用例
      覆盖，或确认产品放弃这条排查路径。
    """

    tab = _fake_tab()
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(
                InvDraft(
                    name="INV1",
                    page=12,
                    recognition_id="p12:inv",
                    nodes=(
                        NodeDraft(
                            name="CBX-01",
                            recognition_id="p12:node:1",
                            ocr_string_count=88,
                            has_ocr_string_count=True,
                            tracker_counts=(TrackerQuantity("11-string", 8),),
                        ),
                    ),
                ),
            ),
        ),
        pages=(
            ElementPageResult(
                page_number=12,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                table_rows=(
                    NodeStringTableRow("CBX-01", 88),
                    NodeStringTableRow("CBX-02", 66),
                ),
            ),
        ),
    )
    _drive_tab_to_agent4(tab, result)

    page = tab.validation_page
    page._inv_table.selectRow(0)
    QApplication.processEvents()
    # Node Details shows the union: the structure Node plus the table row
    # YOLO missed, which has no structure Node to select in Agent3.
    assert page._node_table.rowCount() == 2
    assert page._node_table.item(1, 0).text() == "CBX-02"

    _double_click_row(page._node_table, 1)
    QApplication.processEvents()

    assert tab.current_stage == 2
    assert tab.element_recognition_page.page_combo.currentData() == 12
    tab.close()


@pytest.mark.integration
def test_load_pdf_rejects_unsupported_file_type(qapp, tmp_path: Path) -> None:
    """非 PDF 文件必须被拒绝，标签页保持空状态且不记录任何图纸。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 与
    src/count_and_design/gui/views/ai_statistics/helpers/pdf_upload.py 的类型守卫
    约定：上传扩展名不是 .pdf 的文件时给出「不支持的文件类型」错误提示、返回失败，且
    PDF 路径仍为空、画布停留在空态。

    **2. 必要性（出错时的后果）**
    用户常把说明文档或导出的文本文件误拖进上传区。若类型守卫失效，程序会尝试把文本当作
    PDF 解析并报出难以理解的底层错误；若虽然提示了错误却仍把路径写进状态，后续运行会
    反复在无效文件上失败，用户不清楚到底哪个文件被记下了。

    **3. 回归背景**
    非回归用例。证据：上传校验由 50cb3ef「refactor: optimize framework」引入，
    14186cf「optimize: upload pdf window」重做了上传界面并保留该守卫。未定位到针对该
    行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的零字节与零页 PDF 用例覆盖另外两种拒绝路径；取消上传用例覆盖用户中止分支；
    三者共同构成上传入口的失败矩阵。tests/test_ai_statistics_agent1.py 只覆盖合法 PDF
    的识别，不涉及类型守卫。

    **5. 何时更新或删除**
    - 更新：支持的文件类型增加（例如允许图片）时同步改期望与提示。
    - 删除：仅当上传入口被替换时；删除前应把「非图纸文件不得进入流程」迁移到新入口用例。
    """

    text_path = tmp_path / "notes.txt"
    text_path.write_text("not a pdf", encoding="utf-8")
    tab = _fake_tab()

    with patch.object(tab, "_show_upload_error") as show_error:
        assert not tab.load_pdf(text_path)
        show_error.assert_called_once_with(PdfUploadError.UNSUPPORTED_FILE_TYPE)
    assert tab.pdf_path is None
    assert (
        tab._canvas_stack.currentIndex()
        == tab.page_classification_page.CANVAS_EMPTY
    )

    tab.close()


@pytest.mark.integration
def test_upload_cancel_returns_to_empty_state(qapp, tmp_path: Path) -> None:
    """取消上传后，标签页必须完全退回未加载状态并恢复上传按钮。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 的取消上传约定：上传进行
    中取消后，PDF 路径清空、画布回到空态、上传按钮可用、运行按钮不可用。

    **2. 必要性（出错时的后果）**
    用户上传大文件或选错文件时会中途取消。若取消后运行按钮仍然可用，用户可能在没有图纸
    的情况下点击运行并得到失败；若上传按钮没有恢复，用户无法重新选择文件，只能重启标签页。
    两者都会让用户以为程序进入了坏状态。

    **3. 回归背景**
    非回归用例。证据：上传对话框与取消流程由 14186cf「optimize: upload pdf window」
    重构，本用例与之同批加入；50cb3ef 的上传流程提供了字段基础。未定位到针对该行为的
    独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的加载成功、空状态与非 PDF 拒绝用例覆盖上传流程的其它分支；本用例是唯一覆盖
    「上传进行中取消」的用例，也是「取消后必须可再次上传」这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：上传交互改为后台队列或进度面板时同步调整触发方式，保留取消后的状态约定。
    - 删除：仅当上传不再可取消时；删除前应确认产品是否接受用户无法中止上传。
    """

    pdf_path = tmp_path / "drawing.pdf"
    _write_pdf(pdf_path)
    tab = _fake_tab()

    with patch.object(tab, "_open_upload_dialog"):
        assert tab._start_upload(pdf_path)
    tab._cancel_upload()

    assert tab.pdf_path is None
    assert (
        tab._canvas_stack.currentIndex()
        == tab.page_classification_page.CANVAS_EMPTY
    )
    assert tab._upload_button.isEnabled()
    assert not tab._run_button.isEnabled()

    tab.close()


@pytest.mark.integration
def test_classification_edit_updates_group_counts(loaded_tab: AIStatisticsTab) -> None:
    """在分类卡片上改动页面类型，必须同步更新分组统计并写回分类结果。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/classification.py 与
    src/count_and_design/gui/views/ai_statistics/tab.py 的编辑回写约定：修改某页的
    分类后，右侧分类统计随之变化，工作流中保存的分类结果也更新为新类型。用户纠正
    Agent1 的误判后，后续阶段按修正后的分类选取图纸。

    **2. 必要性（出错时的后果）**
    分类决定了哪些页面进入整体站点识别与元素识别。若界面改了下拉框但结果没有写回，用户
    以为已把误判的页面改回阵列布局，实际下游仍按原分类执行，遗漏或多算页面；若统计面板
    不更新，用户无法通过数字确认改动是否生效。

    **3. 回归背景**
    非回归用例。证据：分类结果页与卡片交互由 6e06988「feat: Implement Agent1 page
    classification with category vectors and PDF rendering」引入，本用例与之同批加入；
    未定位到针对编辑回写链路的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的分类页中文刷新用例覆盖文案与取值稳定，组合滚动用例覆盖误触防护，均不覆盖
    写回；tests/test_ai_statistics_agent1.py 覆盖识别引擎产出的分类（上游）。
    本用例是「人工改分类必须写回」这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：分类类型集合或统计口径变化时同步更新；保留「编辑必须同时更新统计与结果」。
    - 删除：仅当分类改为不可编辑或只读展示时；删除前应说明产品为何不再需要人工纠正。
    """

    tab = loaded_tab

    cards = tab.page_classification_page.findChildren(PageClassificationCard)
    assert len(cards) == 1
    assert not cards[0].findChild(QLabel, "pageThumbnail").pixmap().isNull()
    counts = tab.page_classification_page.counts_panel._value_labels
    assert counts[DrawingPageType.ARRAY_LAYOUT.value].text() == "1"
    assert counts[DrawingPageType.OTHER.value].text() == "0"

    cards[0].category_combo.setCurrentText(DrawingPageType.OTHER.value)
    QApplication.processEvents()

    assert counts[DrawingPageType.ARRAY_LAYOUT.value].text() == "0"
    assert counts[DrawingPageType.OTHER.value].text() == "1"
    result = tab._view_model.state.page_classification
    assert result.pages[0].page_type == DrawingPageType.OTHER.value

    tab.close()


@pytest.mark.integration
def test_agent2_ui_hides_redundant_missing_data_warnings(qapp) -> None:
    """只重复「数据缺失」的告警在界面上隐藏，但原始结果仍完整保留。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/info_recognition.py 的
    告警展示约定：当缺失的数据已经以空卡片等形式呈现时，与其重复的「未识别到某某表」
    类告警不再单列；与缺失无关的告警（例如组件列完整性提示）照常显示；底层结果对象里的
    告警列表保持原样。用户看到的是不重复、不误导的告警卡。

    **2. 必要性（出错时的后果）**
    若所有告警原样堆出，用户会被重复的「未找到」淹没，对真正需要处理的完整性告警产生
    疲劳而忽略；若过滤过宽，把完整性等实质告警一起吞掉，用户看不到表格列缺失导致的数据
    不完整风险，可能带着缺列的数据继续到导入环节。

    **3. 回归背景**
    非回归用例。证据：本用例与过滤逻辑由 d3e5285「feat: add support for positive east
    and west orientations in panel calculations and UI」一并引入（同一提交同时包含
    方向支持与该展示调整）。未定位到针对告警过滤的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的「结果排序」用例覆盖同一页面的列表组织；tests/test_agent2_overall_site.py
    里的多个用例覆盖产生这些告警的识别场景（上游）。本用例是「重复告警隐藏、实质告警
    保留」这条展示约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：告警文案或缺失判定方式变化时同步更新；新增应保留的告警类别时要补进本用例的
      输入数据，避免误过滤。
    - 删除：仅当告警不再在 Agent2 页展示时；删除前应把「实质告警不得被吞掉」迁移到新
      展示位置。
    """

    page = InfoRecognitionPage()
    warnings = (
        "SYSTEMS SPECIFICATIONS table is not visible in the provided crop; "
        "tracker_ocr_fields not extracted.",
        "No INV/PCS equipment identifier table visible in the provided crop.",
        "Tracker column completeness check: detected 2 columns but returned 1.",
    )
    result = OverallSiteExtraction(page_number=40, warnings=warnings)

    page.show_results({}, (result,), status="result ready")

    warning_labels = page.result_tree.findChildren(QLabel, "warningItem")
    assert [label.text() for label in warning_labels] == [
        "• Tracker column completeness check: detected 2 columns but returned 1."
    ]
    assert page._source_results[0].warnings == warnings
    page.close()


@pytest.mark.integration
def test_classification_combo_wheel_scrolls_results_without_changing_value(
    qapp,
) -> None:
    """在分类下拉框上滚轮，应滚动结果区而不是改动页面类型。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/widgets.py 中下拉框滚轮转发的约定，以及分类卡片
    对它的使用：指针停在下拉框上滚动时，滚动事件传给外层的分类结果区，页面类型保持
    不变。用户浏览大量分类结果时依赖它避免误改。

    **2. 必要性（出错时的后果）**
    分类结果区很长，用户习惯用滚轮快速浏览，而指针很容易掠过某个下拉框。若滚轮仍会改变
    下拉框取值，页面分类会在用户毫不知情的情况下被改掉，且没有撤销入口；这些误改会直接
    影响下游识别范围，属于最难排查的一类数据错误。

    **3. 回归背景**
    非回归用例。证据：滚轮转发行为由 010d4f3「feat: enhance scroll behavior for combo
    boxes and results display」引入，本用例与之同批加入；未定位到针对该行为的独立缺陷
    修复提交。

    **4. 与其他测试的关系**
    tests/test_agent3_workflow_ui.py 中「画布滚动条忽略滚轮导航」的用例处理的是同一类
    「滚轮误操作」问题，但控件与页面不同；同文件的分类编辑用例覆盖正常的取值改动路径。
    本用例是组合框滚轮防误改的唯一保护。

    **5. 何时更新或删除**
    - 更新：结果区改为其它滚动容器时同步调整断言；保留「滚轮浏览不得改变分类」这条
      约定。
    - 删除：仅当分类下拉框不再位于滚动区域内时；删除前应确认误改风险已消除。
    """

    page = PageClassificationPage(QPdfDocument())
    page.resize(900, 500)
    # Use actual overflowing cards rather than overriding the layout's minimum
    # height: the scroll content now follows the responsive layout constraints.
    page.show_result(PageClassificationResult(pages=tuple(
        PageClassification(n, DrawingPageType.ARRAY_LAYOUT.value) for n in range(1, 41))))
    page.show()
    QTest.qWait(1)
    try:
        combo = page.findChildren(PageClassificationCard)[0].category_combo
        scroll_bar = page.results_scroll.verticalScrollBar()
        assert scroll_bar.maximum() > 0
        initial_category = combo.currentText()
        initial_scroll = scroll_bar.value()
        _send_wheel(combo, -120)
        assert combo.currentText() == initial_category
        assert scroll_bar.value() > initial_scroll
    finally:
        page.close()


@pytest.mark.integration
def test_classification_core_content_retranslates_to_chinese(qapp) -> None:
    """分类页切到中文后，标题与统计区本地化，而分类取值保持稳定。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/classification.py 的
    多语言刷新约定：语言切换后画布标题、页码标签、置信度、分类统计与分组标题使用中文，
    分类下选项的显示名随语言变化，但保存的分类取值始终是稳定的类型标识，不会因翻译而
    改变。用户在中文环境下完成分类复核。

    **2. 必要性（出错时的后果）**
    分类取值是工作流与下游识别的依据。若刷新后用翻译后的显示名覆盖取值，Agent2/Agent3
    就无法按类型选取图纸，识别范围会全部落空；若页面文案不切换，中文用户在核对时只能
    对照英文分类名，容易看错类型。

    **3. 回归背景**
    非回归用例。证据：本用例由 b910fe5「feat: add translations and update classification
    page UI for better user experience」与分类页文案同批加入；未定位到针对该行为的独立
    缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_orientation_options_ui.py 覆盖方向选项在两处页面的文案一致性，
    tests/test_agent3_issue_i18n.py 覆盖 Agent3 侧多语言；同文件的 Agent2 复核页中文
    用例覆盖另一页面。本用例是「分类页多语言不改变取值」这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增界面文案时同步补充期望字符串；保留「显示名可翻译、取值不可变」这条约定。
    - 删除：仅当分类页改为不重建文案的刷新方式时；删除前应保留取值稳定的断言。
    """

    translations = TranslationManager.instance()
    previous_locale = translations.locale
    page = PageClassificationPage(QPdfDocument())
    try:
        page.show_result(
            PageClassificationResult(
                pages=(
                    PageClassification(
                        page_number=21,
                        page_type=DrawingPageType.ARRAY_LAYOUT.value,
                    ),
                )
            )
        )
        translations.locale = "zh_CN"
        page.retranslate()

        card = page.findChildren(PageClassificationCard)[0]
        assert page.canvas_title.text() == "页面分类预览"
        assert card.page_label.text() == "第 21 页"
        assert card.category_combo.currentText() == "Array Layout"
        assert card.category_combo.currentData() == "Array Layout"
        assert card.meta.text().startswith("置信度：")
        assert page.counts_panel.title_label.text() == "分类统计"
        assert (
            page.counts_panel._name_labels["Total Pages"].text()
            == "Total Pages"
        )
        assert (
            page.counts_panel._name_labels["Overall Layout"].text()
            == "Overall Layout"
        )
        assert page.counts_panel._name_labels["Other"].text() == "Other Pages"
        assert page.findChild(QLabel, "classificationGroupTitle").text() == (
            "Array Layout"
        )
    finally:
        translations.locale = previous_locale
        page.close()


class FlakyAgent1Provider:
    """Fails the first classify call, then behaves like a normal provider."""

    def __init__(self) -> None:
        self.call_count = 0
        self._success = OverallPageProvider()

    def classify(self, *args, **kwargs):
        self.call_count += 1
        if self.call_count == 1:
            raise Agent1ProviderError("embedding endpoint failed")
        return self._success.classify(*args, **kwargs)


class BlockingCancellableAgent1Provider:
    """Report progress, then block until the test releases it to cancel."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def classify(
        self,
        _pdf_path,
        page_count,
        *,
        on_progress=None,
        is_cancelled=None,
    ):
        if on_progress is not None:
            on_progress(0, page_count)
        self.started.set()
        # No sleep loop: the test controls exactly when the worker wakes up,
        # and the interruption flag is already set when it does.
        self.release.wait(timeout=5.0)
        if is_cancelled is not None and is_cancelled():
            raise Agent1Cancelled("cancelled")
        raise AssertionError("Provider should have been cancelled")


@pytest.mark.integration
def test_agent1_failure_is_shown_and_can_be_retried(qapp, tmp_path: Path) -> None:
    """Agent1 首次失败要提示并保留错误信息，再次运行必须真正重新识别。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 与视图模型的失败处理约定：
    分类失败时第一阶段徽章显示「失败」、运行按钮恢复可用、错误信息被记录到状态并弹出
    警告；再次点击运行会真正重新调用识别，成功后回到「结果就绪」并允许确认。

    **2. 必要性（出错时的后果）**
    嵌入服务或网络偶发失败时，用户需要低成本重试。若失败后不恢复可运行状态，用户只能
    重启并重传图纸；若重试只是把徽章改回就绪而没有重新识别，用户会确认一份空的分类，
    后续阶段全部落空。

    **3. 回归背景**
    非回归用例。证据：本用例由 6e06988「feat: Implement Agent1 page classification with
    category vectors and PDF rendering」随分类阶段引入；工作流层的失败与重试由
    tests/test_ai_statistics_workflow.py 的用例覆盖。审计报告指出原用例的替身永远抛错、
    从未真正验证重试，整改后改为「先失败后成功」的替身并断言第二次确实重新识别，因此本
    用例现有断言强度高于其引入时。未定位到针对该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的 Agent2 失败重试用例是第二阶段上的同类保护；tests/test_ai_statistics_agent1.py
    覆盖识别引擎自身的错误与取消（上游）；tests/test_ai_statistics_workflow.py 覆盖
    工作流的失败记录。本用例断言的是「失败 → 提示 → 真正重试成功」的界面闭环。

    **5. 何时更新或删除**
    - 更新：错误提示方式或失败状态文案变化时同步更新；保留「失败后可再次运行且真的会
      重新识别」这条约定。
    - 删除：仅当重试入口被移除时；删除前应把重试约定迁移到新入口用例。
    """

    provider = FlakyAgent1Provider()
    tab = _make_tab(provider)
    _load_pdf(tab, tmp_path / "drawing.pdf")
    with patch(
        "count_and_design.gui.views.ai_statistics.tab.QMessageBox.warning"
    ) as warning:
        _run_agent1(tab)
        QApplication.processEvents()

    assert provider.call_count == 1
    assert tab._stage_badges[0].text() == "failed"
    assert tab._run_button.isEnabled()
    assert tab._view_model.state.error_message == "embedding endpoint failed"
    warning.assert_called_once()

    # The retry must actually re-run the provider and reach a ready result.
    _run_agent1(tab)
    QApplication.processEvents()

    assert provider.call_count == 2
    assert tab._stage_badges[0].text() == "result ready"
    assert tab.page_classification_page.confirm_button.isEnabled()
    tab.close()


@pytest.mark.integration
def test_agent1_background_task_exposes_progress_and_cancel(
    qapp,
    tmp_path: Path,
) -> None:
    """Agent1 运行中要显示进度与取消入口，取消后回到等待状态。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/tab.py 与视图模型的运行态约定：
    分类在后台进行时进度条与取消按钮可见；用户点击取消后，第一阶段徽章回到「等待」、
    运行按钮恢复可用、进度条隐藏。用户不必等待一次可能很长的整册渲染与嵌入。

    **2. 必要性（出错时的后果）**
    大图纸的分类需要渲染并计算大量页面特征，耗时可达数十秒。若没有取消入口，用户选错
    图纸后只能等它跑完或强退；若取消后界面没有复位，运行按钮一直灰着，用户无法重新
    选择文件继续工作。

    **3. 回归背景**
    非回归用例。证据：本用例由 6e06988「feat: Implement Agent1 page classification with
    category vectors and PDF rendering」随后台识别与取消能力引入；
    tests/test_ai_statistics_agent1.py 另覆盖识别引擎的取消传播（上游）。未定位到针对
    该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的 Agent2 取消用例是同一交互在第二阶段的保护；tests/test_ai_statistics_agent1.py
    的「并发分类传播取消」用例在引擎层验证取消标志；本用例断言界面上的进度与取消可见性
    以及取消后的复位。

    **5. 何时更新或删除**
    - 更新：进度控件或取消按钮位置变化时同步更新。
    - 删除：仅当 Agent1 改为同步执行或取消入口被移除时；删除前应说明产品是否接受不可
      中止的长任务。
    """

    provider = BlockingCancellableAgent1Provider()
    tab = _make_tab(provider)
    _load_pdf(tab, tmp_path / "drawing.pdf")
    tab.show()

    QTest.mouseClick(tab._run_button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert tab._view_model.state.classification_running
    assert tab._agent1_progress.isVisible()
    assert tab._cancel_ai_button.isVisible()
    assert provider.started.wait(timeout=5.0)

    QTest.mouseClick(tab._cancel_ai_button, Qt.MouseButton.LeftButton)
    provider.release.set()
    _wait_for_agent1(tab)
    QApplication.processEvents()

    assert tab._stage_badges[0].text() == "waiting"
    assert tab._run_button.isEnabled()
    assert not tab._agent1_progress.isVisible()
    tab.close()


@pytest.mark.integration
def test_agent1_reclassification_reuses_cards_and_preserves_scroll(qapp, tmp_path):
    array = DrawingPageType.ARRAY_LAYOUT.value
    other = DrawingPageType.OTHER.value
    result = PageClassificationResult(
        pages=tuple(PageClassification(number, array) for number in range(1, 81)),
        thumbnails=dict.fromkeys(range(1, 81), placeholder_thumbnail_png()),
    )
    provider = Mock()
    provider.classify.return_value = result
    workflow = AIStatisticsWorkflow(provider)
    workflow.load_pdf(tmp_path / "drawing.pdf", 80)
    workflow.run_page_classification()
    view_model, tab, _workspace, _gateway, _review = make_gui(workflow, tmp_path / "review")
    try:
        view_model._publish()
        tab.resize(1100, 650)
        tab.show()
        qapp.processEvents()
        page = tab.page_classification_page
        before = page.findChildren(PageClassificationCard)
        assert len(before) == 80
        edited = next(card for card in before if card.page_number == 40)
        original_grid = edited.parentWidget()
        scrollbar = page.results_scroll.verticalScrollBar()
        assert scrollbar.maximum() > 0
        scrollbar.setValue(scrollbar.maximum() // 2)
        position = scrollbar.value()
        assert position > 0

        with patch.object(page, "_render_thumbnail", wraps=page._render_thumbnail) as render:
            edited.category_combo.setCurrentIndex(edited.category_combo.findData(other))
            qapp.processEvents()
            assert view_model.state.page_classification.pages[39].page_type == other
            assert edited.parentWidget() is not original_grid
            assert edited.isVisible()
            assert page.counts_panel._value_labels[other].text() == "1"
            assert scrollbar.value() == position

            # A view-model edit is projected through the same card, including the
            # transition back to an empty Other group.
            view_model.update_page_classification(40, array)
            qapp.processEvents()
            assert edited.parentWidget() is original_grid
            assert edited.category_combo.currentData() == array
            assert page.counts_panel._value_labels[other].text() == "0"
            assert scrollbar.value() == position
            assert set(page.findChildren(PageClassificationCard)) == set(before)
            render.assert_not_called()
    finally:
        tab.close()


@pytest.mark.integration
def test_clicking_thumbnail_opens_maximized_zoomable_preview(
    loaded_tab: AIStatisticsTab,
) -> None:
    """点击分类卡片缩略图，必须打开最大化且可缩放的页面预览。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/classification.py 的预览
    约定：点击缩略图以最大化打开预览，滚轮缩放，左键拖动。用户
    据此在判断分类前看清图纸内容。

    **2. 必要性（出错时的后果）**
    缩略图分辨率有限，阵列布局与整体布局在小图上看不出差别。若预览无法打开或不能放大，
    用户只能凭缩略图猜测页面类型，误分类会直接改变下游识别范围；若预览没有最大化，宽幅
    图纸在小窗口中仍看不清细节，功能价值大打折扣。

    **3. 回归背景**
    非回归用例。证据：页面预览由 f4bbc1c「feat: Add page preview functionality with
    zoom controls and responsive card layout」引入，本用例与之同批加入；未定位到针对
    该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的网格重排用例覆盖卡片布局；Agent2 复核页也有独立的页面预览（不同组件），由
    「Agent2 运行并展示整体结果」用例覆盖。本用例是分类页预览「最大化 + 可缩放」这条
    约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：预览窗口的打开方式或缩放控件变化时同步更新；保留「必须能放大看清细节」。
    - 删除：仅当缩略图点击改为其它交互时；删除前应把放大查看约定迁移到新交互用例。
    """

    tab = loaded_tab

    result = tab._view_model.state.page_classification
    image = result.thumbnails[1]
    captured = []

    def capture_dialog(dialog):
        captured.append(dialog)
        dialog.show()
        QApplication.processEvents()
        assert not dialog.findChildren(QPushButton)
        _assert_preview_gestures(dialog.canvas)
        dialog.hide()
        return 0

    card = tab.page_classification_page.findChildren(
        PageClassificationCard
    )[0]
    thumbnail = card.findChild(QLabel, "pageThumbnail")
    with patch(
        "count_and_design.gui.views.ai_statistics.pages.classification."
        "render_pdf_page_with_thumbnail",
        return_value=(image, image),
    ), patch.object(PagePreviewDialog, "exec", capture_dialog):
        QTest.mouseClick(thumbnail, Qt.MouseButton.LeftButton)

    assert len(captured) == 1
    assert (
        captured[0].windowState()
        & Qt.WindowState.WindowMaximized
    )
    tab.close()


@pytest.mark.integration
@pytest.mark.parametrize("blocked", [True, False])
def test_repair_failure_is_one_nonmodal_notice(loaded_tab, blocked):
    vm = loaded_tab._view_model
    result = {"error": "Repair blocked", "blocked_batches": [{"page_numbers": [17]}, {"page_numbers": [18]}],
              "blocked_batch": {"page_numbers": [18]}} if blocked else None
    status = Mock(operation_id="repair-test", kind="repair_plan", status="failed", error="Repair failed")
    notices, errors = [], []
    vm.repair_plan_paused.connect(notices.append)
    vm.operation_failed.connect(errors.append)
    window = Mock()
    with (
        patch.object(vm, "_job_snapshot", return_value=[status]),
        patch.object(vm, "_job_result", return_value=result),
        patch.object(loaded_tab, "window", return_value=window),
        patch("count_and_design.gui.views.ai_statistics.tab.QMessageBox.warning") as dialog,
    ):
        vm._report_job_outcomes()
        vm._report_job_outcomes()
        assert len(notices) == 1
        assert not errors
        dialog.assert_not_called()
        window.show_status_notice.assert_called_once()
        if blocked:
            assert "17, 18" in window.show_status_notice.call_args.args[0]


@pytest.mark.integration
def test_recognition_failure_still_reports_error(loaded_tab):
    vm = loaded_tab._view_model
    with patch("count_and_design.gui.views.ai_statistics.tab.QMessageBox.warning") as dialog:
        vm._report_job_terminal("agent3-test", Mock(kind="agent3", status="failed", error="Recognition failed"))
        dialog.assert_called_once()


@pytest.mark.integration
def test_classification_edit_preserves_neighboring_pages_in_view(qapp, tmp_path):
    page = PageClassificationPage(QPdfDocument())
    page.resize(1180, 700)
    result = PageClassificationResult(pages=tuple(
        PageClassification(n, "Array Layout" if n < 5 else "Other") for n in range(1, 91)))
    page.show_result(result, tmp_path / "drawing.pdf")
    page.show()
    try:
        QApplication.processEvents()
        QApplication.processEvents()
        cards = {c.page_number: c for c in page.findChildren(PageClassificationCard) if c.isVisible()}
        page.results_scroll.ensureWidgetVisible(cards[50])
        QApplication.processEvents()
        for number in (50, 51):
            cards[number].category_combo.setFocus()
            candidates = [(c.mapTo(page.results_scroll.viewport(), QPoint()).y(), n)
                for n, c in cards.items() if n != number and c.isVisible()
                and c.mapTo(page.results_scroll.viewport(), QPoint()).y() + c.height() > 0]
            offset, anchor = min(candidates)
            result = replace(result, pages=tuple(replace(p, page_type="Array Layout")
                if p.page_number == number else p for p in result.pages))
            page.show_result(result, tmp_path / "drawing.pdf")
            # Responsive groups settle through queued resize/layout events.
            QTest.qWait(1)
            cards = {c.page_number: c for c in page.findChildren(PageClassificationCard) if c.isVisible()}
            assert page.results_scroll.verticalScrollBar().value() > 0
            assert abs(cards[anchor].mapTo(page.results_scroll.viewport(), QPoint()).y() - offset) <= 2
            assert cards[number].category_combo.currentData() == "Array Layout"
            assert cards[number].parentWidget().parentWidget().findChild(
                QLabel, "classificationGroupTitle").property("pageType") == "Array Layout"
        # A new drawing must not inherit the previous review position.
        page.show_empty()
        assert page._scroll_restore is None
        page.show_result(result, tmp_path / "another.pdf")
        QApplication.processEvents()
        assert page.results_scroll.verticalScrollBar().value() == 0
    finally:
        page.close()
