from __future__ import annotations

import re
from dataclasses import replace
from functools import partial
from unittest.mock import Mock

import pytest

from conftest import png_bytes
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QGraphicsPixmapItem,
    QLineEdit,
    QMessageBox,
)

from count_and_design.application.ai import BoundingBox
from count_and_design.application.ai_statistics import (
    AIStatisticsStage,
    AIStatisticsStageStatus,
    AIStatisticsWorkflow,
    Agent2ElementContract,
    Agent3Cancelled,
    ArrayLayoutPageInput,
    ElementDetection,
    ElementPageResult,
    ElementRecognitionRequest,
    ElementRecognitionResult,
    FakePageClassificationProvider,
    InvDraft,
    InvExpectedStringCount,
    InvOcrRow,
    InvStringCount,
    InvStringCountColumn,
    NumStrDetail,
    NodeDraft,
    NodeStringTableRow,
    OverallSiteExtraction,
    PanelOrientation,
    RackingEntryDraft,
    RecognitionIssue,
    RecognitionIssueLevel,
    RecognitionIssueStage,
    ReviewedTree,
    RowDraft,
    SourceReference,
    TrackerDefinition,
    TrackerFieldValue,
    TrackerOcrFields,
    TrackerQuantity,
)
from count_and_design.gui.views.ai_statistics.pages import (
    element_recognition as element_recognition_module,
)
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    DetectionCanvas,
    ElementRecognitionPage,
    IssueItemDelegate,
)
from count_and_design.gui.views.ai_statistics.pages.orientation_options import (
    PANEL_ORIENTATION_OPTIONS,
)
from count_and_design.i18n import TranslationManager, tr
from count_and_design.application.ai_statistics.element_recognition.issues import (
    format_issue_message,
)
from count_and_design.application.ai_statistics.models import ValidationReport
from support_workspace import make_gui


pytestmark = pytest.mark.integration


def test_switching_completed_stages_refreshes_once_without_rebuilding_report(tmp_path, monkeypatch):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    report = ValidationReport()
    workflow._snapshot = replace(
        workflow.snapshot,
        selected_stage=AIStatisticsStage.VALIDATION,
        active_stage=AIStatisticsStage.VALIDATION,
        furthest_stage=AIStatisticsStage.VALIDATION,
        stage_statuses=(AIStatisticsStageStatus.CONFIRMED,) * 3
        + (AIStatisticsStageStatus.RESULT_READY,),
        element_recognition_result=ElementRecognitionResult(reviewed_tree=ReviewedTree()),
        validation_report=report,
    )
    view_model, tab, _, _, _ = make_gui(workflow, tmp_path)
    try:
        view_model._publish()
        page = tab.validation_page
        set_report = Mock(wraps=page.set_report)
        populate_report = Mock(wraps=page._populate_report)
        monkeypatch.setattr(page, "set_report", set_report)
        monkeypatch.setattr(page, "_populate_report", populate_report)

        for stage in (2, 1, 2, 3):
            set_report.reset_mock()
            tab.set_current_stage(stage)
            assert tab._stage_stack.currentIndex() == stage
            set_report.assert_called_once_with(report)
        populate_report.assert_not_called()

        page.set_report(ValidationReport())
        populate_report.assert_called_once()
    finally:
        tab.close()


def _result() -> ElementRecognitionResult:
    node = NodeDraft(
        name="CBX01",
        recognition_id="p1:node:1",
        ocr_string_count=2,
        tracker_counts=(TrackerQuantity("2-string", 1),),
        rows=(RowDraft("Row1", recognition_id="p1:node:1:row:1"),),
    )
    issue = RecognitionIssue(
        code="unassigned_tracker",
        message="Tracker is outside every Node.",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=1,
        entity_id="p1:tracker:1",
    )
    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            project_name="draft",
            project_type="IBEX",
            invs=(
                InvDraft(
                    name="INV 1",
                    nodes=(node,),
                    recognition_id="p1:inv",
                ),
            ),
        ),
        equipment_family="CBX",
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV 1",
                image_width=100,
                image_height=100,
                detections=(
                    ElementDetection(
                        "p1:node:1",
                        "Node",
                        0.9,
                        BoundingBox(0, 0, 80, 80),
                        1,
                    ),
                    ElementDetection(
                        "p1:tracker:1",
                        "Tracker",
                        0.8,
                        BoundingBox(85, 85, 95, 95),
                        1,
                    ),
                ),
                issues=(issue,),
            ),
        ),
        issues=(issue,),
    )


class _FakeAgent3:
    def __init__(self, result: ElementRecognitionResult) -> None:
        self.result = result
        self.requests: list[ElementRecognitionRequest] = []

    def recognize(self, request, *, on_progress=None, is_cancelled=None):
        self.requests.append(request)
        if is_cancelled is not None and is_cancelled():
            raise Agent3Cancelled("cancelled")
        if on_progress is not None:
            on_progress(5, 5)
        return self.result


def _agent3_workflow(tmp_path) -> tuple[AIStatisticsWorkflow, _FakeAgent3]:
    fake = _FakeAgent3(_result())
    workflow = AIStatisticsWorkflow(
        FakePageClassificationProvider(),
        element_recognizer=fake,
    )
    workflow.load_pdf(tmp_path / "drawing.pdf", 1)
    classification = workflow.run_page_classification()
    workflow.complete_page_classification(
        replace(classification, page_images={1: b"agent1-high-resolution-png"})
    )
    workflow.confirm_current_stage()
    workflow.update_overall_site_orientation("P-N")
    workflow.confirm_current_stage()
    workflow.configure_element_recognition(
        (TrackerDefinition("2-string", 2, total_count=1, panel_label="Panel A"),),
        PanelOrientation.POSITIVE_NORTH,
    )
    return workflow, fake


def test_workflow_assembles_unmapped_agent1_pages_and_invalidates_agent4(
    tmp_path,
) -> None:
    """Agent3 请求必须装配 Agent1 的阵列图页面，并在评审改动后作废 Agent4 报告。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 工作流的两个
    对外约定：Agent3 识别哪几页，完全由 Agent1 确认后的阵列图页面决定，与 Agent2 是否
    把 INV 与页码对应起来无关，且每页都带上高分辨率图像；此外，Agent3 确认后生成的
    Agent4 校验报告在用户修改评审结构后必须失效，不能继续被导出或导入统计。

    **2. 必要性（出错时的后果）**
    页面装配决定"哪些图纸会被识别"：漏页或丢了图像，用户拿到的是缺页结构，统计串数随之
    少算。报告失效决定数据可信度：用户改了 INV 或结构后若旧报告仍在，界面依旧允许下载并
    导入按旧结构算出的校验结果，实际算量就会与图纸不符。

    **3. 回归背景**
    非回归用例：用例与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为单独提交的缺陷修复。相关的回归保护由
    ``tests/test_ai_statistics_workflow.py`` 中以 ``regression`` 标记的用例承担。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_review_edit_or_agent3_rerun_invalidates_stale_agent4_report``
    从 Agent2 评审与 Agent3 重跑两条路径覆盖"旧报告作废"；本用例补充 Agent1 页面装配，
    并走 Agent3 评审编辑这条下游路径，断言更完整（页面图像、阶段状态与报告一起检查）。
    重跑准入另由同文件的
    ``test_workflow_allows_agent3_rerun_after_confirmation`` 保护。

    **5. 何时更新或删除**
    - 更新：页面来源规则变化（允许手选页码、图像改为延迟加载）时，改写"页面编号与图像随
      请求下发"的观察方式；报告失效触发条件变化时同步调整阶段状态断言。
    - 删除：仅当 Agent3 不再从 Agent1 结果装配页面、或 Agent4 报告不再由 Agent3 评审
      派生时。删除前把"评审改动必须作废旧校验报告"迁移到新的校验入口用例。
    """
    workflow, fake = _agent3_workflow(tmp_path)

    result = workflow.run_element_recognition()
    assert fake.requests[0].pages[0].page_number == 1
    assert fake.requests[0].pages[0].png_bytes
    assert workflow.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) == (
        AIStatisticsStageStatus.RESULT_READY
    )
    workflow.confirm_current_stage()
    assert workflow.snapshot.validation_report is not None

    workflow.set_current_stage(AIStatisticsStage.ELEMENT_RECOGNITION.index)
    edited = replace(
        result.reviewed_tree,
        invs=(replace(result.reviewed_tree.invs[0], name="INV edited"),),
    )
    workflow.replace_element_review(edited)

    assert workflow.snapshot.validation_report is None
    assert workflow.snapshot.reviewed_tree.invs[0].name == "INV edited"
    assert workflow.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) == (
        AIStatisticsStageStatus.NEEDS_CONFIRM
    )
    assert workflow.status_for(AIStatisticsStage.VALIDATION) == (
        AIStatisticsStageStatus.WAITING
    )


@pytest.mark.regression
def test_workflow_allows_agent3_rerun_after_confirmation(tmp_path) -> None:
    """Regression: revisiting Agent2 and re-entering Agent3 must not crash.
    回归保护：确认过 Agent3 之后回到上一阶段、再确认进入 Agent3 时，必须允许重新识别，
    不能因为阶段处于"已确认"就把它当成正在运行。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 中 Agent3
    重跑准入的对外约定：只要没有正在进行的识别，处于"已确认"状态的 Agent3 也允许重新
    发起；同时锁定"确认 Agent3 后焦点进入 Agent4、回到信息识别再确认会重新回到 Agent3"
    的阶段流转。GUI 的自动重跑正是依赖这条准入规则。

    **2. 必要性（出错时的后果）**
    如果已确认状态被当成运行中，用户返回 Agent2 修正数据、再次进入 Agent3 时会被报错
    "Element Recognition is already running."，既无法重跑也无法确认，整条自动重跑流程
    卡死，用户只能重开页面或重启程序，已完成的 Agent1/Agent2 结果有丢失风险。

    **3. 回归背景**
    真实缺陷：重跑准入集合漏掉了"已确认"，因此在没有活动线程时也拒绝重跑。修复提交为
    ``7b70b73 fix: GUI显示面板安装方向与Agent2保持一致；恢复mineru_qwen.py``
    （2026-08-27），该提交把"已确认"补进允许重跑的状态集合并随提交加入本用例。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_review_edit_or_agent3_rerun_invalidates_stale_agent4_report``
    也覆盖 Agent3 重跑，但验证的是重跑后旧 Agent4 报告被作废；本用例验证的是重跑本身被
    允许且再次产出结果，二者是同一入口的两条断言，不可互相替代。

    **5. 何时更新或删除**
    - 更新：若将来禁止在已确认状态下重跑（例如必须显式点"重新识别"），需同步改写本用例
      的阶段流转与状态断言，并确认 GUI 自动重跑路径已相应调整。
    - 删除：仅当 Agent3 不再支持确认后重跑时。删除前应把"确认过也不能挡住合法重跑"这条
      准入约定迁移到新的重跑入口用例。
    """

    workflow, fake = _agent3_workflow(tmp_path)

    workflow.run_element_recognition()
    workflow.confirm_current_stage()
    assert workflow.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) == (
        AIStatisticsStageStatus.CONFIRMED
    )
    assert workflow.snapshot.selected_stage == AIStatisticsStage.VALIDATION

    workflow.set_current_stage(AIStatisticsStage.INFO_RECOGNITION.index)
    workflow.confirm_current_stage()
    assert workflow.snapshot.selected_stage == (
        AIStatisticsStage.ELEMENT_RECOGNITION
    )

    workflow.run_element_recognition()
    assert len(fake.requests) == 2
    assert workflow.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) == (
        AIStatisticsStageStatus.RESULT_READY
    )


def test_workflow_does_not_require_agent2_page_mapping(tmp_path) -> None:
    """Agent3 是否可运行只取决于 Agent1 的阵列图页，不要求 INV 与页码映射。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 的运行准入与
    请求装配约定：Agent2 只提供 tracker 定义、未做过 INV 级页面映射时，Agent3 仍应显示
    可运行并接受启动，请求里包含 Agent1 识别出的阵列图页码与图像。

    **2. 必要性（出错时的后果）**
    现实图纸常常是一张图上排布多个 INV，强行要求逐 INV 指定页码会让"开始识别"按钮在
    合法输入下保持禁用，用户会以为 Agent1 或 Agent2 的结果有问题，转而重跑上游甚至放弃
    使用该功能；即使按钮可用，若请求漏掉页码，识别结果就会缺页。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为的缺陷修复提交。

    **4. 何时更新或删除**
    - 更新：若将来 Agent3 需要用户显式确认逐个 INV 的页码，应改写本用例的可运行前置，
      并同步修改界面侧用例。
    - 删除：仅当工作流不再提供元素识别入口、或页面来源改为 Agent2 映射时。删除前把
      "没有映射也应能识别"迁移到新的准入用例。
    """
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 1)
    classification = workflow.run_page_classification()
    workflow.complete_page_classification(
        replace(classification, page_images={1: b"agent1-high-resolution-png"})
    )
    workflow.confirm_current_stage()
    workflow.update_overall_site_orientation("P-N")
    workflow.confirm_current_stage()
    workflow.configure_element_recognition(
        (TrackerDefinition("2-string", 2),),
        PanelOrientation.POSITIVE_NORTH,
    )

    assert workflow.is_element_recognition_run_enabled()
    workflow.begin_element_recognition()
    assert workflow.element_recognition_request.pages[0].page_number == 1


@pytest.mark.parametrize(
    ("overall_site_orientation", "expected"),
    [
        ("P-B", PanelOrientation.TOWARD_BOX),
        ("P-N", PanelOrientation.POSITIVE_NORTH),
        ("P-E", PanelOrientation.POSITIVE_EAST),
    ],
)
def test_agent2_orientation_becomes_agent3_project_default(
    tmp_path,
    overall_site_orientation,
    expected,
) -> None:
    """Agent2 评审中选定的朝向会成为 Agent3 的项目默认朝向。"""
    workflow, _fake = _agent3_workflow(tmp_path)

    workflow.update_overall_site_review(
        (OverallSiteExtraction(page_number=8),),
        overall_site_orientation,
    )

    assert workflow.element_recognition_request.default_panel_orientation == expected


def test_current_agent2_adapter_uses_inv_list_and_tracker_ocr() -> None:
    """已评审的总平图结果要以 INV 清单为准，并从 OCR 推导 tracker 与串数预期。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/agent2_adapter.py``
    中 ``Agent2ElementContract.from_overall_site`` 的对外约定：以用户确认过的 INV 清单作为
    INV 名称与顺序的唯一来源；tracker 定义及其支架串数从 OCR 的 tracker 类型编码推导，
    面板型号取模块列的型号；每个 INV 的预期串数按 OCR 表格的列汇总成校验基准。

    **2. 必要性（出错时的后果）**
    这些预期值是 Agent3 识别结果的对照基准。INV 名称取错或串数缺失时，识别出的正确结构
    会被判成"与 Agent2 不一致"，用户反复重跑仍无法通过确认；反之若预期值被随意放宽，
    真正的漏识别与错识别会被放过，最终导入算量的串数与图纸不符。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为的缺陷修复提交。

    **4. 何时更新或删除**
    - 更新：OCR 表格列的含义或 tracker 编码规则变化时，同步更新输入样例与期望的串数基准；
      新增需要带进 Agent3 的 Agent2 字段时在此补充断言。
    - 删除：仅当 Agent3 不再以 Agent2 结果作为校验基准时。删除前应把"识别结果必须比对上
      游预期串数"迁移到新的校验用例。
    """
    def field(value: str) -> TrackerFieldValue:
        return TrackerFieldValue(label="field", meaning="", value=value)

    extraction = OverallSiteExtraction(
        page_number=8,
        inv_list=("INV 101", "INV 102"),
        inv_rows=(
            InvOcrRow(
                identifier="INV 101",
                string_counts=(
                    InvStringCount(1, "JINKO 590W MODULE STRINGS", "353"),
                ),
            ),
            InvOcrRow(
                identifier="INV 102",
                string_counts=(
                    InvStringCount(1, "JINKO 590W MODULE STRINGS", "116"),
                ),
            ),
        ),
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=field("Panel-X"),
                module_stc_dc_rating_w=field("605W"),
                string_count=field("100"),
                num_str=field("13-STR"),
                num_str_details=(NumStrDetail("13-STR", "7"),),
            ),
        ),
    )
    contract = Agent2ElementContract.from_overall_site(
        (extraction,),
    )

    assert contract.inv_names == ("INV 101", "INV 102")
    assert contract.tracker_definitions == (
        TrackerDefinition("13-string", 13, 7, "Panel-X"),
    )
    assert contract.inv_string_counts == (
        InvExpectedStringCount(
            "INV 101",
            (InvStringCountColumn("JINKO 590W MODULE STRINGS", 353, 1),),
        ),
        InvExpectedStringCount(
            "INV 102",
            (InvStringCountColumn("JINKO 590W MODULE STRINGS", 116, 1),),
        ),
    )
    assert contract.inv_string_counts[0].total == 353


def two_inv_result(*, first_page_issues=(), second_page_issues=(), project_issues=()):
    """Build a two-INV result whose pages carry the given issues."""

    first_node = NodeDraft(
        "CBX01",
        source=SourceReference(page_number=1),
        recognition_id="p1:node:1",
    )
    second_node = NodeDraft(
        "CBX02",
        source=SourceReference(page_number=2),
        recognition_id="p2:node:1",
    )
    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(
                InvDraft(
                    "INV 1",
                    nodes=(first_node,),
                    source=SourceReference(page_number=1),
                    recognition_id="p1:inv",
                ),
                InvDraft(
                    "INV 2",
                    nodes=(second_node,),
                    source=SourceReference(page_number=2),
                    recognition_id="p2:inv",
                ),
            )
        ),
        pages=(
            ElementPageResult(
                1, "INV 1", 100, 100, issues=tuple(first_page_issues)
            ),
            ElementPageResult(
                2, "INV 2", 100, 100, issues=tuple(second_page_issues)
            ),
        ),
        issues=tuple(project_issues),
    )


def _with_single_row(
    result: ElementRecognitionResult, row: RowDraft
) -> ElementRecognitionResult:
    """Rebuild ``result`` so its first Node carries only ``row``."""

    node = replace(result.reviewed_tree.invs[0].nodes[0], rows=(row,))
    tree = replace(
        result.reviewed_tree,
        invs=(replace(result.reviewed_tree.invs[0], nodes=(node,)),),
    )
    return replace(result, reviewed_tree=tree)


def _issue_badge_count(page: ElementRecognitionPage) -> int:
    """Parse the integer out of the ``Issues (N)`` button label."""

    match = re.search(r"(\d+)", page.issues_button.text())
    assert match is not None, page.issues_button.text()
    return int(match.group(1))


def _shortcut(page: ElementRecognitionPage, sequence: str):
    """Return the registered shortcut bound to ``sequence``."""

    return next(
        shortcut
        for shortcut in page._shortcuts
        if shortcut.key().toString() == sequence
    )


_png = partial(png_bytes, 100, 100)


@pytest.fixture
def page(qapp: QApplication) -> ElementRecognitionPage:
    """A fresh review page per test.

    Page state (request, result, muted issues, selection) leaks between
    tests, so anything that publishes or edits must not share an instance.
    """

    return ElementRecognitionPage()


def test_agent3_settings_lists_agent2_invs_without_page_mapping(page: ElementRecognitionPage) -> None:
    """设置面板要列出 Agent2 的全部 INV，并让每行朝向可改且能回传工作流。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    设置面板的对外约定：请求里给出的每个 INV 都在映射表里占一行，按 Agent2 给出的顺序
    展示；每行的朝向选项与项目默认使用同一套中英双语措辞与顺序；修改某行朝向会通过
    ``inv_settings_changed`` 把 INV 名、朝向与吸附步长发给工作流。

    **2. 必要性（出错时的后果）**
    这是用户逐 INV 修正极性/偏移的唯一界面。若 INV 漏行，用户无法为漏掉的 INV 设定朝向，
    识别时只能沿用项目默认，极性错误的串数会被直接带入算量；若选项措辞与 Agent2 阶段
    不一致，用户会把两个阶段理解成不同的方向；若不发出设置变更信号，界面上的修改看似
    生效却不会写入识别请求。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为的缺陷修复提交。

    **4. 何时更新或删除**
    - 更新：INV 级设置新增可调项、或选项措辞/顺序调整时，同步更新期望文本与列表；信号
      参数变化时调整回传断言。
    - 删除：仅当逐 INV 朝向不再由该界面设定时。删除前把"每个 INV 都必须可单独设定朝向"
      迁移到新的设置入口用例。
    """
    changes = []
    page.inv_settings_changed.connect(
        lambda inv, orientation, snap: changes.append((inv, orientation, snap))
    )
    page.set_request(
        ElementRecognitionRequest(
            pages=(
                ArrayLayoutPageInput(3, _png()),
                ArrayLayoutPageInput(4, _png()),
            ),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
            expected_inv_names=("INV 101", "INV 102"),
        )
    )

    assert page.mapping_table.rowCount() == 2
    assert page.mapping_table.item(0, 0).text() == "INV 101"
    assert page.mapping_table.item(1, 0).text() == "INV 102"
    first_orientation = page.mapping_table.cellWidget(0, 1)
    # Spell the shared wording out here instead of calling
    # panel_orientation_text, so a wording change in the option table fails
    # this test instead of being restated by the production helper.
    expected_texts = [
        f"{english}  ·  {chinese}  ({code})"
        for code, english, chinese in PANEL_ORIENTATION_OPTIONS
    ]
    assert "Positive to Box  ·  正极朝汇流箱 Box  (P-B)" in expected_texts
    expected_codes = [
        code for code, _english, _chinese in PANEL_ORIENTATION_OPTIONS
    ]
    for combo in (
        page.project_orientation,
        first_orientation,
        page.orientation_combo,
    ):
        assert [
            combo.itemText(index) for index in range(1, combo.count())
        ] == expected_texts
        assert [
            combo.itemData(index).value for index in range(1, combo.count())
        ] == expected_codes
    first_orientation.setCurrentIndex(1)
    assert changes[-1][0] == "INV 101"


def test_agent3_review_page_shows_recognition_issues_and_editable_tree(page: ElementRecognitionPage) -> None:
    """评审页要把识别结果画成可编辑的结构树，并同时呈现问题与检测框。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中评审页的对外约定：收到请求后映射表列出 INV；收到结果后结构树按 INV→Node→Row
    分层展示，问题列表收录识别问题，画布为每个检测框建项；在树上执行"新增子项"会把
    更新后的结构通过 ``review_changed`` 发给工作流，且新 Node 按项目序列命名。

    **2. 必要性（出错时的后果）**
    评审页是用户核对并修正 AI 识别结果的主界面。若结构树或检测框不再渲染，用户无法
    发现识别错误，只能盲信结果；若新增节点不发出变更信号，用户手工补的 Node 不会被
    保存，导出结构与屏幕上看到的不一致。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_node_derived_properties.py`` 覆盖树编辑后的派生字段同步（串数、
    tracker 统计等），``tests/test_agent3_issue_i18n.py`` 覆盖问题文案与忽略状态；本用例
    覆盖"结果一进来就能看、能改、能发布"这条总览路径，是三者的入口，不能互相替代。

    **5. 何时更新或删除**
    - 更新：结构树层级或问题列表的展示规则变化（例如新增层级、问题折叠）时，同步改写
      渲染与发布断言。
    - 删除：仅当评审不再使用结构树或不再展示检测框时。删除前把"识别结果必须可视化可编辑"
      迁移到新的评审入口用例。
    """
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b"fixture-free"),),
        tracker_definitions=(TrackerDefinition("2-string", 2),),
        expected_inv_names=("INV 1",),
    )
    page.set_request(request)
    assert page.mapping_table.rowCount() == 1
    assert page.mapping_table.item(0, 0).text() == "INV 1"

    page.set_result(_result(), {})
    assert page.structure_tree.topLevelItemCount() == 1
    assert page.structure_tree.topLevelItem(0).childCount() == 1
    assert page.issues.topLevelItemCount() == 1
    assert len(page.canvas.scene().items()) == 2

    changes = []
    page.review_changed.connect(changes.append)
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0))
    page._add_node()
    assert changes
    assert len(changes[-1].invs[0].nodes) == 2
    assert changes[-1].invs[0].nodes[-1].name == "CBX02"


def test_agent3_tree_row_offset_suffix_is_not_saved_as_its_name(page: ElementRecognitionPage) -> None:
    """Row 标签上的偏移后缀只是显示内容，改名时不得被写进 Row 名称。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中 Row 内联改名的约定：用户在树上把"Row1 (1str)"改成别的名称时，只有真正的名称部分
    被保存，附加的偏移后缀要被识别并剔除。

    **2. 必要性（出错时的后果）**
    若后缀被保存进名称，结构里会出现"名称里带着偏移"的脏数据，导出、打印和后续按名称
    匹配都会带上这段显示文本；用户下次再改偏移时，名称与后缀拼接会重复累积，最终结构
    不可辨认，也会让 Agent4 的名称比对出现无意义的差异。

    **3. 回归背景**
    锁定 ``d34c9e2 fix: Row名称旁显示offset``（2026-09-15）中与显示后缀配套的修正：
    该提交在给 Row 标签追加偏移后缀的同时，必须在改名时把后缀从编辑结果中剔除，否则
    显示用的文本会被写回业务名称。未定位到更早的缺陷修复提交。

    **4. 何时更新或删除**
    - 更新：若 Row 标签改为不含后缀的独立列，本用例应改为断言该列存在且名称列仍可编辑；
      改名入口（内联/属性面板）变化时同步覆盖。
    - 删除：仅当 Row 不再有显示后缀时。删除前把"显示内容不得写回业务名称"迁移到新的
      标签展示用例。
    """
    result = _result()
    row = RowDraft(
        "Row1",
        racking_entries=(RackingEntryDraft("2 P", "1str"),),
        recognition_id="p1:node:1:row:1",
    )
    page.set_result(_with_single_row(result, row), {})

    row_item = page.structure_tree.topLevelItem(0).child(0).child(0)
    row_item.setText(0, "Renamed Row (1str)")

    assert page._tree.invs[0].nodes[0].rows[0].name == "Renamed Row"


def test_agent3_issues_keep_original_order_and_support_search(page: ElementRecognitionPage) -> None:
    """问题列表保持识别结果的原始顺序并可搜索，角标始终统计未忽略的问题组数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中问题列表的对外约定：列表严格按识别结果 ``all_issues`` 的原始顺序呈现，不因结构树
    当前选中的页或 Node 而重新分组、排序或插入分隔线；在搜索框回车或点按钮后只保留命中的
    问题；无论是否搜索，问题按钮上的数字统计的是全部未忽略的问题组，而不是筛选后的条数。

    **2. 必要性（出错时的后果）**
    用户在结构树中逐页核对时，列表若随选中页自动重排，已记住的问题位置会不断变化，用户
    容易漏看或重复检查；原始顺序对应识别产出的顺序，便于与上游日志和结果逐条比对。若搜索
    把角标也一起缩小，用户会以为剩余问题已清零而确认通过，未处理的问题被带进后续校验。

    **3. 回归背景**
    回归用例：``65efad6 fix: issue分图显示，添加搜索功能``（2026-09-09）曾把当前选中页
    的问题排到最前并用分隔线区分；按本次需求撤销该分页自动重排，列表改回 ``all_issues``
    的原始顺序。搜索与角标口径不变。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_issues_can_be_muted_and_sink_below_active_issues``
    覆盖忽略状态与忽略项下沉，``tests/test_agent3_issue_i18n.py`` 覆盖切换语言后的检索与
    忽略保持；本用例覆盖"原始顺序 + 搜索 + 角标口径"这条组合约定。

    **5. 何时更新或删除**
    - 更新：问题顺序规则或搜索匹配范围变化时，同步更新期望顺序与命中结果；角标口径
      调整（例如改为统计全部问题或把 Warning 计入）时改写角标断言。
    - 删除：仅当问题列表不再提供搜索时。删除前把"角标统计未忽略的问题组数"迁移到新的
      问题列表示例。
    """
    page.set_request(
        ElementRecognitionRequest(
            pages=(
                ArrayLayoutPageInput(1, b"page-one"),
                ArrayLayoutPageInput(2, b"page-two"),
            ),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
        )
    )
    first_warning = RecognitionIssue(
        code="first-page-warning",
        message="First page warning",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=1,
    )
    first_error = RecognitionIssue(
        code="first-page-error",
        message="First page error",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=1,
    )
    second_error = RecognitionIssue(
        code="second-page-code",
        message="Second page error",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=2,
        entity_id="p2:node:1",
    )
    project_warning = RecognitionIssue(
        code="project-warning",
        message="Project-wide warning",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
    )
    result = two_inv_result(
        first_page_issues=(first_warning, first_error),
        second_page_issues=(second_error,),
        project_issues=(first_warning, first_error, second_error, project_warning),
    )
    page.set_result(result)

    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0).child(0))
    issue_rows = [page.issues.topLevelItem(index) for index in range(page.issues.topLevelItemCount())]
    assert [item.data(0, Qt.ItemDataRole.UserRole + 1) for item in issue_rows] == [
        1,
        1,
        2,
        None,
    ]
    assert [item.data(0, Qt.ItemDataRole.UserRole + 3) for item in issue_rows] == [
        issue.key for issue in result.all_issues
    ]
    assert format_issue_message(first_warning, tr) in issue_rows[0].text(0)
    assert format_issue_message(first_error, tr) in issue_rows[1].text(0)
    assert page.issues.topLevelItemCount() == 4

    # Selecting a Node on another page must not regroup or reorder the list.
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(1).child(0))
    assert [
        page.issues.topLevelItem(index).data(0, Qt.ItemDataRole.UserRole + 3)
        for index in range(page.issues.topLevelItemCount())
    ] == [issue.key for issue in result.all_issues]

    page.issue_search.setText("second-page-code")
    assert page.issues.topLevelItemCount() == 4
    page.issue_search.returnPressed.emit()
    assert page.issues.topLevelItemCount() == 1
    assert page.issues.topLevelItem(0).data(0, Qt.ItemDataRole.UserRole + 1) == 2
    # Search only narrows the list. All four independent groups remain in the badge.
    assert _issue_badge_count(page) == 4

    page.issue_search.clear()
    assert page.issues.topLevelItemCount() == 4
    page.issue_search.setText("project-warning")
    page.issue_search_button.click()
    assert page.issues.topLevelItemCount() == 1
    assert "Project-wide warning" in page.issues.topLevelItem(0).text(0)


def test_agent3_issues_can_be_muted_and_sink_below_active_issues(page: ElementRecognitionPage) -> None:
    """被忽略的问题要沉到列表底部、不计入角标，且改文案后仍是同一个被忽略项。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中问题忽略状态的约定：忽略某个问题后它排在所有未忽略问题之后并带忽略标记，问题按钮
    只统计未忽略的问题组；问题的身份不随文案变化而变，因此重新发布结果后忽略状态仍然保留；
    取消忽略后回到正常位置；结果被清空时忽略状态一并清空。

    **2. 必要性（出错时的后果）**
    用户忽略的是"确认过没问题"的提示（例如某些 tracker 越界但现场属实）。若忽略状态在
    结果刷新后丢失，用户每改一次结构就要重新忽略几十条提示，很快就会随手确认；若角标
    仍把已忽略项算进去，用户无法判断还有多少真正待处理的问题。

    **3. 回归背景**
    非回归用例：右键忽略问题的能力由 ``cb3229d fix: 易用性改进，允许用户双击Agent4中的
    行跳转到Agent3中对应页面和Node，允许用户右键消除issue``（2026-09-20）引入，本用例
    在随后的 ``ec0171e fix: 测试性能改进``（2026-09-21）补齐，未定位到针对该行为单独
    提交的缺陷修复。

    **4. 何时更新或删除**
    - 更新：问题身份的判定依据变化（例如改用更细的定位信息）时，同步调整"改文案后仍
      保持忽略"的断言；角标口径变化时改写计数期望。
    - 删除：仅当问题不再支持忽略时。删除前把"忽略状态必须跨发布保持且不影响角标"迁移到
      新的问题列表用例。
    """
    first_error = RecognitionIssue(
        code="first-error",
        message="First error",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=1,
    )
    first_warning = RecognitionIssue(
        code="first-warning",
        message="First warning",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=1,
    )
    second_warning = RecognitionIssue(
        code="second-warning",
        message="Second warning",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=2,
    )
    page.set_result(
        ElementRecognitionResult(
            reviewed_tree=ReviewedTree(),
            pages=(
                ElementPageResult(
                    1,
                    "INV 1",
                    100,
                    100,
                    issues=(first_error, first_warning),
                ),
                ElementPageResult(
                    2,
                    "INV 2",
                    100,
                    100,
                    issues=(second_warning,),
                ),
            ),
            issues=(first_error, first_warning, second_warning),
        )
    )
    key_role = Qt.ItemDataRole.UserRole + 3
    muted_role = Qt.ItemDataRole.UserRole + 4

    def _keys() -> list[object]:
        return [
            page.issues.topLevelItem(index).data(0, key_role)
            for index in range(page.issues.topLevelItemCount())
        ]

    assert _keys() == [
        ("first-error", 1, ""),
        ("first-warning", 1, ""),
        ("second-warning", 2, ""),
    ]
    assert _issue_badge_count(page) == 3
    assert not page.issues_button.isHidden()

    page._set_issue_muted(("first-error", 1, ""), muted=True)

    assert _keys() == [
        ("first-warning", 1, ""),
        ("second-warning", 2, ""),
        ("first-error", 1, ""),
    ]
    assert [
        page.issues.topLevelItem(index).data(0, muted_role)
        for index in range(page.issues.topLevelItemCount())
    ] == [False, False, True]
    assert page.issues.topLevelItem(2).toolTip(0).endswith(
        tr("ai_statistics.element_recognition.issue_muted", "Ignored")
    )
    assert _issue_badge_count(page) == 2
    assert not page.issues_button.isHidden()

    # Wording changes do not create a new issue or lose the ignored state.
    current = page._result
    revised_error = replace(first_error, message="Updated error wording")
    page.set_result(replace(
        current,
        pages=(replace(current.pages[0], issues=(revised_error, first_warning)), current.pages[1]),
    ))
    assert page.issues.topLevelItem(2).data(0, muted_role) is True
    assert "Updated error wording" in page.issues.topLevelItem(2).text(0)
    assert _issue_badge_count(page) == 2

    page._set_issue_muted(("first-error", 1, ""), muted=False)
    assert _keys() == [
        ("first-error", 1, ""),
        ("first-warning", 1, ""),
        ("second-warning", 2, ""),
    ]
    assert _issue_badge_count(page) == 3

    page._set_issue_muted(("first-error", 1, ""), muted=True)
    page.set_result(None)
    assert page._muted_issue_keys == set()
    assert page.issues_button.isHidden()


def test_agent3_issue_context_menu_copies_the_issue_text(
    page: ElementRecognitionPage,
    qapp,
    monkeypatch,
) -> None:
    """问题列表右键菜单要能把该条问题复制到剪贴板。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中问题列表右键菜单的对外约定：菜单首项是"复制此问题"，选择后剪贴板得到多行文本——第一行
    与列表中显示的正文一致，第二行带上问题代码、页码与识别标识；复制不改变该问题的忽略状态；
    菜单文案随界面语言取当前译文。

    **2. 必要性（出错时的后果）**
    复核 Agent3 结果时，用户需要把某条问题原样发给同事或在工单里引用。若复制动作接到忽略上，
    用户以为只是复制却把问题从角标里去掉；若复制内容只有正文，收到的人无法定位到具体页面与
    识别对象；若文案不随语言切换，中文与波兰语用户会在中文界面里看到英文菜单项。

    **3. 回归背景**
    非回归用例：右键复制由本次改动新增，此前问题列表右键菜单只有"忽略/恢复此问题"一项。

    **4. 何时更新或删除**
    - 更新：复制内容格式（例如改为 JSON、增加参数明细）或菜单项顺序变化时同步修改断言。
    - 删除：仅当问题列表不再提供复制入口时；删除前要把"问题可复制为可读文本"迁移到导出或
      其他入口。
    """
    issue = RecognitionIssue(
        code="orphan",
        message="Orphan tracker",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=1,
        entity_id="node-1",
    )
    page.set_result(
        ElementRecognitionResult(
            reviewed_tree=ReviewedTree(),
            pages=(ElementPageResult(1, "INV 1", 100, 100, issues=(issue,)),),
            issues=(issue,),
        )
    )
    page.issues_dialog.show()
    qapp.processEvents()
    menus: list[list[str]] = []

    def choose_copy(menu, position):
        """Record the menu labels and choose the first (copy) entry."""

        menus.append([action.text() for action in menu.actions()])
        return menu.actions()[0]

    monkeypatch.setattr(
        element_recognition_module,
        "_exec_context_menu",
        choose_copy,
    )
    QApplication.clipboard().clear()
    page._show_issue_context_menu(
        page.issues.visualItemRect(page.issues.topLevelItem(0)).center()
    )

    copied = QApplication.clipboard().text().splitlines()
    # The first line is what the list shows; the second one adds the code,
    # page and entity that make the issue traceable away from the dialog.
    assert copied[0] == page.issues.topLevelItem(0).text(0)
    assert "orphan" in copied[1]
    assert "node-1" in copied[1]
    page_label = tr(
        "ai_statistics.element_recognition.page_label", "Page {page}"
    ).format(page=1)
    assert page_label in copied[1]
    # Copying is read-only: the issue keeps its badge and mute state.
    muted_role = Qt.ItemDataRole.UserRole + 4
    assert page.issues.topLevelItem(0).data(0, muted_role) is False
    assert _issue_badge_count(page) == 1

    # The label comes from the active catalogue, so every shipped language
    # must define it and the menu must follow a locale switch.
    assert menus[-1][0] == tr(
        "ai_statistics.element_recognition.issue_copy", "Copy This Issue"
    )
    manager = TranslationManager.instance()
    original_locale = manager.locale
    try:
        for locale in ("zh_CN", "pl_PL"):
            manager.locale = locale
            page._show_issue_context_menu(
                page.issues.visualItemRect(page.issues.topLevelItem(0)).center()
            )
            # A missing key falls back to the English default, so the
            # defaultless lookup below is the catalogue completeness check.
            assert menus[-1][0] == tr("ai_statistics.element_recognition.issue_copy")
    finally:
        manager.locale = original_locale


def test_agent3_issue_button_is_disabled_while_recognition_runs(
    page: ElementRecognitionPage,
) -> None:
    """Agent3 处理中时 issue 按钮置灰，最终结果到达后恢复。

    **1. 目的 / 保护的约定**
    保护 ``ElementRecognitionPage.set_result``：``running`` 或 partial 草稿状态下
    ``issues_button`` 保持可见但被禁用；最终结果到达后重新启用并可点开。

    **2. 必要性（出错时的后果）**
    处理中的部分结果会先带出部分 issue；若按钮可点，用户会打开一个仍在变化的列表，
    点选后可能跳到尚未稳定的页面或 Node，甚至把暂时的识别中间态当成最终问题。

    **3. 回归背景**
    回归用例：此前 issue 按钮只按问题数量显示/隐藏，处理中仍然可以打开。

    **4. 何时更新或删除**
    - 更新：处理中状态定义、草稿判定或按钮行为变化时同步修改。
    - 删除：仅当 issue 列表在处理中也允许交互时。
    """
    page.set_result(_result())
    assert page.issues_button.isEnabled()
    page.issues_button.click()
    assert page.issues_dialog.isVisible()
    page.issues_dialog.close()

    page.set_result(_result(), running=True)
    assert not page.issues_button.isHidden()
    assert not page.issues_button.isEnabled()
    page.issues_button.click()
    assert not page.issues_dialog.isVisible()

    page.set_result(replace(_result(), raw={"partial": True}))
    assert not page.issues_button.isEnabled()

    page.set_result(_result())
    assert page.issues_button.isEnabled()


def test_agent3_issue_click_keeps_selection_focus_and_readable_text(page: ElementRecognitionPage, qapp) -> None:
    """点击问题要跳转到对应页与节点，并保持该问题的选中焦点与可读文字。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中点击问题的对外约定：点击某条问题后预览切到它所在的页、结构树选中对应节点、问题列表
    仍保持该项为当前项并持有输入焦点；问题正文在浅色选中背景上必须保持足够深的颜色，
    且与"已忽略"的灰字可区分。

    **2. 必要性（出错时的后果）**
    用户点问题的目的就是跳到图纸对应位置核对。若跳转后焦点或选中被重建的列表吃掉，用户
    无法按键继续浏览下一条，只能每次重新点；若正文在选中时变成浅色，文字在图上看不清，
    用户会误以为问题描述为空或界面卡住。

    **3. 回归背景**
    焦点保持与文字可读性由 ``4c5ebbc fix: Agent3并发性能提升``（2026-09-09）修正：
    该提交在问题列表重建后补回输入焦点，并显式指定正文颜色，此前选中项的正文可能随平台
    调色板变成浅色而不可读。本用例随该提交加入，未定位到更早的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_issue_i18n.py`` 覆盖问题文案的语言与格式，``tests/test_agent3_workflow_ui.py``
    中其余问题用例覆盖排序、忽略与右键菜单；本用例是"点击跳转 + 焦点 + 文字可读"这条
    交互的唯一保护。

    **5. 何时更新或删除**
    - 更新：问题项改为多列或换用自绘样式时，同步改写可读性断言与焦点检查方式。
    - 删除：仅当问题不再可点击跳转、或问题列表不再重建时。删除前把"点击问题后焦点与
      可读性必须保持"迁移到新的问题交互用例。
    """
    page.set_request(
        ElementRecognitionRequest(
            pages=(
                ArrayLayoutPageInput(1, b"page-one"),
                ArrayLayoutPageInput(2, b"page-two"),
            ),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
        )
    )
    issue = RecognitionIssue(
        code="second-page-error",
        message="Second page error",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING,
        page_number=2,
        entity_id="p2:node:1",
    )
    page.set_result(
        two_inv_result(second_page_issues=(issue,), project_issues=(issue,))
    )
    page.show()
    page.issues_dialog.show()
    page.issues_dialog.activateWindow()
    qapp.processEvents()
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0).child(0))
    selected_issue = page.issues.topLevelItem(0)
    page.issues.setCurrentItem(selected_issue)

    page.issues.itemClicked.emit(selected_issue, 0)
    qapp.processEvents()

    assert page.page_combo.currentData() == 2
    assert page.structure_tree.currentItem().data(
        0, Qt.ItemDataRole.UserRole + 1
    ) == "p2:node:1"
    assert page.issues.currentItem() is not None
    assert page.issues.currentItem().data(
        0, Qt.ItemDataRole.UserRole
    ) == "p2:node:1"
    assert page.issues.hasFocus()
    # Message text must stay dark so it remains readable on the deliberately
    # light selection background, and must differ from muted text.
    message_color = IssueItemDelegate._MESSAGE_COLOR
    assert message_color.lightness() < 128
    assert message_color != IssueItemDelegate._MUTED_COLOR


def test_agent3_canvas_wheel_zooms_and_left_drag_pans(qapp) -> None:
    """预览画布要响应滚轮缩放，并支持按住左键拖动平移。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中预览画布的对外约定：在画布上滚动滚轮即放大或缩小，缩放以鼠标位置为锚点；按住左键
    拖动时光标变为抓取状态，视野随之平移。这些是用户核对检测框位置时唯一的视角操作。

    **2. 必要性（出错时的后果）**
    检测框在小图上难以分辨。若滚轮不再缩放，用户无法放大核对框是否贴合设备；若左键拖动
    不能平移，放大后只能靠滚动条挪动视野，定位一个框要反复拖动滚动条，核对效率大幅下降，
    用户倾向于跳过核对直接确认。

    **3. 回归背景**
    缩放与平移行为由 ``7abca96 fix: 优化Agent3预览缩放与页面导航``（2026-09-04）修正：
    该提交把滚轮改为直接缩放（此前必须按住 Ctrl 才缩放）、把缩放锚点固定到鼠标位置，并
    开启左键拖动平移。本用例随该提交加入，未定位到更早的缺陷修复提交。

    **4. 何时更新或删除**
    - 更新：缩放步长、锚点策略或平移手势变化时，同步改写观察方式；若改用缩放按钮替代滚轮，
      改写本用例的触发路径。
    - 删除：仅当预览不再提供缩放或平移时。删除前把"用户必须能放大并平移核对检测框"迁移到
      新的预览交互用例。
    """
    canvas = DetectionCanvas()
    canvas.resize(240, 180)
    canvas.show()
    canvas.show_page(_png())
    qapp.processEvents()

    viewport = canvas.viewport()
    center = viewport.rect().center()
    fitted_scale = canvas.transform().m11()
    wheel = QWheelEvent(
        QPointF(center),
        QPointF(viewport.mapToGlobal(center)),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, wheel)
    assert canvas.transform().m11() > fitted_scale

    canvas.scale(8, 8)
    qapp.processEvents()
    horizontal = canvas.horizontalScrollBar()
    vertical = canvas.verticalScrollBar()
    horizontal.setValue(horizontal.maximum() // 2)
    vertical.setValue(vertical.maximum() // 2)
    before_pan = (horizontal.value(), vertical.value())

    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=center)
    assert viewport.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    QTest.mouseMove(viewport, center + QPoint(-20, -20))
    QTest.mouseRelease(
        viewport,
        Qt.MouseButton.LeftButton,
        pos=center + QPoint(-20, -20),
    )
    assert (horizontal.value(), vertical.value()) != before_pan


def test_agent3_canvas_scrollbars_ignore_wheel_navigation(qapp) -> None:
    """预览画布的滚动条不响应滚轮，滚轮只用于缩放。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中预览滚动条的对外约定：把滚轮落在滚动条上不会改变其位置，避免出现"想缩放却平移了
    视野"的歧义操作。

    **2. 必要性（出错时的后果）**
    放大后画布四周都出现滚动条，用户在滚动条附近滚轮时本意是缩放。若滚动条照常响应，
    视野会突然上下跳动，用户以为缩放失灵或图片被移动，需要反复滚动找回位置；频繁的
    意外平移还会掩盖刚定位好的检测框。

    **3. 回归背景**
    行为由 ``7abca96 fix: 优化Agent3预览缩放与页面导航``（2026-09-04）引入：该提交在把
    滚轮改为缩放的同时，禁止滚动条消费滚轮事件。本用例随该提交加入，未定位到更早的
    缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_canvas_wheel_zooms_and_left_drag_pans``
    保护画布上的滚轮缩放与拖动平移；本用例保护滚动条这一邻近区域的滚轮语义，两者共同
    界定"滚轮只缩放"，不可互相替代。

    **5. 何时更新或删除**
    - 更新：若将来允许滚动条响应滚轮（例如把画布滚轮改为按修饰键区分），需同步修改本用例
      并更新画布缩放用例。
    - 删除：仅当预览不再有可滚动的滚动条或滚轮语义整体改变时。删除前把"滚轮不应造成
      意外平移"迁移到新的预览交互用例。
    """
    canvas = DetectionCanvas()
    canvas.resize(240, 180)
    canvas.show()
    canvas.show_page(_png())
    canvas.scale(10, 10)
    qapp.processEvents()

    scrollbar = canvas.verticalScrollBar()
    scrollbar.setValue(scrollbar.maximum() // 2)
    before = scrollbar.value()
    center = scrollbar.rect().center()
    wheel = QWheelEvent(
        QPointF(center),
        QPointF(scrollbar.mapToGlobal(center)),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(scrollbar, wheel)

    assert scrollbar.value() == before


def test_agent3_canvas_only_centers_the_same_selection_once(qapp) -> None:
    """重复选中同一个检测框时画布不得再次自动居中，以保住用户手动平移的位置。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中选中与视野联动的对外约定：选中一个检测框时把它移到画布中央；但再次选中同一个框
    时不再改变视野，用户手动平移后视野保持不动。

    **2. 必要性（出错时的后果）**
    用户常把某个框拖到视野边缘细看细节，然后又触发同一次选中（例如从树、问题列表或
    画布再次点它）。若每次都重新居中，用户刚排好的观察位置被反复拉回，放大核对相邻
    框时来回跳动，核对效率急剧下降。

    **3. 回归背景**
    行为由 ``4c5ebbc fix: Agent3并发性能提升``（2026-09-09）修正：该提交把"每次都保证
    选中项可见"改为"仅当选中对象变化时才居中"，此前重复选中会重置用户平移。本用例随
    该提交加入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_canvas_wheel_zooms_and_left_drag_pans``
    覆盖用户手动平移本身，``test_agent3_tree_selection_switches_to_detection_page`` 覆盖
    选中切换页面与框；本用例覆盖"同一对象不被重复居中"这条边界，三者互补。

    **5. 何时更新或删除**
    - 更新：若改为按不同入口区分是否居中（例如树选中居中、画布点选不居中），应改写本用例
      的触发路径与期望。
    - 删除：仅当画布不再自动居中时。删除前把"重复选中不得重置用户视野"迁移到新的画布
      交互用例。
    """
    canvas = DetectionCanvas()
    canvas.resize(240, 180)
    canvas.show()
    result = ElementPageResult(
        1,
        "INV 1",
        600,
        450,
        detections=(
            ElementDetection(
                "p1:node:1",
                "Node",
                0.9,
                BoundingBox(400, 300, 500, 400),
                1,
            ),
        ),
    )
    canvas.show_page(png_bytes(600, 450), result)
    canvas.scale(4, 4)
    canvas.select_entity("p1:node:1")
    qapp.processEvents()

    horizontal = canvas.horizontalScrollBar()
    vertical = canvas.verticalScrollBar()
    horizontal.setValue(horizontal.minimum())
    vertical.setValue(vertical.minimum())
    panned_position = (horizontal.value(), vertical.value())

    canvas.select_entity("p1:node:1")

    assert (horizontal.value(), vertical.value()) == panned_position


def test_agent3_canvas_draws_table_bbox_with_recognition_source_label() -> None:
    """预览要画出表格识别框，并用文字标注是哪种识别方式得到的。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中表格框绘制的对外约定：页面上给出的表格识别框要在画布上以独立样式画出，尺寸与
    来源一致；框上带一个标明识别来源的标签，标签样式与框颜色统一且不遮挡框的界角。

    **2. 必要性（出错时的后果）**
    表格框决定从图纸哪块区域取表格内容。若框不画，用户无法判断表格抽取范围是否合理，
    只能看最终串数猜问题；若标签不标明来源，用户无从区分是本地模型还是服务端模型定位
    的表格，排查"表格识别错位"时缺少关键线索，也无法判断换用另一种定位方式是否合适。

    **3. 回归背景**
    非回归用例：表格框及来源标注由 ``4c5ebbc fix: Agent3并发性能提升``（2026-09-09）
    在并发改造中一并引入，本用例随该提交加入，未定位到针对该行为单独提交的缺陷修复。

    **4. 何时更新或删除**
    - 更新：表格框样式或来源标签措辞变化时，同步更新断言；若一页出现多个表格区域并改变
      编号方式，应扩充本用例而非另建用例。
    - 删除：仅当预览不再绘制表格框时。删除前把"表格框必须标明识别来源"迁移到新的预览
      标注用例。
    """
    canvas = DetectionCanvas()
    page = ElementPageResult(
        1,
        "INV 1",
        100,
        100,
        table_bbox=BoundingBox(10, 20, 90, 80),
        table_bbox_source="yolo",
    )

    canvas.show_page(_png(), page)

    table_items = [
        item for item in canvas.scene().items() if item.data(1) == "table_detection"
    ]
    labels = [
        item
        for item in canvas.scene().items()
        if item.data(1) == "table_detection_label"
    ]
    assert len(table_items) == 1
    assert table_items[0].rect() == QRectF(10, 20, 80, 60)
    assert len(labels) == 1
    assert labels[0].data(2) == "yolo"
    assert "YOLO" in labels[0].text()
    # The label's right edge hugs the box's top-right corner, offset by 2px.
    box_rect = table_items[0].rect()
    label = labels[0]
    label_right = label.pos().x() + label.boundingRect().width()
    assert label_right == pytest.approx(box_rect.right() - 2.0)
    assert label.pos().y() == pytest.approx(box_rect.top() + 2.0)
    assert not label.font().bold()
    # Text carries no outline of its own and borrows the table-box colour.
    assert label.pen().style() == Qt.PenStyle.NoPen
    assert label.brush().color().name() == table_items[0].pen().color().name()


def test_agent3_add_child_shortcut_uses_count_style_sequence_names(page: ElementRecognitionPage) -> None:
    """快捷键新增子项要按当前层级创建，并使用项目一贯的自动命名序列。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中"新增子项"的对外约定：绑定的快捷键在选中 INV 时新增 Node、选中 Node 时新增 Row；
    新增项的名称沿用项目既有命名规则（CBX 序列、Row 序列），而不是简单的计数名。

    **2. 必要性（出错时的后果）**
    新增的 Node/Row 直接进入导出结构。若命名不符合项目规则，导出的结构在算量侧无法与
    既有命名对应，用户得逐个手工改名；若快捷键不按层级创建，用户在 INV 上按快捷键本想
    加 Node 却加了别的层级，结构层级被破坏，后续需删除重建。

    **3. 回归背景**
    命名规则由 ``93a9718 fix: Agent3快捷新增项沿用Count自动命名``（2026-09-04）修正：
    该提交把新增 Node/Row 的名称改为沿用项目序列命名，此前使用与项目不一致的简单计数
    名称。本用例随该提交加入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_tree_shortcuts_cover_rename_delete_and_reordering``
    验证快捷键存在且各动作可达，``test_agent3_tree_actions_add_rename_move_and_delete``
    验证同一动作通过内部入口执行；本用例专门锁定"快捷键 + 层级 + 命名"这条组合，与二者
    互补。

    **5. 何时更新或删除**
    - 更新：项目命名规则调整或新增层级时，同步更新期望名称与选中层级。
    - 删除：仅当新增子项不再使用项目序列命名时。删除前把"用户新增的结构必须符合项目
      命名"迁移到新的树操作用例。
    """
    page.set_result(_result(), {})

    # The Alt+F binding, not the private slot, must create the child.
    add_child = _shortcut(page, "Alt+F")
    inv_item = page.structure_tree.topLevelItem(0)
    page.structure_tree.setCurrentItem(inv_item)
    add_child.activated.emit()
    assert page._tree.invs[0].nodes[-1].name == "CBX02"

    add_child.activated.emit()
    assert page._tree.invs[0].nodes[-1].rows[-1].name == "Row1"

    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(1)
    )
    add_child.activated.emit()
    assert page._tree.invs[0].nodes[-1].rows[-1].name == "Row2"


def test_agent3_added_row_exposes_editable_racking_entry(page: ElementRecognitionPage) -> None:
    """手工新增的 Row 必须自带一条可编辑的支架记录，并把编辑同步到结构树。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中新增 Row 的对外约定：用户新增的 Row 起始就包含一条空支架记录，支架表格因此有行可
    编辑；在表格里填写支架类型与偏移后，这些值进入 Row 的支架数据，并立刻反映到结构树
    的 Row 标签上。

    **2. 必要性（出错时的后果）**
    新增 Row 后用户紧接着就要填支架排布。若没有初始支架记录，表格是空的且无法新增行，
    用户手工补的 Row 永远没有支架数据，串数与偏移无法计算，导出结构不完整；即使数据进了
    结构，若树标签不刷新，用户会以为填写失败而重复操作。

    **3. 回归背景**
    真实缺陷：此前手工新增的 Row 没有支架记录，导致支架表格不可编辑。修复提交为
    ``c893793 fix: 修复新增row不可编辑racking entry的问题``（2026-09-10），该提交为
    新增 Row 补上一条空支架记录并随提交加入本用例。

    **4. 与其他测试的关系**
    ``tests/test_agent3_node_derived_properties.py`` 的支架用例覆盖已有 Row 的编辑如何
    参与重算与命名规范化；本用例覆盖"新增 Row 从零开始可编辑"这条入口，二者输入状态不同。

    **5. 何时更新或删除**
    - 更新：Row 的初始支架数据模型变化（例如允许携带默认支架类型）时，同步更新期望。
    - 删除：仅当新增 Row 不再默认带支架记录时（此时需另有用例保证用户仍能添加支架）。
      删除前把"新增 Row 必须可直接编辑支架"迁移到新的行操作用例。
    """
    page.set_result(_result(), {})

    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0)
    )
    page._add_row()

    row = page._object_at(page._selected_path())
    # A new Row starts from the project Row model: one empty Racking Entry.
    assert row.racking_entries == (RackingEntryDraft(),)
    assert page.racking_table.rowCount() == 1

    page.racking_table.item(0, 0).setText("2P")
    page.racking_table.item(0, 1).setText("12str")

    updated = page._object_at(page._selected_path())
    assert updated.rackings == ("2P",)
    assert updated.racking_entries[0].rackings == "2P"
    assert updated.racking_entries[0].length_str == "12str"
    # The edited offset also reaches the tree label the human reviewer reads.
    assert page.structure_tree.currentItem().text(0) == "Row2 (12str)"


def _click_edit_page(qapp) -> ElementRecognitionPage:
    """Return a page whose Row is selected so its racking table is filled."""

    page = ElementRecognitionPage()
    base = _result()
    node = replace(
        base.reviewed_tree.invs[0].nodes[0],
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(RackingEntryDraft("2 N", "0mm"),),
                recognition_id="p1:node:1:row:1",
            ),
        ),
    )
    result = replace(
        base,
        reviewed_tree=replace(
            base.reviewed_tree,
            invs=(
                replace(
                    base.reviewed_tree.invs[0],
                    nodes=(node,),
                ),
            ),
        ),
        pages=(
            replace(
                base.pages[0],
                table_rows=(
                    NodeStringTableRow("CBX01", 2),
                    NodeStringTableRow("CBX02", 3),
                ),
            ),
        ),
    )
    page.resize(1200, 800)
    page.show()
    page.set_request(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, b""),),
            tracker_definitions=(),
        )
    )
    page.set_result(result, {})
    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0).child(0)
    )
    qapp.processEvents()
    assert page.racking_table.rowCount() == 1
    return page


def _visible_editor(table) -> QLineEdit | None:
    """Return the open editor, skipping editors that are being replaced."""

    return next(
        (
            editor
            for editor in table.viewport().findChildren(QLineEdit)
            if editor.isVisible()
        ),
        None,
    )


def _cell_edge_point(table, row: int, column: int, *, end: bool) -> QPoint:
    rect = table.visualRect(table.model().index(row, column))
    x = rect.right() - 1 if end else rect.left() + 1
    return QPoint(x, rect.center().y())


def test_agent3_tables_edit_on_first_click_at_the_clicked_character(qapp) -> None:
    """支架表与表格评审表要一次点击就进入编辑，并把光标停在点击的字符处。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/editable_table.py`` 中可编辑表格的对外约定：
    单击某个可编辑单元格即打开编辑器，且不清空选中整段文本，光标落在被点的字符位置；该
    行为同时作用于支架表和表格评审表。这是用户在评审阶段大量重复的输入动作。

    **2. 必要性（出错时的后果）**
    评审一张图要改几十个单元格。若仍需双击才进入编辑、且进入后全文被选中，用户想在已有
    数值后追加内容时，第一次输入就会整段覆盖旧值，产生静默的数据损坏；多花的点击也让
    评审过程变得冗长，用户更倾向于跳过核对。

    **3. 回归背景**
    行为由 ``4f3baaa fix: 改善表格编辑体验``（2026-09-21）引入：该提交新增了单击即编辑的
    表格控件并替换了原来的普通表格，此前依赖 Qt 默认的"双击进入编辑并全选"行为。本用例
    随该提交加入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_table_drag_selects_text_inside_the_open_editor``
    覆盖编辑器内的拖拽选择，``test_agent3_ctrl_click_extends_rows_without_starting_an_edit``
    覆盖带修饰键的点击仍是选区操作；三者共同界定该控件"像文本框一样"的鼠标语义，各覆盖
    一种手势，不可互相替代。

    **5. 何时更新或删除**
    - 更新：若单元格改为需要双击编辑或改用别的输入控件，须同步改写本用例的触发方式，并
      重新确认"不会误覆盖旧值"这条约定。
    - 删除：仅当评审页不再用手工表格输入时。删除前把"单击进入编辑且不整段选中"迁移到新的
      输入控件用例。
    """
    page = _click_edit_page(qapp)

    racking = page.racking_table
    QTest.mouseClick(
        racking.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_cell_edge_point(racking, 0, 0, end=True),
    )
    qapp.processEvents()
    editor = _visible_editor(racking)
    assert editor is not None
    # One click opens the editor at the clicked character instead of
    # selecting everything, so the next keystroke appends rather than
    # replacing the whole value.
    assert editor.text() == "2 N"
    assert editor.cursorPosition() == len(editor.text())
    assert not editor.hasSelectedText()

    QTest.mouseClick(
        racking.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_cell_edge_point(racking, 0, 0, end=False),
    )
    qapp.processEvents()
    editor = _visible_editor(racking)
    assert editor is not None
    assert editor.text() == "2 N"
    assert editor.cursorPosition() == 0
    assert not editor.hasSelectedText()

    page.table_button.setChecked(True)
    qapp.processEvents()
    review = page.table_review_table
    assert review.rowCount() == 2
    QTest.mouseClick(
        review.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_cell_edge_point(review, 0, 0, end=True),
    )
    qapp.processEvents()
    editor = _visible_editor(review)
    assert editor is not None
    assert editor.text() == "CBX01"
    assert editor.cursorPosition() == len(editor.text())
    assert not editor.hasSelectedText()
    # The clicked row stays current so Delete still targets it.
    assert review.currentRow() == 0


def test_agent3_table_drag_selects_text_inside_the_open_editor(qapp) -> None:
    """在已打开的单元格编辑器里拖动鼠标要像文本框一样选中文字。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/editable_table.py`` 中可编辑表格的对外约定：
    按下已打开的编辑器并拖动时，拖动事件要转发给编辑器，使整段或部分文本被选中；用户
    不必退出编辑再重新点击就能替换内容。

    **2. 必要性（出错时的后果）**
    用户常在看到旧值后决定整段替换。若拖动只是移动了表格的选区而不进入编辑器，用户会
    发现自己选不到单元格里的文字，只能逐字删除；更糟的是，若拖动触发了表格本身的其他
    行为（例如重排或跨行选择），正在编辑的值可能被意外提交或丢弃。

    **3. 回归背景**
    行为由 ``4f3baaa fix: 改善表格编辑体验``（2026-09-21）引入，本用例随该提交加入：
    此前表格在编辑态下不把拖动手势交给编辑器，无法像文本框一样选字。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_tables_edit_on_first_click_at_the_clicked_character``
    覆盖单击进入编辑与光标定位，``test_agent3_ctrl_click_extends_rows_without_starting_an_edit``
    覆盖修饰键点击保持选区语义；本用例专门覆盖拖动，是该手势的唯一保护。

    **5. 何时更新或删除**
    - 更新：编辑器控件或事件转发方式变化时，同步改写拖动的手势与选择范围断言。
    - 删除：仅当单元格不再内嵌可编辑文本框时。删除前把"编辑态下拖动应选中文字"迁移到新的
      输入控件用例。
    """
    page = _click_edit_page(qapp)
    racking = page.racking_table

    start = _cell_edge_point(racking, 0, 0, end=False)
    end = _cell_edge_point(racking, 0, 0, end=True)
    QTest.mousePress(racking.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(racking.viewport(), end)
    QTest.mouseRelease(racking.viewport(), Qt.MouseButton.LeftButton, pos=end)
    qapp.processEvents()
    editor = _visible_editor(racking)
    assert editor is not None
    # Dragging across the cell selects text like dragging in a text field.
    assert editor.hasSelectedText()
    assert (editor.selectionStart(), editor.selectionEnd()) == (
        0,
        len(editor.text()),
    )


def test_agent3_ctrl_click_extends_rows_without_starting_an_edit(qapp) -> None:
    """按住修饰键点击表格只扩展行选区，绝不能顺手打开单元格编辑。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/editable_table.py`` 中可编辑表格的对外约定：
    普通单击进入编辑，而按住 Ctrl（或 Shift）点击保持为多选/扩展选区手势，不打开编辑器。

    **2. 必要性（出错时的后果）**
    表格评审支持多选后批量删除行。若修饰键点击也打开编辑器，用户每次框选多行都会意外进入
    某格的编辑态，随后的按键会改写该格内容；用户以为自己在做选区操作，实际已经静默修改了
    数据。

    **3. 回归背景**
    行为由 ``4f3baaa fix: 改善表格编辑体验``（2026-09-21）引入，本用例随该提交加入：
    新增的单击即编辑控件在实现时必须显式排除修饰键点击，否则会把选行操作变成编辑。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_tables_edit_on_first_click_at_the_clicked_character``
    覆盖无修饰键的单击进入编辑，``test_agent3_table_drag_selects_text_inside_the_open_editor``
    覆盖编辑态内的拖动；本用例覆盖修饰键这一分支，是该控件"编辑或选区"分流的唯一保护。

    **5. 何时更新或删除**
    - 更新：若改用其他多选快捷方式（复选框、工具栏按钮），需改写本用例并确认多选仍不会
      误触编辑。
    - 删除：仅当表格不再支持多行选区时。删除前把"选区手势不得触发编辑"迁移到新的表格
      交互用例。
    """
    page = _click_edit_page(qapp)
    page.table_button.setChecked(True)
    qapp.processEvents()
    review = page.table_review_table

    QTest.mouseClick(
        review.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_cell_edge_point(review, 0, 0, end=False),
    )
    qapp.processEvents()
    assert _visible_editor(review) is not None

    QTest.mouseClick(
        review.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        _cell_edge_point(review, 1, 0, end=False),
    )
    qapp.processEvents()
    assert _visible_editor(review) is None
    assert sorted({index.row() for index in review.selectedIndexes()}) == [0, 1]


def test_agent3_preserves_page_tree_and_splitter_state_across_refresh(page: ElementRecognitionPage, qapp) -> None:
    """重新发布同一结果时，结构树的展开/选中与分栏尺寸必须保持原样。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中结果发布的对外约定：工作流把更新后的结构回灌到页面时，用户已展开的分支、当前选中
    的节点以及两块分栏的尺寸都不应被重置。

    **2. 必要性（出错时的后果）**
    用户每改一处结构，工作流都会回灌一次结果。若每次回灌都把树折叠回顶层、把选中清空，
    用户在一棵几十个节点、多层展开的树里就得反复重新展开定位，逐条核对几乎无法进行；
    分栏尺寸被重置则让用户刚调整好的观察布局失效。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为单独提交的缺陷修复。相关刷新保持行为在 ``ad56091``
    （2026-09-20）中进一步加固，由本文件后段的画布与滚动位置用例覆盖。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_canvas_skips_rebuilding_an_unchanged_page_payload``
    与 ``test_agent3_tree_edit_preserves_scroll_position`` 覆盖刷新时不重建画布、不丢失
    滚动位置；本用例覆盖结构树选中/展开与分栏尺寸，三者覆盖用户视角的不同部分，缺一不可。

    **5. 何时更新或删除**
    - 更新：发布路径改为整页重建时，本用例应改为断言新的保持机制；分栏数量变化时同步调整。
    - 删除：仅当结果不再回灌给已打开的评审页时。删除前把"回灌不得重置用户视图状态"迁移到
      新的发布用例。
    """
    page.resize(1200, 800)
    page.show()
    page.set_result(_result(), {})
    qapp.processEvents()

    node_item = page.structure_tree.topLevelItem(0).child(0)
    node_item.setExpanded(True)
    page.structure_tree.setCurrentItem(node_item)
    page.main_splitter.setSizes([700, 420])
    page.review_splitter.setSizes([310, 250])
    qapp.processEvents()
    main_sizes = page.main_splitter.sizes()
    review_sizes = page.review_splitter.sizes()

    page.set_result(_result(), {})
    qapp.processEvents()

    assert page.main_splitter.sizes() == main_sizes
    assert page.review_splitter.sizes() == review_sizes
    assert page.structure_tree.currentItem().data(
        0, Qt.ItemDataRole.UserRole + 1
    ) == "p1:node:1"
    assert page.structure_tree.currentItem().isExpanded()


def test_agent3_previews_request_page_before_recognition(page: ElementRecognitionPage) -> None:
    """识别开始前就要能预览请求中的图纸页面，供用户核对将要识别的范围。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中请求阶段预览的对外约定：只设置请求、尚未拿到识别结果时，页码下拉默认定位到请求里的
    页面，并把它作为预览显示出来。

    **2. 必要性（出错时的后果）**
    用户在点"开始识别"前需要确认要识别的是哪几张图。若此时画布为空或页码不对，用户只能
    盲跑识别，跑完才发现识别的是错误的图页，白白消耗一次识别时间并可能产生错误结构；在
    多页图纸中选错页还会把无关页面的内容带进结构。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为的缺陷修复提交。

    **4. 何时更新或删除**
    - 更新：预览改为延迟渲染或需要显式点击才加载时，改写本用例的触发与观察方式。
    - 删除：仅当识别前不再展示图纸预览时。删除前把"用户必须能在识别前确认页范围"迁移到
      新的请求确认用例。
    """
    page.set_request(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(4, _png()),),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
            expected_inv_names=("INV 4",),
        )
    )

    assert page.page_combo.currentData() == 4
    assert page.page_combo.currentText().endswith("Page 4")
    assert len(page.canvas.scene().items()) == 1


def test_agent3_tree_selection_switches_to_detection_page(page: ElementRecognitionPage) -> None:
    """在结构树上选中节点时，预览要切到该节点所在页并选中它的检测框。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中树与画布联动的对外约定：选中某个 Node 时，页码下拉切到该 Node 被识别出的页面，画布
    上属于该 Node 的检测框进入选中态。

    **2. 必要性（出错时的后果）**
    用户核对结构时按节点逐个对照图纸。若选中节点后画布仍停在其他页，用户看到的是别的
    图纸，会把当前的框位错当成该节点的位置；若框不被选中，用户在满屏检测框中找不到对应
    对象，只能靠节点名猜位置，核对形同虚设。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_tree_publish_keeps_preview_and_clears_detached_selection``
    覆盖没有识别关联的节点不得沿用旧选中框；本用例覆盖有识别关联的节点必须正确联动，
    两者是同一联动规则的正反两面。

    **5. 何时更新或删除**
    - 更新：若节点与页面的关联方式变化（例如使用识别标注而非识别页），同步改写期望页与
      选中对象。
    - 删除：仅当结构树选中不再驱动预览时。删除前把"选中节点必须能定位到图纸上的框"迁移到
      新的联动用例。
    """
    second_node = NodeDraft(name="CBX02", recognition_id="p2:node:1")
    result = _result()
    result = replace(
        result,
        reviewed_tree=replace(
            result.reviewed_tree,
            invs=(
                *result.reviewed_tree.invs,
                InvDraft(
                    name="INV 2",
                    nodes=(second_node,),
                    recognition_id="p2:inv",
                ),
            ),
        ),
        pages=(
            *result.pages,
            ElementPageResult(
                page_number=2,
                inv_name="INV 2",
                image_width=100,
                image_height=100,
                detections=(
                    ElementDetection(
                        "p2:node:1",
                        "Node",
                        0.95,
                        BoundingBox(10, 10, 90, 90),
                        2,
                    ),
                ),
            ),
        ),
    )
    page.set_result(result, {1: _png(), 2: _png()})
    page.page_combo.setCurrentIndex(0)

    second_item = page.structure_tree.topLevelItem(1).child(0)
    page.structure_tree.setCurrentItem(second_item)

    assert page.page_combo.currentData() == 2
    assert page.canvas.scene().selectedItems()[0].data(0) == "p2:node:1"


def test_agent3_tree_shortcuts_cover_rename_delete_and_reordering(
    page: ElementRecognitionPage,
    monkeypatch,
) -> None:
    """结构树对外宣称的快捷键必须都存在，且各自触发对应的编辑动作。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中结构树快捷键的对外约定：改名、删除、新增子项、复制粘贴、同级排序以及按层级展开这些
    动作都注册了可用的按键绑定，按键触发后确实执行对应操作（删除需先确认）。

    **2. 必要性（出错时的后果）**
    快捷键是用户在结构树里高频使用的入口。若某个绑定被改名、遗漏或指向错误的动作，用户按
    熟悉的按键会得到无响应或错误结果：想删除却展开了层级、想粘贴却复制了别的节点，结构被
    改坏；更隐蔽的是按键静默失效，用户以为操作已完成，实际结构未变，导出结果与预期不符。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21）；该用例在
    ``ec0171e fix: 测试性能改进``（2026-09-21）中改为通过界面公布的按键绑定触发，避免
    绕过绑定直接调动作，从而能发现绑定丢失。未定位到针对该行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_add_child_shortcut_uses_count_style_sequence_names``
    专门覆盖新增子项的按键与命名，``test_agent3_tree_actions_add_rename_move_and_delete``
    走内部入口覆盖同样的动作实现；本用例覆盖"绑定齐全 + 按键可达"，三者互补。

    **5. 何时更新或删除**
    - 更新：新增或调整快捷键时，同步更新按键清单与触发后的期望；删除确认方式变化时改写
      删除断言。
    - 删除：仅当结构树不再提供快捷键时。删除前把"公布的绑定必须真实可用"迁移到新的树操作
      用例。
    """
    page.set_result(_result(), {})

    # Every binding the tree advertises must resolve to a real shortcut; a
    # dropped or renamed key raises StopIteration inside _shortcut.
    for sequence in (
        "F2",
        # Qt spells the Delete key "Del" in portable key-sequence text.
        "Del",
        "Alt+F",
        "Alt+D",
        "Alt+C",
        "Alt+V",
        "Alt+1",
        "Alt+2",
        "Alt+3",
        "Alt+Up",
        "Alt+Down",
    ):
        assert _shortcut(page, sequence).key().toString() == sequence

    inv_item = page.structure_tree.topLevelItem(0)
    page.structure_tree.setCurrentItem(inv_item.child(0))

    # F2 opens the inline name editor.
    _shortcut(page, "F2").activated.emit()
    assert page.structure_tree.state() == QAbstractItemView.State.EditingState

    # Alt+C / Alt+V copy and paste the selected Node.
    _shortcut(page, "Alt+C").activated.emit()
    page.structure_tree.setCurrentItem(inv_item)
    _shortcut(page, "Alt+V").activated.emit()
    assert len(page._tree.invs[0].nodes) == 2

    # Alt+Up / Alt+Down reorder the selected sibling.
    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(1)
    )
    _shortcut(page, "Alt+Up").activated.emit()
    assert page._selected_path() == (0, 0)

    # Alt+1 / Alt+2 drive the tree expansion level.
    _shortcut(page, "Alt+2").activated.emit()
    assert page.structure_tree.topLevelItem(0).isExpanded()
    _shortcut(page, "Alt+1").activated.emit()
    assert not page.structure_tree.topLevelItem(0).isExpanded()

    # Alt+D deletes the selected branch once deletion is confirmed.
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )
    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0)
    )
    _shortcut(page, "Alt+D").activated.emit()
    assert len(page._tree.invs[0].nodes) == 1


def test_agent3_tree_multi_selection_sorts_and_reorders_siblings(page: ElementRecognitionPage) -> None:
    """多选同级项时要按自然顺序排序，并能整块搬到指定兄弟之后。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中同级多选的对外约定：同时选中多个同级项后，排序把它们按人类阅读顺序排进原有位置
    （数字按数值比较），整块移动把选中的几项作为一个整体搬到目标兄弟之后，其余项相对
    顺序不变。

    **2. 必要性（出错时的后果）**
    图纸上的设备命名常带序号。若排序按字符比较，Node2 会排在 Node10 之后，用户按编号核对
    时顺序错乱；若整块移动把选中项打散或挪错位置，结构顺序与实际排布不符，导出后同行之间
    的对应关系错位，用户需手工逐个复原。

    **3. 回归背景**
    非回归用例：多选排序与整块移动能力随 ``fd69c4c WIP: Agent3``（2026-08-25）引入，
    未定位到针对该行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_ordering.py`` 覆盖排序与移动的底层算法（缺失键、稳定排序、身份比较等），
    本用例覆盖这些算法接入结构树后的选中与发布行为，属于下游集成，不能互相替代。

    **5. 何时更新或删除**
    - 更新：排序规则或整块移动的落点语义变化时，同步更新期望顺序。
    - 删除：仅当结构树不再支持多选排序/移动时。删除前把"多选必须整块搬移且按自然序排列"
      迁移到新的树排序用例。
    """
    result = _result()
    result = replace(
        result,
        reviewed_tree=replace(
            result.reviewed_tree,
            invs=(
                replace(
                    result.reviewed_tree.invs[0],
                    nodes=(
                        NodeDraft("Node10"),
                        NodeDraft("Fixed"),
                        NodeDraft("Node2"),
                    ),
                ),
            ),
        ),
    )
    page.set_result(result, {})
    inv_item = page.structure_tree.topLevelItem(0)
    inv_item.child(0).setSelected(True)
    inv_item.child(2).setSelected(True)

    page._sort_selected()
    assert [node.name for node in page._tree.invs[0].nodes] == [
        "Node2",
        "Fixed",
        "Node10",
    ]

    page._reorder_selected((0, 1), after=True)
    assert [node.name for node in page._tree.invs[0].nodes] == [
        "Fixed",
        "Node2",
        "Node10",
    ]


def test_agent3_tree_copy_paste_and_level_expansion(page: ElementRecognitionPage) -> None:
    """粘贴的结构必须是脱离识别关联的新对象，层级展开要按级别统一控制。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中复制粘贴与层级展开的对外约定：复制再粘贴生成的节点不继承原对象的识别关联（页锚点、
    检测标注、识别标识与表格引用），是等待用户重新命名的新对象；展开指令按给定层级展开
    或收起 INV 与 Node。

    **2. 必要性（出错时的后果）**
    若粘贴保留了识别关联，新节点会被误认为仍指向原来的图纸位置：界面上点它仍会跳到旧页、
    旧检测框，用户改完名称后该关联却指向了别的设备，结构数据出现"张冠李戴"；若展开指令
    语义错误，用户批量查看结构时要么全部折叠、要么无法收起，长结构难以浏览。

    **3. 回归背景**
    非回归用例：复制粘贴与展开能力随 ``fd69c4c WIP: Agent3``（2026-08-25）引入，
    未定位到针对该行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_node_derived_properties.py::test_pasted_node_drops_all_recognition_provenance``
    与 ``::test_pasted_inv_drops_all_recognition_provenance`` 覆盖粘贴对象内部保留/丢弃
    哪些识别字段；本用例覆盖用户实际走的树内复制粘贴与展开动作，是交互层的保护。

    **5. 何时更新或删除**
    - 更新：结构对象新增需要剥离的识别字段时，在相邻用例中补充；展开层级定义变化时同步
      调整断言。
    - 删除：仅当不再支持树内复制粘贴或层级展开时。删除前把"粘贴对象不得继承识别关联"迁移
      到新的树操作用例。
    """
    page.set_result(_result(), {})
    inv_item = page.structure_tree.topLevelItem(0)
    node_item = inv_item.child(0)
    page.structure_tree.setCurrentItem(node_item)
    page._copy_selected()
    page.structure_tree.setCurrentItem(inv_item)
    page._paste_to_selected()

    assert len(page._tree.invs[0].nodes) == 2
    assert page._tree.invs[0].nodes[1].recognition_id == ""
    assert page._tree.invs[0].nodes[1].rows[0].recognition_id == ""

    inv_item = page.structure_tree.topLevelItem(0)
    node_item = inv_item.child(0)
    page._expand_to_level(3)
    assert inv_item.isExpanded()
    assert node_item.isExpanded()
    page._expand_to_level(1)
    assert not inv_item.isExpanded()
    assert not node_item.isExpanded()


def test_agent3_tree_actions_add_rename_move_and_delete(
    page: ElementRecognitionPage,
    monkeypatch,
) -> None:
    """新增、改名、上下移动与删除都要落到结构上并发布给工作流。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中结构编辑动作的对外约定：新增节点后选中落到新项；上移把选中项与前一个兄弟交换；在
    树上改名直接更新结构里的名称；删除在用户确认后移除选中分支。每一步都通过
    ``review_changed`` 发布更新后的结构，新增节点按项目序列自动命名。

    **2. 必要性（出错时的后果）**
    这些是用户修正 AI 识别结构的基本手段。若某个动作只改了界面而不发布，用户看到的结构与
    实际保存的结构不一致，导出后错误依旧存在；若移动或删除定位错对象，用户会删掉相邻的
    正确节点，且没有任何撤销入口，只能重跑识别从头再来。

    **3. 回归背景**
    非回归用例：与 Agent3 页面同批引入（``0b71a57 WIP: Agent3``，2026-08-21），
    未定位到针对该行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_tree_shortcuts_cover_rename_delete_and_reordering``
    从按键绑定进入同样的动作，本用例从动作入口进入并检查发布结果；按键用例可能覆盖不到
    动作内部的发布逻辑，本用例可能覆盖不到绑定缺失，二者互补。

    **5. 何时更新或删除**
    - 更新：新增/改名/移动/删除的行为变化（例如引入撤销、改为多选删除）时，同步更新断言。
    - 删除：仅当结构不再由用户手工编辑时。删除前把"每次编辑都必须发布到工作流"迁移到新的
      结构编辑用例。
    """
    page.set_result(_result(), {})
    changes = []
    page.review_changed.connect(changes.append)

    inv_item = page.structure_tree.topLevelItem(0)
    page.structure_tree.setCurrentItem(inv_item)
    page._add_node()
    page._add_node()
    assert page._selected_path() == (0, 2)

    page._move_selected(-1)
    assert page._selected_path() == (0, 1)
    assert [node.name for node in changes[-1].invs[0].nodes] == [
        "CBX01",
        "CBX03",
        "CBX02",
    ]

    selected = page.structure_tree.currentItem()
    selected.setText(0, "Renamed Node")
    assert changes[-1].invs[0].nodes[1].name == "Renamed Node"

    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )
    page._delete_selected()
    assert [node.name for node in changes[-1].invs[0].nodes] == [
        "CBX01",
        "CBX02",
    ]


def _canvas_pixmap_item(canvas: DetectionCanvas) -> QGraphicsPixmapItem | None:
    return next(
        (
            item
            for item in canvas.scene().items()
            if isinstance(item, QGraphicsPixmapItem)
        ),
        None,
    )


def test_agent3_canvas_skips_rebuilding_an_unchanged_page_payload() -> None:
    """同一页面与图像再次下发时，画布不得重建场景，缩放/平移/选中都要保持。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中预览载入的对外约定：当页面内容与图像都没有变化时，重复载入直接复用现有场景；缩放
    比例、滚动位置、当前选中的检测框都保持原样；一旦页面内容真的变化（例如检测项被移除），
    场景仍要重建以反映新内容。

    **2. 必要性（出错时的后果）**
    用户每次编辑结构，工作流都会把同一页重新下发。若每次都重建场景，画布会重新解码大图并
    回到默认缩放与位置，用户刚放大的细节瞬间丢失、选中的框被清空，逐条核对无法进行；
    反之若内容变化也不重建，用户会看到已删除的检测框仍留在图上，误判识别结果。

    **3. 回归背景**
    行为由 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）引入：
    该提交为画布加入内容指纹比较，相同载荷直接复用场景，避免编辑结构时反复重建预览。
    本用例随该提交加入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_tree_publish_keeps_preview_and_clears_detached_selection``
    覆盖经由结构树发布这条路径，``test_agent3_preserves_page_tree_and_splitter_state_across_refresh``
    覆盖结构树与分栏状态；本用例直接覆盖画布载入的复用与变化两条分支。

    **5. 何时更新或删除**
    - 更新：画布内容指纹的判定范围变化（例如纳入更多字段）时，同步更新"哪些变化触发重建"
      的样例。
    - 删除：仅当预览不再复用场景时。删除前把"编辑结构不得重置用户视角"迁移到新的预览用例。
    """
    canvas = DetectionCanvas()
    canvas.resize(240, 180)
    canvas.show()
    page = _result().pages[0]
    image = _png()
    canvas.show_page(image, page)
    canvas.scale(4, 4)
    canvas.select_entity("p1:node:1")
    pixmap_item = _canvas_pixmap_item(canvas)
    node_rect = canvas._rects["p1:node:1"]
    horizontal = canvas.horizontalScrollBar()
    vertical = canvas.verticalScrollBar()
    horizontal.setValue(horizontal.maximum() // 2)
    vertical.setValue(vertical.maximum() // 2)
    scale = canvas.transform().m11()
    viewport_position = (horizontal.value(), vertical.value())

    canvas.show_page(image, page)

    assert canvas.transform().m11() == scale
    assert (horizontal.value(), vertical.value()) == viewport_position
    assert _canvas_pixmap_item(canvas) is pixmap_item
    assert canvas._rects["p1:node:1"] is node_rect
    assert canvas.scene().selectedItems()[0].data(0) == "p1:node:1"

    # A changed payload still redraws the scene.
    canvas.show_page(image, replace(page, detections=page.detections[:0]))
    assert _canvas_pixmap_item(canvas) is not pixmap_item
    assert not canvas._rects


def test_agent3_canvas_redraws_table_labels_after_language_change() -> None:
    """切换语言后，即使页面内容未变，表格框的标注也要按新语言重绘。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中标注语言刷新的对外约定：页面与图像完全相同，仅界面语言改变时，画布上表格框的文字
    标注也要更新为新语言的措辞，而不是因为"内容未变"被跳过。

    **2. 必要性（出错时的后果）**
    用户切换界面语言后，界面其余部分都变为所选语言，唯独图纸上的标注仍是旧语言。混用两种
    语言的界面会让用户怀疑切换未完全生效，中文用户也可能看不懂残留在图上的英文标注，失去
    标注本应提供的识别来源信息。

    **3. 回归背景**
    行为由 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）修正：
    该提交在画布的内容指纹里纳入按当前语言解析出的标注文字，否则语言切换后标注会因"页面
    未变"而被保留为旧文字。本用例随该提交加入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_canvas_skips_rebuilding_an_unchanged_page_payload``
    覆盖内容未变时复用场景；本用例正是该复用的必要补充，确保"语言变化"被视为内容变化。
    ``test_agent3_canvas_draws_table_bbox_with_recognition_source_label`` 覆盖标注的
    几何与来源显示。

    **5. 何时更新或删除**
    - 更新：标注措辞或语言资源键变化时，同步更新期望文字；若新增其他随语言变化的画布元素，
      应在本用例中一并覆盖。
    - 删除：仅当画布不再有文字标注时。删除前把"语言切换必须刷新画布标注"迁移到新的预览
      用例。
    """
    translations = TranslationManager.instance()
    previous_locale = translations.locale
    try:
        translations.locale = "en_US"
        canvas = DetectionCanvas()
        image = _png()
        page = ElementPageResult(
            1,
            "INV 1",
            100,
            100,
            table_bbox=BoundingBox(10, 20, 90, 80),
            table_bbox_source="yolo",
        )
        canvas.show_page(image, page)
        before = [
            item.text()
            for item in canvas.scene().items()
            if item.data(1) == "table_detection_label"
        ]
        assert before == ["YOLO detection"]
        translations.locale = "zh_CN"

        canvas.show_page(image, page)

        after = [
            item.text()
            for item in canvas.scene().items()
            if item.data(1) == "table_detection_label"
        ]
        # The shipped zh_CN wording, not another tr() lookup that would restate
        # whatever the production code resolves.
        assert after == ["YOLO 识别"]
    finally:
        translations.locale = previous_locale


def test_agent3_tree_publish_keeps_preview_and_clears_detached_selection(page: ElementRecognitionPage) -> None:
    """结构编辑回灌时不得重建预览，且没有识别关联的节点要清空画布选中。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中发布回灌的对外约定：树上编辑把新结构发布给工作流、再回灌到页面这一轮操作中，画布
    不重建、缩放不改变；若新选中的节点没有识别关联（例如用户新增的节点），画布上不能
    继续显示旧节点的选中框。

    **2. 必要性（出错时的后果）**
    用户在一棵长树上连续补节点时会持续触发这轮回灌。若每次回灌都重建预览，视角被反复
    打断；若新增节点沿用上一个节点的选中框，用户点画布任意位置都会被带回旧设备，看起来
    像"点了新节点却跳到别人身上"，很容易把改动写到错误的节点上。

    **3. 回归背景**
    行为由 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）修正：
    该提交让回灌复用预览场景，并在选中项失去识别关联时清空画布选中，此前会出现视角重置
    与残留选中。本用例随该提交加入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_canvas_skips_rebuilding_an_unchanged_page_payload``
    直接覆盖画布复用，``test_agent3_clicking_pasted_detached_node_clears_canvas_selection``
    覆盖粘贴节点后的清空；本用例走完整的"编辑→发布→回灌"链路，是端到端的保护。

    **5. 何时更新或删除**
    - 更新：新增节点改为自动分配识别关联时，需改写"清空选中"的断言并说明新的关联规则。
    - 删除：仅当结构编辑不再触发回灌时。删除前把"回灌不得重建预览或留下陈旧选中"迁移到
      新的发布用例。
    """
    result = _result()
    image = _png()
    page.set_result(result, {1: image})
    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0)
    )
    assert page.canvas.scene().selectedItems()

    def publish(tree):
        page.set_result(replace(result, reviewed_tree=tree), {1: image})

    page.review_changed.connect(publish)
    page.canvas.scale(3, 3)
    pixmap_item = _canvas_pixmap_item(page.canvas)
    scale = page.canvas.transform().m11()

    page._add_node()

    # The workflow round-trip must not rebuild the preview nor reset zoom.
    assert _canvas_pixmap_item(page.canvas) is pixmap_item
    assert page.canvas.transform().m11() == scale
    # The added Node has no recognition link, so no stale box stays selected.
    assert (
        page.structure_tree.currentItem().data(
            0, Qt.ItemDataRole.UserRole + 1
        )
        == ""
    )
    assert not page.canvas.scene().selectedItems()


def test_agent3_clicking_pasted_detached_node_clears_canvas_selection(page: ElementRecognitionPage) -> None:
    """选中粘贴出来的无关联节点时必须清空画布选中，切回有关联的节点则恢复。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中画布选中与树选中一致性约定：粘贴产生的节点不带识别关联，选中它时画布不能保留任何
    检测框的选中态；再选中带关联的节点时，其检测框应重新被选中。

    **2. 必要性（出错时的后果）**
    无关联节点是用户新补的、尚未对应到任何图纸位置。若它仍显示着上一个节点的选中框，用户
    会以为该新节点已经定位到某个设备，从而跳过核对；点击画布时还会被带到旧节点，编辑对象
    与屏幕显示不一致。

    **3. 回归背景**
    行为由 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）修正：
    该提交在选中项没有识别关联时清空画布选中，此前旧选中会残留并误导用户。本用例随该提交
    加入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_tree_publish_keeps_preview_and_clears_detached_selection``
    覆盖新增节点这条路径，本用例覆盖粘贴节点并在有关联/无关联之间来回切换，覆盖更完整的
    状态转换；``tests/test_agent3_node_derived_properties.py`` 覆盖粘贴对象的数据剥离。

    **5. 何时更新或删除**
    - 更新：粘贴节点改为自动匹配识别关联时，改写本用例的选中与清空期望。
    - 删除：仅当画布不再随树选中联动时。删除前把"无关联节点不得沿用旧选中"迁移到新的
      联动用例。
    """
    page.set_result(_result(), {1: _png()})
    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0)
    )
    assert page.canvas.scene().selectedItems()

    page._copy_selected()
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0))
    page._paste_to_selected()
    pasted = page.structure_tree.currentItem()
    assert pasted.data(0, Qt.ItemDataRole.UserRole + 1) == ""

    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0)
    )
    assert page.canvas.scene().selectedItems()

    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(1)
    )
    assert not page.canvas.scene().selectedItems()


def test_agent3_deleting_node_with_stale_widget_path_does_not_crash(
    page: ElementRecognitionPage,
    monkeypatch,
) -> None:
    """删除节点时工作流同步回灌、界面仍持有已删路径，读取必须容错而不能崩溃。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中删除动作的对外约定：删除会同步触发工作流回灌，回灌过程中控件可能还保存着刚被删除
    节点的位置；此时页面读取属性、收集问题或渲染都必须容忍该陈旧位置，删除流程要完整走完，
    并把选中落到删除后仍然存在的分支上。

    **2. 必要性（出错时的后果）**
    删除是评审中最常用的清理动作。若读取陈旧位置时抛异常，Qt 会静默吞掉槽函数里的错误：
    界面看起来删掉了，工作流却可能没收到最终结构，或选中停在不存在的节点上，后续编辑写到
    错误位置；用户在不报错的情况下丢掉数据，排查成本极高。

    **3. 回归背景**
    真实缺陷：删除节点后控件仍持有被删路径，读取过程会抛异常。修复提交为
    ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20），该提交让
    读取接口在路径失效时安全返回，并随提交加入本用例。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_tree_actions_add_rename_move_and_delete``
    覆盖删除正常路径的结果；本用例覆盖删除引发同步回灌时的陈旧位置边界，是删除动作的
    异常路径保护，二者互补。

    **5. 何时更新或删除**
    - 更新：删除改为异步或引入撤销后，需调整本用例对回灌时机与选中的期望。
    - 删除：仅当结构读取不再经过控件保存的位置时。删除前把"删除期间读取陈旧位置必须安全"
      迁移到新的删除用例。
    """
    result = _result()
    second = NodeDraft("CBX02", recognition_id="p1:node:2")
    result = replace(
        result,
        reviewed_tree=replace(
            result.reviewed_tree,
            invs=(
                replace(
                    result.reviewed_tree.invs[0],
                    nodes=(*result.reviewed_tree.invs[0].nodes, second),
                ),
            ),
        ),
    )
    page.set_result(result, {1: _png()})

    # The workflow publish runs synchronously while the widget still holds the
    # deleted Node's path, so readers must tolerate a stale path.  PySide
    # swallows an exception raised inside a slot, so assert the publish ran to
    # completion instead of relying on the traceback reaching pytest.
    published = []

    def publish(tree):
        page.set_result(replace(page._result, reviewed_tree=tree), {1: _png()})
        published.append(tree)

    page.review_changed.connect(publish)
    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(1)
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes,
    )

    page._delete_selected()

    assert published
    assert [node.name for node in page._tree.invs[0].nodes] == ["CBX01"]
    assert page.structure_tree.topLevelItem(0).childCount() == 1
    assert page.structure_tree.currentItem().data(
        0, Qt.ItemDataRole.UserRole + 1
    ) == "p1:inv"


def test_agent3_tree_edit_preserves_scroll_position(page: ElementRecognitionPage, qapp) -> None:
    """在长结构树里改名或外部刷新后，树的滚动位置都要保持不动。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中结构树渲染的对外约定：在几十个节点的长树上改名，或收到外部刷新（工作流回灌）后，
    树内容更新但垂直滚动位置不变，用户仍停留在原来的位置。

    **2. 必要性（出错时的后果）**
    评审一座电站的结构时，用户通常在树的中段逐个核对。若每次改名或回灌都跳回顶部，用户
    必须重新滚动几十行才能回到刚才的位置，逐条核对变成几乎不可能完成的操作，用户会放弃
    细致核对而直接确认。

    **3. 回归背景**
    行为由 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）修正：
    该提交在重建树内容前后保存并恢复滚动位置，此前重建会把滚动条送回顶部。本用例随该
    提交加入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent3_preserves_page_tree_and_splitter_state_across_refresh``
    覆盖展开/选中与分栏尺寸的保持，本用例专门覆盖长树的滚动位置与外部刷新这条通道，
    前者在短结构上验证，后者在长结构上验证，不可互相替代。

    **5. 何时更新或删除**
    - 更新：树改为虚拟化或分页加载时，同步改写滚动位置的观察方式。
    - 删除：仅当结构树不再整体重建时。删除前把"编辑与刷新不得让用户丢失浏览位置"迁移到
      新的树渲染用例。
    """
    page.resize(900, 300)
    page.show()
    nodes = tuple(NodeDraft(f"CBX{index:03d}") for index in range(1, 41))
    page.set_result(
        ElementRecognitionResult(
            reviewed_tree=ReviewedTree(invs=(InvDraft("INV 1", nodes=nodes),))
        ),
        {},
    )
    page._expand_to_level(2)
    qapp.processEvents()
    middle = page.structure_tree.topLevelItem(0).child(20)
    page.structure_tree.setCurrentItem(middle)
    scrollbar = page.structure_tree.verticalScrollBar()
    assert scrollbar.maximum() > 0
    scrollbar.setValue(scrollbar.maximum() // 2)
    qapp.processEvents()
    before = scrollbar.value()

    middle.setText(0, "CBX-renamed")
    qapp.processEvents()

    assert page.structure_tree.currentItem().text(0) == "CBX-renamed"
    assert page._tree.invs[0].nodes[20].name == "CBX-renamed"
    assert scrollbar.value() == before

    # An externally refreshed result must also keep the viewport in place.
    refreshed = replace(page._result, reviewed_tree=replace(page._tree))
    page.set_result(refreshed, {})
    qapp.processEvents()

    assert page.structure_tree.topLevelItem(0).child(20).text(0) == "CBX-renamed"
    assert scrollbar.value() == before
