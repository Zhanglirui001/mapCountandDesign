from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from weakref import ref

import pytest

from count_and_design.application.ai import BoundingBox
from count_and_design.application.ai_statistics import (
    AIStatisticsStage,
    AIStatisticsStageStatus,
    AIStatisticsWorkflow,
    AIStatisticsWorkflowError,
    DrawingContext,
    STRATEGY_MINERU_GLM,
    Agent1Cancelled,
    Agent1NoRelevantDrawingPagesError,
    Agent1ProviderError,
    Agent2OverallSiteError,
    Agent4ValidationService,
    DrawingPageType,
    ElementDetection,
    ElementPageResult,
    ElementRecognitionResult,
    FakePageClassificationProvider,
    LazyPageImages,
    NodeStringTableRow,
    NumStrDetail,
    OverallSiteExtraction,
    PageClassification,
    PageClassificationResult,
    RecognitionState,
    SourceReference,
    TrackerFieldValue,
    TrackerOcrFields,
    ValidationDifference,
    ValidationReport,
    element_review_to_validation_payload,
    import_agent4_payload_to_project,
    reviewed_tree_to_validation_payload,
    validation_report_to_export_payload,
)
from count_and_design.application.ai_statistics.info_recognition.overall_site import (
    STRATEGY_MINERU_GLM,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    ReviewedTree,
    TrackerQuantity,
)
from count_and_design.application.ai_statistics.provider_processes import classify
from count_and_design.gui.adapters import WorkspaceAIStatisticsViewModel
from conftest import (
    sample_agent2_extraction,
    sample_agent2_validation_payload,
    sample_agent3_reviewed_tree,
    sample_agent3_validation_payload,
)
from count_and_design.models import Project
from support_workspace import make_workspace

pytestmark = pytest.mark.integration


def _drive_to_agent2_result(
    workflow: AIStatisticsWorkflow,
    *,
    pdf_path: str | Path = "drawing.pdf",
    page_count: int = 1,
) -> AIStatisticsWorkflow:
    """Run Agent1, confirm it and complete Agent2, leaving Agent2 unreviewed."""

    workflow.load_pdf(pdf_path, page_count=page_count)
    workflow.run_page_classification()
    workflow.confirm_current_stage()
    workflow.complete_overall_site_recognition((sample_agent2_extraction(),))
    return workflow


def _drive_to_agent2_confirmed(
    workflow: AIStatisticsWorkflow,
    *,
    pdf_path: str | Path = "drawing.pdf",
    page_count: int = 1,
    extractions: tuple[OverallSiteExtraction, ...] | None = None,
) -> AIStatisticsWorkflow:
    """Drive to a confirmed Agent2 review, ready for Agent3."""

    workflow.load_pdf(pdf_path, page_count=page_count)
    workflow.run_page_classification()
    workflow.confirm_current_stage()
    if extractions is None:
        extractions = (sample_agent2_extraction(),)
    workflow.complete_overall_site_recognition(extractions)
    # The integrated Agent2 flow requires an explicit user direction.
    workflow.update_overall_site_orientation("P-N")
    workflow.confirm_current_stage()
    return workflow


def _drive_to_validation(
    workflow: AIStatisticsWorkflow,
    *,
    pdf_path: str | Path = "drawing.pdf",
    page_count: int = 1,
) -> AIStatisticsWorkflow:
    """Drive the sample Agent2 + Agent3 data all the way to an Agent4 report."""

    _drive_to_agent2_confirmed(workflow, pdf_path=pdf_path, page_count=page_count)
    workflow.complete_element_recognition(
        ElementRecognitionResult(reviewed_tree=sample_agent3_reviewed_tree())
    )
    workflow.confirm_current_stage()
    return workflow


@pytest.mark.regression
@pytest.mark.parametrize("edit", ["direction", "tracker_count"])
def test_workspace_reconfirms_returned_stages(qapp, tmp_path, monkeypatch, edit):
    workflow = _drive_to_agent2_result(
        AIStatisticsWorkflow(FakePageClassificationProvider()),
        pdf_path=tmp_path / "drawing.pdf",
    )
    workflow.update_overall_site_orientation("P-N")
    recognition, review, workspace, gateway = make_workspace(workflow, tmp_path)
    view_model = WorkspaceAIStatisticsViewModel(gateway, workspace)
    start_validation = Mock()
    monkeypatch.setattr(recognition, "_start_validation_locked", start_validation)

    review.confirm_stage_review(review.project_id, review.status()["revision"], 0, [], "Agent1 reviewed")
    assert workflow.snapshot.selected_stage == AIStatisticsStage.INFO_RECOGNITION
    assert view_model.confirm_current_stage() == AIStatisticsStage.ELEMENT_RECOGNITION.index
    page = ElementPageResult(
        1, "INV1", 1000, 1000,
        detections=(ElementDetection("node-1", "Node", 0.9, BoundingBox(10, 10, 200, 200), 1),),
    )
    workflow.complete_element_recognition(
        ElementRecognitionResult(reviewed_tree=sample_agent3_reviewed_tree(), pages=(page,))
    )
    workflow.confirm_current_stage()
    original_report = workflow.snapshot.validation_report
    original_extractions = workflow.snapshot.overall_site_extractions

    view_model.set_current_stage(AIStatisticsStage.PAGE_CLASSIFICATION.index)
    assert view_model.confirm_current_stage() == AIStatisticsStage.INFO_RECOGNITION.index
    assert workflow.snapshot.overall_site_extractions is original_extractions
    assert view_model.confirm_current_stage() == AIStatisticsStage.ELEMENT_RECOGNITION.index
    assert view_model.confirm_current_stage() == AIStatisticsStage.VALIDATION.index
    assert workflow.snapshot.validation_report is original_report
    start_validation.assert_not_called()
    assert set(review.stage_reviews) == {"0", "1", "2"}

    view_model.set_current_stage(AIStatisticsStage.INFO_RECOGNITION.index)
    if edit == "direction":
        view_model.update_overall_site_orientation("P-B")
    else:
        extraction, = original_extractions
        tracker, = extraction.tracker_ocr_fields
        tracker = replace(tracker, num_str_details=(NumStrDetail("9-STR", "20"),))
        view_model.update_overall_site_review(
            (replace(extraction, tracker_ocr_fields=(tracker,)),), "P-N"
        )
        assert workflow.agent2_tracker_definitions[0].total_count == 20

    assert set(review.stage_reviews) == {"0"}
    assert workflow.snapshot.stage_statuses[1:3] == (AIStatisticsStageStatus.NEEDS_CONFIRM,) * 2
    assert workflow.snapshot.validation_report is None
    assert workflow.snapshot.element_recognition_result is not None
    assert view_model.confirm_current_stage() == AIStatisticsStage.ELEMENT_RECOGNITION.index
    assert view_model.confirm_current_stage() == AIStatisticsStage.VALIDATION.index
    assert set(review.stage_reviews) == {"0", "1", "2"}
    start_validation.assert_called_once()


@pytest.mark.regression
def test_workspace_reconfirms_page_inv_names_from_saved_node_labels(qapp, tmp_path):
    extraction = replace(sample_agent2_extraction(), inv_list=("INV1", "INV3"))
    workflow = _drive_to_agent2_confirmed(
        AIStatisticsWorkflow(FakePageClassificationProvider()),
        pdf_path=tmp_path / "drawing.pdf",
        extractions=(extraction,),
    )
    recognition, _, workspace, gateway = make_workspace(workflow, tmp_path)
    view_model = WorkspaceAIStatisticsViewModel(gateway, workspace)
    invs = tuple(
        InvDraft(
            page=page,
            name=name,
            nodes=tuple(
                NodeDraft(
                    name=f"CBX{index}",
                    source=SourceReference(page_number=page, raw={"ocr_text": label}),
                )
                for index, label in enumerate(labels, start=1)
            ),
        )
        for page, name, labels in (
            (1, "INV 1", ("INV1-CBX01", "INV2-CBX02")),
            (2, "INV 3", ("INV3-CBX01",)),
        )
    )
    pages = tuple(
        ElementPageResult(inv.page, inv.name, 1000, 1000) for inv in invs
    )
    workflow.complete_element_recognition(
        ElementRecognitionResult(reviewed_tree=ReviewedTree(invs=invs), pages=pages)
    )

    view_model.set_current_stage(AIStatisticsStage.INFO_RECOGNITION.index)
    view_model.update_overall_site_review((replace(extraction, inv_list=("INV2", "INV3")),), "P-N")
    assert view_model.confirm_current_stage() == AIStatisticsStage.ELEMENT_RECOGNITION.index

    result = recognition.snapshot.element_recognition_result
    assert [page.inv_name for page in result.pages] == ["INV 2", "INV 3"]
    assert [inv.name for inv in result.reviewed_tree.invs] == ["INV 2", "INV 3"]
    assert [match.agent2_name for match in result.inv_name_matches] == ["INV2", "INV3"]
    assert [inv.nodes for inv in result.reviewed_tree.invs] == [inv.nodes for inv in invs]


def _agent3_table_row_result(
    *,
    tree_inv_name: str,
    tree_page: int,
    nodes: tuple[NodeDraft, ...],
    page_inv_name: str,
    page_number: int,
    table_rows: tuple[NodeStringTableRow, ...],
) -> ElementRecognitionResult:
    """An Agent3 result whose page carries OCR table rows."""

    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(
                InvDraft(
                    name=tree_inv_name,
                    page=tree_page,
                    recognition_id=f"p{tree_page}:inv",
                    nodes=nodes,
                ),
            ),
        ),
        pages=(
            ElementPageResult(
                page_number=page_number,
                inv_name=page_inv_name,
                image_width=100,
                image_height=100,
                table_rows=table_rows,
            ),
        ),
    )


@pytest.mark.integration
def test_ai_statistics_workflow_owns_stage_transitions(tmp_path) -> None:
    """保护 AI Statistics 工作流对四个阶段迁移的所有权。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 中
    ``AIStatisticsWorkflow`` 的对外阶段状态机：载入 PDF 后可以启动页面分类，
    分类产生结果后该阶段进入“结果就绪”并可点击、可确认，确认后选中阶段前进到
    信息识别且前一阶段标记为“已确认”。GUI 的 AI Statistics 标签页只负责展示，
    按钮可用性、阶段条跳转权限全部来自这份状态。依赖它的是
    ``src/count_and_design/gui/views/ai_statistics/tab.py`` 与
    ``src/count_and_design/gui/viewmodels/ai_statistics.py``，以及每一个点击
    Run AI / Confirm 的最终用户。

    **2. 必要性（出错时的后果）**
    如果阶段迁移不再由工作流统一裁决，用户可能在还没有分类结果时就确认进入
    下一步，或在无结果时反复点运行；Agent2/Agent3 拿不到上游输入会直接报错，
    或者带着空数据继续生成统计。更隐蔽的是“确认后仍停留在原阶段”这类错误：
    用户以为已经进入下一步并开始等待，实际什么都没发生，只能重启整个流程。

    **3. 回归背景**
    非回归用例。本用例与工作流的阶段状态机由 ``50cb3ef refactor: optimize
    framework`` 随该层重构一并引入，此后没有针对阶段迁移行为的缺陷修复提交，
    因此只有 ``integration`` 标记，没有 ``regression`` 标记。

    **4. 何时更新或删除**
    - 更新：阶段顺序、状态语义或确认条件变化时同步改写；例如新增阶段、允许跳过
      阶段、或确认按钮的启用条件改变时，本用例的观察点必须一起调整。
    - 删除：仅当这套阶段状态机被整体替换时。届时“谁有权推进阶段、何时允许确认”
      这条约定需要迁移到新状态机的测试中，不能在替换时丢掉。
    """

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    pdf_path = tmp_path / "drawing.pdf"

    workflow.load_pdf(pdf_path, page_count=3)
    assert workflow.snapshot.pdf_path == pdf_path
    assert workflow.is_run_enabled()
    assert workflow.snapshot.active_stage is None

    result = workflow.run_page_classification()

    assert result.total_pages == 3
    assert result.pages[0].page_number == 1
    assert workflow.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) == (
        AIStatisticsStageStatus.RESULT_READY
    )
    assert workflow.is_stage_clickable(AIStatisticsStage.PAGE_CLASSIFICATION)
    assert workflow.is_confirm_enabled(AIStatisticsStage.PAGE_CLASSIFICATION)

    snapshot = workflow.confirm_current_stage()

    assert snapshot.selected_stage == AIStatisticsStage.INFO_RECOGNITION
    assert snapshot.active_stage == AIStatisticsStage.INFO_RECOGNITION
    assert workflow.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) == (
        AIStatisticsStageStatus.CONFIRMED
    )
    assert workflow.is_confirm_enabled(AIStatisticsStage.INFO_RECOGNITION)


@pytest.mark.unit
def test_ai_statistics_contracts_keep_traceability_metadata() -> None:
    """保护校验差异对象上的可追溯元数据与报告通过判定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/models.py`` 中
    ``ValidationDifference`` 与 ``ValidationReport`` 的对外约定：每条差异必须
    完整保留来源页码、框选位置、置信度、模型版本与识别版本，且“通过”只能由真实
    差异数据推导——计算值与图纸读数一致才算通过。使用它们的是 Agent4 校验页与
    导出链路：复核人员要能回答“这条差异是哪个模型、哪次识别、哪一页做出的”，
    系统要能回答“这份报告是否允许放行/导入”。

    **2. 必要性（出错时的后果）**
    如果只保留框选位置而版本信息在构造报告时丢失，复核人员看到一个差异却无法
    判断它来自哪次识别，只能整卷重跑；如果“通过”的判定被写成恒真或忽略真实
    差异，系统会把不一致的报告标成通过，用户据此把错误的总串数导入 Count，
    后续统计与产品生成全部建立在错误工程量上。

    **3. 回归背景**
    非回归用例，随测试文件在 ``50cb3ef refactor: optimize framework`` 引入，
    没有对应的缺陷修复提交。2026-10 的测试整改把断言从“只检查框选位置”补强为
    同时检查置信度、模型版本、识别版本，并新增一条一致数据必须通过的反向断言，
    以避免期望值退化为恒真。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_agent4_validation_service_validates_agent2_and_agent3_payloads``
    覆盖载荷经校验服务生成报告的全路径；``::test_agent4_report_keeps_agent3_entity_links_for_navigation``
    覆盖另一类元数据（实体链接）。本用例是唯一直接构造差异与报告、单独钉住“通过”
    语义与来源版本字段的用例。

    **5. 何时更新或删除**
    - 更新：来源元数据字段增删、或“通过”的定义改变（例如允许容差、引入分级）
      时同步改写；此时应显式补上新的判定分支，而不是只改一两个字段断言。
    - 删除：仅当差异/报告模型被替换或校验判定移出模型层时；需要把“差异必须可
      追溯到识别版本”和“通过由真实差异推导”两条约定迁到新的判定实现上。
    """
    source = SourceReference(
        page_number=12,
        bbox=BoundingBox(1, 2, 30, 40),
        confidence=0.91,
        model_version="node-box-v1",
        recognition_version="agent3-draft",
        source="ultralytics:box",
    )
    report = ValidationReport(
        differences=(
            ValidationDifference(
                page_number=12,
                inv_name="INV1101",
                node_name="CBX01",
                calculated_total=71,
                ocr_total=74,
                source=source,
            ),
        )
    )

    difference = report.differences[0]
    assert difference.source.bbox.to_tuple() == (1, 2, 30, 40)
    assert difference.source.confidence == 0.91
    # The traceability versions must survive the ValidationDifference ->
    # ValidationReport path, not just the bbox.
    assert difference.source.model_version == "node-box-v1"
    assert difference.source.recognition_version == "agent3-draft"
    assert difference.diff == -3
    assert not report.passed

    # ``passed`` is derived from the real difference payload: a matching pair
    # passes while the mismatching pair above does not.
    matching = ValidationReport(
        differences=(
            ValidationDifference(
                page_number=12,
                inv_name="INV1101",
                node_name="CBX01",
                calculated_total=74,
                ocr_total=74,
                source=source,
            ),
        )
    )
    assert matching.passed


@pytest.mark.integration
def test_ai_statistics_viewmodel_presents_workflow_state(tmp_path) -> None:
    """保护 ViewModel 把工作流快照翻译成界面状态的方式。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/adapters/ai_statistics.py`` 的
    ``WorkspaceAIStatisticsViewModel`` 对外契约：把工作区的阶段、进度与可用性翻译成
    视图状态对象，包括运行按钮是否可用、各阶段确认按钮的三元组、各阶段的状态
    翻译键、已到达的最远阶段与当前阶段，以及上传时选定的 Project Type 和 EOR。
    消费方是 ``src/count_and_design/gui/views/ai_statistics/tab.py``：界面只读
    这份状态，再交给翻译层显示。Agent1–4 读的是工作流快照里的同一份选择。

    **2. 必要性（出错时的后果）**
    如果运行/确认的可用性翻译错误，用户会看到永远灰色的按钮而不知道差什么，
    或者在条件未满足时点到运行与确认，触发工作流层异常；如果阶段状态映射到
    错误的翻译键，界面会显示“等待”却是已完成、显示空白或另一种语言的兜底文案，
    用户无法判断当前流程走到哪里。

    **3. 回归背景**
    非回归用例，随测试文件在 ``50cb3ef refactor: optimize framework`` 引入，
    没有对应缺陷修复提交。2026-10 的测试整改把断言从英文兜底字符串改成翻译键，
    避免把界面文案锁定到某一种语言——这属于可维护性加固，不是行为修复。

    **4. 何时更新或删除**
    - 更新：视图状态字段增删、阶段数量变化、或翻译键命名调整时同步；新增字段
      时应在同一条用例内补齐观察点。
    - 删除：仅当 ViewModel 不再承担工作流到界面的翻译（例如界面直接订阅工作流
      快照）时；需要把“按钮可用性与阶段状态映射”的约定迁到新的呈现层。
    """
    recognition, _review, workspace, gateway = make_workspace(
        AIStatisticsWorkflow(FakePageClassificationProvider()), tmp_path
    )
    view_model = WorkspaceAIStatisticsViewModel(gateway, workspace)
    pdf_path = tmp_path / "drawing.pdf"

    assert not view_model.state.run_enabled

    # The adapter's load_pdf goes through the gateway, which validates the
    # file on disk.  This test only needs the workflow state, so drive the
    # recognition session directly and force one projection refresh.
    recognition.load_pdf(
        pdf_path,
        2,
        project_type="LYNX Plus Cluster",
        eor="EVS",
    )
    view_model._publish()
    assert view_model.state.run_enabled
    assert view_model.state.confirm_enabled == (False, False, False)
    assert view_model.state.project_type == "LYNX Plus Cluster"
    assert view_model.state.eor == "EVS"

    view_model.run_ai_model()
    assert view_model.state.stage_statuses[0].translation_key == (
        "ai_statistics.status.result_ready"
    )
    assert view_model.state.confirm_enabled[0]
    assert view_model.state.furthest_stage == 0

    next_stage = view_model.confirm_current_stage()

    assert next_stage == 1
    assert view_model.state.current_stage == 1
    assert view_model.state.stage_statuses[0].translation_key == (
        "ai_statistics.status.confirmed"
    )
    assert view_model.state.confirm_enabled[1]
    assert view_model.state.project_type == "LYNX Plus Cluster"
    assert view_model.state.eor == "EVS"


@pytest.mark.parametrize("replace_drawing", ["clear", "load", "restore"])
def test_finished_agent1_job_releases_old_page_cache(tmp_path, replace_drawing):
    class Classifier(FakePageClassificationProvider):
        def classify(self, pdf_path, page_count, **kwargs):
            result = super().classify(pdf_path, page_count, **kwargs)
            images = LazyPageImages(pdf_path, page_count, width=6000, height=6000)
            return replace(result, page_images=images)

    recognition, _review, _workspace, _gateway = make_workspace(
        AIStatisticsWorkflow(Classifier()), tmp_path
    )
    recognition.load_pdf(tmp_path / "drawing.pdf", 2)
    job_id = recognition.start().operation_id
    assert recognition.jobs.wait(job_id, 5).status == "succeeded"
    images = recognition.snapshot.page_classification.page_images
    images.cache_page(1, b"rendered page")
    old_cache = ref(images)
    del images

    if replace_drawing == "clear":
        recognition.clear_pdf()
    elif replace_drawing == "load":
        recognition.load_pdf(tmp_path / "other.pdf", 2)
    else:
        candidate = AIStatisticsWorkflow(Classifier())
        candidate.load_pdf(tmp_path / "other.pdf", 2)
        recognition.restore_drawing(candidate)

    assert old_cache() is None
    assert recognition.jobs.status(job_id).status == "succeeded"


def test_agent1_process_entry_forwards_revamp_pdf_and_progress(tmp_path, monkeypatch) -> None:
    pdf_path = tmp_path / "Revamp IBEX.pdf"
    pages = (PageClassification(1, DrawingPageType.ARRAY_LAYOUT.value),)
    thumbnails = {1: b"thumbnail"}
    result = PageClassificationResult(
        pages=pages,
        thumbnails=thumbnails,
        page_images=LazyPageImages(pdf_path, 1, width=600, height=900),
    )
    provider = Mock()

    def classify_pdf(path, page_count, *, eor, on_progress):
        assert path == pdf_path
        assert page_count == 1
        assert eor == "Revamp"
        on_progress(1, 1)
        return result

    provider.classify.side_effect = classify_pdf
    monkeypatch.setattr(
        "count_and_design.application.ai_statistics.page_classification.EmbeddingPageClassificationProvider",
        lambda: provider,
    )
    send = Mock()

    assert classify((str(pdf_path), 1, "Revamp"), send) == (pages, thumbnails, (600, 900))
    send.assert_called_once_with("progress", 1, 1)


@pytest.mark.integration
def test_fake_agent1_result_can_be_reviewed(tmp_path) -> None:
    """保护 Agent1 假数据的分页规则以及人工复核改写的持久化。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/page_classification.py``
    中 ``FakePageClassificationProvider`` 的确定性输出（总体布局页固定出现在
    特定的页码上，其余为阵列布局页），以及 ``workflow.py`` 中“用户在复核网格里
    改写某页类型后，新类型与人工确认状态被写入，同时缩略图和页面图仍随分类结果
    保留”的约定。依赖它的是离线演示、无外部服务的界面走查，以及所有以该假数据
    为起点的 Agent2/Agent3 用例——信息识别必须能在这份数据里找到总体布局页。

    **2. 必要性（出错时的后果）**
    如果人工改写页类型没有被保存，用户以为已把某页改成阵列布局，Agent3 却仍按
    旧类型取页，导致识别页集合与预期不符；如果改成总体布局的页面没有进入可运行
    集合，信息识别会提示“没有可用的总体布局页”而无法继续；如果改写把缩略图和
    页面图丢掉，复核网格会变成空白，用户失去判断依据。

    **3. 回归背景**
    非回归用例。假数据 provider 与页面分类输出由 ``6e06988 feat: Implement
    Agent1 page classification with category vectors and PDF rendering`` 引入，
    本用例同批加入；此后没有针对该行为的缺陷修复提交。测试文件与生产代码里的
    假 provider 是同一批功能的一部分，因此没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_tab.py`` 的多条用例把该假数据当作前置（例如
    ``::test_upload_cancel_returns_to_empty_state``），但只把它当输入，不检查
    分页规则；``tests/test_agent2_overall_site.py`` 覆盖真实 Agent2 抽取。本用例
    是唯一钉住假 provider 分页规律，并验证人工改写后缩略图/页面图不丢失的用例。

    **5. 何时更新或删除**
    - 更新：假 provider 的分页规律变化（哪些页是总体布局）或复核结果结构改变时
      同步；若把假 provider 移出生产代码，应同步更新用例的引用路径。
    - 删除：仅当 Agent1 复核接口被替换、或该假 provider 被删除时；届时“人工改写
      必须持久化且不丢图”的约定要迁到新复核实现的测试中。
    """
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", page_count=4)

    result = workflow.run_page_classification()
    thumbnails = result.thumbnails
    page_images = result.page_images

    assert [page.page_type for page in result.pages] == [
        DrawingPageType.ARRAY_LAYOUT.value,
        DrawingPageType.ARRAY_LAYOUT.value,
        DrawingPageType.OVERALL_LAYOUT.value,
        DrawingPageType.ARRAY_LAYOUT.value,
    ]
    assert result.pages[0].source.model_version == "fake-agent1-v1"

    snapshot = workflow.update_page_classification(
        1,
        DrawingPageType.OTHER.value,
    )

    reviewed = snapshot.page_classification.pages[0]
    assert reviewed.page_type == DrawingPageType.OTHER.value
    assert reviewed.state == RecognitionState.USER_CONFIRMED
    assert snapshot.page_classification.thumbnails == thumbnails
    assert snapshot.page_classification.page_images == page_images


class FailingAgent1Provider:
    def classify(self, *_args, **_kwargs):
        raise Agent1ProviderError("embedding service unavailable")


class IrrelevantPdfAgent1Provider:
    def classify(self, *_args, **_kwargs):
        return PageClassificationResult(
            pages=(
                PageClassification(
                    page_number=1,
                    page_type=DrawingPageType.OTHER.value,
                    purpose="unknown",
                ),
            )
        )


class CancellingAgent1Provider:
    """Agent1 provider whose run reports a user cancellation."""

    def classify(self, *_args, **_kwargs):
        raise Agent1Cancelled("Page classification was cancelled.")


@pytest.mark.integration
def test_workflow_rejects_pdf_without_layout_pages(tmp_path) -> None:
    """保护“上传的 PDF 与当前项目无关时必须明确拒绝并可重试”的约定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 的页面
    分类校验，以及 ``.../page_classification.py`` 中“既没有阵列布局页也没有
    总体布局页”这类输入错误：工作流抛出明确的业务错误，把页面分类阶段置为失败，
    不留下可确认的分类结果，并保持运行入口可用以便换图纸重试。GUI 会把该错误
    翻译成“该 PDF 可能不是本项目的图纸，请上传正确的图纸”提示给用户。

    **2. 必要性（出错时的后果）**
    如果无关 PDF 被放行，后续 Agent2 找不到总体布局页、Agent3 找不到阵列布局页，
    用户会在几步之后才撞到空结果或莫名其妙的上游错误，浪费一次完整流程；更糟的
    是如果空数据被当成有效结果继续走完，错误统计会被导入 Count，污染工程量。

    **3. 回归背景**
    非回归用例。空页/无关页的错误处理由 ``9e27218 feat: add error handling for
    blank and irrelevant PDFs in AI statistics workflow`` 引入，本用例同批加入，
    此后没有针对该行为的缺陷修复提交，因此没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_workflow_records_agent1_failure_and_allows_retry``
    覆盖通用的 Agent1 失败记录与重试，不针对“无关图纸”这一业务分支；
    ``tests/test_ai_statistics_tab.py::test_pdf_with_zero_pages_is_reported_as_having_no_readable_pages``
    覆盖 UI 层的另一条错误（无可读页，实为零字节守卫）。本用例是“无关图纸被拒且
    可重试”这条分支的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：错误类型、错误文案或“可重试”状态语义变化时同步；若校验移交到上传
      环节单独实现，应把断言搬到新位置。
    - 删除：仅当“图纸相关性校验”不再由工作流承担、或该错误类型被移除时；删除前
      需在承接该职责的模块测试中保留“无关输入必须明确失败且不产出结果”的约定。
    """
    workflow = AIStatisticsWorkflow(IrrelevantPdfAgent1Provider())
    workflow.load_pdf(tmp_path / "unrelated.pdf", 1)

    with pytest.raises(
        Agent1NoRelevantDrawingPagesError,
        match="may not be a drawing for the current project",
    ):
        workflow.run_page_classification()

    assert workflow.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) == (
        AIStatisticsStageStatus.FAILED
    )
    assert workflow.snapshot.page_classification is None
    assert not workflow.is_confirm_enabled(
        AIStatisticsStage.PAGE_CLASSIFICATION
    )
    assert workflow.is_run_enabled()


@pytest.mark.integration
def test_workflow_records_agent1_failure_and_allows_retry(tmp_path) -> None:
    """保护 Agent1 运行失败时被记录为失败状态并可再次运行。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 中
    ``run_page_classification`` 的失败路径：当页面分类提供方抛出运行错误时，
    工作流把页面分类阶段置为失败、把原始错误信息写入快照供界面显示，并保持
    运行入口可用，让用户可以再次点击运行。依赖它的是 GUI 的错误提示与重试按钮，
    以及直接调用该同步入口的非 GUI 调用方。

    **2. 必要性（出错时的后果）**
    如果失败没有被写入状态，界面可能一直显示“运行中”，用户既看不到失败原因也
    无法再次运行，只能重启应用；如果错误信息被吞掉，用户无法区分是外部识别
    服务不可用、网络问题还是图纸本身有问题，也无从决定是重试还是换图纸。

    **3. 回归背景**
    非回归用例，随页面分类功能在 ``6e06988 feat: Implement Agent1 page
    classification with category vectors and PDF rendering`` 引入，此后没有针对
    该失败记录行为的缺陷修复提交，因此没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_workflow_rejects_pdf_without_layout_pages``
    覆盖一条特定的业务错误分支；``tests/test_ai_statistics_tab.py::test_agent1_failure_is_shown_and_can_be_retried``
    在控件层覆盖提示与重试。本用例是工作流层“失败被记录且入口仍可用”的直接保护。

    **5. 何时更新或删除**
    - 更新：错误记录字段、失败状态语义或运行入口的可用条件变化时同步。
    - 删除：仅当失败处理被移到别的协调层时；届时“失败必须可见且可重试”的约定
      需要迁移到新协调器的测试中，不能只保留 UI 层断言。
    """
    workflow = AIStatisticsWorkflow(FailingAgent1Provider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 1)

    with pytest.raises(Agent1ProviderError):
        workflow.run_page_classification()

    assert workflow.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) == (
        AIStatisticsStageStatus.FAILED
    )
    assert workflow.snapshot.error_message == "embedding service unavailable"
    assert workflow.is_run_enabled()


@pytest.mark.integration
def test_workflow_resets_running_state_after_cancellation(tmp_path) -> None:
    """保护用户取消 Agent1 后工作流回到可重新运行的状态。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 中
    ``run_page_classification`` 的取消分支：当分类提供方报告用户取消时，工作流
    把页面分类阶段恢复为等待、清空进度、不残留“运行中”状态，并保持运行入口可用。
    本用例特意通过工作流自己的同步运行入口触发取消，而不是在测试里手工调用取消
    方法，确保被验证的是产品入口上的行为。

    **2. 必要性（出错时的后果）**
    如果取消后状态仍停留在运行中，界面会永久禁用运行按钮，用户无法重新识别，
    只能重启应用；如果进度没有清零，进度条会停在中途，用户以为任务仍在处理而
    继续等待。取消是用户误触或想换图纸时的逃生路径，失效的代价是流程被卡死。

    **3. 回归背景**
    非回归用例，随页面分类功能在 ``6e06988 feat: Implement Agent1 page
    classification with category vectors and PDF rendering`` 引入。2026-10 的测试
    整改把前置改成“提供方主动报告取消”，并改为经由工作流运行入口驱动，以覆盖真实
    的取消分支；这属于加固，不对应缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_agent1.py::test_concurrent_classify_propagates_cancellation``
    覆盖提供方内部的协作式取消（上游）；``tests/test_ai_statistics_tab.py`` 的取消
    用例覆盖界面按钮（下游）。本用例是工作流层“取消后状态复位”的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：取消语义、进度字段或状态复位范围变化时同步；若取消改为可恢复的暂停，
      需要新增对应分支而不是删除本用例。
    - 删除：仅当运行入口不再处理取消（改由独立取消命令统一负责）时；需要把
      “取消后必须回到可运行且不残留进度”的约定迁到新的取消实现测试上。
    """
    workflow = AIStatisticsWorkflow(CancellingAgent1Provider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 1)

    # Drive the workflow's own run entry point: the snapshot reset must come
    # from run_page_classification's Agent1Cancelled branch, not from a manual
    # cancel_page_classification() call in the test.
    with pytest.raises(Agent1Cancelled):
        workflow.run_page_classification()

    assert workflow.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) == (
        AIStatisticsStageStatus.WAITING
    )
    assert workflow.snapshot.classification_progress_total == 0
    assert workflow.is_run_enabled()

@pytest.mark.integration
def test_agent4_validation_service_validates_agent2_and_agent3_payloads() -> None:
    """保护 Agent2/Agent3 载荷经校验服务生成报告并导入 Count 的完整链路。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/validation/service.py``
    中校验服务与导出序列化的对外行为，以及
    ``.../validation/import_to_count.py`` 的导入行为：从 Agent2 的追踪器汇总与
    Agent3 的已审阅结构两个载荷出发，生成逐 INV、逐节点、按追踪器基数的“计算值
    与图纸读数”比较，再序列化成 Count 导入结构并写入工程。消费方是 Agent4 校验
    页的显示与下载/导入按钮，以及最终要把校验结果落实为工程量表的用户。

    **2. 必要性（出错时的后果）**
    如果汇总、比较或序列化出错，用户看到并且导入的是一份错误的串数表：后续产品
    生成、压降与材料统计全部错误。导出结构若混入仅供 Agent3/Agent4 导航使用的
    内部标识，或把页面信息带进导入载荷，导入端会写进多余数据甚至解析失败，
    使“下载的报告”无法变回一个可用的 Count 工程。

    **3. 回归背景**
    非回归用例。最初以 ``test_agent4_validation_service_uses_mock_json_parameters``
    的形式在 ``5859ad5 feat: validation for AI statistics`` 引入，后在
    ``49dc6fa chore: link workflow`` 改名，没有对应的缺陷修复提交，因此没有
    ``regression`` 标记。2026-10 的整改把自证式的总量断言换成字面期望值。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_agent4_validation_marks_missing_layout_ocr_as_failed``
    与 ``::test_agent4_node_comparison_shows_union_of_table_rows_and_structure``
    分别覆盖“读数缺席”和“表行并集”两个分支；
    ``tests/test_agent3_node_derived_properties.py::test_agent4_payload_gets_resolved_ocr_count_after_rename``
    覆盖改名后的读数解析。本用例是唯一覆盖“载荷→报告→导出→导入”完整链路的保护。

    **5. 何时更新或删除**
    - 更新：载荷字段、比较口径、导出结构或导入映射变化时同步；字段新增时应补上
      对应的字面期望，而不是用被测函数复算期望。
    - 删除：仅当校验与导入改由另一条管线承担时；需要把“报告必须能无损导出并导入
      Count”这条约定迁到新管线的端到端用例中。
    """
    tracker_totals_payload = sample_agent2_validation_payload()
    structure_payload = sample_agent3_validation_payload()

    tracker_totals = tracker_totals_payload["tracker_totals"]
    assert set(tracker_totals_payload) == {
        "tracker_totals",
        "grand_total",
        "inv_string_counts",
    }
    assert tracker_totals
    for tracker_total in tracker_totals:
        assert set(tracker_total) == {"tracker_type", "power_counts", "total"}
        assert sum(tracker_total["power_counts"].values()) == tracker_total["total"]
    report = Agent4ValidationService().validate(
        tracker_totals_payload,
        structure_payload,
    )

    assert report.reviewed_tree.project_type == "LYNX"
    first_total = tracker_totals[0]
    first_power, first_count = next(iter(first_total["power_counts"].items()))
    assert report.tracker_totals[0].fields[0].name == first_power
    assert report.tracker_totals[0].fields[0].value == str(first_count)
    assert report.inv_comparisons[0].inv_name == "INV1"
    assert report.inv_comparisons[0].page == 12
    assert report.inv_comparisons[0].calculated_total == 125
    assert report.inv_comparisons[0].ocr_total == 128
    assert report.inv_comparisons[0].diff == 3
    assert report.inv_comparisons[1].calculated_total == 319
    assert report.inv_comparisons[1].diff == 0

    # 9-string: 5 + 6 + 8 + 0; 13-string: 2 + 0 + 0 + 19.
    assert {
        comparison.tracker_type: comparison.structure_total
        for comparison in report.tracker_comparisons
    } == {"9-string": 19, "13-string": 21}
    assert report.calculated_grand_total == 40
    assert report.ocr_grand_total == tracker_totals_payload["grand_total"]

    payload = validation_report_to_export_payload(report)
    assert payload["project_type"] == "LYNX"
    assert payload["invs"][0]["page"] == 12
    assert payload["length_identifiers"] == [
        {"name": "str", "label": "Fs6a"},
        {"name": "str_a", "label": "BYD"},
    ]
    first_node = payload["invs"][0]["nodes"][0]
    assert "ocr_string_count" not in first_node
    assert "tracker_num" not in first_node
    first_entry = first_node["rows"][0]["racking_entries"][0]
    assert first_entry == {
        "rackings": "3N",
        "offset": {"length_str": "12str"},
    }

    project = Project()
    import_agent4_payload_to_project(project, payload)
    assert project.project_type == "LYNX"
    assert project.length_identifiers[0].name == "str"
    assert project.length_identifiers[0].label == "Fs6a"
    assert project.invs[0].name == "INV1"
    assert project.invs[0].nodes[0].special_row == 0.0
    assert project.invs[0].nodes[0].rows[0].racking_entries[0].rackings == "3N"
    assert (
        project.invs[0]
        .nodes[0]
        .rows[0]
        .racking_entries[0]
        .offset.length_str
        == "12str"
    )
    assert {rackings.name for rackings in project.rackings_list} >= {"3N", "3S"}
    assert not report.passed


@pytest.mark.integration
def test_agent4_validation_marks_missing_layout_ocr_as_failed() -> None:
    """保护“图纸上读不到读数”不会被当成“读数为零”而通过校验。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/validation/service.py``
    对“结构里有节点但缺少图纸读数”的处理：该节点的计算值与读数都记为零，但必须
    显式标记读数缺席，因此该节点不通过，并使所属 INV 也不通过。这是给复核人员看的
    “这里没读到，需要人工确认”的信号。

    **2. 必要性（出错时的后果）**
    如果缺席被当成读数为零，YOLO 漏检或 OCR 失败导致的缺失会被报告成“计算值与
    读数一致”，用户看到全部通过便直接放行，整串漏识别悄悄进入 Count。此类错误
    恰恰是最难人工发现的，因为它没有产生任何差异数字。

    **3. 回归背景**
    非回归用例，随框图表格识别能力在 ``db90a33 feat: yolo recognize block
    diagramme`` 引入，此后没有针对该判定分支的缺陷修复提交，因此没有
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_agent4_validation_service_validates_agent2_and_agent3_payloads``
    覆盖正常的读数比较；``::test_agent4_node_comparison_shows_union_of_table_rows_and_structure``
    覆盖表行有读数而结构无累计值的相反场景。本用例是唯一钉住“读数缺席必须判不通过”
    的用例。

    **5. 何时更新或删除**
    - 更新：读数缺席的表示方式或通过判定变化时同步；如果将来对缺席给出独立告警码，
      应在此处补充码值断言。
    - 删除：仅当校验不再区分“零”与“未读到”时；但那样等于放弃了漏识别的自动
      暴露，删除前必须确认另有机制承担该风险。
    """
    tree = ReviewedTree(
        invs=(
            InvDraft(
                name="INV1101",
                page=1,
                nodes=(
                    NodeDraft(
                        name="INV1101-CBX-12",
                        ocr_string_count=96,
                        has_ocr_string_count=True,
                        tracker_counts=(TrackerQuantity("12-string", 8),),
                    ),
                    NodeDraft(
                        name="Node7",
                        ocr_string_count=0,
                        has_ocr_string_count=False,
                        tracker_counts=(),
                    ),
                ),
            ),
        ),
    )
    payload = reviewed_tree_to_validation_payload(tree)
    report = Agent4ValidationService().validate(
        {"tracker_totals": [], "grand_total": 96},
        payload,
    )

    node_comparison = report.inv_comparisons[0].nodes[1]
    assert node_comparison.node_name == "Node7"
    assert node_comparison.calculated_total == 0
    assert node_comparison.ocr_total == 0
    assert node_comparison.ocr_total_present is False
    assert not node_comparison.passed
    assert not report.inv_comparisons[0].passed


@pytest.mark.integration
def test_agent4_report_keeps_agent3_entity_links_for_navigation() -> None:
    """保护校验报告保留 Agent3 实体链接、而导出的 Count 载荷剔除链接。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/validation/service.py``
    的两个对外序列化行为：生成校验报告时保留 INV 与节点的识别实体链接，使 Agent4
    校验页可以双击某一行回到 Agent3 中对应的页面与节点；生成 Count 导入载荷时
    则必须剔除这些链接，因为导入端只认识业务结构。消费方是 Agent4 校验页的跳转
    交互，以及读取导入载荷的 Count 工程。

    **2. 必要性（出错时的后果）**
    如果报告不保留实体链接，节点重名或被改名后双击会跳到错误的页面或节点，复核
    人员改错对象；如果链接混进了导入载荷，导入端会带入仅供 AI 流程使用的内部
    标识，属于向业务数据写入不该存在的内容，也可能让严格的解析失败。

    **3. 回归背景**
    非回归用例（未加 ``regression`` 标记）。实体链接能力由 ``cb3229d fix:
    易用性改进，允许用户双击Agent4中的行跳转到Agent3中对应页面和Node，允许用户
    右键消除issue`` 作为易用性修复引入，本用例在 ``ec0171e fix: 测试性能改进``
    补齐，此后没有针对该行为的缺陷修复提交，故不标 ``regression``。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_tab.py::test_agent4_double_click_returns_to_agent3_inv_page``、
    ``::test_agent4_double_click_returns_to_agent3_node`` 与
    ``::test_agent4_table_only_row_opens_source_page`` 在 Qt 层覆盖跳转结果，属于
    下游。本用例是“报告保留链接 + 导入载荷剔除链接”这一对约定的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：实体链接字段改名、跳转由别的键承担、或导入载荷结构变化时同步；两侧
      约定要一起看，别只改其中一侧。
    - 删除：仅当校验页不再提供回跳、或 Count 导入改为接受链接字段时；届时需在
      承接方测试中保留相应约定。
    """
    tree = ReviewedTree(
        invs=(
            InvDraft(
                name="INV1",
                page=12,
                recognition_id="p12:inv",
                nodes=(
                    NodeDraft(
                        name="Node1",
                        ocr_string_count=9,
                        has_ocr_string_count=True,
                        tracker_counts=(TrackerQuantity("9-string", 1),),
                        recognition_id="p12:node:1",
                    ),
                ),
            ),
        ),
    )

    report = Agent4ValidationService().validate(
        {"tracker_totals": [], "grand_total": 9},
        reviewed_tree_to_validation_payload(tree),
    )

    comparison = report.inv_comparisons[0]
    assert comparison.recognition_id == "p12:inv"
    assert comparison.nodes[0].recognition_id == "p12:node:1"
    # The Count import payload must stay free of Agent3 navigation links.
    payload = validation_report_to_export_payload(report)
    assert "recognition_id" not in payload["invs"][0]
    assert "recognition_id" not in payload["invs"][0]["nodes"][0]


@pytest.mark.integration
def test_agent4_node_comparison_shows_union_of_table_rows_and_structure() -> None:
    """保护校验报告的节点明细显示表行与结构的并集而非交集。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/validation/service.py``
    在逐 INV 构造比较时的行为：已被人工审阅的图纸表格行，如果没有任何结构节点
    消费它，仍要作为一条只有读数、计算值为零的比较行出现，使节点明细展示“表格
    识别结果”和“已审阅结构”的并集。消费方是 Agent4 校验页的节点明细与差异列表。

    **2. 必要性（出错时的后果）**
    如果只展示交集，YOLO 没定位到、或复核时被误删的表格行会从校验里彻底消失，
    用户看到其余行全部一致，误以为该 INV 没问题；一整串漏识别因此不会被任何
    差异数字提示，最终作为漏项进入 Count。

    **3. 回归背景**
    缺陷是 Agent4 只收到“已审阅结构”，图纸表格里未被结构消费的行完全不进入比较，
    节点明细因此丢失漏检行并可能显示为一致。该缺陷由 ``5cad0ea fix: 修复未将OCR
    识别表格中的Node完整传到Agent4的问题``（2026-09-21）修复：新增携带表格行的
    校验载荷并把比较改为并集；本用例同提交加入，直接锁定该修复，只是未加
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_agent4_payload_attaches_table_rows_to_renamed_inv_branch``
    与 ``::test_agent4_payload_drops_table_rows_of_a_deleted_inv_branch`` 覆盖表行
    归属的上游序列化；``::test_workflow_agent4_keeps_table_only_nodes_from_agent3_pages``
    覆盖全流程版本并带 ``regression`` 标记。本用例在服务层直接钉住并集算法。

    **5. 何时更新或删除**
    - 更新：表行归属规则、并集比较口径或差异列表结构变化时同步。
    - 删除：仅当 Agent4 不再需要展示漏检行（例如改由独立告警呈现）时；需要把
      “漏检行必须可见”的约定迁到新的呈现或告警测试中。
    """
    tree = ReviewedTree(
        invs=(
            InvDraft(
                name="INV1101",
                page=13,
                nodes=(
                    NodeDraft(
                        name="INV1101-CBX-01",
                        ocr_string_count=88,
                        has_ocr_string_count=True,
                        tracker_counts=(TrackerQuantity("11-string", 8),),
                    ),
                ),
            ),
        ),
    )
    payload = reviewed_tree_to_validation_payload(tree)
    payload["table_rows"] = [
        {
            "inv_name": "INV1101",
            "page": 13,
            "node": "INV1101-CBX-01",
            "string_number": 88,
        },
        {
            "inv_name": "INV1101",
            "page": 13,
            "node": "INV1101-CBX-02",
            "string_number": 66,
        },
    ]

    report = Agent4ValidationService().validate(
        {"tracker_totals": [], "grand_total": 154},
        payload,
    )

    inv = report.inv_comparisons[0]
    # The matched row stays a single structure Node; the table row YOLO
    # missed is appended so Node Details shows the union, not the
    # intersection.
    assert [node.node_name for node in inv.nodes] == [
        "INV1101-CBX-01",
        "INV1101-CBX-02",
    ]
    table_only = inv.nodes[1]
    assert table_only.calculated_total == 0
    assert table_only.ocr_total == 66
    assert table_only.ocr_total_present is True
    assert table_only.diff == 66
    assert not table_only.passed
    assert table_only.source.page_number == 13
    assert inv.ocr_total == 154
    assert not inv.passed
    assert [difference.node_name for difference in report.differences] == [
        "INV1101-CBX-01",
        "INV1101-CBX-02",
    ]


@pytest.mark.unit
def test_agent4_payload_attaches_table_rows_to_renamed_inv_branch() -> None:
    """保护 INV 改名后页面表行仍归属改名后的分支。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/validation/service.py``
    在把 Agent3 结果序列化为校验载荷时的归属规则：图纸页面在识别时记录的 INV
    名称不会被改名操作回写，但节点自身的页面锚点仍在，因此表行必须按锚点归到
    改名后的 INV 分支，而不是按页面上的旧名称寻找分支。

    **2. 必要性（出错时的后果）**
    如果按页面旧名称归属，改名后的表行会找不到对应分支而被丢弃，该 INV 的校验
    少掉整行读数，漏检不再可见；如果错误地挂到另一个同名或相似名的 INV，则会
    产生虚假差异，用户去查一个根本不存在的问题。

    **3. 回归背景**
    与表行并集同属一个缺陷面：Agent4 只拿到结构、图纸表行丢失，复核改名后更难
    察觉。修复提交为 ``5cad0ea fix: 修复未将OCR识别表格中的Node完整传到Agent4的
    问题``（2026-09-21），本用例同提交加入并锁定“改名不影响表行归属”，未额外加
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_agent4_payload_drops_table_rows_of_a_deleted_inv_branch``
    覆盖分支被删除的反例；``::test_agent4_node_comparison_shows_union_of_table_rows_and_structure``
    覆盖服务层的并集结果。``tests/test_inv_name_matching.py`` 覆盖名称匹配本身，
    不涉及 Agent4 载荷归属。本用例是“改名后表行不丢”的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：INV 改名机制、页面锚点字段或载荷归属规则变化时同步。
    - 删除：仅当 Agent4 载荷改由实体标识而非名称归属时；届时需改用标识断言并
      保留“改名不得改变历史数据归属”的约定。
    """
    result = _agent3_table_row_result(
        tree_inv_name="INV1101-FIXED",
        tree_page=13,
        nodes=(
            NodeDraft(
                name="INV1101-CBX-01",
                source=SourceReference(page_number=13),
                recognition_id="p13:node:1",
                ocr_string_count=88,
                has_ocr_string_count=True,
            ),
        ),
        page_inv_name="INV1101",
        page_number=13,
        table_rows=(
            NodeStringTableRow("INV1101-CBX-01", 88),
            NodeStringTableRow("INV1101-CBX-02", 66),
        ),
    )

    payload = element_review_to_validation_payload(result)

    # The page keeps the recognition-time INV name; the Node page anchor
    # still binds its table rows to the renamed branch.
    assert {
        row["inv_name"] for row in payload["table_rows"]
    } == {"INV1101-FIXED"}
    assert [row["node"] for row in payload["table_rows"]] == [
        "INV1101-CBX-01",
        "INV1101-CBX-02",
    ]


@pytest.mark.unit
def test_agent4_payload_drops_table_rows_of_a_deleted_inv_branch() -> None:
    """保护所属 INV 分支被删除后表行不再被强行归属。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/validation/service.py``
    的边界行为：当图纸页面原本属于的 INV 分支已被删除、且页面上没有任何节点能
    提供归属锚点时，该页的表行不再附加到任何分支，校验载荷里不产生对应的比较行。

    **2. 必要性（出错时的后果）**
    如果仍按页面上的旧名称强行归属，会出现一条属于已删除分支的幽灵比较行：
    要么在报告里凭空多出一个 INV 的读数，要么把这段读数算到别的 INV 上，用户
    据此调整结构却找不到对应图纸，产生无解差异。

    **3. 回归背景**
    同属 ``5cad0ea fix: 修复未将OCR识别表格中的Node完整传到Agent4的问题``
    （2026-09-21）：Agent4 开始接收图纸表行后，必须同时明确“分支已删除时怎么办”，
    否则会引入新的幽灵行。本用例与修复同批加入，未加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_agent4_payload_attaches_table_rows_to_renamed_inv_branch``
    是同一规则的正例（分支改名为可归属）；本用例是删除分支的反例。两者合起来
    界定归属规则，缺一不可。

    **5. 何时更新或删除**
    - 更新：删除 INV 的操作语义变化、或页面锚点被加入删除后的空分支时同步。
    - 删除：仅当 Agent4 载荷不再附带表行时；届时“已删除分支不得产生比较行”的
      约定应随表行机制一起移除或迁移。
    """
    result = _agent3_table_row_result(
        tree_inv_name="INV2",
        tree_page=14,
        nodes=(),
        page_inv_name="INV1",
        page_number=13,
        table_rows=(NodeStringTableRow("INV1-CBX-01", 8),),
    )

    payload = element_review_to_validation_payload(result)

    # INV1's branch was deleted, so its page has no comparison row left to
    # attach the table OCR reference to.
    assert payload["table_rows"] == []


@pytest.mark.integration
def test_workflow_passes_adapted_real_agent2_data_to_agent4() -> None:
    """保护工作流把真实 Agent2 抽取适配后交给校验服务的接线。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 在确认
    结构后驱动校验时的行为：把已复核的 Agent2 抽取适配成两份载荷——按模块功率
    汇总的追踪器总量，以及带节点追踪器计数的结构；真实抽取里的模块型号、功率、
    追踪器明细都必须按契约进入载荷。使用这条链路的是 Agent4 校验页，以及所有
    依赖“Agent2 真实数据能到达校验服务”的产品路径。

    **2. 必要性（出错时的后果）**
    如果适配错位（功率与计数配错、追踪器类型归一错误、结构计数丢失），校验报告
    的数字会整体失真：用户看到的总量与图纸对不上，却无法判断是识别问题还是
    传输问题，可能据此修改结构以迁就错误数字。

    **3. 回归背景**
    非回归用例。Agent2 到 Agent4 的适配入口由 ``0a2769c feat: Add
    build_agent4_validation_input function and integrate into AIStatisticsWorkflow``
    引入，本用例同批加入，没有对应的缺陷修复提交。2026-10 的整改把结构载荷的
    期望改为字面值，避免再用被测序列化函数复算期望。

    **4. 与其他测试的关系**
    ``tests/test_agent2_overall_site.py::test_build_agent4_input_preserves_duplicate_module_columns``
    等用例覆盖载荷构造的上游函数；``tests/test_ai_statistics_workflow.py::test_agent4_validation_service_validates_agent2_and_agent3_payloads``
    覆盖服务的比较逻辑。本用例是唯一保护“工作流把两份适配后的载荷交给校验服务”
    这条接线的用例。

    **5. 何时更新或删除**
    - 更新：Agent2 抽取结构、适配字段或校验服务入参变化时同步；应继续使用字面
      期望，避免期望与实现同源。
    - 删除：仅当工作流不再负责适配（改由服务或独立适配器负责）时；需要把“真实
      Agent2 数据必须完整到达校验”的约定迁到新边界。
    """
    validation_service = Mock(wraps=Agent4ValidationService())
    workflow = AIStatisticsWorkflow(
        FakePageClassificationProvider(),
        validation_service=validation_service,
    )

    def field(label: str, value: str) -> TrackerFieldValue:
        return TrackerFieldValue(label=label, meaning="", value=value)

    extraction = OverallSiteExtraction(
        page_number=1,
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=field("MODULE MODEL", "ABC"),
                module_stc_dc_rating_w=field("POWER", "400W"),
                string_count=field("STRING COUNT", "123"),
                num_str=field("Num-STR", "13-STR"),
                num_str_details=(NumStrDetail("13-STR", "7"),),
            ),
        ),
    )

    _drive_to_agent2_confirmed(
        workflow,
        pdf_path="runtime-agent4-test.pdf",
        extractions=(extraction,),
    )
    element_result = ElementRecognitionResult(
        reviewed_tree=sample_agent3_reviewed_tree()
    )
    workflow.complete_element_recognition(element_result)
    workflow.confirm_current_stage()

    validation_service.validate.assert_called_once()
    tracker_totals_payload, structure_payload = (
        validation_service.validate.call_args.args
    )
    assert tracker_totals_payload == {
        "tracker_totals": [
            {
                "tracker_type": "13-string",
                "power_counts": {"400W": 7},
                "total": 7,
            }
        ],
        "grand_total": 7,
        "inv_string_counts": [],
    }
    # Literal expectations for the structure payload: recomputing it through
    # element_review_to_validation_payload would move both sides together.
    assert structure_payload["table_rows"] == []
    assert [
        [
            (tracker["tracker_type"], tracker["tracker_count"])
            for tracker in node["tracker_num"]
        ]
        for inv in structure_payload["invs"]
        for node in inv["nodes"]
    ] == [
        [("9-string", 5), ("13-string", 2)],
        [("9-string", 6), ("13-string", 0)],
        [("9-string", 8), ("13-string", 0)],
        [("9-string", 0), ("13-string", 19)],
    ]


@pytest.mark.regression
@pytest.mark.integration
def test_workflow_agent4_keeps_table_only_nodes_from_agent3_pages() -> None:
    """回归：全流程生成的 Agent4 报告必须包含仅存在于图纸表格的节点。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 从 Agent1
    到 Agent4 的整条流水线在确认后生成的报告：图中 OCR 表格有、但没有被结构节点
    消费的行，也必须出现在 INV 的节点明细中并判为不通过。这是用户按整卷流程拿到
    的最终报告应具备的性质。

    **2. 必要性（出错时的后果）**
    若这条并集只存在于服务层、工作流却只把已审阅结构传给校验，用户在全流程中得到
    的报告会缺少漏检行并显示为一致，直接下载/导入后漏串进入 Count——这正是本用例
    所锁定的后果。

    **3. 回归背景**
    缺陷：Agent4 此前只接收“已审阅结构”，OCR 表格中 YOLO 未定位或被复核删除的
    节点完全不进入比较，节点明细缺行且可能整体判为通过。修复：``5cad0ea fix:
    修复未将OCR识别表格中的Node完整传到Agent4的问题``（2026-09-21）引入携带表格
    行的校验载荷，并把工作流改为传递完整 Agent3 结果而不是仅传审阅树。本用例同
    提交加入，并显式标注 ``regression``。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_agent4_node_comparison_shows_union_of_table_rows_and_structure``
    在服务层直接验证并集；``::test_agent4_payload_attaches_table_rows_to_renamed_inv_branch``
    与 ``::test_agent4_payload_drops_table_rows_of_a_deleted_inv_branch`` 覆盖表行
    归属。本用例是全流程 + 最终报告层唯一带 ``regression`` 保护的并集用例。

    **5. 何时更新或删除**
    - 更新：流水线阶段顺序、确认触发校验的方式或报告结构变化时同步。
    - 删除：仅当最终报告不再由工作流生成时；需要把“漏检行必须进入最终报告”的
      约定迁到新的报告生成路径，绝不能因为重构而丢掉这条回归保护。
    """
    workflow = _drive_to_agent2_confirmed(
        AIStatisticsWorkflow(FakePageClassificationProvider())
    )

    result = _agent3_table_row_result(
        tree_inv_name="INV1101",
        tree_page=13,
        nodes=(
            NodeDraft(
                name="INV1101-CBX-01",
                source=SourceReference(page_number=13),
                recognition_id="p13:node:1",
                ocr_string_count=88,
                has_ocr_string_count=True,
                tracker_counts=(TrackerQuantity("11-string", 8),),
            ),
        ),
        page_inv_name="INV1101",
        page_number=13,
        table_rows=(
            NodeStringTableRow("INV1101-CBX-01", 88),
            NodeStringTableRow("INV1101-CBX-02", 66),
        ),
    )
    workflow.complete_element_recognition(result)
    snapshot = workflow.confirm_current_stage()

    inv = snapshot.validation_report.inv_comparisons[0]
    assert [node.node_name for node in inv.nodes] == [
        "INV1101-CBX-01",
        "INV1101-CBX-02",
    ]
    assert inv.nodes[1].calculated_total == 0
    assert inv.nodes[1].ocr_total == 66
    assert not inv.nodes[1].passed
    assert not inv.passed


def _invalidate_via_agent2_review(workflow: AIStatisticsWorkflow) -> None:
    workflow.set_current_stage(AIStatisticsStage.INFO_RECOGNITION.index)
    workflow.update_overall_site_review((sample_agent2_extraction(),), "P-B")


def _invalidate_via_agent3_rerun(workflow: AIStatisticsWorkflow) -> None:
    workflow.set_current_stage(AIStatisticsStage.ELEMENT_RECOGNITION.index)
    workflow.begin_element_recognition()


@pytest.mark.regression
@pytest.mark.parametrize(
    "invalidate",
    [_invalidate_via_agent2_review, _invalidate_via_agent3_rerun],
    ids=["agent2-review-edit", "agent3-rerun"],
)
@pytest.mark.integration
def test_review_edit_or_agent3_rerun_invalidates_stale_agent4_report(
    tmp_path,
    invalidate,
) -> None:
    """回归：编辑 Agent2 复核或重跑 Agent3 必须作废旧的 Agent4 报告。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 的两条
    入口语义：在已经生成校验报告之后，用户保存编辑过的 Agent2 复核数据，或从
    基础识别阶段重新运行 Agent3，都必须把旧报告清空、把校验阶段置回等待，同时
    保留 Agent3 的审阅结果本身。参数化分别覆盖“编辑 Agent2 复核”和“重跑 Agent3”
    两条路径。

    **2. 必要性（出错时的后果）**
    如果不作废，用户改完复核数据后仍能下载并导入上一版报告：这份报告的串数是拿
    旧结构与新复核数据之前的输入算出来的，与当前工程不一致，导入 Count 后形成
    隐蔽的错账。用户可以重复下载，问题不会自动暴露。

    **3. 回归背景**
    缺陷：编辑 Agent2 复核或重跑 Agent3 后，已生成的 Agent4 报告没有被作废，仍
    停留为可下载状态，Agent3 与 Agent4 的串数因此不同步。修复：``ad56091 fix:
    修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）在 Agent2 复核保存与
    Agent3 重跑入口清空报告并把校验阶段置回等待。本用例（当时是两个独立用例）
    同提交加入并标 ``regression``；2026-10 整改把两条等价路径合并为参数化用例。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_workflow_assembles_unmapped_agent1_pages_and_invalidates_agent4``
    覆盖 Agent3 审阅编辑触发的作废；``::test_workflow_allows_agent3_rerun_after_confirmation``
    覆盖确认后重跑不崩溃。本用例是“编辑复核 / 重跑 Agent3 两条入口都要作废旧报告”
    的唯一工作流层保护。

    **5. 何时更新或删除**
    - 更新：任一条作废入口改变、新增编辑路径（如直接改结构）时，应把新路径加入
      参数化，而不是只改现有分支。
    - 删除：仅当报告改为带版本标记、不再依赖作废机制时；需要把“过期报告不得被
      下载/导入”的约定迁移到版本校验的实现测试中。
    """
    workflow = _drive_to_validation(
        AIStatisticsWorkflow(FakePageClassificationProvider()),
        pdf_path=tmp_path / "drawing.pdf",
    )
    snapshot = workflow.snapshot
    assert snapshot.selected_stage == AIStatisticsStage.VALIDATION
    assert (
        workflow.snapshot.validation_report.inv_comparisons[0].inv_name == "INV1"
    )
    assert workflow.status_for(AIStatisticsStage.VALIDATION) == (
        AIStatisticsStageStatus.RESULT_READY
    )
    # The generated report was actually derived from the Agent3 structure.
    assert snapshot.validation_report.inv_comparisons[0].nodes[0].diff == 3

    invalidate(workflow)

    # Agent4 compared the structure against the previous reviews; the edit
    # must not leave that report downloadable.
    assert workflow.snapshot.validation_report is None
    assert workflow.status_for(AIStatisticsStage.VALIDATION) == (
        AIStatisticsStageStatus.WAITING
    )
    # The Agent3 review itself survives; only the derived report is stale.
    assert (
        workflow.snapshot.element_recognition_result.reviewed_tree.invs[0].name
        == "INV1"
    )


@pytest.mark.integration
@pytest.mark.parametrize("keep_second_failed_page", [False, True])
def test_agent2_partial_failure_keeps_successes_after_agent1_review(tmp_path, keep_second_failed_page):
    pdf_path = tmp_path / "drawing.pdf"
    classification = FakePageClassificationProvider().classify(pdf_path, 8)
    provider = Mock()
    provider.classify.return_value = replace(classification, page_images=classification.thumbnails)
    recognizer = Mock()
    workflow = AIStatisticsWorkflow(provider, overall_site_recognizer=recognizer)
    workflow.load_pdf(pdf_path, page_count=8)
    workflow.run_page_classification()
    if keep_second_failed_page:
        workflow.update_page_classification(2, DrawingPageType.OVERALL_LAYOUT.value)
    workflow.confirm_current_stage()
    successful = replace(sample_agent2_extraction(), page_number=8, inv_list=("INV8",))
    failed = tuple(OverallSiteExtraction(
        page_number=number,
        warnings=(f"Page {number}: MinerU returned no table coordinates.",),
        raw={"extraction_status": "failed"},
    ) for number in ((2, 3) if keep_second_failed_page else (3,)))
    recognizer.recognize_pages.return_value = (*failed, successful)

    with pytest.raises(Agent2OverallSiteError, match=r"Page 3: MinerU"):
        workflow.run_overall_site_recognition()

    info_stage = AIStatisticsStage.INFO_RECOGNITION
    assert workflow.status_for(info_stage) is AIStatisticsStageStatus.FAILED
    assert workflow.snapshot.overall_site_extractions == (*failed, successful)
    saved, _ = workflow.decode_history(workflow.history_payload(), pdf_path)
    assert saved.overall_site_retry_pending
    assert saved.overall_site_extractions == (*failed, successful)
    workflow.set_current_stage(AIStatisticsStage.PAGE_CLASSIFICATION.index)
    workflow.update_page_classification(3, DrawingPageType.OTHER.value)
    workflow.confirm_current_stage()
    assert workflow.snapshot.overall_site_extractions == (
        (failed[0], successful) if keep_second_failed_page else (successful,)
    )

    recognizer.recognize_pages.reset_mock()
    recovered = replace(sample_agent2_extraction(), page_number=2, inv_list=("INV2",))
    recognizer.recognize_pages.return_value = (recovered,)
    result = workflow.run_overall_site_recognition()
    if keep_second_failed_page:
        recognizer.recognize_pages.assert_called_once_with({2: classification.thumbnails[2]})
        assert result == (recovered, successful)
    else:
        recognizer.recognize_pages.assert_not_called()
        assert result == (successful,)
    assert workflow.status_for(info_stage) is AIStatisticsStageStatus.NEEDS_CONFIRM
    assert not workflow.snapshot.overall_site_retry_pending


@pytest.mark.integration
def test_overall_site_retry_run_detects_previous_results(tmp_path) -> None:
    """已完成的 Agent2 运行会被标记为可重试，直到 Agent1 重新运行。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 中判断
    “下次 Agent2 运行是否为重试”的对外行为：只有当信息识别阶段是当前选中的阶段、
    且已经存在 Agent2 的抽取结果或已产生过结果状态时，才算重试；一旦切回页面
    分类阶段，即使已有结果也不再算重试。UI 用这一标记决定是否提示重试、是否把
    表格定位切换到更适合重试的策略。

    **2. 必要性（出错时的后果）**
    如果重试判断过窄，用户第一次识别效果不佳后点重试，工作流仍按默认定位方式
    重跑，用户反复失败却以为重试没有生效；如果判断过宽，一次全新的识别会被当成
    重试而改用非默认策略，产生意料之外的结果与提示，用户也无法理解为何策略变了。

    **3. 回归背景**
    非回归用例。Agent2 的重试机制由 ``d61e17a feat: implement overall site
    extraction retry mechanism with MinerU strategy`` 引入，本用例同批加入，此后
    没有针对重试判定的缺陷修复提交，因此没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_overall_site_retry_keeps_glm_vision_and_switches_locator``
    覆盖重试时的策略切换；``::test_overall_site_not_retry_after_agent1_edit_and_reconfirm``
    覆盖 Agent1 编辑后不再重试；``::test_overall_site_rerun_enabled_after_agent3``
    覆盖到达 Agent3 后仍可重试。本用例负责重试判定本身。

    **5. 何时更新或删除**
    - 更新：重试判定的状态依据或阶段要求变化时同步；页数等无关输入不应再回到
      判定里，若回归必须补上能区分它的观察点。
    - 删除：仅当工作流不再区分首次运行与重试时；届时需要把“重试语义”的约定从
      界面的重试提示一起迁移或明确移除。
    """

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", page_count=4)
    workflow.run_page_classification()
    workflow.confirm_current_stage()

    assert not workflow.is_overall_site_retry_run()

    workflow.complete_overall_site_recognition((sample_agent2_extraction(),))

    assert workflow.is_overall_site_retry_run()

    # Retry detection only applies while Info Recognition is the selected
    # stage; page_count plays no part in the decision.
    workflow.set_current_stage(AIStatisticsStage.PAGE_CLASSIFICATION.index)

    assert not workflow.is_overall_site_retry_run()


@pytest.mark.parametrize(
    (
        "env_strategy",
        "expected_strategy",
        "expected_uses_glm",
        "expected_vision_provider",
    ),
    [
        pytest.param(
            "yolo_glm",
            STRATEGY_MINERU_GLM,
            True,
            "openrouter",
            id="glm",
        ),
    ],
)
@pytest.mark.integration
def test_overall_site_retry_keeps_glm_vision_and_switches_locator(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    env_strategy: str,
    expected_strategy: str,
    expected_uses_glm: bool,
    expected_vision_provider: str,
) -> None:
    """重试只把表格定位从 YOLO 换成 MinerU，不改变视觉读取提供方。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 在重试时
    重新配置 Agent2 的行为：表格定位方式切换到 MinerU，但视觉读取提供方必须保持
    与环境策略一致——配置为 GLM 的运行继续用 GLM，配置为 Claude 的运行继续用
    Claude。参数化分别覆盖这两种环境策略。

    **2. 必要性（出错时的后果）**
    如果重试顺带切换了提供方，一个原本走 GLM 的现场会在重试时静默改用 Claude/
    Bedrock，或反之：产生非预期的第三方服务调用、额度与计费，并且不同模型的读数
    差异让用户以为“重试后结果变差了”。用户只想换一个表格定位方式，不该承担这种
    隐性变化。

    **3. 回归背景**
    非回归用例，但锁定一次行为变更：``0c6a720 feat: 将Agent2表格识别切换到
    GLM5.3flash``（2026-09-17）为 Agent2 引入按视觉提供方区分策略的行为，并把
    原用例改写为“重试保留视觉提供方、只换定位器”。此前用例只验证重试会切到
    MinerU，未覆盖提供方保持。2026-10 的整改把两种策略合并为参数化用例；没有
    对应的缺陷修复提交，故不加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent2_overall_site.py::test_agent2_config_prefers_its_own_openrouter_model``
    等用例覆盖 Agent2 配置读取本身（上游）。本用例是唯一保护“重试不改动视觉
    提供方”的用例，与 ``::test_overall_site_retry_run_detects_previous_results``
    配合界定重试语义。

    **5. 何时更新或删除**
    - 更新：新增视觉提供方、策略命名变化或重试不再由工作流配置时同步，并把新
      策略加入参数化表。
    - 删除：仅当重试机制被移除时；删除前应确认不再有“重试不得改变提供方”的
      需求，否则把约定迁到新的运行配置入口。
    """

    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("AGENT2_OVERALL_TABLE_STRATEGY", env_strategy)
    workflow = _drive_to_agent2_result(
        AIStatisticsWorkflow(FakePageClassificationProvider()),
        pdf_path=tmp_path / "drawing.pdf",
    )

    recognizer = Mock()
    workflow._overall_site_recognizer = recognizer
    configured = workflow._configure_overall_site_recognizer(
        retry=workflow.is_overall_site_retry_run(),
    )

    assert configured is recognizer
    assert recognizer.config.strategy == expected_strategy
    assert recognizer.config.uses_glm is expected_uses_glm
    assert recognizer.config.vision_provider == expected_vision_provider


@pytest.mark.integration
def test_overall_site_not_retry_after_agent1_edit_and_reconfirm(
    tmp_path,
) -> None:
    """保护 Agent1 复核并重新确认后，下游 Agent2 结果被作废、不再算重试。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 的级联
    作废行为：用户修改某页类型并确认页面分类后，Agent2 的抽取结果、追踪器总量
    与信息识别阶段状态都被清回等待，重试标记随之不再成立。依赖它的是改了图纸
    页类型后继续往下走的用户。

    **2. 必要性（出错时的后果）**
    如果不作废，Agent2 重试会拿基于旧页集合的结果当作基础，或者界面提示“可重试”
    却实际保留着与新输入不匹配的数据，校验报告与当前图纸不一致，用户据此导入
    错误统计。

    **3. 回归背景**
    非回归用例。由 ``b8afa1b feat: add progress validation and invalidation for
    Agent2 and downstream stages`` 引入 Agent1 变更后作废下游的行为，本用例同批
    加入，没有对应的缺陷修复提交，因此没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_page_classification_rerun_enabled_after_agent2``
    覆盖反向的“重跑 Agent1 会清空 Agent2 结果”；``::test_review_edit_or_agent3_rerun_invalidates_stale_agent4_report``
    覆盖更下游的作废。本用例专门钉住作废后的重试判定与阶段状态。

    **5. 何时更新或删除**
    - 更新：页面分类编辑的作废范围、或重试判定依据变化时同步。
    - 删除：仅当 Agent1 变更不再连带作废下游时；但那样会重新引入陈旧数据风险，
      删除前必须确认有替代的新鲜度保证机制。
    """
    workflow = _drive_to_agent2_result(
        AIStatisticsWorkflow(FakePageClassificationProvider()),
        pdf_path=tmp_path / "drawing.pdf",
        page_count=4,
    )

    assert workflow.is_overall_site_retry_run()

    workflow.set_current_stage(AIStatisticsStage.PAGE_CLASSIFICATION.index)
    workflow.update_page_classification(
        3,
        DrawingPageType.ARRAY_LAYOUT.value,
    )
    workflow.confirm_current_stage()

    assert not workflow.is_overall_site_retry_run()
    assert workflow.snapshot.overall_site_extractions == ()
    assert workflow.status_for(AIStatisticsStage.INFO_RECOGNITION) == (
        AIStatisticsStageStatus.WAITING
    )


@pytest.mark.integration
def test_overall_site_rerun_enabled_after_agent3(tmp_path) -> None:
    """保护已到达 Agent3 后仍可回退重跑 Agent2，并清除旧结构。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 的可回退
    语义：即使流程已经跑到结构识别阶段，用户切回信息识别阶段后，运行 Agent2 的
    入口仍然可用、重试标记成立；一旦重新开始 Agent2，旧的 Agent3 结果被清空，
    避免新旧数据混用。依赖它的是发现 Agent2 抽取有误、需要回退重做的用户。

    **2. 必要性（出错时的后果）**
    如果回退后入口被禁用，用户只能重启整个流程或带着错误的上游数据继续，无法
    修正；如果旧的 Agent3 结构没有被清掉，后续会拿它与新 Agent2 数据一起生成
    校验报告，产生前后不匹配的串数。

    **3. 回归背景**
    非回归用例。由 ``a2edf73 feat: add rerun validation and invalidation for
    Agent1, Agent2, and Agent3 stages`` 引入各阶段重跑与作废能力，本用例同批加入，
    没有对应的缺陷修复提交，因此没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_page_classification_rerun_enabled_after_agent2``
    覆盖 Agent1 侧的对等能力；``::test_overall_site_retry_run_detects_previous_results``
    覆盖重试判定本身；``tests/test_agent3_workflow_ui.py::test_workflow_allows_agent3_rerun_after_confirmation``
    覆盖 Agent3 重跑不崩溃。本用例钉住 Agent2 回退重跑与旧结构清除。

    **5. 何时更新或删除**
    - 更新：允许回退的阶段范围、重跑入口的可用条件或作废范围变化时同步。
    - 删除：仅当流程改为不可回退的一次性向导时；届时“回退必须清理下游派生结果”
      的约定需明确改为禁止回退的产品规则。
    """
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", page_count=4)
    classification = workflow.run_page_classification()
    workflow.complete_page_classification(
        replace(
            classification,
            page_images={3: b"overall-layout-page"},
        )
    )
    workflow.confirm_current_stage()
    workflow.complete_overall_site_recognition((sample_agent2_extraction(),))
    workflow.update_overall_site_review(
        (sample_agent2_extraction(),),
        "P-B",
    )
    workflow.confirm_current_stage()
    workflow.complete_element_recognition(
        ElementRecognitionResult(reviewed_tree=sample_agent3_reviewed_tree())
    )

    workflow.set_current_stage(AIStatisticsStage.INFO_RECOGNITION.index)

    assert workflow.is_overall_site_run_enabled()
    assert workflow.is_overall_site_retry_run()
    workflow.begin_overall_site_recognition()
    assert workflow.status_for(AIStatisticsStage.INFO_RECOGNITION) == (
        AIStatisticsStageStatus.RUNNING
    )
    assert workflow.snapshot.element_recognition_result is None


@pytest.mark.integration
def test_page_classification_rerun_enabled_after_agent2(tmp_path) -> None:
    """保护已有 Agent2 结果时仍可重跑 Agent1，并清空下游抽取结果。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 的重跑
    语义：在已经产生 Agent2 抽取结果之后，切回页面分类阶段仍可再次运行 Agent1；
    开始运行时，Agent2 的抽取结果被清空，页面分类阶段进入运行中。依赖它的是
    换了图纸或需要重新划分页类型的用户。

    **2. 必要性（出错时的后果）**
    如果运行入口被禁用，用户改完输入却无法重新分类，只能重启应用；如果旧的
    Agent2 抽取结果没有被清掉，后续重试或继续流程会把新旧两批页数据混在一起，
    校验报告出现无法解释的差异。

    **3. 回归背景**
    非回归用例。由 ``a2edf73 feat: add rerun validation and invalidation for
    Agent1, Agent2, and Agent3 stages`` 引入阶段重跑能力，本用例同批加入，没有
    对应的缺陷修复提交，因此没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_overall_site_not_retry_after_agent1_edit_and_reconfirm``
    覆盖“确认后作废下游”的另一条入口；``::test_overall_site_rerun_enabled_after_agent3``
    覆盖 Agent2 侧的对应能力。本用例钉住 Agent1 重跑入口的可用性与下游清理。

    **5. 何时更新或删除**
    - 更新：重跑入口的可用条件、作废范围或阶段状态语义变化时同步。
    - 删除：仅当页面分类不再允许重跑时；需要把“重跑必须清理下游派生结果”的
      约定迁到新的运行入口或明确取消该能力。
    """
    workflow = _drive_to_agent2_result(
        AIStatisticsWorkflow(FakePageClassificationProvider()),
        pdf_path=tmp_path / "drawing.pdf",
        page_count=4,
    )

    workflow.set_current_stage(AIStatisticsStage.PAGE_CLASSIFICATION.index)

    assert workflow.is_run_enabled()
    workflow.begin_page_classification()
    assert workflow.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) == (
        AIStatisticsStageStatus.RUNNING
    )
    assert workflow.snapshot.overall_site_extractions == ()


def test_drawing_context_rejects_unknown_values_and_clears_with_the_pdf() -> None:
    """上传选择只接受规定值集，并随 PDF 清空而消失。

    **1. 目的 / 保护的约定**
    保护 ``workflow.load_pdf`` 对 Project Type（Harness or IBEX、LYNX Plus Cluster）
    和 EOR（Revamp、EVS）的校验：两者必须成对出现且来自值集；未再次传入时沿用
    已保存的选择；``clear_pdf`` 后选择回到空。Agent1–4 读的就是这份快照。

    **2. 必要性（出错时的后果）**
    非法值若被写进快照，后续 Agent 会按未知项目类型或 EOR 分支；清空 PDF 后若
    选择还留着，下一份图纸会继承上一份的 Project Type 和 EOR。

    **3. 回归背景**
    非回归用例。随上传弹窗把 Project Type 和 EOR 写入工作流快照一并加入。

    **4. 与其他测试的关系**
    ``test_drawing_context_reaches_agent3_request_and_agent4`` 覆盖选择在
    Agent1–4 全流程中的保留；本用例只保护值集校验和清空。

    **5. 何时更新或删除**
    - 更新：值集增减，或清空 PDF 改为保留选择时同步。
    - 删除：仅当上传不再收集这两项，且 Agent 不再读取 ``drawing_context``。
    """
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(
        "drawing.pdf",
        1,
        project_type="Harness or IBEX",
        eor="Revamp",
    )

    workflow.load_pdf("next.pdf", 2)
    assert workflow.snapshot.drawing_context == DrawingContext(
        "Harness or IBEX",
        "Revamp",
    )
    assert workflow.snapshot.pdf_path == Path("next.pdf")

    with pytest.raises(AIStatisticsWorkflowError):
        workflow.load_pdf(
            "drawing.pdf",
            1,
            project_type="IBEX",
            eor="Revamp",
        )
    with pytest.raises(AIStatisticsWorkflowError):
        workflow.load_pdf(
            "drawing.pdf",
            1,
            project_type="LYNX Plus Cluster",
            eor="MOSS-Revamp",
        )

    workflow.clear_pdf()
    assert workflow.snapshot.drawing_context == DrawingContext()


@pytest.mark.integration
def test_drawing_context_reaches_agent3_request_and_agent4() -> None:
    """Project Type 和 EOR 在 Agent1–4 全程保持同一份值。

    **1. 目的 / 保护的约定**
    保护上传时写入 ``AIStatisticsSnapshot.drawing_context`` 的选择：Agent1 到
    Agent2 的阶段替换不能丢掉它；Agent3 子进程只能看到
    ``ElementRecognitionRequest``，因此请求上必须带上同一对值；Agent4 算出
    校验报告后，快照里的选择仍然是上传时的那一对。

    **2. 必要性（出错时的后果）**
    阶段切换若重建快照时漏掉该字段，Agent2 之后就读到空选择；Agent3 请求若
    不拷贝这两个字段，模型进程里的识别无法知道 Project Type 和 EOR。

    **3. 回归背景**
    非回归用例。随上传弹窗把选择存入 Agent1–4 共用状态一并加入。

    **4. 与其他测试的关系**
    ``test_drawing_context_rejects_unknown_values_and_clears_with_the_pdf``
    覆盖非法值和清空；``test_ai_statistics_viewmodel_presents_workflow_state``
    覆盖视图状态上的同一对字段。本用例覆盖工作流后半段和 Agent3 请求。

    **5. 何时更新或删除**
    - 更新：Agent3 请求字段改名，或选择改为按阶段分别存储时同步。
    - 删除：仅当 Agent1–4 不再共享这份上传选择时。
    """
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(
        "drawing.pdf",
        1,
        project_type="LYNX Plus Cluster",
        eor="EVS",
    )

    _drive_to_agent2_confirmed(workflow)
    request = workflow.element_recognition_request_metadata
    assert request is not None
    assert request.project_type == "LYNX Plus Cluster"
    assert request.eor == "EVS"

    workflow.complete_element_recognition(
        ElementRecognitionResult(reviewed_tree=sample_agent3_reviewed_tree())
    )
    workflow.confirm_current_stage()

    assert workflow.snapshot.validation_report is not None
    assert workflow.snapshot.drawing_context == DrawingContext(
        "LYNX Plus Cluster",
        "EVS",
    )
    assert workflow.snapshot.selected_stage == AIStatisticsStage.VALIDATION
