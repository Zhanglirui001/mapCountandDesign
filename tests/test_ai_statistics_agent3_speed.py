"""Regression tests for Agent3 page-selection observability and speed.

Covers the fixes for two reported problems:
1. Entering Element Recognition rendered every selected Array Layout page at
   high resolution on the GUI thread (Mapping membership/get traps), which
   looked like "the whole document is being processed".
2. Inference was slow with low CPU because each Node OCR re-decoded the full
   page PNG and awaited every network round trip sequentially.
"""

from __future__ import annotations

from count_and_design.application.config import Agent3RuntimeConfig

import os
import threading
from io import BytesIO
from types import SimpleNamespace

import pytest

from PIL import Image

from conftest import png_bytes, sample_agent2_extraction
from count_and_design.application.ai.types import DetectionResult, BoundingBox
from count_and_design.application.ai_statistics import (
    Agent3ElementRecognizer,
    AIStatisticsWorkflow,
    ArrayLayoutPageInput,
    DrawingPageType,
    ElementPageResult,
    ElementRecognitionRequest,
    PageClassification,
    PageClassificationResult,
    TrackerDefinition,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    LazyPageImages,
    NodeDraft,
)
from count_and_design.application.ai_statistics.element_recognition.block_diagram_table import (
    BlockDiagramTableResult,
    BlockDiagramTableRow,
)


pytestmark = [pytest.mark.regression, pytest.mark.integration]


@pytest.fixture(autouse=True)
def isolated_agent3_configuration(tmp_path, monkeypatch):
    # Developer .env settings (especially worker limits) must
    # not change synthetic page identifiers or assertions about defaults.
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "unused.env"))
    for key in list(os.environ):
        if key.startswith("AGENT3_"):
            monkeypatch.delenv(key)


class _RecordingLazyImages(LazyPageImages):
    """Lazy mapping that records every high-resolution render."""

    def __init__(self, page_count: int) -> None:
        super().__init__(
            "unused.pdf",
            page_count,
            width=100,
            height=100,
        )
        self.rendered: list[int] = []

    def __getitem__(self, page_number: int) -> bytes:
        self.rendered.append(page_number)
        return png_bytes(480, 320)


class _FourPageProvider:
    """Agent1 result with pages 2/4 as Array Layout and page 1 as Overall."""

    def __init__(self, page_images) -> None:
        self._page_images = page_images

    def classify(self, *_args, **_kwargs):
        return PageClassificationResult(
            pages=(
                PageClassification(1, DrawingPageType.OVERALL_LAYOUT.value),
                PageClassification(2, DrawingPageType.ARRAY_LAYOUT.value),
                PageClassification(3, DrawingPageType.OTHER.value),
                PageClassification(4, DrawingPageType.ARRAY_LAYOUT.value),
            ),
            page_images=self._page_images,
        )


@pytest.fixture
def element_recognition_workflow(tmp_path):
    """Build a workflow at Element Recognition through the public API.

    The Agent1 result is injected through ``run_page_classification`` with a
    recording lazy image mapping, so tests observe GUI-thread renders without
    rebuilding a private snapshot.
    """

    def _build():
        lazy = _RecordingLazyImages(4)
        workflow = AIStatisticsWorkflow(_FourPageProvider(lazy))
        workflow.load_pdf(tmp_path / "drawing.pdf", 4)
        workflow.run_page_classification()
        workflow.confirm_current_stage()
        extractions = (sample_agent2_extraction(),)
        workflow.complete_overall_site_recognition(extractions)
        workflow.update_overall_site_review(extractions, "P-N")
        workflow.confirm_current_stage()
        workflow.configure_element_recognition(
            (TrackerDefinition("2-string", 2),),
            default_panel_orientation=workflow.panel_orientation,
        )
        return workflow, lazy

    return _build


def test_lazy_page_images_membership_does_not_render() -> None:
    """页面可用性判断不得触发高分辨率渲染。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/models.py`` 中惰性页面
    映射的成员判断语义：用 ``in`` 询问某页是否存在时只能做页码比较，不能顺带把
    该页渲染成高分辨率图像；页码以字符串等可转换形式传入时按同一页处理，无效页码
    直接判否。Agent1 分类结果里的页面集合就是这种惰性映射，界面在进入各阶段前会
    反复询问"哪些页可用、哪些页是阵列图"，这些询问必须在界面线程上瞬间完成。用例
    末尾同时确认此刻尚未缓存任何已渲染页面。

    **2. 必要性（出错时的后果）**
    若成员判断退化为"先取页、取不到再判否"，那么每次界面刷新、每次可用性检查都会
    把整套图纸逐页渲染一遍：用户刚进入元素识别阶段就会看到界面长时间卡死，看起来
    像"整份文档都被重新处理"，而实际上识别还没有开始。这类渲染发生在界面线程上，
    图纸越大卡顿越久，用户也无法取消。

    **3. 回归背景**
    锁定"进入元素识别即整篇高分辨率渲染"这一已修复问题，修复与用例同批引入于
    ``fd69c4c fix: WIP: Agent3``（2026-08-25）——该提交为惰性映射显式实现了只比较
    页码的成员判断，并建立了本用例文件。此后 ``245282b``、``5e32b13`` 等提交继续
    修改本文件，但这条约定未再回退。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_agent1.py`` 覆盖同一映射的另外两条约定：按页类型取图
    时只渲染所需页，以及渲染期间不持有锁（``test_lazy_page_images_do_not_hold_lock_during_render``）；
    分类结果初建时缓存页数为零也有断言。本用例是"成员判断本身不渲染"的唯一保护，
    输入通道与上述用例不同。

    **5. 何时更新或删除**
    - 更新：若惰性映射的键类型或可用性接口改变（例如不再接受字符串页码、改为显式
      的可用性方法），同步调整观察方式，并保留"判断不得渲染"这一核心约定。
    - 删除：仅当该映射被整体替换、页面集合不再惰性时。删除前应把"界面可用性检查
      绝不触发渲染"的约定迁移到新的页面来源实现上。
    """

    lazy = _RecordingLazyImages(12)

    assert 3 in lazy
    assert 99 not in lazy
    assert "7" in lazy  # type: ignore[operator]
    assert lazy.rendered == []

    # Availability probes used by the workflow stay render-free.
    assert lazy.cached_page_count == 0


def test_lazy_page_images_get_renders_only_requested_page() -> None:
    """取页接口只渲染被真正索取的那一页。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/models.py`` 中惰性页面
    映射的取页语义：索取有效页时返回该页图像，索取不存在的页或无法解析的页码时
    安静地返回默认值而不是抛错，并且整个过程只渲染被索取的那一页。下游（Agent2、
    Agent3、预览与导出）普遍以"取得到就处理、取不到就跳过"的方式遍历页面，依赖
    这个宽进严出的行为。

    **2. 必要性（出错时的后果）**
    若取页顺带渲染了其它页，一次局部取图就会退化成整篇渲染，用户切换页面或查看
    缩略图时界面卡顿、内存飙升；若对越界或非法页码抛出异常，调用方会在正常的缺页
    场景直接报错中断，或者被迫到处补异常分支，取不到的页也可能被误当成损坏页跳过，
    造成漏识别。

    **3. 回归背景**
    锁定"高分辨率渲染必须由使用方显式索取"这一已修复问题，修复与用例同批引入于
    ``fd69c4c fix: WIP: Agent3``（2026-08-25）——该提交为惰性映射补上了带默认值的
    取页接口，避免沿用映射默认实现时逐页取图。

    **4. 与其他测试的关系**
    同文件的成员判断用例覆盖"判断不渲染"，本用例覆盖"取页才渲染且只渲染一页"；
    ``tests/test_ai_statistics_agent1.py`` 覆盖的是"按页类型取整组图"的高层封装。
    三者输入通道不同（判断、单页取图、按类型取图），不可互相替代。

    **5. 何时更新或删除**
    - 更新：取页的默认值语义或页码范围规则变化时同步调整；若将来允许批量取页，需
      补一条"批量只渲染被点名的页"的观察。
    - 删除：仅当惰性映射被移除或其取页不再负责渲染时。删除前把"按需渲染、越界不
      报错"的约定迁移到新的页面加载实现。
    """

    lazy = _RecordingLazyImages(12)

    assert lazy.get(5) == png_bytes(480, 320)
    assert lazy.get(99) is None
    assert lazy.get("bad") is None  # type: ignore[argument]
    assert lazy.rendered == [5]


def test_element_request_metadata_never_touches_page_images(
    element_recognition_workflow,
) -> None:
    """在界面线程构建识别请求元数据时不得读取任何页面图像。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 中"仅元数据"
    的元素识别请求属性，以及依赖它的运行按钮可用性判断：在界面侧构建 Agent3 请求
    时，只汇总页号、识别器定义、预期 INV 名等信息，不物化高分辨率页图；页图必须
    留到识别工作线程再取。用例覆盖阵列页的页号集合、元数据中页图为空，并确认可用性
    检查同样不触发渲染。

    **2. 必要性（出错时的后果）**
    该属性会在用户每次进入元素识别页、每次界面刷新时被求值。一旦它顺带取页，界面
    就会在用户尚未点击"运行"之前把选中的阵列图全部渲染并驻留内存，表现为进入页面
    即长时间卡顿、内存飙升；运行按钮的可用性也可能因为渲染开销而反应迟钝，误导
    用户以为阶段尚未就绪。

    **3. 回归背景**
    锁定"进入元素识别即整篇高分辨率渲染"这一已修复问题，修复与用例同批引入于
    ``fd69c4c fix: WIP: Agent3``（2026-08-25）。2026-10 的质量整改把用例从重建内部
    快照改为走公开 API 构造工作流（该整改改动当前尚未提交），观察目标不变。

    **4. 与其他测试的关系**
    同文件两个惰性映射用例覆盖更底层的取页行为；本用例覆盖工作流这一层"界面只碰
    元数据、工作线程才取图"的分工，是唯一在公开工作流接口上验证该分工的用例。
    ``tests/test_ai_statistics_workflow.py`` 覆盖工作流其它阶段的状态机，不涉及渲染
    时机。

    **5. 何时更新或删除**
    - 更新：若元素识别请求的构造被拆分或改名，或新增同样在界面线程求值的请求属性，
      应把"界面侧只碰元数据"的观察补到新入口上。
    - 删除：仅当该属性被移除、界面不再在点击运行前构建请求时。删除前应确认新的
      可用性判断仍不渲染，并把该约定迁移过去。
    """

    workflow, lazy = element_recognition_workflow()

    metadata = workflow.element_recognition_request_metadata
    assert metadata is not None
    assert [page.page_number for page in metadata.pages] == [2, 4]
    assert all(page.png_bytes == b"" for page in metadata.pages)
    # GUI-thread enablement checks must stay render-free too.
    assert workflow.is_element_recognition_run_enabled()
    assert lazy.rendered == []


def test_agent3_node_ocr_requests_run_concurrently(monkeypatch) -> None:
    """节点名识别必须真正并发在途，且每个节点只按原始方向读取一次。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中元素识别编排的并发约定：同一页内多个 Node 的名称读取请求要同时在途，而不是
    逐个等待网络往返；同时每个 Node 的裁剪只按图纸原始方向读取，不再做旋转重复
    识别。用例用成对栅栏要求两个请求互相等到对方，并确认在没有表格结果时仍能从
    识别文本得到节点名。

    **2. 必要性（出错时的后果）**
    节点名读取是网络请求，单次往返数百毫秒。若退化为串行，一页上几十个 Node 就要
    顺序等待，用户看到进度长时间停在同一页、CPU 占用却很低，并误以为程序卡死；
    若同时恢复多方向重复识别，请求量成倍增长、识别更慢，还可能因为旋转后的阅读
    顺序变化而给出错误名称。

    **3. 回归背景**
    锁定"推理慢、CPU 占用低"这一问题，并发读取由 ``fd69c4c fix: WIP: Agent3``
    （2026-08-25）引入并新增本用例；随后 ``245282b``（2026-08-26）把每节点四个
    方向收敛为仅原始方向，``4c5ebbc fix: Agent3并发性能提升``（2026-09-09）又改为
    依赖驱动的页流水线，本用例持续锁定这两条性质。

    **4. 与其他测试的关系**
    同文件的表格并发用例覆盖另一条网络通道（整页表格解析），页级工作者上限用例
    覆盖并发规模的边界；``tests/test_agent3_geometry.py`` 覆盖识别结果结构，不关心
    请求是否在途。本用例是"节点名读取确实并发、且不重复方向"的保护。

    **5. 何时更新或删除**
    - 更新：读取器接口或并发通道改变时同步改造观察方式；若将来重新引入多方向识别，
      应把本用例拆成"并发"与"方向策略"两条，并保留方向契约的断言。
    - 删除：仅当节点名读取不再由本识别器编排时。删除前把"网络读取需并发、方向仅
      原始"的约定迁移到新的编排层。
    """

    # Two Nodes are read concurrently, each in its original orientation only.
    barrier = threading.Barrier(2, timeout=10)
    encoding_barrier = threading.Barrier(2, timeout=5)
    from count_and_design.application.ai_statistics.element_recognition.node_label import NodeNameRecognizer
    original_encode = NodeNameRecognizer.encode_crop

    def encode(decoded, bbox):
        encoding_barrier.wait()
        return original_encode(decoded, bbox)

    monkeypatch.setattr(NodeNameRecognizer, "encode_crop", staticmethod(encode))

    class _FakeYolo:
        def detect(self, _image, *, model_type, confidence=None):
            del confidence
            detections = [
                DetectionResult("Node", 0.95, BoundingBox(0, 0, 180, 300)),
                DetectionResult("Node", 0.94, BoundingBox(220, 0, 400, 300)),
            ]
            if model_type != "tracker":
                detections.append(
                    DetectionResult("Box", 0.92, BoundingBox(190, 85, 210, 115))
                )
            return SimpleNamespace(detections=detections)

    class _ParallelOcr:
        """OCR fake that only succeeds when requests overlap in pairs."""

        def __init__(self) -> None:
            self.calls = 0
            self.lock = threading.Lock()

        def parse_file(self, *_args, **_kwargs):
            with self.lock:
                self.calls += 1
            barrier.wait()
            return SimpleNamespace(markdown="INV 1001-CBX01")

    class _NoTable:
        def recognize(self, _image):
            return None

    ocr = _ParallelOcr()
    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_NoTable(),
        node_ocr=ocr,
        io_workers=2,
    )
    updates = []
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, png_bytes(480, 320)),),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
            expected_inv_names=("INV 1001",),
        ),
        on_step=updates.append,
    )
    assert ocr.calls == 2
    assert [update.fraction for update in updates if update.step == "qwen_node_names"
            and update.fraction is not None] == [1 / 3, 2 / 3]
    node = result.reviewed_tree.invs[0].nodes[0]
    # Without a table result the OCR text itself names the node.
    assert "CBX01" in node.name


def test_agent3_logs_requested_pages(caplog) -> None:
    """一次识别运行必须在日志中留下确切的页范围。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    在识别开始时记录的运行范围：日志要带上本次实际参与识别的页号集合，且页号按
    数值升序稳定输出，供用户与支持人员判断"这次到底处理了哪几页"。用例只断言记录
    携带的结构化页范围，不锁定具体措辞，因此将来改成结构化日志字段仍然成立。

    **2. 必要性（出错时的后果）**
    用户反馈"漏识别了某页"或"处理了不该处理的页"时，日志是唯一能事后还原范围的
    证据。若日志缺失页范围，或把用户输入的乱序页号原样打印，排查者无法判断是选择
    阶段漏选了页，还是识别阶段跳过了页；一次运行与一次重试的范围也无从对比。

    **3. 回归背景**
    锁定"页范围不可观测"这一问题，修复与用例同批引入于
    ``fd69c4c fix: WIP: Agent3``（2026-08-25）。2026-10 的质量整改把断言从消息
    文本改为记录参数（该整改改动当前尚未提交），以便未来给日志加结构化字段时
    不必改测试。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_tab.py`` 覆盖界面上的步骤进度与提示文案，属于用户
    可见的进度展示；本用例覆盖给支持人员看的运行日志范围。二者一个面向界面反馈、
    一个面向事后排查，互不替代。

    **5. 何时更新或删除**
    - 更新：日志改为结构化字段或统一审计记录时，把断言对齐到新载体，但必须继续
      断言"页范围完整且有序"；若页范围改由其它组件输出，应迁移观察点。
    - 删除：仅当识别不再输出任何运行范围记录时。删除前应确认已有等价的审计手段，
      否则不应丢掉这条可排查性保护。
    """

    class _FakeYolo:
        def detect(self, _image, *, model_type, confidence=None):
            del confidence
            detections = [
                DetectionResult("Node", 0.95, BoundingBox(0, 0, 180, 300)),
            ]
            if model_type != "tracker":
                detections.append(
                    DetectionResult("Box", 0.92, BoundingBox(190, 85, 210, 115))
                )
            return SimpleNamespace(detections=detections)

    class _NoTable:
        def recognize(self, _image):
            return None

    class _EmptyOcr:
        def parse_file(self, *_args, **_kwargs):
            return SimpleNamespace(markdown="")

    import logging

    from count_and_design.application.ai_statistics.element_recognition.service import (
        logger as agent3_logger,
    )

    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_NoTable(),
        node_ocr=_EmptyOcr(),
        io_workers=2,
    )
    with caplog.at_level(logging.INFO, logger=agent3_logger.name):
        recognizer.recognize(
            ElementRecognitionRequest(
                pages=(
                    ArrayLayoutPageInput(9, png_bytes(480, 320)),
                    ArrayLayoutPageInput(3, png_bytes(480, 320)),
                ),
                tracker_definitions=(TrackerDefinition("2-string", 2),),
            )
        )

    start_records = [
        record for record in caplog.records if record.getMessage().startswith("agent3.start")
    ]
    assert start_records, "Agent3 must log the exact page scope of a run"
    # Assert the structured page scope rather than the log wording: the page
    # list is a record argument (and a future extra={"pages": ...} is honored).
    record = start_records[0]
    logged_pages = getattr(record, "pages", None)
    if logged_pages is None:
        logged_pages = next(
            (
                argument
                for argument in record.args
                if isinstance(argument, list)
            ),
            None,
        )
    assert logged_pages == [3, 9]


def test_agent3_downscales_detection_input_and_rescales_boxes() -> None:
    """两个模型共用同一份降采样位图，检测框再映射回原始页面坐标。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中检测前处理与坐标还原的约定：Tracker 与 Box 两个模型对同一页只做一次降采样、
    共用同一份检测位图；模型在降采样坐标系给出的框，必须按缩放比例还原成原始页面
    像素，结果中的页面尺寸也保持原图尺寸。坐标还原正确与否直接决定检测框与页面
    预览、导出标注能否对得上。

    **2. 必要性（出错时的后果）**
    数千像素宽的大图纸若不降采样会成倍放大内存与推理耗时，是"识别慢且内存高"的
    根因之一；但若降采样后忘记把框乘回去，界面上的检测框会全部挤在页面左上角的
    一小块区域，框的位置、大小和节点归属关系全错，识别结果无法使用。

    **3. 回归背景**
    锁定"推理慢"这一问题，检测降采样优化见 ``003ecf7 chore: optimize yolo``
    （2026-09-17）；用例本身在 ``fd69c4c fix: WIP: Agent3``（2026-08-25）已存在，
    持续锁定"共用位图 + 坐标还原"两条性质。``cfcb617`` 调整过降采样上限，未改变
    该约定。

    **4. 与其他测试的关系**
    ``tests/test_yolo_detector.py`` 覆盖模型路由的并发预算（上游推理调度），不
    验证降采样与坐标换算；本用例是"降采样输入 + 框回映射"的唯一保护。

    **5. 何时更新或删除**
    - 更新：若两个模型改为各自缩放、或检测接口改为接收原始尺寸，应调整观察目标，
      但必须保留一条"框坐标以原始页面像素表达"的断言。
    - 删除：仅当检测不再由本识别器做预处理时。删除前把"坐标必须还原到页面像素"
      的约定迁移到新的检测入口。
    """

    import threading

    class _SizeRecordingYolo:
        def __init__(self) -> None:
            self.sizes: list[tuple[int, int]] = []
            self.lock = threading.Lock()

        def detect(self, image, *, model_type, confidence=None):
            del confidence, model_type
            with self.lock:
                self.sizes.append((image.width, image.height))
            # Fixed box in whatever coordinate space the model received.
            return SimpleNamespace(
                detections=[DetectionResult("Node", 0.9, BoundingBox(10, 10, 50, 50))]
            )

    class _NoTable:
        def recognize(self, _image):
            return None

    class _EmptyOcr:
        def parse_file(self, *_args, **_kwargs):
            return SimpleNamespace(markdown="")

    yolo = _SizeRecordingYolo()
    page_image = png_bytes(800, 600)
    recognizer = Agent3ElementRecognizer(
        yolo=yolo,
        table_recognizer=_NoTable(),
        node_ocr=_EmptyOcr(),
        detect_max_side=100,
    )
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, page_image),),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
        )
    )

    # Both models ran on one shared 100x75 copy of the 800x600 page...
    assert yolo.sizes == [(100, 75), (100, 75)]
    # ...and the reported detection is back in original page coordinates.
    box = result.pages[0].detections[0].bbox
    assert (box.x1, box.y1, box.x2, box.y2) == (80.0, 80.0, 400.0, 400.0)
    assert (result.pages[0].image_width, result.pages[0].image_height) == (800, 600)


def test_agent3_table_requests_run_concurrently_across_pages() -> None:
    """整页表格解析在开工前统一提交，不按页串行等待。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中整页表格识别与其它阶段的重叠：所有待处理页的表格解析应在渲染与检测开始时
    一次性排队，让它们与本地检测、节点名读取并行，而不是每处理完一页才提交下一页。
    用例用多页栅栏要求各页的表格请求同时到达，并以没有表格失败告警作为没有互相
    拖后腿的证据。

    **2. 必要性（出错时的后果）**
    表格解析是耗时最长的网络环节。若它退回按页串行，图纸页数越多总时长越线性增长，
    用户等待明显变长；同时它占住唯一的等待位，后一页的本地检测也无法提前开始，
    进一步放大卡顿感。

    **3. 回归背景**
    锁定"推理慢、页间无重叠"这一问题，修复与用例同批引入于
    ``fd69c4c fix: WIP: Agent3``（2026-08-25）。``4c5ebbc fix: Agent3并发性能提升``
    （2026-09-09）引入依赖驱动的页流水线后，"开工即排队"这条约定继续由本用例锁定。

    **4. 与其他测试的关系**
    同文件的节点名并发用例覆盖另一条网络通道；
    ``test_provider_wait_releases_page_worker`` 覆盖"等待上游返回时不占住页工作者"，
    更偏流水线调度。本用例聚焦"整页表格请求在开工时全部在途"，三者观察的通道不同。

    **5. 何时更新或删除**
    - 更新：若表格解析改由独立服务或改为分批限流，应把观察改为"同批请求同时在途"
      的等价证据，不能只断言没有失败。
    - 删除：仅当表格解析不再由本识别器调度时。删除前把"页级网络请求应在开工时并行
      提交"的约定迁移到新的调度层。
    """

    import threading

    pages = (1, 2, 3)
    barrier = threading.Barrier(len(pages), timeout=15)

    class _BlockingTable:
        def recognize(self, _image):
            barrier.wait()
            return BlockDiagramTableResult(
                project_type="IBEX",
                equipment_family="CBX",
                string_info=(BlockDiagramTableRow("INV1-CBX01", 2),),
            )

    class _FakeYolo:
        def detect(self, _image, *, model_type, confidence=None):
            del confidence, model_type
            return SimpleNamespace(
                detections=[DetectionResult("Node", 0.95, BoundingBox(0, 0, 180, 300))]
            )

    class _EmptyOcr:
        def parse_file(self, *_args, **_kwargs):
            return SimpleNamespace(markdown="")

    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_BlockingTable(),
        node_ocr=_EmptyOcr(),
        io_workers=8,
    )
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=tuple(ArrayLayoutPageInput(number, png_bytes(480, 320)) for number in pages),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
        )
    )

    assert not any(
        issue.code == "node_string_table_failed" for issue in result.all_issues
    ), "every page's table request must have run concurrently"


def test_agent3_node_ocr_skips_formula_and_image_analysis() -> None:
    """节点名裁剪的识别请求必须关闭公式、图像分析与表格开关。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    在向外部识别服务发起节点名裁剪识别时传出的能力开关：只做纯文字识别，明确关闭
    公式识别、图像分析和表格解析。节点名裁剪只是图纸上的一小块标签，不需要这些
    能力。

    **2. 必要性（出错时的后果）**
    若这些开关被打开，识别服务会对每个小裁剪执行文档版式分析，把标签当成图片占位
    或表格处理，既拖慢每个节点的读取，也可能返回非文字或空结果，让节点名识别质量
    下降、出现无匹配告警，用户需要逐条手工修正。

    **3. 回归背景**
    锁定"节点名读取慢且结果不稳"这一问题，修复与用例同批引入于
    ``fd69c4c fix: WIP: Agent3``（2026-08-25）。此后 ``245282b``（2026-08-26）
    调整了默认识别提供者，这条调用契约仍由本用例锁定，未再回退。

    **4. 与其他测试的关系**
    ``tests/test_ocr_providers.py`` 覆盖识别服务自身的并发与解析行为（上游），
    ``tests/test_agent3_node_label_providers.py`` 覆盖提供者的选择，都不检查调用时
    传出的能力开关。本用例是这条调用契约的唯一保护。

    **5. 何时更新或删除**
    - 更新：识别接口或服务能力变化时同步调整期望，但"只做纯文字识别"的意图要保留；
      若某类裁剪确实需要额外分析，应只对那类裁剪开启并补充用例。
    - 删除：仅当节点名读取不再经由该通道时。删除前把"小裁剪不做版式分析"的约定
      迁移到新通道的调用处。
    """

    captured: dict = {}

    class _FakeYolo:
        def detect(self, _image, *, model_type, confidence=None):
            del confidence, model_type
            return SimpleNamespace(
                detections=[DetectionResult("Node", 0.95, BoundingBox(0, 0, 180, 300))]
            )

    class _NoTable:
        def recognize(self, _image):
            return None

    class _CapturingOcr:
        def parse_file(self, *_args, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(markdown="INV 1001-CBX01")

    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_NoTable(),
        node_ocr=_CapturingOcr(),
    )
    recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, png_bytes(480, 320)),),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
        )
    )

    assert captured["formula_enable"] is False
    assert captured["image_analysis"] is False
    assert captured["table_enable"] is False


def test_agent3_reads_each_node_crop_once_in_original_orientation() -> None:
    """每个节点的裁剪只按原始方向读取一次，不重复识别。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    与 ``.../node_label/recognizer.py`` 共同约定的读取策略：一个 Node 的标签裁剪只
    提交一次识别，且使用图纸上的原始方向，不允许为了"更稳"而对同一裁剪做多方向或
    重复识别。用例通过记录识别请求携带的页面与节点标识来观察这一点。

    **2. 必要性（出错时的后果）**
    图纸标签的读取顺序对方向敏感。若恢复旋转多读，同一裁剪会被多次识别，请求量与
    等待时间成倍增加，还可能让旋转后阅读顺序变化的读数覆盖正确结果；用户会看到
    识别更慢、节点名更不稳定。

    **3. 回归背景**
    锁定节点标签读取方向的契约变更：``245282b fix: Repair panel installation
    direction description``（2026-08-26）把每节点最多四个方向的识别收敛为仅原始
    方向，并同步改写本用例。2026-10 的质量整改又把它从断言内部配置常量改为断言可
    观察的识别请求（该整改改动当前尚未提交），以避免名不副实。

    **4. 与其他测试的关系**
    同文件"节点名并发"用例同时涉及并发与方向，但重点在请求重叠；本用例专门证明
    同一节点不会被读第二次，是方向与去重策略最直接的证据。
    ``tests/test_agent3_geometry.py`` 覆盖结果结构，不涉及读取次数。

    **5. 何时更新或删除**
    - 更新：若识别器改为允许受控的多方向读取，应把本用例改为"默认仅原始方向、
      显式开启后才允许有限方向"的双分支，并保留默认行为的断言。
    - 删除：仅当节点名读取不再由本识别器编排时。删除前把"默认原始方向、单次读取"
      的约定迁移到新入口。
    """

    calls: list[str] = []
    calls_lock = threading.Lock()

    class _FakeYolo:
        def detect(self, _image, *, model_type, confidence=None):
            del confidence
            detections = [
                DetectionResult("Node", 0.95, BoundingBox(0, 0, 180, 300)),
                DetectionResult("Node", 0.94, BoundingBox(220, 0, 400, 300)),
            ]
            if model_type != "tracker":
                detections.append(
                    DetectionResult("Box", 0.92, BoundingBox(190, 85, 210, 115))
                )
            return SimpleNamespace(detections=detections)

    class _NodeOcr:
        def parse_file(self, _image, *, filename, **_kwargs):
            with calls_lock:
                calls.append(filename)
            return SimpleNamespace(markdown="INV 1001-CBX01")

    class _NoTable:
        def recognize(self, _image):
            return None

    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_NoTable(),
        node_ocr=_NodeOcr(),
    )
    recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, png_bytes(480, 320)),),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
            expected_inv_names=("INV 1001",),
        )
    )

    # Each Node crop is read exactly once, in its original orientation: a
    # rotated re-read would add another call with the same node filename.
    assert sorted(calls) == [
        "array-page-1-node-1.png",
        "array-page-1-node-2.png",
    ]


def test_agent3_defaults_to_32_node_qwen_workers(monkeypatch) -> None:
    """节点名读取的默认并发规模必须匹配局域网推理服务的容量。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    对网络并发槽位默认值的解析：未显式指定、且环境变量未覆盖时，节点名读取按面向
    本地部署推理服务调优的规模运行，部署方仍可用环境变量缩小并发。

    **2. 必要性（出错时的后果）**
    这个默认值决定一页几十个节点能否快速读完。若默认值被无意改小，识别会明显变慢，
    用户体感回到"卡住"的状态；若改得远大于服务容量，则请求排队或超时，出现节点名
    空读与失败告警。

    **3. 回归背景**
    锁定"内存泄漏修复后改用局域网推理服务"这一变更：``5e32b13 fix: 修复内存泄露问题``
    （2026-08-27）把默认节点名提供者切到局域网推理服务并把并发默认值提高到与服务
    容量匹配，同时引入本用例。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py`` 与 ``tests/test_agent3_node_label_providers.py``
    覆盖提供者的选择与配置读取，不检查识别器解析出的并发默认值；
    ``test_agent3_bounds_full_page_workers`` 覆盖页级并发上限这一另一维度。本用例是
    网络并发默认值的唯一保护。

    **5. 何时更新或删除**
    - 更新：推理服务扩容或改为按硬件自适应时同步调整期望；若默认值改由配置中心
      下发，应改为断言"未配置时取到的默认档位"。
    - 删除：仅当并发槽位不再由识别器解析时。删除前把"默认并发需与服务容量匹配"的
      约定迁移到新的配置入口。
    """

    monkeypatch.delenv("AGENT3_IO_WORKERS", raising=False)
    recognizer = Agent3ElementRecognizer(
        yolo=object(),
        table_recognizer=object(),
    )

    assert recognizer._io_workers == 32


def test_agent3_bounds_full_page_workers(monkeypatch, tmp_path) -> None:
    """整页并发必须被页工作者上限约束，模型并发预算随活跃页数设定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    的页级并发上限：即便一次提交多页，同一时刻也只允许配置数量的页在工作（本例配置为
    两页），避免同时持有过多整页位图；同时按活跃页数把下游模型的并发预算翻倍设置，
    让每页的两个模型各有位置。用例用成对栅栏把"最多只跑两页"变成确定性的观察。

    **2. 必要性（出错时的后果）**
    每页在高分辨率下是很大的位图。若页并发不受限，一次识别多页图纸会让内存随页数
    成倍增长，低配机器上直接内存不足或系统变卡；若模型并发预算没有随活跃页数设置，
    同页两个模型会互相排队，检测反而变慢。

    **3. 回归背景**
    锁定"大图纸识别时的内存占用"这一问题：``5e32b13 fix: 修复内存泄露问题``
    （2026-08-27）引入页工作者上限与按页设定模型并发，并新增本用例；用例又在
    ``518920b`` 与 2026-10 整改中加固（整改改动当前尚未提交），语义不变。

    **4. 与其他测试的关系**
    同文件取消等待用例覆盖"取消时要等已启动的上游任务结束"，与本用例同属资源控制；
    ``test_agent3_defaults_to_32_node_qwen_workers`` 覆盖网络并发这一另一维度。
    本用例是页级并发上限的唯一保护。

    **5. 何时更新或删除**
    - 更新：页工作者默认值或模型并发预算算法改变时同步调整；若改为按可用内存自
      适应，应改为断言"峰值不超预算"而不是固定页数。
    - 删除：仅当页级并发不再由识别器控制时。删除前把"整页并发受限、模型预算按活跃
      页数设置"的约定迁移到新的调度层。
    """

    monkeypatch.setenv("ENV_FILE", str(tmp_path / "unused.env"))
    monkeypatch.setenv("AGENT3_PAGE_WORKERS", "2")
    active = 0
    max_active = 0
    lock = threading.Lock()
    # A two-party gate makes the concurrency observation deterministic: the
    # pool cannot run more than the configured two page workers at once, and
    # a regression to six concurrent pages would push max_active past 2.
    gate = threading.Barrier(2, timeout=10)

    class _BoundedRecognizer(Agent3ElementRecognizer):
        def _recognize_table(self, _page, _on_step=None):
            return None

        def _recognize_page(self, page, *_args):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                gate.wait()
            finally:
                with lock:
                    active -= 1
            return (
                ElementPageResult(
                    page_number=page.page_number,
                    inv_name=f"INV {page.page_number}",
                    image_width=480,
                    image_height=320,
                ),
                InvDraft(
                    name=f"INV {page.page_number}",
                    nodes=(NodeDraft(name=f"Node {page.page_number}"),),
                ),
                "",
                {},
            )

    class _ParallelismYolo:
        def __init__(self) -> None:
            self.configured: list[int] = []

        def configure_parallelism(self, page_count: int):
            self.configured.append(page_count)
            return (page_count, 1)

        def warmup(self) -> None:
            pass

    yolo = _ParallelismYolo()
    recognizer = _BoundedRecognizer(
        yolo=yolo,
        table_recognizer=object(),
        node_ocr=object(),
    )
    pages = tuple(
        ArrayLayoutPageInput(page_number, png_bytes(480, 320))
        for page_number in range(1, 7)
    )
    recognizer.warmup(page_count=len(pages))
    recognizer.recognize(
        ElementRecognitionRequest(
            pages=pages,
            tracker_definitions=(TrackerDefinition("2-string", 2),),
        )
    )

    assert recognizer._page_workers == 2
    assert max_active == 2
    assert yolo.configured == [4, 4]  # Two independent models per active page.


def test_agent3_cancel_waits_for_started_provider_tasks() -> None:
    """取消时必须等已启动的上游请求结束，再向外抛出取消。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    的取消收尾约定：用户取消后，识别不会立刻返回，而是先等已经发出的外部请求
    （含整页表格解析）真正结束，再以取消异常结束本次运行，最后抛出的异常类型必须
    是取消信号。用例用事件精确控制取消时机，并断言取消不会早于请求结束向外传播。

    **2. 必要性（出错时的后果）**
    外部请求一旦发出就无法中途收回。若取消立即返回，用户马上重试时，上一轮隐藏的
    请求仍在运行并继续持有页面数据，两轮请求互相干扰、页面位图被长时间占用，内存
    与网络负载叠加，结果也可能串页。用户会看到"点了取消又重试，程序反而更卡"。

    **3. 回归背景**
    锁定"取消后隐藏工作未收尾"这一问题：``5e32b13 fix: 修复内存泄露问题``
    （2026-08-27）引入"等已启动请求结束再返回"的收尾逻辑并新增本用例；2026-10
    整改把固定等待改为事件同步并补充"取消未早于请求结束"的断言（整改改动当前尚未
    提交）。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py::test_agent3_cancels_at_cooperative_checkpoint``
    只验证取消检查点会抛出取消；``tests/test_agent3_process_cancellation.py`` 覆盖
    子进程被取消时能迅速终止。两者都不验证"等上游结束"的收尾语义，本用例是该语义
    的唯一保护。

    **5. 何时更新或删除**
    - 更新：取消机制改为可中断请求或任务组时，应改为断言"取消后不再有新请求发出
      且旧请求已结算"；异常类型契约变化时同步修改。
    - 删除：仅当识别不再直接管理外部请求生命周期时。删除前把"取消需等待已启动任务
      结算"的约定迁移到新的任务管理实现。
    """

    table_started = threading.Event()
    table_finished = threading.Event()
    release_table = threading.Event()
    cancelled = threading.Event()
    cancel_observed = threading.Event()
    finished_before_provider = []
    errors = []

    class _BlockingTable:
        def recognize(self, _image):
            table_started.set()
            assert release_table.wait(10)
            table_finished.set()
            return None

    class _NoDetections:
        def detect(self, _image, *, model_type, confidence=None):
            del model_type, confidence
            return SimpleNamespace(detections=[])

    recognizer = Agent3ElementRecognizer(
        yolo=_NoDetections(),
        table_recognizer=_BlockingTable(),
        node_ocr=object(),
        page_workers=1,
    )

    def is_cancelled() -> bool:
        if not cancelled.is_set():
            return False
        cancel_observed.set()
        return True

    def run() -> None:
        try:
            recognizer.recognize(
                ElementRecognitionRequest(
                    pages=(ArrayLayoutPageInput(1, png_bytes(480, 320)),),
                    tracker_definitions=(TrackerDefinition("2-string", 2),),
                ),
                is_cancelled=is_cancelled,
            )
        except Exception as exc:  # noqa: BLE001 - asserted below
            # A correct cancellation joins already-started provider tasks
            # before propagating, so the table must have finished by now.
            if not table_finished.is_set():
                finished_before_provider.append(exc)
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    assert table_started.wait(10)
    cancelled.set()
    # Event-driven synchronization replaces the fixed sleep: wait until the
    # worker has actually evaluated the cancellation checkpoint.
    assert cancel_observed.wait(10)

    assert worker.is_alive(), "Agent3 returned while a provider task was still running"
    release_table.set()
    worker.join(10)
    assert not worker.is_alive()
    assert not finished_before_provider, (
        "Agent3 propagated cancellation before the provider task finished"
    )
    assert errors and errors[0].__class__.__name__ == "Agent3Cancelled"


def test_agent3_stream_starts_first_page_before_renderer_finishes() -> None:
    """流式识别必须在渲染下一帧之前就启动当前页的检测。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    的流式识别入口与 ``.../pipeline.py`` 的依赖驱动调度：上游渲染器产出一页就立即
    进入检测，后续页面的渲染与前面页面的检测识别重叠；同时进度按页与步骤递增到
    总数，结果仍按页号稳定排序。用例让渲染器在交出第二页前先等待第一页检测启动。

    **2. 必要性（出错时的后果）**
    多页图纸的渲染本身很慢。若必须等所有页渲染完才开始检测，用户会在整个渲染阶段
    看到进度不动；总时长也变成"渲染全部 + 识别全部"的串行相加，页数越多等待越明显。

    **3. 回归背景**
    锁定"页间无重叠、等待时间长"这一问题：流式识别由
    ``4715bcc feat: Implement the basic functions of Agent3``（2026-08-25）引入，
    ``4c5ebbc fix: Agent3并发性能提升``（2026-09-09）改为依赖驱动的页流水线，本
    用例持续锁定"渲染与检测重叠"。

    **4. 与其他测试的关系**
    ``test_provider_wait_releases_page_worker`` 覆盖"等待上游返回时释放页工作者、
    继续推进后面的页"，更偏工作者占用；本用例覆盖"渲染器仍在产出时检测已经开始"。
    ``tests/test_agent3_geometry.py`` 的进度用例走的是非流式入口。

    **5. 何时更新或删除**
    - 更新：流式入口签名或进度口径改变时同步调整；若渲染改为并行产出，应改为断言
      "首帧检测早于末帧渲染完成"的等价条件。
    - 删除：仅当不再存在流式识别入口时。删除前把"渲染与识别重叠、结果按页有序"的
      约定迁移到新的识别入口。
    """

    first_tracker_started = threading.Event()
    second_tracker_started = threading.Event()
    box_finished: set[int] = set()
    progress: list[tuple[int, int]] = []

    def page_png(page_number: int) -> bytes:
        return png_bytes(480, 320, (page_number, 0, 0))

    class _ParallelYolo:
        def detect(self, image, *, model_type, confidence=None):
            del confidence
            page_number = image.getpixel((0, 0))[0]
            if model_type == "tracker":
                if page_number == 1:
                    first_tracker_started.set()
                else:
                    second_tracker_started.set()
                detections = [
                    DetectionResult("Node", 0.95, BoundingBox(0, 0, 180, 300))
                ]
            else:
                box_finished.add(page_number)
                detections = [
                    DetectionResult("Box", 0.92, BoundingBox(80, 80, 100, 100))
                ]
            return SimpleNamespace(detections=detections)

    class _MinerU:
        def parse_file(self, _image, *, filename, **_kwargs):
            page_number = 1 if "page-1-" in filename else 2
            assert page_number in box_finished, "Box detection must precede Node OCR"
            if page_number == 1:
                assert second_tracker_started.wait(10), (
                    "page 2 YOLO must overlap page 1's OCR wait"
                )
            return SimpleNamespace(markdown=f"INV 100{page_number}-CBX01")

    class _NoTable:
        def recognize(self, _image):
            return None

    def rendered_pages():
        yield ArrayLayoutPageInput(1, page_png(1))
        assert first_tracker_started.wait(10), (
            "page 1 detection must start before the renderer yields page 2"
        )
        yield ArrayLayoutPageInput(2, page_png(2))

    recognizer = Agent3ElementRecognizer(
        yolo=_ParallelYolo(),
        table_recognizer=_NoTable(),
        node_ocr=_MinerU(),
        io_workers=4,
        node_ocr_orientations=1,
    )
    result = recognizer.recognize_stream(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, b""), ArrayLayoutPageInput(2, b"")),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
        ),
        rendered_pages(),
        on_progress=lambda completed, total: progress.append((completed, total)),
    )

    assert [page.page_number for page in result.pages] == [1, 2]
    assert progress == [(value, 10) for value in range(1, 11)]


@pytest.mark.parametrize("blocked_stage", ["table", "ocr"])
def test_provider_wait_releases_page_worker(blocked_stage, monkeypatch):
    """等待上游返回期间必须释放页工作者，让后续页继续推进。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/pipeline.py``
    的依赖驱动调度：页阶段把请求交给网络并等待外部任务时，不占用页工作者。因此
    即使只配置一个页工作者，第一页在等表格识别或节点名读取返回时，后续页的检测仍能
    开始。用例参数化覆盖两个等待点，并确认等待期间已释放整页位图。

    **2. 必要性（出错时的后果）**
    页工作者数量受限是为了控制内存。若等待网络时仍占住工作者，第一页的网络往返会
    阻塞后面所有页的本地检测，页数越多总时长越线性；同理，若等待期间持有整页位图，
    "少量页工作者"的内存上限优势也随之失效。

    **3. 回归背景**
    锁定"页间串行、内存占用高"这一问题：``4c5ebbc fix: Agent3并发性能提升``
    （2026-09-09）引入依赖驱动的页流水线并新增本用例；``5e32b13`` 相关约定
    （等待期间不驻留整页位图）也在同一用例中被持续锁定。

    **4. 与其他测试的关系**
    ``test_agent3_stream_starts_first_page_before_renderer_finishes`` 覆盖渲染侧
    重叠；本用例覆盖"网络等待不占工作者"这一调度细节，参数化的两个等待点分别对应
    表格与节点名两条通道。``tests/test_agent3_geometry.py`` 不涉及调度。

    **5. 何时更新或删除**
    - 更新：调度实现或等待点数量改变时同步调整参数表；若将来改为异步请求，应改为
      断言"等待期间工作者可用"的等价条件。
    - 删除：仅当页阶段不再在工作者上执行网络等待时。删除前把"等待不得阻塞后续页"
      的约定迁移到新的调度实现。
    """
    last_page_detected = threading.Event()
    provider_started = threading.Event()
    failures = []
    decoded_pages = []
    from count_and_design.application.ai_statistics.element_recognition.node_label import NodeNameRecognizer
    original_encode = NodeNameRecognizer.encode_crop

    def encode(decoded, bbox):
        decoded_pages.append(decoded)
        return original_encode(decoded, bbox)

    monkeypatch.setattr(NodeNameRecognizer, "encode_crop", staticmethod(encode))

    def wait_for_later_page():
        if blocked_stage != "table":
            assert decoded_pages
            for decoded in decoded_pages:
                with pytest.raises(ValueError, match="closed image"):
                    decoded.getpixel((0, 0))
        provider_started.set()
        if not last_page_detected.wait(5):
            failures.append(blocked_stage)

    def page_png(number):
        return png_bytes(480, 320, (number, 0, 0))

    class Yolo:
        def detect(self, image, *, model_type):
            if image.getpixel((0, 0))[0] == 3:
                last_page_detected.set()
            return SimpleNamespace(detections=[
                DetectionResult("Node", .95, BoundingBox(0, 0, 180, 300))
            ])

    class Table:
        def recognize(self, image):
            with Image.open(BytesIO(image)) as loaded:
                first = loaded.getpixel((0, 0))[0] == 1
            if first and blocked_stage == "table":
                wait_for_later_page()
            return BlockDiagramTableResult(
                project_type="IBEX",
                equipment_family="CBX",
                string_info=(BlockDiagramTableRow("INV 1001-CBX01", 2),),
            )

    class Ocr:
        def parse_file(self, image, *, filename, **kwargs):
            if "page-1-" in filename and blocked_stage == "ocr":
                wait_for_later_page()
            return SimpleNamespace(markdown="INV 1001-CBX01")

    recognizer = Agent3ElementRecognizer(
        yolo=Yolo(), table_recognizer=Table(), node_ocr=Ocr(),
        page_workers=1, io_workers=6,
    )
    def rendered_pages():
        yield ArrayLayoutPageInput(1, page_png(1))
        assert provider_started.wait(5), "Page 1 must reach the provider during rendering"
        yield ArrayLayoutPageInput(2, page_png(2))
        yield ArrayLayoutPageInput(3, page_png(3))

    result = recognizer.recognize_stream(ElementRecognitionRequest(
        pages=tuple(ArrayLayoutPageInput(n, b"") for n in (1, 2, 3)),
        tracker_definitions=(TrackerDefinition("2-string", 2),),
    ), rendered_pages())
    assert not failures, f"{blocked_stage} wait blocked later-page detection"
    assert [page.page_number for page in result.pages] == [1, 2, 3]
    assert not any(issue.code.endswith("_failed") for issue in result.all_issues)


def test_same_page_models_overlap():
    """同一页的 Tracker 与 Box 两个模型必须并行检测。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中同页检测的并发约定：同一页的 Tracker 检测与 Box 检测是两个独立模型，必须
    同时进行，不能一个等另一个完成。用例用成对栅栏要求两次检测互相等到对方，并以
    没有检测失败告警作为并行成功的证据。

    **2. 必要性（出错时的后果）**
    两个模型各自要做一次较重的推理。若退化为串行，每页检测时间接近翻倍，多页图纸
    下用户等待明显变长；由于检测在页工作者上执行，串行还会压缩页间重叠的空间，
    进一步放大总时长。

    **3. 回归背景**
    锁定"推理慢、CPU 利用率低"这一问题：``4c5ebbc fix: Agent3并发性能提升``
    （2026-09-09）把同页两个模型改为并行提交并新增本用例，是页工作者释放与页间
    重叠之后的又一层并发优化。

    **4. 与其他测试的关系**
    ``tests/test_yolo_detector.py`` 覆盖模型路由的并发预算与线程配置（上游），验证
    的是预算计算而非两次检测是否同时在途；本用例是"同页双模型并行"的唯一保护，
    与节点名并发、表格并发用例分属不同阶段。

    **5. 何时更新或删除**
    - 更新：检测接口改为单次多模型调用时，应改为断言"两模型在同一批推理中提交"的
      等价条件；模型数量变化时同步调整。
    - 删除：仅当同页检测不再由本识别器编排时。删除前把"同页独立模型并行"的约定
      迁移到新的检测编排。
    """

    barrier = threading.Barrier(2, timeout=5)

    class Yolo:
        def detect(self, image, *, model_type):
            barrier.wait()
            return SimpleNamespace(detections=[
                DetectionResult("Node", .95, BoundingBox(0, 0, 180, 300))
            ])

    class Table:
        def recognize(self, image):
            return None

    class Ocr:
        def parse_file(self, *args, **kwargs):
            return SimpleNamespace(markdown="INV 1001-CBX01")

    result = Agent3ElementRecognizer(
        yolo=Yolo(), table_recognizer=Table(), node_ocr=Ocr(), page_workers=1,
    ).recognize(ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, png_bytes(480, 320)),),
        tracker_definitions=(TrackerDefinition("2-string", 2),),
    ))
    assert not any(issue.code.endswith("detection_failed") for issue in result.all_issues)


def test_agent3_table_orchestration_has_no_combined_deadline() -> None:
    """Page orchestration must not cap independent locate/extract steps.

    Actual extraction budget and prompt propagation are covered by the fast
    configuration boundary tests at the table recognizer/provider boundary.
    """

    from count_and_design.application.ai.llm.deadline import remaining
    from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.prompts import table_instructions

    observed: dict[str, float | None] = {}

    class _BudgetRecordingTable:
        def recognize(self, _image):
            observed["remaining"] = remaining()
            return None

    class _FakeYolo:
        def detect(self, _image, *, model_type, confidence=None):
            del model_type, confidence
            return SimpleNamespace(
                detections=[
                    DetectionResult("Node", 0.95, BoundingBox(0, 0, 180, 300))
                ]
            )

    class _EmptyOcr:
        def parse_file(self, *_args, **_kwargs):
            return SimpleNamespace(markdown="")

    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_BudgetRecordingTable(),
        node_ocr=_EmptyOcr(),
    )
    recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, png_bytes(480, 320)),),
            tracker_definitions=(TrackerDefinition("2-string", 2),),
        )
    )

    assert observed["remaining"] is None
