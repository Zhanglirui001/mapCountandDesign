from __future__ import annotations

import json
from functools import partial
from types import SimpleNamespace

import pytest

from conftest import png_bytes
from count_and_design.application.ai import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics import (
    Agent3ElementRecognizer,
    ArrayLayoutPageInput,
    BlockDiagramTableError,
    BlockDiagramTableResult,
    BlockDiagramTableRow,
    ElementRecognitionRequest,
    PanelOrientation,
    TableLocation,
    TrackerDefinition,
    build_agent3_debug_payload,
)


pytestmark = pytest.mark.unit
_png = partial(png_bytes, 240, 160)


def test_agent3_debug_export_contains_all_intermediate_results() -> None:
    """导出保留模型输入元数据与各阶段证据，以源 PDF 文件名和原始页码代替页面图。"""

    image_bytes = _png()

    class _Yolo:
        def detect(self, _image, *, model_type, confidence=None):
            del confidence
            if model_type == "tracker":
                detections = [
                    DetectionResult(
                        "Node",
                        0.97,
                        BoundingBox(0, 0, 220, 150),
                        class_id=0,
                        source="tracker-model",
                    ),
                    DetectionResult(
                        "Tracker",
                        0.91,
                        BoundingBox(20, 20, 80, 60),
                        class_id=1,
                        raw={"tensor": (1, 2, 3)},
                    ),
                ]
            else:
                detections = [
                    DetectionResult(
                        "Box",
                        0.88,
                        BoundingBox(100, 70, 120, 90),
                        class_id=0,
                    )
                ]
            return SimpleNamespace(detections=detections)

    class _Table:
        def recognize(self, _image):
            return BlockDiagramTableResult(
                project_type="IBEX",
                equipment_family="CBX",
                strategy="mineru_glm",
                string_info=(BlockDiagramTableRow("INV1001-CBX-01", 2),),
                table_bbox=BoundingBox(1, 2, 30, 40),
                markdown="| FROM | STRINGS |",
                raw_llm={"answer": {"ok": True}},
                raw_output={
                    "content": "{\"equipment_family\": \"CBX\"}",
                    "model": "Qwen3.5-9B",
                },
            )

    class _Ocr:
        def parse_file(self, _image, *, filename, **_kwargs):
            return SimpleNamespace(
                markdown="INV1001-CBX-01",
                raw={"confidence": 0.93, "filename": filename},
            )

    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(7, image_bytes),),
        tracker_definitions=(TrackerDefinition("2-string", 2, 1, "Panel-A"),),
        expected_inv_names=("INV1001",),
        default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        project_name="Debug project",
        pdf_path=r"C:\drawings\中文 项目.pdf",
    )
    result = Agent3ElementRecognizer(
        yolo=_Yolo(),
        table_recognizer=_Table(),
        node_ocr=_Ocr(),
        io_workers=4,
        node_ocr_orientations=2,
    ).recognize(request)

    payload = build_agent3_debug_payload(request, result)
    # The public contract must be directly writable with the stdlib JSON encoder.
    json.dumps(payload, ensure_ascii=False)

    assert payload["schema_version"] == "agent3-debug-v3"
    assert payload["timing_clock"]["timestamps"] == "UTC ISO-8601"
    spans = payload["execution_timeline"]
    assert {row["step"] for row in spans} >= {"tracker_detection", "table_recognition", "node_ocr", "finalizing"}
    assert all(row["status"] in {"completed", "failed"} and row["ended_at"]
               and row["duration_ms"] >= 0 for row in spans)
    assert payload["input_data"]["file_name"] == "中文 项目.pdf"
    input_page = payload["input_data"]["pages"][0]
    assert input_page["page_number"] == 7
    assert input_page["byte_length"] == len(image_bytes)
    assert "png_base64" not in json.dumps(payload)
    assert build_agent3_debug_payload(None, result)["input_data"]["file_name"] == "中文 项目.pdf"

    table = payload["table_recognition_results"][0]["data"]["result"]
    assert table["strategy"] == "mineru_glm"
    assert table["markdown"] == "| FROM | STRINGS |"
    assert table["raw_llm"] == {"answer": {"ok": True}}
    assert table["raw_output"] == {
        "content": "{\"equipment_family\": \"CBX\"}",
        "model": "Qwen3.5-9B",
    }

    tracker_data = payload["yolo_tracker_detection_results"][0]["data"]
    assert [item["label"] for item in tracker_data["detections"]] == [
        "Node",
        "Tracker",
    ]
    assert tracker_data["detections"][1]["raw"] == {"tensor": [1, 2, 3]}

    box_data = payload["yolo_box_detection_results"][0]["data"]
    assert box_data["detections"][0]["label"] == "Box"

    ocr_data = payload["ocr_node_name_results"][0]["data"][0]
    assert ocr_data["final_node_name"] == "INV1001-CBX-01"
    assert ocr_data["selected"]["confidence"] == 0.93
    assert [item["angle_deg"] for item in ocr_data["readings"]] == [0]


def test_agent3_debug_export_reuses_metadata_and_drops_legacy_page_images() -> None:
    """复用识别时记录的尺寸与校验信息，并从旧快照中剔除页面图片。"""

    image_bytes = _png()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(18, b"", pdf_path="/drawings/Source Drawing.pdf"),),
        tracker_definitions=(TrackerDefinition("2-string", 2),),
    )
    metadata = {"page_number": 18, "byte_length": len(image_bytes),
                "sha256": "captured-model-input", "width": 240, "height": 160}
    result = SimpleNamespace(raw={"debug_pages": [{"page_number": 18, "input": {
        **metadata, "png_base64": "legacy-page-image",
    }}]}, pages=())

    payload = build_agent3_debug_payload(
        request,
        result,
    )

    input_page = payload["input_data"]["pages"][0]
    assert input_page == metadata
    assert payload["input_data"]["file_name"] == "Source Drawing.pdf"
    assert "png_base64" not in json.dumps(payload)


def test_debug_export_does_not_access_gui_page_image_cache() -> None:
    from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
        ElementRecognitionPage,
    )

    class UnreadablePageImages:
        def get(self, *_args):
            raise AssertionError("Debug export must not load or render page images")

    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(18, b""),),
        tracker_definitions=(),
        pdf_path=r"C:\drawings\Source Drawing.pdf",
    )
    page = SimpleNamespace(page_number=18, image_width=6000, image_height=4000)
    state = SimpleNamespace(
        _request=request,
        _result=SimpleNamespace(raw={}, pages=(page,)),
        _page_images=UnreadablePageImages(),
    )
    payload = ElementRecognitionPage.debug_export_payload(state)
    assert payload["input_data"]["file_name"] == "Source Drawing.pdf"
    assert payload["input_data"]["pages"] == [
        {"page_number": 18, "width": 6000, "height": 4000}
    ]
    assert "png_base64" not in json.dumps(payload)


def test_agent3_debug_export_keeps_located_region_on_table_failure() -> None:
    """抽取失败时仍然要报告定位器找到的区域。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/debug_export.py``
    与 ``src/count_and_design/application/ai_statistics/element_recognition/block_diagram_table/common.py``
    的约定：当表格已定位、但后续视觉模型抽取失败时，业务错误携带定位到的区域（表格框、
    定位来源、参与裁剪的每个区域及其类型、定位阶段的原始诊断），导出函数要把这些原样
    写入文档；此时表格结果本身为空，错误原因单独给出。识别结果每页也保留同一区域与
    来源，供界面继续在图纸上标出表格位置。

    **2. 必要性（出错时的后果）**
    表格识别失败时，使用者首先要区分“根本没找到表”和“找到了却读不出来”。若失败分支
    只写错误文本而丢掉区域，排查者既无法判断是定位模型漏检还是模型抽取能力问题，也不
    知道失败的裁剪图对应图纸的哪一块；界面上表格框与来源随之消失，用户只能对着空白
    重跑。区域信息是失败现场里唯一能证明“定位曾经成功”的证据。

    **3. 回归背景**
    回归性锁定（未叠加 ``regression`` 标记，模块只有 ``unit``）：在 ``0c55a98 fix:
    agent3稳定性改进``（2026-09-14）之前，表格抽取失败后导出里只有错误文本，定位阶段
    找到的区域完全丢失，使用者无法区分“定位失败”与“抽取失败”；该提交为失败路径补上
    区域信息并同时引入本用例（上游同一修复在 ``tests/test_block_diagram_table.py`` 中
    以 ``regression`` 标记保护）。``491d55a fix: 回退MinerU时，取与YOLO框的交集最大者；
    否则将所有识别结果以多图形式发送给表格提取模型，以避免类型判断错误导致的表格识别
    失败``（2026-09-17）让定位可能返回多个待裁剪区域，导出随之增加区域列表，本用例同步
    补上该断言。

    **4. 与其他测试的关系**
    ``tests/test_block_diagram_table.py`` 的抽取失败/空抽取用例以集成方式覆盖识别器把
    定位区域挂到业务错误上（上游），``tests/test_agent3_geometry.py`` 的主流程用例只
    断言每页的表格框来源。本用例是唯一检查这些信息真正进入导出文档的用例，覆盖下游的
    序列化层。

    **5. 何时更新或删除**
    - 更新：区域的结构（新增区域类型、来源取值、诊断字段）或导出字段命名变化时同步
      改写；若将来在失败时也导出裁剪图本身，应在本用例补上该产物的断言。
    - 删除：仅当业务错误不再携带定位区域、或导出不再记录表格失败现场时。删除前应把
      “失败也要保留定位区域以便区分定位与抽取问题”的约定迁到取代它的失败路径用例。
    """

    image_bytes = _png()

    class _Yolo:
        def detect(self, _image, *, model_type, confidence=None):
            del confidence
            if model_type == "tracker":
                return SimpleNamespace(detections=[
                    DetectionResult(
                        "Node",
                        0.97,
                        BoundingBox(0, 0, 220, 150),
                        class_id=0,
                        source="tracker-model",
                    ),
                ])
            return SimpleNamespace(detections=[])

    class _Table:
        def recognize(self, _image):
            raise BlockDiagramTableError(
                "Claude table extraction failed: Bedrock server request "
                "returned HTTP 503.",
                location=TableLocation(
                    bbox=BoundingBox(0.1, 0.25, 0.9, 0.75),
                    source="yolo",
                    raw={"yolo_confidence": 0.95, "yolo_seconds": 0.5},
                ),
            )

    class _Ocr:
        def parse_file(self, _image, *, filename, **_kwargs):
            return SimpleNamespace(markdown="", raw={})

    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(2, image_bytes),),
        tracker_definitions=(TrackerDefinition("2-string", 2),),
    )
    result = Agent3ElementRecognizer(
        yolo=_Yolo(),
        table_recognizer=_Table(),
        node_ocr=_Ocr(),
        io_workers=2,
        node_ocr_orientations=1,
    ).recognize(request)

    page = result.pages[0]
    assert page.table_bbox == BoundingBox(24.0, 40.0, 216.0, 120.0)
    assert page.table_bbox_source == "yolo"

    payload = build_agent3_debug_payload(request, result)
    json.dumps(payload, ensure_ascii=False)
    table = payload["table_recognition_results"][0]["data"]
    assert table["result"] is None
    assert table["location"] == {
        "table_bbox": {"x1": 0.1, "y1": 0.25, "x2": 0.9, "y2": 0.75},
        "source": "yolo",
        "regions": [
            {
                "bbox": {"x1": 0.1, "y1": 0.25, "x2": 0.9, "y2": 0.75},
                "kind": "yolo",
                "block_index": None,
            }
        ],
        "raw_output": {"yolo_confidence": 0.95, "yolo_seconds": 0.5},
    }


def test_agent3_debug_export_records_raw_llm_on_table_failure() -> None:
    """模型响应解析失败时，导出要保留原始回复原文。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/debug_export.py``
    与 ``src/count_and_design/application/ai_statistics/element_recognition/block_diagram_table/common.py``
    的约定：表格识别在解析或校验模型回复时失败，业务错误要带上模型返回的原始内容
    （回复正文、模型名，以及产生它的提示词），导出函数要把它与错误原因一并写入文档，
    同时表格结果为空。

    **2. 必要性（出错时的后果）**
    “模型没按约定格式回答”是表格识别最常见的失败，错误文本本身通常只说解析失败，不足以
    定位。若原始回复被丢掉，排查者只能看到一句笼统的失败提示，既无法判断是提示词有
    问题、用错了模型，还是返回被截断，只能让用户重跑并寄希望于这次成功；保留原文后，
    支持人员可以直接对照提示词与模型输出复现问题。

    **3. 回归背景**
    非回归用例：失败时保留原始回复随 Agent3 基础功能由 ``4715bcc feat: Implement the
    basic functions of Agent3``（2026-08-25）引入，锁定的是当时的导出契约；没有针对该
    行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_block_diagram_table.py`` 覆盖收集原始响应的函数本身（跳过空字段、容忍
    非标准内容）。本用例是表格抽取失败路径把原始回复落进导出文档的唯一保护。

    **5. 何时更新或删除**
    - 更新：原始回复增加或更名对排查有意义的字段（例如结束原因、用量）时应同步补充
      断言；若导出改为统一的结构化诊断对象，需相应改写断言形状。
    - 删除：仅当失败时不再需要保留模型原文时。删除前应把“解析失败必须留下原始回复以供
      复盘”的约定迁到新的失败诊断用例。
    """

    image_bytes = _png()

    class _Yolo:
        def detect(self, _image, *, model_type, confidence=None):
            del confidence
            if model_type == "tracker":
                return SimpleNamespace(detections=[
                    DetectionResult(
                        "Node",
                        0.97,
                        BoundingBox(0, 0, 220, 150),
                        class_id=0,
                        source="tracker-model",
                    ),
                ])
            return SimpleNamespace(detections=[])

    class _Table:
        def recognize(self, _image):
            raise BlockDiagramTableError(
                "The LLM response was not valid JSON.",
                raw_llm={
                    "content": "here is the table, sorry no json",
                    "model": "Qwen3.5-9B",
                    "prompt": "| FROM | STRINGS |",
                },
            )

    class _Ocr:
        def parse_file(self, _image, *, filename, **_kwargs):
            return SimpleNamespace(markdown="", raw={})

    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(2, image_bytes),),
        tracker_definitions=(TrackerDefinition("2-string", 2),),
    )
    result = Agent3ElementRecognizer(
        yolo=_Yolo(),
        table_recognizer=_Table(),
        node_ocr=_Ocr(),
        io_workers=2,
        node_ocr_orientations=1,
    ).recognize(request)

    payload = build_agent3_debug_payload(request, result)
    json.dumps(payload, ensure_ascii=False)

    table = payload["table_recognition_results"][0]["data"]
    assert table["result"] is None
    assert table["error"] == "The LLM response was not valid JSON."
    assert table["raw_llm"] == {
        "content": "here is the table, sorry no json",
        "model": "Qwen3.5-9B",
        "prompt": "| FROM | STRINGS |",
    }
