"""True end-to-end tests that run against a real drawing.

These are opt-in: they need a real PDF on disk and are skipped otherwise, so
``pytest -m "not e2e"`` (the default CI selection) runs without them.

Run them locally with::

    $env:COUNT_AND_DESIGN_E2E_PDF = "C:\\path\\to\\array_layout.pdf"
    $env:COUNT_AND_DESIGN_E2E_PAGE = "2"          # optional, 1-based
    .venv\\Scripts\\python.exe -m pytest -m e2e -q

Unlike the unit/integration suite, this file exercises the real production
path: pdfium renders the page, the bundled ONNX tracker model runs on the
downscaled image exactly like ``Agent3ElementRecognizer`` does.  The LLM
stages (table extraction, node naming, review) still require a live service or
recorded responses; see ``tests/README-tests.md`` for how to extend this file
with a recording.
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import pytest

pytestmark = [pytest.mark.e2e, pytest.mark.live_configuration]

# Numeric smoke floors for the opt-in run. The bundled tracker model uses a
# 0.25 confidence threshold, and a real array-layout page carries many tracker
# rows, so a handful of spurious boxes must not pass.
MIN_TRACKER_CONFIDENCE = 0.25
MIN_TRACKER_DETECTIONS = 5


def _real_drawing() -> Path:
    """The drawing under test, or skip when it is not configured."""

    configured = os.environ.get("COUNT_AND_DESIGN_E2E_PDF", "").strip()
    if not configured:
        pytest.skip("set COUNT_AND_DESIGN_E2E_PDF to a real drawing to run e2e tests")
    path = Path(configured)
    if not path.is_file():
        pytest.skip(f"COUNT_AND_DESIGN_E2E_PDF does not exist: {path}")
    return path


def _page_index() -> int:
    """0-based page index from the 1-based ``COUNT_AND_DESIGN_E2E_PAGE``."""

    raw = os.environ.get("COUNT_AND_DESIGN_E2E_PAGE", "1").strip() or "1"
    return max(0, int(raw) - 1)


def test_real_drawing_renders_and_yolo_detects_elements() -> None:
    """在真实阵列图纸页上串起 pdfium 渲染与内置 ONNX 追踪检测器。

    **1. 目的 / 保护的约定**
    保护真实生产链路上三个模块的配合：
    ``src/count_and_design/application/ai_statistics/pdf_rendering.py`` 的按需
    高分辨率渲染入口必须真的把磁盘上的 PDF 页渲成 PNG；``src/count_and_design/
    application/ai_statistics/element_recognition/service.py`` 中 Agent3 的图像
    准备与检测前降采样必须把该 PNG 转成可检测位图，并把长边缩到内置模型导出的
    检测尺寸、同时回传能还原到页面坐标的缩放比例；``src/count_and_design/
    application/ai/yolo/runtime.py`` 中随包发布的 tracker 模型与检测器必须在
    这张真实位图上检出足量且可信的追踪框，且框坐标落在位图范围内。现场工程师
    用真实电气图纸跑元素识别与数量统计时，依赖的就是这一整条路径。

    **2. 必要性（出错时的后果）**
    这是唯一用真实图纸驱动本进程渲染与真实模型的用例。渲染一旦失败或输出非
    PNG，用户在现场打开图纸就会看不到任何页面、Agent3 直接无结果；降采样与
    回算比例若错位，识别框与真实导线、节点对不上，统计数量随之错误而界面不
    报错；若只断言"框的置信度在 0 到 1 之间、宽高为正"，再多虚假框也会让用例
    通过，因此本用例额外要求最小检出数与置信度下限，防止内置模型失效或阈值
    漂移被静默放过。

    **3. 回归背景**
    非回归用例。本测试文件是整改期间在工作树中新增的、尚未纳入 git 跟踪的文件
    （`git log` 对该路径无任何记录），因此无法给出提交 hash；它锁定的是功能约定
    而非某个已修复缺陷。被测路径均为功能提交引入：高分辨率渲染入口随
    ``4715bcc feat: Implement the basic functions of Agent3``（2026-08-25）进入
    版本历史，检测降采样逻辑在 ``fd69c4c WIP: Agent3`` 中成形。用例不带
    ``regression`` 标记（文件仅有模块级 ``e2e``）。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_agent1.py`` 的对应用例只钉渲染的默认边界与进程池
    入口，且使用合成 PDF；``tests/test_yolo_detector.py`` 用合成输入覆盖检测器的
    模型加载、非极大值抑制与输出结构，不碰真实图纸；``tests/test_agent2_overall_site.py``
    把渲染入口整体打桩，不验证真实出图。本用例是 tests/ 中唯一把"真实图纸渲染 →
    图像准备 → 降采样 → 内置模型推理"串起来并施加检出数量下限的用例。

    **5. 何时更新或删除**
    - 更新：渲染或图像准备的对外接口发生变化（如降采样改为返回新的结构、最大
      检测边调整）、内置模型或文件名更换、烟测下限需要随新图纸调整时，同步修改
      本用例；按 ``tests/README-tests.md`` 为 LLM 阶段补录播后，可把表格抽取与
      节点命名也纳入本文件的端到端范围。
    - 删除：仅当出现了另一条同样在真实图纸上覆盖完整生产路径、且断言强度不低于
      本用例的端到端用例时。删除前须把"真实渲染与内置模型必须能产出足量可信
      追踪框"这条约定迁移过去；否则即使默认跳过，也不应直接丢弃这份唯一覆盖。
    """

    from PIL import Image

    from count_and_design.application.ai.yolo.runtime import (
        TRACKER_MODEL_FILENAME,
        OnnxRuntimeYoloDetector,
        bundled_yolo_model_dir,
    )
    from count_and_design.application.ai_statistics.element_recognition.service import (
        _downscale_for_detection,
    )
    from count_and_design.application.ai_statistics.element_recognition.service import (
        prepare_agent3_page_image,
    )
    from count_and_design.application.ai_statistics.pdf_rendering import (
        render_high_resolution_page,
    )

    png = render_high_resolution_page(
        _real_drawing(),
        _page_index(),
        width=6000,
        height=9000,
    )
    assert png.startswith(b"\x89PNG"), "pdfium did not return a PNG"

    with Image.open(BytesIO(png)) as loaded:
        decoded = prepare_agent3_page_image(loaded)
    # Mirror the recognizer's detection path: downscale before inference.
    detect_image, scale_x, scale_y = _downscale_for_detection(decoded, 3072)
    assert scale_x > 0 and scale_y > 0

    detector = OnnxRuntimeYoloDetector(
        bundled_yolo_model_dir() / TRACKER_MODEL_FILENAME
    )
    detections = detector.detect(detect_image)

    assert len(detections) >= MIN_TRACKER_DETECTIONS, (
        "the bundled tracker model found too few trackers on a real page"
    )
    width, height = detect_image.size
    for item in detections:
        assert item.confidence >= MIN_TRACKER_CONFIDENCE
        assert 0.0 <= item.confidence <= 1.0
        box = item.box
        assert box.x2 > box.x1 and box.y2 > box.y1
        # Boxes are in the downscaled detection bitmap's pixel space.
        assert -1.0 <= box.x1 < box.x2 <= width + 1.0
        assert -1.0 <= box.y1 < box.y2 <= height + 1.0
