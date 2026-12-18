from __future__ import annotations

from pathlib import Path

from PIL import Image

import pytest

from count_and_design.application.ai import (
    BoundingBox,
    DetectionResult,
    YoloResult,
    draw_yolo_preview,
    save_yolo_preview,
)
from conftest import png_bytes


pytestmark = pytest.mark.unit


def _result() -> YoloResult:
    return YoloResult(
        model_type="box",
        model_path="box.onnx",
        image="page.png",
        detections=[
            DetectionResult(
                label="Box",
                confidence=0.9,
                class_id=0,
                box=BoundingBox(10, 10, 50, 50),
                source="test",
            )
        ],
    )


@pytest.mark.parametrize("from_bytes", [False, True], ids=["path", "bytes"])
def test_draw_and_save_yolo_preview(tmp_path: Path, from_bytes: bool) -> None:
    """YOLO 检测预览必须把检测框真正画出来，并且能落盘成可再次打开的图片。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/preview.py`` 中两个对外函数
    的核心约定：``draw_yolo_preview`` 把一次 YOLO 检测结果叠加成一张 RGB 预览图，
    ``save_yolo_preview`` 把同一张图落到指定路径并返回该路径。无论输入的是磁盘上
    的图片路径还是内存中的 PNG 字节，预览图都应以原图尺寸为基准、在每个检测框位置
    留下可见标记；落盘时要自动补出缺失的父目录，返回的路径与真正写出的位置一致，
    且写出的文件能作为图片被重新打开。参数化覆盖 path / bytes 两种输入形态。

    **2. 必要性（出错时的后果）**
    这两个函数是给人看的调试与验收手段：``test_scripts/run_yolo_config.py`` 与
    ``run_block_schedule_yolo.py`` 依赖它输出带框的标注图，用于判断模型的框位置和
    数量是否符合预期。如果它只是"能解码、能存盘"却没有真正画出框（框落在图外、
    颜色与背景无法区分、坐标未按图片实际尺寸换算），使用者拿到的是一张干净原图，
    却会误以为检测结果为空或完全正确，据此刻画出错误的模型结论；如果落盘不再补建
    父目录，或返回路径与实际写入位置不一致，调用脚本会在生成预览时报错，或把产物
    写到意料之外的位置。预览功能退化成"静默的空图"比显式失败更难排查。

    **3. 回归背景**
    非回归用例：本文件与 ``preview.py`` 都由 ``43bc1d6 feat: add configurable AI
    service framework``（2026-07-30）随功能一并引入，此后没有针对该行为的缺陷修复
    提交，因此不叠加 ``regression`` 标记（当前仅有模块级 ``unit`` 标记）。

    **4. 与其他测试的关系**
    ``tests/test_yolo_detector.py`` 覆盖的是上游"检测"环节（模型加载、类别感知的
    NMS、结果结构与 JSON 输出、CPU 并行预算等），完全不触碰绘制与落盘逻辑；
    整个 ``tests/`` 目录中没有第二个用例调用 ``draw_yolo_preview`` 或
    ``save_yolo_preview``。本用例是这两个公开函数唯一的保护。

    **5. 何时更新或删除**
    - 更新：预览的输出形态改变时（例如改为直接返回编码后的图片字节、调整对输入
      类型的支持范围），同步改写"框可见 + 产物可重新打开"的观察方式；若将来为
      预览新增对用户可见的选项（自定义颜色、线宽），应在本用例内补充相应断言，
      而不是另建一条几乎相同的用例。
    - 删除：仅当这两个函数被整体移除、或不再作为公开 API 导出时。若 GUI/脚本
      转而消费另一种预览实现，应把本用例迁移到新实现上，"预览必须真的画出检测框"
      这条约定本身仍需保护，不能随函数一起丢掉。
    """

    image_path = tmp_path / "page.png"
    output_path = tmp_path / "previews" / "page.jpg"
    Image.new("RGB", (80, 60), "white").save(image_path)
    source = png_bytes(80, 60) if from_bytes else image_path

    preview = draw_yolo_preview(source, _result())
    saved_path = save_yolo_preview(
        source,
        _result(),
        output_path,
    )

    # 两种输入来源都必须真正画出检测框，而不只是解码成功。
    assert preview.size == (80, 60)
    assert preview.getpixel((10, 10)) != (255, 255, 255)
    assert saved_path == output_path
    assert output_path.exists()
    with Image.open(output_path) as saved:
        assert saved.getpixel((10, 10)) != (255, 255, 255)
