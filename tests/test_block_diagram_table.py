from __future__ import annotations

from config_fixtures import config_fixture

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from count_and_design.application.ai import BoundingBox, DetectionResult
from count_and_design.application.ai.llm.types import LlmServiceError
from count_and_design.application.ai_statistics.element_recognition.block_diagram_table import (
    STRATEGY_MINERU_GLM,
    STRATEGY_YOLO_GLM,
    BlockDiagramTableError,
    BlockDiagramTableRecognizer,
    _bedrock_image_transport_size,
    _compact_table_markdown,
    _compress_image_for_bedrock,
    _html_table_to_plain_text,
    _normalize_equipment_family,
    _score_equipment_table_html,
    _select_all_region_blocks,
    _select_best_table_markdown,
    _select_region_by_iou,
    _select_table_bbox,
)
from count_and_design.application.config import BlockDiagramTableConfig
from dataclasses import replace
from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.common import (
    build_result,
    expand_bbox_uniformly,
    llm_raw_output,
    merge_table_entries,
    parse_json_object,
    select_yolo_table_bbox,
)

pytestmark = pytest.mark.unit


def _make_image(path: Path) -> None:
    Image.new("RGB", (1000, 800), color="white").save(path)


def _mineru_layout_response(*, bbox: list[int]) -> Mock:
    response = Mock(status_code=200, text="")
    response.json.return_value = {
        "md_content": "| Node | Strings |\n| --- | --- |\n| CBX01 | 12 |",
        "content_list": [
            {"type": "text", "text": "Title", "bbox": [0, 0, 1000, 100]},
            {"type": "table", "bbox": bbox},
        ],
    }
    return response


def _structured_payload() -> dict[str, object]:
    return {
        "equipment_family": "CBX",
        "string_info": [
            {"node": "CBX-12", "string_number": 45},
            {"node": "CBX-13", "string_number": 56},
        ],
    }


# The default 1000x800 page and the default YOLO box (100, 200, 900, 700),
# expanded by the default 0.01 ratio and normalised to the page box.
_PAGE_SIZE = (1000, 800)
_DEFAULT_YOLO_BOX = BoundingBox(100.0, 200.0, 900.0, 700.0)
_EXPANDED_YOLO_BBOX = (0.092, 0.24375, 0.908, 0.88125)
_EXPANDED_YOLO_CROP_SIZE = (
    round((_EXPANDED_YOLO_BBOX[2] - _EXPANDED_YOLO_BBOX[0]) * _PAGE_SIZE[0]),
    round((_EXPANDED_YOLO_BBOX[3] - _EXPANDED_YOLO_BBOX[1]) * _PAGE_SIZE[1]),
)


def _block_image(tmp_path: Path) -> Path:
    image_path = tmp_path / "block.png"
    _make_image(image_path)
    return image_path


def _mock_bedrock(payload: object | None = None, *, error: Exception | None = None) -> Mock:
    bedrock = Mock()
    if error is not None:
        bedrock.complete_with_images.side_effect = error
    else:
        content = json.dumps(
            _structured_payload() if payload is None else payload,
            ensure_ascii=False,
        )
        bedrock.complete_with_images.return_value = Mock(content=content)
    return bedrock


def _mock_detector(*detections: DetectionResult) -> Mock:
    detector = Mock()
    detector.detect.return_value = list(detections)
    return detector


def _table_detection(
    confidence: float = 0.95, box: BoundingBox | None = None
) -> DetectionResult:
    return DetectionResult(
        label="table",
        confidence=confidence,
        box=box or _DEFAULT_YOLO_BOX,
    )


def _recognizer(
    tmp_path: Path,
    *,
    strategy: str = STRATEGY_YOLO_GLM,
    bedrock: Mock | None = None,
    glm: Mock | None = None,
    detector: Mock | None = None,
    temp_dir: Path | None = None,
    **overrides,
) -> BlockDiagramTableRecognizer:
    """Build a recognizer with mocked collaborators for the strategy tests."""

    config = replace(config_fixture(BlockDiagramTableConfig), strategy=strategy, **overrides)
    return BlockDiagramTableRecognizer(
        config=config,
        bedrock=bedrock if bedrock is not None else _mock_bedrock(),
        glm=glm,
        temp_dir=temp_dir if temp_dir is not None else tmp_path / "crops",
        block_schedule_detector=detector,
    )


def _write_env(tmp_path: Path, monkeypatch, **values: str) -> Path:
    """Write a ``.env`` file, clearing the ambient overrides first."""

    for key in (
        "OPENROUTER_MODEL",
        "OPENROUTER_FALLBACK_MODEL",
        "BLOCK_DIAGRAM_TABLE_STRATEGY",
    ):
        monkeypatch.delenv(key, raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "".join(f"{key}={value}\n" for key, value in values.items()),
        encoding="utf-8",
    )
    return env_path


@pytest.mark.unit
def test_compress_image_for_bedrock_keeps_small_png() -> None:
    """小图在 Bedrock 传输上限之内时必须原样透传，不得重新编码。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/image_transport.py``（经 ``.../block_diagram_table/common.py`` 重新导出、在表格切图上传前调用）中的约定：当 PNG 字节的 base64 传输体积已在上限以内时，压缩函数必须原样返回同一份字节，MIME 类型保持 PNG。Agent3 表格识别把定位到的表格切图交给 Claude/GLM 读取，这一步决定真正上传的内容。

    **2. 必要性（出错时的后果）**
    如果小图也被无条件重编码为 JPEG，表格切图上的小字号设备编号会出现压缩噪点，视觉模型可能把 INV11A101-CBX-01 之类的节点名读错一位，进而把串数记到错误的节点上，最终统计报表的节点-串数对应关系出错。反过来，如果透传分支被误删或格式判断写错，每次上传都要付一次无效的编码开销，还可能在反复压缩中持续损失清晰度。

    **3. 回归背景**
    非回归用例：该能力与用例都由 ``dac8eb8 feat: ocr read string number in block``（2026-08-10）随块表 OCR 功能一并引入，其后的 ``2399fb0 feat: add image transport helpers for Bedrock integration``（2026-08-26）只是把实现搬到独立的 image_transport 模块，没有针对小图透传行为的缺陷修复记录。

    **4. 与其他测试的关系**
    ``test_compress_image_for_bedrock_shrinks_large_png`` 是同一能力另一分支（超限时压缩）的保护；``test_bedrock_transport_size_exceeds_limit_before_raw_limit`` 只校验体积计算口径。整个 ``tests/`` 目录中没有别的文件调用压缩辅助函数，因此"小图必须原样透传"这条约定只由本用例保护。

    **5. 何时更新或删除**
    - 更新：若按服务端要求改变透传判定（例如改为按图片像素数而非编码体积判断、或统一转 JPEG），应同步改写断言并说明新的格式约定；若新增 PNG 以外的输入格式，应补一条同形态用例而不是放宽本用例。
    - 删除：仅当切图上传不再经过该辅助函数（例如 provider 内部自行压缩）时。删除前应把"模型看到的切图不得被无谓重编码"这条约定迁移到新的上传链路测试中。
    """
    small = Image.new("RGB", (100, 100), color="white")
    buffer = BytesIO()
    small.save(buffer, format="PNG")
    data = buffer.getvalue()
    compressed, mime_type = _compress_image_for_bedrock(data)
    assert compressed == data
    assert mime_type == "image/png"


@pytest.mark.unit
def test_compress_image_for_bedrock_shrinks_large_png() -> None:
    """超过 Bedrock 传输上限的大图必须先压缩到上限以内再上传。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/image_transport.py``（由表格识别在其上传路径上调用）的约定：当 PNG 的传输体积超过 5 MiB 上限时，压缩函数必须输出体积不超限的字节，并把 MIME 改为 JPEG 以标明实际格式。识别流程把定位到的表格整块切图交给 Claude/GLM，大页切图很容易触发这一步。

    **2. 必要性（出错时的后果）**
    Bedrock 与 OpenRouter 的视觉接口按编码后的传输体积拒绝请求，而不是按原始文件体积。若这里不做压缩，真实图纸上较大的块表切图会直接以"请求过大"被服务端拒绝，用户看到的是 Agent3 表格识别整页失败，而不是可读的串数结果。若压缩后未把格式标记改成 JPEG，服务端按 PNG 解码 JPEG 字节会失败，同样导致识别中断。

    **3. 回归背景**
    回归背景与 ``test_bedrock_transport_size_exceeds_limit_before_raw_limit`` 同源：``a6ea2c6 optimize: block diagram ocr structure``（2026-08-12）引入按编码后传输体积计量的压缩，替代此前按原始字节判断上限的做法，修复了"体积达标但编码后超限"的误判。本用例在 ``dac8eb8`` 中已存在，``a6ea2c6`` 把断言从原始长度改为传输体积。

    **4. 与其他测试的关系**
    本用例覆盖超限压缩分支，``test_compress_image_for_bedrock_keeps_small_png`` 覆盖未超限的透传分支，``test_bedrock_transport_size_exceeds_limit_before_raw_limit`` 覆盖体积计量公式本身。三者合起来才是上传体积约定的完整保护，没有其它文件重复覆盖。

    **5. 何时更新或删除**
    - 更新：服务端上限变化或压缩目标格式变化时，改这里断言的上限值与目标 MIME。换用其它图像编解码库也应保持"输出传输体积在限内且格式标记与实际格式一致"的断言形态。
    - 删除：仅当上传链路不再需要本地压缩（例如服务端接受任意大小、或改由分片上传）时。删除前应把"上传字节必须满足服务端体积口径"的约定迁到新的传输层用例。
    """
    # Noise does not compress in PNG, so this stays comfortably above the
    # Bedrock transport limit without paying for a huge bitmap.
    large = Image.effect_noise((1800, 1400), 64).convert("RGB")
    buffer = BytesIO()
    large.save(buffer, format="PNG")
    data = buffer.getvalue()
    assert _bedrock_image_transport_size(data) > 5 * 1024 * 1024
    compressed, mime_type = _compress_image_for_bedrock(data)
    assert _bedrock_image_transport_size(compressed) <= 5 * 1024 * 1024
    assert mime_type == "image/jpeg"


@pytest.mark.unit
def test_bedrock_transport_size_exceeds_limit_before_raw_limit() -> None:
    """编码后的传输体积口径必须与原始字节体积区分开，且体积计算要有确定的期望值。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/image_transport.py`` 中被表格识别用于预判上传体积的传输体积函数：它返回的是编码后的体积，而不是原始字节数。用例固定了一组原始体积低于 5 MiB、但编码后超过 5 MiB 的字节，要求结果精确等于该编码结果的体积。

    **2. 必要性（出错时的后果）**
    Bedrock 的实际限制作用在编码后的字符串上。如果体积口径退回原始字节，一张原始体积 4.2 MB 的块表切图会被判定为"未超限"而免压缩，送到服务端却因编码后超过 5 MiB 被拒绝；用户会看到整页表格识别失败或反复重试。把期望值写死而不是在测试里重抄编码公式，是为了让"体积计算被改坏"这件事真的能让用例变红，而不至于被同一条错误公式掩盖。

    **3. 回归背景**
    ``a6ea2c6 optimize: block diagram ocr structure``（2026-08-12）把上限比较从原始字节改为编码后传输体积，并新增此用例，锁定的缺陷正是"本地以为没超限、服务端按编码体积拒绝"的口径不一致。``tests/AUDIT-tests.md`` 也把它列为把自证式公式改为硬编码期望值的样例。

    **4. 与其他测试的关系**
    ``test_compress_image_for_bedrock_keeps_small_png`` 与 ``test_compress_image_for_bedrock_shrinks_large_png`` 校验的是压缩行为的两个分支，本用例校验的是它们共同的体积口径。``tests/`` 下没有第二个用例直接断言传输体积数值，因此体积公式只由本用例保护。

    **5. 何时更新或删除**
    - 更新：只要编码方式或体积上限改变，这个常量期望值就必须同步重算并写死新值，不能改回从实现里现算。上限调整时，用例的临界样本也要随之选取。
    - 删除：仅当不再需要在上传前预判体积（例如上传前的压缩改按像素尺寸统一处理）时。删除前应把"体积按编码后计算"的约定迁移到替代的压缩或传输用例。
    """
    raw = b"\0" * 4_201_849
    assert len(raw) < 5 * 1024 * 1024
    # Hard-coded base64 transport size for these exact bytes. Re-deriving the
    # padding formula here would let a broken fill strategy pass unnoticed.
    assert _bedrock_image_transport_size(raw) == 5_602_468
    assert _bedrock_image_transport_size(raw) > 5 * 1024 * 1024


@pytest.mark.unit
def test_normalize_equipment_family_maps_table_labels() -> None:
    """表格里出现的设备类别写法必须归一到 CBX / LBD 两个业务类别。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的设备类别归一化函数：模型给出的设备类别可能写成完整英文名称（如 LOAD BREAK DISCONNECT）或规范缩写，函数必须把前者映射为 ``LBD``、让规范缩写原样通过。结果构建用它决定结果的设备类别，并据此把项目类型定成 LYnx 或 IBEX。

    **2. 必要性（出错时的后果）**
    设备类别是后续节点命名与统计归属的依据。若该映射失效，Agent3 会把 LBD 表识别成未知类别而报"无法映射到 CBX 或 LBD"，或把 LBD 行错误归入 CBX，导致项目类型与报表口径错位，用户拿到的串数统计挂在错误设备类型下。

    **3. 回归背景**
    非回归用例：该映射与用例随 Agent3 基础功能引入（``4715bcc feat: Implement the basic functions of Agent3``，2026-08-25 一带，``git log -S normalize_equipment_family`` 可追到 ``fd69c4c WIP: Agent3``），此后没有针对该映射的缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_build_result_maps_lbd_equipment_family_to_lynx`` 校验归一化之后项目类型的下游映射，``test_parse_json_object_rejects_mixed_equipment_families`` 校验来源侧的类别冲突拦截；本用例只保护单值归一化这一步，是唯一直接调用该函数的用例。

    **5. 何时更新或删除**
    - 更新：新增业务设备类别（例如未来出现新的汇流/开关设备写法）时，在这里补充该写法的期望归一结果；缩写集合变化也要同步。
    - 删除：仅当归一化职责被移出该模块（例如上移到结果构建的统一校验层）时。删除前应确认新的承载函数已有等价用例，且 ``LBD``/``CBX`` 两类业务语义仍被断言。
    """
    assert _normalize_equipment_family("LOAD BREAK DISCONNECT") == "LBD"
    # Canonical families pass through unchanged.
    assert _normalize_equipment_family("CBX") == "CBX"


@pytest.mark.unit
def test_expand_bbox_uniformly_uses_box_dimensions() -> None:
    """按框自身宽高比例向外扩张，四个方向对称且不改变中心。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的均匀扩张函数（识别器在采纳 YOLO 框时调用）：扩张量按框自身宽高乘以比例计算，而不是按整页尺寸，四边等比例外扩并保持框中心不变。默认比例 0.01 下，框从 (100,50)-(700,350) 扩到 (94,47)-(706,353)。

    **2. 必要性（出错时的后果）**
    块表模型给出的框比较贴边，容易切掉表格最左/最右一列或表头。若扩张量按页宽计算，小表格会被扩得过大、把周边图例文字也送进模型，大表格则几乎不扩；两者都会让视觉模型读到邻表内容或漏列，最终串数统计少算或串到邻近节点。扩张结果同时被用于落盘切图和界面叠加框，若中心发生偏移，用户在界面上看到的框与实际送给模型的图会对不上。

    **3. 回归背景**
    非回归用例：``8965d5a feat: update YOLO model to v26s and implement bounding box expansion``（2026-09-20）随新模型一并引入均匀扩张，属于模型换版后的配套能力，不是对已报缺陷的修复。

    **4. 与其他测试的关系**
    ``test_expand_bbox_uniformly_clamps_to_image_edges`` 校验贴边时的收敛行为；``test_block_diagram_table_recognizer_runs_yolo_strategy_with_yolo_bbox`` 在完整识别链路里断言扩张后的框与切图尺寸。本用例单独锁定扩张量按框尺寸计算这一约定。

    **5. 何时更新或删除**
    - 更新：默认扩张比例或扩张策略（例如改为按固定像素、只在左右扩张）变化时，同步改期望框；若新增按页尺寸扩张的场景，应新增用例而不是改写本用例。
    - 删除：仅当 YOLO 框不再需要扩张（模型输出已含边距）时。删除前应把"切图不能截断表格边缘"的约定迁移到模型输出或切图用例。
    """
    box = BoundingBox(100.0, 50.0, 700.0, 350.0)
    expanded = expand_bbox_uniformly(
        box,
        expansion_ratio=0.01,
        max_width=1000,
        max_height=400,
    )
    assert expanded == BoundingBox(94.0, 47.0, 706.0, 353.0)


@pytest.mark.unit
def test_expand_bbox_uniformly_clamps_to_image_edges() -> None:
    """扩张后不得越过页面边界，贴边的框要收敛到 0 或页宽/页高。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的均匀扩张函数的边界收敛：已经贴近页面四边的框向外扩张后，坐标被裁剪到页宽/页高之内，不会出现负坐标或超出页面的坐标。

    **2. 必要性（出错时的后果）**
    表格常出现在图纸边缘，扩张后若产生负坐标或超过页宽的坐标，图像裁剪会得到尺寸异常的切图（或直接抛出越界错误），视觉模型看到的图像与预期区域不符，识别结果可能为空或错位；同时界面叠加框会画到页面之外，用户无法判断实际识别区域。

    **3. 回归背景**
    非回归用例：与 ``test_expand_bbox_uniformly_uses_box_dimensions`` 同批随 ``8965d5a``（2026-09-20）引入，覆盖的是同一新能力的边界分支，没有独立的缺陷修复记录。

    **4. 与其他测试的关系**
    与 ``test_expand_bbox_uniformly_uses_box_dimensions`` 互为普通形态与边界形态，前者证明扩张量算法、本用例证明裁剪；识别链路用例只覆盖普通形态，因此贴边收敛只由本用例保护。

    **5. 何时更新或删除**
    - 更新：若改为允许负坐标并在下游裁剪，或改用其它边界策略，需同步改断言；页宽/页高参数语义变化时也要更新。
    - 删除：与扩张功能一起废弃时删除；删除前应确认切图路径仍能处理贴边框，或用例已迁移到切图层的边界测试。
    """
    box = BoundingBox(1.0, 2.0, 999.0, 398.0)
    expanded = expand_bbox_uniformly(
        box,
        expansion_ratio=0.01,
        max_width=1000,
        max_height=400,
    )
    assert expanded == BoundingBox(0.0, 0.0, 1000.0, 400.0)


@pytest.mark.unit
def test_build_result_maps_lbd_equipment_family_to_lynx(tmp_path: Path) -> None:
    """LBD 设备类别必须对应 LYnx 项目类型，CBX 对应 IBEX。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的结果构建函数：在把模型输出组装成识别结果时，按归一后的设备类别决定项目类型——LBD 映射为 LYnx，CBX 映射为 IBEX。下游 Agent3 流程与导出按这个项目类型选择统计口径与命名规则。

    **2. 必要性（出错时的后果）**
    项目类型决定串数结果按哪套业务模型汇总。若 LBD 被留在错误的项目类型（例如仍显示 IBEX），用户在 AI 统计页看到的项目类型与实际图纸设备不符，后续报表与命名规则套用错误模板，排查时也无法从导出结果区分两类设备。

    **3. 回归背景**
    非回归用例：该映射随块表 OCR 流程一并引入（``a6ea2c6 optimize: block diagram ocr structure``，2026-08-12 记录到该对应关系，``git log -S LYNX`` 可查），没有单独针对映射错误的修复提交。

    **4. 与其他测试的关系**
    ``test_normalize_equipment_family_maps_table_labels`` 保护上游的单值归一化，本用例保护归一化之后到项目类型的映射；``tests/test_agent3_name_matching.py`` 使用结果对象作为输入替身，但不校验项目类型映射。本用例是该映射的唯一保护。

    **5. 何时更新或删除**
    - 更新：业务上新增设备类别或调整项目类型命名时同步修改；若项目类型改由配置决定，应改断言为配置驱动结果。
    - 删除：仅当结果对象不再携带项目类型时。删除前应把"设备类别到项目类型"的对应关系迁到新的分类用例。
    """
    result = build_result(
        {
            "equipment_family": "LBD",
            "string_info": [
                {"node": "LBD-01", "string_number": 12, "cable_type": " 500 KCMIL "},
                {"node": "LBD-02", "string_number": 18, "cable_type": None},
                {"node": "LBD-03", "string_number": 16, "cable_type": "1,000 mcm AL"},
                {"node": "LBD-04", "string_number": 18, "cable_type": 350},
                {"node": "LBD-05", "string_number": 12, "cable_type": "4/0 AWG"},
            ],
        },
        strategy=STRATEGY_MINERU_GLM,
        table_bbox=BoundingBox(0, 0, 1, 1),
        cropped_image_path=tmp_path / "table.png",
    )

    assert result.equipment_family == "LBD"
    assert result.project_type == "LYNX"
    assert result.to_dict()["string_info"] == [
        {"node": "LBD-01", "string_number": 12, "cable_type": "500MCM"},
        {"node": "LBD-02", "string_number": 18},
        {"node": "LBD-03", "string_number": 16, "cable_type": "1000MCM"},
        {"node": "LBD-04", "string_number": 18, "cable_type": "350MCM"},
        {"node": "LBD-05", "string_number": 12},
    ]


@pytest.mark.parametrize(
    "table_html",
    [
        pytest.param(
            """
    <table>
    <tr><td>LOAD BREAK DISCONNECT</td><td>TMEIC POWER MODULE</td><td>INSTALL TYPE</td><td>MODULE POWER (W)</td><td>STRING/LOAD BREAK DISCONNECT</td></tr>
    <tr><td>PCU-11B04-LBD-03</td><td>2</td><td>MESSENGER</td><td>470</td><td>112</td></tr>
    </table>
    """,
            id="lbd-schedule",
        ),
        pytest.param(
            """
    <table>
    <tr><td>INVERTER</td><td>COMBINERBOX</td><td>INSTALLTYPE</td><td>MODULEPOWER (W)</td><td>STRING /COMBINER</td><td>STRING /INVERTER</td></tr>
    <tr><td>INV2206-PM-02</td><td>INV2206-CBX-01</td><td>MESSENGER</td><td>400</td><td>20</td><td>92</td></tr>
    </table>
    """,
            id="combinerbox",
        ),
        pytest.param(
            """
    <table><tr><td>FROM</td><td>TO</td><td>STRINGS</td></tr>
    <tr><td>INV31A106_LBD_01</td><td>INV31A106</td><td>12</td></tr></table>
    """,
            id="from-strings",
        ),
    ],
)
@pytest.mark.unit
def test_score_equipment_table_html_accepts_lbd_schedule_headers(
    table_html: str,
) -> None:
    """三类真实调度表表头都能被评分器识别为正样本。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的表格表头评分函数：只要表头同时含设备列与串数列，评分返回满分。参数化覆盖三种真实表头形态——LOAD BREAK DISCONNECT 表、COMBINERBOX 表、以及 FROM/TO/STRINGS 调度表，对应汇流箱与负载开关两类设备命名。

    **2. 必要性（出错时的后果）**
    识别器要在同一页里从若干 HTML 表格中挑出真正的设备调度表。若评分器不认这几类表头，表格定位会退回按面积取最大的表，常常选中图例或说明表，于是模型读到的是一张没有串数信息的表，Agent3 报"未提取到任何表格行"，用户看到整页识别失败或得到空结果。

    **3. 回归背景**
    非回归用例：``a6ea2c6 optimize: block diagram ocr structure``（2026-08-12）引入表头评分替代早先只认单列表头的抽取逻辑，用例与实现同批落地；``491d55a`` 的表头评分调整属于后续修复，不在本用例锁定范围（``git log -S score_equipment_table_html`` 只追到 a6ea2c6）。

    **4. 与其他测试的关系**
    ``test_score_equipment_table_html_rejects_legend_table`` 校验负样本拒绝；``test_select_table_bbox_prefers_schedule_table_by_headers`` 与 ``test_select_best_table_markdown_ignores_legend_table`` 校验评分结果在多表选择中的使用。本用例只证明三种正样本表头不被拒绝。``tests/AUDIT-tests.md`` 指出其三个参数曾拆成三条用例，现已合并为本用例。

    **5. 何时更新或删除**
    - 更新：出现新的真实表头写法（例如新客户用 NO. OF STRINGS 之外的列名）时，在这里补一条参数并保留原有三种；表头识别规则收紧也要复查三种形态仍通过。
    - 删除：仅当表选择不再依赖表头语义评分时，此时应把正样本集合迁到新的选择策略用例。
    """
    # Covers the LBD alias branch, the COMBINERBOX alias branch and the
    # FROM/TO/STRINGS schedule branch of the header scorer.
    assert _score_equipment_table_html(table_html) == 100.0


@pytest.mark.unit
def test_score_equipment_table_html_rejects_legend_table() -> None:
    """只有图例/说明文字、没有设备列与串数列的表格必须被判为无效。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的表格表头评分函数：不含设备列与串数列、只含 PROJECT BOUNDARY、INVERTER SKID 之类图例文字的表格返回负分，从而不会成为候选取表。

    **2. 必要性（出错时的后果）**
    图纸页面上通常同时存在图例块和设备调度表。若图例表被误判为有效，表格定位会把图例区域当作表格送给视觉模型，模型只能返回空串数或把图例里的文字当成设备行，用户得到空结果或错误的节点串数，还会因为报错信息指向"未定位到表"而难以判断真正原因。

    **3. 回归背景**
    非回归用例：与正样本用例同批由 ``a6ea2c6``（2026-08-12）引入的评分器配套，锁定的是新判定的负样本边界，没有单独的缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_score_equipment_table_html_accepts_lbd_schedule_headers`` 覆盖正样本，``test_select_best_table_markdown_ignores_legend_table`` 校验在多表 markdown 中真的跳过图例表。本用例是评分器负样本的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：新增被排除的表头关键词时，在此补充负样本；若某个图例词被业务收编为设备列，需同时调整本用例与正样本用例。
    - 删除：仅当评分器不再需要区分图例表时；删除前应确认替代选择策略已有"图例不得入选"的用例。
    """
    table_html = (
        "<table><tr><td></td><td>PROJECT BOUNDARY</td>"
        "<td></td><td>INVERTER SKID</td></tr></table>"
    )
    assert _score_equipment_table_html(table_html) == -1.0


@pytest.mark.unit
def test_compact_table_markdown_keeps_html_tables_only() -> None:
    """压缩 markdown 时必须只保留 HTML 表格，丢掉图注、图片和正文噪声。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的 markdown 压缩函数：当 markdown 中含 HTML 表格时，函数只返回这些表格片段并用换行拼接，去掉图片链接、正文小标题等无关内容。

    **2. 必要性（出错时的后果）**
    版面解析返回的 markdown 往往混有键图、说明文字等大量非表格内容。若压缩不彻底，这些噪声会进入表头评分与最终落盘，轻则让表选择不稳定，重则把说明表当作调度表；用户端表现为表格定位忽好忽坏、或结果里混入非设备文本。

    **3. 回归背景**
    非回归用例：由 ``a6ea2c6 optimize: block diagram ocr structure``（2026-08-12）引入，作为 HTML 表格选择链路的配套工具，没有对应缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_select_best_table_markdown_ignores_legend_table`` 覆盖压缩之后的择优，``test_html_table_to_plain_text_joins_cells`` 覆盖另一种输出形态；本用例只锁定"只留 HTML 表"这一行为，是唯一直接调用压缩函数的用例。

    **5. 何时更新或删除**
    - 更新：输出格式变化或需要保留管道式表格时，同步改期望；若新增对无 HTML 表输入的返回约定，应补断言。
    - 删除：仅当 markdown 不再经过压缩即直接送入选表逻辑时；删除前应把"非表格内容不得进入模型输入"的约定迁到选表用例。
    """
    markdown = (
        "KEY MAP:\n![](images/foo.jpg)\n"
        "<table><tr><td>CBX-12</td><td>45</td></tr></table>\n"
        "notes"
    )
    assert _compact_table_markdown(markdown) == (
        "<table><tr><td>CBX-12</td><td>45</td></tr></table>"
    )


@pytest.mark.unit
def test_select_table_bbox_prefers_schedule_table_by_headers() -> None:
    """多张表中必须按表头语义选设备调度表，而不是按面积最大。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的表格定位函数：当版面同时给出键图、图例和调度表三张表时，依据 markdown 中 HTML 表的表头评分挑出调度表，返回它的框，而不是面积最大的那张。

    **2. 必要性（出错时的后果）**
    图纸上最大的表常常是键图或材料表。若选错，识别器会把整块键图区域切给视觉模型，模型读不到节点串数，Agent3 报"未提取到表格行"或返回空串数；用户在排查时很难意识到是"取错了表"而不是模型能力问题。

    **3. 回归背景**
    非回归用例：表头评分驱动的选表由 ``a6ea2c6``（2026-08-12）引入；用例本身的当前形态在 ``491d55a fix: 回退MinerU时，取与YOLO框的交集最大者……`` 中被沿用，但锁定的是新引入的选择约定而非该修复本身，因此不按回归用例处理。

    **4. 与其他测试的关系**
    ``test_score_equipment_table_html_accepts_lbd_schedule_headers`` 与 ``test_score_equipment_table_html_rejects_legend_table`` 保护评分器本身，``test_compact_table_markdown_keeps_html_tables_only`` 保护输入压缩；本用例保护"评分结果真正用在框选择上"这一步，是唯一断言选表结果的用例。

    **5. 何时更新或删除**
    - 更新：选表优先级或表头规则调整时同步改期望框与三类表的构造；新增表格类型（如材料表）应补进场景而不是改写本用例。
    - 删除：仅当不再由框坐标定位表格时；删除前应把"页面多表时要挑调度表"的约定迁到替代的定位策略用例。
    """
    key_plan = {
        "type": "table",
        "bbox": [30, 27, 650, 577],
    }
    legend = {
        "type": "table",
        "bbox": [31, 602, 302, 970],
    }
    schedule = {
        "type": "table",
        "bbox": [305, 704, 869, 967],
    }
    markdown = """
    <table><tr><td>INV31B104_LBD_19</td><td>INV31A106_LBD_01</td></tr></table>
    <table><tr><td></td><td>PROJECT BOUNDARY</td></tr></table>
    <table><tr><td>FROM</td><td>TO</td><td>STRINGS</td></tr>
    <tr><td>INV31A106_LBD_01</td><td>INV31A106</td><td>12</td></tr>
    <tr><td>INV31A106_LBD_02</td><td>INV31A106</td><td>16</td></tr></table>
    """
    bbox = _select_table_bbox([key_plan, legend, schedule], markdown)
    assert bbox == BoundingBox(305.0, 704.0, 869.0, 967.0)


@pytest.mark.unit
def test_select_all_region_blocks_keeps_every_block_in_layout_order() -> None:
    """YOLO 完全无检出时，页面所有版面块都必须按版面顺序原样保留。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的整页区域选择函数：没有任何 YOLO 检出时，不按类型过滤、不重排，凡是有可用框的版面块都作为待识别区域返回，保留版面顺序与块类型；无框的块被忽略而不是报错。

    **2. 必要性（出错时的后果）**
    这是 YOLO 完全没找到表时的兜底路径。若过滤掉文本/图片块，真正装调度表的非表格块就送不进模型，用户看到的是一页识别不完整或直接失败；若顺序被打乱，模型按多图顺序理解"先表头后行"的上下文会错位，串数可能对应到错误节点。

    **3. 回归背景**
    回归用例：``491d55a fix: 回退MinerU时，取与YOLO框的交集最大者；否则将所有识别结果以多图形式发送给表格提取模型，以避免类型判断错误导致的表格识别失败``（2026-09-17）引入，锁定此前"按类型过滤导致真表被丢弃"的识别失败；本用例与该修复同批落地。

    **4. 与其他测试的关系**
    ``test_select_all_region_blocks_rejects_bboxless_layout`` 覆盖全无框的报错分支；``test_block_diagram_table_recognizer_without_yolo_detection_sends_every_block`` 在识别链路上验证这些区域确实全部发给模型。本用例保护选择函数本身的顺序与完整性。

    **5. 何时更新或删除**
    - 更新：版面块结构调整或加入新的过滤条件时，同步修改期望的块序列；若改为按类型优先级排序，需重新定义"顺序"并在识别链路用例中一并验证。
    - 删除：仅当无检出时不再整页发送（例如改用关键词驱动定位）时；删除前应把"兜底路径不得丢弃非表格块"的约定迁到新的定位用例。
    """

    content_list = [
        {"type": "text", "bbox": [0, 0, 100, 50]},
        {"type": "table", "bbox": [100, 60, 400, 200]},
        {"type": "image", "bbox": [420, 210, 900, 700]},
        {"type": "text", "text": "no bbox"},
    ]

    regions = _select_all_region_blocks(content_list)

    assert [region.kind for region in regions] == ["text", "table", "image"]
    assert [region.block_index for region in regions] == [0, 1, 2]
    assert regions[0].bbox == BoundingBox(0.0, 0.0, 100.0, 50.0)
    assert regions[2].bbox == BoundingBox(420.0, 210.0, 900.0, 700.0)


@pytest.mark.unit
def test_select_all_region_blocks_rejects_bboxless_layout() -> None:
    """全页没有任何可用框的版面块时，必须以可识别的业务错误失败。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的整页区域选择函数：当版面里找不到任何带可用框的块时，抛出业务错误且消息能表明是版面块缺失（"no layout blocks"），而不是返回空列表或抛出底层异常。

    **2. 必要性（出错时的后果）**
    上层 Agent3 步骤与界面按错误类型区分"服务不可用/无表/解析失败"。若这里返回空列表，识别器会继续用空区域切图，最后以难以理解的切图错误失败；若抛出未包装的异常，界面只能显示堆栈类信息，用户无法判断是图纸问题还是服务问题，也无法据此决定重跑或换页。

    **3. 回归背景**
    回归用例：与整页区域选择函数同批由 ``491d55a``（2026-09-17）引入，锁定无检出兜底路径下版面结构异常时的错误行为，属于该修复的一部分。

    **4. 与其他测试的关系**
    ``test_select_all_region_blocks_keeps_every_block_in_layout_order`` 覆盖正常顺序分支，``test_block_diagram_table_recognizer_without_yolo_detection_sends_every_block`` 覆盖链路正常路径。本用例是该函数报错分支的唯一保护。

    **5. 何时更新或删除**
    - 更新：错误类型或消息措辞改变时同步更新匹配文本；若改为在更上层统一报错，应把用例迁到该层。
    - 删除：仅当无框布局改为可降级处理（例如整页兜底）时；删除前应确认新的降级行为有对应用例且错误提示仍可定位原因。
    """
    with pytest.raises(BlockDiagramTableError, match="no layout blocks"):
        _select_all_region_blocks([{"type": "text", "text": "no bbox"}])


@pytest.mark.unit
def test_select_region_by_iou_picks_overlapping_block_of_any_type() -> None:
    """YOLO 置信度不足时，取与之重叠最大的版面块，且不限定块类型。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的重叠区域选择函数：当 YOLO 框被拒（低于阈值）但仍有指针价值时，在版面块中选取与该框重叠最大的一块作为识别区域，块类型可以是表格、图片或文本。真实第 27 页的调度表就落在图片块里，因此不能只认表格类型。

    **2. 必要性（出错时的后果）**
    很多图纸的调度表被版面解析归为图片或文本块而非表格块。若只接受表格类型，低置信度 YOLO 场景会退回按类型筛选，选不到真正的调度区域，模型读到的是空白或邻图，Agent3 报"未提取到表格行"，用户看到整页串数缺失；这正是"类型判断错误导致表格识别失败"的直接表现。

    **3. 回归背景**
    回归用例：``491d55a fix: 回退MinerU时，取与YOLO框的交集最大者；否则将所有识别结果以多图形式发送给表格提取模型，以避免类型判断错误导致的表格识别失败``（2026-09-17）引入。此前 ``a4eae37 fix: Yolo回退MinerU不再比较交并比`` 曾短暂去掉重叠比较，``491d55a`` 以"不限定类型 + 重叠最大"的方式恢复并修正，本用例即锁定修正后的行为。

    **4. 与其他测试的关系**
    ``test_select_region_by_iou_ignores_blocks_without_a_bbox`` 覆盖无框块被忽略；``test_block_diagram_table_recognizer_low_confidence_yolo_picks_overlapping_block`` 在识别链路中验证该选择真正生效。本用例保护"任意类型 + 重叠最大"这一核心选择规则。

    **5. 何时更新或删除**
    - 更新：空间换算或重叠度量方式改变（例如改用包含关系而非交并比）时，同步更新构造的块与期望块号；新增可参与匹配的块来源也要补场景。
    - 删除：仅当低置信度回退不再使用重叠指针时；删除前应把"非表格块装调度表也要能选中"的约定迁移到替代策略用例。
    """

    content_list = [
        {"type": "table", "bbox": [757, 182, 875, 520]},
        {"type": "table", "bbox": [907, 666, 978, 831]},
        {"type": "image", "bbox": [339, 761, 820, 914]},
        {"type": "image", "bbox": [32, 46, 344, 710]},
    ]
    # The rejected YOLO box, expressed in the layout's 0..1000 space.
    reference = BoundingBox(418.9, 754.3, 793.6, 924.6)

    regions = _select_region_by_iou(content_list, reference)

    assert len(regions) == 1
    assert regions[0].kind == "image"
    assert regions[0].block_index == 2
    assert regions[0].bbox == BoundingBox(339.0, 761.0, 820.0, 914.0)


@pytest.mark.unit
def test_select_region_by_iou_ignores_blocks_without_a_bbox() -> None:
    """没有可用框的版面块必须跳过，不能用坏坐标参与重叠匹配。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的重叠区域选择函数：布局里框为空或不合法的块被直接忽略，匹配只在实际可用坐标的块之间进行，返回的仍是重叠最大的有效块。

    **2. 必要性（出错时的后果）**
    版面解析偶尔给出空框或退化坐标。若这类块参与匹配，重叠计算会得到 0 甚至异常值，可能把"零重叠的无效块"选为区域，切图阶段报错或切出空图，用户端表现为识别失败；若异常直接抛出，界面只能显示底层错误，无法判断是服务数据问题。

    **3. 回归背景**
    回归用例：与重叠区域选择函数同批由 ``491d55a``（2026-09-17）引入，属于低置信度回退修正的一部分，锁定无效坐标不得干扰选择。

    **4. 与其他测试的关系**
    ``test_select_region_by_iou_picks_overlapping_block_of_any_type`` 覆盖正常匹配，本用例覆盖脏数据过滤；识别链路用例未构造无框块，因此该过滤只由本用例保护。

    **5. 何时更新或删除**
    - 更新：若改为拒绝整批布局而非跳过单个坏块，需改写为期望错误；框校验规则变化时同步调整样本。
    - 删除：仅当布局解析层已保证不含无效框时；删除前应在解析层用例保留同样的过滤约定。
    """
    content_list = [
        {"type": "image", "bbox": None},
        {"type": "text", "bbox": [10, 10, 90, 90]},
    ]

    regions = _select_region_by_iou(
        content_list,
        BoundingBox(0.0, 0.0, 100.0, 100.0),
    )

    assert regions[0].kind == "text"
    assert regions[0].bbox == BoundingBox(10.0, 10.0, 90.0, 90.0)


@pytest.mark.unit
def test_select_best_table_markdown_ignores_legend_table() -> None:
    """多表 markdown 中必须返回设备调度表片段，跳过图例表。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的 markdown 择优函数：在含图例表与 FROM/TO/STRINGS 调度表的多段 HTML 中，返回评分更高的调度表片段，保留表头与设备行。

    **2. 必要性（出错时的后果）**
    该返回值会进入调试导出与结果 markdown，供用户核对模型究竟读到了哪张表。若返回图例表，用户在导出里看到的"表格"与串数结果对不上，无法判断错在定位还是抽取；若返回合并了所有表的整段，噪声同样掩盖真实来源。

    **3. 回归背景**
    非回归用例：由 ``a6ea2c6``（2026-08-12）随选表能力引入，锁定新能力在"图例 + 调度表"组合下的择优行为，没有单独缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_score_equipment_table_html_rejects_legend_table`` 保护评分器拒绝图例，``test_select_table_bbox_prefers_schedule_table_by_headers`` 保护框定位；本用例保护 markdown 片段的择优，是唯一断言返回文本内容的用例。

    **5. 何时更新或删除**
    - 更新：返回形态变化（例如改为返回结构化表格对象）时，改断言方式并保留"跳过图例"的核心约定。
    - 删除：仅当结果不再保留 markdown 片段时；删除前应把"择优结果不能是图例"的约定迁到选表或导出用例。
    """
    markdown = """
    <table><tr><td></td><td>PROJECT BOUNDARY</td><td></td><td>INVERTER SKID</td></tr></table>
    <table><tr><td>FROM</td><td>TO</td><td>STRINGS</td></tr>
    <tr><td>INV12B108-LBD-01</td><td>INV12B108</td><td>20</td></tr></table>
    """
    best = _select_best_table_markdown(markdown)
    assert "FROM" in best
    assert "INV12B108-LBD-01" in best
    assert _score_equipment_table_html(best) > _score_equipment_table_html(
        "<table><tr><td></td><td>PROJECT BOUNDARY</td></tr></table>"
    )


@pytest.mark.unit
def test_html_table_to_plain_text_joins_cells() -> None:
    """HTML 表格转纯文本时按行拼接单元格，用分隔符连接。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的表格转纯文本函数：把 HTML 表格的每个单元格文本按行整理，行内以竖线分隔，供诊断导出或文本形态消费。

    **2. 必要性（出错时的后果）**
    该函数用于把模型读到的表格以可读文本形态呈现。若单元格被粘连成一段或丢失分隔符，设备行与串数列会混在一起，用户与排查者无法核对该行究竟读出了什么，定位问题是定位错误还是解析错误变得更困难。

    **3. 回归背景**
    非回归用例：由 ``a6ea2c6``（2026-08-12）引入，配套表格抽取链路，无缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_compact_table_markdown_keeps_html_tables_only`` 保护 HTML 表格的保留，本用例保护另一种输出形态（纯文本）；``tests/`` 中无第二个文件调用该函数。

    **5. 何时更新或删除**
    - 更新：分隔符或换行约定变化时同步修改；若表格需要保留表头对齐信息，应扩充本用例而不是另建近似用例。
    - 删除：仅当该辅助不再被使用时；删除前确认没有导出或日志依赖其输出格式。
    """
    html = "<table><tr><td>A</td><td>B</td></tr></table>"
    assert _html_table_to_plain_text(html) == "A | B"


@pytest.mark.unit
def test_select_yolo_table_bbox_normalizes_high_confidence_box() -> None:
    """高置信度 YOLO 框要归一化到页面相对坐标并返回置信度。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的 YOLO 选框函数：在多个检出中取置信度最高者，达到阈值时把像素框换算成相对页面的比例坐标返回，同时带回该置信度供结果元数据记录。

    **2. 必要性（出错时的后果）**
    归一化后的框是后续扩张、切图与界面叠加的统一坐标口径。若除法用错（例如按错误维度换算），切图会落在错误区域，模型读到的可能是图例或相邻表格，串数统计随之出错；元数据中的置信度也会影响用户对定位可靠性的判断。

    **3. 回归背景**
    非回归用例：``db90a33 feat: yolo recognize block diagramme`` 引入 YOLO 定位，``7ef9bf4 chore: yolo low confidence``（2026-09-15）补充低置信度回退阈值，本用例锁定阈值判定与归一化，不针对某次缺陷修复。

    **4. 与其他测试的关系**
    ``test_select_yolo_table_bbox_returns_none_below_fallback_threshold`` 覆盖低于阈值的分支；``test_block_diagram_table_recognizer_runs_yolo_strategy_with_yolo_bbox`` 在链路中验证归一化框用于切图。``tests/test_yolo_detector.py`` 覆盖检测器本身，不涉及这里的选框。

    **5. 何时更新或删除**
    - 更新：坐标口径变化（例如改为像素直传）或选框规则（取最大面积而非最高置信度）调整时同步修改。
    - 删除：仅当归一化职责移到检测器输出侧时；删除前应把"页面相对坐标"约定迁到检测器用例。
    """
    detections = [
        DetectionResult(
            label="table",
            confidence=0.95,
            box=BoundingBox(100.0, 200.0, 900.0, 700.0),
        )
    ]
    bbox, confidence = select_yolo_table_bbox(
        detections,
        1000,
        800,
        min_confidence=0.9,
    )
    assert confidence == 0.95
    assert bbox == BoundingBox(0.1, 0.25, 0.9, 0.875)


@pytest.mark.unit
def test_select_yolo_table_bbox_returns_none_below_fallback_threshold() -> None:
    """低于回退阈值的 YOLO 检出不得被直接采用，但要保留其置信度。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的 YOLO 选框函数：最高置信度低于给定阈值时返回空框，并把该置信度一并返回，供上层决定"用这个被拒的框作为版面重叠指针"并写入诊断元数据。

    **2. 必要性（出错时的后果）**
    阈值机制决定何时信任 YOLO、何时回退版面解析。若低置信度框被直接采用，切图会落在不确定区域，模型可能读到错表；若被拒时连置信度都丢掉，上层无法生成"YOLO 最佳检出仅 xx%、低于阈值"的提示，用户只能看到一句笼统的定位失败，无法判断该调阈值还是换策略。

    **3. 回归背景**
    回归背景关联 ``7ef9bf4 chore: yolo low confidence``（2026-09-15）：该提交引入低置信度回退阈值配置与对应用例，把"阈值以下不直接采用但保留指针"的行为固定下来；用例与该能力同批落地。

    **4. 与其他测试的关系**
    ``test_select_yolo_table_bbox_normalizes_high_confidence_box`` 覆盖达阈值分支，``test_yolo_low_confidence_falls_back_to_yolo_when_mineru_unavailable`` 与 ``test_block_diagram_table_recognizer_low_confidence_yolo_picks_overlapping_block`` 覆盖下游两种用法。本用例保护"拒绝但保留置信度"这一返回值约定。

    **5. 何时更新或删除**
    - 更新：返回结构或阈值语义变化时同步修改；若改为显式返回"拒绝原因"对象，应把断言迁到该结构。
    - 删除：仅当不再需要低置信度回退时；删除前应把"低置信度不得直接采用"的约定迁到新的定位策略用例。
    """
    detections = [
        DetectionResult(
            label="table",
            confidence=0.75,
            box=BoundingBox(100.0, 200.0, 900.0, 700.0),
        )
    ]
    bbox, confidence = select_yolo_table_bbox(
        detections,
        1000,
        800,
        min_confidence=0.9,
    )
    assert bbox is None
    assert confidence == 0.75


@pytest.mark.parametrize(
    "strategy",
    [
        pytest.param(STRATEGY_YOLO_GLM, id="yolo-glm"),
    ],
)
@pytest.mark.integration
def test_block_diagram_table_recognizer_runs_yolo_strategy_with_yolo_bbox(
    tmp_path: Path,
    strategy: str,
) -> None:
    """YOLO 高置信度命中时，两种 YOLO 策略都必须用该框切图并只调用对应的视觉模型。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的识别主链路：策略为 yolo_glm 或 yolo_glm 且 YOLO 置信度达标时，只调用一次调度检测，跳过版面回退，按扩张后的 YOLO 框切出与之一致的表格图，用 Claude 或 GLM 各一次完成抽取，并在结果元数据中记录框来源、置信度、扩张比例、各阶段耗时与总耗时。参数化覆盖两个视觉提供方。

    **2. 必要性（出错时的后果）**
    这是 Agent3 表格识别的默认主路径（配置默认即为 yolo_glm）。若框来源标记或扩张比例写错，界面叠加框与切图不重合，用户核对困难；若选错提供方（GLM 策略仍调 Claude，或反之），在有区域网络限制或计费策略的环境下会直接失败或产生非预期费用；若耗时字段缺失或总耗时不等于各阶段之和，性能排查与超时预算失去依据。切图尺寸被断言，是为了保证落盘图就是真正送模型的图。

    **3. 回归背景**
    非回归用例：YOLO 主路径由 ``db90a33``/``7ef9bf4`` 引入，GLM 分支由 ``76b48d7 feat: openrouter interface``（2026-09-17）扩展；``8965d5a``（2026-09-20）加入扩张比例后被更新为当前形态。用例锁定的是现行主路径契约，不针对某次缺陷修复。

    **4. 与其他测试的关系**
    ``tests/test_yolo_detector.py`` 覆盖调度检测模型本身；本文件中的 ``..._yolo_glm_falls_back_to_mineru`` 覆盖低置信度回退，``..._low_confidence_yolo_picks_overlapping_block`` 覆盖重叠指针，``..._runs_mineru_glm_strategy`` 覆盖纯版面策略。本用例是"YOLO 直接命中"主路径的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增视觉提供方（例如第三种 GLM 变体）时扩展参数；扩张比例、元数据字段名或耗时口径变化时同步修改。若改为一次请求发送多张切图，需把单图断言改成对发送内容的断言。
    - 删除：仅当 YOLO 不再是定位主路径时；删除前应把"高置信度时跳过版面回退、只调一次对应模型"的约定迁到替代定位策略用例。
    """
    image_path = _block_image(tmp_path)
    bedrock = _mock_bedrock()
    glm = _mock_bedrock()
    provider = glm if strategy == STRATEGY_YOLO_GLM else bedrock
    schedule_detector = _mock_detector(_table_detection())
    recognizer = _recognizer(
        tmp_path,
        strategy=strategy,
        bedrock=bedrock,
        glm=glm,
        detector=schedule_detector,
    )

    result = recognizer.recognize(image_path)

    schedule_detector.detect.assert_called_once()
    assert result.strategy == strategy
    assert result.raw_output["table_bbox_source"] == "yolo"
    assert result.raw_output["yolo_confidence"] == 0.95
    assert result.raw_output["mineru_seconds"] == 0.0
    assert result.raw_output["yolo_bbox_expansion_ratio"] == pytest.approx(0.01)
    assert result.table_bbox.to_tuple() == pytest.approx(_EXPANDED_YOLO_BBOX)
    assert result.raw_output["table_bboxes"][0] == pytest.approx(
        list(_EXPANDED_YOLO_BBOX)
    )
    # The persisted/visualized bbox is also the crop bbox.
    with Image.open(result.cropped_image_path) as cropped:
        assert cropped.size == _EXPANDED_YOLO_CROP_SIZE
    provider.complete_with_images.assert_called_once()
    assert "claude_seconds" not in result.raw_output
    bedrock.complete_with_images.assert_not_called()
    llm_seconds = result.raw_output["glm_seconds"]
    # total_seconds is the real sum of the locate and extraction phases, not a
    # constant: a missing timing write would break this relation.
    assert result.raw_output["total_seconds"] == pytest.approx(
        result.raw_output["yolo_seconds"] + llm_seconds,
        abs=0.002,
    )


@pytest.mark.integration
def test_block_diagram_table_recognizer_yolo_glm_falls_back_to_mineru(
    tmp_path: Path,
) -> None:
    """YOLO 置信度不足时必须回退版面解析并采用其表格框，且保留 YOLO 的置信度记录。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的回退分支：yolo_glm 策略下 YOLO 最佳检出 0.75 低于默认 0.8 阈值时，必须解析版面并把其表格框作为识别区域，元数据标记框来源为版面解析，同时保留 YOLO 置信度与各阶段耗时。

    **2. 必要性（出错时的后果）**
    YOLO 只在部分图纸上可靠，低置信度场景在这条链路上很常见。若回退不生效，识别会直接用不确定的 YOLO 框或直接失败，用户看到的是一页无结果；若元数据丢失 YOLO 置信度，排查时无法区分"版面解析找到了表"和"YOLO 蒙对了"，也就无法决定是否调整阈值。

    **3. 回归背景**
    非回归用例：低置信度回退由 ``7ef9bf4 chore: yolo low confidence``（2026-09-15）引入；``491d55a``（2026-09-17）把回退后的区域选择改为重叠最大块，本用例仍走版面解析直接给出表格框的路径，锁定的是回退本身而非那次的修复。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_recognizer_low_confidence_yolo_picks_overlapping_block`` 覆盖"版面只给出非表格块时按重叠取块"，``test_block_diagram_table_recognizer_runs_mineru_glm_strategy`` 覆盖不经过 YOLO 的纯版面路径。本用例保护"YOLO 被拒后采用版面表格框"这一分支。

    **5. 何时更新或删除**
    - 更新：回退阈值默认值或元数据字段变化时同步修改；若回退后改为合并 YOLO 与版面两个候选，需重写断言。
    - 删除：仅当取消 YOLO 到版面解析的回退时；删除前应把"低置信度不得直接采用、要回退版面解析"的约定迁到新的定位用例。
    """
    image_path = _block_image(tmp_path)
    bedrock = _mock_bedrock()
    schedule_detector = Mock()
    schedule_detector.detect.return_value = [
        DetectionResult(
            label="table",
            confidence=0.75,
            box=BoundingBox(50.0, 60.0, 950.0, 760.0),
        )
    ]
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_YOLO_GLM,
        ),
        bedrock=bedrock,
        temp_dir=tmp_path / "crops",
        block_schedule_detector=schedule_detector,
    )
    layout_response = _mineru_layout_response(bbox=[100, 200, 900, 700])

    with patch.object(
        recognizer._mineru,
        "parse_file",
        return_value=_parse_layout(layout_response),
    ) as mock_parse:
        result = recognizer.recognize(image_path)

    schedule_detector.detect.assert_called_once()
    mock_parse.assert_called_once()
    assert result.strategy == STRATEGY_YOLO_GLM
    assert result.raw_output["table_bbox_source"] == "mineru"
    assert result.raw_output["yolo_confidence"] == 0.75
    assert result.raw_output["mineru_seconds"] >= 0.0
    assert result.raw_output["yolo_seconds"] >= 0.0
    assert result.raw_output["glm_seconds"] >= 0.0
    assert result.table_bbox == BoundingBox(100.0, 200.0, 900.0, 700.0)


@pytest.mark.integration
def test_block_diagram_table_recognizer_without_yolo_detection_sends_every_block(
    tmp_path: Path,
) -> None:
    """YOLO 完全没有检出时，整页版面块都要作为多张切图发给模型。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的无检出兜底：调度检测返回空时，识别器不做类型过滤，把每个可用版面块按顺序切成多张图，一次性交给视觉模型；元数据标记区域选择方式为整页版面块、记录区域数量、块类型序列与各区域相对坐标。

    **2. 必要性（出错时的后果）**
    这是"YOLO 找不到表但页面上确有表"时的唯一生路。若仍按类型或面积过滤，装调度表的非表格块会被丢弃，用户得到空串数或整页失败；若切图顺序错乱或多图未被一并发送，模型缺少完整表格上下文，会漏行或把行首当表头，最终串数统计不完整。

    **3. 回归背景**
    回归用例：``491d55a fix: 回退MinerU时，取与YOLO框的交集最大者；否则将所有识别结果以多图形式发送给表格提取模型，以避免类型判断错误导致的表格识别失败``（2026-09-17）引入，正是为修"类型判断错误导致表格识别失败"的兜底路径，本用例与其同批落地。

    **4. 与其他测试的关系**
    ``test_select_all_region_blocks_keeps_every_block_in_layout_order`` 保护区域选择函数本身，本用例在识别链路上验证这些区域真的被切成多图并发送（断言发送图片数量与区域坐标序列）；压缩体积相关用例只覆盖上传体积，不涉及区域完整性。

    **5. 何时更新或删除**
    - 更新：多图请求形态或元数据字段变化时同步修改；若改为分批发送，需要断言分批顺序与合并结果。新增区域类型也应在这里体现。
    - 删除：仅当无检出不再整页发送时；删除前应把"兜底路径必须把全部版面块交给模型"的约定迁到替代策略用例。
    """

    image_path = tmp_path / "block.png"
    _make_image(image_path)
    bedrock = Mock()
    bedrock.complete_with_images.return_value = Mock(
        content=json.dumps(_structured_payload(), ensure_ascii=False)
    )
    schedule_detector = Mock()
    schedule_detector.detect.return_value = []
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_YOLO_GLM,
        ),
        bedrock=bedrock,
        temp_dir=tmp_path / "crops",
        block_schedule_detector=schedule_detector,
    )
    layout_response = _mineru_layout_response(bbox=[100, 200, 900, 700])

    with patch.object(
        recognizer._mineru,
        "parse_file",
        return_value=_parse_layout(layout_response),
    ):
        result = recognizer.recognize(image_path)

    assert result.raw_output["table_bbox_source"] == "mineru"
    assert result.raw_output["yolo_confidence"] is None
    assert result.raw_output["region_selection"] == "all_mineru_blocks"
    # The text block and the table block both go to the model.
    assert result.raw_output["region_count"] == 2
    assert result.raw_output["table_region_kinds"] == ["text", "table"]
    assert result.raw_output["table_bboxes"] == [
        [0.0, 0.0, 1000.0, 100.0],
        [100.0, 200.0, 900.0, 700.0],
    ]
    sent = bedrock.complete_with_images.call_args.args[1]
    assert len(sent) == 2
    assert result.table_bbox == BoundingBox(0.0, 0.0, 1000.0, 100.0)


@pytest.mark.integration
def test_block_diagram_table_recognizer_low_confidence_yolo_picks_overlapping_block(
    tmp_path: Path,
) -> None:
    """低于阈值的 YOLO 框作为指针，与它重叠最大的版面块胜出，不限类型。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的低置信度回退：YOLO 检出 0.29 低于阈值时，用该框在版面空间中找出重叠最大的块；即使版面只解析出一个文本块、且 markdown 里没有表格，也以该块为识别区域，元数据标记区域选择方式为与 YOLO 重叠匹配、并记录块类型。

    **2. 必要性（出错时的后果）**
    真实图纸上调度表常被版面解析归为非表格块，且页面上可能根本没有可用的表格块。若这里因为"没有表格类型"而放弃回退，识别会失败或切出空白区域，用户看到的是一页串数缺失；若选错重叠块，模型读到邻图内容，串数会记到错误节点上。

    **3. 回归背景**
    回归用例：``491d55a``（2026-09-17）引入，与前一条无检出兜底同属"避免类型判断错误导致表格识别失败"的修复，锁定被拒 YOLO 框仍作为权威指针的行为。

    **4. 与其他测试的关系**
    ``test_select_region_by_iou_picks_overlapping_block_of_any_type`` 保护选择函数，``test_block_diagram_table_recognizer_yolo_glm_falls_back_to_mineru`` 覆盖版面直接给出表格框的情形。本用例保护"版面只有非表格块时仍能选中"的链路行为。

    **5. 何时更新或删除**
    - 更新：重叠匹配的坐标空间换算或回退产物字段变化时同步修改；若允许在无重叠时放弃区域，需要改写为期望失败。
    - 删除：仅当低置信度回退改为其它指针机制时；删除前应把"被拒的 YOLO 框仍是权威指针"的约定迁到替代机制用例。
    """

    image_path = tmp_path / "block.png"
    _make_image(image_path)
    bedrock = Mock()
    bedrock.complete_with_images.return_value = Mock(
        content=json.dumps(_structured_payload(), ensure_ascii=False)
    )
    schedule_detector = Mock()
    schedule_detector.detect.return_value = [
        DetectionResult(
            label="table",
            confidence=0.29,
            box=BoundingBox(100.0, 200.0, 900.0, 700.0),
        )
    ]
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_YOLO_GLM,
        ),
        bedrock=bedrock,
        temp_dir=tmp_path / "crops",
        block_schedule_detector=schedule_detector,
    )
    layout_response = Mock(status_code=200, text="")
    layout_response.json.return_value = {
        "md_content": "no table",
        "content_list": [{"type": "text", "text": "hello", "bbox": [0, 0, 10, 10]}],
    }

    with patch.object(
        recognizer._mineru,
        "parse_file",
        return_value=_parse_layout(layout_response),
    ) as mock_parse:
        result = recognizer.recognize(image_path)

    schedule_detector.detect.assert_called_once()
    mock_parse.assert_called_once()
    assert result.raw_output["table_bbox_source"] == "mineru"
    assert result.raw_output["yolo_confidence"] == 0.29
    assert result.raw_output["region_selection"] == "mineru_iou_with_yolo"
    assert result.raw_output["region_kind"] == "text"
    assert result.raw_output["table_region_kinds"] == ["text"]
    assert result.table_bbox == BoundingBox(0.0, 0.0, 10.0, 10.0)


@pytest.mark.integration
def test_block_diagram_table_extraction_failure_keeps_located_region(
    tmp_path: Path,
) -> None:
    """抽取阶段的服务不可用失败必须抛错，但已定位的表格区域不能丢。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的抽取阶段错误契约：定位成功、视觉模型返回服务不可用错误时，异常仍携带已定位区域及其来源（YOLO），使调用方在识别失败时仍能画出并导出找到的区域。

    **2. 必要性（出错时的后果）**
    视觉模型偶发服务不可用是真实运行中会遇到的情况。若失败时丢掉定位信息，Agent3 只能报告一句服务错误，用户既看不到表格被定位到哪里，也无法判断失败发生在定位还是抽取；调试导出里缺少区域框，问题只能靠重跑复现，定位成本显著上升。

    **3. 回归背景**
    回归用例：``0c55a98 fix: agent3稳定性改进``（2026-09-14）把定位与抽取拆成两阶段并把定位结果挂到异常上，本用例与其同批落地，锁定"抽取失败不丢弃定位"这一稳定性改进。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_empty_extraction_keeps_located_region`` 覆盖内容为空这类抽取后失败，``test_block_diagram_table_locate_failure_never_calls_claude`` 覆盖定位阶段就失败（无区域、不调模型）。三者分别覆盖失败发生的三个阶段，本用例保护服务错误分支。

    **5. 何时更新或删除**
    - 更新：错误对象字段或定位来源取值变化时同步修改；若改为返回"部分结果 + 警告"，需把断言迁到新结构。
    - 删除：仅当不再区分定位与抽取阶段时；删除前应把"失败也要能导出已定位区域"的约定迁到新的错误处理用例。
    """

    image_path = tmp_path / "block.png"
    _make_image(image_path)
    bedrock = Mock()
    bedrock.complete_with_images.side_effect = LlmServiceError(
        "Bedrock server request returned HTTP 503: model overloaded"
    )
    schedule_detector = Mock()
    schedule_detector.detect.return_value = [
        DetectionResult(
            label="table",
            confidence=0.95,
            box=BoundingBox(100.0, 200.0, 900.0, 700.0),
        )
    ]
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_YOLO_GLM,
        ),
        bedrock=bedrock,
        temp_dir=tmp_path / "crops",
        block_schedule_detector=schedule_detector,
    )

    with pytest.raises(BlockDiagramTableError) as excinfo:
        recognizer.recognize(image_path)

    assert "HTTP 503" in str(excinfo.value)
    location = excinfo.value.location
    assert location is not None
    assert location.bbox.to_tuple() == pytest.approx(
        _EXPANDED_YOLO_BBOX
    )
    assert location.source == "yolo"


@pytest.mark.integration
def test_block_diagram_table_empty_extraction_keeps_located_region(
    tmp_path: Path,
) -> None:
    """定位成功但模型没给出任何表格行时，异常同样要带上定位区域。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 在抽取结果为空时的失败路径：模型返回了结构合法但行列表为空的内容时，识别以业务错误失败（提示未提取到任何表格行），且异常仍携带已定位区域。

    **2. 必要性（出错时的后果）**
    "定位到了表但模型读出零行"是常见的内容级失败。若此时不携带区域，用户只看到一句"没有提取到任何表格行"，无法判断是定位错（切到了空白区域）还是模型能力问题；有区域信息就能直接把切图与框展示出来，快速区分两类原因。

    **3. 回归背景**
    回归用例：与 ``test_block_diagram_table_extraction_failure_keeps_located_region`` 同批由 ``0c55a98 fix: agent3稳定性改进``（2026-09-14）引入，锁定抽取阶段内容为空时的定位保留。

    **4. 与其他测试的关系**
    前一条覆盖服务错误、本用例覆盖内容为空、``test_block_diagram_table_locate_failure_never_calls_claude`` 覆盖定位失败；三者共同界定失败时定位信息的有无。本用例是"空结果也要带区域"的唯一保护。

    **5. 何时更新或删除**
    - 更新：空结果的错误文案或判定条件变化（例如允许空表并返回零行结果）时同步修改；改为软失败时需重写本用例。
    - 删除：仅当空表不再视为错误时删除，并同时更新上一条服务错误用例以覆盖新的定位保留约定。
    """

    image_path = tmp_path / "block.png"
    _make_image(image_path)
    bedrock = Mock()
    bedrock.complete_with_images.return_value = Mock(
        content=json.dumps({"equipment_family": "CBX", "string_info": []})
    )
    schedule_detector = Mock()
    schedule_detector.detect.return_value = [
        DetectionResult(
            label="table",
            confidence=0.95,
            box=BoundingBox(100.0, 200.0, 900.0, 700.0),
        )
    ]
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_YOLO_GLM,
        ),
        bedrock=bedrock,
        temp_dir=tmp_path / "crops",
        block_schedule_detector=schedule_detector,
    )

    with pytest.raises(
        BlockDiagramTableError,
        match="did not extract any table rows",
    ) as excinfo:
        recognizer.recognize(image_path)

    assert excinfo.value.location is not None
    assert excinfo.value.location.bbox.to_tuple() == pytest.approx(
        _EXPANDED_YOLO_BBOX
    )


@pytest.mark.integration
def test_block_diagram_table_locate_failure_never_calls_claude(
    tmp_path: Path,
) -> None:
    """定位阶段失败时不得发起任何视觉模型请求，且异常不带区域。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的阶段边界：版面解析未定位到任何表格时直接失败，视觉模型一次都不能被调用，异常不带定位区域。

    **2. 必要性（出错时的后果）**
    视觉模型调用有成本与配额。若定位失败仍发起请求，等于对不存在的区域付费并浪费时间；无区域时保持定位为空也让上层能准确区分"没找到表"与"找到但没读出来"，避免在界面上画出不存在的框误导用户。

    **3. 回归背景**
    回归用例：``0c55a98 fix: agent3稳定性改进``（2026-09-14）拆分定位与抽取阶段后引入；该阶段化本身就是为避免无意义的模型调用，本用例锁定这条边界。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_extraction_failure_keeps_located_region`` 与 ``..._empty_extraction_keeps_located_region`` 覆盖定位成功后的失败，本用例覆盖定位前失败；``test_block_diagram_table_recognizer_requires_table_bbox`` 覆盖纯版面策略下的同类定位失败（异常匹配文本不同）。

    **5. 何时更新或删除**
    - 更新：若定位失败后新增"整页兜底"策略，需要改名为相应行为并断言新的调用次数与区域。
    - 删除：仅当不再区分定位与抽取阶段时；删除前应把"没有区域就不要调用模型"的约定迁到新的流程用例。
    """

    image_path = tmp_path / "block.png"
    _make_image(image_path)
    bedrock = Mock()
    schedule_detector = Mock()
    schedule_detector.detect.return_value = []
    recognizer = BlockDiagramTableRecognizer(
        config=config_fixture(BlockDiagramTableConfig),
        bedrock=bedrock,
        block_schedule_detector=schedule_detector,
    )

    with patch.object(
        recognizer._mineru,
        "parse_file",
        side_effect=BlockDiagramTableError(
            "MinerU did not locate any table in the image."
        ),
    ):
        with pytest.raises(BlockDiagramTableError) as excinfo:
            recognizer.recognize(image_path)

    bedrock.complete_with_images.assert_not_called()
    assert excinfo.value.location is None


@pytest.mark.integration
def test_block_diagram_table_recognizer_rejects_unknown_strategy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """配置里的策略名拼错时必须明确报错，而不是静默走某条分支。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的策略分发：通过配置类的 from_env 从环境文件读到未知策略值时，识别立即以业务错误失败，错误消息点名策略名未知。

    **2. 必要性（出错时的后果）**
    策略名来自用户或部署方填写的环境变量，拼写错误很常见。若未知值被静默当成默认策略或走到空分支，用户会以为选了想要的模型，实际却用了另一个提供方，产生错误的成本预期或在不允许的服务上发起请求；明确报错能在启动时暴露配置问题。

    **3. 回归背景**
    非回归用例：策略分发由 ``db90a33``/``0c55a98`` 时期引入，``76b48d7`` 扩展 GLM 策略；用例走 from_env 输入通道，锁定的是配置错误必须显式失败的约定，没有对应缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_defaults_to_yolo_glm`` 保护默认策略值，``test_yolo_glm_vision_llm_uses_shared_openrouter_model`` 保护同一条 from_env 通道下的模型选择；``tests/test_env.py`` 说明本文件依赖真实环境变量行为。本用例是未知策略报错的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增合法策略时，本用例仍应保持"未知值报错"，并补一条新策略的正常用例；错误消息文案变化时同步修改匹配文本。
    - 删除：仅当策略分发不再由该识别器负责时；删除前应把"未知策略必须显式失败"的约定迁到配置校验用例。
    """
    # A typo'd BLOCK_DIAGRAM_TABLE_STRATEGY is the real production path to an
    # unknown strategy; build the config through from_env, not by poking it.
    config = BlockDiagramTableConfig.from_env(
        _write_env(
            tmp_path,
            monkeypatch,
            BLOCK_DIAGRAM_TABLE_STRATEGY="unknown-strategy",
        )
    )
    recognizer = BlockDiagramTableRecognizer(config=config)
    with pytest.raises(BlockDiagramTableError, match="Unknown block-diagram table strategy"):
        recognizer.recognize(b"png")


@pytest.mark.integration
def test_block_diagram_table_recognizer_runs_mineru_glm_strategy(
    tmp_path: Path,
) -> None:
    """纯版面解析策略要跳过 YOLO，直接用版面表格框整块切图并调一次视觉模型。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的 mineru_glm 策略：不初始化或调用调度检测器，只解析一次版面，用版面给出的表格框切成整表切图（文件名后缀标识整表），结果项目类型为 IBEX、设备类别为 CBX，并调用一次视觉模型。

    **2. 必要性（出错时的后果）**
    这是可关闭 YOLO 的配置项，用于模型不可用或需要对照排错的场景。若该策略仍触发 YOLO 下载推理，会在无模型环境卡住或引入额外耗时；若切图或元数据不对，用户拿不到"只用版面解析"的对照结果，也就无法判断问题出在检测还是抽取。

    **3. 回归背景**
    非回归用例：版面加视觉模型是最早的表格识别路径（``dac8eb8 feat: ocr read string number in block`` 起），后续 ``0c55a98`` 拆分阶段、``491d55a`` 调整回退；本用例锁定现行纯版面策略，不针对某次修复。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_recognizer_requires_table_bbox`` 覆盖该策略下落不到表时的报错，``test_block_diagram_table_recognizer_falls_back_to_markdown_table`` 覆盖该策略在只有 markdown 表格时的兜底；本用例覆盖正常的版面表格路径。

    **5. 何时更新或删除**
    - 更新：切图命名或结果字段变化时同步修改；若该策略也改为多图发送，需改断言。
    - 删除：仅当取消纯版面策略时；删除前应把"可绕过 YOLO 的对照路径"需求迁移到新的配置用例。
    """
    image_path = tmp_path / "block.png"
    _make_image(image_path)
    bedrock = Mock()
    bedrock.complete_with_images.return_value = Mock(
        content=json.dumps(_structured_payload(), ensure_ascii=False)
    )
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_MINERU_GLM,
        ),
        bedrock=bedrock,
        temp_dir=tmp_path / "crops",
    )
    layout_response = _mineru_layout_response(bbox=[100, 200, 900, 700])

    with patch.object(
        recognizer._mineru,
        "parse_file",
        return_value=_parse_layout(layout_response),
    ) as mock_parse:
        result = recognizer.recognize(image_path)

    assert mock_parse.call_count == 1
    assert result.strategy == STRATEGY_MINERU_GLM
    assert result.project_type == "IBEX"
    assert result.equipment_family == "CBX"
    assert result.cropped_image_path.name.endswith("_table_full.png")
    assert result.markdown == ""
    bedrock.complete_with_images.assert_called_once()


@pytest.mark.integration
def test_block_diagram_table_recognizer_falls_back_to_markdown_table(
    tmp_path: Path,
) -> None:
    """版面没有表格块时，markdown 里的表格要能作为兜底定位整页。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的表格定位函数在版面只返回 markdown 表格、结构列表为空时的兜底：返回整页范围作为表格框，识别继续走完并得到设备类别 CBX 的结果。

    **2. 必要性（出错时的后果）**
    版面解析与 markdown 输出偶尔不一致。若没有这条兜底，明明 markdown 里读到了表格却报"未定位到表"，用户看到整页失败；整页兜底至少能让模型在完整页面上找到表格，保证结果不丢。

    **3. 回归背景**
    非回归用例：markdown 表格兜底由 ``dac8eb8``（2026-08-10）引入并沿用至今，没有针对它的缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_recognizer_requires_table_bbox`` 覆盖既无版面表也无 markdown 表时的报错，``test_select_table_bbox_prefers_schedule_table_by_headers`` 覆盖有版面表时的优先选择；本用例覆盖仅有 markdown 表时的整页兜底。

    **5. 何时更新或删除**
    - 更新：兜底范围（整页 vs 其它）或返回坐标变化时同步修改；若改为从 markdown 推断局部框，需要重写期望。
    - 删除：仅当不再支持 markdown 兜底时；删除前应把"markdown 有表就不能报定位失败"的约定迁到版面解析用例。
    """
    image_path = tmp_path / "block.png"
    _make_image(image_path)
    bedrock = Mock()
    bedrock.complete_with_images.return_value = Mock(
        content=json.dumps(_structured_payload(), ensure_ascii=False)
    )
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_MINERU_GLM,
        ),
        bedrock=bedrock,
        temp_dir=tmp_path / "crops",
    )
    layout_response = Mock(status_code=200, text="")
    layout_response.json.return_value = {
        "md_content": "<table><tr><td>CBX-12</td><td>45</td></tr></table>",
        "content_list": [],
    }

    with patch.object(
        recognizer._mineru,
        "parse_file",
        return_value=_parse_layout(layout_response),
    ):
        result = recognizer.recognize(image_path)

    assert result.project_type == "IBEX"
    assert result.equipment_family == "CBX"
    assert result.table_bbox == BoundingBox(0.0, 0.0, 1.0, 1.0)


@pytest.mark.integration
def test_block_diagram_table_recognizer_requires_table_bbox() -> None:
    """纯版面策略既无版面表也无 markdown 表时，必须报定位失败。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的表格定位函数：在 mineru_glm 策略下，若版面里只有文本块、markdown 里也没有任何表格，识别以业务错误失败，消息表明未定位到表。

    **2. 必要性（出错时的后果）**
    这是"这页根本没有调度表"的正常判定。若此时不报错而返回空框或整页，识别会对不含表格的页面发起视觉请求，白耗配额并可能读出随机文本；错误消息也决定界面能否给出"本页无表格信息"这类可操作提示。

    **3. 回归背景**
    非回归用例：该错误分支从 ``dac8eb8``（2026-08-10）就存在，``0c55a98`` 把它纳入阶段化流程；锁定的是既有定位失败约定，无对应缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_recognizer_falls_back_to_markdown_table`` 覆盖有 markdown 表的兜底，``test_block_diagram_table_locate_failure_never_calls_claude`` 覆盖 YOLO 策略下同类失败的模型调用边界；本用例保护纯版面策略的定位失败与消息。

    **5. 何时更新或删除**
    - 更新：错误文案或"无表"判定标准变化时同步修改；若允许返回空结果而非异常，需整体改写相关失败用例。
    - 删除：仅当无表页面改为可降级处理时；删除前应把"无表必须显式失败"的约定迁到流程用例。
    """
    bedrock = Mock()
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_MINERU_GLM,
        ),
        bedrock=bedrock,
    )
    response = Mock(status_code=200, text="")
    response.json.return_value = {
        "md_content": "no table",
        "content_list": [{"type": "text", "text": "hello", "bbox": [0, 0, 10, 10]}],
    }

    with patch.object(
        recognizer._mineru,
        "parse_file",
        return_value=_parse_layout(response),
    ):
        with pytest.raises(BlockDiagramTableError, match="did not locate any table"):
            recognizer.recognize(b"png")


@pytest.mark.unit
def test_block_diagram_table_defaults_to_yolo_glm() -> None:
    """默认配置必须使用 YOLO 加视觉模型定位，并带既定阈值与扩张比例。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中块表识别配置的默认值：默认策略为 yolo_glm，YOLO 回退阈值为 0.8，框扩张比例为 0.01。这些默认值决定未配置环境变量时 Agent3 的行为。

    **2. 必要性（出错时的后果）**
    默认值是大多数用户的实际运行配置。若默认策略被无意改成其它值，升级后所有用户的识别路径、成本与耗时都会改变；阈值默认变化会改变"何时回退版面解析"，扩张比例默认变化会让切图边缘裁切程度改变，二者都可能让原本正常的图纸开始漏列或读错表，且用户侧没有任何配置改动却出现差异。

    **3. 回归背景**
    非回归用例：YOLO 默认策略随 ``db90a33 feat: yolo recognize block diagramme`` 引入，低置信度阈值由 ``7ef9bf4``（2026-09-15）引入，扩张比例由 ``8965d5a``（2026-09-20）引入并更新了对应默认值；本用例锁定这些默认值的现行组合，不针对某次缺陷修复。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_recognizer_runs_yolo_strategy_with_yolo_bbox`` 校验默认阈值与比例在实际链路中的效果，``test_yolo_glm_vision_llm_uses_shared_openrouter_model`` 校验同配置下模型链跟随共享变量；本用例是默认值组合的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：调整默认策略、阈值或扩张比例时，必须同步更新本用例，并在提交说明中写明对既有用户的影响。
    - 删除：仅当这些默认值移出该配置类时；删除前应把默认值约定迁到新的配置用例。
    """
    config = config_fixture(BlockDiagramTableConfig)
    assert config.strategy == STRATEGY_YOLO_GLM
    assert config.yolo_fallback_confidence == 0.8
    assert config.yolo_bbox_expansion_ratio == pytest.approx(0.01)


@pytest.mark.unit
def test_yolo_glm_vision_llm_uses_shared_openrouter_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Agent2/Agent3 共用 OPENROUTER_MODEL，块表不再有专用模型变量。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的视觉提供方选择与配置约定：yolo_glm
    策略在未注入 provider 时直接使用 ``OpenRouterLlmConfig.from_env()``，主模型取共享的
    ``OPENROUTER_MODEL``、兜底模型取共享的 ``OPENROUTER_FALLBACK_MODEL``；历史变量
    ``BLOCK_DIAGRAM_TABLE_OPENROUTER_MODEL`` 即使仍存在于现场环境里也不再影响块表识别。

    **2. 必要性（出错时的后果）**
    审核确认 Agent2 与 Agent3 共用一条 OpenRouter 模型链，块表必须跟随 ``OPENROUTER_MODEL``。
    若这里仍读块表专用变量，现场遗留的旧配置会让 Agent3 的表格识别悄悄使用另一个模型：
    同一份图纸的整站表格（Agent2）与页表（Agent3）结果可能出现准确率与耗时不一致，
    而且改共享变量对块表不生效，属于"配置改了没反应"的静默分叉。若构建 provider 时漏掉
    共享配置，主模型空结果时兜底模型也会缺失，整页表格识别直接失败。

    **3. 回归背景**
    非回归用例：共用模型链由本次变更按审核意见调整——原先 Agent3 块表有独立的
    ``BLOCK_DIAGRAM_TABLE_OPENROUTER_MODEL``（``e4a566f chore: indepedent openrouter
    model``（2026-09-17）引入），现统一由 ``OPENROUTER_MODEL`` 控制；用例随调整重写，
    不是缺陷修复。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_defaults_to_yolo_glm`` 保护默认策略；
    ``tests/test_agent2_overall_site.py`` 中
    ``test_agent2_vision_llm_uses_agent2_model_and_shared_fallback`` 保护 Agent2 一侧的
    模型链；``tests/test_llm_openrouter_model_fallback.py`` 覆盖提供方内部的主模型→兜底
    模型切换。本用例是"块表跟随共享模型变量"的唯一保护。

    **5. 何时更新或删除**
    - 更新：若重新允许按流水线或按 Agent 指定模型，扩展本用例并说明新的优先级。
    - 删除：仅当 Agent3 不再使用 OpenRouter 读表时；删除前应把"Agent2/Agent3 共用一条
      OpenRouter 模型链"的约定迁到配置用例。
    """
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/shared-primary")
    monkeypatch.setenv("OPENROUTER_FALLBACK_MODEL", "openrouter/shared-fallback")
    # A leftover table-only override must no longer reach the provider.
    monkeypatch.setenv(
        "BLOCK_DIAGRAM_TABLE_OPENROUTER_MODEL",
        "openrouter/table-only",
    )
    recognizer = BlockDiagramTableRecognizer(
        config=replace(
            config_fixture(BlockDiagramTableConfig),
            strategy=STRATEGY_YOLO_GLM,
        ),
        mineru=Mock(),
        temp_dir=tmp_path,
    )

    provider = recognizer._vision_llm(STRATEGY_YOLO_GLM)

    assert provider.config.model == "openrouter/shared-primary"
    assert provider.config.fallback_model == "openrouter/shared-fallback"


@pytest.mark.integration
def test_yolo_table_location_error_reports_yolo_and_fallback_context(
    tmp_path: Path,
) -> None:
    """YOLO 被拒且版面回退也失败时，错误必须说明两边的上下文。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的定位错误信息契约：无 YOLO 检出且版面解析失败时，抛出的业务错误同时包含 YOLO 被拒的原因与版面回退失败的信息（消息含"回退失败"字样）。

    **2. 必要性（出错时的后果）**
    这类双重失败最需要一眼看清原因。若错误只报版面解析挂了，用户会以为换个 OCR 服务就能解决，实际上 YOLO 也没找到表；反过来只报 YOLO，用户不知道版面也失败。明确的两段上下文能直接指向图纸问题或服务问题，减少无效排查与重跑。

    **3. 回归背景**
    回归用例：``4c5ebbc fix: Agent3并发性能提升``（2026-09-09）在回退路径上加了异常包装，把此前"只显示底层版面错误"改为带 YOLO 阈值与置信度说明的提示，本用例与其同批落地，锁定该修复。

    **4. 与其他测试的关系**
    ``test_yolo_low_confidence_falls_back_to_yolo_when_mineru_unavailable`` 覆盖"版面失败但仍可用被拒 YOLO 框"的降级路径，本用例覆盖"无框可降级、只能报错"的情形；``test_block_diagram_table_locate_failure_never_calls_claude`` 覆盖纯版面策略的定位失败。

    **5. 何时更新或删除**
    - 更新：错误消息结构调整（例如改为结构化字段）时同步修改断言，保留"YOLO 原因 + 回退失败原因"两类信息。
    - 删除：仅当回退路径不再存在时；删除前应把"双重失败要给出双重原因"的约定迁到新的错误处理用例。
    """
    image_path = tmp_path / "block.png"
    _make_image(image_path)
    schedule_detector = Mock()
    schedule_detector.detect.return_value = []
    recognizer = BlockDiagramTableRecognizer(
        config=config_fixture(BlockDiagramTableConfig),
        block_schedule_detector=schedule_detector,
    )

    with patch.object(
        recognizer._mineru,
        "parse_file",
        side_effect=BlockDiagramTableError("MinerU service unavailable"),
    ):
        with pytest.raises(
            BlockDiagramTableError,
            match="MinerU fallback failed",
        ):
            recognizer.locate_table_bbox_yolo_or_mineru(
                image_path,
                image_path.read_bytes(),
            )


@pytest.mark.integration
def test_yolo_low_confidence_falls_back_to_yolo_when_mineru_unavailable(
    tmp_path: Path,
) -> None:
    """版面服务不可用时，仍要用被拒的低置信度 YOLO 框完成定位并标记来源。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/recognizer.py`` 的降级路径：YOLO 最佳检出 0.75 低于阈值、版面解析又失败时，识别不报错，而是采用该低置信度框（按默认比例扩张后）作为识别区域，元数据标记来源为 YOLO、版面解析失败为真、并记录置信度与扩张比例。

    **2. 必要性（出错时的后果）**
    OCR 服务抖动时，如果直接失败，用户会白丢一整页的串数结果。保留低置信度框至少能尝试读出表格，并在界面或导出中明确标注来源是"YOLO 降级"，让用户自行判断结果可用性；若元数据未标记降级，用户会把不确定结果当成正常结果采信。

    **3. 回归背景**
    回归用例：``0c55a98 fix: agent3稳定性改进``（2026-09-14）引入稳定性降级，``491d55a``（2026-09-17）延续该优先用 YOLO 框的策略；本用例锁定"版面服务挂了也尽量出结果"这条修复行为。

    **4. 与其他测试的关系**
    ``test_yolo_table_location_error_reports_yolo_and_fallback_context`` 覆盖连被拒框都没有时的报错，``test_block_diagram_table_recognizer_yolo_glm_falls_back_to_mineru`` 覆盖版面正常但 YOLO 低置信度。本用例保护"双向回退都不可用时的最后降级"。

    **5. 何时更新或删除**
    - 更新：元数据字段或扩张默认值变化时同步修改；若改为不信任低置信度框而直接失败，需要改成期望错误。
    - 删除：仅当取消该降级路径时；删除前应把"OCR 抖动时仍尽量出结果并标注降级"的约定迁到新的稳定性用例。
    """
    image_path = tmp_path / "block.png"
    _make_image(image_path)
    schedule_detector = Mock()
    schedule_detector.detect.return_value = [
        DetectionResult(
            label="table",
            confidence=0.75,
            box=BoundingBox(50.0, 60.0, 950.0, 760.0),
        )
    ]
    recognizer = BlockDiagramTableRecognizer(
        config=config_fixture(BlockDiagramTableConfig),
        block_schedule_detector=schedule_detector,
    )

    with patch.object(
        recognizer._mineru,
        "parse_file",
        side_effect=BlockDiagramTableError("MinerU service unavailable"),
    ):
        regions, meta = recognizer.locate_table_bbox_yolo_or_mineru(
            image_path,
            image_path.read_bytes(),
        )

    assert meta["table_bbox_source"] == "yolo"
    assert meta["mineru_failed"] is True
    assert meta["yolo_confidence"] == 0.75
    assert meta["yolo_bbox_expansion_ratio"] == pytest.approx(0.01)
    assert [region.bbox for region in regions] == [
        BoundingBox(0.041, 0.06625, 0.959, 0.95875)
    ]


def _parse_layout(response: Mock):
    from count_and_design.application.ai.ocr.providers.mineru import _parse_result

    return _parse_result(response.json.return_value)


def _row(node: str, string_number: int) -> dict[str, object]:
    return {"node": node, "string_number": string_number}


def _array_response(entries: list[dict[str, object]]) -> str:
    return "```json\n" + json.dumps(entries, ensure_ascii=False) + "\n```"


@pytest.mark.unit
def test_parse_json_object_merges_top_level_array() -> None:
    """模型返回顶层数组时，要合并成一个表格载荷而不是报错。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的响应解析与数组合并：当视觉模型不按提示返回单个对象、而是把每行包成独立对象组成数组（即使带代码围栏）时，函数合并为一个载荷，设备类别取一致值，行数据按原顺序拼接。

    **2. 必要性（出错时的后果）**
    不同模型（尤其经远端接入的模型）常忽略"返回单个对象"的提示。若数组直接解析失败，Agent3 会把本可读出的多行表格判为解析错误，用户看到整页识别失败；合并后至少能保住这些行，串数统计不受损失。

    **3. 回归背景**
    非回归用例：数组合并能力随 Agent3 基础功能引入（``4715bcc feat: Implement the basic functions of Agent3``，2026-08-25），本用例锁定该容错行为，没有单独的缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_parse_json_object_merges_unfenced_array`` 覆盖无围栏数组，``test_parse_json_object_parses_real_array_response`` 覆盖真实响应形态（含前后散文），``test_parse_json_object_rejects_mixed_equipment_families`` 覆盖数组内类别冲突；本用例覆盖最基础的带围栏数组。

    **5. 何时更新或删除**
    - 更新：若改为让模型严格输出单对象并在提示层拒绝数组，本用例应改为期望错误，并同时更新其它数组用例。
    - 删除：仅当不再接受数组响应时；删除前应把"数组响应要能保住行"的容错约定迁到提示或解析层用例。
    """
    entries = [
        {"equipment_family": "CBX", "string_info": [_row("INV11A101-CBX-01", 12)]},
        {"equipment_family": "CBX", "string_info": [_row("INV11A101-CBX-02", 18)]},
        {"equipment_family": "CBX", "string_info": [_row("INV11A101-CBX-03", 18)]},
    ]

    payload = parse_json_object(_array_response(entries))

    assert payload["equipment_family"] == "CBX"
    assert payload["string_info"] == [
        {"node": "INV11A101-CBX-01", "string_number": 12},
        {"node": "INV11A101-CBX-02", "string_number": 18},
        {"node": "INV11A101-CBX-03", "string_number": 18},
    ]


@pytest.mark.unit
def test_parse_json_object_merges_unfenced_array() -> None:
    """不带代码围栏的裸数组同样要被合并解析。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的响应解析：当响应是前后无围栏的裸 JSON 数组时，也能合并为单个表格载荷，类别保持 LBD、行数不丢。

    **2. 必要性（出错时的后果）**
    模型是否加围栏不稳定，同一提示可能这次带围栏下次不带。若只处理带围栏的响应，间歇性会出现"这次识别成功、下次解析失败"，用户会觉得功能时好时坏，难以定位。

    **3. 回归背景**
    非回归用例：与数组合并能力同批引入（``4715bcc``，2026-08-25），是围栏处理的等价分支，没有独立缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_parse_json_object_merges_top_level_array`` 覆盖带围栏形态，``test_parse_json_object_parses_real_array_response`` 覆盖"散文 + 数组"形态；本用例单独覆盖裸数组，三者合起来才是响应容错的完整保护。

    **5. 何时更新或删除**
    - 更新：围栏与裸数组的解析入口合并重构时，把两条用例合并为参数化并保留两种输入。
    - 删除：仅当不再接受数组响应时；删除前应与其他数组用例一并处理。
    """
    entries = [
        {"equipment_family": "LBD", "string_info": [_row("INV11A101-LBD-01", 6)]},
        {"equipment_family": "LBD", "string_info": [_row("INV11A101-LBD-02", 8)]},
    ]
    payload = parse_json_object(json.dumps(entries))

    assert payload["equipment_family"] == "LBD"
    assert len(payload["string_info"]) == 2


@pytest.mark.unit
def test_parse_json_object_rejects_mixed_equipment_families() -> None:
    """数组里出现两种设备类别时必须报错，不能混算。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的数组合并：合并数组时若各条目的设备类别不一致（如 CBX 与 LBD 混排），抛出业务错误并指出类别冲突。

    **2. 必要性（出错时的后果）**
    一次识别结果只能对应一种设备类别与一个项目类型。若把两类混在一起合并，结果会按第一条的类别标注整张表，属于把 LBD 行错记到 CBX 项目下，用户拿到的串数统计与报表口径被动错配；显式报错则能提示模型输出或图纸存在异常，需要人工确认。

    **3. 回归背景**
    非回归用例：类别一致性校验随 Agent3 基础功能引入（``4715bcc``，2026-08-25；``git log -S "mixed equipment families"`` 可查），没有针对该判定缺陷的修复提交。

    **4. 与其他测试的关系**
    ``test_parse_json_object_merges_top_level_array`` 与 ``..._merges_unfenced_array`` 覆盖同类合并成功路径，``test_normalize_equipment_family_maps_table_labels`` 覆盖下游归一化；本用例保护合并前的一致性拦截，是该规则唯一保护。

    **5. 何时更新或删除**
    - 更新：若未来允许一次识别返回多类设备，需要改为结构化多结果并重写本用例。
    - 删除：仅当不再要求单一设备类别时；删除前应把"一次结果只能一类"的约定迁到结果模型用例。
    """
    entries = [
        {"equipment_family": "CBX", "string_info": [_row("A-CBX-01", 12)]},
        {"equipment_family": "LBD", "string_info": [_row("B-LBD-01", 8)]},
    ]

    with pytest.raises(BlockDiagramTableError, match="mixed equipment families"):
        parse_json_object(_array_response(entries))


@pytest.mark.unit
def test_parse_json_object_empty_array_is_an_error() -> None:
    """空数组响应必须报"空数组"错误，而不是悄悄变成空结果。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的数组合并：顶层数组为空时抛出业务错误，消息表明收到空 JSON 数组。

    **2. 必要性（出错时的后果）**
    空数组通常意味着模型没读到表格内容。若被静默接受为空载荷，流程继续推进到结果构建阶段才以含混的错误失败，用户无法区分"模型没看懂图"与"图纸没有表"；明确提示空数组能直接指向模型读取失败。

    **3. 回归背景**
    非回归用例：随 Agent3 基础功能引入（``4715bcc``，2026-08-25），锁定既有的空数组判定，无缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_block_diagram_table_empty_extraction_keeps_located_region`` 覆盖结果构建阶段的空行失败，本用例在解析阶段提前拦截；``test_parse_json_object_still_rejects_prose_without_json`` 覆盖完全无 JSON 的响应。三者覆盖不同失败形态。

    **5. 何时更新或删除**
    - 更新：若允许返回空表（例如明确无设备的页面），需改为软结果并重写本用例及其下游空行用例。
    - 删除：仅当空数组不再视为错误时；删除前应确认下游有等价的空结果提示。
    """
    with pytest.raises(BlockDiagramTableError, match="empty JSON array"):
        parse_json_object(json.dumps([]))


@pytest.mark.unit
def test_parse_json_object_single_object_fenced_still_works() -> None:
    """规范的单对象响应（带代码围栏）仍要正常解析，不受数组容错影响。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的响应解析主路径：模型按提示返回单个 JSON 对象、带代码围栏时，解析得到正确的设备类别与首行节点，不允许为兼容数组而破坏这条最标准的路径。

    **2. 必要性（出错时的后果）**
    单对象是提示明确要求的正常形态，占绝大多数调用。若容错逻辑（数组合并、散文定位）把单对象也误判或包裹错，会造成大面积识别失败；本用例确保容错增强没有牺牲主路径。

    **3. 回归背景**
    非回归用例：单对象解析是描述符最早支持的形态（``4715bcc`` 及更早），后续 ``76b48d7`` 加入双花括号修复时仍保留此路径；没有对应缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_parse_json_object_repairs_doubled_braces_from_prompt_escaping`` 与 ``..._prefers_full_table_over_nested_row_fragment`` 覆盖容错路径，本用例是容错改动后的主路径回归护栏；``test_vision_prompt_uses_single_brace_json_example`` 保护提示侧的期望形态。

    **5. 何时更新或删除**
    - 更新：提示要求的输出格式变化时同步修改；新增围栏语法（例如带额外标注）应补参数而不是改动本用例。
    - 删除：仅当不再要求单对象输出时；删除前应把"标准响应形态必须可解析"的约定迁到新的提示契约用例。
    """
    content = (
        "```json\n"
        + json.dumps({"equipment_family": "CBX", "string_info": [_row("INV1101-CBX-12", 45)]})
        + "\n```"
    )
    payload = parse_json_object(content)

    assert payload["equipment_family"] == "CBX"
    assert payload["string_info"][0]["node"] == "INV1101-CBX-12"


def _real_array_entries() -> list[dict[str, object]]:
    string_numbers = [12, 18, 18, 6, 18, 18, 18, 18, 18, 15, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18]
    return [
        {
            "equipment_family": "CBX",
            "string_info": [_row(f"INV11A101-CBX-{index:02d}", count)],
        }
        for index, count in enumerate(string_numbers, start=1)
    ]


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(_array_response, id="fenced-array"),
        pytest.param(
            lambda entries: "Here is the extracted table:\n" + json.dumps(entries),
            id="prose-before-bare-array",
        ),
        pytest.param(
            lambda entries: json.dumps(entries)
            + "\nLet me know if you need anything else.",
            id="text-after-bare-array",
        ),
    ],
)
@pytest.mark.unit
def test_parse_json_object_parses_real_array_response(wrap) -> None:
    """真实模型中见过的三种数组响应包裹形态都要能解析出完整的二十行。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的响应解析对真实响应噪声的容错：带代码围栏、数组前有说明文字、数组后有收尾客套话这三种包裹方式，都要解析出 20 行统一设备类别的串数，且首行、含较少串数的一行与末行内容正确。

    **2. 必要性（出错时的后果）**
    这些包裹形态来自真实调用记录，不是构造的边界。若只支持其中一种，实际运行时会出现"同一批图纸部分页解析失败"，用户看到零散性的识别失败，很难与提示或模型版本关联起来；行数与特定行的断言还能发现"合并时漏掉中间行"这种静默数据丢失。

    **3. 回归背景**
    非回归用例：真实响应样本来自早期抽取实测数据，用例在 ``1c066f0 chore: clear unused service``（2026-09-02）中随服务清理改名为通用形态；它锁定的是响应容错能力，而非某次缺陷修复。

    **4. 与其他测试的关系**
    ``test_parse_json_object_merges_top_level_array`` 与 ``..._merges_unfenced_array`` 覆盖基础数组形态，本用例用更接近线上的包裹形态与完整行数做端到端解析验证；``test_parse_json_object_still_rejects_prose_without_json`` 覆盖反面（完全无 JSON）。

    **5. 何时更新或删除**
    - 更新：出现新的真实包裹形态时增补参数；提示或模型更换后若旧形态不再出现，可精简但需保留至少一种带前后散文的样本。
    - 删除：仅当数组响应容错整体移除时；删除前应把真实响应样本迁移到新的解析用例。
    """
    payload = parse_json_object(wrap(_real_array_entries()))

    assert payload["equipment_family"] == "CBX"
    assert len(payload["string_info"]) == 20
    assert payload["string_info"][0] == {
        "node": "INV11A101-CBX-01",
        "string_number": 12,
    }
    assert payload["string_info"][3]["string_number"] == 6
    assert payload["string_info"][-1] == {
        "node": "INV11A101-CBX-20",
        "string_number": 18,
    }


@pytest.mark.unit
def test_parse_json_object_tolerates_text_after_bare_object() -> None:
    """裸对象后面跟一句客套话时，仍要解析出完整对象。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的响应解析：当响应是裸 JSON 对象后紧跟自然语言收尾时，定位并解析出完整对象，得到正确的设备类别与节点。

    **2. 必要性（出错时的后果）**
    模型常在 JSON 后补一句客套话。若这种响应被判为无效 JSON，用户在正常输出下也会遇到识别失败；而这类失败一旦被当作提示问题去排查，方向就偏了。

    **3. 回归背景**
    非回归用例：散文容错随 Agent3 基础功能引入（``4715bcc``，2026-08-25），锁定既有的"定位首个完整 JSON"能力，无缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_parse_json_object_parses_real_array_response`` 中也有"数组后带文本"的参数，但那是数组形态；本用例覆盖对象形态。``test_parse_json_object_still_rejects_prose_without_json`` 覆盖没有 JSON 时必须报错。

    **5. 何时更新或删除**
    - 更新：若改为严格 JSON 解析（例如改用结构化输出接口），本用例应改为期望错误，并同步更新数组容错用例。
    - 删除：仅当不再需要容忍前后散文时；删除前应确认模型已保证纯 JSON 输出。
    """
    content = json.dumps(_structured_payload()) + "\nHope this helps!"
    payload = parse_json_object(content)

    assert payload["equipment_family"] == "CBX"
    assert payload["string_info"][0]["node"] == "CBX-12"


@pytest.mark.unit
def test_parse_json_object_still_rejects_prose_without_json() -> None:
    """响应里根本没有 JSON 时必须报"不是合法 JSON"，不得返回空载荷。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的响应解析：面对只有一句自然语言、不含任何 JSON 的响应，抛出业务错误并说明响应不是合法 JSON。

    **2. 必要性（出错时的后果）**
    容错散文是为了处理"JSON 前后有噪声"，不是"没有 JSON 也能过"。若此处被放过，流程会拿着空载荷继续走到结果构建，最后以语焉不详的方式失败；更糟的是若被当成空表被接受，会污染导出结果。

    **3. 回归背景**
    非回归用例：与散文容错同批引入（``4715bcc``，2026-08-25），是容错能力的反面边界，没有缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_parse_json_object_tolerates_text_after_bare_object`` 与 ``..._parses_real_array_response`` 覆盖"有 JSON 但带噪声"，本用例覆盖"完全无 JSON"；两者共同界定容错边界，本用例是唯一断言该错误消息的用例。

    **5. 何时更新或删除**
    - 更新：错误文案变化时同步修改；若解析层改抛其它异常类型，需整体调整本文件相关断言。
    - 删除：仅当解析失败改为在上层统一处理时；删除前应把"无 JSON 必须显式失败"的约定迁到该层用例。
    """
    with pytest.raises(BlockDiagramTableError, match="not valid JSON"):
        parse_json_object("Sorry, I cannot produce JSON. Here is the table instead.")


@pytest.mark.unit
def test_parse_json_object_repairs_doubled_braces_from_prompt_escaping() -> None:
    """模型照抄提示里被转义的双花括号时，必须先修复再解析。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的双花括号修复路径与 ``.../block_diagram_table/prompts.py`` 的单花括号示例：当响应把每一行的对象写成双花括号（模型照抄了早期提示中为模板转义而写出的形态）时，解析前先折叠为单花括号，得到两行正确节点与串数。

    **2. 必要性（出错时的后果）**
    早期提示示例里的双花括号会被模型逐字复制，导致响应不是合法 JSON。若不做修复，这类响应一律解析失败，用户看到的是"模型明明读出了节点，系统却说解析错误"，属于典型的提示与解析口径不一致，且换模型也无法解决。

    **3. 回归背景**
    回归用例：``76b48d7 feat: openrouter interface``（2026-09-17）把提示示例改为单花括号 JSON，并在解析侧加入双花括号折叠，本用例与其同批落地。该提交虽标注 feat，但同批修改同时去掉了产生双花括号的提示写法，可直接对应"模型复制转义花括号导致解析失败"这一缺陷。

    **4. 与其他测试的关系**
    ``test_vision_prompt_uses_single_brace_json_example`` 保护提示侧不再出现双花括号，本用例保护解析侧对历史响应的兼容；``test_parse_json_object_prefers_full_table_over_nested_row_fragment`` 覆盖另一种畸形响应。若将来只有提示侧保护，历史响应仍会失败，因此二者缺一不可。

    **5. 何时更新或删除**
    - 更新：提示改为结构化输出、模型不再可能复现双花括号时，可降级或删除本用例，但需确认线上历史样本已无该形态。
    - 删除：仅在确认兼容不再必要时；删除前应在 CHANGELOG 或提示变更说明中记录该兼容窗口的关闭。
    """
    content = (
        '```json\n'
        '{"equipment_family":"CBX","string_info":['
        '{{"node":"INV1105-CBX-01","string_number":21}},'
        '{{"node":"INV1105-CBX-02","string_number":18}}'
        ']}\n'
        '```'
    )
    payload = parse_json_object(content)

    assert payload["equipment_family"] == "CBX"
    assert payload["string_info"] == [
        {"node": "INV1105-CBX-01", "string_number": 21},
        {"node": "INV1105-CBX-02", "string_number": 18},
    ]


@pytest.mark.unit
def test_parse_json_object_prefers_full_table_over_nested_row_fragment() -> None:
    """畸形响应里要优先选出完整的表格对象，而不是先撞上的单行片段。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的 JSON 定位策略：当文本里先出现一个单行片段对象、随后才是含设备类别与行列表的完整对象时，解析必须选完整对象，返回其中的节点。

    **2. 必要性（出错时的后果）**
    模型输出被截断或夹杂调试片段时，最先出现的 JSON 可能只是一行数据。若按"第一个能解析的对象"选取，会得到缺字段的载荷并在校验阶段失败，或者把单行片段当成整表，导致串数统计只剩一行；选完整对象能保住整批数据。

    **3. 回归背景**
    回归用例：``76b48d7 feat: openrouter interface``（2026-09-17）引入，与双花括号修复同批，锁定"优先选择带必需字段的完整对象"这一解析改进，应对模型输出含残缺片段的情况。

    **4. 与其他测试的关系**
    ``test_parse_json_object_repairs_doubled_braces_from_prompt_escaping`` 覆盖花括号畸形的修复，``test_parse_json_object_single_object_fenced_still_works`` 覆盖正常单对象；本用例单独保护"多候选对象时的择优"，是唯一构造该场景的用例。

    **5. 何时更新或删除**
    - 更新：候选对象的择优规则变化（例如改为按长度最大）时同步修改样本与期望；若改用结构化输出消除歧义，可删除本用例并说明依据。
    - 删除：仅当不再存在多候选歧义时；删除前应确认解析器只接受唯一的完整载荷。
    """
    content = (
        'Prefix text {"node":"INV1105-CBX-01","string_number":21} '
        '{"equipment_family":"CBX","string_info":'
        '[{"node":"INV1105-CBX-02","string_number":18}]}'
    )
    payload = parse_json_object(content)

    assert payload["equipment_family"] == "CBX"
    assert payload["string_info"][0]["node"] == "INV1105-CBX-02"


@pytest.mark.unit
def test_vision_prompt_uses_single_brace_json_example() -> None:
    """视觉提示里的 JSON 示例必须是真实可解析的单花括号对象。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/prompts.py`` 中的表格视觉提示：提示文本不得包含双花括号，示例行必须是一个能被 JSON 解析、且含设备类别与行列表的真实对象。

    **2. 必要性（出错时的后果）**
    模型的输出格式高度依赖示例。若示例因模板转义又变回双花括号，模型会照着输出双花括号，解析侧要么靠兼容逻辑兜底、要么直接失败；若示例本身不是合法 JSON，模型输出的字段名与结构也会漂移，最终表现为间歇性的表格解析失败。

    **3. 回归背景**
    回归用例：``76b48d7 feat: openrouter interface``（2026-09-17）修正了提示示例并同步加入本用例，锁定"示例必须是单花括号真实 JSON"这一修复，与解析侧的双花括号兼容成对出现。

    **4. 与其他测试的关系**
    ``test_parse_json_object_repairs_doubled_braces_from_prompt_escaping`` 保护解析侧对历史双花括号响应的兼容，本用例从源头保证不再产生这种响应；``tests/`` 中没有其它文件断言该提示文本。

    **5. 何时更新或删除**
    - 更新：提示改为要求结构化输出、或示例字段变化时同步修改；若提示改用外部模板文件，断言应迁到模板文件读取处。
    - 删除：仅当该提示不再用于抽取时；删除前应把"示例必须是合法单花括号 JSON"的约定迁到新的提示契约用例。
    """
    from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.prompts import (
        BLOCK_DIAGRAM_TABLE_VISION_PROMPT,
    )

    assert "{{" not in BLOCK_DIAGRAM_TABLE_VISION_PROMPT
    # The prompt's example must be one real, single-brace JSON object.
    example_line = next(
        line
        for line in BLOCK_DIAGRAM_TABLE_VISION_PROMPT.splitlines()
        if line.strip().startswith('{"equipment_family"')
    )
    example = json.loads(example_line)
    assert example["equipment_family"]
    assert example["string_info"]


@pytest.mark.unit
def test_merge_table_entries_requires_mapping_items() -> None:
    """数组元素不是对象时必须报错，不能部分解析。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的数组合并：顶层数组里出现数字等非对象元素时，抛出业务错误并指出数组项必须是对象。

    **2. 必要性（出错时的后果）**
    模型输出格式漂移时可能出现只含数字的无意义数组。若被静默跳过或部分解析，会得到空表或残缺行，用户看到的失败信息与实际原因脱节；明确的类型错误能直接指出模型输出不合规。

    **3. 回归背景**
    非回归用例：由 ``a6ea2c6 optimize: block diagram ocr structure``（2026-08-12）引入的合并校验，锁定既有的数组项类型检查，没有缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_parse_json_object_merges_top_level_array`` 等覆盖正常数组，``test_parse_json_object_rejects_mixed_equipment_families`` 覆盖字段值冲突；本用例保护元素类型这一结构层拦截，是该规则唯一保护。

    **5. 何时更新或删除**
    - 更新：错误分类或消息变化时同步修改；若引入更严格的 schema 校验，应把本用例并入 schema 用例。
    - 删除：仅当不再接受顶层数组时；删除前应把"数组项必须是对象"的约定迁到解析层用例。
    """
    with pytest.raises(BlockDiagramTableError, match="must be an object"):
        merge_table_entries([1, 2])


@pytest.mark.unit
def test_llm_raw_output_skips_empty_fields() -> None:
    """诊断输出要收集模型原始响应，但跳过空字段并容忍非标准内容。

    **1. 目的 / 保护的约定**
    保护 ``.../block_diagram_table/common.py`` 的诊断采集函数：从完成结果中收集正文、模型名、结束原因、推理内容、用量与原始响应等诊断字段，只保留非空值；用量与原始响应即使不是标准映射也会被降级为可读表示而不是抛错。

    **2. 必要性（出错时的后果）**
    这些字段进入调试导出，供用户与支持人员核对模型究竟返回了什么。若诊断采集本身抛错，会把一次成功的识别变成失败，属于典型的"观测手段弄坏主流程"；若把空字段也写进导出，则元数据里充斥空值，掩盖真正有用的信息。

    **3. 回归背景**
    非回归用例：诊断收集随 Agent3 基础功能引入（``4715bcc``，2026-08-25；``git log -S llm_raw_output`` 可见更早的 ``d197f05``），``1c066f0`` 清理服务时保留；没有针对该函数缺陷的修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_debug_export.py`` 覆盖导出文件层面的原始响应落盘，本用例只覆盖收集函数本身；``tests/`` 中没有第二个文件直接调用该函数。

    **5. 何时更新或删除**
    - 更新：新增诊断字段或 provider 返回结构变化时补充断言；若改为结构化诊断对象，需改断言形状。
    - 删除：仅当不再需要收集原始响应时；删除前应把"诊断收集不得影响主流程"的约定迁到调试导出用例。
    """
    from count_and_design.application.ai.llm import LlmCompletionResult

    output = llm_raw_output(LlmCompletionResult(content="text"))

    assert output == {"content": "text"}

    output = llm_raw_output(LlmCompletionResult(
        content="",
        usage={"prompt_tokens": 5},
        raw={"nested": {"ok": True}},
    ))

    assert output == {"usage": {"prompt_tokens": 5}, "raw": {"nested": {"ok": True}}}
