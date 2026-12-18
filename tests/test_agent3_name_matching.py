"""Regression tests for Agent3 name matching and OCR orientation voting.

Covers the Flat Fork drawing failure: plan labels print "-CBX- INV11A101 01"
(CBX first, rotated) while the DC cable schedule rows print
"INV11A101-CBX-01", so the previous directional substring match failed for
every node and the whole project tree collapsed into generic NodeN drafts.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
from PIL import Image

from conftest import png_bytes
from count_and_design.application.ai import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics.element_recognition import (
    Agent3ElementRecognizer,
    ArrayLayoutPageInput,
    BlockDiagramTableResult,
    ElementRecognitionRequest,
    NodeStringTableRow,
    TrackerDefinition,
)

from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.common import (
    BlockDiagramTableRow,
)
from count_and_design.application.ai_statistics.element_recognition.node_label import (
    _equipment_signature,
    _extract_inv_prefix,
    _match_table_name,
    _normalize_name,
    _ocr_text_quality,
    _service_ocr_confidence,
)


pytestmark = [pytest.mark.unit, pytest.mark.regression]

# Drawing crops are large enough to exercise the real orientation logic.
_png = partial(png_bytes, 400, 240)


def _table(*rows: str) -> dict[str, BlockDiagramTableRow]:
    return {
        _normalize_name(name): BlockDiagramTableRow(name, 12 + index)
        for index, name in enumerate(rows)
    }


def test_qwen_node_prompt_sends_names_only_and_uses_original_crop() -> None:
    """送往 Node 名称视觉模型的提示只携带候选名称，并且始终使用原方向裁剪。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    中 Node 名称读取的提示词构造约定，入口是 ``..../element_recognition/service.py``
    转发给读取器的裁剪读取。约定是：提示里只出现本页表格提取出的 Node 名称清单，
    串数绝不随名称一起送给模型；提示明确要求图片按原始绘图方向理解，不得当作旋转图；
    调用视觉模型时不附加温度、输出长度等采样参数；读取器把模型返回的名称原样采用，
    并且视觉模型不提供置信度。依赖方是 Agent3 页面识别：它在一张页面图上逐个 Node
    调用这条路，为每个节点取得写进 reviewed tree 的名称。

    **2. 必要性（出错时的后果）**
    串数与名称在表格里相邻，视觉模型会把相邻数字当成名称一起抄回来，于是节点拿到
    一个看起来合理却错误的名称，后续 Agent4 校验对不上清册、INV 归属错位，用户要
    逐个节点手工纠正。若提示改为要求旋转或附加采样参数，同一张图的读取结果会随参数
    漂移，人工复核无法复现；若不再声明原始方向，旋转裁剪的读取顺序改变、标签被读错，
    这正是本文件开头记录的 Flat Fork 故障形态。

    **3. 回归背景**
    本条锁定 ``be33d9e fix: 允许模型在无匹配Node名时返回No Match``（2026-09-18）：
    该提交把提示从"Node + 串数行"改成只列名称，并加入无匹配指示，同时把断言从
    "提示含串数"改为"提示不含串数"。原方向读取与不附加采样参数的约定由
    ``245282b fix: Repair panel installation direction description``（2026-08-26）
    确立，``5e32b13 fix: 修复内存泄露问题``（2026-08-27）把注入的提供者由 Bedrock
    改为 Qwen。

    **4. 何时更新或删除**
    若将来需要把串数或其他表格列作为读取线索送进提示，必须同步改写"提示只含名称"
    的断言并重新论证；读取器的注入方式或提供者接口改变时，同步调整构造方式；若 Node
    读取整体迁移到新模块，应把"提示只含名称 + 原方向 + 不带采样参数"这条约定迁到
    新模块的用例，而不是连同本用例一起删除。
    """

    class _Qwen:
        def __init__(self) -> None:
            self.calls = []

        def complete_with_image(self, prompt, image, **kwargs):
            self.calls.append((prompt, image, kwargs))
            return SimpleNamespace(content='"INV11A101-CBX-01"')

    qwen = _Qwen()
    recognizer = Agent3ElementRecognizer(
        yolo=object(),
        table_recognizer=object(),
        node_qwen=qwen,
    )
    text, confidence = recognizer._recognize_node_crop(
        Image.new("RGB", (100, 40), "white"),
        BoundingBox(0, 0, 100, 40),
        1,
        1,
        (NodeStringTableRow("INV11A101-CBX-01", 45),),
    )

    assert text == "INV11A101-CBX-01"
    assert confidence is None
    assert '["INV11A101-CBX-01"]' in qwen.calls[0][0]
    # The string count is recognition-irrelevant and must not reach the model.
    assert "string_number" not in qwen.calls[0][0]
    assert "45" not in qwen.calls[0][0]
    assert "No Match" in qwen.calls[0][0]
    assert "original drawing orientation" in qwen.calls[0][0]
    assert "temperature" not in qwen.calls[0][2]
    assert "max_completion_tokens" not in qwen.calls[0][2]


@pytest.mark.parametrize("table_has_rows", [True, False])
def test_no_match_reading_keeps_a_placeholder_and_reports_it(table_has_rows) -> None:
    """识别不到名称时，节点保留编号占位名、登记问题并留下调试标记。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中"读取不到名称"时的整页行为，以及 ``..../element_recognition/issues.py`` 中
    对应问题码的语义（该问题码在 ``src/count_and_design/i18n/translations/`` 下有
    中、英、波兰文文案）。约定是：读取器对裁剪回答无匹配时，该节点仍以编号占位名
    （形如 Node1）进入 reviewed tree，不丢节点；整页问题列表登记一条无匹配问题，
    供用户复核；调试输出把该节点标记为无匹配、选中文本记为空。依赖方是 GUI 复核
    页面与 Agent3 调试导出，它们按这些字段展示"哪些名称是缺失的"。

    **2. 必要性（出错时的后果）**
    如果无匹配时直接丢弃节点，用户会看到节点凭空消失，该节点的串数与箱位统计随之
    缺失，工程数据比图纸少；如果不登记问题，复核界面只显示一个占位名，用户无从知道
    它是缺失而非真实名称；如果占位名不再稳定（例如留空），复核界面无法定位该节点，
    后续修订也无从对齐。静默丢数据的后果比显式报问题严重得多。

    **3. 回归背景**
    ``be33d9e fix: 允许模型在无匹配Node名时返回NoMatch``（2026-09-18）引入：该提交
    之前，模型在无匹配时只能返回一个可见设备名或数字，节点会被错误命名；提交后模型
    显式回答无匹配，管道保留占位名并登记问题。本条锁定这次修复的完整后果链。

    **4. 何时更新或删除**
    问题码、严重级别或文案改变、调试输出的字段名改变、占位名规则改变时，同步修改
    本用例的观察点；若将来改为把无匹配节点标记为不可导出或另建占位实体，应重写
    断言而不是删除。删除前必须把"保留占位 + 明确报告"的约定迁移到替代用例，否则
    缺名节点会重新变成静默错误。
    """

    class _Yolo:
        def detect(self, _image, *, model_type, confidence=None):
            del model_type, confidence
            return SimpleNamespace(
                detections=[
                    DetectionResult("Node", 0.95, BoundingBox(0, 0, 400, 240))
                ]
            )

    class _Table:
        def recognize(self, _image):
            return BlockDiagramTableResult(
                project_type="IBEX",
                equipment_family="CBX",
                string_info=(BlockDiagramTableRow("INV1001-CBX-01", 20),) if table_has_rows else (),
            )

    class _QwenNoMatch:
        def complete_with_image(self, _prompt, _image, **_kwargs):
            return SimpleNamespace(content="No Match", model="fake", usage={})

    result = Agent3ElementRecognizer(
        yolo=_Yolo(),
        table_recognizer=_Table(),
        node_qwen=_QwenNoMatch(),
    ).recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, _png()),),
            tracker_definitions=(TrackerDefinition("2-STR", 2),),
        )
    )

    assert result.reviewed_tree.invs[0].nodes[0].name == "Node1"
    issues = {issue.code: issue for issue in result.pages[0].issues}
    if table_has_rows:
        assert issues["node_name_no_match"].level.value == "root_cause"
    else:
        assert "node_name_no_match" not in issues
        assert issues["node_name_unmatched"].level.value == "derived_impact"
        assert issues["node_name_unmatched"].cause_key == issues["node_string_table_failed"].key
    debug_nodes = result.raw["debug_pages"][0]["ocr_node_names"]
    assert debug_nodes[0]["no_match"] is True
    assert debug_nodes[0]["selected"]["text"] == ""


def test_cbx_first_label_matches_inv_first_schedule_row() -> None:
    """标签与清册行的 token 顺序相反时，仍能一一匹配到正确的行。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    中页面名称与表格行的匹配逻辑。约定是：计划图上按"设备 token 在前、INV 标识与
    序号在后"印刷的标签，必须匹配到直流电缆清册里"INV 标识在前、设备 token 与序号
    在后"的对应行，并且不同序号分别落到各自的行。依赖方是
    ``..../element_recognition/service.py`` 的页面识别——它用本页表格把原始读取
    规范化为标准名，复核界面再按标准名把节点与 Agent2 的 INV 关联起来。

    **2. 必要性（出错时的后果）**
    这正是本文件开头记录的 Flat Fork 图纸故障：方向性子串比较对每个节点都匹配失败，
    整棵工程树退化为通用编号占位名，Agent4 无法按清册校验，整页 INV 归属错误，用户
    需要手工重命名全部节点。逆序标签在实际图纸中很常见，这条约定失效等于该图纸类型
    的识别整体不可用。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）：该提交在表格匹配中加入了顺序无关的签名
    兜底，替换只会做方向性子串比较的旧实现，直接修复 Flat Fork 故障；本测试文件与
    该修复同批引入，本条即缺陷的核心复现。

    **4. 与其他测试的关系**
    ``tests/test_agent3_name_matching.py::test_equipment_signature_is_order_insensitive``
    覆盖签名提取层；``test_exact_substring_match_still_wins``、
    ``test_matched_rows_are_not_reused``、``test_unknown_sequence_never_matches``
    覆盖兜底不破坏精确匹配、不复用行、不越界误配。``tests/test_block_diagram_table.py``
    覆盖上游的表格识别本身，不涉及名称匹配。逆序标签的端到端匹配只在本用例。

    **5. 何时更新或删除**
    命名规则变化（新增设备 token、新的分隔符、新的序号形态）时在本用例补样例，并
    保留"逆序标签必须命中同一行"的表达；若匹配算法整体重写，应把顺序无关的核心约定
    迁到新算法的用例。只有在该业务不再需要逆序匹配（例如清册也改为同序印刷）时才
    能删除，删前需确认上游已保证同序。
    """

    table = _table("INV11A101-CBX-01", "INV11A101-CBX-02")

    assert _match_table_name("-CBX- INV11A101 01", table, set()) == (
        "INV11A101-CBX-01"
    )
    assert _match_table_name("-CBX- INV11A101 02", table, set()) == (
        "INV11A101-CBX-02"
    )


def test_exact_substring_match_still_wins() -> None:
    """正向标签已能字面匹配时，直接采用该行，不被顺序兜底抢走。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    匹配逻辑的优先级：当原始读取去掉分隔符后已经包含某条表格行名时，直接返回该行的
    标准名，而不是改走顺序无关的签名兜底。约定是标签与行名之间只差空格或连字符这类
    分隔符时，匹配结果与规范化之前保持一致。依赖方是同一批页面识别与表格重新应用
    路径，它们依赖常见正向标签维持原有的稳定结果。

    **2. 必要性（出错时的后果）**
    如果顺序兜底抢在字面匹配之前，在存在多条候选时可能选出一个签名相同、字面却更远
    的行，节点被赋予错误的名称与串数并回写到 reviewed tree；用户看到的节点名与图纸
    不符，Agent4 校验也会对不上清册，需要逐条人工纠正。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）在加入顺序无关兜底的同时引入了本条，作用是
    钉住"新增兜底不改变原有正向匹配结果"，属于该缺陷修复的防回归护栏，而非另一次
    独立缺陷。

    **4. 与其他测试的关系**
    ``tests/test_agent3_name_matching.py::test_cbx_first_label_matches_inv_first_schedule_row``
    覆盖相反方向（逆序标签需要兜底）；``test_matched_rows_are_not_reused`` 覆盖已用
    行排除；``test_unknown_sequence_never_matches`` 覆盖不越界误配。匹配优先级只在
    本用例被直接钉住。

    **5. 何时更新或删除**
    若匹配改为按评分或置信度全局排序，必须重写本用例对"字面匹配优先"的表达，并在
    新用例中保留该优先级（或明确论证放弃）。只有当所有标签都保证同序、不再需要兜底
    时才能删除，且删前要确认上游表格与图纸命名一致性由别处保护。
    """

    table = _table("INV1001-CBX01")

    assert (
        _match_table_name("INV 1001-CBX01", table, set()) == "INV1001-CBX01"
    )


def test_matched_rows_are_not_reused() -> None:
    """一条清册行只能配给一个节点；已被占用的行不再参与匹配。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    的分配约定：匹配调用携带一份"已占用行"集合，凡是已配给别的节点的行都必须跳过，
    此时一个顺序相反的标签读取应返回空而不是再次命中同一行。依赖方是
    ``..../element_recognition/service.py``：它在同一页内逐个节点调用匹配并累计
    已占用行，保证每个节点拿到独立的一行。

    **2. 必要性（出错时的后果）**
    行被复用意味着两个节点指向同一条清册记录：串数要么被重复计入、要么被漏计，箱位
    与串数统计与清册不符，用户基于错误数量下料或施工。它也是静默错误——两个节点看
    起来都识别成功，只有对照清册才能发现重复。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）与本测试文件同批引入，锁定该修复中"逐节点
    独占分配"的语义。它保护的不是一次独立缺陷修复，而是顺序无关匹配加入后必须维持
    的分配前提。

    **4. 与其他测试的关系**
    本文件其余匹配用例都从空的已占用集合出发，只有本条覆盖"行已被占用"分支；
    ``tests/test_agent3_geometry.py`` 覆盖节点几何与串数分配的上层流程，不经过名称
    匹配。该分支只在本用例被保护。

    **5. 何时更新或删除**
    若将来改为全局最优分配（允许把已配给某节点的行改配给更合适的节点），必须重写
    本用例并新增"替换后原节点如何处理"的用例。删除须把"不重复占用清册行"的约定
    迁移到新分配逻辑的用例，否则重复计数会重新出现。
    """

    table = _table("INV11A101-CBX-01")

    assert (
        _match_table_name(
            "-CBX- INV11A101 01",
            table,
            {_normalize_name("INV11A101-CBX-01")},
        )
        == ""
    )


def test_unknown_sequence_never_matches() -> None:
    """标签序号在清册中不存在时返回空，不得吸附到相邻序号。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    匹配逻辑的边界：标识与设备一致、但序号在表格里没有对应行时，结果是"未匹配"，
    而不是顺延到最接近的序号。依赖方是 ``..../element_recognition/service.py``
    的页面识别：它据此决定该节点保留占位名并报问题，而不是强行挂到某个已有 INV 上。

    **2. 必要性（出错时的后果）**
    如果未知序号被吸附到相邻行，节点会获得一个错误的 INV 名称与串数，而且识别状态
    看起来完全正常：Agent4 校验通过，复核界面不报问题，但数据与真实图纸不符。这种
    静默错配会直接进入后续统计与交付，比显式的"未匹配待复核"危险得多。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）在加入顺序无关兜底的同时引入本条，钉住
    "兜底不得越界到不存在的序号"，属于该修复的防回归护栏，而非独立缺陷修复。

    **4. 与其他测试的关系**
    ``tests/test_agent3_name_matching.py::test_ocr_inserted_character_is_tolerated_when_unambiguous``
    覆盖容错的另一面（标识相差一个字符且候选唯一时允许匹配），本用例覆盖序号不同即
    不匹配。两者互补；序号边界只在本用例被保护。

    **5. 何时更新或删除**
    若将来允许序号层面的 OCR 容错（例如把某类数字混淆纳入），必须新增明确的容错
    边界用例，并把本用例改为只拒绝真正不存在的序号；删除须保留"未知序号不得匹配"
    的约定，否则静默错配会重新出现。
    """

    table = _table("INV11A101-CBX-01", "INV11A101-CBX-02")

    assert _match_table_name("-CBX- INV11A101 09", table, set()) == ""


def test_ocr_inserted_character_is_tolerated_when_unambiguous() -> None:
    """标识相差一个字符时，只要候选唯一就仍匹配到正确的行。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    的模糊标识匹配约定：OCR 在 INV 标识里多写、少写或错写一个字符时，只要能唯一确定
    表格中的某一行，就仍然匹配到该行，而不是放弃。依赖方是页面识别的名称规范化路径；
    实际图纸的 OCR 噪声很常见，这条容错直接决定可识别节点的比例。

    **2. 必要性（出错时的后果）**
    没有容错时，大量本可识别的节点会因一个字符之差退化为占位名，用户需要手工复核并
    重命名，整页识别价值下降；容错过宽则会匹配到错误的 INV，产生静默的错误数据。因此
    "唯一候选"是二者之间的安全边界。如果唯一性判定失效，相邻的两行（例如序号 11 与
    12）可能被同一个读取同时命中，错配概率显著上升。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）在修复逆序匹配时引入了模糊标识匹配与单编辑
    判定，本条锁定"仅当候选唯一时才容错"的行为，属于该修复覆盖的噪声场景。

    **4. 何时更新或删除**
    容错阈值、唯一性判定或标识提取方式改变时，重写本用例并保持"候选唯一"这一前提的
    表达；删除须把"单编辑仅在唯一候选时容忍"的约定迁移到替代匹配实现的用例。
    """

    table = _table("INV11A101-CBX-11", "INV11A101-CBX-12")

    assert (
        _match_table_name("INV111A101 -CBX-11", table, set())
        == "INV11A101-CBX-11"
    )


def test_pure_numeric_inv_signature_matches() -> None:
    """不含字母的标识也能形成签名，从而匹配到纯数字块号的清册行。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    设备签名的提取约定：当标签里的块号完全是数字（没有字母），签名提取应把第一个
    独立数字当作标识、最后一个数字当作序号，使形如"设备 token 在前、纯数字块号与
    序号在后"的标签能匹配到"INV 块号-设备-序号"的清册行。依赖方是需要处理纯数字
    块号图纸的页面识别与后续 INV 归属。

    **2. 必要性（出错时的后果）**
    若纯数字标识无法形成签名，采用这种命名模板的整页节点都会退化为占位名，整页的
    INV 归属丢失，用户必须手工补全每个节点的名称与串数；对这类图纸而言识别功能等于
    完全失效。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）在引入顺序无关签名时，同时加入了纯数字
    标识回退到第一个独立数字的处理，本条锁定该命名形态。它属于该修复覆盖的场景，
    不是另一次独立缺陷修复。

    **4. 与其他测试的关系**
    ``tests/test_agent3_name_matching.py::test_equipment_signature_is_order_insensitive``
    使用含字母的标识，``test_cbx_first_label_matches_inv_first_schedule_row`` 覆盖
    含字母的逆序标签；纯数字标识的回退只在本用例被覆盖。

    **5. 何时更新或删除**
    出现新的命名形态（带前缀字母、更长数字块号、多个标识）时在本用例补样例；若签名
    提取改为依赖正则白名单，需重新论证纯数字分支并同步本用例。删除须保留"纯数字
    标识可识别"的约定，否则该类图纸会重新整体失效。
    """

    table = _table("INV1101-CBX-03")

    assert _match_table_name("CBX- 1101 03", table, set()) == "INV1101-CBX-03"


def test_equipment_signature_is_order_insensitive() -> None:
    """设备签名的提取结果与 token 顺序无关，逆序标签与正向标签归约为同一签名。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    中设备签名提取的核心约定：从名称里归约出（标识、设备 token、序号）三元组，
    忽略 token 顺序与分隔符差异，使"设备 token 在前 + INV 标识 + 序号"与
    "INV 标识 + 设备 token + 序号"得到完全相同的签名。依赖方是表格匹配、名称比对
    与整页 INV 推断——它们都以签名作为比较基础。

    **2. 必要性（出错时的后果）**
    签名是顺序无关匹配的根基。若签名随 token 顺序变化，逆序标签将永远匹配失败，
    Flat Fork 类事故（整页节点退化为占位名、INV 归属全错）会重现；若签名归约过粗，
    又会把不同设备或不同序号错误地并成同一签名，造成静默错配。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）引入签名机制，直接修复方向性子串匹配对
    逆序标签全面失败的缺陷。本条是签名层对该修复最直接的锁定。

    **4. 何时更新或删除**
    签名组成变化（新增设备族 token、支持一条名称含多个设备、改变序号取法）时同步
    更新本用例并补样例；删除须把"顺序无关归约"的约定迁移到替代实现，否则逆序匹配的
    保护会一起丢失。
    """

    cbx_first = _equipment_signature("-CBX- INV11A101 01")
    inv_first = _equipment_signature("INV11A101 -CBX-01")

    assert cbx_first == inv_first == ("11A101", "CBX", 1)


def test_inv_prefix_supports_cbx_first_labels() -> None:
    """逆序标签、不同设备 token 与占位名都能得到正确的 INV 前缀或空。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    中 INV 前缀提取：从节点名称里取出用于关联 Agent2 的"INV + 标识"。约定是
    逆序标签（设备 token 在前）也能在 token 之后取到 INV 标识；LBD 等其他设备
    token 同样支持；没有任何设备 token 的编号占位名（如 Node1）返回空。依赖方是
    ``..../element_recognition/service.py``：它在页面级别按节点名称推断整页 INV，
    并据此决定页面是否有可归属的 INV。

    **2. 必要性（出错时的后果）**
    前缀为空会让整页 INV 推断失败，页面归入"未命名 INV"，Agent4 无法把该页与 Agent2
    的 INV 清册对应，用户在复核界面看到一组无从归属的节点，且无法通过后续校验。逆序
    标签在实际图纸上很常见，这条约定失效等于该类图纸的 INV 归属不可用。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）：此前当设备 token 出现在名称开头、token
    之前没有内容时，前缀提取直接返回空；该提交改为在 token 之后继续解析 INV 标识，
    本条锁定这次修复。它修复的正是同一批 Flat Fork 逆序标签问题。

    **4. 与其他测试的关系**
    ``tests/test_agent3_name_matching.py::test_inv_prefix_accepts_any_equipment_token_separator``
    覆盖分隔符形态；``tests/test_agent3_geometry.py`` 覆盖整页 INV 归属与 Agent2
    比对的上层流程，不直接断言前缀提取。前缀提取本身只在本文件被覆盖。

    **5. 何时更新或删除**
    新增设备 token、新的命名模板或新的 INV 标识形态时在本用例补样例；若前缀提取改为
    由表格匹配结果直接提供，需重写本用例并保留"逆序标签仍能推断 INV"的约定。删除前
    必须确认整页 INV 推断已有等价保护。
    """

    assert _extract_inv_prefix("-CBX- INV11A101 01") == "INV 11A101"
    assert _extract_inv_prefix("INV1001-CBX-01") == "INV 1001"
    assert _extract_inv_prefix("-LBD- 12B105") == "INV 12B105"
    assert _extract_inv_prefix("Node1") == ""


def test_inv_prefix_accepts_any_equipment_token_separator() -> None:
    """设备 token 后面无论接哪种分隔符，都能被识别并提取 INV 前缀。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    中设备 token 的识别约定：token 之后接点号、斜杠、下划线、连字符、空格或数字时
    仍视为同一设备的 token，不能被标点隐藏，从而保证 INV 前缀照常提取。依赖方是整页
    INV 推断——CAD 模板五花八门，任何常见分隔符都不应让页面失去 INV 归属。

    **2. 必要性（出错时的后果）**
    若 token 被某个标点遮住，该页所有节点的前缀都会变为空，整页 INV 归属丢失，与
    Flat Fork 类事故同样致命——用户看到整页节点没有 INV，Agent4 无法与 Agent2 清册
    对应，必须人工重建。这类问题还会因图纸模板不同而间歇出现，排查成本很高。

    **3. 回归背景**
    ``58cf59f fix: 调整无review后的INV兜底逻辑，降低空INV名出现概率``（2026-09-21）：
    此前只把空格、下划线、连字符或数字当作 token 的合法后续字符，遇到点号或斜杠就
    找不到 token；该提交放宽为"只要后面不是字母"，并同步放宽 token 之后解析 INV 的
    方式，本条锁定该修复。

    **4. 与其他测试的关系**
    ``tests/test_agent3_name_matching.py::test_inv_prefix_supports_cbx_first_labels``
    覆盖 token 位置（前置与后置），本用例覆盖分隔符形态；``tests/test_agent3_geometry.py``
    覆盖上层 INV 归属。分隔符容错只在本用例被覆盖。

    **5. 何时更新或删除**
    出现新的分隔符或新的模板时补样例，并保持"标点不得隐藏设备 token"的表达；删除
    须把该约定迁移到替代实现，否则部分图纸会重新整页失去 INV 归属。
    """

    # Real drawings print CBX/LBD followed by whatever separator the CAD
    # template uses; the token must not disappear behind "." or "/".
    assert _extract_inv_prefix("INV1103-CBX.22") == "INV 1103"
    assert _extract_inv_prefix("INV1103-CBX/22") == "INV 1103"
    assert _extract_inv_prefix("-CBX. INV11A101 01") == "INV 11A101"


def test_ocr_quality_prefers_complete_names_over_noise() -> None:
    """多个方向或来源的读数中，完整成形的名称优于残缺 token 与粘连噪声。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    中无服务置信度时使用的文本质量评分约定：能够解析出有效设备签名、没有多余粘连
    数字、同时含有 INV 与设备 token、信息量完整的读数，排序应高于只有残缺 token 或
    把相邻标签合并进来的噪声读数。依赖方是读取选择逻辑——它在若干读数里挑出最佳
    的一项写入 reviewed tree，也用于调试展示排序依据。

    **2. 必要性（出错时的后果）**
    选错读数会把相邻标签粘连成的名称（夹杂多余数字或说明文字）当成节点名，导致 INV
    与串数错配；这类错误在复核界面看起来像一个合法名称，不易被发现，却会让 Agent4
    的校验与统计偏离真实图纸。评分失效意味着方向投票退化为随机取一个读数。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）引入文本质量评分：Flat Fork 图纸的标签旋转、
    粘连严重，需要在没有服务置信度时有一套确定性排序挑出完整名称；本条锁定"完整
    名称优先"这一取舍。

    **4. 与其他测试的关系**
    ``tests/test_agent3_name_matching.py::test_service_confidence_is_honored_when_present``
    与 ``..._is_none_without_field`` 覆盖服务置信度通道（评分只在无置信度时兜底）；
    ``tests/test_ai_statistics_agent3_speed.py`` 只观察裁剪编码与性能，不涉及评分。
    质量评分本身只在本用例被钉住。

    **5. 何时更新或删除**
    评分维度增减或权重调整时，同步调整本用例的样例并保持"完整名称优于噪声"的意图
    表达；若改用模型打分或服务置信度代替启发式评分，应重写本用例或在替代用例中保留
    同样的取舍断言。
    """

    garbled = "-CBX-"
    merged = "01 -CBX- 03 FEEDER-11A1"
    complete = "INV11A101 -CBX-01"

    best = max((garbled, merged, complete), key=_ocr_text_quality)

    assert best == complete


class _Parsed:
    def __init__(self, raw: object) -> None:
        self.raw = raw


def test_service_confidence_is_honored_when_present() -> None:
    """OCR 服务在原始结果里给出置信度字段时，该数值被读取并用于读数排序。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/recognizer.py``
    中外部 OCR 服务置信度的解析约定：当服务返回的原始结果任意位置带有被认可的置信度
    字段（多个候选字段名之一）时，取其数值交给读取选择逻辑。依赖方是
    ``..../element_recognition/service.py``：在注入 MinerU 类 OCR 服务时，它应优先按
    服务置信度而不是启发式评分排序多个读数，并把置信度带入调试与人工复核依据。

    **2. 必要性（出错时的后果）**
    若不读取服务置信度，多方向或多来源的读数只能靠启发式评分比较，可能选到质量较低
    的读数，节点名称与串数随之偏离图纸；同时调试信息会缺少服务质量依据，人工复核更
    难判断该读数是否可信。

    **3. 回归背景**
    ``fd69c4c WIP: Agent3``（2026-08-25）引入置信度通道。当前部署的 OCR 服务实际上
    不返回该字段，因此这是面向未来字段的前向兼容约定，而不是一次已发生缺陷的修复；
    本条与该提交同批引入，属于约定护栏。

    **4. 何时更新或删除**
    新增被认可的置信度字段名，或服务改为返回结构化置信度时，同步更新本用例；若不再
    支持外部 OCR 置信度通道，删除本用例前必须确认读取选择已有等价的优先级来源，并
    把"服务质量优先于启发式评分"的约定迁移到替代用例。
    """

    parsed = _Parsed({"results": [{"text": "x", "confidence": 0.87}]})

    assert _service_ocr_confidence(parsed) == 0.87
