from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import png_bytes, sample_agent2_extraction
from count_and_design.application.ai import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics import (
    AIStatisticsStage,
    AIStatisticsWorkflow,
    Agent4ValidationService,
    FakePageClassificationProvider,
    NumStrDetail,
    reviewed_tree_to_validation_payload,
)
from count_and_design.application.ai_statistics.element_recognition import (
    Agent3Cancelled,
    Agent3ElementRecognizer,
    ArrayLayoutPageInput,
    ElementPageResult,
    ElementRecognitionRequest,
    ElementRecognitionResult,
    InvRecognitionSettings,
    NodeStringTableRow,
    PanelOrientation,
    TrackerDefinition,
    recalculate_node,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    RackingEntryDraft,
    ReviewedTree,
    RowDraft,
    TrackerQuantity,
)
from count_and_design.application.ai_statistics.element_recognition.block_diagram_table import (
    BlockDiagramTableResult,
    BlockDiagramTableRow,
)
from count_and_design.application.ai_statistics.element_recognition.geometry import (
    assign_boxes_to_nodes,
    assign_parent,
    center_to_edge_distance,
    classify_trackers,
    polarity_for_side,
    snap_positive,
)
from count_and_design.application.ai_statistics.element_recognition.service import (
    _infer_page_inv_name,
    _intersection_over_union,
    _overlapping_pairs,
    replace_table_rows_and_recalculate,
)
from count_and_design.application.ordering import natural_text_key

pytestmark = pytest.mark.integration


def _box(x1, y1, x2, y2) -> BoundingBox:
    return BoundingBox(x1, y1, x2, y2)


@pytest.mark.unit
def test_assign_parent_uses_nearest_center_for_nested_nodes() -> None:
    """嵌套或重叠的 Node 框之间，检测框必须归属中心最近的那个节点。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/geometry.py
    中"把检测框挂到哪个 Node"的判定：当一个框的中心同时落在多个 Node 框内部时，必须选
    中心距离最近的那个 Node；中心距离并列时取面积更小、也就是更内层的框。Agent3 的识别
    流程用这个判定把 Tracker 归到 Node，用户在复核界面上看到的"某节点下挂了几条 Tracker"
    就是它的结果。

    **2. 必要性（出错时的后果）**
    图纸上相邻或嵌套的 Node 框很常见（一排近邻机位，或一个大框套一个小框）。归属一旦在
    多个候选之间摇摆、或改按面积而非中心距离选择，同一条 Tracker 会被统计到相邻节点，
    用户在结构树里看到的每节点串数张冠李戴；Agent4 比对时算出的结构与 OCR 参考对不上，
    用户既定位不到问题节点，也可能按错误的节点串数继续施工。

    **3. 回归背景**
    非回归用例：本用例由 0431ca4 feat: Agent3（2026-08-19）随 Agent3 识别功能一并引入，
    此后没有针对该归属行为的缺陷修复提交，因此不带 regression 标记。

    **4. 与其他测试的关系**
    同文件的 test_boxes_outside_nodes_fall_back_to_nearest_unpaired_node_edge 覆盖中心落在
    所有 Node 之外时的边缘距离兜底；本用例覆盖中心在框内、存在多个包含候选的重叠场景。
    集成用例 test_agent3_reports_overlapping_yolo_boxes_and_marks_expected_nodes 只验证重叠
    告警落到哪个实体，不验证归属选择。tests/ 内没有其它用例直接验证该归属函数。

    **5. 何时更新或删除**
    - 更新：归属规则改变时（例如改为按最近边缘、加权评分、优先面积更小者）必须同步改写期望
      结果，并复核两个兜底用例是否仍然成立。
    - 删除：仅当该归属逻辑被整体移除或并入别处时；删除前应把"多候选时结果确定且取最近 Node"
      这条约定迁移到新的被测入口。
    """
    child = _box(40, 40, 60, 60)
    assert assign_parent(
        child,
        [("large", _box(0, 0, 100, 100)), ("small", _box(30, 30, 70, 70))],
    ) == "small"


@pytest.mark.unit
def test_boxes_outside_nodes_fall_back_to_nearest_unpaired_node_edge() -> None:
    """中心在所有 Node 之外的 Box，要按到框边缘的距离配给最近的空闲节点。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/geometry.py
    中 Box 到 Node 的分配约定：先按中心是否落在 Node 框内直接归属；落在所有 Node 之外的
    Box，再按到 Node 边缘的距离配给"尚未被占用"的最近 Node。本用例同时钉住距离数值与三个
    偏移 Box 各自的归属结果。Box 与 Node 本来是 1:1 的汇流箱对应关系，检测出的框略有偏移
    不应破坏这层对应。

    **2. 必要性（出错时的后果）**
    如果不做边缘兜底，图纸上位置略偏的 Box 会变成"未归属 Box"（unassigned_box 告警），
    用户在复核时看到一堆需要手工拖拽的红框；如果允许同一个 Node 被重复配对，两个 Box 会
    挤到最近的同一个节点上（node_has_multiple_boxes 告警），而真正对应的节点却没有汇流箱。
    两种情况都会让节点的串数位置与汇流箱数量失真，直接影响 Agent4 的结构核对与后续统计。

    **3. 回归背景**
    回归用例：对应 31f6d9a fix: 将Box匹配到最近的无Box Node（2026-09-09）。此前 Box 只按
    "中心在 Node 内"匹配，中心在框外的 Box 全部落入未归属分支；该提交补上了按最近空闲节点
    边缘的兜底，本用例是它引入的行为锁定。

    **4. 与其他测试的关系**
    同文件的 test_box_fallback_leaves_surplus_box_unassigned 覆盖 Box 多于 Node 时剩余 Box
    保持未分配；test_agent3_assigns_outside_box_to_nearest_unpaired_node 是同一约定在完整
    识别流程中的集成级验证。本用例是唯一直接断言边缘距离数值的用例。

    **5. 何时更新或删除**
    - 更新：距离度量、配对顺序或"空闲节点"的定义变化时，同步改写归属期望与距离期望；若改为
      允许一个 Node 承接多个 Box，必须先确认该业务约定是否被有意取消。
    - 删除：仅当 Box/Node 对应关系不再由几何分配决定时；删除前应把"偏移 Box 归到最近空闲
      节点且不重复占用"迁移到新的分配入口。
    """
    nodes = [
        ("left", _box(0, 0, 100, 100)),
        ("right", _box(200, 0, 300, 100)),
        ("bottom", _box(0, 200, 100, 300)),
    ]
    boxes = [
        _box(10, 10, 20, 20),
        _box(110, 40, 120, 60),
        _box(40, 160, 60, 170),
    ]

    assert center_to_edge_distance(boxes[1], nodes[0][1]) == 225.0
    assert assign_boxes_to_nodes(boxes, nodes) == (
        "left",
        "right",
        "bottom",
    )


@pytest.mark.unit
def test_box_fallback_leaves_surplus_box_unassigned() -> None:
    """Box 多于 Node 时，多出来的 Box 必须保持未分配而不是复用到已配对的节点。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/geometry.py
    同一个分配约定在"Box 比 Node 多"时的收尾行为：多出来的 Box 保持空归属，供上层报
    unassigned_box 让用户手工处理，绝不回头复用到已经配好 Box 的 Node。图纸上偶尔会出现
    重复或误检的汇流箱框。

    **2. 必要性（出错时的后果）**
    如果剩余 Box 被塞回已配对的节点，用户会在一个节点下看到多个汇流箱（触发
    node_has_multiple_boxes 误报），或者看不到真正需要处理的"未归属 Box"提示；结果是用户
    对着一张干净的图纸反复排查并不存在的重复检测，而真正的误检被悄悄吞掉。

    **3. 回归背景**
    回归用例：31f6d9a fix: 将Box匹配到最近的无Box Node（2026-09-09）随按最近空闲节点边缘
    兜底一并引入，锁定"绝不重复占用"这一半行为。

    **4. 与其他测试的关系**
    与 test_boxes_outside_nodes_fall_back_to_nearest_unpaired_node_edge 互为补充：那条验证
    空间上各归其位，本条验证数量不平衡时剩余 Box 不被强行分配。集成级
    test_agent3_assigns_outside_box_to_nearest_unpaired_node 不涉及 Box 多于 Node 的场景。

    **5. 何时更新或删除**
    - 更新：若业务上允许多个汇流箱对应同一节点，需要重写本条并同时调整 node_has_multiple_boxes
      的产品约定（该告警目前视为 warning 级别的复核项）。
    - 删除：仅当 Box 与 Node 不再由几何分配时；删除前应把"剩余 Box 保持未分配并提示"迁移到
      新入口。
    """
    assert assign_boxes_to_nodes(
        [_box(20, 20, 30, 30), _box(40, 40, 50, 50)],
        [("node", _box(0, 0, 10, 10))],
    ) == ("node", "")


@pytest.mark.unit
def test_intersection_over_union_handles_overlap_and_degenerate_boxes() -> None:
    """交并比计算要正确处理重叠与退化框，重叠配对在 30% 阈值上取严格边界。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 中
    重叠检测框告警所依赖的几何判定：两个框的重叠度按交并比计算，相切或零面积的退化框返回
    0、绝不抛异常；只有当重叠度严格大于 30% 时才配对为重叠（恰好 30% 不算）。这个阈值会
    写进用户看到的告警文案里。

    **2. 必要性（出错时的后果）**
    图纸上正常相邻的 Node/Tracker 框本来就贴得很近。如果边界判断从"严格大于"变成"大于等于"，
    或退化框触发除零异常，复核画布会把大量正常框标成红色重叠告警，用户被噪声淹没后不再
    相信标红；反过来若阈值被放宽，真正重复检测的框不报，用户会把同一台设备数两次。

    **3. 回归背景**
    回归用例：d5b54b7 fix: Overlapping recognition boxes are highlighted in red
    （2026-08-26）引入重叠检测与标红，本用例随该提交引入并锁定其数值边界。

    **4. 与其他测试的关系**
    集成用例 test_agent3_reports_overlapping_yolo_boxes_and_marks_expected_nodes 验证重叠
    告警落到哪个实体、严重级别是否为 error；tests/test_agent3_issues.py 覆盖告警的生命周期
    与文案。本用例是唯一直接钉住交并比数值与阈值边界的用例。

    **5. 何时更新或删除**
    - 更新：重叠阈值、坐标口径或退化框处理方式变化时同步改写期望；阈值调整还应同步检查
      告警文案与翻译。
    - 删除：仅当重叠检测整体移除时；删除前应把"阈值以上才标红、退化框安全"的约定迁移到新的
      重叠判定入口。
    """
    # 60 / (100 + 100 - 60) = 3/7, which is above Agent3's 30% threshold.
    assert _intersection_over_union(
        _box(0, 0, 10, 10), _box(4, 0, 14, 10)
    ) == pytest.approx(3 / 7)
    assert _intersection_over_union(
        _box(0, 0, 10, 10), _box(10, 0, 20, 10)
    ) == 0.0
    assert _intersection_over_union(
        _box(0, 0, 0, 10), _box(0, 0, 0, 10)
    ) == 0.0
    exactly_thirty_percent = [
        SimpleNamespace(box=_box(0, 0, 13, 10)),
        SimpleNamespace(box=_box(7, 0, 20, 10)),
    ]
    assert _overlapping_pairs(exactly_thirty_percent) == ()
    assert len(_overlapping_pairs(exactly_thirty_percent, threshold=0.299)) == 1


@pytest.mark.unit
def test_string_balance_assigns_short_and_long_trackers() -> None:
    """按 OCR 总串数把长短不一的 Tracker 分派到各自的串型定义。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/geometry.py
    中"按 OCR 总串数把 Tracker 分派到各 Tracker 定义"的约定：给定一组长短不一的 Tracker
    框和一个 OCR 串总数，要算出每个框属于几串的定义（如 2 串/3 串）以及各定义各有多少条；
    当 OCR 总数与框数在数学上无解时返回空。识别流程据此生成节点下的 2 N/3 P 排布。

    **2. 必要性（出错时的后果）**
    分派错误会直接写进结构树的每节点串数，用户在复核页看到的串型计数与图纸不符；Agent4
    用推导总量与 OCR 参考比对时会得到虚假差异或虚假通过，用户据此发现的"问题"根本不存在，
    或者真正错配的串数被漏掉。

    **3. 回归背景**
    回归用例：0c55a98 fix: agent3稳定性改进（2026-09-14）重做了长度分派（取代早期的 Jenks
    聚类），本用例随该提交引入并锁定新的按总数分派行为。

    **4. 与其他测试的关系**
    同文件的 test_string_balance_keeps_short_long_definition_detection_in_its_class 覆盖
    "单个框检测偏短"的鲁棒性，test_string_balance_rejects_a_total_no_counting_can_reach
    覆盖无解分支。tests/test_agent3_tracker_lengths.py 覆盖分类之后基于 INV 的 Tracker 长度
    离群检查，不覆盖分派本身。

    **5. 何时更新或删除**
    - 更新：新增 Tracker 定义类型、改变分派代价函数或返回结构时同步改写；若引入新的串型组合，
      应在本用例补充数据而不是另建同构用例。
    - 删除：仅当长度分派逻辑移除或并入别处时；删除前应把"按 OCR 总数分派且无解返回空"迁移
      到新的分派入口。
    """
    definitions = (
        TrackerDefinition("2-STR", 2),
        TrackerDefinition("3-STR", 3),
    )
    result = classify_trackers(
        [_box(0, 0, 60, 10), _box(0, 20, 90, 30)],
        5,
        definitions,
    )
    assert result is not None
    assert result.definition_indexes == (0, 1)
    assert result.counts == (1, 1)
    assert classify_trackers([_box(0, 0, 60, 10)], 7, definitions) is None


@pytest.mark.unit
def test_string_balance_keeps_short_long_definition_detection_in_its_class() -> None:
    """单条被检测得过短的框不得改变由 OCR 总数确定的串型计数。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/geometry.py
    同一条分派约定的稳健性：当 10 条 Tracker 中有一条 13 串框被检测得偏短时，必须先按 OCR
    总串数把每类框数定死为 5/5，再把这条异常框留在 13 串类里，而不是把分界线挪成 6/4。

    **2. 必要性（出错时的后果）**
    模型框长抖动是常态。如果单条框的测量偏差就能改变整体串数划分，用户会看到某台设备被判成
    多一条 9 串、少一条 13 串，节点串数统计与图纸不符；Agent4 的差异报告随之出现无意义的
    偏差，用户需要逐条人工核对本来正确的检测。

    **3. 回归背景**
    回归用例：0c55a98 fix: agent3稳定性改进（2026-09-14）把分派改为先由 OCR 总数确定各类
    数量、再按长度排序划分，正是为了消除这种单点抖动，本用例锁定该行为。

    **4. 与其他测试的关系**
    与 test_string_balance_assigns_short_and_long_trackers 使用同一被测入口但覆盖不同分支：
    那条验证常规长短分派，本条验证含离群框时计数仍由总数决定。
    test_string_balance_rejects_a_total_no_counting_can_reach 覆盖无解分支。三者不可互相替代。

    **5. 何时更新或删除**
    - 更新：若分派改为允许离群框改变类别计数（例如引入按测量值加权的方案），必须先与产品
      确认该变化是否符合"以 OCR 为准"的约定，再改写本用例。
    - 删除：仅当分派逻辑整体替换时；删除前应保留"单条检测偏差不得改变类计数"这条约定。
    """
    definitions = (
        TrackerDefinition("13-STR", 13),
        TrackerDefinition("9-STR", 9),
    )
    # Five 9-string and five 13-string Trackers where one 13-string box was
    # detected short. The OCR total still fixes the counts at 5/5, so the
    # outlier belongs to the 13-string definition instead of shifting the
    # partition to 6/4.
    result = classify_trackers(
        [_box(0, 0, 465, 10) for _ in range(5)]
        + [_box(0, 0, 562, 10)]
        + [_box(0, 0, 671, 10) for _ in range(4)],
        110,
        definitions,
    )
    assert result is not None
    assert result.counts == (5, 5)
    assert result.definition_indexes[:5] == (1, 1, 1, 1, 1)
    assert result.definition_indexes[5:] == (0, 0, 0, 0, 0)


@pytest.mark.unit
def test_string_balance_rejects_a_total_no_counting_can_reach() -> None:
    """OCR 总数与任何框数组合都对不上时必须显式失败而不是硬凑。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/geometry.py
    分派约定的失败分支：当 OCR 总串数与任何"框数×串型"的组合都对不上时，分派必须返回空，
    而不是给出一个近似方案。上层据此报 tracker_string_balance_failed 并保留原有结构。

    **2. 必要性（出错时的后果）**
    如果无解时仍然返回一个看起来合理的分配，用户会看到一组被无声编造的串数，既没有差异提示
    也没有复核标记；后续统计与施工全部建立在这个假数据上。返回空则让问题显式暴露，用户可以
    重新识别或手工修正。

    **3. 回归背景**
    回归用例：0c55a98 fix: agent3稳定性改进（2026-09-14）引入"以 OCR 总数为准、无解即失败"
    的分派，本用例锁定失败分支。

    **4. 与其他测试的关系**
    test_agent3_keeps_edited_ocr_count_and_structure_when_trackers_cannot_balance_it 覆盖
    上层如何消费这个空结果（保留编辑值并报 tracker_string_balance_failed）；本条只验证分派层
    返回空。tests/test_agent3_issues.py 覆盖该告警的显示与消除。

    **5. 何时更新或删除**
    - 更新：若产品决定在无解时给出近似建议，需要重新设计返回结构并同步上层与告警文案，本条
      随之改写。
    - 删除：仅当分派逻辑整体移除时；删除前应把"无解必须显式失败而非猜测"迁移到新入口。
    """
    definitions = (
        TrackerDefinition("13-STR", 13),
        TrackerDefinition("9-STR", 9),
    )
    boxes = [_box(0, 0, 465, 10) for _ in range(12)]
    assert classify_trackers(boxes, 99, definitions) is None


@pytest.mark.unit
def test_orientation_and_positive_snapping_are_deterministic() -> None:
    """面板朝向到 N/P 极性的映射，以及 Box 位置的半档吸附，都必须固定可复现。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/geometry.py
    中两个面向图纸语义的约定：其一，根据面板朝向（含正北/正南/正东/正西及朝向/背离汇流箱）
    与接线支架相对汇流箱的方位，判定该侧排的极性标签是 N 还是 P；其二，Box 的位置按半档
    吸附，1.49 归 1、1.5 进 2，边界取值固定。

    **2. 必要性（出错时的后果）**
    极性标签是接线施工的直接依据：判反会让整排接线极性颠倒，现场返工甚至损坏设备。位置吸附
    边界如果不确定，同一张图纸在不同时间或不同机器上会得出不同的节点位置，用户无法复现上一次
    的复核结果，Agent4 的对比也随之漂移。

    **3. 回归背景**
    回归用例：极性判定在 e9bcf8c fix: Fix polarity determination issue（2026-08-26）修正，
    东西走向在 411d8f9 fix: 支持东西走向Tracker（2026-09-09）补齐；位置吸附随
    0431ca4 feat: Agent3 引入。本用例集中锁定这些已修正的映射。

    **4. 与其他测试的关系**
    test_recalculate_node_matches_polarity_for_side 验证下游按行侧别重算时的极性；
    tests/test_agent3_issues.py 与复核界面用例覆盖的是告警与显示。本用例是唯一直接枚举全部
    面板朝向映射与吸附边界的用例。

    **5. 何时更新或删除**
    - 更新：新增面板朝向枚举值、改变吸附档位（例如改为四分之一档）或东西向参考轴时同步扩展
      期望；任何极性映射调整都必须同时更新本条与下游重算用例。
    - 删除：仅当极性判定与位置吸附被整体重写时；删除前应把朝向到极性的映射迁移到新用例。
    """
    # A bracket north of the Box faces the panel's negative pole when the
    # panel's positive pole points north, and vice versa for the south side.
    assert polarity_for_side(
        PanelOrientation.POSITIVE_NORTH,
        side_delta_u=-10,
        side_delta_y=0,
    ) == "N"
    assert polarity_for_side(
        PanelOrientation.POSITIVE_SOUTH,
        side_delta_u=-10,
        side_delta_y=0,
    ) == "P"
    assert polarity_for_side(
        PanelOrientation.POSITIVE_NORTH,
        side_delta_u=10,
        side_delta_y=0,
    ) == "P"
    assert polarity_for_side(
        PanelOrientation.POSITIVE_SOUTH,
        side_delta_u=10,
        side_delta_y=0,
    ) == "N"
    assert polarity_for_side(
        PanelOrientation.TOWARD_BOX,
        side_delta_u=10,
        side_delta_y=10,
    ) == "P"
    assert polarity_for_side(
        PanelOrientation.AWAY_FROM_BOX,
        side_delta_u=10,
        side_delta_y=10,
    ) == "N"
    assert polarity_for_side(
        PanelOrientation.POSITIVE_WEST,
        side_delta_u=-10,
        side_delta_x=-10,
        side_delta_y=0,
    ) == "N"
    assert polarity_for_side(
        PanelOrientation.POSITIVE_WEST,
        side_delta_u=10,
        side_delta_x=10,
        side_delta_y=0,
    ) == "P"
    assert polarity_for_side(
        PanelOrientation.POSITIVE_EAST,
        side_delta_u=-10,
        side_delta_x=-10,
        side_delta_y=0,
    ) == "P"
    assert polarity_for_side(
        PanelOrientation.POSITIVE_EAST,
        side_delta_u=10,
        side_delta_x=10,
        side_delta_y=0,
    ) == "N"
    assert snap_positive(1.49, 1.0) == 1.0
    assert snap_positive(1.5, 1.0) == 2.0


class _CaselessNodeYolo:
    """Three Nodes whose top-to-bottom order is not the reviewed order."""

    def detect(self, _image, *, model_type, confidence=None):
        del confidence
        if model_type == "tracker":
            detections = [
                DetectionResult("Node", 0.95, _box(10, 10, 110, 40), source="fake:tracker"),
                DetectionResult("Node", 0.94, _box(10, 60, 110, 90), source="fake:tracker"),
                DetectionResult("Node", 0.93, _box(10, 110, 110, 140), source="fake:tracker"),
            ]
        else:
            detections = []
        return SimpleNamespace(detections=detections)


class _CaselessNodeTable:
    def recognize(self, _image):
        return BlockDiagramTableResult(
            project_type="IBEX",
            equipment_family="CBX",
            string_info=(
                BlockDiagramTableRow("CBX01", 5),
                BlockDiagramTableRow("CBX10", 6),
                BlockDiagramTableRow("cbx2", 7),
            ),
        )


class _IndexedNodeOcr:
    """Answer each Node crop by its page index, so OCR order is observable."""

    _NAMES = {1: "CBX01", 2: "CBX10", 3: "cbx2"}

    def parse_file(self, _image, *, filename, **_kwargs):
        index = int(filename.rsplit("-node-", 1)[1].split(".", 1)[0])
        return SimpleNamespace(markdown=self._NAMES[index])


@pytest.mark.unit
def test_agent3_node_names_use_case_insensitive_natural_order() -> None:
    """同一 INV 下的节点名要按忽略大小写的自然顺序排列，标识保留页面顺序。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 在
    合并各页结果后对节点名的排序约定：同一 INV 下的节点必须按自然顺序、且忽略大小写排列
    （CBX01 在 cbx2 前，cbx2 在 CBX10 前），而识别标识仍保留页面上原本的自上而下顺序。
    它同时确认共享的排序助手本身给出相同次序。

    **2. 必要性（出错时的后果）**
    若退化为字典序，CBX10 会排到 cbx2 前面。用户在结构树里按图纸自上而下的顺序逐节点核对时，
    顺序对不上，需要反复上下寻找，复核成本上升且容易漏掉或错改节点；识别标识与显示顺序的
    错位还会让"点哪个节点定位到画布哪个框"的对应关系变得难以理解。

    **3. 回归背景**
    非回归用例：本用例在 fd69c4c WIP: Agent3（2026-08-25）随功能加入；它锁定的自然排序是
    产品期望行为，没有对应的缺陷修复提交，因此不带 regression 标记。

    **4. 与其他测试的关系**
    tests/test_ordering.py::test_natural_text_and_selected_slot_sorting_keep_unselected_fixed
    覆盖排序助手自身的通用行为，本用例覆盖识别器是否真的把该助手用在节点排序上，两者是上游
    助手与下游调用的关系。

    **5. 何时更新或删除**
    - 更新：若节点排序策略变化（例如改为按识别标识、按检测置信度），必须同步改写期望；大小写
      规则变化也应在此体现。
    - 删除：仅当节点不再在识别结果中排序时；删除前应把"显示按自然顺序、标识保留页面顺序"的
      约定迁移到结构树构建的新用例。
    """
    result = Agent3ElementRecognizer(
        yolo=_CaselessNodeYolo(),
        table_recognizer=_CaselessNodeTable(),
        node_ocr=_IndexedNodeOcr(),
    ).recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, png_bytes()),),
            tracker_definitions=(TrackerDefinition("2-STR", 2),),
        )
    )

    # The page presents CBX01, CBX10, cbx2 top-to-bottom; the reviewed tree
    # must reorder them naturally (2 before 10) and case-insensitively.  The
    # recognition ids keep the pre-sort page order, so dropping the
    # natural-key sort in the recognizer reorders the names and fails here.
    nodes = result.reviewed_tree.invs[0].nodes
    assert [node.name for node in nodes] == ["CBX01", "cbx2", "CBX10"]
    assert [node.recognition_id for node in nodes] == [
        "p7:node:1",
        "p7:node:3",
        "p7:node:2",
    ]
    # Supplement: the shared helper alone produces the same ordering.
    assert sorted(["CBX10", "cbx2", "CBX01"], key=natural_text_key) == [
        "CBX01",
        "cbx2",
        "CBX10",
    ]


class _FakeYolo:
    def detect(self, _image, *, model_type, confidence=None):
        del confidence
        if model_type == "tracker":
            detections = [
                DetectionResult("Node", 0.95, _box(0, 0, 400, 300), source="fake:tracker"),
                DetectionResult("Tracker", 0.90, _box(60, 90, 120, 110), source="fake:tracker"),
                DetectionResult("Tracker", 0.91, _box(250, 90, 340, 110), source="fake:tracker"),
            ]
        else:
            detections = [
                DetectionResult("Box", 0.92, _box(190, 85, 210, 115), source="fake:box")
            ]
        return SimpleNamespace(detections=detections)


class _FakeTable:
    def recognize(self, _image):
        return BlockDiagramTableResult(
            project_type="IBEX",
            equipment_family="CBX",
            string_info=(BlockDiagramTableRow("CBX01", 5),),
            strategy="yolo_glm",
            table_bbox=BoundingBox(0.1, 0.2, 0.9, 0.8),
            raw_output={"table_bbox_source": "yolo"},
        )


class _FakeOcr:
    def parse_file(self, *_args, **_kwargs):
        return SimpleNamespace(markdown="INV 1001-CBX01")


def test_agent3_emits_one_matchline_issue_per_page_and_keeps_other_pages_usable():
    class MatchlineYolo(_FakeYolo):
        model_types = ("tracker", "box", "matchline")

        def detect(self, image, *, model_type, confidence=None):
            if model_type != "matchline":
                return super().detect(image, model_type=model_type, confidence=confidence)
            pixel = image.getpixel((0, 0))
            if pixel == (0, 0, 0):
                raise RuntimeError("model unavailable")
            detections = [
                DetectionResult("matchline", 0.75, _box(50, 10, 60, 250)),
                DetectionResult("matchline", 0.90, _box(300, 10, 310, 250)),
            ] if pixel == (255, 0, 0) else []
            return SimpleNamespace(detections=detections)

    recognizer = Agent3ElementRecognizer(
        yolo=MatchlineYolo(), table_recognizer=_FakeTable(), node_ocr=_FakeOcr(),
        detect_max_side=400,
    )
    result = recognizer.recognize(ElementRecognitionRequest(
        pages=tuple(
            ArrayLayoutPageInput(number, png_bytes(800, 600, color))
            for number, color in enumerate(("red", "white", "black"), start=1)
        ),
        tracker_definitions=(TrackerDefinition("2-STR", 2), TrackerDefinition("3-STR", 3)),
        default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
    ))

    found, failure = [issue for issue in result.all_issues if issue.code.startswith("matchline_")]
    assert found.code == "matchline_detected" and found.page_number == 1
    assert found.bbox == _box(600, 20, 620, 500)
    assert found.params["count"] == 2
    assert [
        (d.entity_id, d.bbox, d.confidence)
        for page in result.pages for d in page.detections if d.kind == "Matchline"
    ] == [
        ("p1:matchline:1", _box(100, 20, 120, 500), 0.75),
        ("p1:matchline:2", _box(600, 20, 620, 500), 0.90),
    ]
    assert failure.code == "matchline_detection_failed" and failure.page_number == 3
    assert failure.params["detail"] == "model unavailable"
    assert all(inv.nodes for inv in result.reviewed_tree.invs)


class _SingleVerticalRowYolo:
    def __init__(self, *, box_x1: float = 9.3, box_x2: float = 25.3) -> None:
        self._box_x1 = box_x1
        self._box_x2 = box_x2

    def detect(self, _image, *, model_type, confidence=None):
        del confidence
        if model_type == "tracker":
            detections = [
                DetectionResult("Node", 0.95, _box(0, 0, 50, 1400), source="fake:tracker"),
                DetectionResult(
                    "Tracker",
                    0.90,
                    _box(10.0, 50.0, 26.0, 612.25),
                    source="fake:tracker",
                ),
                DetectionResult(
                    "Tracker",
                    0.91,
                    _box(9.9, 650.0, 25.9, 1212.1),
                    source="fake:tracker",
                ),
            ]
        else:
            detections = [
                DetectionResult(
                    "Box",
                    0.92,
                    _box(self._box_x1, 10, self._box_x2, 30),
                    source="fake:box",
                )
            ]
        return SimpleNamespace(detections=detections)


class _OverlappingYolo:
    def detect(self, _image, *, model_type, confidence=None):
        del confidence
        if model_type == "tracker":
            detections = [
                DetectionResult("Node", 0.95, _box(0, 0, 220, 200), source="fake:tracker"),
                DetectionResult("Node", 0.94, _box(100, 0, 320, 200), source="fake:tracker"),
                DetectionResult("Tracker", 0.90, _box(10, 50, 110, 70), source="fake:tracker"),
                DetectionResult("Tracker", 0.91, _box(50, 50, 150, 70), source="fake:tracker"),
            ]
        else:
            detections = [
                DetectionResult("Box", 0.92, _box(20, 80, 40, 100), source="fake:box")
            ]
        return SimpleNamespace(detections=detections)


class _MultipleBoxesYolo(_FakeYolo):
    def detect(self, image, *, model_type, confidence=None):
        result = super().detect(
            image,
            model_type=model_type,
            confidence=confidence,
        )
        if model_type == "box":
            result.detections.append(
                DetectionResult(
                    "Box",
                    0.91,
                    _box(215, 85, 235, 115),
                    source="fake:box",
                )
            )
        return result


class _OutsideBoxesYolo(_FakeYolo):
    def detect(self, _image, *, model_type, confidence=None):
        del confidence
        if model_type == "tracker":
            detections = [
                DetectionResult(
                    "Node",
                    0.95,
                    _box(0, 0, 100, 100),
                    source="fake:tracker",
                ),
                DetectionResult(
                    "Node",
                    0.94,
                    _box(200, 0, 300, 100),
                    source="fake:tracker",
                ),
            ]
        else:
            detections = [
                DetectionResult(
                    "Box",
                    0.92,
                    _box(10, 10, 20, 20),
                    source="fake:box",
                ),
                DetectionResult(
                    "Box",
                    0.91,
                    _box(110, 40, 120, 60),
                    source="fake:box",
                ),
            ]
        return SimpleNamespace(detections=detections)


class _EastWestRowsYolo:
    def detect(self, _image, *, model_type, confidence=None):
        del confidence
        if model_type == "tracker":
            # Deliberately return south, north, then middle. Row numbering must
            # use absolute page y instead of detector order.
            detections = [
                DetectionResult("Node", 0.95, _box(0, 0, 320, 300), source="fake:tracker"),
                DetectionResult("Tracker", 0.90, _box(20, 240, 120, 260), source="fake:tracker"),
                DetectionResult("Tracker", 0.90, _box(180, 240, 280, 260), source="fake:tracker"),
                DetectionResult("Tracker", 0.90, _box(20, 40, 120, 60), source="fake:tracker"),
                DetectionResult("Tracker", 0.90, _box(180, 40, 280, 60), source="fake:tracker"),
                DetectionResult("Tracker", 0.90, _box(20, 140, 120, 160), source="fake:tracker"),
                DetectionResult("Tracker", 0.90, _box(180, 140, 280, 160), source="fake:tracker"),
            ]
        else:
            detections = [
                DetectionResult("Box", 0.92, _box(140, 190, 160, 210), source="fake:box")
            ]
        return SimpleNamespace(detections=detections)


class _EastWestRowsTable:
    def recognize(self, _image):
        return BlockDiagramTableResult(
            project_type="IBEX",
            equipment_family="CBX",
            string_info=(BlockDiagramTableRow("CBX01", 6),),
        )


@pytest.mark.integration
def test_agent3_builds_reviewed_tree_and_traceable_page_result() -> None:
    """一次识别要同时产出可复核结构树、可溯源页面结果与正确的进度上报。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 识别
    流程的端到端组装约定：一次识别要产出可复核的结构树（INV 名、节点名、OCR 串数及是否有该
    参考、Tracker 类型计数、每行 N/P 标签与长度标签、Box 位置）、带溯源的页面结果（检测数量、
    表格行、表格区域及其来源）、与 Agent2 名单的匹配结果，以及按页数×5 上报的进度回调；改表
    后重算要更新 OCR 参考并只保留仍能平衡的 Tracker 计数。

    **2. 必要性（出错时的后果）**
    这是识别数据进入复核树与 Agent4 校验的唯一主通道。任一字段丢失或错位——例如表格行没带上、
    Box 位置没写回、进度总数不对——用户要么在界面上看到空白或错位的节点，要么看到进度永远走
    不完，最终核对结果与实际图纸不符。

    **3. 回归背景**
    非回归用例：本用例由 0431ca4 feat: Agent3（2026-08-19）随 Agent3 识别功能引入，属于主流程
    的首个端到端锁定，没有对应的缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_agent3_debug_export.py 覆盖识别中间结果的调试导出，
    tests/test_agent3_name_matching.py 覆盖节点名到表格行的匹配细节，
    tests/test_agent3_tracker_lengths.py 覆盖长度离群告警；本用例覆盖面最广但每项断言较浅，是
    主流程的冒烟与溯源保护。

    **5. 何时更新或删除**
    - 更新：识别结果的对外字段、进度计数口径或与 Agent2 名单的匹配字段变化时同步改写；新增
      派生的用户可见总量应加在本用例中。
    - 删除：仅当识别入口被整体替换时；删除前应把"结构树字段齐全且可溯源"的约定迁移到新入口的
      端到端用例。
    """
    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    progress = []
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, png_bytes()),),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2, panel_label="Panel A"),
                TrackerDefinition("3-STR", 3, panel_label="Panel B"),
            ),
            expected_inv_names=("1001",),
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        ),
        on_progress=lambda completed, total: progress.append((completed, total)),
    )

    assert result.equipment_family == "CBX"
    assert result.reviewed_tree.project_type == "IBEX"
    assert [item.name for item in result.reviewed_tree.length_identifiers] == [
        "str_a",
        "str_b",
    ]
    inv = result.reviewed_tree.invs[0]
    node = inv.nodes[0]
    assert inv.name == "INV 1001"
    assert (
        result.inv_name_matches[0].agent2_name,
        result.inv_name_matches[0].agent3_name,
    ) == ("1001", "INV 1001")
    assert inv.page == 7
    assert node.name == "CBX01"
    assert node.ocr_string_count == 5
    assert node.has_ocr_string_count is True
    assert [(item.tracker_type, item.tracker_count) for item in node.tracker_counts] == [
        ("2-STR", 1),
        ("3-STR", 1),
    ]
    assert [entry.rackings for entry in node.rows[0].racking_entries] == [
        "2 N",
        "3 P",
    ]
    assert [entry.length_str for entry in node.rows[0].racking_entries] == [
        "2str_a",
        "1str_b",
    ]
    assert node.special_row == 1.0
    assert len(result.pages[0].detections) == 4
    assert result.pages[0].table_rows == (NodeStringTableRow("CBX01", 5),)
    assert result.pages[0].table_bbox == BoundingBox(40, 60, 360, 240)
    assert result.pages[0].table_bbox_source == "yolo"
    assert progress[-1] == (5, 5)

    updated = replace_table_rows_and_recalculate(
        result,
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, b""),),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2, panel_label="Panel A"),
                TrackerDefinition("3-STR", 3, panel_label="Panel B"),
            ),
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        ),
        7,
        (NodeStringTableRow("CBX01", 4),),
    )
    recalculated = updated.reviewed_tree.invs[0].nodes[0]
    assert recalculated.ocr_string_count == 4
    assert recalculated.has_ocr_string_count is True
    assert recalculated.tracker_counts == (
        TrackerQuantity("2-STR", 2),
    )


@pytest.mark.regression
@pytest.mark.parametrize(
    ("direction", "tracker_types", "rackings"),
    [
        ("P-S", ("2-STR", "3-STR"), ("2 P", "3 N")),
        ("P-N", ("1-STR", "4-STR"), ("1 N", "4 P")),
    ],
    ids=["panel-direction", "tracker-ocr-table"],
)
def test_agent2_confirm_rebuilds_rackings_from_saved_detections(
    monkeypatch, direction, tracker_types, rackings,
) -> None:
    extraction = sample_agent2_extraction()
    tracker, = extraction.tracker_ocr_fields

    def with_tracker_types(types):
        return replace(extraction, tracker_ocr_fields=(replace(
            tracker, num_str_details=tuple(NumStrDetail(code, "1") for code in types),
        ),))

    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(), table_recognizer=_FakeTable(), node_ocr=_FakeOcr(),
    )
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider(), element_recognizer=recognizer)
    workflow.load_pdf("drawing.pdf", page_count=7)
    workflow.run_page_classification()
    workflow.confirm_current_stage()
    workflow.complete_overall_site_recognition((with_tracker_types(("2-STR", "3-STR")),))
    workflow.update_overall_site_orientation("P-N")
    workflow.confirm_current_stage()
    request = workflow.element_recognition_request_metadata
    original = recognizer.recognize(replace(request, pages=(ArrayLayoutPageInput(7, png_bytes()),)))
    workflow.complete_element_recognition(original)

    forbidden = Mock(side_effect=AssertionError("Agent2 Confirm must reuse Agent3 recognition"))
    monkeypatch.setattr(recognizer, "recognize_stream", forbidden)
    workflow.set_current_stage(AIStatisticsStage.INFO_RECOGNITION.index)
    workflow.update_overall_site_review((with_tracker_types(tracker_types),), direction)
    snapshot = workflow.confirm_current_stage()
    result = snapshot.element_recognition_result
    node = snapshot.reviewed_tree.invs[0].nodes[0]

    assert snapshot.selected_stage == AIStatisticsStage.ELEMENT_RECOGNITION
    assert snapshot.reviewed_tree is result.reviewed_tree
    assert tuple(entry.rackings for entry in node.rows[0].racking_entries) == rackings
    normalized_types = tuple(code.replace("-STR", "-string") for code in tracker_types)
    assert tuple(item.tracker_type for item in node.tracker_counts) == normalized_types
    assert tuple(item.code for item in workflow.agent2_tracker_definitions) == normalized_types
    assert node.ocr_string_count == 5
    assert tuple(replace(detection, issues=()) for detection in result.pages[0].detections) == tuple(
        replace(detection, issues=()) for detection in original.pages[0].detections
    )
    assert result.pages[0].table_rows == original.pages[0].table_rows
    assert result.raw["debug_pages"] is original.raw["debug_pages"]
    forbidden.assert_not_called()

    workflow.set_current_stage(AIStatisticsStage.INFO_RECOGNITION.index)
    assert workflow.confirm_current_stage().element_recognition_result is result


def _recognize_single_vertical_row(yolo: _SingleVerticalRowYolo):
    return Agent3ElementRecognizer(
        yolo=yolo,
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    ).recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, png_bytes()),),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2),
                TrackerDefinition("3-STR", 3),
            ),
            expected_inv_names=("1001",),
        )
    )


@pytest.mark.integration
def test_agent3_keeps_edited_ocr_count_and_structure_when_trackers_cannot_balance_it() -> None:
    """改表后的串数无法被检测平衡时，保留编辑值与结构并只报警。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 中
    应用复核表格时的重算约定：用户在表格里把某节点的 OCR 串数改成一个已检测 Tracker 无法平衡
    的值时，必须保留用户编辑的 OCR 参考和原有的行结构，只新增 tracker_string_balance_failed
    告警；随后改回可平衡的值，告警要能自动消失。Agent4 应当看到"推导值 5 / OCR 参考 9 / 差 4 /
    未通过"，而不是零或通过。

    **2. 必要性（出错时的后果）**
    若重算把节点塌成 0，Agent4 会把用户的编辑报告成"整条数据丢失"，用户无法区分是识别出错
    还是自己改错，也无法得到真正的差值提示；如果告警不能随修正自动清除，用户会在已经改对之后
    仍看到红项，逐渐不再相信告警列表。

    **3. 回归背景**
    回归用例：9b1a9c6 fix: 修复修改串数后Agent4中显示为零的问题（2026-09-10）修复了改串数后
    Agent4 显示为零；更早的 21aca3d fix: 修复Agent3意外覆盖OCR串数值的问题（2026-09-10）处理
    识别期覆盖。本用例在 9b1a9c6 中引入并锁定重算路径。

    **4. 与其他测试的关系**
    tests/test_agent3_node_derived_properties.py::test_table_apply_keeps_structure_when_edited_count_cannot_balance
    覆盖界面触发路径；tests/test_agent3_issues.py::test_row_edits_add_and_clear_balance_issues_without_rewriting_ocr_reference
    覆盖告警的增删生命周期。本用例在服务层同时验证数据保留、告警与 Agent4 对比三者。

    **5. 何时更新或删除**
    - 更新：若重算策略改变（例如允许自动调整检测框计数、或改为报错阻断），必须同步改写保留值
      与告警期望，并复核 Agent4 对比断言。
    - 删除：仅当复核表格不再触发服务层重算时；删除前应把"编辑值优先、不可平衡只报警不清零"
      迁移到新的重算入口。
    """
    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, png_bytes()),),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2, panel_label="Panel A"),
                TrackerDefinition("3-STR", 3, panel_label="Panel B"),
            ),
            expected_inv_names=("1001",),
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        )
    )
    original = result.reviewed_tree.invs[0].nodes[0]
    assert original.tracker_counts == (
        TrackerQuantity("2-STR", 1),
        TrackerQuantity("3-STR", 1),
    )

    # Reviewing the table to 9 strings cannot be balanced by the two detected
    # Trackers (max 3+3). The edited OCR reference must survive and the
    # recognized structure must not collapse to an empty 0, otherwise Agent4
    # would report a lost value instead of the calculated-vs-OCR difference.
    updated = replace_table_rows_and_recalculate(
        result,
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, b""),),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2, panel_label="Panel A"),
                TrackerDefinition("3-STR", 3, panel_label="Panel B"),
            ),
            expected_inv_names=("1001",),
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        ),
        7,
        (NodeStringTableRow("CBX01", 9),),
    )
    recalculated = updated.reviewed_tree.invs[0].nodes[0]

    assert recalculated.ocr_string_count == 9
    assert recalculated.has_ocr_string_count is True
    assert recalculated.tracker_counts == original.tracker_counts
    assert recalculated.rows == original.rows
    assert any(issue.code == "tracker_string_balance_failed" for issue in updated.all_issues)
    assert "tracker_string_balance_failed" in recalculated.issues

    repaired = replace_table_rows_and_recalculate(
        updated,
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, b""),),
            tracker_definitions=(TrackerDefinition("2-STR", 2), TrackerDefinition("3-STR", 3)),
        ),
        7,
        (NodeStringTableRow("CBX01", 5),),
    )
    assert not any(issue.code == "tracker_string_balance_failed" for issue in repaired.all_issues)
    assert "tracker_string_balance_failed" not in repaired.reviewed_tree.invs[0].nodes[0].issues
    assert all("tracker_string_balance_failed" not in item.issues for item in repaired.pages[0].detections)

    report = Agent4ValidationService().validate(
        {"tracker_totals": [], "grand_total": 5},
        reviewed_tree_to_validation_payload(updated.reviewed_tree),
    )
    comparison = report.inv_comparisons[0].nodes[0]
    assert comparison.calculated_total == 5
    assert comparison.ocr_total == 9
    assert comparison.diff == 4
    assert not comparison.passed


@pytest.mark.integration
def test_agent3_table_apply_keeps_nodes_without_a_reviewed_row() -> None:
    """复核表格里没有对应行的节点，必须保持识别原样并提示名称未匹配。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 应用
    复核表格时的"只覆盖它列出的节点"约定：当复核后的表格里没有某个已识别节点的行（名称被改过
    或从未匹配上）时，该节点必须保持识别时的原样，只加 node_name_unmatched 提示，同时表格内容
    照常落到页面结果里。

    **2. 必要性（出错时的后果）**
    用户常常先在表格里改个名字。如果应用表格时把没有对应行的节点当作"未列出"而清空，用户在
    改名的瞬间就会丢掉该节点的 OCR 串数与整段行结构，且没有任何可追溯的提示；后续统计与校验
    全部基于空数据。

    **3. 回归背景**
    回归用例：9b1a9c6 fix: 修复修改串数后Agent4中显示为零的问题（2026-09-10）确立"表格只覆盖
    它列出的节点"，本用例随该提交引入。

    **4. 与其他测试的关系**
    同文件的 test_agent3_table_apply_resolves_unanchored_user_node_by_name 覆盖"用户手工新增
    的节点按名匹配到表行"；tests/test_agent3_issues.py 覆盖 node_name_unmatched 的告警生命
    周期。本用例专门覆盖"表里缺行"这一保留分支。

    **5. 何时更新或删除**
    - 更新：若产品决定表格未列出的节点应被标记为待删除或计数清零，必须先明确该业务变更，再
      改写保留断言与告警码。
    - 删除：仅当表格应用不再以行为单位覆盖节点时；删除前应把"缺行即保留原识别结果并提示"迁移
      到新入口。
    """
    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(7, png_bytes()),),
        tracker_definitions=(
            TrackerDefinition("2-STR", 2, panel_label="Panel A"),
            TrackerDefinition("3-STR", 3, panel_label="Panel B"),
        ),
        expected_inv_names=("1001",),
        default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
    )
    result = recognizer.recognize(request)
    original = result.reviewed_tree.invs[0].nodes[0]

    # The reviewed table no longer lists this Node (its row was renamed or
    # never matched). Applying the table must keep the Node exactly as
    # recognized instead of erasing its OCR count and Row structure.
    updated = replace_table_rows_and_recalculate(
        result,
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, b""),),
            tracker_definitions=request.tracker_definitions,
            expected_inv_names=("1001",),
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        ),
        7,
        (NodeStringTableRow("CBX99", 4),),
    )

    revised = updated.reviewed_tree.invs[0].nodes[0]
    assert replace(revised, issues=original.issues, annotations=original.annotations) == original
    assert "node_name_unmatched" in revised.issues
    assert any(issue.code == "node_name_unmatched" for issue in updated.all_issues)
    assert updated.pages[0].table_rows == (NodeStringTableRow("CBX99", 4),)


@pytest.mark.integration
def test_agent3_table_apply_resolves_unanchored_user_node_by_name() -> None:
    """用户手工新增、没有页面锚点的节点，要按名称从复核表格取得 OCR 参考。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 对
    "无页面锚点的用户节点"的处理约定：用户手工新增或粘贴的节点没有检测框、没有页码，应用复核
    表格时只能按名称匹配到对应的表行，并把该行的串数写入它的 OCR 参考；其余行结构、Tracker
    计数保持用户所填。

    **2. 必要性（出错时的后果）**
    这类节点是用户为漏检设备补的。如果匹配不上，Agent4 的"布局 OCR"单元格会一直为空，用户以为
    自己填的节点没生效，进而重复添加或误删；统计导出会出现该节点无参考值的空行，下游核对无法
    完成。

    **3. 回归背景**
    回归用例：ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题（2026-09-20）补齐了无锚点
    节点按名解析表行、让 Agent4 拿到 OCR 参考，本用例随该提交引入。

    **4. 与其他测试的关系**
    tests/test_agent3_node_derived_properties.py::test_table_review_updates_ocr_reference_for_node_without_detection
    与 test_unanchored_node_rename_resolves_unique_table_count 覆盖界面上的等价路径（含名称
    不唯一时必须放弃匹配）。本用例在服务层直接构造无锚点节点，覆盖最纯粹的输入形态。

    **5. 何时更新或删除**
    - 更新：若手工节点的标识方式变化（例如引入稳定标识而非按名匹配），或表格应用改为要求唯一
      名称，需同步改写期望与不唯一分支。
    - 删除：仅当用户节点不再通过表格获得 OCR 参考时；删除前应把"无锚点节点按名取表值以便
      Agent4 比对"迁移到新入口。
    """
    # A Node the user created for a missed YOLO detection has no page anchor
    # (no detection, no page number). The reviewed table being applied is its
    # only OCR context, so the matching row must set its OCR count; otherwise
    # Agent4's Layout OCR cell stays empty.
    manual = NodeDraft(
        name="CBX07",
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(RackingEntryDraft(rackings="2 P"),),
            ),
        ),
        tracker_counts=(TrackerQuantity("2-STR", 1),),
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=7, nodes=(manual,)),),
        ),
        pages=(ElementPageResult(7, "INV1", 100, 100),),
    )

    updated = replace_table_rows_and_recalculate(
        result,
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, b""),),
            tracker_definitions=(TrackerDefinition("2-STR", 2),),
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        ),
        7,
        (NodeStringTableRow("CBX07", 54),),
    )

    node = updated.reviewed_tree.invs[0].nodes[0]
    assert node.name == "CBX07"
    assert node.ocr_string_count == 54
    assert node.has_ocr_string_count is True
    assert node.rows == manual.rows
    assert node.tracker_counts == manual.tracker_counts


@pytest.mark.integration
def test_single_vertical_row_ignores_subpixel_box_alignment_jitter() -> None:
    """单行时无行距可测，位置固定取首行，亚像素抖动不得触发告警。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 在
    "只有一个 Row"时的位置计算约定：单行无法测出行距，Box 位置固定为 1（即第一行），并且
    轻微到亚像素级的框错位不得触发 single_row_box_position_ambiguous 告警；方向应被识别为
    纵向。

    **2. 必要性（出错时的后果）**
    单串或单行的汇流箱在图纸中很常见。若把模型框的一点抖动放大成半档偏移，大量正常节点会被
    标红要求复核，用户面对满屏红框后不再逐条处理，真正的异常反而被忽略。

    **3. 回归背景**
    回归用例：cc867cb fix: 修复单Row的Box位置计算（2026-09-04）改变了单行的位置算法——此前
    把 1 像素的兜底行距当真实行距，导致抖动被放大为半个档位，本用例锁定修复后的行为。

    **4. 与其他测试的关系**
    与 test_single_row_flags_box_offset_that_cannot_be_scaled_without_pitch 是孪生用例：本条
    验证轻微错位不报，那条验证明显偏离仍要报。
    tests/test_agent3_issues.py::test_special_row_edit_only_resolves_position_ambiguity 覆盖
    用户手工改位置后告警消除。

    **5. 何时更新或删除**
    - 更新：若单行的位置推导改为利用表格或其他尺度信息，需重新定义"轻微错位"的容差并同步更新
      两条孪生用例。
    - 删除：仅当单行位置不再由服务层自动计算时；删除前应把"无行距不放大抖动、位置取首行"迁移
      到新入口。
    """
    result = _recognize_single_vertical_row(_SingleVerticalRowYolo())

    node = result.reviewed_tree.invs[0].nodes[0]
    assert [(row.name, row.direction) for row in node.rows] == [("Row1", "y")]
    assert node.special_row == 1.0
    assert not any(
        issue.code == "single_row_box_position_ambiguous"
        for issue in result.pages[0].issues
    )


@pytest.mark.integration
def test_single_row_flags_box_offset_that_cannot_be_scaled_without_pitch() -> None:
    """单行且 Box 明显偏离时，仍须告警提示人工确认位置。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 单行
    位置约定的告警侧：当 Box 明显偏离唯一那一行、又没有行距可用来换算位置时，位置仍取 1，但
    必须报出 single_row_box_position_ambiguous 并把告警挂到该节点，提示用户人工确认。

    **2. 必要性（出错时的后果）**
    如果无论偏多远都静默按第一行处理，用户会以为位置已确定，而实际汇流箱可能对应的是另一行
    （图纸上漏检或错检了 Tracker）；按错误位置生成的标签会误导接线。显式告警让用户在复核阶段
    就能发现。

    **3. 回归背景**
    回归用例：cc867cb fix: 修复单Row的Box位置计算（2026-09-04）在固定位置的同时保留了"明显
    偏离仍告警"的分支，本用例锁定该分支。

    **4. 与其他测试的关系**
    与 test_single_vertical_row_ignores_subpixel_box_alignment_jitter 共用同一构造但期望相反，
    二者必须成对存在才能界定容差边界；
    tests/test_agent3_issues.py::test_special_row_edit_only_resolves_position_ambiguity 覆盖
    告警消除。

    **5. 何时更新或删除**
    - 更新：容差算法变化时必须同时调整两条孪生用例，避免出现"都通过但边界无人界定"的空档。
    - 删除：仅当单行位置不再自动计算或不再需要人工确认时；删除前应把"明显偏离必须提示复核"
      迁移到新入口。
    """
    result = _recognize_single_vertical_row(
        _SingleVerticalRowYolo(box_x1=32.0, box_x2=48.0)
    )

    node = result.reviewed_tree.invs[0].nodes[0]
    assert node.special_row == 1.0
    assert any(
        issue.code == "single_row_box_position_ambiguous"
        and issue.entity_id == node.recognition_id
        for issue in result.pages[0].issues
    )


@pytest.mark.integration
def test_east_west_trackers_number_rows_north_to_south_and_align_box() -> None:
    """东西走向的 Tracker 按页面绝对纵坐标从北到南编号，并把 Box 对齐到中间行。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/geometry.py 的
    Row 分组约定在东西走向 Tracker 上的表现：Tracker 长边为东西向时，行应按页面绝对纵坐标
    从北到南编号 Row1→Row3，与检测器返回顺序无关；每行两端各一条、极性相反，Box 的位置应
    落在中间（2.5）。

    **2. 必要性（出错时的后果）**
    检测返回顺序并不保证与图纸上下一致。如果按检测顺序编号，行号在图纸上会上下颠倒，用户按
    行号对照左右两端的接线时会接错排；Box 位置算错则会把汇流箱定位到错误的行区间。

    **3. 回归背景**
    回归用例：411d8f9 fix: 支持东西走向Tracker（2026-09-09）新增东西走向的行分组与极性支持，
    本用例随该提交引入。

    **4. 与其他测试的关系**
    同文件的 test_orientation_and_positive_snapping_are_deterministic 覆盖东西朝向的极性映射，
    test_recalculate_node_matches_polarity_for_side 覆盖下游重算；本用例覆盖行编号与 Box 位置
    这一几何组合，是唯一覆盖东西向 Row 分组结果的用例。

    **5. 何时更新或删除**
    - 更新：行分组的轴向判定、编号起点或 Box 位置吸附档位变化时同步改写期望；新增其它走向
      （如斜向板）应在本用例按参数扩展。
    - 删除：仅当行分组不再在识别期产生用户可见的 Row 编号时；删除前应把"按页面绝对坐标从北到
      南编号"迁移到新入口。
    """
    result = Agent3ElementRecognizer(
        yolo=_EastWestRowsYolo(),
        table_recognizer=_EastWestRowsTable(),
        node_ocr=_FakeOcr(),
    ).recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, png_bytes()),),
            tracker_definitions=(TrackerDefinition("1-STR", 1),),
            expected_inv_names=("1001",),
            default_panel_orientation=PanelOrientation.POSITIVE_WEST,
        )
    )

    node = result.reviewed_tree.invs[0].nodes[0]
    assert [(row.name, row.direction) for row in node.rows] == [
        ("Row1", "x"),
        ("Row2", "x"),
        ("Row3", "x"),
    ]
    assert [row.source.bbox.y1 for row in node.rows] == [40, 140, 240]
    assert node.special_row == 2.5
    assert [
        [entry.rackings for entry in row.racking_entries]
        for row in node.rows
    ] == [["1 N", "1 P"]] * 3


@pytest.mark.integration
def test_agent3_reports_overlapping_yolo_boxes_and_marks_expected_nodes() -> None:
    """重叠的 Node/Tracker 框要报 error 级告警，并挂到画布上应当标红的实体。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 的重叠
    告警归属约定：重叠的 Node 框产生 overlapping_node_boxes、重叠的 Tracker 框产生
    overlapping_tracker_boxes，且二者严重级别为 error；Tracker 相互重叠时告警应落在它们所属
    的 Node 上，Tracker 自身不标，以便复核画布把该节点画红并能从问题列表跳转过去。

    **2. 必要性（出错时的后果）**
    重叠意味着模型在同一位置重复检出同一设备。若告警级别不是 error，画布不标红，用户会漏掉
    重复计数；若告警挂在 Tracker 而非所属 Node 上，用户在画布上点开的框与问题列表指向的对象
    不一致，无法定位到需要合并或删除的那一项。

    **3. 回归背景**
    回归用例：d5b54b7 fix: Overlapping recognition boxes are highlighted in red
    （2026-08-26）引入重叠标红与实体归属，本用例随该提交引入。

    **4. 与其他测试的关系**
    test_intersection_over_union_handles_overlap_and_degenerate_boxes 覆盖底层交并比与阈值；
    tests/test_agent3_issues.py 覆盖告警的显示与消隐。本用例是唯一验证"告警挂到哪个实体"的
    用例。

    **5. 何时更新或删除**
    - 更新：告警归属规则（例如改为同时标注双方）、级别或告警码变化时同步改写；画布的红框策略
      改变也应复核本条。
    - 删除：仅当重叠检测被移除时；删除前应把"重叠必须 error 且落在所属 Node"迁移到新的告警
      契约。
    """
    recognizer = Agent3ElementRecognizer(
        yolo=_OverlappingYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, png_bytes()),),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2),
                TrackerDefinition("3-STR", 3),
            ),
            expected_inv_names=("INV 1001",),
        )
    )

    page = result.pages[0]
    overlap_issues = [
        issue
        for issue in page.issues
        if issue.code in {"overlapping_node_boxes", "overlapping_tracker_boxes"}
    ]
    assert overlap_issues
    assert all(issue.level.value == "review_finding" for issue in overlap_issues)

    detections = {item.entity_id: item for item in page.detections}
    # Both overlapping Node boxes are red; the overlapping Tracker pair is
    # assigned to Node 1, so that Node (rather than the Tracker boxes) carries
    # the Tracker-overlap issue used by DetectionCanvas.
    assert "overlapping_node_boxes" in detections["p7:node:1"].issues
    assert "overlapping_node_boxes" in detections["p7:node:2"].issues
    assert "overlapping_tracker_boxes" in detections["p7:node:1"].issues
    assert "overlapping_tracker_boxes" not in detections["p7:tracker:1"].issues
    assert "overlapping_tracker_boxes" not in detections["p7:tracker:2"].issues


@pytest.mark.integration
def test_agent3_warns_on_node_when_multiple_boxes_are_assigned() -> None:
    """一个 Node 被分配多个 Box 时，在该节点上保留 warning 级告警。

    按 v1.1 已确认的产品规则，多 Box 作为待复核的警告处理，不要求节点标红。
    告警必须归属 Node，并保留在其检测对象的问题引用中，不重复挂到 Box 上。
    """
    recognizer = Agent3ElementRecognizer(
        yolo=_MultipleBoxesYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, png_bytes()),),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2),
                TrackerDefinition("3-STR", 3),
            ),
            expected_inv_names=("INV 1001",),
        )
    )

    issue = next(
        item
        for item in result.pages[0].issues
        if item.code == "node_has_multiple_boxes"
    )
    assert issue.level.value == "review_finding"
    assert issue.entity_id == "p7:node:1"

    detections = {
        item.entity_id: item for item in result.pages[0].detections
    }
    assert "node_has_multiple_boxes" in detections["p7:node:1"].issues
    assert "node_has_multiple_boxes" not in detections["p7:box:1"].issues
    assert "node_has_multiple_boxes" not in detections["p7:box:2"].issues


@pytest.mark.integration
def test_agent3_assigns_outside_box_to_nearest_unpaired_node() -> None:
    """识别流程要把框外的 Box 配到最近空闲节点，且不报未归属。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 在完整
    识别流程中对"偏移 Box"的归属约定：两个 Node 各自配到一个中心在其框外的 Box，且不产生
    unassigned_box 告警。这是几何分配约定在页面结果上的落地。

    **2. 必要性（出错时的后果）**
    这是用户实际看到的页面检测归属。若集成路径没有接上边缘兜底，偏移 Box 会在复核界面上全部
    显示为未归属，用户需要手工拖拽每个框；若归属串位，用户会把一个汇流箱的串数算到相邻节点。

    **3. 回归背景**
    回归用例：31f6d9a fix: 将Box匹配到最近的无Box Node（2026-09-09）引入按最近空闲节点边缘
    兜底；本用例是它在识别流程中的集成验证。

    **4. 与其他测试的关系**
    test_boxes_outside_nodes_fall_back_to_nearest_unpaired_node_edge 与
    test_box_fallback_leaves_surplus_box_unassigned 在单元层验证同一约定（含距离与数量不平衡）；
    本用例只验证在页面结果上的归属与告警，是下游集成那一环。

    **5. 何时更新或删除**
    - 更新：若页面结果的检测归属改由别的组件决定，或告警码变化，需同步改写。
    - 删除：仅当识别流程不再输出父子归属时；删除前应保留单元层用例作为约定的最小保护。
    """
    recognizer = Agent3ElementRecognizer(
        yolo=_OutsideBoxesYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(7, png_bytes()),),
            tracker_definitions=(TrackerDefinition("2-STR", 2),),
        )
    )

    boxes = [
        item
        for item in result.pages[0].detections
        if item.kind == "Box"
    ]
    assert [item.parent_id for item in boxes] == [
        "p7:node:1",
        "p7:node:2",
    ]
    assert not any(
        issue.code == "unassigned_box"
        for issue in result.pages[0].issues
    )


@pytest.mark.integration
def test_agent3_keeps_same_named_inv_pages_separate_in_stable_order() -> None:
    """同名页保留独立 INV 和节点，并对每个冲突分支报告错误。"""
    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    progress = []
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(
                ArrayLayoutPageInput(9, png_bytes()),
                ArrayLayoutPageInput(3, png_bytes()),
            ),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2, panel_label="A"),
                TrackerDefinition("3-STR", 3, panel_label="B"),
            ),
            expected_inv_names=("INV 1001",),
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
        ),
        on_progress=lambda completed, total: progress.append((completed, total)),
    )

    assert [page.page_number for page in result.pages] == [3, 9]
    invs = result.reviewed_tree.invs
    assert [inv.page for inv in invs] == [3, 9]
    assert [inv.recognition_id for inv in invs] == ["p3:inv", "p9:inv"]
    assert [inv.name for inv in invs] == ["INV 1001", "INV 1001"]
    assert [[node.recognition_id for node in inv.nodes] for inv in invs] == [
        ["p3:node:1"],
        ["p9:node:1"],
    ]
    for inv in invs:
        assert inv.nodes[0].source.page_number == inv.page
        assert inv.nodes[0].rows
        assert all(row.source.page_number == inv.page for row in inv.nodes[0].rows)
        assert "duplicate_inv_name" in inv.issues
    duplicates = [issue for issue in result.all_issues if issue.code == "duplicate_inv_name"]
    assert [(issue.page_number, issue.entity_id) for issue in duplicates] == [
        (3, "p3:inv"),
        (9, "p9:inv"),
    ]
    assert all(issue.level.value == "review_finding" for issue in duplicates)
    assert all(issue.params["name"] == "INV 1001" for issue in duplicates)
    assert all(
        [page.strip() for page in issue.params["pages"].split(",")] == ["3", "9"]
        for issue in duplicates
    )
    assert progress[-1] == (10, 10)


@pytest.mark.integration
@pytest.mark.parametrize(
    "page9_label, expected_page9_inv",
    [
        ("1001-CBX01", "1001"),
        ("INV1001-CBX01", "INV 1001"),
        ("INV  1001-CBX01", "INV 1001"),
    ],
)
def test_agent3_reports_duplicate_inv_identity_without_combining_pages(
    page9_label, expected_page9_inv
) -> None:
    """INV 前缀与空格差异仍算重名，页面分支保持独立。"""
    class _TwoStyleOcr:
        def parse_file(self, _image, *, filename, **_kwargs):
            page_number = int(
                filename.split("array-page-", 1)[1].split("-", 1)[0]
            )
            return SimpleNamespace(
                markdown=(
                    "INV 1001-CBX01"
                    if page_number == 3
                    else page9_label
                )
            )

    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_TwoStyleOcr(),
    )
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(
                ArrayLayoutPageInput(3, png_bytes()),
                ArrayLayoutPageInput(9, png_bytes()),
            ),
            tracker_definitions=(TrackerDefinition("2-STR", 2),),
            expected_inv_names=("1001",),
        )
    )

    invs = result.reviewed_tree.invs
    assert [inv.name for inv in invs] == ["INV 1001", expected_page9_inv]
    assert [[node.recognition_id for node in inv.nodes] for inv in invs] == [
        ["p3:node:1"],
        ["p9:node:1"],
    ]
    duplicates = [issue for issue in result.all_issues if issue.code == "duplicate_inv_name"]
    assert [(issue.page_number, issue.entity_id) for issue in duplicates] == [
        (3, "p3:inv"),
        (9, "p9:inv"),
    ]
    assert all(issue.level.value == "review_finding" for issue in duplicates)


class _FailFirstTrackerYolo(_FakeYolo):
    def __init__(self) -> None:
        self.tracker_calls = 0

    def detect(self, image, *, model_type, confidence=None):
        if model_type == "tracker":
            self.tracker_calls += 1
            if self.tracker_calls == 1:
                raise RuntimeError("temporary detector error")
        return super().detect(image, model_type=model_type, confidence=confidence)


@pytest.mark.integration
def test_agent3_preserves_partial_page_results_and_inv_overrides() -> None:
    """单页检测失败时仍要保留可用结果，并让 INV 级覆盖设置生效。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 的容错
    与覆盖约定：当某一页的 Tracker 检测抛错时，整次识别仍要产出可用结果（保留其它页的节点），
    该页记 tracker_detection_failed；同时用户在请求中给出的 INV 级覆盖设置（面板朝向、位置
    吸附步长）要生效到该 INV 的节点上。

    **2. 必要性（出错时的后果）**
    模型偶发失败不可避免。如果一次失败就让整次识别无结果，用户白等整个流程，也无法对成功的
    页面继续复核；如果 INV 覆盖被忽略，用户设置的朝向与档位不生效，节点标签会按默认值生成，
    需要逐节点手工改正。

    **3. 回归背景**
    非回归用例：本用例由 0431ca4 feat: Agent3（2026-08-19）随 Agent3 识别功能引入，锁定的是
    容错与覆盖的产品约定，没有对应的缺陷修复提交。

    **4. 何时更新或删除**
    - 更新：失败处理策略（例如改为整批中止）、覆盖设置的作用范围或字段变化时同步改写。
    - 删除：仅当识别不再容忍单页失败时；删除前应把"部分成功仍可用"迁移到新的容错契约。
    """
    recognizer = Agent3ElementRecognizer(
        yolo=_FailFirstTrackerYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    result = recognizer.recognize(
        ElementRecognitionRequest(
            pages=(
                ArrayLayoutPageInput(1, png_bytes()),
                ArrayLayoutPageInput(2, png_bytes()),
            ),
            tracker_definitions=(
                TrackerDefinition("2-STR", 2, panel_label="A"),
                TrackerDefinition("3-STR", 3, panel_label="B"),
            ),
            expected_inv_names=("1001",),
            default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
            inv_settings=(
                InvRecognitionSettings(
                    "1001",
                    PanelOrientation.AWAY_FROM_BOX,
                    0.5,
                ),
            ),
        )
    )

    assert result.has_output
    assert any(issue.code == "tracker_detection_failed" for issue in result.pages[0].issues)
    recognized_inv = next(inv for inv in result.reviewed_tree.invs if inv.name)
    assert len(recognized_inv.nodes) == 1
    node = recognized_inv.nodes[0]
    assert node.panel_orientation == PanelOrientation.AWAY_FROM_BOX.value
    assert node.offset_snap_step_strings == 0.5
    assert all(
        entry.rackings.endswith(" N")
        for row in node.rows
        for entry in row.racking_entries
    )


@pytest.mark.integration
def test_agent3_cancels_at_cooperative_checkpoint() -> None:
    """取消检查返回真时，识别必须抛出统一的取消异常并停止。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 的协作
    式取消约定：识别过程中一旦取消检查返回真，就必须抛出统一的取消异常，让调用方能够据此停止
    后台任务而不产生半成品结果。

    **2. 必要性（出错时的后果）**
    用户在识别中关闭页面或重新发起时依赖取消生效。如果取消被忽略，后台线程会继续占用模型与
    网络资源，旧任务的结果可能在新任务之后写回界面，用户会看到上一次识别的残留数据覆盖当前
    操作。

    **3. 回归背景**
    非回归用例：本用例由 0431ca4 feat: Agent3（2026-08-19）随 Agent3 识别功能引入，属于取消
    契约的初始锁定，没有对应的缺陷修复提交。

    **4. 与其他测试的关系**
    tests/test_agent3_process_cancellation.py 覆盖把识别放进独立进程后强制终止子进程的路径，
    属于进程级取消；本用例覆盖线程内协作式检查点，是更靠上游、成本更低的取消通道，二者互补。

    **5. 何时更新或删除**
    - 更新：取消检查的调用位置、异常类型或取消语义（例如允许返回部分结果）变化时同步改写。
    - 删除：仅当识别不再支持取消时；删除前应把"取消必须抛出且不产出结果"迁移到新的任务控制
      用例。
    """
    recognizer = Agent3ElementRecognizer(
        yolo=_FakeYolo(),
        table_recognizer=_FakeTable(),
        node_ocr=_FakeOcr(),
    )
    with pytest.raises(Agent3Cancelled):
        recognizer.recognize(
            ElementRecognitionRequest(
                pages=(ArrayLayoutPageInput(1, png_bytes()),),
                tracker_definitions=(TrackerDefinition("2-STR", 2),),
            ),
            is_cancelled=lambda: True,
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    (
        "node_names",
        "expected_inv_names",
        "page_number",
        "expected_name",
        "expected_candidates",
        "expected_issue_code",
    ),
    [
        pytest.param(
            ("INV1201-CBX-01", "INV 1201_LBD_02", "INV1202-CBX-03"),
            ("1201", "1202"),
            7,
            "INV 1201",
            ("INV 1201", "INV 1201", "INV 1202"),
            None,
            id="keeps-agent3-spelling-while-matching-agent2",
        ),
        pytest.param(
            # Neither Node identity is listed, so the listed-vote branch
            # cannot fire: only the fuzzy branch can keep the page name
            # without an issue (the closest listed name is 8001).
            ("INV9001-CBX-01", "INV9001-CBX-02"),
            ("8001",),
            3,
            "INV 9001",
            ("INV 9001", "INV 9001"),
            None,
            id="fuzzy-matches-the-closest-agent2-name",
        ),
        pytest.param(
            # Zero character overlap with the Agent2 list: the fuzzy branch
            # runs but finds nothing, so the page is reported instead of
            # silently joining a listed INV.
            ("INV9001-CBX-01", "INV9001-CBX-02"),
            ("XYZ",),
            3,
            "INV 9001",
            ("INV 9001", "INV 9001"),
            "inv_name_not_in_agent2",
            id="zero-overlap-name-is-reported",
        ),
        pytest.param(
            ("INV1001-CBX-01", "INV1002-CBX-02"),
            ("INV 1001", "INV 1002"),
            4,
            "",
            ("INV 1001", "INV 1002"),
            "inv_name_ambiguous",
            id="stays-unnamed-when-prefix-vote-is-tied",
        ),
        pytest.param(
            ("INV1103-CBX.22", "INV1103-CBX.21", "INV1103-CBX.07"),
            ("INV1103",),
            16,
            "INV 1103",
            ("INV 1103", "INV 1103", "INV 1103"),
            None,
            id="keeps-page-spelling-for-dotted-separators",
        ),
        pytest.param(
            # The drawing uses an equipment token this parser does not know,
            # so no prefix candidate exists.  The order-insensitive identifier
            # still has to resolve the listed INV; the reviewed list spelling
            # is kept because the page offers no complete one of its own.
            ("INV1103-PCU.22", "INV1103-PCU.21"),
            ("INV1103",),
            16,
            "INV1103",
            (),
            None,
            id="matches-agent2-identity-without-known-token",
        ),
        pytest.param(
            ("INV1103-CBX.01", "CBX9901-to-CBX9902", "INV1103-CBX.02"),
            ("INV1103",),
            16,
            "INV 1103",
            ("INV 1103", "INV 1103"),
            None,
            id="ignores-node-names-outside-the-agent2-list",
        ),
    ],
)
def test_page_inv_name_resolution(
    node_names: tuple[str, ...],
    expected_inv_names: tuple[str, ...],
    page_number: int,
    expected_name: str,
    expected_candidates: tuple[str, ...],
    expected_issue_code: str | None,
) -> None:
    """一张参数表覆盖 Agent2 权威与页面拼写两条 INV 判定分支。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 的页面
    INV 名称推断约定：Agent2 提供的 INV 名单是权威，先按名单身份（忽略分隔符与写法）对页面上的
    节点名投票——只有一个赢家时采用它，并优先保留页面自身的拼写（页面没有可解析的完整写法时用
    名单里最完整的拼写）；票数并列时报 inv_name_ambiguous 并保持未命名；名单无法匹配时再走模糊
    匹配，模糊也找不到就保留页面识别结果并报 inv_name_not_in_agent2；页面名字里完全提不出 INV
    前缀时按无名 INV 处理并报相应提示。参数表逐行标明每种组合期望的名称、候选与告警码。

    **2. 必要性（出错时的后果）**
    INV 是统计与校验的分组单位。推断错误会让节点挂到错误的 INV 下，用户看到的汇总与导出对不上
    图纸；告警缺失则让用户无从知道某页为何没有归属，只能盲猜；把没有交集的名称静默并入某个 INV
    更会制造虚假的完整结果。

    **3. 回归背景**
    本参数表由工作树整改把原先的多条用例合并而成（见 tests/AUDIT-tests.md 的合并与加固清单），
    覆盖的行为分别来自 0b71a57 WIP: Agent3（2026-08-21，多数票分支）、
    97a0e2c fix: 添加了INV名称的模糊匹配（2026-09-08，模糊分支）与
    58cf59f fix: 调整无review后的INV兜底逻辑（2026-09-21，兜底分支）。其中"零字符交集"一行
    正是根据审查结论补上的模糊分支真实入口。

    **4. 与其他测试的关系**
    tests/test_inv_name_matching.py 覆盖名单匹配函数本身（模糊算法、一对一配对）；
    tests/test_agent3_name_matching.py 覆盖节点名到表格行的匹配，是更上游的输入。本用例覆盖
    "从页面节点名推断 INV 名"的整条决策树及其告警。

    **5. 何时更新或删除**
    - 更新：INV 名单权威规则、模糊匹配或兜底逻辑变化时，逐行复核期望的名称、候选与告警；新增
      写法变体应追加参数行（含 id）而不是另建同构用例。
    - 删除：仅当 INV 名推断整体移交别处时；删除前应把"Agent2 名单优先、页面拼写次之、无匹配
      须告警"迁移到新的推断入口。
    """

    inv_name, candidates, issue = _infer_page_inv_name(
        node_names,
        expected_inv_names,
        page_number,
    )

    assert inv_name == expected_name
    assert candidates == expected_candidates
    if expected_issue_code is None:
        assert issue is None
    else:
        assert issue is not None
        assert issue.code == expected_issue_code


@pytest.mark.integration
@pytest.mark.parametrize(
    (
        "side_field",
        "side_values",
        "first_orientation",
        "second_orientation",
    ),
    [
        pytest.param(
            "north_side",
            (True, False),
            PanelOrientation.POSITIVE_NORTH,
            PanelOrientation.POSITIVE_SOUTH,
            id="north-south",
        ),
        pytest.param(
            "east_side",
            (False, True),
            PanelOrientation.POSITIVE_WEST,
            PanelOrientation.POSITIVE_EAST,
            id="east-west",
        ),
    ],
)
def test_recalculate_node_matches_polarity_for_side(
    side_field: str,
    side_values: tuple[bool, ...],
    first_orientation: PanelOrientation,
    second_orientation: PanelOrientation,
) -> None:
    """节点重算要按行侧别与面板朝向得出正确的 N/P 极性。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/element_recognition/service.py 的节点
    重算约定：根据节点行的侧别属性（北侧/南侧或东侧/西侧）与面板朝向，重算每条排的极性标签，
    且两个互补朝向得到相反的 N/P 结果。参数表同时覆盖南北与东西两组侧别。

    **2. 必要性（出错时的后果）**
    用户在界面切换面板朝向或修改行的侧别后，依赖重算刷新标签。若重算不随朝向反转，图纸上同一
    行的极性会保持旧值，用户按错误的极性接线；南北与东西若共用一套判定，东西向图纸的标签会
    整体反向。

    **3. 回归背景**
    回归用例：极性判定由 e9bcf8c fix: Fix polarity determination issue（2026-08-26）修正；东西
    侧参数由工作树整改按审查结论从原独立用例并入本参数表（原用例由
    411d8f9 fix: 支持东西走向Tracker（2026-09-09）引入）。

    **4. 与其他测试的关系**
    test_orientation_and_positive_snapping_are_deterministic 覆盖底层朝向到极性的映射本身；
    tests/test_agent3_node_derived_properties.py::test_recalculate_node_keeps_typed_polarity_for_every_orientation
    覆盖全部朝向的界面重算；本用例覆盖"按行侧别重算"这一输入通道。

    **5. 何时更新或删除**
    - 更新：新增侧别属性或面板朝向时扩展参数；极性规则调整必须同时更新底层映射用例与本用例。
    - 删除：仅当行重算不再处理极性时；删除前应把"互补朝向得到相反标签"迁移到新的重算用例。
    """
    node = NodeDraft(
        name="CBX01",
        rows=(
            RowDraft(
                name="Row1",
                racking_entries=tuple(
                    RackingEntryDraft(
                        string_pattern="8",
                        **{side_field: value},
                    )
                    for value in side_values
                ),
            ),
        ),
    )

    first = recalculate_node(node, first_orientation, 1.0)
    second = recalculate_node(node, second_orientation, 1.0)
    assert [entry.rackings for entry in first.rows[0].racking_entries] == [
        "8 N",
        "8 P",
    ]
    assert [entry.rackings for entry in second.rows[0].racking_entries] == [
        "8 P",
        "8 N",
    ]
