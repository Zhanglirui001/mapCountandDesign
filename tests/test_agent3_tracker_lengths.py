"""Tracker length anomaly checks for one INV scope."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt

from count_and_design.application.ai import BoundingBox
from count_and_design.application.ai_statistics import (
    ElementDetection,
    ElementPageResult,
    ElementRecognitionResult,
    InvDraft,
    NodeDraft,
    RecognitionIssueLevel,
    ReviewedTree,
    SourceReference,
    TrackerDefinition,
    annotate_tracker_length_outliers,
)
from count_and_design.application.ai_statistics.element_recognition.geometry import (
    TrackerLengthSample,
    check_tracker_lengths,
)
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    ElementRecognitionPage,
    _COLORS,
)


pytestmark = pytest.mark.integration


def _sample(entity_id: str, length: float, strings: int) -> TrackerLengthSample:
    return TrackerLengthSample(entity_id, BoundingBox(0, 0, length, 20), strings)


def _node(
    name: str,
    page_number: int,
    ocr_string_count: int,
    node_index: int,
) -> NodeDraft:
    return NodeDraft(
        name=name,
        ocr_string_count=ocr_string_count,
        has_ocr_string_count=True,
        recognition_id=f"p{page_number}:node:{node_index}",
        source=SourceReference(page_number=page_number, bbox=BoundingBox(0, 0, 300, 100)),
    )


def _tracker(
    page_number: int,
    index: int,
    parent_id: str,
    length: float,
) -> ElementDetection:
    return ElementDetection(
        entity_id=f"p{page_number}:tracker:{index}",
        kind="Tracker",
        confidence=0.9,
        bbox=BoundingBox(0, 0, length, 20),
        page_number=page_number,
        parent_id=parent_id,
    )


def _page(page_number: int, trackers: tuple[ElementDetection, ...]) -> ElementPageResult:
    return ElementPageResult(
        page_number=page_number,
        inv_name="INV1",
        image_width=1000,
        image_height=1000,
        detections=trackers,
    )


def _result(
    nodes: tuple[NodeDraft, ...],
    pages: tuple[ElementPageResult, ...],
) -> ElementRecognitionResult:
    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=pages[0].page_number, nodes=nodes),),
        ),
        pages=pages,
    )


DEFINITIONS = (
    TrackerDefinition("1-STR", 1),
    TrackerDefinition("2-STR", 2),
)


def test_single_string_trackers_measure_the_one_string_length() -> None:
    """单串 Tracker 的实测长度决定整个 INV 的"一串有多长"基准。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/geometry.py``
    中 ``check_tracker_lengths`` 的基准约定：同一个 INV 内所有已分类 Tracker 必须共享同
    一个"单串长度"，单串 Tracker 自身不带倍率误差，因此以它们的实测长边均值为基准，
    n 串 Tracker 的理论长度就是该基准的 n 倍；实测长度明显偏离该倍率的 Tracker 被判为
    离群。识别流程在节点分类完成后按 INV 调用它，用于发现"框长度与串型对不上"的检测。

    **2. 必要性（出错时的后果）**
    这条检查是复核页上"这个框的串型可能错了"的唯一信号。若基准被算错（例如误取所有
    Tracker 的均值，或把单串样本排除在外），用户要么在本来正常的图纸上收到大量误报、
    被迫逐个核对，要么真正错配的 Tracker 被静默放过，节点串数带着错误一路进入 Agent4
    的"计算值 vs OCR 值"对比，用户看到无法解释的差额却找不到根源。

    **3. 回归背景**
    回归用例，锁定 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    引入的修复：此前用户在 Agent3 复核页改动节点串数后，Agent3 与 Agent4 汇总的串数
    会不一致；该提交为此新增了按 INV 汇总的长度一致性检查，本文件与源文件同批引入。
    当前文件只有模块级 ``integration`` 标记，未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 覆盖上游的 Tracker 串型分派（按 OCR 总串数把框分到
    各定义），不检查长度是否合理；``tests/test_agent3_issues.py`` 覆盖问题目录与写回机制。
    整个 ``tests/`` 目录中只有本文件直接调用 ``check_tracker_lengths``，因此本用例是
    "以单串均值为基准"这条约定的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：基准口径改变时同步改写，例如改用以单串中位数，或引入跨 INV 的全局基准；
      新增串型或调整"明显偏离"的判定尺度时，应在本用例补充数据，而不是另建同构用例。
    - 删除：仅当长度一致性检查被整体移除或并入其它校验时。删除前应把"同一 INV 共享
      一个单串长度、n 串为 n 倍"这条约定迁移到新的校验入口。
    """

    check = check_tracker_lengths(
        (
            _sample("p1:tracker:1", 100, 1),
            _sample("p1:tracker:2", 102, 1),
            _sample("p1:tracker:3", 200, 2),
            _sample("p1:tracker:4", 110, 2),
        )
    )

    assert check.one_string_length == pytest.approx(101.0)
    assert [outlier.sample.entity_id for outlier in check.outliers] == [
        "p1:tracker:4"
    ]
    assert check.outliers[0].expected_length == pytest.approx(202.0)


def test_multi_string_only_inv_falls_back_to_the_median_string_length() -> None:
    """没有单串 Tracker 的 INV 改用各 Tracker 的每串长度中位数作基准。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/geometry.py``
    中 ``check_tracker_lengths`` 的兜底路径：当整个 INV 的 Tracker 都是多串（例如设备只
    用 2 串或 3 串定义，没有任何单串样本）时，取每个已分类 Tracker"实测长边除以串数"的
    中位数作为单串长度基准，使长度检查在这种 INV 上依然可用；偏离该基准倍率的 Tracker
    仍被判为离群。

    **2. 必要性（出错时的后果）**
    只装多串设备的 INV 在真实图纸中并不罕见。若没有这条兜底，这类 INV 要么完全跳过长度
    检查、错误串型无人提示，要么被拿单串公式硬套而报出无意义的离群。用户面对的是"检查
    时有时无"的不确定感：同样的错误框，在某些 INV 会被标红，在另一些 INV 则悄悄进入
    Agent4 对比，差额出现时无从判断是识别错了还是图纸本就如此。

    **3. 回归背景**
    回归用例，同 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    引入：该修复为解决复核改动后串数不同步的问题，新增了按 INV 汇总的长度检查，兜底
    口径与检查同批落地，本用例随文件引入。当前文件只有模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    同文件的 test_single_string_trackers_measure_the_one_string_length 覆盖"有单串样本"
    的主路径，本用例专门覆盖"无单串样本"的兜底，两者共同构成基准选择的完整分支；
    ``tests/test_agent3_geometry.py`` 的串型分派用例不涉及长度统计。本用例是兜底口径的
    唯一直接保护。

    **5. 何时更新或删除**
    - 更新：兜底统计量（中位数）或每串长度的定义变化时同步；若将来对无单串 INV 改用
      其它基准来源，应改写本用例的输入与期望，保留"多串 INV 也必须能检查"这条约定。
    - 删除：仅当所有 INV 都保证含单串 Tracker、兜底路径被移除时。删除前应确认没有
      图纸类型再依赖它，并把"无单串样本时不得放弃检查"迁移到主路径用例。
    """

    check = check_tracker_lengths(
        (
            _sample("p1:tracker:1", 200, 2),
            _sample("p1:tracker:2", 204, 2),
            _sample("p1:tracker:3", 300, 2),
        )
    )

    assert check.one_string_length == pytest.approx(102.0)
    assert [outlier.sample.entity_id for outlier in check.outliers] == [
        "p1:tracker:3"
    ]


def test_a_lone_classified_tracker_cannot_be_an_outlier() -> None:
    """无法建立基准时（只有一个可分类 Tracker）不得报离群。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/geometry.py``
    中 ``check_tracker_lengths`` 的下限约定：一次检查至少要两个已分类 Tracker 才谈得上
    "互相印证"，只有一个样本时返回空的单串长度且不产生任何离群；串数为 0（尚未分类）的
    Tracker 也不参与基准与判定。

    **2. 必要性（出错时的后果）**
    若在只有一个 Tracker 的 INV 上强行给出基准，画面会出现"唯一一根就被标红"的荒谬结论。
    用户没有第二个参照物可对比，只能反复重跑识别或手工忽略，白白浪费时间；久而久之用户
    对红色告警不再信任，真正需要关注的错误框也会被一并忽略。未分类 Tracker 若被当作
    离群，同样会在复核页制造无法处理的噪音。

    **3. 回归背景**
    回归用例，同 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    引入：长度检查落地时即明确"样本不足则不判定"，本用例与源文件同批引入，锁定该下限。
    当前文件只有模块级 ``integration`` 标记，未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件的 test_multi_string_only_inv_falls_back_to_the_median_string_length 覆盖
    样本足够但无单串的兜底，本用例覆盖样本不足的拒绝路径；``tests/test_agent3_geometry.py``
    的分派用例不涉及长度。本用例是该下限行为的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：若引入其它来源的基准（例如沿用同一项目内其它 INV 的单串长度），"单样本不得
      判定"的前提会改变，应同步改写并说明新的下限；调整"已分类"的定义时也要在此体现。
    - 删除：仅当检查不再依赖 INV 内样本量（例如始终由 Agent2 提供权威单串长度）时。
      删除前应把"无参照不得告警"迁移到新的基准来源用例。
    """

    check = check_tracker_lengths((_sample("p1:tracker:1", 100, 3),))

    assert check.one_string_length == 0.0
    assert check.outliers == ()


def test_annotation_flags_the_tracker_that_cannot_match_its_strings() -> None:
    """长度离群的 Tracker 要被写成一条可定位、可跳转的问题。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中 ``annotate_tracker_length_outliers`` 的对外约定：它按 INV 重新分类页面上属于各节点
    的 Tracker，把长度对不上串型的框写成一条跟踪长度离群问题，级别为警告，并带上页码、
    框所在对象与包围盒；被点名的检测框同时带上该问题代码，供预览画布着色与问题列表跳转。
    对同一结果重复标注不得叠加重复问题，放宽判定尺度后重新标注应把问题连同检测框上的
    标记一起清掉。

    **2. 必要性（出错时的后果）**
    用户只有在复核页上看到被标红的框并从问题列表点进去，才能知道"这根基材的串数可能
    识别错了"。若问题没写到检测框上，画布不会变色，用户面对一张看似正常的图纸继续往
    下游走；若重复标注会累积，用户每刷新一次就会看到同一问题出现多遍、问题计数虚高；
    若放宽尺度后旧标记清不掉，用户即使确认了某框其实没问题，也永远无法让它恢复普通
    外观，红色告警会一直留在结果里。

    **3. 回归背景**
    回归用例，锁定 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    引入的标注能力；``518920b fix: 添加issue定义文件，集中管理issue类型``（2026-09-22）
    把问题级别集中到问题目录，并为本用例补上"重复标注幂等、放宽后清理"两段断言。当前
    文件只有模块级 ``integration`` 标记，未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_issues.py`` 覆盖问题目录与通用写回机制（去重、标识稳定、级别），
    但不针对长度离群；同文件的纯检查用例只验证"谁该被判离群"，不验证问题落到结果上。
    本用例是这条问题从检查结果走到结果对象的唯一保护。

    **5. 何时更新或删除**
    - 更新：问题代码、级别、携带的定位信息或标注的幂等语义变化时同步改写；若新增可
      跳转的字段（例如同时指出所属节点），应在此补充断言而非另建用例。
    - 删除：仅当长度离群不再写回识别结果时。删除前应把"离群必须变成可定位的问题且
      可被清理"这条约定迁移到新的上报入口。
    """

    single = _node("CBX01", 1, 1, 1)
    short_pair = _node("CBX02", 1, 4, 2)
    full_pair = _node("CBX03", 1, 2, 3)
    page = _page(
        1,
        (
            _tracker(1, 1, single.recognition_id, 100.0),
            _tracker(1, 2, short_pair.recognition_id, 100.0),
            _tracker(1, 3, full_pair.recognition_id, 200.0),
            _tracker(1, 4, short_pair.recognition_id, 100.0),
        ),
    )
    annotated = annotate_tracker_length_outliers(
        _result((single, short_pair, full_pair), (page,)),
        DEFINITIONS,
    )

    issues = annotated.pages[0].issues
    assert [issue.code for issue in issues] == ["tracker_length_outlier"]
    assert issues[0].level is RecognitionIssueLevel.REVIEW_FINDING
    assert issues[0].entity_id == short_pair.recognition_id
    assert issues[0].page_number == 1
    assert issues[0].bbox == short_pair.source.bbox
    assert issues[0].params["count"] == 2
    assert issues[0].params["max_deviation"] == 0.5
    flagged = {
        detection.entity_id
        for detection in annotated.pages[0].detections
        if "tracker_length_outlier" in detection.issues
    }
    assert flagged == {"p1:tracker:2", "p1:tracker:4"}
    assert page.detections[1].issues == ()
    repeated = annotate_tracker_length_outliers(annotated, DEFINITIONS)
    assert repeated is annotated
    cleared = annotate_tracker_length_outliers(annotated, DEFINITIONS, tolerance=1.0)
    assert not cleared.all_issues
    assert all(not detection.issues for detection in cleared.pages[0].detections)


def test_annotation_keeps_a_result_without_outliers_untouched() -> None:
    """没有离群时标注必须原样返回，不产生多余的结果副本。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中 ``annotate_tracker_length_outliers`` 的"无事可做就不改动"约定：当检查没有发现任何
    离群、结果上的问题集合也无需增删时，返回传入的同一个结果对象，而不是复制一份内容
    相同的新结果。

    **2. 必要性（出错时的后果）**
    复核页在结果刷新时会比较结构树是否为同一对象，据此决定是否重建树。若每次标注都
    返回新副本，界面会把"什么都没变"误判为需要重建，用户在复核时刚展开的节点、选中的
    行、滚动到的位置以及画面的缩放都会被一并重置；用户需要反复重新找到自己正在看的
    那一行，复核效率明显下降。

    **3. 回归背景**
    回归用例，本用例随 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``
    （2026-09-20）与标注功能一同引入，锁定"无离群即原样返回"的对象保持语义。当前文件
    只有模块级 ``integration`` 标记，未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件的 test_annotation_flags_the_tracker_that_cannot_match_its_strings 覆盖"有
    离群"的写回，本用例覆盖"无离群"的直通分支；``tests/test_agent3_issues.py`` 关注
    问题本身的去重与标识，不校验返回对象是否为同一个。本用例是这条直通分支的唯一保护。

    **5. 何时更新或删除**
    - 更新：如果标注未来即使无离群也要做别的修改（例如统一补齐缺失的元信息），这条
      约定不再成立，需改写为"只在确有改动时返回新对象"，并说明界面如何避免无谓刷新。
    - 删除：仅当标注不再是识别结果进入复核页之前的一环时。删除前应把"结果未变则不
      触发界面重建"迁移到新的后处理入口。
    """

    node = _node("CBX01", 1, 2, 1)
    result = _result(
        (node,),
        (_page(1, (_tracker(1, 1, node.recognition_id, 200.0),)),),
    )

    assert annotate_tracker_length_outliers(result, DEFINITIONS) is result


def test_inv_one_string_length_spans_merged_pages() -> None:
    """同一个 INV 跨页合并后，单串长度基准必须跨页统一。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中 ``annotate_tracker_length_outliers`` 的跨页汇总约定：一个 INV 的多个页面在结构树
    里合并为同一分支，长度检查也按整个 INV 汇总——第 1 页的单串 Tracker 与第 2 页的
    多串 Tracker 共用同一个单串长度基准，问题写回它实际所在的页面。

    **2. 必要性（出错时的后果）**
    长图纸常把一个 INV 分排到多页，同一根材在页与页之间只是位置不同。若检查按页独立
    进行，第 2 页可能因为本页样本不足而无从判断，或拿本页的局部基准误判；用户最终看到
    的是"同一规格的基材，在第 1 页正常、在第 2 页被标红"的矛盾提示，无法据此决定要
    不要修改串数，也不敢再相信任何一页的告警。

    **3. 回归背景**
    回归用例，同 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    引入：该修复把长度检查定为 INV 级而非节点级或页级，本用例与源文件同批引入，锁定
    跨页共享基准的行为。当前文件只有模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 覆盖多页同 INV 的合并与页序（含名称写法差异下的
    合并用例），但只到结构树合并为止；本用例把合并延伸到长度检查，验证基准确实跨页。
    两者是上游合并与下游长度统计的分工，本用例是"跨页共享基准"的唯一保护。

    **5. 何时更新或删除**
    - 更新：若同一 INV 的合并规则或问题归属页面的规则变化，同步调整输入与期望的
      出问题页码；若将来允许同一 INV 的不同页各自成基准，必须先明确新的产品约定
      再改本用例。
    - 删除：仅当长度检查不再按 INV 汇总时。删除前应把"同 INV 跨页共享单串基准"
      迁移到新的汇总入口用例。
    """

    first = _node("CBX01", 1, 1, 1)
    second = _node("CBX02", 2, 2, 1)
    result = _result(
        (first, second),
        (
            _page(1, (_tracker(1, 1, first.recognition_id, 100.0),)),
            _page(2, (_tracker(2, 1, second.recognition_id, 100.0),)),
        ),
    )

    annotated = annotate_tracker_length_outliers(result, DEFINITIONS)

    assert annotated.pages[0].issues == ()
    assert [issue.entity_id for issue in annotated.pages[1].issues] == [
        second.recognition_id
    ]


def test_preview_canvas_paints_the_outlier_tracker_in_the_issue_color(qapp) -> None:
    """预览画布要把被标红的问题框画成问题色，并可从问题列表定位到它。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py`` 中
    预览画布与问题列表的联动：识别结果里的检测框一旦带上问题代码，画布就要用统一的问题
    色绘制该框，未带问题的同类框保持各自的类别颜色；只要结果里存在问题，问题按钮就不
    隐藏、问题列表按条数展示，选中项携带能定位到具体框的对象信息。

    **2. 必要性（出错时的后果）**
    用户在复核页判断"哪根基材识别错了"，靠的就是画布上哪个框变色，以及问题列表能不能
    把他带到那个框。若画布不给问题框换色，用户只能凭肉眼在几十个同样颜色的框里找；
    若问题列表条目不带定位信息，点击后无法选中并居中到对应框，用户最终要手动逐框比对，
    长度离群这条检查也就形同虚设。

    **3. 回归背景**
    非回归用例：画布按检测框问题着色、问题列表与按钮的显示逻辑自 ``0431ca4 feat: Agent3``
    （2026-08-19）便已存在；本用例由 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步
    问题``（2026-09-20）随长度离群检查引入，把"离群→问题代码→画布着色 + 列表定位"串成
    端到端锁定，并非针对某个缺陷的修复回归。当前文件只有模块级 ``integration`` 标记。

    **4. 何时更新或删除**
    - 更新：问题色、问题按钮显示条件或问题列表条目携带的定位字段变化时同步改写；若
      画布改为用图例或其它方式表达问题，应改写观察方式而保留"问题框在画布上可辨认且
      可从列表定位"这条约定。
    - 删除：仅当复核页不再提供预览画布或问题列表时。删除前应把该联动约定迁移到新的
      复核界面用例，不能让"识别问题必须在界面上可见可定位"随组件一起消失。
    """

    single = _node("CBX01", 1, 1, 1)
    short_pair = _node("CBX02", 1, 2, 2)
    result = _result(
        (single, short_pair),
        (
            _page(
                1,
                (
                    _tracker(1, 1, single.recognition_id, 100.0),
                    _tracker(1, 2, short_pair.recognition_id, 100.0),
                ),
            ),
        ),
    )
    annotated = annotate_tracker_length_outliers(result, DEFINITIONS)
    page = ElementRecognitionPage()
    page.set_result(annotated)
    qapp.processEvents()

    outlier = page.canvas._rects["p1:tracker:2"]
    reference = page.canvas._rects["p1:tracker:1"]
    assert outlier.pen().color() == _COLORS["issue"]
    assert reference.pen().color() == _COLORS["tracker"]
    assert not page.issues_button.isHidden()
    assert page.issues.topLevelItemCount() == 1
    assert (
        page.issues.topLevelItem(0).data(0, Qt.ItemDataRole.UserRole) == short_pair.recognition_id
    )
