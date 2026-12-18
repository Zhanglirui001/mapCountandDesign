from __future__ import annotations

from dataclasses import replace

import pytest

from count_and_design.application.ai_statistics import (
    AIStatisticsWorkflow,
    ElementRecognitionResult,
    FakePageClassificationProvider,
    InvDraft,
    NodeDraft,
    OverallSiteExtraction,
    ReviewedTree,
    inv_name_similarity,
    match_inv_names,
)

pytestmark = pytest.mark.unit


# Name matching and result serialization are pure functions; the two workflow
# tests below wire the real workflow without any GUI.


def _workflow_with_agent2_and_agent3() -> tuple[
    AIStatisticsWorkflow, ElementRecognitionResult
]:
    """Agent2 reports INV ``1201``; Agent3 named its tree ``INV1201``."""

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.complete_overall_site_recognition(
        (OverallSiteExtraction(page_number=1, inv_list=("1201",)),)
    )
    original = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1201", nodes=(NodeDraft(name="N1"),)),)
        )
    )
    workflow.complete_element_recognition(original)
    return workflow, original


@pytest.mark.unit
def test_fuzzy_matching_retains_both_original_recognition_names() -> None:
    """模糊匹配要同时保留 Agent2 与 Agent3 各自的原始名称拼写。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/inv_name_matching.py``
    中名称匹配函数的对外约定：它把两组 INV 名称按字符相似度配对，返回的每一条记录
    同时携带两侧逐字原样的名称和该对的相似度。名称允许缩写、空格或连字符差异
    （如 Agent2 的 1201 与 Agent3 的 INV1201），但关联只发生在后台，任何一侧的显示
    名称都不得被改写成另一侧的写法；相似度落在 0 到 1 之间且严格大于 0。依赖方是
    ``..../element_recognition/service.py``（用同一套匹配把 Agent3 识别出的 INV 关联
    回 Agent2 清册项，以取用该项的面板朝向与偏移设置）与
    ``..../ai_statistics/workflow.py``（维护识别结果里的后台关联）。

    **2. 必要性（出错时的后果）**
    如果匹配顺手把名称规范成统一写法，复核界面里用户看到的 INV 名称会变成 Agent2 的
    拼写，Agent3 自己的识别结论被覆盖，用户无法判断图纸上到底印的是什么；更严重的是
    按名称回写的复核结果与 Agent2 清册不再逐字一致，后续清册校验会把它们当成两个
    INV，出现虚假的缺失或多算。若相似度可以取 0，配对会退化成随便连一个，错误的 INV
    会被套用别的 INV 的面板朝向与偏移设置，串数与箱位跟着错。

    **3. 回归背景**
    非回归用例：本文件和被测源码同批由 ``97a0e2c fix: 添加了INV名称的模糊匹配``
    （2026-09-08）引入，用于把"Agent3 识别名必须改名成 Agent2 拼写"的旧行为改成
    "保留 Agent3 拼写 + 后台关联"。该提交虽带 fix: 前缀，但它是此行为的引入提交，
    没有后续针对本行为的缺陷修复；本文件也未标记 ``regression``。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py::test_agent3_builds_reviewed_tree_and_traceable_page_result``
    在整页识别的上游链路上断言同一对关联结果（输入是整页识别请求，断言止于结果
    字段）；本用例直接覆盖匹配函数本身，能独立观察到"两个原始拼写都被保留"和相似度
    取值范围这两个更细的约定。本文件的
    ``test_matching_is_one_to_one_and_takes_strongest_pairs_first`` 覆盖配对与优先级，
    本用例只覆盖保留拼写这一面。

    **5. 何时更新或删除**
    匹配的输出结构改变（例如改为只返回索引对、或增加置信度字段）时同步改写本用例；
    若产品决定复核界面统一显示 Agent2 拼写，必须先在替代用例中把"后台关联不得覆盖
    任何一侧显示名"的约定写清楚再删除本用例。仅当模糊关联功能整体下线且无下游依赖
    时才可删除。
    """

    matches = match_inv_names(
        ("1201", "West inverter abbreviated"),
        ("INV1201", "West inv abridged"),
    )

    assert [(item.agent2_name, item.agent3_name) for item in matches] == [
        ("1201", "INV1201"),
        ("West inverter abbreviated", "West inv abridged"),
    ]
    assert all(0.0 < item.similarity <= 1.0 for item in matches)


@pytest.mark.unit
def test_matching_is_one_to_one_and_takes_strongest_pairs_first() -> None:
    """配对必须一一对应，并且优先采用相似度最高的组合。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/inv_name_matching.py``
    的配对规则：每个 Agent2 名称最多配一个 Agent3 名称，反之亦然；在所有候选组合里
    按相似度从高到低取，因此精确（仅分隔符不同）的名称必须赢过分隔符不同且顺序不一的
    名称。连字符、空格等分隔符差异不影响比较，所以 INV1201 与 INV-1201 视为完全
    相似。依赖方是 Agent3 识别时的项目级设置查找与工作流的后台关联：它们需要每个
    Agent3 的 INV 稳定对应到唯一一条 Agent2 清册项。

    **2. 必要性（出错时的后果）**
    允许一对多时，一个 Agent2 清册项会被多个 Agent3 的 INV 同时认领，项目级设置
    （面板连接朝向、偏移吸附步长）被套用到错误的 INV 上，Agent4 校验也会把两个 INV
    算到同一条清册记录，统计的串数与箱位随之偏离真实图纸。不按最高相似度优先时，
    一个只是部分相似的名称可能抢走本该属于精确匹配的名称，复核结果看起来正常却对应
    到错误清册项，属于静默错配，用户只能靠逐条核对发现。

    **3. 回归背景**
    非回归用例：配对语义与测试同批由 ``97a0e2c fix: 添加了INV名称的模糊匹配``
    （2026-09-08）引入，未标记 ``regression``，也没有后续针对该语义的缺陷修复提交。

    **4. 与其他测试的关系**
    本文件 ``test_fuzzy_matching_retains_both_original_recognition_names`` 覆盖保留
    原始拼写，``test_names_without_any_shared_characters_remain_unmatched`` 覆盖零
    重叠不配对；本条覆盖"一一对应 + 最强优先"这一分配语义，是唯一直接断言该语义的
    用例。``tests/test_agent3_geometry.py`` 的端到端识别用例不构造多对多竞争场景。

    **5. 何时更新或删除**
    若改为全局最优分配（允许替换已配对的项）或允许一个名称对多个，必须重写本用例并
    新增替换后原项如何处理的断言；删除前需把"唯一占用"与"最强优先"这两条约定迁移到
    新分配算法的用例，否则重复占用清册项的错误会重新出现。
    """

    matches = match_inv_names(
        ("INV1201", "INV1202"),
        ("1202", "INV-1201"),
    )

    assert {(item.agent2_name, item.agent3_name) for item in matches} == {
        ("INV1201", "INV-1201"),
        ("INV1202", "1202"),
    }
    assert inv_name_similarity("INV1201", "INV-1201") == 1.0


@pytest.mark.unit
def test_names_without_any_shared_characters_remain_unmatched() -> None:
    """完全没有共同字符的两个名称保持未匹配，不得强行配对。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/inv_name_matching.py``
    的下界：Agent2 与 Agent3 的名称之间没有任何共同字符时相似度为 0，配对结果为空，
    不产生任何关联记录。依赖方是 Agent3 识别时的设置查找与工作流的后台关联——它们
    必须能区分"确实对应"与"无对应"，从而在无对应时回退到默认设置并让用户人工确认，
    而不是凭空指向某条清册项。

    **2. 必要性（出错时的后果）**
    若为尽量配满而把无关名称凑成一对，Agent3 的某个 INV 会被错误地关联到一张毫不
    相干的 Agent2 清册项：该项目项的面板朝向与偏移步长会写进该 INV 的节点几何，串数
    统计随之出错，而复核界面显示的对应关系看起来完整、不会提示复核。静默的假关联
    比显式的"未匹配待人工确认"更难发现，用户可能在交付后才发现归属错误。

    **3. 回归背景**
    非回归用例：下界行为与测试同批由 ``97a0e2c fix: 添加了INV名称的模糊匹配``
    （2026-09-08）引入，未标记 ``regression``，此后无针对该下界的缺陷修复提交。

    **4. 与其他测试的关系**
    本文件的 ``test_fuzzy_matching_retains_both_original_recognition_names`` 与
    ``test_matching_is_one_to_one_and_takes_strongest_pairs_first`` 都在名称可比较
    的前提下工作；本条专门钉住不可比较时的下界。``tests/test_agent3_name_matching.py``
    覆盖的是节点名与表格行的匹配，属于另一层，不经过本函数。本用例是"零重叠不关联"
    的唯一保护。

    **5. 何时更新或删除**
    若引入新的相似度度量（例如按编号规则或语义），必须重新论证"零重叠即不匹配"是否
    仍成立并同步本用例；删除前应确认下界由替代实现以等价方式保证，否则无关 INV 之间
    会重新出现假关联。
    """

    assert match_inv_names(("ABC",), ("123",)) == ()


@pytest.mark.unit
def test_result_serializes_background_matches_without_renaming_tree() -> None:
    """序列化复核结果时，复核树与后台关联各自保留自己的名称。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/contracts.py``
    中识别结果序列化的对外约定：序列化产物同时包含复核树和后台名称关联两部分，复核树
    里的 INV 名称保持用户确认后的写法不变，关联列表则逐条给出 Agent2 名称、Agent3
    名称与相似度。依赖方是读取复核结果字典的导出与诊断路径，它们据此区分"显示给用户
    的树"和"幕后的对应关系"。

    **2. 必要性（出错时的后果）**
    如果序列化时用关联结果覆盖复核树里的名称，导出的结构就被悄悄改名，任何对照该
    文件的后续处理都会看到与复核界面不一致的 INV 名称，排查时无从判断哪一侧是用户
    确认的；如果关联字段被漏掉，排查"为什么这个 INV 套用了那条设置"就失去依据，
    Agent2 与 Agent3 的对应关系只能靠人工重新比对全部清册。

    **3. 回归背景**
    非回归用例：该字段与序列化结构由 ``97a0e2c fix: 添加了INV名称的模糊匹配``
    （2026-09-08）随功能一并引入，之后没有针对序列化行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 断言识别结果对象上的关联字段，不检查字典输出；
    ``tests/test_ai_statistics_workflow.py`` 覆盖工作流快照，不覆盖这一层序列化。
    "复核树与关联在序列化产物中互不覆盖"这一约定只由本用例钉住。

    **5. 何时更新或删除**
    序列化的字段结构或复核树格式改变（例如关联改名、相似度改为字符串）时同步更新
    本用例；删除前必须确认新格式仍分别承载"用户确认的树"和"后台对应关系"，否则这条
    可追溯性约定会丢失。
    """

    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1201", nodes=(NodeDraft(name="N1"),)),)
        ),
        inv_name_matches=match_inv_names(("1201",), ("INV1201",)),
    )

    payload = result.to_dict()

    assert payload["reviewed_tree"]["invs"][0]["name"] == "INV1201"
    assert payload["inv_name_matches"][0]["agent2_name"] == "1201"
    assert payload["inv_name_matches"][0]["agent3_name"] == "INV1201"


@pytest.mark.integration
def test_workflow_refreshes_matches_after_agent3_name_review() -> None:
    """用户修改 Agent3 的 INV 名称后，工作流必须用新名称刷新后台关联。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 中提交 Agent3
    复核树的对外行为：当用户在复核阶段把某个 INV 改名（例如从 INV1201 改成
    Array-1201）并提交时，工作流保留改名后的复核树，同时立即用新的名称重新计算与
    Agent2 清册的后台关联。依赖方是 AI 统计的复核界面，它通过这条入口回写用户编辑，
    并期望随后的设置查找、清册校验和追溯信息都基于新名称。

    **2. 必要性（出错时的后果）**
    若不刷新，关联仍指向改名前的旧名称：用户明明已经把 INV 改成图纸实际写法，后续对
    该 INV 的 Agent2 设置查找与清册校验却依旧使用旧名，改名"看起来生效、实际没被
    采纳"，用户会反复修改却查不出原因；Agent4 也可能据此报出与实际不符的缺失或错配。

    **3. 回归背景**
    非回归用例：刷新逻辑与测试同批由 ``97a0e2c fix: 添加了INV名称的模糊匹配``
    （2026-09-08）引入，用于替代旧实现中"改名即覆盖为 Agent2 拼写"的做法；此后没有
    针对刷新时机的缺陷修复提交，本文件未标记 ``regression``。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py`` 覆盖复核界面如何提交改名（也走这条入口），
    但不断言关联字段；``tests/test_ai_statistics_workflow.py`` 覆盖工作流状态迁移。
    本文件 ``test_workflow_refreshes_matches_after_agent2_name_review`` 覆盖另一条输入
    通道（修改 Agent2 名称）后的刷新。Agent3 改名后关联随即刷新的约定只由本用例保护。

    **5. 何时更新或删除**
    复核提交的入口改名、或关联改为读取时才惰性计算时，同步改写本用例的观察点，但要
    保留"提交改名后显示名与关联一致"的意图。删除前须确认新的复核入口有等价用例，
    否则改名后关联过期的问题会重新出现。
    """

    workflow, original = _workflow_with_agent2_and_agent3()

    edited_tree = replace(
        original.reviewed_tree,
        invs=(replace(original.reviewed_tree.invs[0], name="Array-1201"),),
    )
    snapshot = workflow.replace_element_review(edited_tree)

    assert snapshot.reviewed_tree.invs[0].name == "Array-1201"
    assert snapshot.element_recognition_result is not None
    match = snapshot.element_recognition_result.inv_name_matches[0]
    assert (match.agent2_name, match.agent3_name) == ("1201", "Array-1201")


@pytest.mark.integration
@pytest.mark.regression
def test_workflow_refreshes_matches_after_agent2_name_review() -> None:
    """用户修改 Agent2 清册里的 INV 名称后，工作流必须据此重算后台关联。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/workflow.py`` 中提交信息识别
    复核结果的对外行为：用户在信息识别阶段修正 Agent2 的总平面识别结果（例如把 1201
    改成 Overall-1201）并提交后，工作流以修正后的名称为准保存 Agent2 的 INV 清单，
    并对已有的 Agent3 结果重算名称关联；对外暴露的 Agent2 名称清单与关联记录都应反映
    这次修正。依赖方是复核界面与后续校验，它们以这条入口提交的用户修正为唯一事实来源。

    **2. 必要性（出错时的后果）**
    如果只更新了 Agent2 清单而没重算关联，Agent2 与 Agent3 的对应关系会停在用户修正
    之前的旧名称上：后续按关联查找的 INV 设置与清册校验会用到已被用户否定掉的旧名，
    用户看到修正"没起作用"；也可能把本质相同的两个 INV 当成不同项，报出重复或缺失的
    错误结论，用户对着图纸核对却找不到问题来源。

    **3. 回归背景**
    ``e7d3459`` 将页面归属重算推迟到 Agent2 确认时，也移除了保存时的名称关联刷新。
    本用例验证保存时立即更新关联，并保留确认阶段用来判断是否需要重算的已应用名称。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py`` 与 ``tests/test_agent3_workflow_ui.py``
    都调用这条复核提交入口，但关注的是阶段状态与面板朝向，不检查名称关联；本文件
    ``test_workflow_refreshes_matches_after_agent3_name_review`` 覆盖 Agent3 侧的改名
    通道。Agent2 改名触发关联重算只由本用例保护。

    **5. 何时更新或删除**
    Agent2 复核提交的入口或数据形态改变时同步更新本用例；若关联改为读取时才惰性计算，
    可把断言移到对应读取路径的用例，但需保留"以用户修正后的 Agent2 名称为准"的约定。
    删除前须确认已有等价保护，否则被否定的旧名称会重新进入校验链路。
    """

    workflow, original = _workflow_with_agent2_and_agent3()

    snapshot = workflow.update_overall_site_review(
        (OverallSiteExtraction(page_number=1, inv_list=("Overall-1201",)),),
        "P-N",
    )

    assert workflow.agent2_inv_names == ("Overall-1201",)
    result = snapshot.element_recognition_result
    assert result is not None
    match = result.inv_name_matches[0]
    assert (match.agent2_name, match.agent3_name) == (
        "Overall-1201",
        "INV1201",
    )
    assert result.reviewed_tree == original.reviewed_tree
    assert result.raw["agent2_inv_names"] == ["1201"]
