import json
import pickle
import re
from pathlib import Path
from string import Formatter

import pytest

from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementPageResult,
    ElementRecognitionResult,
    RecognitionIssue,
    RecognitionIssueLevel,
    RecognitionIssueStage,
)
from count_and_design.application.ai_statistics.element_recognition.issues import (
    ISSUE_DEFINITIONS,
    IssueCode,
    create_issue,
    format_issue_message,
)
from count_and_design.application.ai_statistics.models import ReviewedTree
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    ElementRecognitionPage,
)
from count_and_design.i18n import TranslationManager, tr

pytestmark = pytest.mark.unit


# The parametrized translation test reads the shipped JSON catalogues; the
# remaining tests wire the issue catalog through a real Qt page.

_TRANSLATION_DIR = (
    Path(__file__).resolve().parents[1] / "src/count_and_design/i18n/translations"
)


def _catalogue(locale: str) -> dict[str, str]:
    """Load one shipped translation catalogue."""

    return json.loads(
        (_TRANSLATION_DIR / f"{locale}.json").read_text(encoding="utf-8")
    )


def _literal_fragment(template: str) -> str:
    """Return the longest placeholder-free run of a message template."""

    return max(re.split(r"\{[^}]*\}", template), key=len).strip(" .。,，!！")


@pytest.mark.parametrize("locale", ["en_US", "zh_CN", "pl_PL"])
@pytest.mark.integration
def test_every_issue_has_a_complete_formatable_translation(locale):
    """每一种内置语言都必须为每个问题代码提供占位符齐备、可成功套用的译文。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/issues.py``
    的问题目录与随程序发布的三份翻译目录（``src/count_and_design/i18n/translations/`` 下的
    ``en_US.json``、``zh_CN.json``、``pl_PL.json``），以及展示时翻译入口的对外行为：目录里
    登记的每个问题代码，在每种语言下都有一条同名译文；译文的占位符与目录模板完全一致；
    套用后必须产出非空文本。执行类问题（检测失败、表格失败、命名失败）的译文要在原始服务端
    报错文本之前加一句本地化的操作说明，比例类数值以百分数呈现，"未归属 Tracker" 这类取值
    也取自当前语言目录。凡是在 Agent3 复核页查看问题、并以中/波/英之一操作的用户都依赖它。

    **2. 必要性（出错时的后果）**
    目录是问题文案的真源，界面按当前语言取译文展示。若新增问题代码却漏配译文，或译文里的
    占位符与目录模板不一致（改名、少写、括号不配对），套用就会失败，展示层会静默退回识别
    阶段产出的英文原文——中文或波兰语用户看到的仍是英文，甚至以为该类提示不必处理；执行类
    问题若缺少那句本地化说明，列表里只剩服务端返回的原始报文（可能是一段报错 JSON），用户
    无法据此判断下一步动作。重叠、偏差这类比例数值若不以百分数呈现，用户很难一眼判断严重程度。

    **3. 回归背景**
    非回归用例。本文件与 ``issues.py``、三份翻译目录同在
    ``518920b fix: 添加issue定义文件，集中管理issue类型``（2026-09-22）随问题目录的集中
    管理一并引入；``git log`` 显示本文件仅此一次提交历史，之后未定位到针对多语言问题的
    缺陷修复提交，用例也未叠加 ``regression`` 标记。依据：与源文件同批引入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_issues.py::test_catalog_requires_registered_codes_and_template_context``
    只检查目录与枚举对齐、以及未登记代码必须失败，完全不看译文；
    ``tests/test_agent3_workflow_ui.py`` 的问题列表用例虽然会调用展示时翻译，但只覆盖单一
    语言下的文案。本用例是唯一逐个问题代码、逐个内置语言核对占位符集合与套用结果的保护。

    **5. 何时更新或删除**
    - 更新：新增问题代码或改动目录模板时，在对应的三份翻译目录补齐/同步译文，并在本用例的
      示例取值表中为新占位符补一个值；新增或下线一种内置语言时调整用例的语言参数。
    - 删除：仅当问题文案不再需要多语言（改为只发布英文）时。删除前应把"每个问题代码在每种
      发布语言下都有可套用的完整译文"这条约定迁移到新的文案来源校验中。
    """

    translations = _catalogue(locale)
    values = {
        "page": 7,
        "row": "Row1",
        "name": "CBX01",
        "pages": "55, 56",
        "candidates": "INV1, INV2",
        "inferred": "INV3",
        "expected_text": "<empty>",
        "count": 2,
        "box_count": 1,
        "measured": 100.0,
        "deviation": 0.5,
        "ocr_count": 5,
        "expected_pitch": 200.0,
        "inv_name": "INV1",
        "detail": 'provider returned {"error": "timeout"}',
        "node_id": "p1:node:1",
        "peers": "p1:node:2",
        "threshold": 0.3,
        "max_iou": 0.456,
        "max_deviation": 0.5,
        "pair_labels": "t1/t2",
        "target": "unassigned Tracker",
        "target_id": "p1:tracker:1",
        "rows": "Row1: P, Row2: N",
    }
    for code, definition in ISSUE_DEFINITIONS.items():
        key = f"ai_statistics.element_recognition.issue.{code.value}"
        template = translations[key]
        fields = {
            name for _, name, _, _ in Formatter().parse(definition.template) if name
        }
        translated_fields = {
            name for _, name, _, _ in Formatter().parse(template) if name
        }
        assert fields == translated_fields
        issue = create_issue(code, **{name: values[name] for name in fields})
        formatted = format_issue_message(
            issue, lambda key, default: translations.get(key, default)
        )
        assert formatted
        if "detail" in fields:
            assert values["detail"] in formatted
            assert (
                formatted != values["detail"]
            )  # A translated operation label precedes raw details.
        if "max_iou" in fields:
            assert "45.6%" in formatted
        if code == IssueCode.TRACKER_LENGTH_OUTLIER:
            assert "50%" in formatted
        if code == IssueCode.NODE_ROW_PITCH_OUTLIER:
            assert "100.0px" in formatted
            assert "200.0px" in formatted
            assert "50%" in formatted
        if code == IssueCode.OVERLAPPING_TRACKER_BOXES:
            assert (
                translations[
                    "ai_statistics.element_recognition.issue.value.unassigned_tracker"
                ]
                in formatted
            )


@pytest.mark.unit
def test_issue_parameters_survive_process_transfer_and_json_export():
    """问题要连同定位信息与套用译文的参数一起跨进程回传，并在导出时完整保留。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/contracts.py``
    中问题数据结构的对外约定，以及
    ``src/count_and_design/application/ai_statistics/element_recognition/issues.py`` 构造问题
    时的行为：一条问题除了最终文案，还必须带上稳定的身份（问题代码、所在页、关联对象）和
    套用译文的参数；这些内容既要在识别结果从子进程回传主进程时原样保留，也要在导出为 JSON
    时随问题一并写出，回传后的文案与识别当时的文案一致。

    **2. 必要性（出错时的后果）**
    Agent3 的识别在独立的子进程里执行，结果经管道交回主进程再展示与落盘。若问题对象携带了
    不可跨进程传递的内容，整次识别的结果就回传失败，用户拿到的不是识别结论而是任务中断；
    若参数在回传或导出环节丢失，用户切换界面语言时无法再套用译文，只能看到识别阶段的英文
    原文，而下载的诊断 JSON 也失去了"哪个 Node、哪一页出的问题"这类定位上下文，排障只能回到
    重跑识别。

    **3. 回归背景**
    非回归用例。本文件与 ``contracts.py``、``issues.py`` 同在
    ``518920b fix: 添加issue定义文件，集中管理issue类型``（2026-09-22）引入；``git log``
    显示本文件仅此一次提交历史，之后没有针对跨进程回传或导出字段的缺陷修复提交，用例也未
    叠加 ``regression`` 标记。依据：与源文件同批引入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_issues.py`` 覆盖问题的目录登记与生命周期，不涉及序列化；
    ``tests/test_agent3_workflow_ui.py`` 只验证问题在界面上的展示与忽略。本用例是唯一保护
    问题对象跨进程回传与 JSON 导出完整性的用例。

    **5. 何时更新或删除**
    - 更新：导出结构改字段名、或问题新增了必须一并保存的定位上下文时，同步调整本用例的
      往返比对；子进程与主进程之间的传输方式改变时，也在这里补上对应的存活断言。
    - 删除：仅当问题对象不再需要跨进程传递、也不再进入导出文件时。删除前应把"问题必须
      完整携带身份与译文参数"的约定迁移到新的结果承载结构上。
    """

    issue = create_issue(IssueCode.NODE_HAS_NO_BOX, name="CBX01", page_number=1)
    transferred = pickle.loads(pickle.dumps(issue))
    assert transferred.params == {"name": "CBX01"}
    assert transferred.key == issue.key
    result = ElementRecognitionResult(ReviewedTree(), issues=(transferred,))
    exported = json.loads(json.dumps(result.to_dict()))["issues"][0]
    assert exported["params"] == {"name": "CBX01"}
    assert exported["message"] == issue.message


@pytest.mark.unit
def test_legacy_unknown_and_broken_translations_fall_back_without_formatting_raw_details():
    """面对历史遗留、陌生或损坏的译文，展示时必须原样保留原文案且不得套用原始报错。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/issues.py``
    中展示时翻译入口的回退约定：当问题代码不在当前目录（旧存档或其它组件产生）、当前语言
    没有对应译文、译文为空，或译文模板无法用该问题的参数填满时，函数必须一字不改地返回问题
    自身保存的文案；并且回退分支绝不能对原始文本做占位符替换。

    **2. 必要性（出错时的后果）**
    旧工程存档与旧识别结果里的问题代码可能与当前目录不一致，而服务端返回的报错详情常常本身
    就含花括号（例如一段 JSON）。若回退路径仍尝试套用模板，轻则在渲染问题列表时抛错、打断
    整页展示，重则把报错文本中的片段当作占位符替换掉，用户再也看不到服务端真正报了什么错，
    只能面对一条残缺或错位的提示，排障时无从下手。

    **3. 回归背景**
    非回归用例。本文件与 ``issues.py``、翻译目录同在
    ``518920b fix: 添加issue定义文件，集中管理issue类型``（2026-09-22）引入；``git log``
    显示本文件仅此一次提交历史，之后没有针对回退分支的缺陷修复提交，用例也未叠加
    ``regression`` 标记。依据：与源文件同批引入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_issues.py::test_catalog_requires_registered_codes_and_template_context``
    覆盖的是"已登记代码 + 完好模板"的主路径；``tests/test_agent3_workflow_ui.py`` 只在已知
    代码与完好译文上验证界面展示。本用例是回退路径（旧代码、无译文、坏译文、未知代码）的
    唯一保护。

    **5. 何时更新或删除**
    - 更新：若回退策略变化（例如允许为旧代码做别名映射，或改为在列表里显式标注"未翻译"），
      改写本用例的期望；新增不可翻译的外部代码来源时，补一条对应的回退场景。
    - 删除：仅当展示时翻译入口被移除、问题文案改由别处生成时。删除前应把"回退文案原样保留、
      绝不格式化原始报错"这条约定迁移到新的展示路径。
    """

    legacy = RecognitionIssue(code="node_has_no_box", message='raw {"detail": "unknown"}',
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING)
    assert (
        format_issue_message(legacy, lambda *_: "Box missing for {name}")
        == legacy.message
    )
    assert format_issue_message(legacy, lambda *_: "bad {name") == legacy.message
    assert format_issue_message(legacy, lambda *_: "") == legacy.message
    unknown = RecognitionIssue(code="external_code", message="Provider {detail}",
        stage=RecognitionIssueStage.GEOMETRY, level=RecognitionIssueLevel.REVIEW_FINDING)
    assert format_issue_message(unknown, lambda *_: "") == unknown.message


@pytest.mark.integration
def test_issue_language_switch_preserves_ignore_state_and_searches_translated_text(
    qapp,
):
    """切换界面语言后问题列表跟着换语言，已忽略状态与按译文的搜索都不能失效。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py`` 中
    问题列表在语言切换、忽略与搜索三条通道上的对外行为，以及
    ``src/count_and_design/application/ai_statistics/element_recognition/issues.py`` 的
    "展示时才翻译"约定：问题自身保存的始终是识别阶段产出的原文（不随界面语言变化）；列表
    按当前语言目录取译文显示，忽略标记也取当前语言的措辞；用户已忽略的问题在切语言后仍是
    同一条被忽略的问题；在搜索框输入当前语言的译文字样能筛出该问题。

    **2. 必要性（出错时的后果）**
    复核图纸问题的人可能把界面切到中文或波兰语。若切语言后列表不重新取译文，界面会中英混杂，
    用户看不清每条提示在说什么；若忽略状态在切语言时丢失，用户刚确认无碍的提示会重新冒出来
    并被计入待办数量，逼迫他反复确认同样的内容；若搜索只匹配识别阶段的英文原文，中文用户用
    自己的语言搜索会得到空列表，误以为不存在这类问题而放过真实缺陷。

    **3. 回归背景**
    非回归用例。本文件与 ``issues.py``、翻译目录同在
    ``518920b fix: 添加issue定义文件，集中管理issue类型``（2026-09-22）引入，本用例同批
    加入；它顺带覆盖了 ``cb3229d fix: 易用性改进，允许用户双击Agent4中的行跳转到Agent3中
    对应页面和Node，允许用户右键消除issue``（2026-09-20）带来的忽略能力，但未定位到针对
    语言切换与该行为组合的缺陷修复提交，用例也未叠加 ``regression`` 标记。

    **4. 何时更新或删除**
    - 更新：问题列表的忽略标记改由别处呈现、或搜索范围变化时，同步调整观察方式；新增内置
      语言时，把该语言加入参数并补上对应译文片段的断言。
    - 删除：仅当问题列表不再支持忽略、或不再随界面语言刷新时。删除前应把"忽略状态跨语言切换
      保持、搜索按当前语言译文生效"这两条约定迁移到新的问题展示或筛选实现上。
    """

    manager = TranslationManager.instance()
    original_locale = manager.locale
    page = ElementRecognitionPage()
    english = _catalogue("en_US")
    chinese = _catalogue("zh_CN")
    polish = _catalogue("pl_PL")
    issue_key = "ai_statistics.element_recognition.issue.node_has_no_box"
    muted_key = "ai_statistics.element_recognition.issue_muted"
    try:
        manager.locale = "en_US"
        issue = create_issue(
            IssueCode.NODE_HAS_NO_BOX, name="CBX01", page_number=1, entity_id="n1"
        )
        page.set_result(
            ElementRecognitionResult(
                ReviewedTree(),
                pages=(ElementPageResult(1, "INV1", 100, 100, issues=(issue,)),),
            )
        )
        # Every expected wording comes from the shipped catalogues, so this
        # test fails when the locale switch stops picking them up.
        assert _literal_fragment(english[issue_key]) in page.issues.topLevelItem(0).text(0)
        page._set_issue_muted(issue.key, muted=True)
        manager.locale = "zh_CN"
        page.retranslate()
        qapp.processEvents()
        assert _literal_fragment(chinese[issue_key]) in page.issues.topLevelItem(0).text(0)
        # The public item tooltip carries the active catalogue's "Ignored"
        # marker, so the mute state is readable without the private item role.
        assert chinese[muted_key] in page.issues.topLevelItem(0).toolTip(0)
        assert issue.key in page._muted_issue_keys
        assert issue.message == english[issue_key].format(**issue.params)
        page.issue_search.setText(_literal_fragment(chinese[issue_key]))
        page._apply_issue_search()
        assert page.issues.topLevelItemCount() == 1
        page.issue_search.clear()
        manager.locale = "pl_PL"
        page.retranslate()
        assert _literal_fragment(polish[issue_key]) in page.issues.topLevelItem(0).text(0)
        assert "CBX01" in format_issue_message(issue, tr)
    finally:
        page.close()
        manager.locale = original_locale
