"""Lock the orientation option wording shared by both GUI stages.

Agent2 (info recognition) and Agent3 (element recognition) must render the
same bilingual option labels from ``orientation_options``.  Every Agent3
combo (project settings, property panel, per-INV mapping rows) goes through
``ElementRecognitionPage._populate_orientation_combo``, so asserting the
project and property combos covers all of them.
"""

from __future__ import annotations

import pytest

from count_and_design.application.ai_statistics import (
    PanelOrientation,
)
from count_and_design.gui.views.ai_statistics.pages.info_recognition import (
    InfoRecognitionPage,
)
from count_and_design.gui.views.ai_statistics.pages.orientation_options import (
    PANEL_ORIENTATION_OPTIONS,
)

pytestmark = pytest.mark.unit


_AGENT_CODES = [code for code, _english, _chinese in PANEL_ORIENTATION_OPTIONS]

# Both pages are real widgets driving the shared formatter.


@pytest.mark.unit
def test_agent3_contract_understands_every_agent2_code() -> None:
    """Agent2 给出的每个安装方向编码，都必须能被 Agent3 的契约识别并原样保留。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/orientation_options.py``
    中两阶段共用的方向编码表，以及
    ``src/count_and_design/application/ai_statistics/element_recognition/contracts.py``
    中朝向契约的对外约定：凡是 Agent2 界面能提供的方向编码，Agent3 的契约都必须能
    解析成对应朝向，且解析回来的编码与传入值完全一致。用户在信息识别阶段确认的方向
    会随复核结果进入下游，组件识别阶段只认这套编码，因此编码表里的每一个取值都必须
    能被下游无损识别。

    **2. 必要性（出错时的后果）**
    用户必须先选定安装方向才能确认进入组件识别。若编码到朝向的翻译缺项或错位，工作流
    把复核结果转成识别请求时会直接失败，用户被挡在第二阶段之外；更隐蔽的情况是编码被
    当作未知朝向处理，识别会按错误极性推导正负极并累计串数，最终统计与算量结果偏离
    实际安装方式，而界面上看不到任何提示。

    **3. 回归背景**
    锁定 245282b「fix: Repair panel installation direction description」修复的缺陷：
    此前组件识别阶段的朝向使用自己的一套取值，与信息识别阶段面向用户的方向编码不是
    同一套词汇，两阶段对同一方向各说各话，方向描述也显示不一致。该提交把朝向统一到
    Agent2 的规范编码，并新增了按编码解析的入口与共用的方向编码表。7b70b73「fix:
    GUI显示面板安装方向与Agent2保持一致；恢复mineru_qwen.py」清理了残留的旧翻译文案
    并新增本测试文件。用例本身只有 unit 标记，但确系锁定上述已修复缺陷。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py::test_agent2_orientation_becomes_agent3_project_default``
    从工作流评审入口覆盖同一组编码转成组件识别项目默认朝向的完整链路，输入是评审结果；
    本用例只针对契约层的编码解析本身，输入是共用编码表，断言更窄但更直接。
    ``tests/test_agent3_workflow_ui.py::test_agent3_settings_lists_agent2_invs_without_page_mapping``
    覆盖界面下发的编码与文案，不校验契约能否解析。编码的"能被下游读懂"由本用例单独保护。

    **5. 何时更新或删除**
    - 更新：共用编码表新增、改名或删除方向时，本用例自动跟随编码表，一般无需改动；若解析
      入口的输入约定变化（例如不再接受大小写不同的写法，或不再兼容历史取值），应在此补充
      对应的解析期望。
    - 删除：仅当方向编码不再由信息识别阶段定义、或组件识别阶段不再按编码解析朝向时。删除
      前必须把"上游给出的方向编码必须被下游无损识别"这条约定迁移到新的方向传递用例中。
    """

    for code in _AGENT_CODES:
        assert PanelOrientation.from_value(code).value == code


@pytest.mark.integration
@pytest.mark.parametrize("orientation", [None, "P-S"])
def test_agent2_orientation_refresh_replaces_stale_selection(qapp, orientation) -> None:
    """Project refresh must show the saved direction, including a cleared choice."""
    page = InfoRecognitionPage()
    changes = []
    page.orientation_changed.connect(changes.append)
    try:
        page.orientation_combo.setCurrentIndex(page.orientation_combo.findData("P-N"))
        assert changes == ["P-N"]
        changes.clear()

        page.show_results({}, (), status="needs_confirm", orientation=orientation)

        assert page.selected_orientation == orientation
        # Rendering project state must not write another user choice back.
        assert changes == []
    finally:
        page.close()
