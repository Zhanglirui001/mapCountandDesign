import pytest
from unittest.mock import patch

from count_and_design.gui.viewmodels import AppViewModel
from count_and_design.models import Inv, Node, Project, Row

pytestmark = pytest.mark.integration


@pytest.fixture
def hierarchy() -> tuple[AppViewModel, dict[str, object]]:
    app = AppViewModel()
    row1 = Row("Row1")
    row2 = Row("Row2")
    node1 = Node("Node1", rows=[row1])
    node2 = Node("Node2", rows=[row2])
    inv1 = Inv("INV1", nodes=[node1])
    inv2 = Inv("INV2", nodes=[node2])
    project = Project(name="Project", invs=[inv1, inv2])
    app._project = project
    app._push_project()
    return app, {
        "project": project,
        "inv": inv1,
        "node": node1,
        "row": row1,
        "other_inv": inv2,
        "other_node": node2,
    }


@pytest.mark.parametrize(
    ("selected", "level", "expected_selected", "expected_expanded"),
    [
        ("row", 1, "project", ()),
        ("project", 2, "project", ("project", "inv", "other_inv")),
        ("project", 3, "project", ("project", "inv", "other_inv", "node", "other_node")),
        ("node", 2, "inv", ("project",)),
        ("row", 3, "node", ("project", "inv")),
    ],
)
def test_expand_level_characterization(
    hierarchy: tuple[AppViewModel, dict[str, object]],
    selected: str,
    level: int,
    expected_selected: str,
    expected_expanded: tuple[str, ...],
) -> None:
    """Alt+1/2/3 选择对应层级并展开相关分支。"""

    _app, objects = hierarchy
    view_model = _app.count_tab
    assert view_model.select_object(objects[selected])

    view_model.expand_level(level)

    assert view_model.state.selected_node_id == view_model._key_for(
        objects[expected_selected]
    )
    assert view_model._expanded_ids == {
        view_model._key_for(objects[name]) for name in expected_expanded
    }


@pytest.mark.parametrize(
    ("target_name", "method_name"),
    [
        ("project", "update_project_lynx_preset"),
        ("inv", "update_inv_lynx_preset"),
        ("node", "update_node_lynx_preset"),
    ],
)
def test_lynx_selection_is_versioned(
    hierarchy: tuple[AppViewModel, dict[str, object]],
    target_name: str,
    method_name: str,
) -> None:
    """在工程/逆变器/节点任一层选择 LYNX 预设都必须进入版本历史，并写到被选中的那一层。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 中三个层级的
    LYNX 预设选择入口（工程、逆变器、节点）：在对应对象被选中时选择某个预设，值应落在
    该对象上，同时该操作进入版本历史、当前版本前进，用户可撤销、可回放。

    **2. 必要性（出错时的后果）**
    LYNX 预设决定后续生成时每段线路采用哪种连接件规格。若选择动作不进入版本历史，用户
    改错预设后无法撤销，只能手工改回；若写错了层级（例如在节点上选择却更新了逆变器），
    生成结果会整段使用错误规格，而界面上看不出异常，往往到现场装配或导出对照表时才暴露。

    **3. 回归背景**
    非回归用例。LYNX 预设功能由 ``caaade4 功能：添加LYNX_Preset功能``（2026-05-15）引入；
    本用例随 ``8ba83c6 optimize: framework``（2026-07-27）的框架重构建立，未发现针对
    “预设选择未记入版本”的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_undo_redo.py`` 覆盖通用的版本回退与重做；``tests/test_connector_gender.py``
    与 ``tests/test_product_generation.py`` 覆盖预设被消费之后的连接件与生成结果，都不检查
    选择动作是否被版本记录。本用例是三个层级“选择即记版本”的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增预设作用层级（例如行级）时补充对应入口与断言；版本管理器接口变化时同步
      调整“版本前进”的观察方式。
    - 删除：仅当预设改为随工程整体保存、不再需要逐步撤销时；删除前要把“预设变更可撤销”
      这条约定迁移到新的持久化或历史用例。
    """

    app, objects = hierarchy
    view_model = app.count_tab
    assert view_model.select_object(objects[target_name])
    before = app.version_manager.current_id

    getattr(view_model, method_name)("LA")

    assert app.version_manager.current_id != before
    assert getattr(objects[target_name], "lynx_preset") == "LA"


@pytest.mark.parametrize(
    ("target_name", "method_name"),
    [
        ("project", "create_and_select_project_lynx_preset"),
        ("inv", "create_and_select_inv_lynx_preset"),
        ("node", "create_and_select_node_lynx_preset"),
    ],
)
def test_lynx_creation_is_versioned(
    hierarchy: tuple[AppViewModel, dict[str, object]],
    target_name: str,
    method_name: str,
) -> None:
    """新建 LYNX 预设必须生成真正登记在工程预设列表中的预设，并自动选中到目标层级。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的三个“新建并
    选中”入口：为工程、逆变器或节点新建预设时，应在工程的产品预设列表中创建一个真实的
    LYNX 类型预设，并把它的名称写到当前对象上；同一操作进入版本历史，可撤销。

    **2. 必要性（出错时的后果）**
    若界面上写下的名称没有对应的预设登记（例如凭空拼出一个字符串），对象的引用就指向
    不存在的规格：预设下拉框看不到它、生成与导出拿不到它的参数，用户以为已经建好，实际
    产品会按默认或缺失规格生成。若新建不进入版本历史，误建后无法撤销，工程里会留下无法
    清理的悬空名称。

    **3. 回归背景**
    非回归用例。LYNX 预设功能由 ``caaade4 功能：添加LYNX_Preset功能``（2026-05-15）引入，
    本用例随 ``8ba83c6 optimize: framework``（2026-07-27）建立。当前断言要求的“名称必须
    对应已登记预设”是一次测试质量整改（在本任务之前就存在于未提交工作树）加严的结果，
    并非针对某个产品缺陷的修复提交。

    **4. 与其他测试的关系**
    ``tests/test_connector_gender.py`` 与 ``tests/test_product_generation.py`` 从下游验证
    已存在的预设如何影响连接件与生成结果，不覆盖“新建并自动选中”。本用例是三个层级新建
    入口的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：新建后的命名或“是否自动选中”的产品决策变化时同步修改；新增预设作用层级时
      补充对应入口。
    - 删除：仅当新建入口并入统一的预设管理界面后；删除前应把“新建出的引用必须指向真实
      登记的预设”这条约定迁移到新入口的用例。
    """

    app, objects = hierarchy
    view_model = app.count_tab
    assert view_model.select_object(objects[target_name])
    before = app.version_manager.current_id

    getattr(view_model, method_name)()

    assert app.version_manager.current_id != before
    # The created preset must be a real, registered LYNX preset, not just any
    # string that happens to start with "L".
    target = objects[target_name]
    assigned_name = getattr(target, "lynx_preset")
    assert isinstance(assigned_name, str)
    assert assigned_name
    created = next(
        (
            preset
            for preset in app.project.product_presets
            if preset.name == assigned_name
        ),
        None,
    )
    assert created is not None
    assert created.product_type == "LYNX"
    assert assigned_name == created.name


def test_racking_entry_add_remove_and_restore(
    hierarchy: tuple[AppViewModel, dict[str, object]],
) -> None:
    """行的货架条目要能增删，并且增删结果都能靠版本回退原样恢复。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的货架条目增删
    入口，以及 ``src/count_and_design/gui/viewmodels/app.py`` 的版本回退入口：选中某一行
    时新增一条货架条目，该行条目数增加；删除指定条目后数量回落；回退到新增之后的版本，
    被删掉的条目应重新出现，恢复成当时的内容。

    **2. 必要性（出错时的后果）**
    一行可以走多组货架，条目数量直接决定取料与长度统计。若新增无效，用户无法为一行配置
    第二组货架，只能绕道改文件；若删除能删到只剩零条，该行会在生成阶段失去货架数据；若
    回退不能恢复已删条目，用户撤销一次就永久丢配置，导出的材料表与实际布置不再一致。

    **3. 回归背景**
    非回归用例。货架条目与操作历史树由 ``2d119f8 feat: 添加串数统计显示和操作历史树
    (#28)``（2026-06-18）引入，本用例随 ``8ba83c6 optimize: framework``（2026-07-27）
    的框架重构建立，未发现针对增删或回退恢复的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_undo_redo.py::VersionManagerCoreTests::test_checkout_preserves_complex_structure``
    覆盖被记录的嵌套结构回退，其说明也引用本用例；该文件另有用例覆盖回退不得丢掉未记录
    的中间内容。本用例从公开入口覆盖“增删 + 回退恢复”这一完整来回。

    **5. 何时更新或删除**
    - 更新：货架条目的模型结构或新建行的默认条目策略变化时，同步调整前两处的数量期望；
      换用新的历史机制时同步改写回退的观察方式。
    - 删除：仅当货架条目不再由计数页维护时；删除前应把“条目增删可回退且能恢复内容”的
      约定迁移到新的配置入口用例。
    """

    app, objects = hierarchy
    view_model = app.count_tab
    assert view_model.select_object(objects["row"])

    view_model.add_racking_entry()
    add_version = app.version_manager.current_id
    assert len(objects["row"].racking_entries) == 2

    view_model.remove_racking_entry(1)
    assert len(objects["row"].racking_entries) == 1

    app.checkout_node(add_version)
    restored_row = app.project.invs[0].nodes[0].rows[0]
    assert len(restored_row.racking_entries) == 2


def test_select_object_reveals_all_ancestors(
    hierarchy: tuple[AppViewModel, dict[str, object]],
) -> None:
    """从别处定位到深层的行时，必须把它的所有上级逐层展开，使其在树中可见。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的定位入口与
    ``src/count_and_design/gui/viewmodels/count_tab/expansion.py`` 的祖先展开规则：即使
    当前树全部收起，要求选中某一行，工程、逆变器、节点都应被展开，且该行成为唯一选中项。

    **2. 必要性（出错时的后果）**
    从结果表、压降诊断或其它标签页跳转到某一行时，用户依据的是“跳过去就能看到并修改它”。
    若上级没有展开，界面只会把选中项设在一个看不见的位置：树看起来毫无变化，用户以为
    跳转失效，只能手动逐层展开寻找；在看不见对象的编辑器上继续操作也容易改错对象。

    **3. 回归背景**
    非回归用例。定位并展开祖先的行为随 ``8ba83c6 optimize: framework``（2026-07-27）的
    框架重构与展开控制器一起建立；更早的定位入口来自 ``d4354f1 前端架构切换到BFF模式``
    （2026-04-27）。未发现针对“定位后祖先未展开”的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py::test_count_tab_keeps_paste_target_selected_for_repeated_paste``
    覆盖粘贴引起的展开与选中保持；
    ``tests/test_viewmodels.py::test_count_tab_expansion_persists`` 覆盖刷新保留展开。
    本用例专门锁定“主动定位必须一路展开到目标”，是唯一直接验证整条祖先链都被展开的用例。

    **5. 何时更新或删除**
    - 更新：树层级结构变化（例如新增中间层级）时，同步扩展对祖先链的期望。
    - 删除：仅当定位不再通过树的展开来呈现（如改为独立详情页）时；删除前要把“定位必须
      让目标立即可见”的约定迁移到新交互的用例。
    """

    app, objects = hierarchy
    view_model = app.count_tab
    view_model.set_expanded_ids([])

    assert view_model.select_object(objects["row"])

    assert view_model.state.selected_node_id == view_model._key_for(objects["row"])
    assert view_model._expanded_ids == {
        view_model._key_for(objects["project"]),
        view_model._key_for(objects["inv"]),
        view_model._key_for(objects["node"]),
    }


def test_selection_and_expansion_reuse_voltage_report(
    hierarchy: tuple[AppViewModel, dict[str, object]],
) -> None:
    """压降计算只由用户显式发起：之后的点选、展开和字段修改都不得悄悄重算。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的计算生命周期：
    一次压降计算被接受之后，切换选中对象、改变展开层级，以及修改行上的偏移等字段，都只
    更新界面的结果展示，不会再次调用压降计算；已接受的报告继续作为当前报告被复用。

    **2. 必要性（出错时的后果）**
    压降是对整个工程逐段求解的重活。若每次点选或改一个字段都自动重算，用户在大工程里连续
    核对时会不断触发长计算，界面长时间无响应，正在输入的内容也可能被打断；更麻烦的是，
    用户无法判断屏幕上的压降对应哪一次输入，可能据此做出错误的线规决定。

    **3. 回归背景**
    本用例明显锁定 ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）
    确立的设计：压降改为用户显式触发，结构交互只刷新结果而不隐式计算。用例本身随
    ``8ba83c6 optimize: framework``（2026-07-27）的框架重构建立，未叠加 ``regression``
    标记。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py::test_project_structure_interactions_do_not_implicitly_calculate_voltage_drop``
    覆盖工程信息、间距、箱体位置等字段修改不触发计算；
    ``tests/test_viewmodels.py::test_field_updates_do_not_emit_full_editor_refresh`` 覆盖
    修改字段不整页刷新；``tests/test_voltage_drop.py`` 覆盖计算本身的口径。本用例补充的是
    “计算被接受之后，点选与展开也不得重算”这一段。

    **5. 何时更新或删除**
    - 更新：若产品改为自动增量计算、或需要显式提示“结果已过期”，应改写这里的观察方式，
      并明确新机制下何时重算。
    - 删除：仅当压降计算不再由计数页发起时；删除前应把“交互不得隐式重算、结果只在用户
      显式请求时更新”的约定迁移到新的计算入口用例。
    """

    app, objects = hierarchy
    view_model = app.count_tab

    with patch.object(
        view_model._voltage_drop_service,
        "calculate",
        wraps=view_model._voltage_drop_service.calculate,
    ) as calculate:
        request = view_model.create_voltage_calculation_request()
        assert request is not None
        report = view_model.calculate_voltage_request(request)
        assert view_model.accept_voltage_report(request, report)
        assert calculate.call_count == 1

        view_model.select_object(objects["inv"])
        view_model.expand_level(2)
        view_model.select_object(objects["row"])
        assert calculate.call_count == 1

        view_model.update_row_field("rackings_entry_offset:0", "1m")
        assert calculate.call_count == 1
