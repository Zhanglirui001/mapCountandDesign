import pytest
from types import SimpleNamespace
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QListWidgetItem, QTreeWidgetItem

from count_and_design.application.ordering import (
    move_selected_items,
    natural_text_key,
    sort_selected_slots,
)
from count_and_design.gui.viewmodels import AppViewModel
from count_and_design.gui.views.ordered_selection import OrderedListWidget, OrderedTreeWidget
from count_and_design.models import (
    Inv,
    Length,
    LengthIdentifier,
    Node,
    ProductPreset,
    Project,
    Rackings,
    Row,
)

pytestmark = pytest.mark.integration


def test_natural_text_and_selected_slot_sorting_keep_unselected_fixed() -> None:
    """只排序选中的条目、把它们放回原位，且名称按数字大小自然排序。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ordering.py`` 中两个被多个列表共用的排序
    原语：名称里的数字段要按数值比较（而不是按字符比较），并且只重排被选中的对象、
    把它们逐个放回各自原先占据的位置。计数页的 INV／节点／行列表、长度标识符列表、
    Rackings 列表、产品预设列表，以及 Agent3 元素识别页的结构树，都通过这两个原语
    实现"对选中项排序"。用户在列表里挑几行再执行排序时，期待的是"选中的几行重排、
    其余行原地不动"。

    **2. 必要性（出错时的后果）**
    若排序把未选中的行也一起搬动（例如把选中项抽出来排好后再追加到末尾），用户手工
    排好、并未选中的行会莫名移位，之前的人工布局白做。若改成按字符比较，INV10 会排
   在 INV2 之前，与界面其它位置以及 Agent3 识别结果的名称顺序不一致，导出清单的顺序
    也会随之出错。这类顺序错误不会报错，只会静默改变用户看到的列表。

    **3. 回归背景**
    非回归用例。两个原语与整个多选／排序功能由 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）一并引入；``git log --oneline -- src/count_and_design/application/ordering.py``
    只有这一条提交，此后没有针对该行为的独立缺陷修复提交，故不叠加 regression 标记。

    **4. 与其他测试的关系**
    同文件的 ``test_missing_values_remain_last_when_descending`` 覆盖同一原语对"缺值"
    的落位；``test_flat_viewmodels_sort_their_real_project_collections`` 与
    ``test_count_sort_reorders_nodes_and_keeps_subtrees`` 走上层视图模型，验证真实工程
    集合被重排。三者分别覆盖原语本身、缺值边界与集成入口。
    ``tests/test_agent3_geometry.py`` 在识别器用例末尾对自然序键补了一条断言，但它关注
    识别结果顺序，不涉及"只排选中项"。

    **5. 何时更新或删除**
    - 更新：若排序语义改为"整体重排"（不再保留未选中项位置），须改写本用例的输入分布
      与期望顺序，并同步升级上层用例；若排序键规则改变（例如改为大小写敏感），同步
      调整期望的名称顺序。
    - 删除：仅当这两个原语被移除、各列表改用别的排序实现时。删除前应把"名称自然序 +
      只排选中项且不移动未选中项"迁移到新实现的用例。
    """

    values = ["INV10", "fixed-a", "INV2", "fixed-b", "INV1"]
    selected = [values[0], values[2], values[4]]

    changed = sort_selected_slots(
        values, selected, natural_text_key, descending=False
    )

    assert changed
    assert values == ["INV1", "fixed-a", "INV2", "fixed-b", "INV10"]


def test_missing_values_remain_last_when_descending() -> None:
    """降序排序时，缺值条目必须始终排在末尾。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ordering.py`` 的排序原语对"缺值"的约定：
    排序键取不到值的条目（空名称、空备注、未填字段）永远排在有效值之后，且与升序／
    降序方向无关；键相同的条目保持原有相对次序。产品预设的备注与面板、长度标识符的
    名称、以及未填写间距的条目在界面上都可能为空，用户对这些列表排序时会遇到它们。

    **2. 必要性（出错时的后果）**
    若降序时缺值条目被当作最小值浮到最前面，用户一执行"降序"就会先看到一排空白行，
    难以判断是数据丢了还是排序错了；若实现直接把缺值与数字混在一起比较，还会在排序
    动作中抛出类型错误，让菜单命令失效。两种后果都直接落在用户每天使用的列表排序上。

    **3. 回归背景**
    非回归用例。缺值约定随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入，``src/count_and_design/application/ordering.py`` 的历史中只有
    这条提交，没有单独的缺陷修复记录，故不叠加 regression 标记。

    **4. 与其他测试的关系**
    ``test_natural_text_and_selected_slot_sorting_keep_unselected_fixed`` 覆盖同一原语
    在全是有效值时的重排；本用例专门覆盖缺值分支与降序方向。上层视图模型的排序用例
    （``test_flat_viewmodels_sort_their_real_project_collections``、
    ``test_count_inv_numeric_sort_keys_use_inheritance_and_invalidate_voltage``）用到的
    数据都没有空键，抓不到这一分支。

    **5. 何时更新或删除**
    - 更新：若"缺值排末尾"的策略改变（例如改为原地保留缺值条目），改写本用例的数据与
      期望顺序，并在上层用例中补充对应场景。
    - 删除：仅当该排序原语被移除时。删除前应把"缺值不受排序方向影响、始终靠后"这条
      约定迁移到替代实现的用例。
    """

    class Entry:
        def __init__(self, value):
            self.value = value

    entries = [Entry(None), Entry(1), Entry(3), Entry(None), Entry(2)]
    sort_selected_slots(entries, entries, lambda item: item.value, descending=True)
    assert [entry.value for entry in entries] == [3, 2, 1, None, None]


def test_move_selected_items_preserves_block_order_and_adjusts_boundary() -> None:
    """拖动排序时，被选中的多条要作为一整块移动，并保持块内原有次序。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ordering.py`` 中"成块移动"的约定：被接
    受选中的多个对象整体移动到目标位置之前／之后，块内部保持用户看到的先后顺序；
    插入点要按"已被搬走的选中项"做修正（否则落在目标前后的条数会差出选中项的数量）；
    判断成员一律按对象身份而不是值相等，避免把名称相同的两条误当成同一条。计数页树、
    Agent3 结构树以及各扁平列表的拖拽排序都调用它。

    **2. 必要性（出错时的后果）**
    若块内顺序被反转，用户把"节点 1、节点 2"拖到目标上方会看到它们以相反次序出现；
    若插入点没有按搬走的条数修正，落点会偏移相应条数，用户反复拖动都放不到想去的位置。
    更隐蔽的是按值相等判断成员：同一工程里同名行/同名预设很常见，误判会移动或删除
    另一条同名数据，造成静默的数据错位。这些错误都不报错，只体现在最终排列上。

    **3. 回归背景**
    非回归用例。成块移动规则随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入，源文件历史上只有这条提交，没有对应的缺陷修复记录，故不叠加
    regression 标记。

    **4. 与其他测试的关系**
    ``test_count_move_selected_keeps_block_order_and_subtrees`` 通过计数页视图模型走
    同一原语的上层入口（含子树保留）；本用例直接测原语本身，输入更干净、边界更明确。
    ``tests/test_agent3_workflow_ui.py`` 的 ``test_agent3_tree_multi_selection_sorts_and_reorders_siblings``
    覆盖 Agent3 识别页自己的重排调用，属于另一条上层路径。

    **5. 何时更新或删除**
    - 更新：若移动语义改变（例如改为"插入到目标之后"或允许拖入其它父级），改写本用例
      的选中集合与目标，并保留"块内次序不变、落点条数正确"这两条断言。
    - 删除：仅当该原语被移除、各列表改用别的移动实现时。删除前应把"多条整体移动且
      保持块内次序"迁移到新实现的上层用例。
    """

    values = [object() for _ in range(6)]
    original = list(values)
    assert move_selected_items(values, [values[1], values[3]], values[5])
    assert values == [original[0], original[2], original[4], original[1], original[3], original[5]]


def test_flat_viewmodels_sort_their_real_project_collections() -> None:
    """三个扁平列表页排序时，改动的必须是工程里的真实集合。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/length_identifiers_tab.py``、
    ``.../rackings_tab.py``、``.../product_presets_tab.py`` 的排序命令：对全选条目排序
    后，工程实际保存的长度标识符、Rackings、产品预设集合按新顺序排列——标识符与预设
    按名称自然序，Rackings 按"支数"降序（支数由其引用的产品预设的支线数汇总而来），
    预设另可按备注排序。三个页面的选中项都以页面自己发布的条目编号传入，断言落在真实
    工程数据上。

    **2. 必要性（出错时的后果）**
    若排序只作用于页面为了显示而复制的一份列表，屏幕上的顺序会变，但工程数据仍按旧序
    保存：用户排序后导出清单、或重启应用再看，顺序又变回去，等于排序从未生效。若
    Rackings 的"支数"改成读自身某个字段而不是汇总所引用的产品预设，按支数排序会得到
    与界面显示不一致的次序，排产与物料清单随之出错。

    **3. 回归背景**
    非回归用例。三个页面模型及其排序命令由 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）随功能一并引入；三个源文件的历史中都没有单独的排序缺陷修复提交，
    故不叠加 regression 标记。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py`` 覆盖这三个页面模型的增删改、重命名、绑定等行为，但
    全文没有任何排序调用，抓不到"排序是否落到真实集合"；同文件的
    ``test_count_sort_reorders_nodes_and_keeps_subtrees`` 覆盖的是计数页树而非这三个
    扁平列表。因此本用例是这三个列表页排序行为的唯一保护。

    **5. 何时更新或删除**
    - 更新：某个列表页新增／调整可排序字段时，在此补充相应字段与期望顺序；若选中项的
      发布方式改变，同步改写取编号的方式，但必须保留"断言真实工程集合"这一点。
    - 删除：仅当这些列表页不再支持排序、或改用统一的新排序入口时。删除前应把"排序结果
      必须写回工程集合"迁移到新入口的用例。
    """

    app = AppViewModel()
    project = app.project
    project.length_identifiers = [
        LengthIdentifier("C", Length("10mm")),
        LengthIdentifier("B", Length("2mm")),
        LengthIdentifier("A", Length("1mm")),
    ]
    project.rackings_list = [
        Rackings("R10", "A"),
        Rackings("R2", "AB"),
        Rackings("R1", "B"),
    ]
    project.product_presets = [
        ProductPreset("A", branch_count=1, remarks="z"),
        ProductPreset("LA", product_type="LYNX", remarks="m"),
        ProductPreset("B", branch_count=3, remarks="a"),
    ]
    app.synchronize_project()

    length_vm = app.length_identifiers_tab
    length_vm.select_items(tuple(item.item_id for item in length_vm.state.items))
    length_vm.sort_selected("name")
    assert [item.name for item in project.length_identifiers] == ["A", "B", "C"]

    rackings_vm = app.rackings_tab
    rackings_vm.select_items(tuple(item.item_id for item in rackings_vm.state.items))
    rackings_vm.sort_selected("branch_count", descending=True)
    assert [item.name for item in project.rackings_list] == ["R2", "R1", "R10"]

    # Select through the public item ids the view model exposes, then assert
    # the real project collection rather than the private lookup's order.
    presets_vm = app.product_presets_tab
    presets_vm.select_items(tuple(item.item_id for item in presets_vm.state.items))
    presets_vm.sort_selected("remarks")
    assert [item.name for item in project.product_presets] == ["B", "LA", "A"]


def _count_tab_fixture() -> SimpleNamespace:
    """Build the shared two-INV project and expose its public tree state.

    ``AppViewModel._project`` is the documented compatibility setter used to
    inject the project (the public getter is ``project``); selection ids come
    from the public ``CountTabViewModel.state.tree`` instead of ``_key_for``.
    """
    node_a = Node("Node10", rows=[Row("East08"), Row("West12")])
    node_b = Node("Node2", rows=[Row("Row99")])
    node_c = Node("Node1", rows=[Row("Row1")])
    other_node = Node("Other1", rows=[Row("OtherRow1")])
    inv = Inv("INV1", nodes=[node_a, node_b, node_c])
    other_inv = Inv("INV2", nodes=[other_node])
    app = AppViewModel()
    app._project = Project(name="P", invs=[inv, other_inv])
    app.synchronize_project()
    vm = app.count_tab
    inv_state = vm.state.tree[0].children[0]
    other_inv_state = vm.state.tree[0].children[1]
    return SimpleNamespace(
        app=app,
        vm=vm,
        inv=inv,
        other_inv=other_inv,
        node_a=node_a,
        node_b=node_b,
        node_c=node_c,
        other_node=other_node,
        node_a_id=inv_state.children[0].node_id,
        node_b_id=inv_state.children[1].node_id,
        node_c_id=inv_state.children[2].node_id,
        other_node_id=other_inv_state.children[0].node_id,
        node_a_row_ids=tuple(row.node_id for row in inv_state.children[0].children),
    )


def test_count_selection_scope_rejects_cross_inv_selection() -> None:
    """跨 INV 的多选必须被收窄到同一个父级，不能跨父级保留。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的选中归一化
    约定：用户在计数页树上多选时，若选中的条目分属不同的父级（例如一个节点属于 INV1、
    另一个属于 INV2），最终只保留与首个／当前条目同一父级的那些，其余自动取消选中。
    排序、成块移动、重编号都只对"同一个父级下的兄弟条目"有意义，选中始终被约束在这个
    范围内。

    **2. 必要性（出错时的后果）**
    若允许跨父级选中，随后的排序/移动命令要么静默地什么都不做（用户以为点了没反应），
    要么把属于另一个 INV 的节点搬进当前 INV，直接改坏工程结构：节点数、行归属、压降
    与产品统计都会跟着错。用户看不到任何提示，只会在导出或再次打开时发现树结构不对。

    **3. 回归背景**
    非回归用例。选中范围归一化随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入，源文件历史上只有这条提交，没有单独的缺陷修复记录，故不叠加
    regression 标记。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py`` 与 ``tests/test_count_tab_refactor.py`` 只用单选入口
    验证编辑器状态，没有任何跨父级多选的用例；同文件的
    ``test_count_sort_reorders_nodes_and_keeps_subtrees``、``test_count_move_selected_keeps_block_order_and_subtrees``、
    ``test_count_renumber_selected_rows_keeps_subtrees`` 都在同一父级内选条目，默认了
    这一归一化已生效。本用例是"跨父级选择被拒绝"的唯一保护。

    **5. 何时更新或删除**
    - 更新：若产品上允许跨父级选择并引入"移动整棵子树"等新语义，改写本用例的期望，
      并为新语义另加用例。
    - 删除：仅当计数页不再有树内多选时。删除前应把"排序/移动只能作用于同一父级的
      兄弟条目"迁移到替代交互的用例。
    """

    fx = _count_tab_fixture()

    fx.vm.select_items((fx.node_a_id, fx.other_node_id))

    # Cross-INV selection is rejected: only node_a (same INV) stays selected.
    assert fx.other_node_id not in fx.vm.state.selected_node_ids
    assert fx.vm.state.selected_node_ids == (fx.node_a_id,)


def test_count_sort_reorders_nodes_and_keeps_subtrees() -> None:
    """对选中的节点排序时，节点顺序按名称自然序改变，各自的向下层级不被破坏。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 在节点一级的
    排序命令：排序只调整同一 INV 下节点的先后位置，节点下面的行仍原样属于原节点；
    名称按数字自然序排列（节点 1、节点 2、节点 10）。用户在计数页选中一批节点执行
    "按名称排序"时依赖它。

    **2. 必要性（出错时的后果）**
    若排序实现为"取出数据重建节点"，行可能被丢失或挂到错误的节点名下：用户排一次序，
    某个节点的行数变了、甚至设备归属变了，而界面不会给出任何警告；后续压降计算、支线
    统计和导出全部建立在错误的树上。

    **3. 回归背景**
    非回归用例。节点排序随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入，源文件历史上只有这条提交，没有单独的缺陷修复记录，故不叠加
    regression 标记。

    **4. 与其他测试的关系**
    ``test_count_move_selected_keeps_block_order_and_subtrees`` 覆盖同一批节点的成块
    移动，``test_count_renumber_selected_rows_keeps_subtrees`` 覆盖下一层行的重编号；
    三者都断言"子树保留"，分别对应排序、移动、重编号三条命令。
    ``test_count_inv_numeric_sort_keys_use_inheritance_and_invalidate_voltage`` 覆盖的是
    INV 一级的非名称排序键。

    **5. 何时更新或删除**
    - 更新：若节点排序支持更多字段（例如按箱位、按汇流长度），在此补充相应数据与期望
      顺序，并保留"排序后行仍属于原节点"的断言。
    - 删除：仅当计数页节点不再支持排序时。删除前应把"排序不得改变节点的行归属"迁移到
      替代实现的用例。
    """

    fx = _count_tab_fixture()
    inv_state = fx.vm.state.tree[0].children[0]

    fx.vm.select_items(tuple(node.node_id for node in inv_state.children))
    fx.vm.sort_selected("name")

    assert [item.name for item in fx.inv.nodes] == ["Node1", "Node2", "Node10"]
    assert [row.name for row in fx.node_a.rows] == ["East08", "West12"]


def test_count_move_selected_keeps_block_order_and_subtrees() -> None:
    """拖动移动多个节点时，整块保持原有次序落到目标之前，行仍归属原节点。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的节点移动
    命令：在计数页选中若干节点拖到某个目标位置时，它们作为一整块插入，块内部次序与
    拖动前一致（不是反转），目标节点自身位置正确，各节点的行仍然跟着自己的节点走。
    用户在树上拖动排序依赖它。

    **2. 必要性（出错时的后果）**
    用户把几个节点拖到另一个节点上方，期待的是一段连续、顺序不变的块落到目标前面。
    若块内顺序被反转，用户需要再逐个调整；若行没有跟着节点走，节点换了位置但内容
    错位，压降与产品统计会按错的组合计算，且没有任何报错提示。

    **3. 回归背景**
    非回归用例。节点移动随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入。后一次 ``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``
    （2026-08-24）修的是"拖动排序后历史回退无法还原"，其验证由本文件的
    ``test_versioned_sorts_round_trip_nested_collections`` 承担；本条移动用例本身没有
    对应的缺陷修复记录，故不叠加 regression 标记。

    **4. 与其他测试的关系**
    ``test_move_selected_items_preserves_block_order_and_adjusts_boundary`` 直接验证
    底层成块移动原语，本条通过计数页视图模型验证上层入口与子树保留；
    ``test_count_sort_reorders_nodes_and_keeps_subtrees`` 覆盖同一批节点的排序。三者
    分别锁定原语、排序与移动的行为。

    **5. 何时更新或删除**
    - 更新：若移动语义改变（例如允许跨 INV 拖动、或改为插入到目标之后），同步改写
      选中集合、目标与期望顺序，并保留"行归属不变"的断言。
    - 删除：仅当计数页不再支持节点拖动排序时。删除前应把"成块移动保持块内次序且
      子树跟随"迁移到替代交互的用例。
    """

    fx = _count_tab_fixture()
    inv_state = fx.vm.state.tree[0].children[0]
    # Reproduce the pre-move arrangement of the original combined test:
    # INV1 sorted by name -> [Node1, Node2, Node10].
    fx.vm.select_items(tuple(node.node_id for node in inv_state.children))
    fx.vm.sort_selected("name")
    assert [item.name for item in fx.inv.nodes] == ["Node1", "Node2", "Node10"]

    # Moving the {Node10, Node2} block before Node1 keeps the block's order.
    fx.vm.select_items((fx.node_a_id, fx.node_b_id))
    fx.vm.move_selected(fx.node_c_id, after=False)

    assert fx.inv.nodes == [fx.node_b, fx.node_a, fx.node_c]
    assert [row.name for row in fx.node_a.rows] == ["East08", "West12"]


def test_count_renumber_selected_rows_keeps_subtrees() -> None:
    """重编号把选中行的名称改成连续编号，行上的其它数据保持不动。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的重编号命令：
    在计数页选中同一节点下的若干行执行重编号后，名称按首个选中行的编号起算、逐个递增，
    行对象本身被就地改名，而不是删除重建。用户在删掉中间几行后用它把编号补齐。

    **2. 必要性（出错时的后果）**
    行上承载着该行的支架引用、长度与偏移等业务数据。若重编号通过"删掉旧行、按新编号
    新建行"实现，这些数据会全部丢失，用户重编号一次就白填一行的配置；若编号起算点或
    步长不对，会出现重号或跳号，物料清单与现场对应关系随之错乱。

    **3. 回归背景**
    非回归用例。重编号随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入，源文件历史上只有这条提交，没有单独的缺陷修复记录，故不叠加
    regression 标记。

    **4. 与其他测试的关系**
    ``test_count_renumber_rejects_conflicts_atomically`` 覆盖生成名称与未选中兄弟冲突
    时的拒绝路径，``test_count_renumber_uses_first_items_zero_padding_policy`` 覆盖补零
    宽度策略；本条覆盖成功路径与数据保留。三者共同构成重编号命令的完整保护。

    **5. 何时更新或删除**
    - 更新：若重编号规则改变（例如支持指定起始号、按前缀分组编号），在此补充数据与
      期望名称，并保留"行上的业务数据不丢"的断言。
    - 删除：仅当计数页不再提供重编号命令时。删除前应把"重编号就地改名、不丢行数据"
      迁移到替代实现的用例。
    """

    fx = _count_tab_fixture()

    fx.vm.select_items(fx.node_a_row_ids)
    assert fx.vm.renumber_selected()

    assert [row.name for row in fx.node_a.rows] == ["East08", "West09"]


def test_count_inv_numeric_sort_keys_use_inheritance_and_invalidate_voltage() -> None:
    """INV 一级的数值排序键要正确取值，且排序后已算出的结果必须失效。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 对 INV 的三种
    数值排序：支架间距优先取该 INV 自己的值、未填写时继承工程默认值；汇流总长等于该
    INV 下各节点汇流长度之和（未填写按 0 计）；按压降百分比排序必须已有计算好的压降
    结果，且重排之后该结果要作废，避免列表按旧数据给出排序。用户在计数页切换这些排序
    字段时依赖它。

    **2. 必要性（出错时的后果）**
    若忽略继承，未单独设置间距的 INV 会被当成 0 参与比较，排序结果与界面上显示的间距
    互相矛盾，用户据此选定的方案会与预期不符；若排序后不作废已算出的压降，界面会持续
    展示与当前排列不对应的压降值，用户在错误的数据上做选型判断，而系统不会有任何提示。

    **3. 回归背景**
    非回归用例。INV 数值排序键与压降排序在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）一并引入，源文件历史上只有这条提交，没有单独的缺陷修复记录，故不
    叠加 regression 标记。

    **4. 与其他测试的关系**
    ``test_count_sort_reorders_nodes_and_keeps_subtrees`` 覆盖名称排序，本用例覆盖数值键
    （间距继承、汇流汇总、压降）这一独立分支；``tests/test_voltage_drop.py`` 覆盖压降
    计算本身（含进度与结果数值），但不涉及"排序键取值"与"排序后作废"。因此本用例是
    这几种数值排序键的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增可排序的 INV 数值字段时在此补充；若间距继承规则或汇流汇总口径变化，
      同步改写数据与期望顺序。
    - 删除：仅当计数页 INV 不再支持这些排序键时。删除前应把"数值键取值规则"与"排序
      后作废已算结果"两条约定迁移到替代实现的用例。
    """

    inv_a = Inv("INV1", racking_pitch=Length("30mm"), nodes=[Node("A", total_cab_length=Length("2m"))])
    inv_b = Inv("INV2", nodes=[Node("B", total_cab_length=Length("500mm"))])
    inv_c = Inv("INV3", racking_pitch=Length("10mm"), nodes=[Node("C")])
    project = Project(name="P", racking_pitch=Length("20mm"), invs=[inv_a, inv_b, inv_c])
    app = AppViewModel()
    app._project = project
    app._push_project()
    vm = app.count_tab

    all_ids = tuple(vm._key_for(item) for item in project.invs)
    vm.select_items(all_ids)
    vm.sort_selected("racking_pitch")
    assert project.invs == [inv_c, inv_b, inv_a]

    vm.select_items(tuple(vm._key_for(item) for item in project.invs))
    vm.sort_selected("cluster_total_length", descending=True)
    assert project.invs == [inv_a, inv_b, inv_c]

    values = {id(inv_a): 0.02, id(inv_b): 0.03, id(inv_c): 0.01}

    class Report:
        def for_object(self, item):
            return SimpleNamespace(voltage_drop_percent=values[id(item)])

    vm._voltage_report = Report()
    vm.select_items(tuple(vm._key_for(item) for item in project.invs))
    assert vm.can_sort_voltage_drop()
    vm.sort_selected("voltage_drop_percent", descending=True)
    assert project.invs == [inv_b, inv_a, inv_c]
    assert vm._voltage_report is None


def test_versioned_sorts_round_trip_nested_collections() -> None:
    """排序必须进入版本历史，并且历史回退／前进能逐字还原排序前后的工程。

    **1. 目的 / 保护的约定**
    保护"排序也是可回退的版本操作"这一跨模块约定：在 INV、节点、行三个层级以及长度
    标识符、Rackings、产品预设三个扁平列表上执行排序后，都要新增一个历史节点，节点上
    记录操作类型、涉及的条目名称，并生成包含这些名称的可读摘要；从新节点回退到父节点
    必须得到与排序前完全一致的工程快照，再前进到子节点必须得到与排序后一致的快照。
    用户在计数页排序后使用历史树回退／前进时依赖它。

    **2. 必要性（出错时的后果）**
    排序本身不改数值、只改顺序，一旦历史无法精确还原，用户回退一次就可能把整个工程
    的顺序改乱：行挂到别的节点下、标识符与 Rackings 错位，而历史树上的摘要又看起来
    正常。这种损坏往往到导出清单或再次打开工程时才暴露，届时已很难判断是哪次回退造成
    的。若排序根本不记录历史，用户会以为操作没生效，或发现"撤销"跳过了排序这一步。

    **3. 回归背景**
    回归用例。锁定 ``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``
    （2026-08-24）。该提交把 ``src/count_and_design/application/version_manager.py``
    的历史记录从"按索引的差异"改为"结构变化的列表整体原子替换的可逆补丁"，并让排序／
    移动操作在历史节点上写入类型与条目名称等元数据、生成可读摘要；此前列表被重排后，
    按索引写回旧值会落到错位的位置，历史回退无法正确还原——这正是它修复的兼容性问题。
    本用例随该提交一并加入。

    **4. 与其他测试的关系**
    ``tests/test_undo_redo.py::test_typed_patch_replaces_reordered_list_atomically``
    直接在底层补丁上验证"重排只产生一条列表级替换、往返精确还原"，更接近实现、信号更
    精确；本用例从用户入口（排序加历史回退／前进）在真实视图模型上做端到端往返，属上游
    集成验证，并额外钉住历史节点上的操作类型、条目名称与摘要。两者互补，不可互相替代。

    **5. 何时更新或删除**
    - 更新：历史节点的元数据字段名或摘要文案改变时，同步改写相应断言，但必须保留
      "排序前后可精确往返"这一核心观察；新增可排序集合时在此补充对应往返。
    - 删除：仅当排序不再进入版本历史、或历史机制被整体替换时。删除前应把"排序可被
      历史精确回退／前进"迁移到新的历史实现用例。
    """

    project = Project(
        name="P",
        length_identifiers=[
            LengthIdentifier("C", Length("3mm")),
            LengthIdentifier("A", Length("1mm")),
            LengthIdentifier("B", Length("2mm")),
        ],
        rackings_list=[
            Rackings("R3", gap_extenders=[("E1", 1), ("E2", 2), ("E3", 3)]),
            Rackings("R1", gap_extenders=[]),
            Rackings("R2", gap_extenders=[("E4", 1)]),
        ],
        product_presets=[
            ProductPreset("A", remarks="c", branch_count=3),
            ProductPreset("B", remarks="a", branch_count=1),
            ProductPreset("C", remarks="b", branch_count=2),
        ],
        invs=[
            Inv("INV3", nodes=[
                Node("Node3", rows=[Row("Row3"), Row("Row1"), Row("Row2")]),
                Node("Node1", rows=[]),
                Node("Node2", rows=[Row("Only")]),
            ]),
            Inv("INV1", nodes=[]),
            Inv("INV2", nodes=[Node("Only")]),
        ],
    )
    app = AppViewModel()
    app._project = project
    app._push_project()

    def round_trip(action) -> None:
        before = app.project.to_dict()
        parent_id = app.version_manager.current_id
        action()
        after = app.project.to_dict()
        child_id = app.version_manager.current_id
        assert child_id != parent_id
        app.checkout_node(parent_id)
        assert app.project.to_dict() == before
        app.checkout_node(child_id)
        assert app.project.to_dict() == after

    def sort_invs() -> None:
        vm = app.count_tab
        vm.select_items(tuple(vm._key_for(item) for item in app.project.invs))
        vm.sort_selected("name")

    def sort_nodes() -> None:
        vm = app.count_tab
        inv = next(item for item in app.project.invs if item.name == "INV3")
        vm.select_items(tuple(vm._key_for(item) for item in inv.nodes))
        vm.sort_selected("name")

    def sort_rows() -> None:
        vm = app.count_tab
        inv = next(item for item in app.project.invs if item.name == "INV3")
        node = next(item for item in inv.nodes if item.name == "Node3")
        vm.select_items(tuple(vm._key_for(item) for item in node.rows))
        vm.sort_selected("name")

    round_trip(sort_invs)
    round_trip(sort_nodes)
    round_trip(sort_rows)

    for vm, collection, field in (
        (app.length_identifiers_tab, lambda: app.project.length_identifiers, "name"),
        (app.rackings_tab, lambda: app.project.rackings_list, "name"),
        (
            app.product_presets_tab,
            lambda: [item for item in app.project.product_presets if item.name in {"A", "B", "C"}],
            "remarks",
        ),
    ):
        def action(vm=vm, collection=collection, field=field) -> None:
            vm.select_items(tuple(vm._key_for(item) for item in collection()))
            vm.sort_selected(field)
        round_trip(action)

    current = app.version_manager.get_node(app.version_manager.current_id)
    assert current is not None
    assert current.metadata["kind"] == "sort"
    assert current.metadata["subjects"] == ["A", "B", "C"]
    assert all(name in current.summary for name in ("A", "B", "C"))


def test_count_renumber_rejects_conflicts_atomically() -> None:
    """重编号若会与未选中的兄弟重名，必须整体拒绝且一个名称都不改。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 重编号的冲突
    约定：当按首个选中行的编号顺序生成的名称会与同一父级下未选中的条目重名时，整个
    操作被拒绝并给出错误提示，所有被选中行的名称保持原样（原子失败）。

    **2. 必要性（出错时的后果）**
    同级的节点名／行名是工程里引用与统计的键，一旦出现重名，后续按名称查找会命中错误
    的对象，产品生成与导出清单会张冠李戴。若冲突时只改了一部分行，工程会停在半新半旧
    的状态，用户既看不懂也无法一次撤销，只能手工逐行改回。

    **3. 回归背景**
    非回归用例。冲突拒绝逻辑随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入，源文件历史上只有这条提交，没有单独的缺陷修复记录，故不叠加
    regression 标记；``tests/README-tests.md`` 记录的已知红色用例是 Agent3 标色问题，
    与本用例无关。

    **4. 与其他测试的关系**
    ``test_count_renumber_selected_rows_keeps_subtrees`` 覆盖成功路径，
    ``test_count_renumber_uses_first_items_zero_padding_policy`` 覆盖补零宽度；本条是
    唯一覆盖"冲突即整体拒绝、数据不变"的用例。Agent3 识别页的重编号走的是另一套实现，
    不能替代。

    **5. 何时更新或删除**
    - 更新：若冲突处理策略改变（例如改为自动跳到下一个空闲编号），改写本用例的期望，
      但必须保留"工程数据不被部分修改"这一核心断言。
    - 删除：仅当计数页不再提供重编号命令时。删除前应把"重名冲突不得半途生效"迁移到
      替代实现的用例。
    """

    first = Row("East08")
    second = Row("West20")
    conflict = Row("West09")
    node = Node("Node1", rows=[first, second, conflict])
    app = AppViewModel()
    app._project = Project(name="P", invs=[Inv("INV1", nodes=[node])])
    app._push_project()
    vm = app.count_tab
    vm.select_items((vm._key_for(first), vm._key_for(second)))

    assert not vm.renumber_selected()
    assert [row.name for row in node.rows] == ["East08", "West20", "West09"]


def test_count_renumber_uses_first_items_zero_padding_policy() -> None:
    """重编号沿用首个选中行的编号位数与起始编号，补零宽度不能被改掉。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的补零策略：
    重编号以第一个选中行的编号为起点，并以它编号部分的位数作为统一补零宽度。因此
    未补零的一组行重编号后仍不带前导零，而形如"行 01"的一组重编号后保持两位补零。
    用例还覆盖用户手工改名后重新选中再重编号的情形。用户在沿用既有编号风格的列表上
    重编号时依赖它。

    **2. 必要性（出错时的后果）**
    若补零宽度取自最后一个选中行或逐行各自决定，同一组行会出现"行 1"与"行 001"混排的
    名称，既不一致，也可能与其它行的名称撞车而被误判为重名；若把补零一律去掉，用户原本
    按两位编号命名的行会被全部改成不补零形式，与图纸、现场标签对不上。

    **3. 回归背景**
    非回归用例。补零策略随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入，源文件历史上只有这条提交，没有单独的缺陷修复记录，故不叠加
    regression 标记。

    **4. 与其他测试的关系**
    ``test_count_renumber_selected_rows_keeps_subtrees`` 覆盖不补零的成功路径，
    ``test_count_renumber_rejects_conflicts_atomically`` 覆盖冲突拒绝；本条是唯一覆盖
    "补零宽度与起始编号取自首个选中行"以及"改名后重新重编号"的用例。

    **5. 何时更新或删除**
    - 更新：若补零规则改变（例如改为全局统一宽度、或按列表中最长编号决定），改写两组
      数据与期望名称，并保留"同组内宽度一致"的断言。
    - 删除：仅当计数页不再提供重编号命令时。删除前应把"沿用首个选中行的编号宽度"这条
      约定迁移到替代实现的用例。
    """

    rows = [Row("Row1"), Row("Row09"), Row("Row010")]
    node = Node("Node1", rows=rows)
    app = AppViewModel()
    app._project = Project(name="P", invs=[Inv("INV1", nodes=[node])])
    app._push_project()
    vm = app.count_tab
    vm.select_items(tuple(vm._key_for(row) for row in rows))

    assert vm.renumber_selected()
    assert [row.name for row in rows] == ["Row1", "Row2", "Row3"]

    rows[0].name, rows[1].name, rows[2].name = "Row01", "Row7", "Row100"
    vm.refresh()
    vm.select_items(tuple(vm._key_for(row) for row in rows))
    assert vm.renumber_selected()
    assert [row.name for row in rows] == ["Row01", "Row02", "Row03"]


def _make_ordered_list() -> OrderedListWidget:
    widget = OrderedListWidget()
    widget.resize(240, 180)
    for index in range(3):
        item = QListWidgetItem(f"Item {index}")
        item.setData(Qt.ItemDataRole.UserRole, f"id-{index}")
        widget.addItem(item)
    widget.show()
    QApplication.processEvents()
    return widget


def _fire_long_press(widget) -> None:
    """Arm the delayed reorder without waiting on the real clock.

    Reordering arms through a one-shot ``LONG_PRESS_MS`` (300 ms) timer, and
    polling ``widget._reorder_armed`` under load made this test flaky.
    Releasing the timer's timeout signal runs the very same ``_arm_reorder``
    slot synchronously, so arming no longer depends on elapsed wall time.
    """

    widget._long_press_timer.timeout.emit()


def _ctrl_drag(widget, first: QPoint, second: QPoint) -> None:
    QTest.mousePress(
        widget.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        first,
    )
    QTest.mouseMove(widget.viewport(), second)
    QTest.mouseRelease(
        widget.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        second,
    )


def _click_then_ctrl_click(widget, first: QPoint, second: QPoint) -> None:
    QTest.mouseClick(widget.viewport(), Qt.MouseButton.LeftButton, pos=first)
    QTest.mouseClick(
        widget.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        second,
    )


@pytest.mark.parametrize(
    "apply_gesture",
    [_ctrl_drag, _click_then_ctrl_click],
    ids=["ctrl-drag", "ctrl-click"],
)
def test_ctrl_gesture_extends_selection_immediately(apply_gesture) -> None:
    """按住 Ctrl 的两种手势（拖动、点击再加点）都要立刻扩展选区并广播。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ordered_selection.py`` 中键盘修饰键手势的
    约定：按住 Ctrl 从已选中的一行拖到另一行，或先点击再按住 Ctrl 点击另一行，都应在
    手势结束时就扩展选区并发出选中变化，无需先按住不动等待。参数化覆盖拖动与点击两种
    输入通道。计数页树、长度标识符／Rackings／产品预设列表以及 Agent3 结构树都使用
    这套控件。

    **2. 必要性（出错时的后果）**
    若 Ctrl 手势不立即生效，用户按 Ctrl 拖选一段后松手发现只选中了一行，需要反复操作；
    更糟的是若把 Ctrl 拖动误判为"拖动排序"的起手，用户本意是加选却移动了行，等于用
    选择手势改动了数据。

    **3. 回归背景**
    非回归用例。该手势处理随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）与控件一并引入；后续 ``ec0171e fix: 测试性能改进``（2026-09-21）仅
    调整了测试里等待长按的方式，不涉及本用例的产品行为。故不叠加 regression 标记。

    **4. 与其他测试的关系**
    ``test_ctrl_click_and_long_press_reorder_work_for_each_widget`` 也断言 Ctrl 点击
    扩展选区，但它同时覆盖列表与树两种控件以及长按拖动排序，并把重点放在"立即扩展"与
    "拖动取消排序"的区分上；本用例只针对列表，用两种手势参数化隔离"无需长按"这一点，
    便于在某一手势回归时快速定位。

    **5. 何时更新或删除**
    - 更新：若修饰键语义改变（例如改为 Shift 范围选择、或不再支持拖动加选），同步改写
      手势参数表与期望选区。
    - 删除：仅当该控件不再支持 Ctrl 多选时。删除前应把"Ctrl 手势即时生效且不触发排序"
      迁移到新控件的用例。
    """

    widget = _make_ordered_list()
    emitted: list[tuple[str, ...]] = []
    widget.selection_requested.connect(emitted.append)
    first = widget.visualItemRect(widget.item(0)).center()
    second = widget.visualItemRect(widget.item(1)).center()

    apply_gesture(widget, first, second)

    assert emitted[-1] == ("id-0", "id-1")
    widget.close()


def _make_ordered_list_fixture():
    widget = _make_ordered_list()
    items = tuple(widget.item(index) for index in range(widget.count()))
    ids = tuple(f"id-{index}" for index in range(widget.count()))
    return widget, ids, items


def _make_ordered_tree_fixture():
    widget = OrderedTreeWidget()
    widget.resize(260, 200)
    root = QTreeWidgetItem(widget, ["INV"])
    root.setData(0, Qt.ItemDataRole.UserRole, (0,))
    root.setData(0, Qt.ItemDataRole.UserRole + 1, "inv")
    items = []
    for index in range(3):
        item = QTreeWidgetItem(root, [f"Node{index + 1}"])
        item.setData(0, Qt.ItemDataRole.UserRole, (0, index))
        item.setData(0, Qt.ItemDataRole.UserRole + 1, "node")
        items.append(item)
    root.setExpanded(True)
    widget.show()
    QApplication.processEvents()
    return widget, ((0, 0), (0, 1), (0, 2)), tuple(items)


@pytest.mark.parametrize(
    "make_fixture",
    [_make_ordered_list_fixture, _make_ordered_tree_fixture],
    ids=["list", "tree"],
)
def test_ctrl_click_and_long_press_reorder_work_for_each_widget(make_fixture) -> None:
    """列表与树两种控件：Ctrl 点击加选，短暂拖动不排序，按住不动才进入拖动排序。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ordered_selection.py`` 中两套控件的鼠标语义，
    参数化覆盖列表与树：Ctrl 点击在已有选区上追加；按住左键后立刻移到别处必须取消长按、
    不发出任何重排请求；按住不动达到长按时间后进入拖动排序状态（光标变为张开的抓手），
    移动时变为握紧的抓手并显示落点，松手时请求"放到目标之后"，结束后光标恢复默认。
    用户在计数页树和各扁平列表里拖动排序时依赖这套反馈。

    **2. 必要性（出错时的后果）**
    若普通拖动也会触发排序，用户想滚动或只是点选时就会意外搬动条目，改坏工程顺序；若
    长按永远不能进入排序状态，拖动排序功能对用户形同不存在；若光标不给出反馈，用户
    无法判断是否已经进入排序，容易把条目丢到错误的位置。

    **3. 回归背景**
    非回归用例。鼠标语义随多选／排序功能在 ``9fa40ad fix: 添加列表多选、排序功能``
    （2026-08-14）引入；``ec0171e fix: 测试性能改进``（2026-09-21）与后续整改只改了
    测试等待长按的方式（不再依赖真实时钟），产品行为未变。故不叠加 regression 标记。

    **4. 何时更新或删除**
    - 更新：长按阈值、光标反馈或落点规则改变时，同步改写观察方式；若新增触屏等输入
      通道，为其补充参数并保留"拖动前先取消排序"这条断言。
    - 删除：仅当该控件不再提供拖动排序时。删除前应把"简单拖动不得改序、需长按才排序"
      迁移到新交互的用例。
    """

    widget, ids, items = make_fixture()

    requested: list[tuple[object, ...]] = []
    widget.selection_requested.connect(requested.append)
    first = widget.visualItemRect(items[0]).center()
    second = widget.visualItemRect(items[1]).center()
    QTest.mouseClick(widget.viewport(), Qt.MouseButton.LeftButton, pos=first)
    QTest.mouseClick(
        widget.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        second,
    )
    assert requested[-1] == (ids[0], ids[1])

    drops: list[tuple[object, bool]] = []
    widget.reorder_requested.connect(
        lambda target, after: drops.append((target, after))
    )
    third_rect = widget.visualItemRect(items[2])
    third_bottom = QPoint(third_rect.center().x(), third_rect.bottom() - 1)

    # A drag that leaves immediately must not reorder: it cancels the
    # long-press timer instead of arming the block drag.
    widget.apply_selected_ids((ids[0],))
    QTest.mousePress(widget.viewport(), Qt.MouseButton.LeftButton, pos=first)
    QTest.mouseMove(widget.viewport(), third_bottom)
    QTest.mouseRelease(widget.viewport(), Qt.MouseButton.LeftButton, pos=third_bottom)
    assert drops == []

    # A stationary hold arms the reorder and exposes the drag cursor.
    widget.apply_selected_ids((ids[0],))
    QTest.mousePress(widget.viewport(), Qt.MouseButton.LeftButton, pos=first)
    _fire_long_press(widget)
    assert widget.viewport().cursor().shape() == Qt.CursorShape.OpenHandCursor
    QTest.mouseMove(widget.viewport(), third_bottom)
    assert widget.viewport().cursor().shape() == Qt.CursorShape.ClosedHandCursor
    QTest.mouseRelease(widget.viewport(), Qt.MouseButton.LeftButton, pos=third_bottom)
    assert drops == [(ids[2], True)]
    assert widget.viewport().cursor().shape() == Qt.CursorShape.ArrowCursor
    widget.close()
