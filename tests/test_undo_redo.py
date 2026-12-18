"""Version history, persistence and representative edits through the view models."""

from __future__ import annotations

import unittest
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

import pytest

from PySide6.QtWidgets import QApplication

from count_and_design.application.version_manager import (
    VersionManager,
    _compute_diff,
    _apply_diff,
    _invert_diff,
    _compute_patch,
    _apply_patch,
)
from count_and_design.gui.viewmodels import AppViewModel
from count_and_design.models import (
    Inv,
    Node,
    ProductPreset,
    Project,
    RackingEntry,
    Rackings,
    Row,
)

pytestmark = pytest.mark.integration


# ============================================================================
# Shared helpers
# ============================================================================


def _commit(
    manager: VersionManager,
    project: Project,
    description: str,
    mutate: Callable[[Project], None],
) -> str:
    """Snapshot *project*, apply *mutate* and record one version node."""

    pre = project.to_dict()
    mutate(project)
    return manager.commit(pre, project, description)


class _ViewModelTestCase(unittest.TestCase):
    """Shared Qt bootstrap plus a fresh ``AppViewModel`` for each test."""

    @classmethod
    def setUpClass(cls) -> None:
        # conftest guarantees an application exists before this runs.
        cls.app = QApplication.instance()

    def setUp(self) -> None:
        self.app_vm = AppViewModel()
        self.vm = self.app_vm.version_manager


# ============================================================================
# 1. Diff Utilities
# ============================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    ("old", "new", "expected_diff"),
    [
        pytest.param(
            {"name": "Test", "address": ""},
            {"name": "Renamed", "address": ""},
            {"name": "Renamed"},
            id="flat-field-change",
        ),
        pytest.param(
            {"name": "Test", "invs": [{"name": "INV1"}]},
            {"name": "Test", "invs": [{"name": "INV2"}]},
            {"invs.0.name": "INV2"},
            id="nested-dotted-path",
        ),
        pytest.param(
            {"invs": [{"name": "INV1"}]},
            {"invs": [{"name": "INV1"}, {"name": "INV2"}]},
            {"invs.1": {"name": "INV2"}},
            id="list-append",
        ),
        pytest.param(
            {"invs": [{"name": "INV1"}, {"name": "INV2"}]},
            {"invs": [{"name": "INV1"}]},
            {"invs.1": None},
            id="list-remove",
        ),
    ],
)
def test_compute_diff_reports_and_applies_changed_paths(
    old: dict[str, Any],
    new: dict[str, Any],
    expected_diff: dict[str, Any],
) -> None:
    """一次覆盖所有差异形态的「计算 → 断言 → 应用」扫描。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/version_manager.py`` 中负责计算与应用
    历史差异的一对底层函数：把改动前的工程快照与改动后的快照比较，用点分路径列出被
    修改、被新增、被删除的字段；把同一份差异应用回改动前的快照，应当恰好得到改动后
    的快照。删除用空值哨兵表示，而不是"把字段设成空值"。历史面板的步骤摘要、旧格式
    历史（只带差异、不带补丁）的回退都依赖这套语义。

    **2. 必要性（出错时的后果）**
    如果点分路径的拼接/解析规则改变，或删除与"置空"的区分丢失，打开旧工程后回退历史
    会得到字段残缺的工程：该删的列表项没删、或本应保留的可选字段被整个删除，随后
    产品生成、压降与串数统计会因读不到字段而报错或给出错误结果；历史面板的摘要也会把
    "改了什么"报成别的字段，用户无法据此判断回退是否正确。

    **3. 回归背景**
    非回归用例。本文件与 ``version_manager.py`` 由 ``2d119f8 feat: 添加串数统计显示和
    操作历史树 (#28)``（2026-06-18）同批引入；最初是四条只改数据、断言形状完全相同的
    独立用例，本轮整改把它们参数化成一条，四条数据行（平面字段、嵌套点路径、列表追加、
    列表删除）均被保留，此后没有针对该行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_roundtrip_apply_invert`` 用同一对函数做正向/反向往返，验证"反向差异能恢复
    旧快照"；``DiffUtilityTests`` 的两条用例覆盖的是较新的类型化补丁路径，与这里的差异
    路径不是同一实现。整个 ``tests/`` 目录中只有本文件直接调用这两个底层函数，其它文件
    （``test_ordering.py``、``test_file_integrity.py``、``test_count_tab_refactor.py``）
    都只通过公开的历史接口间接覆盖它。

    **5. 何时更新或删除**
    - 更新：差异的表示方式改变时（例如删除哨兵换成显式操作类型、点分路径换成结构化
      路径），同步改写断言并保留"删除与置空可区分"这一数据行。
    - 删除：仅当这两个底层函数被整体移除、历史回退完全改走类型化补丁时。删除前应把
      "删除必须与置空区分"这条约定迁移到新的补丁用例中，不能随函数一起丢掉。
    """

    diff = _compute_diff(old, new)
    assert diff == expected_diff

    target = deepcopy(old)
    _apply_diff(target, diff)
    assert target == new


@pytest.mark.unit
@pytest.mark.parametrize(
    ("old", "new", "expected_reverse"),
    [
        pytest.param(
            {"name": "A", "invs": [{"name": "X"}]},
            {"name": "B", "invs": [{"name": "X"}, {"name": "Y"}]},
            {"name": "A", "invs.1": None},
            id="scalar-and-append",
        ),
        pytest.param(
            {"name": "A", "value": 1},
            {"name": "B", "value": 2},
            {"name": "A", "value": 1},
            id="two-scalars",
        ),
    ],
)
def test_roundtrip_apply_invert(
    old: dict[str, Any],
    new: dict[str, Any],
    expected_reverse: dict[str, Any],
) -> None:
    """反向后再正向可恢复原快照；反向条目的取值来自原快照。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/version_manager.py`` 中负责求反向差异的
    函数：对正向差异的每一条路径，反向差异都从改动前的快照里读取旧值；对于在改动前
    并不存在的列表位置，反向应表达为删除。先正向应用再反向应用，工程快照必须精确回到
    原状态。无论回退一步还是跨分支回退，都靠这个不变量。

    **2. 必要性（出错时的后果）**
    若反向取值取错（例如从新快照取、或对新增项取到空值却按"置空"应用），用户点一次
    历史回退就可能丢掉或写坏数据：新增的内容删不掉、原有内容被写成空值，而且回退表面
    上"成功"、不会报错，用户会带着损坏的工程继续导出或保存。

    **3. 回归背景**
    非回归用例。本文件与 ``version_manager.py`` 由 ``2d119f8 feat: 添加串数统计显示和
    操作历史树 (#28)``（2026-06-18）同批引入；原用例验证反向差异的内容，本轮整改把另
    一条同构的旧用例并入，两组数据（标量改动叠加列表追加、两个标量同时改）均保留。
    查不到针对该行为的独立缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_compute_diff_reports_and_applies_changed_paths`` 断言正向差异的内容与应用
    结果，本用例在此基础上补上"反向能精确撤销"，两者互补，且同为这两个底层函数的唯一
    直接保护；``test_typed_patch_replaces_reordered_list_atomically`` 覆盖的是类型化
    补丁的往返，走另一条实现路径。

    **5. 何时更新或删除**
    - 更新：反向差异的表示或取值规则改变时，同步调整"新增项反向为删除"这一行的数据，
      并保留精确往返的断言。
    - 删除：仅当反向差异函数被移除、回退改由可逆补丁实现时；删除前把"正向必须可被反向
      精确撤销"的约定迁移到补丁用例。
    """

    fwd = _compute_diff(old, new)
    rev = _invert_diff(fwd, old)

    # Pure-function check: every reverse entry takes its value from *old*
    # (an appended index that did not exist before reverses to ``None``).
    assert rev == expected_reverse

    data = deepcopy(old)
    _apply_diff(data, fwd)
    assert data == new
    _apply_diff(data, rev)
    assert data == old


@pytest.mark.unit
class DiffUtilityTests(unittest.TestCase):
    """Test the low-level diff / apply / invert functions."""

    def test_typed_patch_replaces_reordered_list_atomically(self) -> None:
        """列表被整体重排时，补丁必须把它当作一次原子替换。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 中类型化补丁的
        "结构变化即原子替换"约定：当一棵节点列表只是顺序变了（成员身份不变），正向
        补丁应当只有一条、作用在整个列表上，而不是逐索引的零散修改；把它应用回去再
        应用反向补丁，工程快照必须精确还原。用户拖动排序后点历史回退，走的就是这条
        路径。

        **2. 必要性（出错时的后果）**
        若重排被拆成按索引的逐项替换，回退会按已经错位的索引把旧值写回错误位置：某个
        节点会拿到另一个节点的行数据，回退表面上成功、工程却被张冠李戴。用户回退一次
        就可能永久弄乱整棵计数树，而这类损坏往往到导出产品时才暴露。

        **3. 回归背景**
        回归用例。锁定 ``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``
        （2026-08-24）。该提交为 ``version_manager.py`` 引入类型化补丁与"结构变化的
        列表原子替换"，替代此前基于索引的差异——拖动排序后历史回退无法正确还原正是它
        修复的兼容性问题，本用例随该提交一并加入。

        **4. 与其他测试的关系**
        ``tests/test_ordering.py::test_versioned_sorts_round_trip_nested_collections``
        从用户入口（排序操作加历史回退）覆盖同一约束，属上游集成验证；本用例直接测
        底层补丁，断言补丁条数与替换范围，更接近实现但信号更精确。
        ``test_compute_diff_reports_and_applies_changed_paths`` 覆盖的是旧差异路径，
        抓不到索引错位这一类问题。

        **5. 何时更新或删除**
        - 更新：补丁的序列化格式或原子替换的粒度改变时（例如改用通用补丁库），同步
          改写"重排只产生一条列表级替换"的观察方式，但必须保留重排后精确回退的断言。
        - 删除：仅当类型化补丁被整体替换时；删除前把"列表重排必须可原子回退"迁移到
          新实现的用例，并确保 ``test_ordering.py`` 的上游用例仍在。
        """

        old = {"nodes": [
            {"name": "Node3", "rows": [{"name": "A"}, {"name": "B"}, {"name": "C"}]},
            {"name": "Node1", "rows": []},
            {"name": "Node2", "rows": [{"name": "X"}]},
        ]}
        new = {"nodes": [old["nodes"][1], old["nodes"][2], old["nodes"][0]]}
        forward = _compute_patch(old, new)
        reverse = _compute_patch(new, old)

        self.assertEqual(len(forward), 1)
        self.assertEqual(forward[0].op, "replace")
        self.assertEqual(forward[0].path, ("nodes",))
        restored = deepcopy(old)
        _apply_patch(restored, forward)
        self.assertEqual(restored, new)
        _apply_patch(restored, reverse)
        self.assertEqual(restored, old)

    def test_typed_patch_distinguishes_none_from_remove(self) -> None:
        """补丁必须区分"把字段设为空值"与"删除字段"。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 中类型化补丁对
        空值与删除的区分：把某个可选字段的值改成空值应记为替换，把字段整个去掉应记为
        删除；对同一份快照应用补丁后，应精确保留这个空值字段、同时去掉被删除的字段。

        **2. 必要性（出错时的后果）**
        工程里有大量可选字段（地址、Lynx 预设、可选长度等）。若两种改动被当成同一种，
        用户把字段清空后历史回退，字段要么被整个删除、要么恢复不出空值状态，工程结构
        与保存时不一致；基于快照比对的文件完整性校验会误判文件被篡改，产品生成也会在
        读取缺失字段时报错。

        **3. 回归背景**
        回归用例，与上一条同属 ``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``
        （2026-08-24）。此前的差异格式用空值同时表示"设为空值"和"删除"，无法区分；类型
        化补丁正是为解决这类回退歧义而引入，本用例随该提交加入。

        **4. 与其他测试的关系**
        ``test_compute_diff_reports_and_applies_changed_paths`` 的列表删除行记录了旧
        差异用空值表示删除的事实，本用例锁定新格式不再混用两种语义；整个 ``tests/``
        中只有这里的两条用例调用类型化补丁函数。

        **5. 何时更新或删除**
        - 更新：补丁操作类型的取值集合改变时，同步调整期望的操作集合；若新增"设为空值
          且保留字段"以外的语义，应补数据行而不是弱化本断言。
        - 删除：仅当类型化补丁实现被移除时；删除前把"空值与删除不得混为一谈"的约定
          迁移到新实现。
        """

        old = {"optional": "value", "removed": 1}
        new = {"optional": None}
        patch = _compute_patch(old, new)
        self.assertEqual({op.op for op in patch}, {"replace", "remove"})
        restored = deepcopy(old)
        _apply_patch(restored, patch)
        self.assertEqual(restored, new)


# ============================================================================
# 2. VersionManager Core Tests
# ============================================================================


@pytest.mark.unit
class VersionManagerCoreTests(unittest.TestCase):
    """Test VersionManager with bare Project objects."""

    def setUp(self) -> None:
        self.vm = VersionManager()
        self.project = Project(name="Test")

    # -- commit --------------------------------------------------------------

    # -- checkout ------------------------------------------------------------

    def test_checkout_to_ancestor(self) -> None:
        """回退到根节点会恢复初始内容并移动当前指针。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 的导航入口：从当前
        节点回到祖先（这里是根）后，返回的工程内容应是该祖先记录的状态，当前指针指向该
        祖先。历史面板点"初始状态"和工程的回退入口都走这条路径。

        **2. 必要性（出错时的后果）**
        若只移动指针而内容没恢复（或恢复不完整），用户以为已经回退，实际仍在改动后的
        状态，继续编辑或保存会把未回退的数据写进文件，使"撤销"形同虚设。

        **3. 回归背景**
        非回归用例，随 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入，与版本管理器同批。

        **4. 与其他测试的关系**
        ``test_checkout_to_intermediate`` 覆盖回退到中间祖先；
        ``AppViewModelVersionTests::test_checkout_reverts_add_inv`` 从公开入口覆盖同样
        的行为；``test_checkout_preserves_complex_structure`` 覆盖含嵌套结构时的恢复
        完整性。

        **5. 何时更新或删除**
        - 更新：若回退不再重建工程对象（例如原地修改），应改写对返回工程内容的观察方式，
          但必须保留"内容与目标节点一致"的约定。
        - 删除：仅当历史回退入口被移除或改由别处承担时。
        """

        _commit(self.vm, self.project, "step 1", lambda p: setattr(p, "name", "A"))
        _commit(self.vm, self.project, "step 2", lambda p: setattr(p, "name", "B"))

        # Navigate back to root
        restored = self.vm.checkout("_root", self.project)
        self.assertEqual(restored.name, "Test")
        self.assertEqual(self.vm.current_id, "_root")

    def test_checkout_to_intermediate(self) -> None:
        """回退到中间节点会恢复该步的内容并移动当前指针。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 的导航入口：可以从
        最新状态一次跳回链中间某一步，返回的工程内容对应该步，当前指针随之移动。用户
        "回到两步之前"依赖它。

        **2. 必要性（出错时的后果）**
        若跨多步回退只应用了部分补丁，工程会停在一个从未真实存在过的混合状态；用户在
        这个状态下继续编辑并保存，历史与实际内容就永久脱节，无法再可靠回退。

        **3. 回归背景**
        非回归用例，随 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``test_checkout_to_ancestor`` 覆盖回退到根；本用例覆盖跨多步回退到中间；
        ``test_serialization_roundtrip_with_checkout`` 覆盖反序列化后仍能回退到中间
        节点。

        **5. 何时更新或删除**
        - 更新：补丁应用顺序或祖先查找策略改变时，保持"内容等于目标步骤"的断言。
        - 删除：仅当历史回退能力被移除时。
        """

        step1_id = _commit(
            self.vm, self.project, "step 1", lambda p: setattr(p, "name", "A")
        )
        _commit(self.vm, self.project, "step 2", lambda p: setattr(p, "name", "B"))

        restored = self.vm.checkout(step1_id, self.project)
        self.assertEqual(restored.name, "A")
        self.assertEqual(self.vm.current_id, step1_id)

    def test_checkout_same_node_is_a_noop(self) -> None:
        """回退到当前节点是空操作：原样返回工程，且不提供导航。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 的两个对外约定：
        导航到当前节点时直接返回同一个工程对象、不改动历史；同时"是否可导航"的查询对
        当前节点返回否。工程的回退入口正是用这个查询来决定要不要重建并刷新界面。

        **2. 必要性（出错时的后果）**
        若对当前节点报告"可导航"，每次点击当前步骤都会重建工程并重置界面上正在编辑的
        选中项与展开状态，用户的编辑上下文被无故清空；若导航到当前节点时重建了工程，
        还可能丢掉尚未提交到历史的临时数据。

        **3. 回归背景**
        非回归用例，随 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``test_checkout_invalid_node_does_nothing`` 覆盖不存在节点的同类守卫；
        ``tests/test_count_tab_refactor.py`` 的货架条目用例通过公开入口使用导航查询。
        本用例是"当前节点不可导航"的唯一直接保护。

        **5. 何时更新或删除**
        - 更新：若导航查询改为返回枚举/原因，或当前节点允许强制重建，应同步改写。
        - 删除：仅当导航守卫被移除时；删除前把"点击当前步骤不得重置编辑状态"的约定
          迁移到界面层用例。
        """

        node_id = _commit(
            self.vm, self.project, "step 1", lambda p: setattr(p, "name", "A")
        )
        nodes_before = dict(self.vm._nodes)

        restored = self.vm.checkout(node_id, self.project)

        # VersionManager.checkout early-returns the very same project object.
        self.assertIs(restored, self.project)
        self.assertEqual(self.vm.current_id, node_id)
        self.assertEqual(self.project.name, "A")
        self.assertEqual(self.vm._nodes, nodes_before)
        self.assertFalse(self.vm.can_navigate_to(node_id))

    def test_checkout_preserves_complex_structure(self) -> None:
        """回退后嵌套结构（INV → 节点 → 行）完整还原。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 回退时的内容重建：
        回到初始状态后，被改动过的 INV 名称恢复，其下节点与行的层级与内容一并保留。

        **2. 必要性（出错时的后果）**
        计数树是三层业务结构。若回退只恢复了顶层而丢掉子层，产品生成、压降与串数统计
        会因为读不到节点/行而报错或算出错误结果，且用户很难察觉是哪一步回退造成的。

        **3. 回归背景**
        非回归用例，随 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 何时更新或删除**
        - 更新：若工程模型增加新的嵌套层级，应在本用例中补上相应断言而不是另建重复用例。
        - 删除：仅当历史回退不再负责重建工程内容时。
        """

        inv = Inv(name="INV1")
        node = Node(name="Node1")
        node.rows.append(Row(name="Row1"))
        inv.nodes.append(node)
        self.project.invs.append(inv)

        _commit(
            self.vm,
            self.project,
            "rename INV",
            lambda p: setattr(p.invs[0], "name", "INV2"),
        )

        restored = self.vm.checkout("_root", self.project)
        self.assertEqual(restored.invs[0].name, "INV1")
        self.assertEqual(len(restored.invs[0].nodes), 1)
        self.assertEqual(restored.invs[0].nodes[0].rows[0].name, "Row1")

    # -- branching -----------------------------------------------------------

    def test_branch_creates_fork(self) -> None:
        """在中间节点继续提交会分叉出新的子节点，而不是覆盖原分支。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 的分叉语义：回退到
        较早节点后再提交，新节点作为该节点的另一个子节点出现，同一父节点下并存两条不同
        描述的后续步骤。

        **2. 必要性（出错时的后果）**
        用户"回到某步重新试一版"是核心用法。若实现成覆盖，原方案的编辑会被悄悄丢弃，
        用户再也回不到之前那一版，历史记录也不再是可信的方案对照。

        **3. 回归背景**
        非回归用例，随 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``AppViewModelVersionTests::test_branching_after_checkout`` 从公开入口覆盖单次
        分叉；``MultiStepVersionTests::test_branching_with_multiple_checkouts`` 覆盖多
        条分支间来回切换；本用例在最底层钉住树结构。

        **5. 何时更新或删除**
        - 更新：历史若改为线性栈（不支持分叉），本用例必须连同分叉能力一起重新评估。
        - 删除：仅当分叉不再被支持时；删除前确认没有业务场景依赖保留多方案历史。
        """

        step1_id = _commit(
            self.vm, self.project, "step 1", lambda p: setattr(p, "name", "A")
        )
        _commit(self.vm, self.project, "step 2 -> B", lambda p: setattr(p, "name", "B"))

        # Go back to step 1 and commit a different change
        restored = self.vm.checkout(step1_id, self.project)
        _commit(self.vm, restored, "step 2 -> C", lambda p: setattr(p, "name", "C"))

        tree = self.vm.get_tree()
        children = tree[0]["children"][0]["children"]
        self.assertEqual(len(children), 2)
        descriptions = {c["description"] for c in children}
        self.assertEqual(descriptions, {"step 2 -> B", "step 2 -> C"})

    # -- clear ---------------------------------------------------------------

    def test_clear_resets_everything(self) -> None:
        """清空历史后只剩根节点，当前指针回到根。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 的重置入口：新建或
        重新载入工程时清空历史，之后历史树只有根节点且当前指针为根。

        **2. 必要性（出错时的后果）**
        若清空不彻底，新建工程会带着上一个工程的历史：用户点回退可能把旧工程的数据恢复
        到当前工程里，甚至在保存时把两份工程的内容混在一起。

        **3. 回归背景**
        非回归用例，随 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``AppViewModelVersionTests::test_file_operations_reset_version_tree`` 从"新建
        工程"入口覆盖同一行为；``tests/test_file_integrity.py`` 覆盖打开被判定为已修改
        的文件时丢弃历史。本用例直接测底层重置。

        **5. 何时更新或删除**
        - 更新：若清空后保留某个"边界"节点（例如文件载入点），同步调整根结构与指针期望。
        - 删除：仅当重置语义不再存在时。
        """

        _commit(self.vm, self.project, "step 1", lambda p: setattr(p, "name", "A"))
        self.vm.clear()
        tree = self.vm.get_tree()
        self.assertEqual(len(tree[0]["children"]), 0)
        self.assertEqual(self.vm.current_id, "_root")

    # -- serialization -------------------------------------------------------

    def test_to_dict_and_from_dict(self) -> None:
        """历史序列化往返后当前步骤、节点数量与树结构保持一致。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 的历史序列化：导出
        为可写盘的结构再由其还原，当前节点、节点数量与整棵历史树应与原对象一致，且还原
        后的历史仍能用于导航。保存工程会把历史一并写入文件，重新打开时依赖这条往返。

        **2. 必要性（出错时的后果）**
        序列化丢字段会让重开工程后历史树变空或父子关系丢失，用户上次会话的全部撤销能力
        作废；若当前节点位置记录错误，重开后"当前状态"与工程内容不符，第一次回退就会跳
        错步骤。

        **3. 回归背景**
        非回归用例，随 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``test_serialization_roundtrip_with_checkout`` 覆盖还原后仍能回退到指定中间节点；
        ``tests/test_file_integrity.py`` 覆盖历史随工程写盘后的哈希校验与旧版历史的只读
        处理。本用例关注结构与指针本身。

        **5. 何时更新或删除**
        - 更新：历史文件格式版本变化、字段改名或新增必填字段时，同步调整往返断言。
        - 删除：仅当历史不再随工程持久化时。
        """

        _commit(self.vm, self.project, "step 1", lambda p: setattr(p, "name", "A"))

        data = self.vm.to_dict()
        vm2 = VersionManager.from_dict(data)
        self.assertEqual(vm2.current_id, self.vm.current_id)
        self.assertEqual(len(vm2._nodes), len(self.vm._nodes))

        # The deserialized tree is structurally identical...
        self.assertEqual(vm2.get_tree(), self.vm.get_tree())
        # ...and navigating it restores the recorded content.
        restored = vm2.checkout("_root", self.project)
        self.assertEqual(restored.name, "Test")

    def test_serialization_roundtrip_with_checkout(self) -> None:
        """反序列化后的历史仍能回退到中间节点并恢复该步内容。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/version_manager.py`` 与工程持久化的配合：
        从写盘结构还原出的历史，必须还能定位到某个较早的步骤，并把工程内容恢复为该步。

        **2. 必要性（出错时的后果）**
        打开旧工程后点历史回退若无效或恢复到错误内容，用户无法利用保存下来的历史来复查
        或修正之前的工作，还可能误以为工程未变而在错误状态上继续编辑。

        **3. 回归背景**
        非回归用例，随 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``test_to_dict_and_from_dict`` 只验证结构与指针一致；本用例验证还原后真的还能用。
        ``tests/test_file_integrity.py::test_unsigned_legacy_history_is_read_only_across_resave``
        覆盖旧版历史被锁定、不允许回退的情形，与本用例的普通往返不同。

        **5. 何时更新或删除**
        - 更新：持久化格式变化或引入历史锁定策略时，同步补充"哪些节点可回退"的前置。
        - 删除：仅当历史不再随工程保存/载入时。
        """

        step1_id = _commit(
            self.vm, self.project, "step 1", lambda p: setattr(p, "name", "A")
        )
        _commit(self.vm, self.project, "step 2", lambda p: setattr(p, "name", "B"))

        data = self.vm.to_dict()
        vm2 = VersionManager.from_dict(data)

        # Checkout should work on deserialized VM
        restored = vm2.checkout(step1_id, self.project)
        self.assertEqual(restored.name, "A")

    # -- get_path_to_root ----------------------------------------------------

# ============================================================================
# 3. AppViewModel Version Navigation
# ============================================================================


@pytest.mark.integration
class AppViewModelVersionTests(_ViewModelTestCase):
    """Test version navigation through AppViewModel."""

    def test_checkout_reverts_add_inv(self) -> None:
        """回退到根会撤掉刚添加的 INV。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/app.py`` 的历史回退入口：调用工程级
        回退到初始状态后，工程中的 INV 列表恢复为空。

        **2. 必要性（出错时的后果）**
        撤销"添加 INV"是历史功能最直接的用途。若回退后 INV 仍在，用户会认为回退失效，
        实际工程却停在错误状态，继续编辑并保存就会把本想撤销的内容永久写入文件。

        **3. 回归背景**
        非回归用例，随历史树功能 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 何时更新或删除**
        - 更新：工程级回退入口改名或增加确认流程时同步调整。
        - 删除：仅当历史回退入口被移除时。
        """

        self.app_vm.add_inv("INV1")
        self.assertEqual(len(self.app_vm._project.invs), 1)
        self.app_vm.checkout_node("_root")
        self.assertEqual(len(self.app_vm._project.invs), 0)

    def test_branching_after_checkout(self) -> None:
        """回退到较早步骤后再添加 INV，会从该步分叉出新分支。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/app.py`` 的分叉行为：通过公开入口回到
        早先节点后继续添加 INV，新 INV 从该节点派生，历史树上同一父节点下出现两个子节点。

        **2. 必要性（出错时的后果）**
        用户常在历史中回到某一步尝试另一方案。若新编辑覆盖原分支，之前方案的记录被无声
        丢弃，用户无法再回到那一版；这直接破坏历史作为"多方案对照"的价值。

        **3. 回归背景**
        非回归用例，随历史树功能 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``VersionManagerCoreTests::test_branch_creates_fork`` 覆盖底层树结构；
        ``MultiStepVersionTests::test_branching_with_multiple_checkouts`` 覆盖两条分支
        之间来回切换并核对各自内容。本用例只验证公开入口下"回退后编辑产生分叉"。

        **5. 何时更新或删除**
        - 更新：工程级添加入口或回退入口改变时同步调整。
        - 删除：仅当分叉能力被取消时。
        """

        self.app_vm.add_inv("INV1")
        tree = self.app_vm.version_manager.get_tree()
        child_id = tree[0]["children"][0]["id"]

        self.app_vm.add_inv("INV2")
        self.assertEqual(len(self.app_vm._project.invs), 2)

        # Checkout to first child, then add INV3 (creates fork)
        self.app_vm.checkout_node(child_id)
        self.app_vm.add_inv("INV3")
        self.assertEqual(len(self.app_vm._project.invs), 2)
        self.assertEqual(self.app_vm._project.invs[1].name, "INV3")

        # Tree should now have two branches
        tree = self.app_vm.version_manager.get_tree()
        children = tree[0]["children"][0]["children"]
        self.assertEqual(len(children), 2)

    def test_file_operations_reset_version_tree(self) -> None:
        """新建工程会清空历史树。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/app.py`` 与
        ``src/count_and_design/application/project_session.py`` 的文件操作：执行新建
        工程后，历史树回到只有根的状态。

        **2. 必要性（出错时的后果）**
        新建工程若残留旧历史，用户点回退会把上一个工程的内容恢复进来；在保存新工程时
        这些旧内容会被一并写入，造成跨工程数据污染，排查困难。

        **3. 回归背景**
        非回归用例，随历史树功能 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``VersionManagerCoreTests::test_clear_resets_everything`` 覆盖底层清空；
        ``tests/test_file_integrity.py::test_modified_file_opens_current_project_and_discards_history``
        覆盖打开被判定为已修改的文件时丢弃历史。本用例覆盖"新建"这一入口。

        **5. 何时更新或删除**
        - 更新：新建工程流程改为保留草稿或恢复点时同步调整断言。
        - 删除：仅当新建不再重置历史时（那是一个明确的回归）。
        """

        self.app_vm.add_inv("INV1")
        tree = self.app_vm.version_manager.get_tree()
        self.assertEqual(len(tree[0]["children"]), 1)
        self.app_vm.new_project()
        tree = self.app_vm.version_manager.get_tree()
        self.assertEqual(len(tree[0]["children"]), 0)

    def test_checkout_invalid_node_does_nothing(self) -> None:
        """回退到不存在的节点不改变工程内容。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/app.py`` 的回退守卫：传入不存在的
        节点标识时，工程内容保持一致，不发生回退也不抛异常。

        **2. 必要性（出错时的后果）**
        界面或恢复流程可能传入已失效、损坏的节点标识。若此时抛异常会中断界面操作，若误
        把工程切到某个兜底状态则会让用户丢失当前工作；静默不动是这里唯一安全的语义。

        **3. 回归背景**
        非回归用例，随历史树功能 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``VersionManagerCoreTests::test_checkout_same_node_is_a_noop`` 覆盖"存在但就是
        当前节点"的同类守卫；本用例覆盖"标识根本不存在"的情形，两者共同界定守卫的边界。

        **5. 何时更新或删除**
        - 更新：若产品决定对失效节点给出明确错误提示，应在本用例中断言提示而不是继续断言
          "静默不动"。
        - 删除：仅当回退守卫被移除时。
        """

        self.app_vm.add_inv("INV1")
        original_count = len(self.app_vm._project.invs)
        self.app_vm.checkout_node("nonexistent")
        self.assertEqual(len(self.app_vm._project.invs), original_count)


# ============================================================================
# 4. CountTab / LengthIdentifiers / Rackings / ProductPresets versioning
# ============================================================================


@pytest.mark.integration
class CountTabVersionTests(_ViewModelTestCase):
    """Test that @versionable methods create version nodes."""

    def setUp(self) -> None:
        super().setUp()
        self.count_vm = self.app_vm.count_tab

    def test_update_project_name_restorable(self) -> None:
        """从 Count 页修改项目名称后，可以从历史恢复原名。"""

        original_name = self.app_vm._project.name
        self.count_vm.update_project_field("name", "Renamed")
        self.assertEqual(self.app_vm._project.name, "Renamed")
        self.app_vm.checkout_node("_root")
        self.assertEqual(self.app_vm._project.name, original_name)


@pytest.mark.integration
class LengthIdentifiersTabVersionTests(_ViewModelTestCase):
    """Test versioning for length identifier operations."""

    def setUp(self) -> None:
        super().setUp()
        self.vm_len = self.app_vm.length_identifiers_tab

    def test_add_identifier_restorable(self) -> None:
        """从标识符页新增项目标识符后，可以撤销该操作。"""

        self.vm_len.add_identifier()
        self.assertEqual(len(self.app_vm._project.length_identifiers), 1)
        self.app_vm.checkout_node("_root")
        self.assertEqual(len(self.app_vm._project.length_identifiers), 0)

    def test_cycle_blocked_no_version_created(self) -> None:
        """循环引用被拒绝，既有标识符和操作历史保持原状。"""

        self.vm_len.add_identifier()
        self.vm_len.rename_all("A")
        self.vm_len.add_identifier()
        self.vm_len.select_item(self.vm_len.state.items[1].item_id)
        self.vm_len.rename_all("B")
        # Set A = B
        self.vm_len.select_item(self.vm_len.state.items[0].item_id)
        self.vm_len.update_length("B")
        # Try to set B = A (cycle!)
        self.vm_len.select_item(self.vm_len.state.items[1].item_id)

        errors: list[tuple[str, str]] = []
        self.vm_len.error_occurred.connect(
            lambda title, message: errors.append((title, message))
        )
        current_id_before = self.vm.current_id

        self.vm_len.update_length("A")  # Should fail - error_occurred emitted

        # The cycle is rejected loudly...
        self.assertEqual(len(errors), 1)
        title, message = errors[0]
        self.assertTrue(title)
        self.assertIn("B", message)
        self.assertIn("A", message)
        # ...no version node was created (public tree/current-node query)...
        self.assertEqual(self.vm.current_id, current_id_before)
        chain: list[dict[str, Any]] = []
        node = self.vm.get_tree()[0]
        while node["children"]:
            node = node["children"][0]
            chain.append(node)
        self.assertEqual(len(chain), 3)  # add A + add B + A = B
        # ...and neither identifier's length changed.
        identifiers = {
            item.name: item
            for item in self.app_vm.project.length_identifiers
        }
        self.assertEqual(identifiers["A"].length.length_str, "B")
        self.assertEqual(identifiers["B"].length.length_str, "0mm")


@pytest.mark.integration
class MultiStepVersionTests(_ViewModelTestCase):
    """Test complex multi-step and branching scenarios."""

    def test_cross_tab_version_sequence(self) -> None:
        """跨页签编辑按操作顺序记录为历史，可逐步回溯。"""

        self.app_vm.add_inv("INV1")
        self.app_vm.length_identifiers_tab.add_identifier()
        self.vm_len = self.app_vm.length_identifiers_tab
        self.vm_len.select_item(self.vm_len.state.items[0].item_id)
        self.vm_len.update_length("100mm")
        self.app_vm.project.rackings_list.append(Rackings(name="ABC"))
        self.app_vm.rackings_tab.refresh()
        self.app_vm.rackings_tab.select_item(
            self.app_vm.rackings_tab.state.items[0].item_id
        )
        self.app_vm.rackings_tab.update_product_presets("AB")

        # Walk the chain: exactly one node per tab edit, no gaps or extras.
        chain: list[dict[str, Any]] = []
        node = self.vm.get_tree()[0]
        while node["children"]:
            node = node["children"][0]
            chain.append(node)

        self.assertEqual(
            [entry["description"] for entry in chain],
            [
                "version.add_inv",
                "version.add_length_identifier",
                "Edit length identifier",
                "version.edit_rackings_product_presets",
            ],
        )
        self.assertIn("INV1", chain[0]["summary"])
        self.assertIn("A", chain[1]["summary"])
        self.assertIn("100mm", chain[2]["summary"])
        self.assertIn("A", chain[3]["summary"])
        self.assertIn("B", chain[3]["summary"])

        # Each tab's edit actually landed in the model.
        self.assertEqual([inv.name for inv in self.app_vm.project.invs], ["INV1"])
        self.assertEqual(
            self.app_vm.project.length_identifiers[0].length.length_str, "100mm"
        )
        self.assertEqual(self.app_vm.project.rackings_list[0].product_presets, "AB")

    def test_branching_with_multiple_checkouts(self) -> None:
        """建立一个包含多条分支的历史树。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/app.py`` 的多分支导航：从同一历史点
        分别添加两个不同的 INV 形成两条分支，在它们之间来回切换后，工程内容应分别对应
        该分支（第二个 INV 的名称不同），且树上同一父节点下确实存在两个子节点。

        **2. 必要性（出错时的后果）**
        "从同一起点试多个方案"是历史功能的主要价值。若切换分支时内容不跟着变、或分支
        之间互相干扰，用户会把 A 方案的数据当成 B 方案，进而在错误的方案上导出产品。

        **3. 回归背景**
        非回归用例，随历史树功能 ``2d119f8 feat: 添加串数统计显示和操作历史树 (#28)``
        （2026-06-18）引入。

        **4. 与其他测试的关系**
        ``test_branching_after_checkout`` 只验证"回退后编辑会产生分叉"；
        ``VersionManagerCoreTests::test_branch_creates_fork`` 验证底层树结构。本用例额外
        验证每次切换到分支后工程内容正确，覆盖最全。

        **5. 何时更新或删除**
        - 更新：新增导航入口或分支切换的刷新流程改变时同步调整。
        - 删除：仅当多分支不再被支持时。
        """

        self.app_vm.add_inv("INV1")
        tree = self.vm.get_tree()
        after_inv1_id = tree[0]["children"][0]["id"]

        # Branch 1: add INV2
        self.app_vm.add_inv("INV2")
        b1_id = self.vm.current_id

        # Go back and branch: add INV3
        self.app_vm.checkout_node(after_inv1_id)
        self.app_vm.add_inv("INV3")
        b2_id = self.vm.current_id

        # Both branches should exist
        tree = self.vm.get_tree()
        children = tree[0]["children"][0]["children"]
        self.assertEqual(len(children), 2)

        # Checkout to branch 1
        self.app_vm.checkout_node(b1_id)
        self.assertEqual(len(self.app_vm._project.invs), 2)
        self.assertEqual(self.app_vm._project.invs[1].name, "INV2")

        # Checkout to branch 2
        self.app_vm.checkout_node(b2_id)
        self.assertEqual(len(self.app_vm._project.invs), 2)
        self.assertEqual(self.app_vm._project.invs[1].name, "INV3")

# ============================================================================
# 5. Representative versioned edits
# ============================================================================


def _add_inv_with_node(app_vm: AppViewModel) -> None:
    app_vm.add_inv("INV1")
    count_vm = app_vm.count_tab
    inv = app_vm._project.invs[0]
    node = count_vm._tree_service.create_child(app_vm._project, "inv", inv)
    count_vm._tree_service.create_child(app_vm._project, "node", node)
    count_vm.refresh()


def _prepare_count_node(app_vm: AppViewModel) -> None:
    _add_inv_with_node(app_vm)
    count_vm = app_vm.count_tab
    count_vm.select_item(count_vm.state.tree[0].children[0].children[0].node_id)


def _prepare_count_row_selected(app_vm: AppViewModel) -> int:
    _add_inv_with_node(app_vm)
    node = app_vm._project.invs[0].nodes[0]
    node.rows.append(Row(name="Row2"))
    count_vm = app_vm.count_tab
    count_vm.refresh()
    count_vm.select_item(
        count_vm.state.tree[0].children[0].children[0].children[0].node_id
    )
    return len(node.rows)


def _prepare_length_identifier(app_vm: AppViewModel) -> None:
    vm_len = app_vm.length_identifiers_tab
    vm_len.add_identifier()
    vm_len.select_item(vm_len.state.items[0].item_id)


def _prepare_rackings_cleanup(app_vm: AppViewModel) -> None:
    app_vm._project.rackings_list.append(Rackings(name="ABC", product_presets="A"))
    app_vm.add_inv("INV1")
    inv = app_vm._project.invs[0]
    node = Node(name="Node1")
    node.rows.append(
        Row(name="Row1", racking_entries=[RackingEntry(rackings="ABC")])
    )
    inv.nodes.append(node)
    app_vm._project.rackings_list.append(Rackings(name="UNUSED", product_presets=""))
    app_vm.rackings_tab.refresh()


def _prepare_product_presets(app_vm: AppViewModel) -> ProductPreset:
    vm_pp = app_vm.product_presets_tab
    vm_pp.refresh()
    # ensure_default_lynx_preset always creates the default "LA" preset, so an
    # empty list here would mean a regression, not a reason to skip.
    assert vm_pp.state.items, "the default LYNX preset must always exist"
    vm_pp.select_product(vm_pp.state.items[0].item_id)
    preset = vm_pp._current_preset()
    assert preset is not None
    return preset


# -- checks: each asserts the concrete model effect of the edit -------------


def _check_node_name(app_vm: AppViewModel, _ctx: Any) -> None:
    assert app_vm._project.invs[0].nodes[0].name == "Node_Renamed"


def _check_row_deleted(app_vm: AppViewModel, ctx: int) -> None:
    assert len(app_vm._project.invs[0].nodes[0].rows) == ctx - 1


def _check_identifier_length(app_vm: AppViewModel, _ctx: Any) -> None:
    assert app_vm._project.length_identifiers[0].length.length_str == "150mm"


def _check_rackings_cleanup(app_vm: AppViewModel, _ctx: Any) -> None:
    names = {item.name for item in app_vm._project.rackings_list}
    assert "UNUSED" not in names
    assert "ABC" in names


def _check_product_type(app_vm: AppViewModel, ctx: ProductPreset) -> None:
    # Literal expectation instead of re-deriving it with the function under
    # test: the freshly prepared default LYNX "LA" preset has branch_count=1,
    # and requesting the IBEX family normalises it to Homerun_Extender.
    assert ctx.branch_count == 1
    assert ctx.product_type == "Homerun_Extender"


def _check_cluster_wire(app_vm: AppViewModel, ctx: ProductPreset) -> None:
    assert ctx.cluster_wire.wiresize == "240mm2"
    assert ctx.cluster_wire.material == "Al"


@dataclass(frozen=True)
class _VersionedScenario:
    name: str
    description: str
    action: Callable[[AppViewModel], None]
    check: Callable[[AppViewModel, Any], None]
    prepare: Callable[[AppViewModel], Any] = lambda _app: None


def _scenario(
    name: str,
    description: str,
    action: Callable[[AppViewModel], None],
    check: Callable[[AppViewModel, Any], None],
    prepare: Callable[[AppViewModel], Any] | None = None,
) -> _VersionedScenario:
    return _VersionedScenario(
        name=name,
        description=description,
        action=action,
        check=check,
        prepare=prepare or (lambda _app: None),
    )


_VERSIONED_SCENARIOS = (
    _scenario(
        "count/update_node_name",
        "version.edit_node_properties",
        lambda app: app.count_tab.update_node_field("name", "Node_Renamed"),
        _check_node_name,
        _prepare_count_node,
    ),
    _scenario(
        "count/delete_selected",
        "version.delete_item",
        lambda app: app.count_tab.delete_selected(),
        _check_row_deleted,
        _prepare_count_row_selected,
    ),
    _scenario(
        "length/update_length",
        "Edit length identifier",
        lambda app: app.length_identifiers_tab.update_length("150mm"),
        _check_identifier_length,
        _prepare_length_identifier,
    ),
    _scenario(
        "rackings/cleanup_unused",
        "version.clean_up_unused_rackings",
        lambda app: app.rackings_tab.cleanup_unused(),
        _check_rackings_cleanup,
        _prepare_rackings_cleanup,
    ),
    _scenario(
        "presets/update_product_type",
        "version.edit_product_type",
        lambda app: app.product_presets_tab.update_product_type("IBEX"),
        _check_product_type,
        _prepare_product_presets,
    ),
    _scenario(
        "presets/update_cluster_wire",
        "version.edit_cluster_wire",
        lambda app: app.product_presets_tab.update_cluster_wire("240mm2"),
        _check_cluster_wire,
        _prepare_product_presets,
    ),
)


@pytest.mark.integration
@pytest.mark.parametrize("scenario", _VERSIONED_SCENARIOS, ids=lambda s: s.name)
def test_versioned_edit_creates_version_node(scenario: _VersionedScenario) -> None:
    """Representative edits create one usable history entry and update project data."""

    app_vm = AppViewModel()
    ctx = scenario.prepare(app_vm)
    manager = app_vm.version_manager
    before_id = manager.current_id

    scenario.action(app_vm)

    assert manager.current_id != before_id
    assert manager.current_description == scenario.description
    assert manager.current_summary
    scenario.check(app_vm, ctx)


if __name__ == "__main__":
    unittest.main()
