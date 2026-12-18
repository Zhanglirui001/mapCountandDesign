from __future__ import annotations

import unittest
from dataclasses import dataclass, field

import pytest

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QListWidget

from count_and_design.gui.viewmodels import AppViewModel
from count_and_design.gui.viewmodels.property_clipboard import PropertyClipboard
from count_and_design.gui.views.product_presets_tab import ProductPresetsTab
from count_and_design.gui.views.pv_panels_tab import PVPanelsTab
from count_and_design.gui.views.rackings_tab import RackingsTab
from count_and_design.models import ProductPreset, PVPanelInfo, Rackings

pytestmark = pytest.mark.integration


class PropertyClipboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # conftest guarantees a QApplication exists before this runs.
        cls.app = QApplication.instance()

    def _send_shortcut(
        self,
        widget,
        source_id: str,
        target_id: str,
    ) -> None:
        widget.show()
        self.app.processEvents()
        item_list: QListWidget = widget._list

        def row_for(item_id: str) -> int:
            for row in range(item_list.count()):
                if item_list.item(row).data(Qt.ItemDataRole.UserRole) == item_id:
                    return row
            self.fail(f"List item not found: {item_id}")

        item_list.setCurrentRow(row_for(source_id))
        item_list.setFocus()
        QTest.keyClick(item_list, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        item_list.setCurrentRow(row_for(target_id))
        QTest.keyClick(item_list, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
        self.app.processEvents()
        widget.close()

    def test_rackings_shortcuts_copy_all_properties_except_name(self) -> None:
        """在支架页按复制/粘贴快捷键，应整份搬走除名字以外的属性，并保留目标名字。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/rackings_tab.py`` 中支架属性的复制与粘贴约定，
        以及 ``src/count_and_design/gui/views/rackings_tab.py`` 把列表上的复制、粘贴快捷键接到
        这两个命令的接线。使用者在支架列表里选中一条已配置好的支架，按复制键，再选中另一条按
        粘贴键，期望源支架的产品预设字母串与间隙延长件清单（名称与数量）整份覆盖到目标上，
        而目标自己的名字保持不变；延长件清单还必须是独立副本，之后编辑目标不会牵动源支架。

        **2. 必要性（出错时的后果）**
        支架的产品预设字母串和延长件数量是生成与物料统计的输入。如果粘贴顺手把目标改了名，
        用户会在没有察觉的情况下重命名一条正在使用的支架，列表、引用与统计随之中断；如果延长件
        清单与源支架共享同一份数据，用户在目标上调整数量会连带改掉源支架的数量，最终生成的
        物料数量悄然出错，而且从界面上完全看不出是复制带来的问题。

        **3. 回归背景**
        非回归用例：被测的复制粘贴能力由 ``b437e48``「添加属性复制粘贴功能」（2026-07-17）引入，
        本用例与该提交同批落地。``git log --oneline -- src/count_and_design/gui/viewmodels/property_clipboard.py``
        只返回这一个提交，三个页面的视图模型与视图对剪贴板的引用也只在同一提交出现，此后没有
        针对该行为的缺陷修复，因此不叠加 ``regression`` 标记（当前只有模块级 ``integration`` 标记）。

        **4. 与其他测试的关系**
        ``tests/test_services.py`` 的 ``test_tree_copy_paste_sequence`` 保护计数页工程树的复制粘贴，
        走的是另一套树服务机制，不经过属性剪贴板；``tests/test_agent3_node_derived_properties.py``
        与 ``tests/test_agent3_workflow_ui.py`` 保护的是节点级粘贴必须断开识别来源；
        ``tests/test_viewmodels.py`` 中涉及支架页的用例只覆盖改名、清理与局部刷新。本用例是支架
        属性复制粘贴行为唯一的保护。

        **5. 何时更新或删除**
        - 更新：复制范围变化时（例如允许连名字一起复制、或让用户挑选要复制的字段）同步改写断言；
          支架模型新增字段后，应确认本用例仍能反映“除名字外整份覆盖”，必要时补一条断言。
        - 删除：仅当支架页不再支持属性复制粘贴、或改由另一套机制实现时。删除前要把“除名字外的
          全部属性必须整体且独立地搬过去”这条约定迁移到新入口对应的用例中。
        """
        app_vm = AppViewModel()
        source = Rackings("Source", product_presets="AB", gap_extenders=[("GA", 2)])
        target = Rackings("Target", product_presets="C", gap_extenders=[])
        app_vm._project.rackings_list = [source, target]
        app_vm.rackings_tab.refresh()

        self._send_shortcut(
            RackingsTab(app_vm.rackings_tab),
            app_vm.rackings_tab._key_for(source),
            app_vm.rackings_tab._key_for(target),
        )

        self.assertEqual(target.name, "Target")
        self.assertEqual(target.product_presets, "AB")
        self.assertEqual(target.gap_extenders, [("GA", 2)])
        self.assertIsNot(target.gap_extenders, source.gap_extenders)

    def test_product_preset_shortcuts_deep_copy_every_dataclass_field(self) -> None:
        """在产品预设页复制粘贴，应逐个字段覆盖目标，且嵌套对象保持独立副本。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/product_presets_tab.py`` 的产品预设复制与粘贴
        约定，以及 ``src/count_and_design/gui/views/product_presets_tab.py`` 的快捷键接线：用户在
        预设列表里选中一条配置完整的预设，按复制键，再选中另一条按粘贴键后，除名字外每个字段都应
        取自源预设——包括备注、产品类型、支线数、线材规格与股数、支线坐标清单——目标原有取值被
        完整替换；同时嵌套线材对象与支线清单是各自独立的副本，名字仍是目标自己的。断言使用的
        是一组写死的已知字段期望值，而不是用剪贴板自己的字段遍历加深拷贝公式现算，以免期望与
        实现同源、实现错了测试也一起错。

        **2. 必要性（出错时的后果）**
        产品预设是生成物料清单与长度展开的输入。若粘贴漏掉某个字段，用户以为配置已经复制过去，
        目标却仍沿用旧值，生成出的线号、保险丝与长度与预期不符，且要逐字段人工比对才能发现；
        若嵌套的线材对象或支线坐标清单与源预设共享同一份数据，用户在目标上改一处规格会连带
        改掉源预设，等于悄悄改花了两条产品；若名字被覆盖，列表出现重名或名称引用错乱，下游按
        名称取用的流程全部对不上。

        **3. 回归背景**
        非回归用例：与 ``b437e48``「添加属性复制粘贴功能」（2026-07-17）同批引入，此后
        ``src/count_and_design/gui/viewmodels/property_clipboard.py`` 没有新的提交，也没有针对
        字段覆盖或深拷贝的缺陷修复。附注：期望值写法在 2026-10 的测试整改中由“复算”改为“写死
        一组已知字段”（见 ``tests/AUDIT-tests.md`` 对自证式期望的记录），属于测试强度加固，
        不是产品缺陷修复，故仍不加 ``regression`` 标记。

        **4. 与其他测试的关系**
        本文件另外三条用例分别覆盖支架页、光伏板页与剪贴板本身；其中光伏板用例只比较顶层电气
        字段，本条是唯一深入到嵌套线材与支线坐标清单、验证“每个字段都搬过去且不共享对象”的
        用例。``tests/test_viewmodels.py`` 中产品预设页的用例覆盖备注、刷新与清理等编辑行为，
        不触及复制粘贴。本用例是产品预设属性复制粘贴的唯一保护。

        **5. 何时更新或删除**
        - 更新：产品预设模型新增字段时，把该字段的期望值补进这组硬编码断言；复制范围变化
          （例如允许复制名字）时同步改写。
        - 删除：仅当产品预设页不再支持属性复制粘贴时。删除前要把“除名字外所有字段整体覆盖、
          可变容器必须深拷贝”迁移到替代入口的用例中。
        """
        app_vm = AppViewModel()
        source = ProductPreset(name="A", remarks="source", branch_count=2)
        source.branch_cu_wire.strands = "19"
        target = ProductPreset(name="B", remarks="target")
        app_vm._project.product_presets.extend([source, target])
        app_vm.product_presets_tab.refresh()

        self._send_shortcut(
            ProductPresetsTab(app_vm.product_presets_tab),
            app_vm.product_presets_tab._key_for(source),
            app_vm.product_presets_tab._key_for(target),
        )

        # A hard-coded known-good field set (not the clipboard's own
        # fields-plus-deepcopy formula): the name stays, every other field is
        # taken over from the source.
        self.assertEqual(target.name, "B")
        self.assertEqual(target.remarks, "source")
        self.assertEqual(target.product_type, "IBEX")
        self.assertEqual(target.branch_count, 2)
        self.assertEqual(target.branch_cu_wire.wiresize, "none")
        self.assertEqual(target.branch_cu_wire.strands, "19")
        self.assertEqual(len(target.branch_lines), 2)
        self.assertEqual([line.index for line in target.branch_lines], [1, 2])
        self.assertEqual(target.branch_lines[0].coordinate_positive.to_mm(), 0.0)
        # ...while the mutable containers stay aliases-free deep copies.
        self.assertIsNot(target.branch_lines, source.branch_lines)
        self.assertIsNot(target.branch_cu_wire, source.branch_cu_wire)

    def test_pv_panel_shortcuts_copy_properties_and_preserve_name(self) -> None:
        """在光伏板页复制粘贴，应覆盖电气参数并保留目标面板名字。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/pv_panels_tab.py`` 的面板属性复制与粘贴约定，
        以及 ``src/count_and_design/gui/views/pv_panels_tab.py`` 的快捷键接线：用户在产品列表里
        选中一块已配置好的光伏板，按复制键，再选中另一块按粘贴键，目标面板的组件工作电压、
        工作电流与每串组件数应全部取自源面板，而名字仍是目标自己的；断言以整块面板对象相等的
        形式一次性核对这三项参数与名字。

        **2. 必要性（出错时的后果）**
        组件工作电压与每串组件数相乘就是系统电压，它是压降计算与串数统计的直接输入。若粘贴漏掉
        其中一项、或把数值写到别的参数上，系统电压随之算错，用户会按错误的电压与串数去选择线缆
        与保险丝，存在选型不足的隐患；若名字被覆盖，面板列表与产品预设之间的名称引用错位，
        压降计算按名称匹配面板时会找不到对应项，原本能算出的结果变成缺失。

        **3. 回归背景**
        非回归用例：光伏板属性复制粘贴与 ``b437e48``「添加属性复制粘贴功能」（2026-07-17）同批
        引入，剪贴板模块此后没有新的提交，也没有针对面板参数复制的缺陷修复，故不叠加
        ``regression`` 标记（当前只有模块级 ``integration`` 标记）。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 中光伏板页的用例覆盖未使用标记、系统电压展示与未引用项清理，
        不覆盖复制粘贴；``tests/test_voltage_drop.py`` 覆盖压降计算本身，是这些电气参数的下游
        消费者。本用例是光伏板属性复制粘贴的唯一保护，也是唯一以整对象相等核对复制结果的用例。

        **5. 何时更新或删除**
        - 更新：光伏板模型新增对用户可见的电气字段（例如新的电压或温度参数）时，扩展整对象期望，
          让新增字段也纳入复制范围核对；复制范围变化时同步改写。
        - 删除：仅当光伏板页不再支持属性复制粘贴时。删除前要把“电气参数整体覆盖、名字保留”
          迁移到替代编辑入口的用例中。
        """
        app_vm = AppViewModel()
        source = PVPanelInfo(vmp=41.5, imp=13.2, module_per_string=24, name="Source")
        target = PVPanelInfo(vmp=1.0, imp=2.0, module_per_string=3, name="Target")
        app_vm._project.pv_panels = [source, target]
        app_vm.pv_panels_tab.refresh()

        self._send_shortcut(
            PVPanelsTab(app_vm.pv_panels_tab),
            app_vm.pv_panels_tab._key(source),
            app_vm.pv_panels_tab._key(target),
        )

        self.assertEqual(target, PVPanelInfo(41.5, 13.2, 24, "Target"))

    def test_new_dataclass_fields_are_discovered_without_a_copy_list(self) -> None:
        """复制应动态发现数据类字段，模型新增字段无需改动复制代码即可被粘贴覆盖。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/property_clipboard.py`` 的核心约定：复制时按
        数据类声明的字段动态发现要搬运的字段，而不是维护一份手写的字段清单，因此模型以后新增
        字段会自动进入复制范围。用例用一个现场定义的数据类验证这条约定：复制之后再修改源对象的
        可变字段，粘贴到目标上的仍是复制当时的取值，且目标与源的容器是各自独立的对象；名字字段
        不属于复制范围，目标名字保持不变。

        **2. 必要性（出错时的后果）**
        支架、产品预设与光伏板三个页面共用这套剪贴板。若复制退化成依赖一份固定清单，模型新增
        字段时清单很容易被忘记同步：用户在页面上执行复制粘贴，自认为属性已经整体搬过去，新增的
        那项却静默保持目标旧值，界面上没有任何提示，直到生成物料或导出时才发现参数不对；可变
        容器若被共享，后续编辑目标还会反过来改掉源对象。这条约定保证“新增字段零改动即可被复制
        粘贴覆盖”，也保证粘贴出来的是独立副本。

        **3. 回归背景**
        非回归用例：剪贴板模块由 ``b437e48``「添加属性复制粘贴功能」（2026-07-17）随功能引入，
        本用例与其同批落地。``git log --oneline -- src/count_and_design/gui/viewmodels/property_clipboard.py``
        仅返回该提交，此后没有针对字段发现或深拷贝的缺陷修复，故不叠加 ``regression`` 标记
        （当前只有模块级 ``integration`` 标记）。

        **4. 与其他测试的关系**
        本文件另外三条用例分别从支架、产品预设、光伏板三个页面验证复制粘贴的实际效果，属于下游
        使用方；本条直接验证剪贴板本身对字段的动态发现与深拷贝能力，是它们的上游机制保护，也是
        唯一不绑定具体业务模型、能够发现“新字段被漏掉”的用例。``tests/test_services.py`` 的树复制
        粘贴走另一套机制，与这里的属性剪贴板无关。

        **5. 何时更新或删除**
        - 更新：剪贴板改为显式字段清单、白名单或其它复制策略时，本用例必须重写以表达新约定，
          而不是删除。
        - 删除：仅当属性剪贴板被整体移除、各页面改用各自的复制实现时。删除前需在至少一条页面
          用例中保留“新增字段会被自动纳入复制范围”的检查。
        """
        @dataclass
        class FutureModel:
            name: str
            future_property: list[int] = field(default_factory=list)

        source = FutureModel("Source", [1, 2, 3])
        target = FutureModel("Target", [9])
        clipboard = PropertyClipboard()

        self.assertTrue(clipboard.copy_from(source))
        source.future_property.append(4)
        self.assertTrue(clipboard.paste_into(target))

        self.assertEqual(target.name, "Target")
        self.assertEqual(target.future_property, [1, 2, 3])
        self.assertIsNot(target.future_property, source.future_property)


if __name__ == "__main__":
    unittest.main()
