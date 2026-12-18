import unittest
from unittest.mock import patch

import pytest

from PySide6.QtCore import QAbstractTableModel, Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableView,
)

from count_and_design.gui.views.count_tab import CountTab
from count_and_design.gui.views.length_identifiers_tab import LengthIdentifiersTab
from count_and_design.gui.views.product_presets_tab import ProductPresetsTab
from count_and_design.gui.views.pv_panels_tab import PVPanelsTab
from count_and_design.gui.views.rackings_tab import RackingsTab
from count_and_design.gui.views.widgets import LengthEdit, ProjectTypeEdit
from count_and_design.gui.viewmodels import AppViewModel
from count_and_design.models import (
    IBEXBranchCoordinate,
    Inv,
    Length,
    LengthIdentifier,
    Node,
    ProductPreset,
    Project,
    PVPanelInfo,
    RackingEntry,
    Rackings,
    Row,
    Wire,
)

pytestmark = pytest.mark.integration


def _homerun_preset(name: str) -> ProductPreset:
    """A minimal drawable Homerun Extender preset with a two-way 1ft run."""

    return ProductPreset(
        name=name,
        product_type="Homerun_Extender",
        branch_count=1,
        branch_lines=[IBEXBranchCoordinate(1, Length("1ft"), Length("1ft"))],
        pv_panel="Panel",
        external_cu_wire=Wire("12AWG", "Cu"),
        product_total_length=Length("0ft"),
    )


def _app_with_inv(name: str = "INV1") -> AppViewModel:
    """An ``AppViewModel`` holding a single inverter."""

    app_vm = AppViewModel()
    app_vm.add_inv(name)
    return app_vm


def _results_table(
    app_vm: AppViewModel, *, show: bool = False
) -> tuple[CountTab, QTableView]:
    """Build a stats ``CountTab`` and return it with its results table."""

    widget = CountTab(app_vm.count_tab)
    table = widget.findChild(QTableView, "resultsTable")
    assert table is not None
    if show:
        widget.show()
    return widget, table


def _capture_emissions(signal) -> list[object]:
    """Record a Qt signal's emissions for a later negative assertion."""

    events: list[object] = []
    signal.connect(events.append)
    return events


def _displayed_mm(display: str) -> float:
    """The millimetre value of a display like ``"= 3.00 ft (914.4 mm)"``."""

    return float(display.rsplit("(", 1)[1].removesuffix("mm)").strip())


def _rackings_merge_setup() -> AppViewModel:
    """Project with two rackings referenced by one row, first one selected."""

    app_vm = AppViewModel()
    inv = Inv(name="INV1")
    node = Node(name="Node1")
    node.rows.append(
        Row(
            name="Row1",
            racking_entries=[
                RackingEntry(rackings="AAA"),
                RackingEntry(rackings="BBB"),
            ],
        )
    )
    inv.nodes.append(node)
    app_vm._project.invs.append(inv)
    app_vm._project.rackings_list.extend(
        [
            Rackings(name="AAA", product_presets="A"),
            Rackings(name="BBB", product_presets="B"),
        ]
    )
    app_vm.rackings_tab.refresh()
    item_id = app_vm.rackings_tab.state.items[0].item_id
    app_vm.rackings_tab.select_item(item_id)
    return app_vm


class ViewModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # conftest guarantees a QApplication exists before this runs.
        cls.app = QApplication.instance()


    def test_count_tab_selection_builds_editor_state(self) -> None:
        """选中工程树中的逆变器后，计数器页必须发布指向该对象的编辑器状态。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的“树选中到编辑器状态”契约：在项目结构里选中一台逆变器后，对外发布的状态必须说明当前编辑的是哪一类对象、对象叫什么（此处为逆变器 INV1）。计数器页只据此渲染右侧属性表单，选中动作本身不改动业务数据。

        **2. 必要性（出错时的后果）**
        计数器页是用户录入逆变器、节点与 Row 的主入口。一旦选中树节点后编辑器不再标明对象类型与名称，右侧属性区会给出错误的表单、甚至绑定到另一个对象，用户修改的并不是他以为的那一行；这些错误会一路带进产品生成与出图，属于策略类事故，往往在已经生成错误物料清单后才被发现。

        **3. 回归背景**
        非回归用例：本用例与计数页视图模型由 ``d4354f1``「前端架构切换到BFF模式」（2026-04-27）随前端架构一并引入，此后没有针对该选择行为的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_count_tab_refactor.py`` 覆盖 Alt+1/2/3 展开层级与树层级推导，不检查选中后的编辑器状态；``tests/test_ordering.py`` 覆盖多选后的排序与重排；``tests/test_undo_redo.py`` 覆盖版本回退。它们都不验证“单选决定编辑器类型与名称”，本用例是该契约的最小保护。

        **5. 何时更新或删除**
        - 更新：编辑器状态新增对象类型、重命名对象类型取值，或允许同时编辑多个对象时，同步扩展这里的观察点，而不是另建一条近乎重复的用例。
        - 删除：仅当计数器页不再以“树选中到编辑器状态”的方式暴露编辑目标时。若改为直接持有领域对象，应把“选中对象必须决定正在编辑谁”这条约定迁移到新入口。
        """
        app_vm = AppViewModel()
        app_vm.add_inv("INV1")
        count_vm = app_vm.count_tab
        root = count_vm.state.tree[0]
        inv_node = root.children[0]
        count_vm.select_item(inv_node.node_id)
        self.assertEqual(count_vm.state.editor.kind, "inv")
        self.assertEqual(count_vm.state.editor.name, "INV1")

    def test_project_type_default_is_stored_and_legacy_empty_value_is_migrated(self) -> None:
        """工程类型必须有默认值，且旧文件里的空值要按默认值迁移并展示。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/project.py`` 的工程类型约定：新建工程默认即为 IBEX；从旧格式读入时，历史文件里空白的工程类型也要落成 IBEX；应用层视图模型与计数器页编辑器都必须显示这个默认值，让用户在界面上看到的类型与真正参与生成的类型一致。

        **2. 必要性（出错时的后果）**
        工程类型决定后续产品生成与出图走 IBEX 还是 LYNX 规则。若旧文件里的空值原样带下去，用户会得到一个类型未知的工程，生成时可能直接报错，或按错误的产品族生成整套连接器与线缆，现场物料与图纸全部对不上；若界面显示空而模型里另有一个值，用户还会在错误的假设下继续录入。

        **3. 回归背景**
        非回归用例：与 ``f9da241``「添加压降错误信息溯源」（2026-07-17）同批引入，锁定的不是此前的缺陷行为；旧文件空值迁移属于兼容契约，但没有单独的修复提交，故不叠加 ``regression`` 标记。

        **4. 与其他测试的关系**
        ``tests/test_voltage_drop.py`` 从压降校验角度验证非法工程类型会被报出；``tests/test_product_generation.py`` 覆盖两种工程类型下的产品生成差异。本用例是唯一同时覆盖“默认值、旧文件空值迁移、界面展示”三处的用例。

        **5. 何时更新或删除**
        - 更新：默认工程类型变化，或旧文件迁移规则变化（例如空值改为继承上一次选择）时同步修改。
        - 删除：仅当工程类型不再有默认值或旧格式不再需要兼容时；删除前应把“历史空值必须落为可生成的有效类型”迁移到读取旧文件的用例中。
        """
        self.assertEqual(Project().project_type, "IBEX")
        self.assertEqual(Project.from_dict({"project_type": ""}).project_type, "IBEX")
        app_vm = AppViewModel()
        self.assertEqual(app_vm._project.project_type, "IBEX")
        self.assertEqual(app_vm.count_tab.state.editor.project_type, "IBEX")

    def test_rackings_created_product_resolves_existing_length_identifier(self) -> None:
        """由 Rackings 字母自动补齐的产品必须复用工程里已有的长度标识符。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/product_presets_tab.py`` 与长度标识符注册表之间的绑定：当用户在支架页填入产品字母、系统据此补齐产品预设时，补齐出来的产品必须挂到工程当前的长度标识符表上；此后修改标识符的定义长度，该产品的总长度与支线坐标显示要同步更新，界面上给出的毫米换算也要一致。

        **2. 必要性（出错时的后果）**
        用户先用字母引用产品、再回头调整长度标识符，是常规工作流。若补齐出来的产品没有挂到工程的标识符表上，标识符改长度时它不会跟着变，用户看到的是旧长度却以为已经生效，最终生成出长度错误的线缆清单；界面毫米显示也会与实际取值不符，核对时无从判断哪一个数字才是真的。

        **3. 回归背景**
        回归用例，锁定 ``f577026``「fix: 引入IdentifierRegistry以解决长度解析滞后问题」（2026-08-13）。该缺陷是长度标识符的解析结果滞后于修改：产品与支线坐标引用的是过期的长度。修复引入统一的标识符注册表并让产品在补齐时绑定到该注册表，本用例断言绑定关系与随后改长度时的联动。

        **4. 与其他测试的关系**
        ``tests/test_services.py`` 覆盖标识符与产品在模型/服务层的替换与绑定；``tests/test_undo_redo.py`` 覆盖标识符修改的版本记录。本用例是唯一从界面入口（支架页填字母、产品页改长度）验证“补齐产品复用现有标识符”的用例，覆盖的是端到端的输入通道。

        **5. 何时更新或删除**
        - 更新：长度标识符注册表语义变化、或产品补齐时机变化时同步修改；若新增其它“按字母补产品”的入口，应在此参数化而不是另写用例。
        - 删除：仅当产品不再需要引用工程级长度标识符时；删除前必须把“标识符改动要传导到引用它的产品与支线坐标”迁移到新的绑定用例。
        """
        app_vm = AppViewModel()
        project = app_vm.project
        project.length_identifiers.append(
            LengthIdentifier(name="Motor", length=Length("3ft"))
        )
        project.rebind_length_identifiers()
        project.rackings_list.append(Rackings(name="R", product_presets=""))
        app_vm._push_project()

        rackings_item = app_vm.rackings_tab.state.items[0]
        app_vm.rackings_tab.select_item(rackings_item.item_id)
        app_vm.rackings_tab.update_product_presets("M")
        preset = project.get_product_preset("M")
        self.assertIsNotNone(preset)
        assert preset is not None
        self.assertIs(
            preset.product_total_length.registry,
            project.identifier_registry,
        )

        self.assertTrue(app_vm.product_presets_tab.select_object(preset))
        app_vm.product_presets_tab.update_product_total_length("1*Motor")
        app_vm.product_presets_tab.update_branch_coordinate_positive(1, "1Motor")
        app_vm.product_presets_tab.refresh()

        self.assertAlmostEqual(preset.product_total_length.to_ft(), 3.0)
        self.assertAlmostEqual(
            preset.branch_lines[0].coordinate_positive.to_ft(), 3.0
        )
        project.length_identifiers[0].length.set_length_str("5ft")
        self.assertAlmostEqual(preset.product_total_length.to_ft(), 5.0)
        self.assertAlmostEqual(
            preset.branch_lines[0].coordinate_positive.to_ft(), 5.0
        )
        self.assertAlmostEqual(
            _displayed_mm(
                app_vm.product_presets_tab.state.detail.length_displays[
                    "product_total_length"
                ]
            ),
            914.4,
            places=1,
        )

    def test_branch_count_automatically_selects_product_family(self) -> None:
        """修改支线数量必须自动切换产品族，界面不得再让用户手选产品类型。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/product_presets_tab.py`` 中支线数量与产品族的对应规则：支线数为 1 时产品族为 Homerun Extender，为 0 时退化为 Placeholder，为 3 及以上为 IBEX，同时支线坐标条目数量与之一致；对应地，产品页视图不能再用下拉框让用户选择产品类型，而应以只读方式展示模型算出的类型。

        **2. 必要性（出错时的后果）**
        支线数量与产品族必须一致，产品生成才知道该产出几路支线、用哪种连接器与主线。若两者脱节，用户改完支线数却仍按旧产品族生成，会得到支线数量对不上、物料缺失或多余的清单；若界面还保留手选产品类型，用户可能选出与支线数矛盾的组合，系统不会纠正，错误一路进入出图。

        **3. 回归背景**
        回归用例，锁定 ``a6a7d9f``「fix: 修复homerun extender的长度计算错误」（2026-08-25）。该缺陷是 Homerun Extender 在支线数量变化时的长度口径出错；修复把产品族与支线数量绑定并同步支线坐标，本用例断言 1/0/3 三种数量下的产品族与条目数。

        **4. 与其他测试的关系**
        ``tests/test_product_generation.py`` 覆盖各产品族在给定支线数量下的线缆与标签生成；``tests/test_undo_redo.py`` 覆盖支线数量修改的版本记录。本用例覆盖的是界面入口处的“数量决定产品族”，属于生成逻辑的上游输入通道。

        **5. 何时更新或删除**
        - 更新：产品族划分规则变化（例如新增支线数区间）或支线坐标结构变化时，同步修改这里的分支数据。
        - 删除：仅当产品族不再由支线数量决定、改为用户在别处显式选择时；删除前要把“数量与产品族必须一致”的校验约定迁移到新入口。
        """
        app_vm = AppViewModel()
        preset = ProductPreset(name="Z", branch_count=2)
        app_vm.project.product_presets.append(preset)
        vm = app_vm.product_presets_tab
        vm.refresh()
        self.assertTrue(vm.select_object(preset))

        vm.update_branch_count("1")
        self.assertEqual(preset.product_type, "Homerun_Extender")
        self.assertEqual(len(preset.branch_lines), 1)

        vm.update_branch_count("0")
        self.assertEqual(preset.product_type, "Placeholder")
        self.assertEqual(preset.branch_lines, [])

        vm.update_branch_count("3")
        self.assertEqual(preset.product_type, "IBEX")
        self.assertEqual(len(preset.branch_lines), 3)

        tab = ProductPresetsTab(vm)
        self.assertFalse(
            any(
                "Homerun_Extender"
                in [combo.itemText(i) for i in range(combo.count())]
                for combo in tab.findChildren(QComboBox)
            )
        )
        type_display = tab.findChild(QLineEdit, "productTypeDisplay")
        self.assertIsNotNone(type_display)
        assert type_display is not None
        self.assertTrue(type_display.isReadOnly())
        self.assertEqual(type_display.text(), "IBEX")

    def test_internal_al_threshold_is_editable_and_exposed_in_state(self) -> None:
        """内部主线铜铝转接阈值必须可编辑，并以统一长度格式回显。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/product_presets_tab.py`` 中内部主线铜铝转接阈值的编辑行为：新建产品预设时该阈值有默认值，用户修改后要写入模型，并同步回显到编辑器状态与长度换算显示中，让界面上的文本与实际取值一致。

        **2. 必要性（出错时的后果）**
        该阈值决定内部主线在什么长度上从铜切换到铝。若编辑不生效或回显仍是旧值，用户会按界面上显示的数字判断转接点，实际生成却按另一个阈值选材，会出现本该用铜的段用了铝（或相反），载流与压降都不达标；而回显格式不一致还会让用户误以为输入被拒绝。

        **3. 回归背景**
        回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。该提交补齐了内部主线的铜铝转接阈值这一参数及其编辑入口，修复的是此前缺少该阈值导致内部主线选材无法按长度控制的问题。

        **4. 与其他测试的关系**
        ``tests/test_internal_al_threshold.py`` 覆盖阈值在序列化、默认值与外部阈值之间的取用规则；``tests/test_undo_redo.py`` 覆盖产品预设字段修改的版本记录。本用例是唯一从界面入口验证“该阈值可编辑且回显一致”的用例，覆盖上游输入通道。

        **5. 何时更新或删除**
        - 更新：默认阈值变化、或长度回显格式统一调整时同步修改。
        - 删除：仅当该阈值被移除或改由外部阈值统一承担时；删除前要把“内部主线转接点可按长度调节”的约定迁移到替代参数。
        """
        app_vm = AppViewModel()
        preset = ProductPreset(name="Z", branch_count=3)
        app_vm.project.product_presets.append(preset)
        vm = app_vm.product_presets_tab
        vm.refresh()
        self.assertTrue(vm.select_object(preset))

        self.assertEqual(vm.state.detail.internal_al_threshold, "100ft")

        vm.update_internal_al_threshold("25ft")
        QApplication.processEvents()

        self.assertAlmostEqual(preset.internal_al_threshold.to_ft(), 25.0)
        self.assertEqual(vm.state.detail.internal_al_threshold, "25ft")
        self.assertAlmostEqual(
            _displayed_mm(vm.state.detail.length_displays["internal_al_threshold"]),
            7620.0,
            places=1,
        )

    @pytest.mark.regression
    def test_rejected_length_input_reports_error_and_reverts_editor(self) -> None:
        """回归：被拒绝的长度输入必须给出错误提示，且不得滞留在输入框中。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/product_presets_tab.py`` 对非法长度输入的处理：当用户输入维度不一致的值时，要发出一次错误提示，模型保留此前的有效值，并触发一次延迟刷新把编辑器输入框回退到该有效值，界面不得继续显示被拒绝的文本。

        **2. 必要性（出错时的后果）**
        如果输入框仍显示被拒绝的文本，用户会以为这个长度已经生效，而模型里保存的是旧值；后续生成按旧值计算，用户核对时看到的是屏幕上的新数字，两者矛盾且无从察觉，会直接产出长度错误的线缆清单。提示与回退必须成对出现：只有提示没有回退，等于把错误留在界面上。

        **3. 回归背景**
        回归用例。缺陷是向长度输入框填入维度非法的值后，错误弹窗虽然弹出，但被拒绝的文本仍残留在输入框，与模型中的有效值不一致。修复提交 ``5247ad5``「fix: 修复外部主线连接器使用错误的问题」（2026-08-24），该提交在 ``src/count_and_design/gui/viewmodels/product_presets_tab.py`` 中补上了“拒绝非法输入后回退界面到当前有效值”的延迟刷新，随后追加了 ``regression`` 标记。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_invalid_identifier_length_does_not_open_error_dialog`` 覆盖长度标识符页的同类非法输入，区别是该页要求只做行内提示、不弹对话框；``tests/test_viewmodels.py`` 的 ``test_length_edit_shows_trailing_operator_error_inline`` 覆盖输入控件本身的行内报错。本用例专门覆盖产品预设页的“弹窗提示 + 输入框回退”组合。

        **5. 何时更新或删除**
        - 更新：错误提示方式（对话框改为行内）、回退时机或刷新机制变化时同步修改。
        - 删除：仅当产品预设页不再直接编辑长度、或非法输入改为在输入阶段就被控件拦截时；删除前要把“被拒绝的值不得留在界面上”的约定迁移到新的输入控件用例。
        """
        app_vm = AppViewModel()
        project = app_vm.project
        preset = ProductPreset(name="Z", branch_count=1)
        project.product_presets.append(preset)

        vm = app_vm.product_presets_tab
        vm.refresh()
        self.assertTrue(vm.select_object(preset))

        negative = preset.branch_lines[0].coordinate_negative
        negative.set_length_str("2ft")

        errors: list[tuple[str, str]] = []
        vm.error_occurred.connect(lambda title, message: errors.append((title, message)))
        state_updates: list[int] = []
        vm.state_changed.connect(lambda _state: state_updates.append(1))

        vm.update_branch_coordinate_negative(1, "0")  # bare number → dim=0

        # Error dialog would have been shown for the dimension error.
        self.assertEqual(len(errors), 1)
        # The model keeps its previous valid value.
        self.assertEqual(negative.length_str, "2ft")
        # A revert refresh must be scheduled and run: the editor fields are
        # rebuilt so the rejected text does not linger in the input box.
        updates_at_rejection = len(state_updates)
        QApplication.processEvents()
        self.assertGreater(len(state_updates), updates_at_rejection)
        # Rebuilt editor state carries the reverted text.
        branch_entries = vm.state.detail.branch_lines
        self.assertEqual(branch_entries[0], ("1", "0mm", "2ft"))

    def test_project_type_editor_never_masks_an_invalid_model_value(self) -> None:
        """工程类型下拉编辑器不得用第一项掩盖模型里的非法值。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/widgets.py`` 中工程类型编辑控件的取值约定：控件初始不预选任何一项；当模型给出空值或非法值时，控件应保持“未选中、文本为空”，如实暴露问题；只有收到合法值时才显示它。控件不允许自作主张地把第一项当作默认值。

        **2. 必要性（出错时的后果）**
        工程类型决定生成走 IBEX 还是 LYNX。如果控件在模型值为空时默默显示第一项，用户看到的是一个合法类型、以为工程没问题，实际模型里仍是空值，生成时要么报错要么按错误类型出图；这类“界面掩盖数据问题”的行为会让用户在错误前提下继续录入很久。

        **3. 回归背景**
        非回归用例：与 ``f9da241``「添加压降错误信息溯源」（2026-07-17）同批引入，锁定的是控件取值约定而非某个已修复缺陷，因此不叠加 ``regression`` 标记。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_project_type_default_is_stored_and_legacy_empty_value_is_migrated`` 覆盖默认值与旧文件迁移；``tests/test_voltage_drop.py`` 覆盖非法工程类型会被校验报出。本用例是唯一直接验证编辑控件不掩盖空值/非法值的用例。

        **5. 何时更新或删除**
        - 更新：控件取值来源变化、或新增合法工程类型时同步修改。
        - 删除：仅当工程类型不再由下拉控件编辑时；删除前要把“界面必须如实反映模型取值、不得代填默认”的约定迁移到新控件。
        """
        editor = ProjectTypeEdit()
        editor.set_value("")
        self.assertEqual(editor.currentIndex(), -1)
        self.assertEqual(editor.currentText(), "")
        editor.set_value("IBEX")
        self.assertEqual(editor.currentText(), "IBEX")

    def test_count_tab_results_are_semantic_and_hide_empty_breakdowns(self) -> None:
        """计数器页的统计结果必须是真实计数，且空的分项不得渲染成占位条目。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/editor.py`` 构造只读统计结果的方式：统计区给出逆变器、节点、Row、串数的真实计数；空工程下各分项应为空集合、明细为空，而不是含占位行的假条目；组合指标属性只是统计与压降两组的拼接，不能反过来当作数据来源。

        **2. 必要性（出错时的后果）**
        统计面板是用户核对“录入了多少内容”的唯一入口。若空工程显示出占位条目，用户会以为已经存在逆变器或 Row 而去排查不存在的对象；若统计数字只是把展示分组原样回显，输入发生变化时数字不会跟着变，用户会基于错误数量判断录入是否完成，漏录的节点可能一直不被发现。

        **3. 回归背景**
        非回归用例：与 ``11a35ce``「添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板」（2026-07-16）随统计面板功能一并引入，此后未针对该口径的修复提交。

        **4. 与其他测试的关系**
        ``tests/test_services.py`` 覆盖统计服务在真实数据上的计数与求和口径；``tests/test_count_tab_refactor.py`` 覆盖树与展开行为。本用例覆盖的是编辑器状态的语义化分组与“空即不显示”，属于统计结果的呈现层，不与服务层口径重复。

        **5. 何时更新或删除**
        - 更新：统计分组增删、或空结果的表示方式改变时同步修改。
        - 删除：仅当统计面板不再使用这类分组结果时；删除前应确认仍有用例覆盖“空数据不产生占位条目”。
        """
        app_vm = AppViewModel()
        results = app_vm.count_tab.state.editor.results

        self.assertTrue(results.statistics)
        self.assertTrue(results.voltage)
        # Real derived counts, not the ``metrics`` property restating itself.
        self.assertEqual(
            [(metric.label, metric.value) for metric in results.statistics],
            [
                ("INV Count", "0"),
                ("Node Count", "0"),
                ("Row Count", "0"),
                ("String Count", "0"),
            ],
        )
        self.assertEqual(results.breakdowns[0].items, ())
        self.assertEqual(results.breakdowns[1].items, ())
        self.assertEqual(results.breakdowns[2].items, ())
        self.assertIsNotNone(results.detail)
        self.assertEqual(results.detail.rows, ())

    def test_negative_special_row_is_reported_and_reset_to_zero(self) -> None:
        """箱体位置不得为负：非法输入要提示并归零，编辑器状态同步为 0。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 对节点箱体位置的负值处理：用户输入负数时，要弹出一次错误提示，把模型中的位置归零，并让编辑器状态显示为 0，避免负值进入后续计算与生成。

        **2. 必要性（出错时的后果）**
        箱体位置被用于排布与接线定位。负值在几何计算中会产生无意义的偏移，可能把注塑件或连接器放到图纸之外，生成出位置错误的产品与单线图，现场按图施工必然对不上；提前提示并归零能让用户立刻知道输入不被接受。

        **3. 回归背景**
        回归用例，锁定 ``210e85c``「fix: 添加Special Row负值校验」（2026-09-01）。该提交新增了负值校验与提示，修复的是负数可以不经阻拦地写入箱体位置并流入生成的问题。

        **4. 与其他测试的关系**
        ``tests/test_file_integrity.py`` 与 ``tests/test_main_window_controllers.py`` 覆盖从旧文件载入负值时的确认与归一化；``tests/test_services.py`` 覆盖明细中该列的正常展示。本用例覆盖的是界面录入通道上的负值拦截，与载入通道的用例互补。

        **5. 何时更新或删除**
        - 更新：校验规则变化（例如允许负数但给出警告、或改为其它默认值）时同步修改提示文案断言与期望值。
        - 删除：仅当箱体位置不再接受用户输入或被移除时；删除前要把“非法位置不得进入生成”的约定迁移到新的输入方。
        """
        app_vm = AppViewModel()
        node = Node(name="Node1", special_row=2)
        app_vm.project.invs.append(Inv(name="INV1", nodes=[node]))
        app_vm._push_project()
        node_id = app_vm.count_tab.state.tree[0].children[0].children[0].node_id
        app_vm.count_tab.select_item(node_id)
        errors: list[tuple[str, str]] = []
        app_vm.count_tab.error_occurred.connect(
            lambda title, message: errors.append((title, message))
        )

        app_vm.count_tab.update_node_field("special_row", "-3")

        self.assertEqual(node.special_row, 0.0)
        self.assertEqual(app_vm.count_tab.state.editor.special_row, 0.0)
        self.assertEqual(len(errors), 1)
        self.assertIn("cannot be negative", errors[0][1])

    def test_row_results_do_not_include_sibling_row_details(self) -> None:
        """单行压降结果只能列出所选 Row 自己的产品，不得混入兄弟行。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/editor.py`` 在行级明细中的筛选口径：完成一次压降计算后，选中某个 Row 时应只列出属于该 Row 的产品，相邻 Row 的产品不得出现。

        **2. 必要性（出错时的后果）**
        用户按行核对压降与产品配置。若明细把兄弟行的产品也列进来，用户会以为该行装了更多产品，据此刻画出的压降与物料数量都会偏大；按行排查异常时也会被误导到错误的 Row 上，定位时间成倍增加。

        **3. 回归背景**
        非回归用例：与 ``11a35ce``「添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板」（2026-07-16）随压降结果展示引入。此前审查曾指出该用例只验证空结果，整改后补齐了先完成计算、再逐行核对的步骤，使用例名与行为一致；锁定的不是某个已修复缺陷。

        **4. 与其他测试的关系**
        ``tests/test_voltage_drop.py`` 覆盖压降计算本身与按行取产品的服务层口径；``tests/test_voltage_navigation.py`` 覆盖从问题定位跳转到对应对象。本用例覆盖界面结果层“按所选行过滤产品”的呈现，不重复计算逻辑。

        **5. 何时更新或删除**
        - 更新：行级明细改为跨行汇总、或产品归属口径变化时同步修改。
        - 删除：仅当行级压降明细被移除时；删除前要把“结果只能包含所选行的产品”的约定迁移到新的结果视图。
        """
        app_vm = AppViewModel()
        app_vm._project.product_presets = [
            _homerun_preset("A"),
            _homerun_preset("B"),
        ]
        app_vm._project.pv_panels = [
            PVPanelInfo(name="Panel", module_per_string=20, vmp=40.0, imp=10.0)
        ]
        app_vm._project.racking_pitch = Length("10ft")
        app_vm._project.rackings_list = [
            Rackings(name="RA", product_presets="A"),
            Rackings(name="RB", product_presets="B"),
        ]
        inv = Inv(name="INV1")
        node = Node(name="Node1")
        node.rows.extend(
            (
                Row(
                    name="Row1",
                    racking_entries=[RackingEntry("RA", Length("0ft"))],
                ),
                Row(
                    name="Row2",
                    racking_entries=[RackingEntry("RB", Length("0ft"))],
                ),
            )
        )
        inv.nodes.append(node)
        app_vm._project.invs.append(inv)
        app_vm._push_project()
        count_vm = app_vm.count_tab
        request = count_vm.create_voltage_calculation_request()
        self.assertIsNotNone(request)
        report = count_vm.calculate_voltage_request(request)
        self.assertTrue(count_vm.accept_voltage_report(request, report))

        row1_node = count_vm.state.tree[0].children[0].children[0].children[0]
        count_vm.select_item(row1_node.node_id)

        results = count_vm.state.editor.results
        self.assertEqual(results.breakdowns, ())
        self.assertEqual(results.detail.title, "Product Voltage Drop")
        # A calculated report must list exactly the selected Row's products.
        self.assertEqual(len(results.detail.rows), 1)
        self.assertEqual(results.detail.rows[0][1], "A")

        row2_node = count_vm.state.tree[0].children[0].children[0].children[1]
        count_vm.select_item(row2_node.node_id)
        row2_rows = count_vm.state.editor.results.detail.rows
        self.assertEqual(len(row2_rows), 1)
        self.assertEqual(row2_rows[0][1], "B")

    def test_voltage_status_activation_carries_semantic_row_target(self) -> None:
        """压降状态必须携带可定位到具体 Row 的语义目标，定位按钮才起作用。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/editor.py`` 与 ``src/count_and_design/gui/views/count_tab.py`` 的联动：当压降结果不可用并给出原因时，状态里要带上“问题出在哪个对象、哪个字段”的语义目标（此处指向出错 Row 及其支架引用字段），界面上的定位按钮只在用户点击后发出该目标，按钮所在区域的双击不应误触发。

        **2. 必要性（出错时的后果）**
        用户看到压降不可用时，唯一能快速修好的通道就是定位按钮。若目标丢失或指向错误的层级，用户会在树里迷路，或改到另一行的支架引用，压降依旧算不出来；双击误触发则该提示会在用户尚未看清时就被消费掉。

        **3. 回归背景**
        非回归用例：与 ``f9da241``「添加压降错误信息溯源」（2026-07-17）随错误溯源功能一并引入，锁定的是新功能的目标语义与触发方式，不是此前的缺陷行为。

        **4. 与其他测试的关系**
        ``tests/test_voltage_drop.py`` 覆盖问题对象与字段的判定；``tests/test_voltage_navigation.py`` 覆盖从问题跳转到对应编辑位置的完整流程。本用例覆盖结果状态中目标的语义内容与按钮触发条件，是导航流程的上游契约。

        **5. 何时更新或删除**
        - 更新：目标结构（对象类型、字段标识）或按钮触发方式变化时同步修改。
        - 删除：仅当压降状态不再提供问题定位时；删除前要把“错误必须可回溯到具体对象与字段”的约定迁移到新的诊断入口。
        """
        app_vm = AppViewModel()
        row = Row(name="Broken Row", racking_entries=[RackingEntry(rackings="Missing")])
        node = Node(name="Node1", rows=[row])
        app_vm._project.invs.append(Inv(name="INV1", nodes=[node]))
        app_vm._push_project()
        request = app_vm.count_tab.create_voltage_calculation_request()
        self.assertIsNotNone(request)
        report = app_vm.count_tab.calculate_voltage_request(request)
        self.assertTrue(app_vm.count_tab.accept_voltage_report(request, report))

        status = app_vm.count_tab.state.editor.results.voltage[2]
        missing = status.activation
        self.assertIsNotNone(missing)
        self.assertEqual(missing.path, "INV1 / Node1 / Broken Row")
        self.assertEqual(missing.source.object_kind, "row")
        self.assertIs(missing.source.object_ref, row)
        self.assertEqual(missing.source.primary_field, "racking_entries[0].rackings")

        widget = CountTab(app_vm.count_tab)
        widget.show()
        self.app.processEvents()
        activated: list[object] = []
        widget.voltage_issue_activated.connect(activated.append)
        locate_button = widget.findChild(QPushButton, "voltageLocateButton")
        self.assertIsNotNone(locate_button)
        QTest.mouseDClick(locate_button.parentWidget(), Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertEqual(activated, [])
        QTest.mouseClick(locate_button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertEqual(activated, [missing])

    def test_branch_focus_keys_use_list_position_not_business_index(self) -> None:
        """支线字段的定位键必须用列表位置，而不是业务编号。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/product_presets_tab.py`` 为支线坐标字段建立定位键的方式：键按支线在列表中的顺序生成，用户点击某条支线时才能聚焦到对应的输入框；支线自身携带的业务编号（可能不连续或带前缀）不得用来拼键。

        **2. 必要性（出错时的后果）**
        当产品预设的支线编号不连续（例如历史数据里是 3、7）时，用业务编号拼出的键在界面上找不到控件，用户点“定位”没有任何反应，问题支线无法被修正；更糟的是键可能命中列表里另一条支线，把用户带到错误的输入框，改错支线的坐标。

        **3. 回归背景**
        回归用例，锁定 ``08b8ca7``「提高溯源精度」（2026-07-17）。该提交改进了压降问题的定位精度，本用例随之引入以确认支线定位按列表位置而非业务编号，防止定位再次偏移。

        **4. 与其他测试的关系**
        ``tests/test_voltage_navigation.py`` 覆盖整体定位流程与字段键的使用；``tests/test_viewmodels.py`` 的 ``test_voltage_status_activation_carries_semantic_row_target`` 覆盖行级目标的语义内容。本用例专门覆盖支线这一层键的生成规则，是导航能否落到正确输入框的关键前提。

        **5. 何时更新或删除**
        - 更新：定位键命名规则变化、或支线列表结构变化时同步修改。
        - 删除：仅当支线字段不再需要定位时；删除前要把“定位必须落到列表中的实际条目”的约定迁移到新的键生成逻辑。
        """
        app_vm = AppViewModel()
        preset = ProductPreset(
            name="A",
            branch_count=2,
            branch_lines=[
                IBEXBranchCoordinate(3, Length("0mm"), Length("0mm")),
                IBEXBranchCoordinate(7, Length("1Bad"), Length("1mm")),
            ],
        )
        app_vm._project.product_presets = [preset]
        app_vm._push_project()
        app_vm.product_presets_tab.select_object(preset)
        widget = ProductPresetsTab(app_vm.product_presets_tab)
        widget.show()
        self.app.processEvents()

        self.assertIn("branch_lines[0].coordinate_positive", widget._voltage_fields)
        self.assertIn("branch_lines[1].coordinate_positive", widget._voltage_fields)
        self.assertNotIn("branch_lines[6].coordinate_positive", widget._voltage_fields)

    def test_count_tab_expansion_persists(self) -> None:
        """树节点的展开状态必须在刷新后保留。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的展开状态管理：用户展开某些节点后，视图模型刷新重建结构时要沿用这些展开标记，界面不会把用户撑开的层级又收回去。

        **2. 必要性（出错时的后果）**
        用户常常展开若干逆变器与节点来连续核对。若每次刷新都重置展开状态，用户每改一个字段就要重新逐层展开，长工程下几乎无法工作；反复收起还会让人误以为子节点被删除。

        **3. 回归背景**
        非回归用例：与 ``d4354f1``「前端架构切换到BFF模式」（2026-04-27）随前端架构引入，此后未见针对展开状态的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_count_tab_refactor.py`` 覆盖 Alt+1/2/3 触发的层级展开与选中变化；``tests/test_ordering.py`` 覆盖排序/重排后的树。本用例只锁定“刷新不丢展开标记”，与层级展开的显式操作互补。

        **5. 何时更新或删除**
        - 更新：展开状态的存储方式或刷新时机变化时同步修改。
        - 删除：仅当树不再需要跨刷新保持展开状态时；删除前应确认用户仍有稳定的方式查看深层节点。
        """
        app_vm = AppViewModel()
        app_vm.add_inv("INV1")
        count_vm = app_vm.count_tab
        root = count_vm.state.tree[0]
        count_vm.set_expanded_ids([root.node_id])
        count_vm.refresh()
        self.assertTrue(count_vm.state.tree[0].expanded)

    def test_selection_and_expansion_reuse_existing_tree_items(self) -> None:
        """选择与展开不得重建树对象，也不得顺带触发压降计算。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 与 ``src/count_and_design/gui/views/count_tab.py`` 的复用约定：当结构没有变化、只是切换选中项或展开某个节点时，发布的树结构与界面条目应与之前是同一批对象，界面据此只更新选中/展开状态，而不是整棵树推倒重建；这类交互也不应触发压降计算。

        **2. 必要性（出错时的后果）**
        大工程下每次点选都重建整棵树会明显卡顿，滚动位置与展开状态也会丢失；更严重的是顺带触发压降计算会让用户每次点一下就跑一次重计算，界面长时间无响应，还可能把正在编辑的输入打断。

        **3. 回归背景**
        回归用例，锁定 ``29f2c93``「fix：生成single line；产品结构表性能改进」（2026-07-24）。该提交针对计数页结构的性能问题，让选择/展开路径复用已有树对象并避免隐含计算；本用例随之引入以防止性能退化与误触发。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_field_updates_do_not_emit_full_editor_refresh`` 覆盖字段修改只发结果变更、不发整页刷新；``test_project_structure_interactions_do_not_implicitly_calculate_voltage_drop`` 覆盖结构交互不隐含计算。本用例从“对象是否复用”的角度补充同一性能约定。

        **5. 何时更新或删除**
        - 更新：树状态结构或渲染策略变化时同步修改；若改为不可变结构，应改为断言渲染代价而非对象同一性。
        - 删除：仅当计数页不再维护长驻树控件时；删除前要把“选择/展开不得触发整树重建与隐含计算”的约定迁移到新界面实现。
        """
        app_vm = AppViewModel()
        inv = Inv(name="INV1", nodes=[Node(name="Node1", rows=[Row(name="Row1")])])
        app_vm._project.invs.append(inv)
        app_vm._push_project()
        count_vm = app_vm.count_tab
        widget = CountTab(count_vm)
        widget.show()
        self.app.processEvents()
        tree_state = count_vm.state.tree
        node_id = tree_state[0].children[0].children[0].node_id
        existing_item = widget._item_lookup[node_id]

        with patch.object(
            count_vm._voltage_drop_service,
            "calculate",
            wraps=count_vm._voltage_drop_service.calculate,
        ) as calculate:
            count_vm.select_item(node_id)
            existing_item.setExpanded(True)
            self.app.processEvents()

        self.assertIs(count_vm.state.tree, tree_state)
        self.assertIs(widget._item_lookup[node_id], existing_item)
        self.assertEqual(calculate.call_count, 0)

    def test_manual_voltage_report_is_rebound_and_preserved_after_edits(self) -> None:
        """计算报告要绑定回当前工程对象，过期报告必须被拒绝。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 接收后台压降报告的规则：报告基于工程快照算出，接收时要把它内部引用的对象重新指向当前工程里的同一对象，之后的定位与展示才落到用户真正在编辑的对象；工程一旦被修改，同一份报告就必须被视为过期而拒绝接收，且界面上已展示的压降结果在修改后仍保留，直到用户重新计算。

        **2. 必要性（出错时的后果）**
        如果报告里的引用仍指向快照副本，用户点“定位”会跳到一个并不存在于工程树里的对象，或高亮错误的位置；如果过期报告被接受，用户看到的是修改前的压降结论却以为已刷新，会据此判断线缆是否合格，得出错误结论。结果在修改后直接消失则会打断用户连续编辑。

        **3. 回归背景**
        回归用例，锁定 ``29f2c93``「fix：生成single line；产品结构表性能改进」（2026-07-24）。该提交把压降计算改为基于快照的后台计算并引入“接收时重绑定、过期即拒绝”的规则，本用例锁定这一行为以防回退。

        **4. 与其他测试的关系**
        ``tests/test_voltage_drop.py`` 覆盖压降计算与问题判定本身；``tests/test_viewmodels.py`` 的 ``test_voltage_button_runs_background_calculation`` 覆盖后台计算的启动与收尾。本用例专门覆盖报告接收阶段的引用重绑定与过期拒绝，属于结果生命周期管理。

        **5. 何时更新或删除**
        - 更新：快照/版本号机制或重绑定规则变化时同步修改。
        - 删除：仅当压降改为同步即时计算时；删除前要把“结果必须对应到当前工程对象且不得接收过期结果”的约定迁移到新机制。
        """
        app_vm = AppViewModel()
        row = Row(name="Broken", racking_entries=[RackingEntry(rackings="Missing")])
        node = Node(name="Node1", rows=[row])
        app_vm._project.invs.append(Inv(name="INV1", nodes=[node]))
        app_vm._push_project()
        count_vm = app_vm.count_tab
        request = count_vm.create_voltage_calculation_request()
        self.assertIsNotNone(request)
        report = count_vm.calculate_voltage_request(request)
        snapshot_issue_ref = report.issues[0].source.object_ref
        self.assertIsNot(snapshot_issue_ref, row)
        self.assertTrue(count_vm.accept_voltage_report(request, report))
        self.assertIs(report.issues[0].source.object_ref, row)
        previous_voltage = count_vm.state.editor.results.voltage

        count_vm.update_project_field("address", "Changed")

        self.assertEqual(count_vm.state.editor.results.voltage, previous_voltage)
        self.assertFalse(count_vm.accept_voltage_report(request, report))

    def test_voltage_button_runs_background_calculation(self) -> None:
        """压降按钮要启动后台计算，完成后收起进度并留下结果。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/count_tab.py`` 的压降计算入口：点击按钮后在后台线程完成计算，进度指示在计算期间可见、结束后隐藏，计算完成后视图模型标记为已有压降结果，界面不再持有进行中的任务。

        **2. 必要性（出错时的后果）**
        计数页编辑与压降计算若在同一线程，计算期间界面会完全冻结，用户以为程序卡死；若结束后进度条不消失，用户会反复点击或以为仍在计算，实际结果早已就绪，白白等待。任务句柄若未清理，重复点击还会叠加多个计算。

        **3. 回归背景**
        回归用例，锁定 ``29f2c93``「fix：生成single line；产品结构表性能改进」（2026-07-24）。该提交把压降计算移出界面线程并管理进度与任务收尾，本用例锁定“后台运行 + 完成后清理”的行为。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_manual_voltage_report_is_rebound_and_preserved_after_edits`` 覆盖结果接收与过期拒绝；``tests/test_voltage_drop.py`` 覆盖计算本身。本用例覆盖的是界面侧的任务生命周期（启动、进度、收尾），与结果正确性互补。

        **5. 何时更新或删除**
        - 更新：计算改为其它并发模型（进程、协程）或进度指示变化时同步修改等待方式与断言。
        - 删除：仅当压降计算不再是显式触发的后台任务时；删除前要把“计算不得阻塞界面且任务须收尾”的约定迁移到新实现。
        """
        app_vm = AppViewModel()
        widget = CountTab(app_vm.count_tab)
        widget.show()

        QTest.mouseClick(widget._voltage_button, Qt.MouseButton.LeftButton)
        worker = widget._voltage_worker
        assert worker is not None
        spy = QSignalSpy(worker.finished)
        # Wait on the worker's finished signal instead of sampling the private
        # worker attribute on a fixed thread-timing loop.
        for _ in range(200):
            self.app.processEvents()
            if spy.count():
                break
            QTest.qWait(5)
        self.assertEqual(spy.count(), 1)
        for _ in range(100):
            self.app.processEvents()
            if widget._voltage_worker is None:
                break

        self.assertIsNone(widget._voltage_worker)
        self.assertTrue(app_vm.count_tab.has_voltage_report)
        self.assertFalse(widget._voltage_progress.isVisible())

    def test_field_updates_do_not_emit_full_editor_refresh(self) -> None:
        """字段修改只能发布结果变更，不得发布整页编辑器刷新。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的刷新粒度：修改工程级字段后，应只发出结果变更通知，让界面更新计算结果而保留当前正在编辑的表单；不得发出整页状态刷新，否则输入控件会被重建。

        **2. 必要性（出错时的后果）**
        用户在输入框里连续录入时，如果每次都整页重建，输入框会被销毁重建，光标与未提交的输入随之丢失，用户必须重复输入；这也让 Tab 切换焦点失效，编辑体验不可用。

        **3. 回归背景**
        非回归用例：与 ``d4354f1``「前端架构切换到BFF模式」（2026-04-27）随前端架构引入，此后未见针对刷新粒度的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_selection_and_expansion_reuse_existing_tree_items`` 从树对象复用角度、``test_project_structure_interactions_do_not_implicitly_calculate_voltage_drop`` 从隐含计算角度补充同一性能与体验约定。本用例专门锁定“字段修改不整页刷新”。

        **5. 何时更新或删除**
        - 更新：结果变更与状态刷新的信号划分变化时同步修改。
        - 删除：仅当编辑器不再需要在字段修改时保持实例时；删除前要把“编辑期间不得重建输入控件”的约定迁移到新渲染方案。
        """
        app_vm = AppViewModel()
        count_vm = app_vm.count_tab
        events = _capture_emissions(count_vm.state_changed)
        result_events = _capture_emissions(count_vm.results_changed)
        count_vm.update_project_field("name", "Renamed")
        self.assertEqual(events, [])
        self.assertEqual(result_events, [count_vm.state.editor.results])
        self.assertEqual(app_vm._project.name, "Renamed")

    def test_project_structure_interactions_do_not_implicitly_calculate_voltage_drop(self) -> None:
        """工程结构相关字段的修改不得隐式触发压降计算。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py``：修改工程信息、逆变器间距、节点箱体位置、带偏移的行支架等字段时，只更新模型与结果展示，不得自动触发一次压降计算；压降只能由用户显式点击计算按钮发起。

        **2. 必要性（出错时的后果）**
        压降计算耗时较长。若每次改字段都自动跑一遍，用户连续录入时界面会被反复的计算占满、长时间无法操作，还可能把刚输入一半的数据当作计算输入；用户也无法判断界面上显示的压降是哪一次输入对应的。

        **3. 回归背景**
        回归用例，锁定 ``29f2c93``「fix：生成single line；产品结构表性能改进」（2026-07-24）。该提交明确把压降计算改为手动触发、结构编辑只做结果刷新，本用例锁定这一分离，防止重新引入隐式计算。

        **4. 何时更新或删除**
        - 更新：改为“修改后自动标记结果过期并提示重算”但仍不自动计算时，可扩展断言；若产品决定恢复自动计算，应重写本用例并明确取消条件。
        - 删除：仅当计数页不再提供手动压降计算时；删除前要把“计算由用户显式触发”的约定迁移到新入口。
        """
        app_vm = AppViewModel()
        inv = Inv(name="INV1")
        node = Node(name="Node1")
        row = Row(name="Row1")
        node.rows.append(row)
        inv.nodes.append(node)
        app_vm._project.invs.append(inv)
        app_vm._push_project()
        count_vm = app_vm.count_tab

        with patch.object(
            count_vm._voltage_drop_service,
            "calculate",
            wraps=count_vm._voltage_drop_service.calculate,
        ) as calculate:
            count_vm.update_project_field("address", "New address")
            self.assertEqual(calculate.call_count, 0)

            inv_id = count_vm.state.tree[0].children[0].node_id
            count_vm.select_item(inv_id)
            count_vm.update_inv_field("racking_pitch", "1m")
            self.assertEqual(calculate.call_count, 0)

            node_id = count_vm.state.tree[0].children[0].children[0].node_id
            count_vm.select_item(node_id)
            count_vm.update_node_field("special_row", "2")
            self.assertEqual(calculate.call_count, 0)

            row_id = count_vm.state.tree[0].children[0].children[0].children[0].node_id
            count_vm.select_item(row_id)
            count_vm.update_row_field("rackings_entry_offset:0", "1m")
            self.assertEqual(calculate.call_count, 0)

    def test_reopening_unchanged_tab_reuses_state_until_project_edit(self) -> None:
        app_vm = AppViewModel()
        count_vm = app_vm.count_tab
        with patch.object(count_vm, "refresh", wraps=count_vm.refresh) as refresh:
            app_vm.on_tab_changed(0)
            app_vm.on_tab_changed(1)
            app_vm.on_tab_changed(0)
            refresh.assert_called_once()

            app_vm.add_inv("Changed project")
            refresh.reset_mock()
            app_vm.on_tab_changed(0)
            refresh.assert_called_once()

    def test_pv_panel_combo_stays_open_and_commits_typed_name(self) -> None:
        """面板下拉在提交输入后不得被刷新关掉；输入的新面板只应登记一次。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/product_presets_tab.py`` 中面板选择框的提交行为：用户在可编辑下拉里输入或选面板时，提交只更新产品预设与状态，不整页重建编辑器，下拉展开状态得以保留；选择已存在的面板不会重复登记；输入的新名称会被去掉首尾空白后登记，并且重复提交同一次输入不会重复新增。

        **2. 必要性（出错时的后果）**
        若提交触发整页刷新，下拉会被销毁重建，用户刚展开的选项列表瞬间消失，连续为多个预设选面板时每次都要重新展开；重复登记会让面板列表里出现同名重复项，压降计算按名称匹配时可能取到错误的那一条，电气参数随之出错。

        **3. 回归背景**
        非回归用例：与 ``11a35ce``「添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板」（2026-07-16）随面板功能引入；``010d4f3``「feat: enhance scroll behavior for combo boxes and results display」沿用该提交策略。锁定的不是已修复缺陷，故不叠加 ``regression`` 标记。

        **4. 与其他测试的关系**
        ``tests/test_voltage_drop.py`` 覆盖面板名称与电气参数的匹配；``tests/test_property_clipboard.py`` 覆盖面板属性复制粘贴。本用例是唯一验证下拉保持展开与去重登记输入的用例。

        **5. 何时更新或删除**
        - 更新：下拉改为非可编辑、或新增面板的登记入口变化时同步修改。
        - 删除：仅当面板不再由该下拉选择/新建时；删除前要把“新增面板须去重”的约定迁移到新的登记入口。
        """
        app_vm = AppViewModel()
        app_vm._project.pv_panels.append(PVPanelInfo(name="Existing"))
        app_vm.product_presets_tab.refresh()
        widget = ProductPresetsTab(app_vm.product_presets_tab)
        widget.show()
        self.app.processEvents()
        combo = widget.findChild(QComboBox, "pvPanelCombo")
        self.assertIsNotNone(combo)

        combo.showPopup()
        combo.lineEdit().editingFinished.emit()
        self.app.processEvents()
        self.assertTrue(combo.view().isVisible())
        combo.hidePopup()

        existing_index = combo.findText("Existing")
        combo.setCurrentIndex(existing_index)
        combo.activated.emit(existing_index)
        selected = app_vm.product_presets_tab._current_preset()
        self.assertEqual(selected.pv_panel, "Existing")
        self.assertEqual(len(app_vm._project.pv_panels), 1)

        combo.setEditText("  Brand X  ")
        combo.lineEdit().editingFinished.emit()

        selected = app_vm.product_presets_tab._current_preset()
        self.assertEqual(selected.pv_panel, "Brand X")
        self.assertEqual(
            [panel.name for panel in app_vm._project.pv_panels],
            ["Existing", "Brand X"],
        )
        self.assertGreaterEqual(combo.findText("Brand X"), 0)

        combo.lineEdit().editingFinished.emit()
        self.assertEqual(len(app_vm._project.pv_panels), 2)

    def test_pv_panel_tab_marks_unused_and_system_voltage_is_selectable_text(self) -> None:
        """面板页要标记未被引用项，系统电压须以可选中文本展示，并可清理未引用项。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/pv_panels_tab.py`` 与 ``src/count_and_design/gui/views/pv_panels_tab.py`` 的三个约定：没有被任何产品预设引用的面板在列表中带未使用标记；系统电压以数值形式展示且可被鼠标和键盘选中复制；清理操作只移除未被引用的面板，保留在用面板。

        **2. 必要性（出错时的后果）**
        用户需要区分在用与废弃的面板，未使用标记让清理有依据；系统电压要抄录到计算书或与厂家核对，不可选中的文本只能肉眼誊抄，容易抄错数字；若清理把在用面板也删掉，引用它的产品预设将失去电气参数，压降计算直接失败或给出错误结果。

        **3. 回归背景**
        非回归用例：与 ``11a35ce``「添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板」（2026-07-16）随面板页功能引入，此后未见针对清理范围的修复提交。

        **4. 与其他测试的关系**
        ``tests/test_services.py`` 覆盖面板服务在“只清理未引用项”上的行为，是本用例清理断言的上游；``tests/test_property_clipboard.py`` 覆盖面板属性复制粘贴。本用例覆盖界面层的未使用标记与可选中展示。

        **5. 何时更新或删除**
        - 更新：未使用标记方式、系统电压展示控件或清理语义变化时同步修改。
        - 删除：仅当该页不再承担面板清理职责时；删除前要把“引用中的面板不得被清理”的约定迁移到替代入口。
        """
        app_vm = AppViewModel()
        app_vm._project.product_presets.append(ProductPreset(name="A", pv_panel="Used"))
        app_vm._project.pv_panels.extend(
            [
                PVPanelInfo(vmp=40.0, module_per_string=20, name="Used"),
                PVPanelInfo(name="Unused"),
            ]
        )
        app_vm.pv_panels_tab.refresh()

        items = app_vm.pv_panels_tab.state.items
        self.assertFalse(items[0].muted)
        self.assertTrue(items[1].muted)
        self.assertIn("unused", items[1].label.lower())

        widget = PVPanelsTab(app_vm.pv_panels_tab)
        widget.show()
        self.app.processEvents()
        # The muted flag above is the semantic signal; the exact gray literal
        # is a cosmetic detail.
        voltage = widget.findChild(QLabel, "systemVoltageValue")
        self.assertIsNotNone(voltage)
        assert voltage is not None
        self.assertAlmostEqual(float(voltage.text()), 800.0, places=2)
        flags = voltage.textInteractionFlags()
        self.assertTrue(flags & Qt.TextInteractionFlag.TextSelectableByMouse)
        self.assertTrue(flags & Qt.TextInteractionFlag.TextSelectableByKeyboard)

        app_vm.pv_panels_tab.cleanup_unused()
        self.assertEqual([panel.name for panel in app_vm._project.pv_panels], ["Used"])

    def test_count_tab_keeps_paste_target_selected_for_repeated_paste(self) -> None:
        """粘贴后必须保持粘贴目标选中，以便连续多次粘贴。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的粘贴行为：把复制的节点粘贴到某个逆变器后，选中项仍停留在该逆变器上，用户可以连续粘贴多次；每次都产生一个独立的新节点并登记到工程中。

        **2. 必要性（出错时的后果）**
        批量录入同类节点时，用户依赖连续粘贴快速铺开结构。若粘贴后选中项跳到别处，第二次粘贴会落在错误的父节点下，或因为没有选中目标而静默失败，用户以为已经粘贴成功，实际结构少了一大半，直到生成时才发现。

        **3. 回归背景**
        非回归用例：复制粘贴能力由 ``b437e48``「添加属性复制粘贴功能」引入，本用例随前端架构 ``d4354f1``「前端架构切换到BFF模式」（2026-04-27）定型，此后未见针对粘贴选中的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_count_tab_expands_parent_after_pasting_node`` 覆盖粘贴后父节点展开，与本条同属粘贴后的界面状态；``tests/test_undo_redo.py`` 覆盖复制粘贴的版本记录。本用例专门锁定“连续粘贴的选中保持”。

        **5. 何时更新或删除**
        - 更新：粘贴后选中策略变化、或支持跨层级粘贴时同步修改。
        - 删除：仅当计数页不再支持复制粘贴时；删除前要把“连续粘贴须有稳定目标”的约定迁移到新的编辑入口。
        """
        app_vm = AppViewModel()
        app_vm.add_inv("INV1")
        count_vm = app_vm.count_tab
        inv = app_vm._project.invs[0]
        count_vm._tree_service.create_child(app_vm._project, "inv", inv)
        count_vm.refresh()
        inv_node_id = count_vm.state.tree[0].children[0].node_id
        source_node_id = count_vm.state.tree[0].children[0].children[0].node_id
        count_vm.select_item(source_node_id)
        count_vm.copy_selected()
        count_vm.select_item(inv_node_id)
        count_vm.paste_to_selected()
        count_vm.paste_to_selected()
        self.assertEqual(len(app_vm._project.invs[0].nodes), 3)
        self.assertEqual(count_vm.state.selected_node_id, inv_node_id)

    def test_count_tab_expands_parent_after_pasting_node(self) -> None:
        """粘贴节点后父节点应自动展开，让新节点立刻可见。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/count_tab/view_model.py`` 的粘贴反馈：向收起的父节点粘贴新节点后，该父节点要变为展开状态，用户能直接看到刚粘贴出来的节点。

        **2. 必要性（出错时的后果）**
        如果父节点仍是收起的，用户点完粘贴看不到任何变化，会以为操作失败并反复粘贴，最终凭空多出若干重复节点；这些重复项会进入统计与生成，造成物料数量翻倍。

        **3. 回归背景**
        回归用例，锁定 ``172ad3e``「fix:粘贴节点时默认展开」（2026-07-24）。该提交修复的正是粘贴后新节点藏在收起父节点里、用户看不到结果的问题。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_count_tab_keeps_paste_target_selected_for_repeated_paste`` 覆盖粘贴后的选中保持；``tests/test_count_tab_refactor.py`` 覆盖显式展开层级操作。本用例专门覆盖“粘贴后展开”这一被动展开行为。

        **5. 何时更新或删除**
        - 更新：粘贴后的展开策略变化（例如仅高亮不展开）时同步修改。
        - 删除：仅当计数页不再支持粘贴节点时；删除前要把“粘贴结果必须可见”的约定迁移到新的反馈方式。
        """
        app_vm = AppViewModel()
        app_vm.add_inv("INV1")
        count_vm = app_vm.count_tab
        inv = app_vm._project.invs[0]
        count_vm._tree_service.create_child(app_vm._project, "inv", inv)
        count_vm.refresh()
        inv_state = count_vm.state.tree[0].children[0]
        source_node_id = inv_state.children[0].node_id

        count_vm.select_item(source_node_id)
        count_vm.copy_selected()
        count_vm.select_item(inv_state.node_id)
        count_vm.set_expanded(inv_state.node_id, False)
        count_vm.paste_to_selected()

        refreshed_inv = count_vm.state.tree[0].children[0]
        self.assertEqual(len(refreshed_inv.children), 2)
        self.assertTrue(refreshed_inv.expanded)

    def test_rackings_product_presets_update_does_not_emit_full_refresh(self) -> None:
        """修改支架的产品字母只更新明细，不得整页刷新。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/rackings_tab.py`` 的刷新粒度：用户编辑支架的产品字母后，模型与该支架的明细状态要同步更新，但不得发出整页状态刷新信号，以免重建编辑器。

        **2. 必要性（出错时的后果）**
        产品字母常需连续勾选修改。若每次修改都整页重建，输入控件在用户还没输完时就被销毁，焦点与内容丢失，用户被迫反复重输；重建还会让滚动位置跳回顶部，核对长列表时极其低效。

        **3. 回归背景**
        非回归用例：与 ``c3d070d``「修复：将项目中的product更名到product presets」（2026-05-15）引入的支架产品字母编辑同批演进，锁定的是刷新粒度而非已修复缺陷，故不叠加 ``regression`` 标记。

        **4. 与其他测试的关系**
        ``tests/test_undo_redo.py`` 覆盖支架产品字母修改的版本记录；``tests/test_property_clipboard.py`` 覆盖支架属性复制粘贴。本用例是唯一验证该字段修改“只更明细、不整页刷新”的用例。

        **5. 何时更新或删除**
        - 更新：明细更新路径或信号划分变化时同步修改。
        - 删除：仅当支架页改由不可变状态整体重建时；删除前要确认编辑期间不会丢失用户输入。
        """
        app_vm = AppViewModel()
        app_vm._project.rackings_list.append(Rackings(name="ABC", product_presets="A"))
        app_vm.rackings_tab.refresh()
        item_id = app_vm.rackings_tab.state.items[0].item_id
        app_vm.rackings_tab.select_item(item_id)
        events = _capture_emissions(app_vm.rackings_tab.state_changed)
        app_vm.rackings_tab.update_product_presets("AB")
        self.assertEqual(events, [])
        self.assertEqual(app_vm._project.rackings_list[0].product_presets, "AB")
        self.assertEqual(app_vm.rackings_tab.state.detail.product_presets, "AB")

    def test_duplicate_rackings_rename_waits_for_confirmation_without_refresh(self) -> None:
        """重名支架必须先征询确认，且确认前不得改动工程或刷新。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/rackings_tab.py`` 与 ``src/count_and_design/gui/views/rackings_tab.py`` 的合并协商：把支架改成一个已存在的名称时，视图模型返回“需要确认”并给出说明，此时工程数据保持原样、也不发出刷新信号；只有用户确认后才执行合并。

        **2. 必要性（出错时的后果）**
        合并会改变引用了该支架的行所指向的支架及产品字母。若未经确认就静默合并，用户一个改名操作就可能把两套支架的数据混在一起，产品配置被覆盖，生成结果与用户预期完全不符，且这种破坏往往在版本历史里难以回退辨认。

        **3. 回归背景**
        非回归用例：与 ``d4354f1``「前端架构切换到BFF模式」（2026-04-27）引入的支架页交互同批落地，此后未见针对确认流程的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_services.py`` 覆盖支架重命名/合并在服务层返回的状态与消息；``tests/test_viewmodels.py`` 的 ``test_rackings_tab_confirmed_merge_uses_typed_name`` 覆盖确认之后的合并结果。本用例覆盖确认之前的“不动数据、不刷新”。

        **5. 何时更新或删除**
        - 更新：确认文案、返回状态或合并策略变化时同步修改。
        - 删除：仅当重名不再需要确认（例如名称强制唯一且自动改名）时；删除前要把“合并破坏性操作须用户确认”的约定迁移到新流程。
        """
        app_vm = _rackings_merge_setup()
        events = _capture_emissions(app_vm.rackings_tab.state_changed)

        status, message = app_vm.rackings_tab.rename_rackings("BBB")

        self.assertEqual(status, "needs_confirmation")
        self.assertIn("already exists", message)
        self.assertEqual(events, [])
        self.assertEqual([item.name for item in app_vm._project.rackings_list], ["AAA", "BBB"])
        self.assertEqual(app_vm.rackings_tab.state.detail.name, "AAA")

    def test_rackings_tab_confirmed_merge_uses_typed_name(self) -> None:
        """确认合并后，被引用到的行要全部指向用户输入的支架名。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/rackings_tab.py`` 的合并执行路径：用户在确认对话框选择继续后，工程里只保留目标名称的支架，原先引用被合并支架的所有行都要改指到该名称，两个支架的产品配置归并到一起。

        **2. 必要性（出错时的后果）**
        若只改了支架列表而漏改行里的引用，这些行会指向一个不存在的支架，产品字母取不到，压降与产品生成要么报错要么漏项；反之若只改了一部分引用，同一段结构会被拆到两个支架名下，统计与领料数量翻倍或错配。

        **3. 回归背景**
        非回归用例：与 ``d4354f1``「前端架构切换到BFF模式」（2026-04-27）引入的支架页合并流程同批落地，此后未见针对合并结果的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_duplicate_rackings_rename_waits_for_confirmation_without_refresh`` 覆盖确认之前的保护；``tests/test_services.py`` 覆盖服务层合并状态。本用例覆盖用户确认之后引用是否全部改写。

        **5. 何时更新或删除**
        - 更新：合并规则（例如冲突属性如何处理）变化时同步修改断言。
        - 删除：仅当支架合并功能移除时；删除前要把“合并后所有引用必须指向保留名称”的约定迁移到替代流程。
        """
        app_vm = _rackings_merge_setup()
        widget = RackingsTab(app_vm.rackings_tab)
        widget._name_edit.setText("BBB")

        with patch(
            "count_and_design.gui.views.rackings_tab.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            widget._on_rename()

        self.assertEqual([item.name for item in app_vm._project.rackings_list], ["BBB"])
        row = app_vm._project.invs[0].nodes[0].rows[0]
        self.assertEqual(row.racking_entries[0].rackings, "BBB")
        self.assertEqual(row.racking_entries[1].rackings, "BBB")

    def test_statistics_tables_are_read_only(self) -> None:
        """统计结果表必须只读，且不出现内层滚动条与行号列。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/count_tab.py`` 中结果表的呈现约束：统计与明细表不允许就地编辑，只支持多选；不显示行号列；纵向滚动条始终关闭，由外层滚动区域统一滚动。

        **2. 必要性（出错时的后果）**
        结果表展示的是派生数据，用户若误以为可以编辑并尝试修改，改动不会进入模型却可能造成界面与数据不一致的错觉；内层滚动条会让表格在页面里再套一层滚动，鼠标滚轮在表上被截走，用户滚动整页时体验割裂；行号列对核对业务行没有意义，还占宽度。

        **3. 回归背景**
        非回归用例：与 ``d4354f1``「前端架构切换到BFF模式」（2026-04-27）引入的统计表呈现同批落地，此后未见针对只读/滚动策略的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_long_statistics_table_expands_without_nested_vertical_scroll`` 覆盖长表展开不产生内层滚动；``test_statistics_table_copies_selected_row_as_tsv`` 覆盖只读表的复制能力。它们共同界定“只读但可复制”的表格契约。

        **5. 何时更新或删除**
        - 更新：表格改为可编辑（例如新增就地修正功能）或滚动策略变化时同步修改。
        - 删除：仅当统计结果不再以表格呈现时；删除前要把“派生数据只读、滚动交给外层容器”的约定迁移到新控件。
        """
        app_vm = _app_with_inv()
        widget = CountTab(app_vm.count_tab)
        read_only_tables = widget.findChildren(QTableView)
        self.assertTrue(read_only_tables)
        for table in read_only_tables:
            self.assertEqual(table.editTriggers(), table.EditTrigger.NoEditTriggers)
            self.assertEqual(
                table.selectionMode(), table.SelectionMode.ExtendedSelection
            )
            self.assertFalse(table.verticalHeader().isVisible())
            self.assertEqual(
                table.verticalScrollBarPolicy(),
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
            )

    def test_long_statistics_table_expands_without_nested_vertical_scroll(self) -> None:
        """长统计表要随内容增高，不产生内层纵向滚动。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/count_tab.py`` 中结果表的高度策略：行数较多时表格高度随内容增长、纵向滚动条最大值保持为零，滚动交给外层结果区域统一处理。

        **2. 必要性（出错时的后果）**
        若表格固定在某个高度并出现内层滚动，用户在结果区滚动时会在表格边界被“卡住”，必须把鼠标移到表格内才能继续看后面几行，长列表核对效率极低；内层滚动还会让表头与行错位，用户读错行。

        **3. 回归背景**
        非回归用例：与 ``11a35ce``「添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板」（2026-07-16）随结果表引入，此后未见针对高度策略的修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_statistics_tables_are_read_only`` 覆盖只读与滚动条策略；``test_large_statistics_table_uses_a_lazy_model`` 覆盖大表的数据模型。本用例覆盖“行数增长时高度随之增长”的几何行为。

        **5. 何时更新或删除**
        - 更新：改为固定表头 + 内层滚动等新方案时重写本用例，并同步修改只读表的滚动断言。
        - 删除：仅当结果区不再统一滚动时；删除前要把“表格不产生内层纵向滚动”的约定迁移到新布局。
        """
        app_vm = AppViewModel()
        for index in range(12):
            app_vm.add_inv(f"INV{index + 1}")
        widget, table = _results_table(app_vm, show=True)
        widget.resize(1000, 600)
        self.app.processEvents()

        self.assertEqual(table.verticalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # The table grows with its content instead of clamping to a fixed height
        # and needing an inner scroll range for the 12 model rows.
        self.assertEqual(table.model().rowCount(), 12)
        self.assertEqual(table.verticalScrollBar().maximum(), 0)

    def test_statistics_table_copies_selected_row_as_tsv(self) -> None:
        """选中一行按复制键，应把该行以制表符分隔文本写入剪贴板。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/count_tab.py`` 中结果表的复制行为：用户选中一整行后按复制快捷键，剪贴板得到以行内各列为值、以制表符分隔的文本，便于直接粘贴进表格软件。

        **2. 必要性（出错时的后果）**
        用户需要把统计结果贴进表格软件或交付文档里。若复制出的不是按列分隔的文本，粘贴后所有列会挤在一起，用户必须手工拆分，既慢又容易错位，交付的数据表与系统里的统计对不上。

        **3. 回归背景**
        非回归用例：与 ``11a35ce``「添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板」（2026-07-16）随结果表引入，此后未见针对复制格式的修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_statistics_tables_are_read_only`` 覆盖表格只读但可选中；``tests/test_property_clipboard.py`` 覆盖属性复制粘贴（对象属性，不是表格文本）。本用例是唯一锁定表格文本复制格式的用例。

        **5. 何时更新或删除**
        - 更新：复制格式变化（例如导出为 CSV、包含表头）时同步修改。
        - 删除：仅当结果表不再支持复制时；删除前要把“结果可复制为可粘贴表格文本”的约定迁移到导出功能。
        """
        app_vm = _app_with_inv()
        widget, table = _results_table(app_vm, show=True)
        self.app.processEvents()
        table.setFocus()
        table.selectRow(0)
        QApplication.clipboard().clear()

        QTest.keyClick(table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)

        copied = QApplication.clipboard().text()
        self.assertTrue(copied.startswith("INV1\t"))
        self.assertEqual(copied.count("\t"), table.model().columnCount() - 1)

    def test_large_statistics_table_uses_a_lazy_model(self) -> None:
        """大统计表必须用按需取数的模型，不得为每个单元格建条目。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/count_tab.py`` 中大结果表的数据模型：模型应直接按行列从结果区段取值、支持惰性取数，而不是为每一格预建可编辑条目；行与列的规模要与结果区段一致，首末行内容正确。

        **2. 必要性（出错时的后果）**
        工程可能有上千台逆变器。若为每一格建立条目，打开统计面板就要分配海量对象，界面明显卡顿甚至内存告急；惰性模型则只渲染可见行，用户才能流畅浏览大工程。

        **3. 回归背景**
        回归用例，锁定 ``29f2c93``「fix：生成single line；产品结构表性能改进」（2026-07-24）。该提交针对大表性能改为按需取数的模型，本用例锁定模型类型与取数方式以防退回逐格建模。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_long_statistics_table_expands_without_nested_vertical_scroll`` 覆盖高度与滚动策略，本条覆盖数据模型本身；两者共同构成大结果表的性能约定。

        **5. 何时更新或删除**
        - 更新：模型实现更换（例如改用其它惰性视图模型）时同步修改类型与取数断言，避免只检查行列数。
        - 删除：仅当大结果不再用表格模型呈现时；删除前要把“大表须按需取数”的约定迁移到新实现。
        """
        app_vm = AppViewModel()
        app_vm._project.invs = [Inv(name=f"INV{index}") for index in range(1000)]
        app_vm._push_project()

        _widget, table = _results_table(app_vm)

        model = table.model()
        self.assertIsInstance(model, QAbstractTableModel)
        # A lazy model serves rows straight from the section: it is neither an
        # eager QStandardItemModel nor does it materialize per-cell items.
        self.assertNotIsInstance(model, QStandardItemModel)
        self.assertFalse(hasattr(model, "item"))
        self.assertEqual(model.rowCount(), 1000)
        self.assertEqual(model.columnCount(), 8)
        self.assertEqual(model.index(0, 0).data(), "INV0")
        self.assertEqual(model.index(999, 0).data(), "INV999")

    def test_length_identifier_name_edit_automatically_renames_references(self) -> None:
        """修改标识符名称要自动重写工程中所有引用，并去掉多余的手动改名按钮。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/length_identifiers_tab.py`` 的改名行为：用户在名称输入框提交新名称后，工程里所有引用该标识符的长度表达式要同步改成新名称；界面上不再保留单独的手动“全部改名”按钮。

        **2. 必要性（出错时的后果）**
        如果只改了标识符本身而不同步引用，工程里留下的旧名称会解析失败，相关长度变成未定义，压降与产品生成随之失败或取零；若还保留手动按钮，用户面对两个入口容易只用一个，导致引用与定义不一致且不易察觉。

        **3. 回归背景**
        非回归用例：与 ``6347293``「添加串数显示，添加Details列宽调整，修复长度表达式解析错误弹窗」（2026-07-17）引入；该提交同时修复了长度表达式解析弹窗问题，但本条锁定的是改名联动与按钮移除，不是被修复的缺陷，故不叠加 ``regression`` 标记。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_length_identifier_update_rebinds_project_lengths`` 覆盖改定义长度后的联动，与本条共同构成“标识符改动必须传导”的约定；``tests/test_undo_redo.py`` 覆盖改名的版本记录。

        **5. 何时更新或删除**
        - 更新：改名入口或引用替换范围变化时同步修改；若重新引入手动改名按钮，应补回对该入口的覆盖。
        - 删除：仅当标识符改名不再需要同步引用时；删除前要把“改名必须重写全部引用”的约定迁移到新流程。
        """
        app_vm = AppViewModel()
        app_vm.length_identifiers_tab.add_identifier()
        app_vm.length_identifiers_tab.update_length("100mm")
        app_vm.count_tab.update_project_field("racking_pitch", "2A")
        widget = LengthIdentifiersTab(app_vm.length_identifiers_tab)

        widget._name_edit.setText("S")
        widget._name_edit.editingFinished.emit()

        self.assertEqual(app_vm._project.length_identifiers[0].name, "S")
        self.assertEqual(app_vm._project.racking_pitch.length_str, "2S")
        self.assertFalse(any(
            button.text() == "Rename All"
            for button in widget.findChildren(QPushButton)
        ))

    def test_length_edit_shows_trailing_operator_error_inline(self) -> None:
        """长度输入控件要以行内文本报告解析错误，且不得发出变更信号。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/widgets.py`` 中长度输入控件的校验反馈：当用户输入以运算符结尾等无法解析的表达式时，控件要在行内以错误文本提示，并且不发出“值已变化”的通知，让模型保持原值、上层不必处理无效值。

        **2. 必要性（出错时的后果）**
        若控件静默接受非法表达式并通知上游，模型会尝试解析失败或保存一个无意义的值，后续长度计算、压降与生成都会出错；若只在别处弹窗，用户在连续输入时会被反复打断，且弹窗关闭后输入框仍显示错误文本，仍是原来的不一致问题。

        **3. 回归背景**
        回归用例，锁定 ``6347293``「添加串数显示，添加Details列宽调整，修复长度表达式解析错误弹窗」（2026-07-17）。该提交把长度表达式解析错误改为行内提示，修复的是此前用弹窗打断输入、且提示方式不一致的问题。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_invalid_identifier_length_does_not_open_error_dialog`` 覆盖长度标识符页“行内提示且不弹窗”，本条覆盖输入控件本身；``test_rejected_length_input_reports_error_and_reverts_editor`` 覆盖产品预设页需要弹窗并回退的场景。

        **5. 何时更新或删除**
        - 更新：错误提示改回弹窗、或控件改为实时校验时重写本用例。
        - 删除：仅当长度输入不再由该控件承担时；删除前要把“非法表达式须就地提示且不向上游传值”的约定迁移到新控件。
        """
        widget = LengthEdit()
        emitted: list[bool] = []
        widget.value_changed.connect(lambda: emitted.append(True))
        widget._line_edit.setText("100mm+")

        widget._line_edit.editingFinished.emit()

        self.assertIn("error", widget._label.text().lower())
        self.assertEqual(emitted, [])

    def test_invalid_identifier_length_does_not_open_error_dialog(self) -> None:
        """长度标识符页的非法输入只做行内提示，不得弹对话框，且模型保留原值。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/length_identifiers_tab.py`` 对非法长度表达式的处理：输入框给出行内错误文本，不弹出警告对话框，工程中该标识符的定义长度保持为修改前的有效值。

        **2. 必要性（出错时的后果）**
        用户修改标识符长度时经常需要边看边改，弹窗会在每次提交时打断操作、还需手动关闭；若同时没有回退，模型可能留下无效值，引用该标识符的长度全部失效，产品与压降计算报错。

        **3. 回归背景**
        回归用例，锁定 ``6347293``「添加串数显示，添加Details列宽调整，修复长度表达式解析错误弹窗」（2026-07-17）。该提交修复了长度表达式解析失败时弹窗打断的问题，本用例锁定“改为行内提示且不动原值”的行为。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_length_edit_shows_trailing_operator_error_inline`` 覆盖输入控件的行内报错；``test_rejected_length_input_reports_error_and_reverts_editor`` 覆盖产品预设页仍需弹窗的场景。两者共同区分了两种页面对非法输入的不同处理约定。

        **5. 何时更新或删除**
        - 更新：该页改为与产品预设页一致的弹窗提示、或改为输入时即拦截时重写本用例。
        - 删除：仅当长度标识符不再可编辑时；删除前要把“非法长度不得覆盖有效定义”的约定迁移到替代入口。
        """
        app_vm = AppViewModel()
        app_vm.length_identifiers_tab.add_identifier()
        app_vm.length_identifiers_tab.update_length("100mm")
        widget = LengthIdentifiersTab(app_vm.length_identifiers_tab)
        widget._length_edit._line_edit.setText("100mm+")

        with patch(
            "count_and_design.gui.views.length_identifiers_tab.QMessageBox.warning"
        ) as warning:
            widget._length_edit._line_edit.editingFinished.emit()

        warning.assert_not_called()
        self.assertIn("error", widget._length_edit._label.text().lower())
        self.assertEqual(
            app_vm._project.length_identifiers[0].length.length_str, "100mm"
        )

    def test_length_identifier_update_rebinds_project_lengths(self) -> None:
        """修改标识符定义长度后，引用它的工程长度必须按新定义重算。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/viewmodels/length_identifiers_tab.py`` 与工程长度解析的联动：把标识符的定义长度从旧值改为新值后，工程中引用它的复合长度表达式（例如若干倍标识符加英制长度）要按新定义给出正确的毫米值。

        **2. 必要性（出错时的后果）**
        支架间距等长度常写成“标识符倍数 + 英制余量”。若改定义后引用不重算，用户以为已按新长度布置，实际生成仍按旧值，线缆长度与安装间距全部偏差；这种偏差在图上不易察觉，到现场才发现。

        **3. 回归背景**
        非回归用例：与 ``d4354f1``「前端架构切换到BFF模式」（2026-04-27）引入的长度标识符页同批落地，此后未见针对联动的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的 ``test_length_identifier_name_edit_automatically_renames_references`` 覆盖改名联动；``test_rackings_created_product_resolves_existing_length_identifier`` 覆盖产品侧对标识符的复用。本用例覆盖“改定义长度后引用表达式重算”。

        **5. 何时更新或删除**
        - 更新：长度表达式的解析或单位规则变化时同步修改期望值。
        - 删除：仅当标识符不再参与工程长度表达式时；删除前要把“定义变化须传导到引用”的约定迁移到新机制。
        """
        app_vm = AppViewModel()
        app_vm.length_identifiers_tab.add_identifier()
        app_vm.length_identifiers_tab.rename_all("S")
        app_vm.length_identifiers_tab.update_length("100mm")
        app_vm.count_tab.update_project_field("racking_pitch", "2S3inch")

        app_vm.length_identifiers_tab.update_length("150mm")

        self.assertAlmostEqual(app_vm._project.racking_pitch.to_mm(), 2 * 150 + 3 * 25.4)

if __name__ == "__main__":
    unittest.main()
