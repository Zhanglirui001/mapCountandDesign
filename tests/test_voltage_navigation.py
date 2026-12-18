import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton

from count_and_design.gui.views.main_window import MainWindow
from count_and_design.models import (
    IBEXBranchCoordinate,
    Inv,
    Length,
    Node,
    ProductPreset,
    PVPanelInfo,
    RackingEntry,
    Rackings,
    Row,
    Wire,
)

# Drives a complete user workflow (calculate voltage → click "locate" → the app
# switches tabs and highlights the offending field), so it is an end-to-end test.
pytestmark = pytest.mark.e2e


def _calculate_voltage(window: MainWindow) -> None:
    count_tab = window._view_model.count_tab
    request = count_tab.create_voltage_calculation_request()
    assert request is not None
    report = count_tab.calculate_voltage_request(request)
    assert count_tab.accept_voltage_report(request, report)


def test_locate_button_navigates_highlights_and_clears_after_fix(
    qapp: QApplication,
) -> None:
    """压降报错卡片上的“定位错误”按钮必须把用户带到出错字段，并在问题修好后撤掉高亮。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/voltage_navigation.py`` 的
    ``navigate`` / ``clear`` / ``on_issues_changed`` 与
    ``src/count_and_design/gui/views/voltage_focus.py`` 的字段定位能力，以及
    ``src/count_and_design/gui/views/main_window.py`` 中把报错对象类型映射到具体
    标签页的路由表。约定是：压降计算产生一条指向产品预设某个输入字段的错误后，
    用户点击 „定位错误“，应用要切换到该对象所属的标签页、选中这条错误所属的记录，
    并把报错字段用可恢复的醒目样式标出；当用户按提示把该字段改好后重新计算，问题
    消失，指针与高亮都必须被清掉，且字段要还原成原本的外观。谁依赖它：在 Count 页
    看到压降失败的工程师，需要一键跳到产品预设编辑器里出错的支线坐标。

    **2. 必要性（出错时的后果）**
    压降报错来自深层嵌套的产品预设支线数据，报错文本里只有条目路径，人工很难自己
    定位到具体输入框。若点击后不切标签页或不选中记录，用户停留在 Count 页、无从下手；
    若不套用高亮，用户仍要在该产品的众多坐标输入框里逐个排查。反向地，若问题修好后
    高亮不被清除，界面上会残留一个“看起来仍然报错”的红框，用户会以为没修好而反复
    改动本来正确的数值，或在已修复后不敢继续导出。定位与清除缺任何一半，这条“从报错
    回到字段、再从字段回到通过”的闭环都不成立。

    **3. 回归背景**
    非回归用例：本文件与上述源文件（``voltage_focus.py`` 随
    ``f9da241 添加压降错误信息溯源``，2026-07-17）同批引入，当前仅有模块级 ``e2e``
    标记，没有 ``regression`` 标记。之后 ``08b8ca7 提高溯源精度``（2026-07-17）
    把断言的观察方式从“样式串里含硬编码颜色”改为“原样式属性被记录、可被还原”，并
    把案例的支线数量调整为三条以覆盖末支坐标；这些属于同功能的精度完善，不是对某个
    缺陷的回归锁定。未在 git 历史中找到指向本用例的独立缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py`` 覆盖的是上游契约：报错状态里是否携带语义目标、卡片上
    是否会出现“定位错误”按钮，以及支线字段键的生成规则（其注释明确把整体流程让给
    本文件）。``tests/test_voltage_drop.py`` 覆盖服务层问题的判定与字段归属，但不触碰
    界面。本用例是唯一真正点击按钮、断言标签页切换、记录选中、高亮出现与修好后还原的
    端到端保护；上游用例只能证明“目标正确”，无法证明“界面真的跟着走”。

    **5. 何时更新或删除**
    - 更新：当“定位”的呈现方式变化时同步改观察点，例如改为弹窗提示、改用错误面板
      之外的组件，或高亮样式改由主题统一管理；当路由表新增对象类型时，不必复制本用例，
      而应确认本用例仍覆盖“切页 + 选中 + 高亮 + 修好清除”这条主线。
    - 删除：仅当压降报错不再提供从报错跳转到编辑字段的能力、或该能力被整体替换为
      另一种交互（例如直接在结果面板内联编辑）时。删除前应把“报错必须能一键到达出错的
      具体输入项，并在修复后消除残留提示”这条约定迁移到新交互的测试中。
    """
    window = MainWindow()
    project = window._view_model._project
    preset = ProductPreset(
        name="D",
        product_type="IBEX",
        branch_count=3,
        branch_lines=[
            IBEXBranchCoordinate(1, Length("0mm"), Length("0mm")),
            IBEXBranchCoordinate(2, Length("1mm"), Length("1mm")),
            IBEXBranchCoordinate(3, Length("1SMotor"), Length("2mm")),
        ],
        pv_panel="Panel",
        branch_cu_wire=Wire("12AWG", "Cu"),
        external_cu_wire=Wire("12AWG", "Cu"),
        internal_cu_wire=Wire("12AWG", "Cu"),
    )
    project.racking_pitch = Length("0mm")
    project.product_presets.append(preset)
    project.pv_panels.append(PVPanelInfo(40, 10, 20, "Panel"))
    project.rackings_list.append(Rackings("R", "D"))
    project.invs.append(
        Inv(
            "INV1",
            nodes=[
                Node(
                    "Node1",
                    rows=[Row("Row1", [RackingEntry("R", Length("0mm"))])],
                )
            ],
        )
    )
    window._view_model._push_project()
    _calculate_voltage(window)
    window.show()
    qapp.processEvents()

    locate_button = window._count_tab.findChild(QPushButton, "voltageLocateButton")
    assert locate_button is not None
    QTest.mouseClick(locate_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    qapp.processEvents()

    field_key = "branch_lines[2].coordinate_positive"
    assert window._tabs is not None
    assert window._tabs.currentWidget() is window._product_presets_tab
    assert window._view_model.product_presets_tab.state.detail.name == "D"
    assert field_key in window._product_presets_tab._voltage_fields
    target = window._product_presets_tab._voltage_fields[field_key][0]
    assert target.property("voltageOriginalStyle") is not None

    window._view_model.product_presets_tab.update_branch_coordinate_positive(3, "1mm")
    _calculate_voltage(window)
    qapp.processEvents()
    qapp.processEvents()
    assert window._active_voltage_fingerprint is None
    assert window._product_presets_tab._voltage_focus_keys == ()
    cleared = window._product_presets_tab._voltage_fields.get(field_key, ())
    assert cleared
    assert all(
        widget.property("voltageOriginalStyle") is None for widget in cleared
    )
    window.close()


def test_missing_product_definition_navigates_to_rackings_products(
    qapp: QApplication,
) -> None:
    """Rackings 缺少可用产品定义时，"定位错误"要把用户带到该 Rackings 的产品清单。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/voltage_navigation.py`` 的路由能力与
    ``src/count_and_design/gui/views/main_window.py`` 中 Rackings 类型到标签页的映射，
    以及 ``src/count_and_design/gui/views/rackings_tab.py`` 对"产品清单"这一字段的登记。
    约定是：当 ``src/count_and_design/application/voltage_drop/service.py`` 判定某个
    Rackings 既没有 IBEX 也没有 Homerun 产品定义而报错时，该错误的归属对象就是这个
    Rackings 记录、归属字段就是它的产品清单；点击"定位错误"必须切到 Rackings 页、
    选中这条 Rackings，并让产品清单输入框进入高亮状态。谁依赖它：用户在 Rackings 页
    维护产品组合，出错时却是在 Count 页看到压降算不出来，需要被送回真正要改的地方。

    **2. 必要性（出错时的后果）**
    "没有可用产品定义"这类问题只能在 Rackings 页解决，若定位把用户送到 Count 页或
    产品预设页，用户会以为要去改预设，而实际该补的是这条 Rackings 的产品清单，问题
    会一直无法消除。若定位到了 Rackings 页却没有选中具体记录、或没有高亮产品清单输入项，
    在存在多条 Rackings 的工程里用户仍要逐条猜测是哪一条缺定义；定位到错误的记录则会
    诱导用户给一条本该正常的 Rackings 添加多余产品，造成配置污染。

    **3. 回归背景**
    非回归用例：本用例由 ``08b8ca7 提高溯源精度``（2026-07-17）随溯源能力一起加入，
    同一提交修改了 ``service.py`` 的问题来源标注与 ``product_presets_tab.py`` 的字段
    登记；它是新能力的第一版保护而非缺陷回归。文件与用例均无 ``regression`` 标记
    （仅模块级 ``e2e``）。未在 git 历史中找到本用例所锁定的独立缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_voltage_drop.py`` 覆盖服务层"Rackings 选择 / 定义诊断"这一族问题的
    产生与字段归属，验证的是问题本身对不对，属于上游；``tests/test_viewmodels.py``
    覆盖报错卡片是否带上可定位的语义目标。它们都无法证明 Rackings 这一条路由真的能
    切页并高亮。本用例是唯一覆盖 Rackings 路由端到端行为的保护，与同文件的产品预设
    路由用例互补：一个验证参数化字段定位，一个验证对象级字段定位，错误族与目标页均不同。

    **5. 何时更新或删除**
    - 更新：当"没有可用产品定义"的归属对象或归属字段改变时（例如改为归属到具体的
      产品预设缺失而非 Rackings），需同步改写本用例并保留"报错必须指向用户真正要编辑
      的控件"这一观察方式；Rackings 页新增产品清单的其它入口时，可在本用例内补充
      相应断言，而不是另建几乎相同的用例。
    - 删除：仅当该错误码不再产生、或 Rackings 不再作为压降计算的产品来源时。删除前
      应把"产品来源缺失的错误要能定位到 Rackings 的产品清单"这条约定迁移到新的
      产品来源配置界面的测试中。
    """
    window = MainWindow()
    project = window._view_model._project
    rackings = Rackings("Broken", "")
    project.racking_pitch = Length("1m")
    project.rackings_list.append(rackings)
    project.invs.append(
        Inv(
            "INV1",
            nodes=[
                Node(
                    "Node1",
                    rows=[Row("Row1", [RackingEntry("Broken", Length("0mm"))])],
                )
            ],
        )
    )
    window._view_model._push_project()
    _calculate_voltage(window)
    window.show()
    qapp.processEvents()

    issue = window._view_model.count_tab.state.editor.results.voltage[2].activation
    assert issue.code == "no_eligible_products"
    locate_button = window._count_tab.findChild(QPushButton, "voltageLocateButton")
    assert locate_button is not None
    QTest.mouseClick(locate_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()

    assert window._tabs is not None
    assert window._tabs.currentWidget() is window._rackings_tab
    assert window._view_model.rackings_tab.state.detail.name == "Broken"
    target = window._rackings_tab._voltage_fields["product_presets"][0]
    highlighted = target.findChild(QLineEdit)
    assert highlighted is not None
    assert highlighted.property("voltageOriginalStyle") is not None
    window.close()
