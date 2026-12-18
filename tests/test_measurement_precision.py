"""Measured values reach the UI and the statistics tables with two decimals."""

import pytest

from count_and_design.application.formatting import (
    MEASUREMENT_DECIMALS,
    SCALE_DECIMALS,
    format_measurement,
    quantize_measurement,
)
from count_and_design.application.project.stats import ProjectStatsService
from count_and_design.models import Inv, Node, Project

pytestmark = pytest.mark.unit


def test_format_measurement_rounds_half_up_and_drops_trailing_zeros():
    """测量值格式化：四舍五入到 2 位、去掉多余尾零、不出现负零。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/formatting.py`` 的显示口径：几何测量的商值
    （长度、跨 Row 数、箱体位置）一律按 ``MEASUREMENT_DECIMALS`` 位小数呈现，采用十进制
    四舍五入，整数值不带小数点，``0`` 不显示成 ``-0``。

    **2. 必要性（出错时的后果）**
    这个函数是所有测量读数的唯一出口：CAB 面板、统计明细都经它渲染。若改成截断或二进制
    浮点格式化，用户会看到 56.66（而非 56.67）或被 0.30000000000000004 这类噪声污染，
    回填到长度表达式后还会让尺寸偏小；若保留尾零，``60ft`` 会显示成 ``60.00``，与用户自己
    输入的长度表达式不一致。

    **3. 回归背景**
    回归用例，锁定本次“取整到 2 位小数”的修复：修复前各调用点用 ``str(float)`` 或
    ``format(value, "f")`` 输出全精度。

    **4. 与其他测试的关系**
    ``tests/test_agent3_cab.py`` 与 ``tests/test_agent3_lynx_ui.py`` 从服务层和界面层核对
    具体字段；本用例只钉住取整函数本身的边界行为（半进位、零、尾零、缺省值）。

    **5. 何时更新或删除**
    - 更新：显示精度 ``MEASUREMENT_DECIMALS`` 或取整规则变化时同步修改期望值。
    - 删除：仅当测量值不再经过统一格式化时；删除前要把边界口径迁移到新的实现处。
    """
    assert MEASUREMENT_DECIMALS == 2
    assert format_measurement(4.523809523809524) == "4.52"
    assert format_measurement(17.142857142857142) == "17.14"
    assert format_measurement(56.66666666666667) == "56.67"
    assert format_measurement(1.005) == "1.01"  # half-up, not bank rounding
    assert format_measurement(60.0) == "60"
    assert format_measurement(0.0) == "0"
    assert format_measurement(-0.0001) == "0"
    assert format_measurement(1.2) == "1.2"
    assert format_measurement(12345.6789) == "12345.68"


def test_format_measurement_keeps_extra_decimals_for_a_scale_factor():
    """比例尺按 ft/in 四舍五入并固定显示三位小数。"""

    assert SCALE_DECIMALS == 3
    assert format_measurement(8.2025, SCALE_DECIMALS, keep_trailing_zeros=True) == "8.203"
    assert format_measurement(8.2, SCALE_DECIMALS, keep_trailing_zeros=True) == "8.200"


def test_missing_measurements_stay_missing():
    """缺失值保持缺失，取整不得把它们变成 0。

    **1. 目的 / 保护的约定**
    保护两个函数对 ``None`` 的处理：格式化为空串，取整后仍为 ``None``。CAB 面板据此区分
    “未测量”与“0ft”。

    **2. 必要性（出错时的后果）**
    未测量被显示成 ``0ft`` 会让人以为路径长度为 0，统计与电压降都会按 0 计算，现场按此
    领料必然缺料。

    **3. 回归背景**
    回归用例，与本次把面板显示改为统一格式化同批引入（旧代码 ``str(value)`` 对 ``None``
    也会输出 ``None`` 文本，同样不对）。

    **4. 与其他测试的关系**
    ``tests/test_agent3_lynx_ui.py`` 的
    ``test_manual_box_initializes_blank_measurements_and_retains_typed_values`` 覆盖空白
    输入框；本用例覆盖格式化层的缺省值语义。

    **5. 何时更新或删除**
    - 更新：缺失值的展示规则（例如改为 “--”）变化时同步修改。
    - 删除：仅当测量值不再可为空时。
    """
    assert format_measurement(None) == ""
    assert quantize_measurement(None) is None


def test_inv_detail_statistics_show_two_decimals_for_box_position():
    """统计明细里的 Special Row 同样只显示 2 位小数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/project/stats.py`` 的 INV 明细列：箱体位置以
    ``format_measurement`` 呈现，而非 ``str(float)``。

    **2. 必要性（出错时的后果）**
    该列供用户核对与导出。若显示 1.5714285714285714，用户既无法与 CAB 面板的 1.57 对上，
    也会在报表里看到一列长度不一致的数字。

    **3. 回归背景**
    回归用例，随本次取整修复引入；此前该列直接 ``str(node.special_row)``。

    **4. 与其他测试的关系**
    ``tests/test_services.py::test_node_detail_rows_include_special_row`` 钉住列位置与基本
    呈现；本用例只追加小数位上限，不重复列位置断言。

    **5. 何时更新或删除**
    - 更新：Special Row 的展示格式变化时同步修改。
    - 删除：仅当该列不再展示箱体位置时。
    """
    inv = Inv(name="INV1", nodes=[Node(name="Node1", special_row=1.5714285714285714)])
    project = Project(invs=[inv])

    rows = ProjectStatsService().build_inv_detail_rows(project, inv)

    # Column 5 is the Special Row column of the INV detail table.
    assert rows[0][5] == "1.57"
    assert "1.5714285714285714" not in rows[0]
