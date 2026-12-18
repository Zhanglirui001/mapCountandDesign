from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from conftest import png_bytes
from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.models import (
    BoxDraft,
    ClusterDraft,
    InvDraft,
    NodeDraft,
    ReviewedTree,
    RowDraft,
    SourceReference,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection,
    ElementPageResult,
    ElementRecognitionResult,
)
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import (
    CabSegment,
)
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    DetectionCanvas,
    ElementRecognitionPage,
)
from count_and_design.models.drawing_scale import DrawingScale
import pytest

pytestmark = pytest.mark.integration


def _review(qapp):
    node = NodeDraft(
        "INV1-LBD1",
        recognition_id="node:1",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 80, 100)),
        associated_box="Cluster1/Box1",
        associated_box_id="box:1",
        special_row=1.5,
        total_cab_length="120ft",
        total_horizontal_cab_length="80ft",
        total_vertical_cab_length="40ft",
        rows_crossed=4.0,
        cab_path=((0.0, 50.0), (100.0, 50.0)),
        cab_status="auto",
        rows=(RowDraft("Row1"),),
    )
    box = BoxDraft(
        "Box1",
        "box:1",
        SourceReference(page_number=1, bbox=BoundingBox(100, 45, 110, 55)),
    )
    cluster = ClusterDraft(
        "Cluster1",
        "cluster:1",
        (box,),
        SourceReference(page_number=1, bbox=box.source.bbox),
    )
    tree = ReviewedTree(
        project_type="LYNX",
        invs=(InvDraft("INV1", page=1, nodes=(node,), clusters=(cluster,)),),
        page_scales=(DrawingScale(1, 1.0, 300, 200, 250),),
    )
    result = ElementRecognitionResult(
        tree,
        pages=(
            ElementPageResult(
                1, "INV1", 300, 200, cab_segments=(CabSegment((0, 50), (105, 50)),)
            ),
        ),
    )
    page = ElementRecognitionPage()
    page.set_result(result, {1: png_bytes()})
    page._render_tree(select_path=(0, 0))
    return page


def test_lynx_tabs_follow_project_type_and_node_selection(qapp):
    page = _review(qapp)
    assert page.detail_tabs.isTabVisible(1)
    assert page.detail_tabs.isTabVisible(2)
    assert page.cab_editor.fields["total_cab_length"].text() == "120ft"
    assert page.lynx_relations.tabs.count() == 1
    page.set_result(
        replace(page._result, reviewed_tree=replace(page._tree, project_type="IBEX"))
    )
    assert not page.detail_tabs.isTabVisible(1)
    assert not page.detail_tabs.isTabVisible(2)
    page.close()


def test_relation_editor_hints_when_no_node_is_selected(qapp):
    """未选中 Node 时 Node–Box Relation 面板必须给出提示，而不是空白。

    **1. 目的 / 保护的约定**
    保护 ``LynxRelationEditor``：没有 INV/Node 上下文时显示“选择 Node”提示并隐藏空的
    Cluster 标签页；提示与 Node Properties 空状态共用 ``emptyHint`` 字体样式且保持
    启用，避免整页禁用把文字画成禁用态。有上下文时恢复标签页和操作按钮。

    **2. 必要性（出错时的后果）**
    Agent3 识别过程中用户常常先点开 ``Node–Box Relation`` 再选 Node；此前整个面板空白，
    看似功能失效，也没有告诉用户下一步该做什么。

    **3. 回归背景**
    回归用例：面板此前只禁用控件，没有空状态文案。

    **4. 与其他测试的关系**
    ``test_cab_fields_have_no_default_placeholder_without_node`` 覆盖 CAB Route 的空状态；
    ``test_lynx_tabs_follow_project_type_and_node_selection`` 覆盖标签页可见性。

    **5. 何时更新或删除**
    - 更新：空状态文案、字体样式或上下文规则变化时同步修改。
    - 删除：仅当面板不再需要 Node/INV 上下文时。
    """
    page = _review(qapp)
    page.lynx_relations.set_context(-1, None)

    assert not page.lynx_relations.hint.isHidden()
    assert page.lynx_relations.hint.text()
    assert page.lynx_relations.tabs.isHidden()
    assert page.lynx_relations.hint.objectName() == page.property_empty.objectName()
    assert page.lynx_relations.hint.alignment() == page.property_empty.alignment()
    assert page.lynx_relations.hint.isEnabled()
    assert not page.lynx_relations.add_cluster.isEnabled()
    assert not page.lynx_relations.add_box.isEnabled()
    assert not page.lynx_relations.save_button.isEnabled()

    page._sync_lynx_context((0, 0))
    assert page.lynx_relations.hint.isHidden()
    assert not page.lynx_relations.tabs.isHidden()
    assert page.lynx_relations.add_cluster.isEnabled()
    page.close()


def test_cab_fields_have_no_default_placeholder_without_node(qapp):
    """未选中 Node 时 CAB Route 的长度字段必须为空，不能显示 120ft 之类的默认值。

    **1. 目的 / 保护的约定**
    保护 ``CabRouteEditor`` 的空状态：长度输入框没有占位默认值，只显示“选择 Node”
    提示；真实长度只能来自识别结果或用户输入。

    **2. 必要性（出错时的后果）**
    此前长度字段把 ``120ft`` 作为占位文本显示，看起来像已测量的默认长度；该值几乎一定
    与真实路线不同，用户可能直接保存而把错误长度写进工程。

    **3. 回归背景**
    回归用例：占位文本随本次修复移除。

    **4. 与其他测试的关系**
    ``test_relation_editor_hints_when_no_node_is_selected`` 覆盖 Node–Box Relation 空状态；
    ``test_lynx_tabs_follow_project_type_and_node_selection`` 覆盖有选中时的字段内容。

    **5. 何时更新或删除**
    - 更新：CAB 字段占位文案或空状态规则变化时同步修改。
    - 删除：仅当 CAB 面板不再允许空选择时。
    """
    page = _review(qapp)
    page.cab_editor.set_context(None)

    for name in (
        "total_cab_length",
        "total_horizontal_cab_length",
        "total_vertical_cab_length",
    ):
        edit = page.cab_editor.fields[name]
        assert edit.text() == ""
        assert edit.placeholderText() == ""
    assert page.cab_editor.context.text()
    page.close()


def test_box_cab_match_is_drawn_as_a_connector(qapp):
    """Box 与匹配到的 CAB 点之间画一条虚线，匹配关系可见。"""
    from PySide6.QtCore import Qt

    page = _review(qapp)
    box = replace(page._tree.invs[0].clusters[0].boxes[0], cab_match=(60.0, 70.0))
    cluster = replace(page._tree.invs[0].clusters[0], boxes=(box,))
    inv = replace(page._tree.invs[0], clusters=(cluster,))
    tree = replace(page._tree, invs=(inv,))
    detection = ElementDetection(
        box.recognition_id,
        "Box",
        1.0,
        box.source.bbox,
        1,
        parent_id=cluster.recognition_id,
        label=box.name,
        source="lynx:label-box",
    )
    page_result = replace(page._result.pages[0], detections=(detection,))
    page.set_result(
        replace(page._result, reviewed_tree=tree, pages=(page_result,)),
        {1: png_bytes()},
    )
    page._show_selected_page()
    dashed = [
        item
        for item in page.canvas._scene.items()
        if hasattr(item, "pen") and item.pen().style() == Qt.PenStyle.DashLine
    ]
    assert dashed, "the Box to CAB match connector is missing"
    page.close()


def test_non_inv_selection_with_a_pdf_request_does_not_raise(qapp):
    """选中 Node 时比例尺面板不得因为缺少 INV 而报错。

    **1. 目的 / 保护的约定**
    保护 ``ElementRecognitionPage._show_inv_scale``：非 INV 选择传入 None，面板
    必须清空并禁用比例尺输入，而不是访问 None.page。

    **2. 必要性（出错时的后果）**
    实机每切换一次 Node 就会在 ``_inv_page_number`` 抛 AttributeError，属性面板和
    结构树重绘时反复触发，日志被同一条错误刷满。

    **3. 回归背景**
    回归用例：比例尺界面改为 ft/in 后，``_inv_page_has_pdf`` 只有在 request 带
    PDF 路径时才真正执行到 ``_inv_page_number``；此前的界面用例没有设置 request，
    短路求值掩盖了这条路径。

    **4. 与其他测试的关系**
    ``test_inv_panel_limits_scale_decimals`` 覆盖 INV 选择；本用例只覆盖非 INV 选择。

    **5. 何时更新或删除**
    - 更新：比例尺字段改为对非 INV 也显示时同步期望。
    - 删除：仅当属性面板不再共享比例尺字段时。
    """
    from count_and_design.application.ai_statistics.element_recognition.contracts import (
        ArrayLayoutPageInput,
        ElementRecognitionRequest,
        TrackerDefinition,
    )

    page = _review(qapp)
    page.set_request(
        ElementRecognitionRequest(
            (ArrayLayoutPageInput(1, png_bytes(), pdf_path="drawing.pdf"),),
            (TrackerDefinition("1-STR", 1),),
        )
    )
    page._render_tree(select_path=(0, 0))  # the Node, not the INV
    assert page.scale_edit.text() == ""
    assert page.scale_edit.isEnabled() is False
    assert page._scale_shown is None
    page.close()


def test_fractional_special_row_and_manual_length_survive_save(qapp):
    page = _review(qapp)
    editor = page.cab_editor
    editor.fields["special_row"].setText("2.5")
    editor.fields["total_cab_length"].setText("150ft")
    editor.fields["total_horizontal_cab_length"].setText("100ft")
    editor.fields["total_vertical_cab_length"].setText("50ft")
    editor._save()
    node = page._tree.invs[0].nodes[0]
    assert node.special_row == 2.5
    assert node.total_cab_length == "150ft"
    assert "total_cab_length" in node.manual_fields
    assert "special_row" in node.manual_fields
    assert editor.badges["total_cab_length"].isHidden()
    assert not editor.badges["rows_crossed"].isHidden()
    page.close()


def test_unchanged_values_keep_auto_provenance(qapp):
    page = _review(qapp)
    page.cab_editor.fields["total_cab_length"].setText("120.0ft")
    page.cab_editor._save()
    assert "total_cab_length" not in page._tree.invs[0].nodes[0].manual_fields
    page.close()


def test_cab_editor_limits_measured_decimals_to_two(qapp):
    """CAB 面板只能显示 2 位小数。

    **1. 目的 / 保护的约定**
    保护 ``gui/views/ai_statistics/pages/lynx_review.py`` 的显示口径：长度表达式、
    ``rows_crossed`` 与 ``special_row`` 一律按 2 位小数呈现。

    **2. 必要性（出错时的后果）**
    面板此前用 ``str(float)`` 显示测量值，旧工程或未取整的结果会显示
    ``4.523809523809524``、``1.5714285714285714``。用户无法复述这些读数，回填时也会把
    噪声当成真实精度。

    **3. 回归背景**
    回归用例，锁定本次小数位修复；此前显示路径没有任何位数上限。

    **4. 与其他测试的关系**
    ``tests/test_agent3_cab.py`` 在服务层确认测量值已经取整；本用例保证“老旧/未取整数据”
    进入界面时也不会原样泄露；``test_inv_panel_limits_scale_decimals`` 覆盖迁移到 INV 属性
    面板后的比例尺，``test_rounded_measurements_stay_automatic_when_saved`` 覆盖保存时的
    来源标记。

    **5. 何时更新或删除**
    - 更新：显示精度调整时同步修改期望字符串。
    - 删除：仅当 CAB 面板不再展示这些测量值时。
    """
    page = _review(qapp)
    node = replace(
        page._tree.invs[0].nodes[0],
        rows_crossed=4.523809523809524,
        special_row=1.5714285714285714,
    )
    page.cab_editor.set_context(node)

    assert page.cab_editor.fields["rows_crossed"].text() == "4.52"
    assert page.cab_editor.fields["special_row"].text() == "1.57"
    assert page.cab_editor.fields["total_cab_length"].text() == "120ft"
    page.close()


def test_inv_panel_limits_scale_decimals(qapp):
    """比例尺在 INV 属性面板按 ft/in 显示，且离开输入框不等于改值。

    **1. 目的 / 保护的约定**
    保护 ``ElementRecognitionPage._show_inv_scale`` 与 ``_apply_inv_scale``：界面
    只显示设计口径的 ``feet_per_inch``（ft/in），四舍五入并固定显示 3 位小数；像素相关
    值（ft/px、PPI）不出现在标签、tooltip 或校验提示里；把显示值原样留下（焦点移出、
    切换选中）不得把自动比例尺改写成显示精度的值，也不得把来源标成人工。

    **2. 必要性（出错时的后果）**
    若把显示值（8.202）当成后端字段 ``feet_per_pixel`` 回写，该页所有长度会
    放大 250 倍；若按显示精度回写，会让长度产生偏差并丢失“自动”来源，用户并没有
    做任何修改；若继续显示 ft/px，用户无法把界面读数与图纸标注的比例尺对照。

    **3. 回归背景**
    界面由 ft/px 改为 ft/in 时更新；此前显示用 ``:.12g``、回写判定用
    ``rel_tol=1e-10``，后迁移到 INV 属性面板。

    **4. 与其他测试的关系**
    ``test_manual_scale_edit_accepts_feet_per_inch`` 覆盖手动输入后的换算与 PPI
    保留；``test_canvas_scale_label_reports_feet_per_inch`` 覆盖视窗图层标注；
    ``tests/test_measurement_precision.py`` 覆盖格式化函数本身。

    **5. 何时更新或删除**
    - 更新：比例尺显示单位、位数或回写规则变化时同步修改。
    - 删除：仅当比例尺不再在界面中编辑时。
    """
    page = _review(qapp)
    page._tree = replace(
        page._tree,
        page_scales=(DrawingScale(1, 0.03280839895013123, 300, 200, 250),),
    )
    page._render_tree(select_path=(0,))

    # 0.03280839895013123 ft/px * 250 ppi = 8.2020997375 ft/in.
    assert page.scale_edit.text() == "8.202"
    tooltip = page.scale_edit.toolTip()
    assert "8.202" in tooltip
    assert "8.2021" not in tooltip
    assert "px" not in tooltip
    assert "pixel" not in tooltip.lower()
    assert "像素" not in tooltip

    page._apply_inv_scale()

    scale = page._tree.page_scales[0]
    assert scale.feet_per_pixel == 0.03280839895013123
    assert scale.source == "auto"
    page.close()


def test_manual_scale_edit_accepts_feet_per_inch(qapp):
    """手动输入 ft/in 时换算回 feet_per_pixel，并保留该页 PPI。

    **1. 目的 / 保护的约定**
    保护 ``ElementRecognitionPage._apply_inv_scale``：界面单位是 ft/in，后端字段
    仍是 ``feet_per_pixel``；换算必须使用该页原有 PPI（未知时用设计默认 250），
    以保证导出给 Agent4 的 ``scale`` 三元组自洽。

    **2. 必要性（出错时的后果）**
    若把输入的 ft/in 直接当成 ft/px 存储，该页所有 CAB 长度会放大 200 倍；若换算
    时丢掉 PPI，导出的 ``feet_per_inch`` 与界面读数不再一致。

    **3. 回归背景**
    界面由 ft/px 改为 ft/in 时引入。

    **4. 与其他测试的关系**
    ``test_inv_panel_limits_scale_decimals`` 覆盖未修改时不回写；本用例覆盖真正
    修改后的换算与来源标记。

    **5. 何时更新或删除**
    - 更新：界面比例尺单位或换算规则变化时。
    - 删除：仅当界面不再编辑比例尺时。
    """
    page = _review(qapp)
    page._tree = replace(
        page._tree,
        page_scales=(DrawingScale(1, 0.5, 300, 200, 200),),
    )
    page._render_tree(select_path=(0,))
    assert page.scale_edit.text() == "100.000"

    page.scale_edit.setText("50")
    page._apply_inv_scale()

    scale = page._tree.page_scales[0]
    assert scale.feet_per_pixel == pytest.approx(0.25)
    assert scale.pixels_per_inch == 200
    assert scale.source == "manual"
    assert scale.to_scale_dict()["feet_per_inch"] == pytest.approx(50.0)
    assert page.scale_edit.text() == "50.000"
    page.close()


def test_canvas_scale_label_reports_feet_per_inch(qapp):
    """视窗图层的比例尺框标注 ft/in，不暴露识别用的 ft/px。"""

    label = DetectionCanvas._scale_detection_label(
        DrawingScale(1, 0.32, pixels_per_inch=250)
    )

    assert "80.000 ft/in" in label
    assert "px" not in label
    assert "8.203 ft/in" in DetectionCanvas._scale_detection_label(
        DrawingScale(1, 0.0328104, pixels_per_inch=250)
    )


def test_manual_scale_edit_without_existing_scale_uses_page_ppi(
    qapp, monkeypatch
):
    """页面上没有识别出的比例尺时，手动输入仍用 PDF 页面 PPI 换算。"""

    page = _review(qapp)
    page._tree = replace(page._tree, page_scales=())
    page._request = SimpleNamespace(
        pdf_path="drawing.pdf",
        tracker_definitions=(),
    )
    monkeypatch.setattr(page, "_page_pixels_per_inch", lambda _number, _page: 200.0)
    page._render_tree(select_path=(0,))
    assert page.scale_edit.isEnabled()
    assert page.scale_edit.text() == ""

    page.scale_edit.setText("50")
    page._apply_inv_scale()

    scale = page._tree.page_scales[0]
    assert scale.feet_per_pixel == pytest.approx(0.25)
    assert scale.pixels_per_inch == 200.0
    assert scale.source == "manual"
    assert page.scale_edit.text() == "50.000"
    page.close()


def test_manual_scale_edit_without_page_ppi_reports_error(qapp, monkeypatch):
    """没有页面 PPI 时手动输入必须显式报错，且不得改动比例尺。"""

    from PySide6.QtWidgets import QMessageBox

    page = _review(qapp)
    page._tree = replace(
        page._tree,
        page_scales=(DrawingScale(1, 0.5, 300, 200),),
    )
    page._render_tree(select_path=(0,))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))

    page.scale_edit.setText("50")
    page._apply_inv_scale()

    assert warnings
    assert page._tree.page_scales[0] == DrawingScale(1, 0.5, 300, 200)
    page.close()


def test_scale_without_page_ppi_is_explicit(qapp):
    """没有 PDF 页面尺寸时不猜 PPI：字段禁用并说明原因。"""

    page = _review(qapp)
    page._tree = replace(
        page._tree,
        page_scales=(DrawingScale(1, 0.5, 300, 200),),
    )
    page._render_tree(select_path=(0,))

    assert page.scale_edit.text() == ""
    assert not page.scale_edit.isEnabled()
    assert not page.scale_badge.isHidden()
    assert page.scale_badge.text() in {
        "No page size",
        "缺少页面尺寸",
        "Brak rozmiaru strony",
    }
    assert "PDF" in page.scale_edit.toolTip()
    page.close()


def test_rounded_measurements_stay_automatic_when_saved(qapp):
    """四舍五入后的显示值不算人工修改，保存后仍保持自动来源。

    **1. 目的 / 保护的约定**
    保护 ``CabRouteEditor._save`` 的“未修改”判定：字段按 2 位小数显示后再保存，未改动的
    测量值不得被标记成 ``manual_fields``。

    **2. 必要性（出错时的后果）**
    一旦保存把自动字段标成人工，后续 ``remeasure_lynx_inv`` 就不再刷新它们，节点会停留在
    旧测量值，用户并没有做任何编辑。

    **3. 回归背景**
    回归用例，随本次取整修复引入：显示取整与存储判定必须在同一精度上比较，否则“打开面板就
    改变数据来源”会重新出现。

    **4. 与其他测试的关系**
    ``test_unchanged_values_keep_auto_provenance`` 覆盖等值文本（``120.0ft``）不被当作修改；
    本用例覆盖取整显示后的同类判定，``test_cab_editor_limits_measured_decimals_to_two`` 覆盖
    显示本身；比例尺的同类判定由 ``test_inv_panel_limits_scale_decimals`` 覆盖。

    **5. 何时更新或删除**
    - 更新：来源标记规则或显示精度变化时同步修改。
    - 删除：仅当 CAB 面板不再区分自动/人工字段时。
    """
    page = _review(qapp)
    noisy = replace(
        page._tree.invs[0].nodes[0],
        rows_crossed=4.523809523809524,
        special_row=1.5714285714285714,
    )
    page._tree = replace(
        page._tree, invs=(replace(page._tree.invs[0], nodes=(noisy,)),)
    )
    page._sync_lynx_context((0, 0))

    page.cab_editor._save()

    saved = page._tree.invs[0].nodes[0]
    assert saved.rows_crossed == 4.523809523809524
    assert saved.special_row == 1.5714285714285714
    assert "rows_crossed" not in saved.manual_fields
    assert "special_row" not in saved.manual_fields
    assert "total_cab_length" not in saved.manual_fields
    page.close()


def test_cab_editor_requires_lengths_to_sum_without_rounding_slack(
    qapp, monkeypatch
):
    """总长与横向+纵向相差 0.01ft 时不再靠容差放行。

    **1. 目的 / 保护的约定**
    保护 ``CabRouteEditor._save`` 的长度一致性校验：总长必须在字面值上严格等于横向加
    纵向；过去按“1 个显示单位”容差放行的 0.01ft 差异会被拒绝。

    **2. 必要性（出错时的后果）**
    容差会把“三个值分别取整造成的显示误差”当成合法输入写回，CAB Route 面板于是显示
    total 与 horizontal + vertical 对不上，用户无法判断哪个值可信，Agent4 也会拿到
    自相矛盾的长度。

    **3. 回归背景**
    本次改为在 ``lynx_service`` 取值时先取整横向/纵向、再由二者求和得到 total；本用例
    锁定界面侧仍拒绝真正不一致的输入。

    **4. 与其他测试的关系**
    ``tests/test_agent3_cab.py::test_total_cab_length_is_the_sum_of_the_rounded_directions``
    在服务层验证自动测量；``test_cab_editor_rejects_inconsistent_lengths_without_modifying_tree``
    覆盖更大的差异；``test_rounded_measurements_stay_automatic_when_saved`` 覆盖未修改
    字段的来源。

    **5. 何时更新或删除**
    - 更新：长度校验口径或显示精度变化时同步修改。
    - 删除：仅当 CAB 面板不再校验三个长度关系时。
    """
    from PySide6.QtWidgets import QMessageBox

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    page = _review(qapp)
    editor = page.cab_editor
    editor.fields["total_cab_length"].setText("100.01ft")
    editor.fields["total_horizontal_cab_length"].setText("50.01ft")
    editor.fields["total_vertical_cab_length"].setText("50.01ft")

    editor._save()

    assert warnings
    assert page._tree.invs[0].nodes[0].total_cab_length == "120ft"

    # A total that is exactly the displayed sum still saves.
    warnings.clear()
    editor.fields["total_cab_length"].setText("100.02ft")
    editor._save()
    assert not warnings
    assert page._tree.invs[0].nodes[0].total_cab_length == "100.02ft"
    page.close()

def test_manual_box_initializes_blank_measurements_and_retains_typed_values(qapp):
    page = _review(qapp)
    inv = page._tree.invs[0]
    manual = BoxDraft(
        "Box2",
        "manual:box:2",
        SourceReference(page_number=1, source="manual"),
        manual=True,
    )
    clusters = (replace(inv.clusters[0], boxes=(*inv.clusters[0].boxes, manual)),)
    page._apply_lynx_relations(0, clusters, {"manual:box:2": 0})
    assert all(not edit.text() for edit in page.cab_editor.fields.values())
    for name, value in [
        ("total_cab_length", "100ft"),
        ("total_horizontal_cab_length", "60ft"),
        ("total_vertical_cab_length", "40ft"),
        ("special_row", "0.5"),
    ]:
        page.cab_editor.fields[name].setText(value)
    page.cab_editor._save()
    page._sync_lynx_context((0, 0))
    assert page.cab_editor.fields["total_cab_length"].text() == "100ft"
    assert page.cab_editor.fields["special_row"].text() == "0.5"
    assert page._tree.invs[0].nodes[0].associated_box == "Cluster1/Box2"
    page.close()


def test_relation_editor_creates_boxes_and_saves_their_stable_ids(qapp):
    page = _review(qapp)
    editor = page.lynx_relations
    editor._add_box()
    assert editor._tables[0].rowCount() == 2
    editor._save()
    assert len(page._tree.invs[0].clusters[0].boxes) == 2
    assert page._tree.invs[0].clusters[0].boxes[1].manual
    page.close()


@pytest.mark.parametrize("draft_link", [False, True])
def test_relation_editor_restores_selection_when_move_is_rejected(
    qapp, monkeypatch, draft_link
):
    page = _review(qapp)
    inv = page._tree.invs[0]
    second_node = NodeDraft("INV1-LBD2", recognition_id="node:2")
    inv = replace(inv, nodes=(*inv.nodes, second_node))
    page._tree = replace(page._tree, invs=(inv,))
    page._sync_lynx_context((0, 0))
    editor = page.lynx_relations
    editor.add_box.click()
    table = editor._tables[0]
    source, target = (table.cellWidget(row, 1) for row in (0, 1))
    if draft_link:
        target.setCurrentIndex(target.findData(1))
    before = target.currentData(), target.currentText()
    questions = []

    def reject_move(*args):
        questions.append(args)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", reject_move)
    target.setCurrentIndex(target.findData(0))

    assert len(questions) == 1
    assert (target.currentData(), target.currentText()) == before
    assert source.currentData() == 0
    editor.save_button.click()
    updated_inv = page._tree.invs[0]
    second_box_id = updated_inv.clusters[0].boxes[1].recognition_id
    assert [node.associated_box_id for node in updated_inv.nodes] == [
        "box:1",
        second_box_id if draft_link else "",
    ]
    page.close()


def test_relation_editor_accepts_move_and_explicit_unlink(qapp, monkeypatch):
    page = _review(qapp)
    editor = page.lynx_relations
    editor.add_box.click()
    table = editor._tables[0]
    source, target = (table.cellWidget(row, 1) for row in (0, 1))
    answers = iter((QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: next(answers))

    target.setCurrentIndex(target.findData(0))
    assert source.currentData() is None
    assert target.currentData() == 0

    source.setCurrentIndex(source.findData(0))
    assert source.currentData() is None
    assert target.currentData() == 0

    target.setCurrentIndex(target.findData(None))
    assert target.currentData() is None
    editor.save_button.click()
    assert page._tree.invs[0].nodes[0].associated_box_id == ""
    page.close()


def test_relation_editor_wheel_does_not_change_linked_node(qapp):
    page = _review(qapp)
    combo = page.lynx_relations._tables[0].cellWidget(0, 1)
    assert combo.currentIndex() == 1
    for target in (combo, combo.lineEdit()):
        center = target.rect().center()
        QApplication.sendEvent(target, QWheelEvent(
            QPointF(center),
            QPointF(target.mapToGlobal(center)),
            QPoint(),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        ))
        assert combo.currentIndex() == 1
    page.close()


def test_cab_editor_rejects_inconsistent_lengths_without_modifying_tree(
    qapp, monkeypatch
):
    from PySide6.QtWidgets import QMessageBox

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    page = _review(qapp)
    original = page._tree
    page.cab_editor.fields["total_cab_length"].setText("999ft")
    page.cab_editor._save()
    assert warnings
    assert page._tree is original
    page.close()


def test_cab_highlight_can_be_reused_after_result_is_cleared(qapp):
    page = _review(qapp)
    page.canvas.show_cab_path(
        ((50.0, 0.0), (100.0, 0.0)), internal=((0.0, 0.0), (50.0, 0.0))
    )
    assert page.canvas._cab_highlight.pen().color().name() == "#f59e0b"
    assert page.canvas._cab_internal_highlight.pen().color().name() == "#7c3aed"
    result = page._result
    page.set_result(None)
    page.canvas.show_cab_path()
    page.set_result(result, {1: png_bytes()})
    page._select_entity_in_tree("box:1")
    assert page._selected_path() == (0, 0)
    page.close()


def test_settings_recalculation_keeps_automatic_rows_automatic(qapp):
    from count_and_design.application.ai_statistics.models import RackingEntryDraft
    from count_and_design.application.ai_statistics.element_recognition.contracts import (
        PanelOrientation,
    )

    page = _review(qapp)
    inv = page._tree.invs[0]
    entry = RackingEntryDraft(
        rackings="1 P",
        string_pattern="1",
        north_side=False,
        offset_ratio_strings=1.0,
        length_identifier="str_a",
        length_str="1str_a",
    )
    node = replace(
        inv.nodes[0],
        rows=(RowDraft("Row1", racking_entries=(entry,)),),
        panel_orientation="P-N",
    )
    page._tree = replace(page._tree, invs=(replace(inv, nodes=(node,)),))
    page._render_tree(select_path=(0, 0))
    page.orientation_combo.setCurrentIndex(
        page.orientation_combo.findData(PanelOrientation.POSITIVE_SOUTH)
    )
    page._apply_settings()
    updated = page._tree.invs[0].nodes[0]
    assert updated.rows[0].racking_entries[0].rackings == "1 N"
    assert "rows" not in updated.manual_fields
    page._replace_at((0, 0, 0), replace(updated.rows[0], name="Manual Row"))
    assert "rows" in page._tree.invs[0].nodes[0].manual_fields
    page.close()
