from __future__ import annotations

import pytest
from PySide6.QtWidgets import QMessageBox, QTableWidgetItem

from count_and_design.application.ai import BoundingBox
from count_and_design.application.ai_statistics import (
    ArrayLayoutPageInput,
    ElementDetection,
    ElementPageResult,
    ElementRecognitionRequest,
    ElementRecognitionResult,
    InvDraft,
    NodeDraft,
    NodeStringTableRow,
    PanelOrientation,
    RackingEntryDraft,
    ReviewedTree,
    RowDraft,
    SourceReference,
    TrackerDefinition,
    TrackerQuantity,
    recalculate_node,
    reviewed_tree_to_validation_payload,
    summarize_node_rows,
)
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    ElementRecognitionPage,
)


pytestmark = pytest.mark.integration


def _node() -> NodeDraft:
    return NodeDraft(
        name="CBX01",
        special_row=1.0,
        ocr_string_count=9,
        has_ocr_string_count=True,
        tracker_counts=(
            TrackerQuantity("2-STR", 99),
            TrackerQuantity("3-STR", 99),
        ),
        rows=(
            RowDraft(
                name="Row1",
                racking_entries=(
                    RackingEntryDraft(rackings="2+3 N", string_pattern="2+3"),
                    RackingEntryDraft(rackings="2 P", string_pattern="2"),
                ),
            ),
        ),
    )


def test_node_row_summary_derives_strings_and_tracker_counts() -> None:
    """Node 的串数与 Tracker 数量必须由该 Node 的各 Row 汇总得出。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/review.py``
    中汇总函数的对外约定：给定一个 Node，把它各 Row 的 Racking Entry 中写明的宽度
    （本用例为 "2+3" 与 "2"）累加成串数总量，并按宽度归并成按 Tracker 型号计数的
    数量列表；当 Row 同时给出显示的 Racking 文本与结构化宽度时，以显示文本为准。
    Agent3 属性面板用它显示 Node 的串数与数量，Agent4 校验用它提供的结构统计与
    表格 OCR 值比对，因此它是"结构推导值"的唯一来源。

    **2. 必要性（出错时的后果）**
    若汇总把宽度漏算、重复计算或型号归并错误，属性面板会显示错误的串数与数量，而
    Agent4 的"计算值 vs OCR 值"对比会跟着一起偏。用户看到的是"校验通过"但实际结构
    并不吻合，或者无端报出差额并要求人工返工；对以表格 OCR 串数为准的复核流程来说，
    这会让用户无法判断究竟该信表格还是信识别出的结构。

    **3. 回归背景**
    本用例随该文件在 ``9f2cf79 fix: 从Row汇总Node串数和Tracker数量``（2026-09-04）
    引入；该提交本身就是修复——此前 Node 的串数/数量并不从 Row 汇总，而是沿用识别
    结果。用例锁定修复后的汇总行为，属回归用例，但文件当前只有模块级 ``integration``
    标记，未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 从识别链路一侧覆盖结构生成与表格应用（如无法
    配平时的保留行为），并不直接调用这个纯汇总函数；``tests/test_agent3_tracker_lengths.py``
    覆盖 Tracker 长度中位数与离群标注，也不校验汇总。对该纯函数的直接调用仅出现在
    本文件，因此本用例是它唯一的单元级保护；GUI 侧对它的使用由本文件
    test_node_properties_are_read_only_derived_fields_and_apply_uses_editors 间接覆盖。

    **5. 何时更新或删除**
    - 更新：Node 模型新增可参与汇总的 Racking 写法（例如多段宽度或新分隔符）、或
      型号归并规则改变时，同步调整期望的串数与数量，并保持"用显示文本优先"这条约定。
    - 删除：仅当该纯函数被整体移除、汇总改由 Agent3 服务层统一完成时。删除前应把
      "Node 串数与数量必须由 Row 汇总"迁移到新的汇总入口用例，不能让属性面板与
      Agent4 各自发明一套算法。
    """
    string_count, tracker_counts = summarize_node_rows(_node())

    assert string_count == 7
    assert tracker_counts == (
        TrackerQuantity("2-STR", 2),
        TrackerQuantity("3-STR", 1),
    )


def test_recalculate_node_keeps_ocr_provenance_and_derives_row_totals() -> None:
    """重算 Node 时必须保留表格识别的 OCR 串数，只重建 Row 推导出的数量。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/review.py``
    中重算函数的对外约定：重算只负责重建朝向相关的极性与偏移、并按 Row 重新汇总
    Tracker 数量，不得改写 Node 上记录的表格 OCR 串数，也不得改动"是否有 OCR 参考"
    这一来源标记。也就是说，来自表格识别的参考值与来自结构识别的推导值是两类数据，
    前者属于 Agent4 的对比基准，后者属于结构描述。

    **2. 必要性（出错时的后果）**
    重算会在用户改朝向、改吸附步长乃至整段 INV/项目 Apply 时被反复触发。若它把
    OCR 参考替换成结构推导出的数字，Agent4 就会拿结构和自己比对，差额恒为零、校验
    永远"通过"，真实的表格与结构差异被掩盖；若把来源标记抹掉，Agent4 又会显示该
    Node 没有 OCR 参考，用户被告知数据丢失，而实际上表格识别结果还在。

    **3. 回归背景**
    本用例在 ``21aca3d fix: 修复Agent3意外覆盖OCR串数值的问题``（2026-09-10）中由
    旧用例改名并改写期望值而来：此前重算会把表格识别的串数覆盖成 Row 汇总值，修复
    后 OCR 串数与来源标记原样保留。属回归用例，当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 的
    test_agent3_keeps_edited_ocr_count_and_structure_when_trackers_cannot_balance_it
    在服务层覆盖同一条"OCR 参考优先"约定，并延伸验证 Agent4 的差额；本用例锁纯重算
    函数本身。test_node_properties_are_read_only_derived_fields_and_apply_uses_editors
    与 test_node_property_editing_finished_preserves_row_derived_fields 从属性面板两个
    入口间接保护同一约定。

    **5. 何时更新或删除**
    - 更新：重算需要写回新的派生字段（例如新的汇总维度）时，同步补充断言，但必须
      保持"OCR 串数与来源标记不被重算改写"这条边界。
    - 删除：仅当 OCR 参考与结构推导不再并存于 Node（例如拆成两张表）时。删除前应把
      "重算不得覆盖表格识别串数"迁移到新的数据模型用例。
    """
    updated = recalculate_node(_node(), PanelOrientation.TOWARD_BOX, 0.5)

    assert updated.ocr_string_count == 9
    assert updated.has_ocr_string_count is True
    assert updated.tracker_counts == (
        TrackerQuantity("2-STR", 2),
        TrackerQuantity("3-STR", 1),
    )


def test_node_properties_are_read_only_derived_fields_and_apply_uses_editors(qapp) -> None:
    """Node 的串数与 Tracker 数量是只读派生字段，Apply 只按可编辑控件重建该 Node。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中 Agent3 属性面板的对外行为：选中 Node 时，"串数"与"Tracker 数量"必须是只读展示
    值，且数值由该 Node 的 Row 现算得出；可编辑的定位、朝向、吸附步长与重算按钮须
    可见可用。选中 INV 时只显示 INV 级设置，不显示 Node 专属字段。点击 Node 的 Apply
    时，面板应以编辑器里的值（名称、定位、朝向、步长）更新该 Node，同时保留表格 OCR
    串数与"有 OCR 结果"标记不被覆盖。

    **2. 必要性（出错时的后果）**
    这两行派生字段一旦可编辑并直接写回，用户手改的数字就会冒充表格识别的 OCR 值，
    之后 Agent4 拿结构推导值与这个被改过的"参考值"比对，差额被抹平、校验错误地通过；
    若 Apply 不再读取编辑器，用户输入的定位与朝向会静默丢失，点了按钮却像没生效。
    INV 级与 Node 级字段混显，会让用户在错误的层级改设置，波及整段 INV 下的所有 Node。

    **3. 回归背景**
    本用例随 ``9f2cf79 fix: 从Row汇总Node串数和Tracker数量``（2026-09-04）引入。
    该提交之前，串数/数量输入框可编辑并直接写入 OCR 串数与数量字段；修复后改为只读
    并统一从 Row 汇总。用例锁定修复后的只读派生与 Apply 取值行为，属回归用例，当前
    仅带模块级 ``integration`` 标记。后续 ``9f4d401 fix: 修复节点属性编辑栏apply按钮
    失效问题`` 移除了 Node Apply 的确认对话框，本用例不再对对话框做替身。

    **4. 与其他测试的关系**
    test_node_property_editing_finished_preserves_row_derived_fields 覆盖"名称编辑
    结束不得回写派生字段"的同一约定；test_node_apply_rematches_edited_name_and_rebuilds_only_that_node
    覆盖 Apply 的改名重匹配与只重建当前 Node。``tests/test_agent3_workflow_ui.py``
    覆盖属性面板的基础渲染与新增 Node，但不检查派生字段的只读性与 Apply 取值来源。
    本用例是这条 GUI 约定的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：属性面板新增可编辑字段，或派生值改为别处计算时，同步调整可见性与只读
      断言，并保留"派生值只读、Apply 只取编辑器值"的边界。
    - 删除：仅当 Agent3 属性面板被整体替换。替换前应把"串数与数量为只读派生值、
      OCR 参考不得被面板改写"迁移到新面板的等价用例。
    """
    page = ElementRecognitionPage()
    page.set_result(
        ElementRecognitionResult(
            reviewed_tree=ReviewedTree(
                invs=(InvDraft(name="INV1", nodes=(_node(),)),),
            ),
        ),
        {},
    )
    node_item = page.structure_tree.topLevelItem(0).child(0)
    page.structure_tree.setCurrentItem(node_item)
    qapp.processEvents()

    assert not page.node_strings.isEnabled()
    assert not page.tracker_counts.isEnabled()
    assert page.node_strings.value() == 7
    assert page.tracker_counts.text() == "2-STR=2, 3-STR=1"
    # 选中节点时，可编辑的定位/重算控件必须可见且可用，派生字段保持只读。
    assert page.properties_form.isRowVisible(page.special_row)
    assert page.special_row.isEnabled()
    assert page.properties_form.isRowVisible(page.recalculate_button)

    inv_item = page.structure_tree.topLevelItem(0)
    page.structure_tree.setCurrentItem(inv_item)
    qapp.processEvents()
    assert not page.properties_form.isRowVisible(page.special_row)
    assert not page.special_row.isEnabled()
    assert not page.properties_form.isRowVisible(page.node_strings)
    page.structure_tree.setCurrentItem(node_item)
    qapp.processEvents()

    page.name_edit.setText("CBX02")
    page.special_row.setValue(2.5)
    page.orientation_combo.setCurrentIndex(
        page.orientation_combo.findData(PanelOrientation.TOWARD_BOX)
    )
    page.snap_step.setValue(0.5)
    changes = []
    page.review_changed.connect(changes.append)
    page._apply_settings()

    updated = changes[-1].invs[0].nodes[0]
    assert updated.name == "CBX02"
    assert updated.special_row == 2.5
    assert updated.panel_orientation == PanelOrientation.TOWARD_BOX.value
    assert updated.offset_snap_step_strings == 0.5
    assert updated.ocr_string_count == 9
    assert updated.has_ocr_string_count is True
    assert updated.tracker_counts == (
        TrackerQuantity("2-STR", 2),
        TrackerQuantity("3-STR", 1),
    )


def test_node_property_editing_finished_preserves_row_derived_fields(qapp) -> None:
    """属性栏编辑结束时不得把只读派生字段与 OCR 来源标记回写覆盖。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中属性面板"编辑结束"路径的约定：当用户在名称或定位等可编辑控件上完成编辑时，
    Agent3 只更新这些编辑项并保留 Row 推导出的 Tracker 数量，绝不把面板上只读显示的
    串数或"已有表格 OCR 串数"的标记写回模型。表格识别得到的 OCR 参考值必须原样保留，
    供 Agent4 与结构推导值比对。

    **2. 必要性（出错时的后果）**
    "编辑结束"在用户点击别处或按回车时自动触发，用户往往并未意识到自己"提交"了什么。
    如果这里把派生串数当成 OCR 参考写回，或把"有 OCR 结果"标记无条件置真，Agent4 会
    拿结构自身推导出的数字与它自己比对，差额永远为零、"通过"变成假象；反过来若把该
    标记清掉，Agent4 会报该 Node 缺少 OCR 参考，用户以为表格漏识别，实际只是改了个名。

    **3. 回归背景**
    本用例在 ``4c5ebbc``（2026-09-09，提交标题为 "fix: Agent3并发性能提升"）中与源
    文件同批引入。该提交顺带修正了属性编辑结束路径：此前它会用只读控件里的派生值写回
    OCR 串数并把"已有 OCR"标记置真，覆盖表格识别结果。用例锁定这一修复，属回归用例，
    当前仅带模块级 ``integration`` 标记。提交标题未直接描述该缺陷，此处依据提交内的
    源码改动而非标题判定。

    **4. 与其他测试的关系**
    test_node_properties_are_read_only_derived_fields_and_apply_uses_editors 覆盖面板
    可见性与 Apply 取值，走重算按钮路径；本用例专走"编辑结束"自动提交路径，两者互补。
    test_node_property_rename_resolves_reviewed_table_string_count 覆盖改名后按名称
    重新解析表格串数，属另一条约定。``tests/test_agent3_workflow_ui.py`` 不覆盖编辑
    结束不得回写派生字段。本用例是该路径的唯一保护。

    **5. 何时更新或删除**
    - 更新：属性面板新增会在编辑结束时提交的字段，或 OCR 参考的存放方式改变时，同步
      调整断言，但必须保留"编辑结束不回写只读派生值与 OCR 标记"这条边界。
    - 删除：仅当属性面板不再有"编辑结束自动提交"路径。删除前应确认重算按钮路径的
      用例仍要求 OCR 参考不被覆盖。
    """
    page = ElementRecognitionPage()
    page.set_result(
        ElementRecognitionResult(
            reviewed_tree=ReviewedTree(
                invs=(InvDraft(name="INV1", nodes=(_node(),)),),
            ),
        ),
        {},
    )
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0).child(0))
    qapp.processEvents()

    page.name_edit.setText("CBX02")
    page.special_row.setValue(2.5)
    changes = []
    page.review_changed.connect(changes.append)
    page.name_edit.editingFinished.emit()

    updated = changes[-1].invs[0].nodes[0]
    assert updated.name == "CBX02"
    assert updated.special_row == 2.5
    assert updated.ocr_string_count == 9
    assert updated.has_ocr_string_count is True
    assert updated.tracker_counts == (
        TrackerQuantity("2-STR", 2),
        TrackerQuantity("3-STR", 1),
    )


def test_node_apply_rematches_edited_name_and_rebuilds_only_that_node(
    qapp,
    monkeypatch,
) -> None:
    """Node Apply 按改名重新匹配表格行，只重建当前 Node，且不弹确认框。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中 Node 级 Apply 的对外行为，以及 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中表格重算的"定向重建"约定：用户把识别错名的 Node 改成评审表格里写的名字后点击
    Apply，该 Node 应从当页评审表格重新取得 OCR 串数，并按识别到的 Tracker 重建几何
    与 Row；同一 INV 下的兄弟 Node 必须原样不变；Apply 不得弹出确认对话框。用例要求
    表格里的串数取代原始识别值，并据此重建该 Node 的 Row。

    **2. 必要性（出错时的后果）**
    识别把 Node 名字看错是常见情形，用户改名正是要把表格里的正确串数接回来。若 Apply
    不按新名字重匹配，节点会带着错名的空串数进入 Agent4 并显示为数据丢失；若重建范围
    扩大到整个 INV，用户在别的 Node 上手工整理过的 Row 会被一并冲掉；若每次都弹确认框，
    节点级 Apply 会被用户当成失效（这正是本用例诞生的原因）。

    **3. 回归背景**
    本用例在 ``9f4d401 fix: 修复节点属性编辑栏apply按钮失效问题``（2026-09-09）中
    引入。该提交移除了 Node Apply 的确认对话框，并让 Apply 携带改名后的节点、按页
    评审表格定向重建当前 Node，而不是只做本地重算。属回归用例，当前仅带模块级
    ``integration`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 的 test_agent3_table_apply_* 系列在服务层直接
    调用表格重算，验证"无匹配行时保留节点""无页面锚点的用户节点按名解析"等上游约定；
    本用例从 GUI 入口验证同一链路，并额外锁定"只重建当前 Node"与"不弹确认框"。
    ``tests/test_agent3_workflow_ui.py`` 覆盖树的增删改名，但不覆盖改名后的表格重匹配。

    **5. 何时更新或删除**
    - 更新：Apply 语义变化时（例如改为批量重建，或改由独立的"按表格重算"入口承担），
      同步改写断言与说明；若重新引入确认框，必须确认这是产品决定并更新用例。
    - 删除：仅当 Node 属性面板的 Apply 被移除。删除前应把"改名后按表格重匹配且不越界
      重建兄弟节点"这条约定迁移到接替它的入口用例。
    """
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(TrackerDefinition("2-STR", 2),),
        default_panel_orientation=PanelOrientation.TOWARD_BOX,
    )
    original = NodeDraft(
        name="misread",
        recognition_id="p1:node:1",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
        rows=(
            RowDraft(
                "OldRow",
                racking_entries=(
                    RackingEntryDraft(rackings="3 P", string_pattern="3"),
                ),
            ),
        ),
    )
    sibling = NodeDraft(
        name="CBX03",
        recognition_id="p1:node:2",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
        rows=(
            RowDraft(
                "ManualRow",
                racking_entries=(
                    RackingEntryDraft(rackings="9 P", string_pattern="9"),
                ),
            ),
        ),
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", nodes=(original, sibling)),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                detections=(
                    ElementDetection(
                        "p1:node:1",
                        "Node",
                        0.9,
                        BoundingBox(0, 0, 100, 100),
                        1,
                    ),
                    ElementDetection(
                        "p1:tracker:1",
                        "Tracker",
                        0.9,
                        BoundingBox(10, 20, 40, 30),
                        1,
                        parent_id="p1:node:1",
                    ),
                    ElementDetection(
                        "p1:tracker:2",
                        "Tracker",
                        0.9,
                        BoundingBox(60, 20, 90, 30),
                        1,
                        parent_id="p1:node:1",
                    ),
                ),
                table_rows=(NodeStringTableRow("CBX02", 4),),
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0).child(0))
    qapp.processEvents()

    page.name_edit.setText("CBX02")
    page.special_row.setValue(2.5)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Node Apply must not show a confirmation dialog")
        ),
    )

    changes = []
    page.review_changed.connect(changes.append)
    page._apply_settings()

    updated = changes[-1].invs[0].nodes[0]
    assert updated.name == "CBX02"
    assert updated.special_row == 2.5
    assert updated.ocr_string_count == 4
    assert updated.tracker_counts == (TrackerQuantity("2-STR", 2),)
    assert [row.name for row in updated.rows] == ["Row1"]
    assert [entry.string_pattern for entry in updated.rows[0].racking_entries] == [
        "2+2"
    ]
    assert changes[-1].invs[0].nodes[1] == sibling


def test_table_apply_keeps_structure_when_edited_count_cannot_balance(qapp) -> None:
    """评审表格把串数改到识别 Tracker 无法配平时，结构必须保留而不是清零。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中"应用表格并重算"的入口，以及 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中表格重算的约定：用户在表格评审里把某 Node 的串数改成识别到的 Tracker 无法配平的
    值时，Agent3 应以该新值替换 OCR 参考，同时保留原先识别出的 Row 结构与 Tracker
    数量；表格里的编辑值也必须继续显示，而不是被回滚。

    **2. 必要性（出错时的后果）**
    Tracker 只有有限几种规格，用户纠正后的总数未必刚好能被已识别到的 Tracker 配平，
    这是正常业务情形。若此时把结构清成零，Agent4 会看到"计算值为 0"并当成数据丢失，
    用户得到的是无从判断的零与一条"缺失"提示，而不是计算值与 OCR 值的真实差额；用户
    也会以为自己的表格修改没有生效。

    **3. 回归背景**
    本用例在 ``9b1a9c6 fix: 修复修改串数后Agent4中显示为零的问题``（2026-09-10）中
    引入。该提交之前，把表格串数改成无法配平的值会把 Node 结构一并清空，Agent4 因此
    显示为零。用例锁定修复后的"表格值替换 OCR 参考、结构原样保留"行为，属回归用例，
    当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 的
    test_agent3_keeps_edited_ocr_count_and_structure_when_trackers_cannot_balance_it
    在服务层覆盖同一约定，并进一步断言会标注余额不匹配以及 Agent4 的差额；本用例从
    GUI 表格编辑入口验证，断言更集中，并额外要求表格控件仍显示新值。两者互补：一个
    锁服务语义，一个锁用户操作路径。

    **5. 何时更新或删除**
    - 更新：配平规则或表格评审交互变化时（例如允许拆分、合并 Row），同步调整"结构
      保留 + 表格值显示"的观察方式。
    - 删除：仅当表格评审不再即时重算结构。删除前应确保服务层用例仍保护"无法配平时
      不得把节点清成零"这条约定。
    """
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(TrackerDefinition("2-STR", 2),),
        default_panel_orientation=PanelOrientation.TOWARD_BOX,
    )
    node = NodeDraft(
        name="CBX01",
        recognition_id="p1:node:1",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(
                    RackingEntryDraft(rackings="2 P", string_pattern="2"),
                ),
            ),
        ),
        ocr_string_count=2,
        has_ocr_string_count=True,
        tracker_counts=(TrackerQuantity("2-STR", 1),),
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=1, nodes=(node,)),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                detections=(
                    ElementDetection(
                        "p1:node:1",
                        "Node",
                        0.9,
                        BoundingBox(0, 0, 100, 100),
                        1,
                    ),
                    ElementDetection(
                        "p1:tracker:1",
                        "Tracker",
                        0.9,
                        BoundingBox(10, 20, 40, 30),
                        1,
                        parent_id="p1:node:1",
                    ),
                ),
                table_rows=(NodeStringTableRow("CBX01", 2),),
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    qapp.processEvents()

    # 7 strings cannot be balanced by the single detected 2-STR Tracker. The
    # reviewed table count replaces the OCR reference while the recognized
    # structure survives, so Agent4 compares against it instead of showing 0.
    page.table_review_table.item(0, 1).setText("7")
    changes = []
    page.table_review_changed.connect(changes.append)
    page._apply_table_rows_and_recalculate()
    qapp.processEvents()

    updated = changes[-1].reviewed_tree.invs[0].nodes[0]
    assert updated.ocr_string_count == 7
    assert updated.has_ocr_string_count is True
    assert updated.tracker_counts == (TrackerQuantity("2-STR", 1),)
    assert page.table_review_table.item(0, 1).text() == "7"


def _rename_sync_page(qapp) -> ElementRecognitionPage:
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(TrackerDefinition("2-STR", 2),),
        default_panel_orientation=PanelOrientation.TOWARD_BOX,
    )
    node = NodeDraft(
        name="misread",
        recognition_id="p1:node:1",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=1, nodes=(node,)),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                detections=(
                    ElementDetection(
                        "p1:node:1",
                        "Node",
                        0.9,
                        BoundingBox(0, 0, 100, 100),
                        1,
                    ),
                ),
                table_rows=(NodeStringTableRow("CBX02", 4),),
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    qapp.processEvents()
    return page


def test_node_inline_rename_resolves_reviewed_table_string_count(qapp) -> None:
    """在结构树内联改名后，Node 必须按新名字重新取回评审表格里的串数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中树内联改名路径，以及 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中按名称解析表格串数的约定：识别出的 Node 名字若被用户在树里直接改写成当页评审
    表格中的名字（本用例把误读名改成表格里的名字），该 Node 应立即带上表格中该行的
    OCR 串数并标记为"有 OCR 参考"，供 Agent4 比对。

    **2. 必要性（出错时的后果）**
    识别误读名字时，表格识别往往仍拿到了正确的名字与串数，用户改名正是要把两者接回
    一起。若改名后不重新解析，节点会带着"无 OCR 参考"进入 Agent4，界面显示为数据
    丢失；用户即使手工改对了名字也依然看到缺失，进而怀疑整条识别链路不可用。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入。该提交修复的是 Agent3 侧修改（改名、改 Racking、表格修改）后 Agent4 看到
    的串数不同步的问题。用例锁定修复后的改名重解析行为，属回归用例，当前仅带模块级
    ``integration`` 标记。

    **4. 与其他测试的关系**
    同文件的 test_node_property_rename_resolves_reviewed_table_string_count 覆盖属性
    栏改名这第二个入口；test_agent4_payload_gets_resolved_ocr_count_after_rename 进一步
    验证该值确实进入 Agent4 的校验载荷。``tests/test_agent3_workflow_ui.py`` 覆盖树的
    改名操作本身，但不检查改名后的 OCR 参考。三条用例分别锁"树内联改名""属性栏改名"
    "导出给 Agent4"，互不重复。

    **5. 何时更新或删除**
    - 更新：改名入口或名称归一化规则改变时（例如允许带 INV 前缀的匹配方式），同步
      调整用名与期望串数。
    - 删除：仅当 Agent3 不再在改名时解析表格串数，改由导出前统一重解析；此时应把
      本用例迁移到导出用例并保留同等断言强度。
    """
    page = _rename_sync_page(qapp)
    changes = []
    page.review_changed.connect(changes.append)

    page.structure_tree.topLevelItem(0).child(0).setText(0, "CBX02")
    qapp.processEvents()

    updated = changes[-1].invs[0].nodes[0]
    assert updated.name == "CBX02"
    assert updated.ocr_string_count == 4
    assert updated.has_ocr_string_count is True


def test_node_property_rename_resolves_reviewed_table_string_count(qapp) -> None:
    """通过属性栏改名后，Node 也必须按新名字取回评审表格里的串数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中属性栏的名称编辑路径：用户在右侧属性栏把 Node 名称改成当页评审表格中唯一匹配的
    名字并结束编辑后，该 Node 应立刻带上表格该行的 OCR 串数并标记为"有 OCR 参考"。
    这与树内联改名是同一条业务约定的第二个入口，但走的是另一段界面逻辑。

    **2. 必要性（出错时的后果）**
    属性栏是用户修正名称的主要位置之一。如果只有树内联改名会重解析、属性栏改名不会，
    同一操作会因入口不同而结果不一致：用户在属性栏改对了名字，Agent4 仍显示该 Node
    没有 OCR 参考，只能改用树内联方式绕过，形成难以解释的行为差异。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入，与树内联改名用例同批。该提交系统性地修复 Agent3 改名后 Agent4 串数不同步
    的问题，本用例锁定属性栏入口。属回归用例，当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    test_node_inline_rename_resolves_reviewed_table_string_count 覆盖树内联入口，
    test_agent4_payload_gets_resolved_ocr_count_after_rename 覆盖导出载荷。本用例专门
    覆盖属性栏入口，断言与前者相同但触发路径不同；三者共同保证"改名即重解析"在所有
    入口一致。

    **5. 何时更新或删除**
    - 更新：属性栏改名改为即时提交，或改名后需再次确认时，同步调整触发方式。
    - 删除：仅当属性栏与树内联改名合并为同一段逻辑；此时应保留一条覆盖合并后入口的
      用例，并确认旧入口已无独立分支。
    """
    page = _rename_sync_page(qapp)
    changes = []
    page.review_changed.connect(changes.append)

    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0)
    )
    qapp.processEvents()
    page.name_edit.setText("CBX02")
    page.name_edit.editingFinished.emit()

    updated = changes[-1].invs[0].nodes[0]
    assert updated.name == "CBX02"
    assert updated.ocr_string_count == 4
    assert updated.has_ocr_string_count is True


def test_agent4_payload_gets_resolved_ocr_count_after_rename(qapp) -> None:
    """改名解析出的 OCR 串数必须随校验载荷真正送达 Agent4。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/validation/service.py`` 中
    面向 Agent4 的载荷序列化约定：Agent3 评审树在改名（并重解析表格串数）之后导出给
    Agent4 时，Node 的当前名称、OCR 串数以及"是否有 OCR 参考"必须一并写入载荷，不能
    只停留在 Agent3 的内存里。

    **2. 必要性（出错时的后果）**
    Agent4 的校验只认载荷。若序列化遗漏这些字段或用旧值填充，Agent3 界面上刚改好的
    名称与串数不会出现在对比页，用户会看到校验结果与自己在 Agent3 的修改互相矛盾。
    特别是"是否有 OCR 参考"决定 Agent4 是报出差额还是报"缺失"，遗漏它会让已经正确
    修正过的 Node 仍被判定为缺少参考值。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入。该缺陷的表现就是 Agent3 改动后 Agent4 看到旧串数；用例把"改名后的 OCR
    串数进入校验载荷"固定下来。属回归用例，当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py`` 覆盖载荷的整体结构与实体链接（如
    test_agent4_report_keeps_agent3_entity_links_for_navigation、
    test_agent4_node_comparison_shows_union_of_table_rows_and_structure），偏重 Agent4
    侧的消费语义；本用例专测"Agent3 改名后的值是否完整进入载荷"，补上 GUI 编辑到导出
    之间的这一段。同文件的树内联与属性栏改名用例只到 Agent3 模型为止。

    **5. 何时更新或删除**
    - 更新：载荷字段更名或 Agent4 校验入口改变时，同步调整取值路径与断言字段。
    - 删除：仅当 Agent3 不再通过该序列化函数向 Agent4 传值。删除前应把"改名后的
      OCR 串数必须到达 Agent4"迁移到新的导出用例。
    """
    page = _rename_sync_page(qapp)
    changes = []
    page.review_changed.connect(changes.append)

    page.structure_tree.topLevelItem(0).child(0).setText(0, "CBX02")
    qapp.processEvents()

    payload = reviewed_tree_to_validation_payload(changes[-1])
    node_payload = payload["invs"][0]["nodes"][0]
    assert node_payload["name"] == "CBX02"
    assert node_payload["ocr_string_count"] == 4
    assert node_payload["has_ocr_string_count"] is True


def test_table_review_updates_ocr_reference_for_node_without_detection(qapp) -> None:
    """表格评审必须为没有识别框的用户自建 Node 补上 OCR 串数参考。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    的表格编辑路径，以及 ``src/count_and_design/application/ai_statistics/element_recognition/service.py``
    中对无页面锚点 Node 的约定：当表格评审里新增或修改了一行，而对应 Node 是用户手工
    建立、既没有识别框也没有页面锚点时，Agent3 应按名称把该行的串数写入这个 Node 作为
    其 OCR 参考，同时原样保留用户已录入的 Row 与 Tracker 数量。

    **2. 必要性（出错时的后果）**
    漏检的节点需要用户手工补录，而串数只存在于评审表格里。若服务只处理有识别框的
    Node，用户自建的 Node 在 Agent4 里就永远没有 OCR 参考，对比无从进行，用户会误以为
    整个节点的数据都没有传过去；若重算还顺手覆盖了手工录入的 Row，用户刚填的结构也会
    一起丢失。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入，锁定"用户自建 Node 也要拿到表格 OCR 参考"的修复。属回归用例，当前仅带
    模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 的 test_agent3_table_apply_resolves_unanchored_user_node_by_name
    在服务层覆盖同一约定；本用例从表格控件入口走完整路径，并额外断言用户录入的 Row
    与 Tracker 数量未被改动。test_unanchored_node_rename_resolves_unique_table_count
    覆盖"改名时按名称解析"这条相邻路径。

    **5. 何时更新或删除**
    - 更新：手工新增 Node 的流程或表格行匹配规则变化时（例如引入模糊匹配），同步调整
      用名与期望串数，并保留"手工 Row 不被覆盖"这一约定。
    - 删除：仅当评审表格不再是手工 Node 的串数来源。删除前应确认替代入口的用例同样
      要求手工节点获得 OCR 参考。
    """
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(TrackerDefinition("2-STR", 2),),
        default_panel_orientation=PanelOrientation.TOWARD_BOX,
    )
    manual = NodeDraft(
        name="CBX09",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(
                    RackingEntryDraft(rackings="2 P", string_pattern="2"),
                ),
            ),
        ),
        tracker_counts=(TrackerQuantity("2-STR", 1),),
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=1, nodes=(manual,)),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    qapp.processEvents()
    changes = []
    page.table_review_changed.connect(changes.append)

    page.table_review_table.insertRow(0)
    page.table_review_table.setItem(0, 0, QTableWidgetItem("CBX09"))
    page.table_review_table.setItem(0, 1, QTableWidgetItem("7"))
    page._apply_table_rows_and_recalculate()

    updated = changes[-1].reviewed_tree.invs[0].nodes[0]
    assert updated.name == "CBX09"
    assert updated.ocr_string_count == 7
    assert updated.has_ocr_string_count is True
    assert updated.rows == manual.rows
    assert updated.tracker_counts == (TrackerQuantity("2-STR", 1),)


def test_manual_racking_widths_use_canonical_tracker_codes() -> None:
    """手工录入的 Racking 宽度必须映射到项目规范的 Tracker 型号代码。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/review.py``
    中汇总函数对 Tracker 型号命名的约定：当用户在 Racking 里写下一个识别结构里原本
    没有的宽度（本用例在只有一种已识别型号的基础上追加另一种宽度）时，汇总结果必须
    使用项目已知的规范型号代码，而不是拼出合成的型号名；同一宽度在汇总与重算中保持
    稳定。调用方传入项目的 Tracker 定义，即表示"以这些型号为准"。

    **2. 必要性（出错时的后果）**
    Agent4 按 Tracker 型号逐项比对结构与识别结果。如果手工录入的宽度被命名成识别链路
    从未产出过的型号，两侧型号对不上，用户会看到"结构里有但统计里没有"的虚假差异，
    或者该宽度被整体漏掉；同一宽度在不同入口得到不同型号名时，差异会随操作顺序变化，
    问题极难复现。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入。该提交一方面修复改名后的串数同步，另一方面统一手工宽度到规范型号，避免
    手工编辑产生合成型号。属回归用例，当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    test_racking_edit_uses_canonical_tracker_code 从 GUI 的 Racking 编辑入口覆盖同一
    约定，并检查 OCR 串数不因重建而改变；本用例是纯函数层的直接保护。两者一个锁"汇总
    用什么型号名"，一个锁"界面编辑后型号名与数量如何变化"。此外没有其他用例直接调用
    该汇总函数。

    **5. 何时更新或删除**
    - 更新：项目 Tracker 定义的表示方式改变，或新增型号别名时，同步调整定义与期望
      型号，并保持"手工宽度也走规范型号"的约定。
    - 删除：仅当汇总不再负责型号命名。删除前应把"手工录入宽度必须映射到规范型号"
      迁移到新的命名入口用例。
    """
    node = NodeDraft(
        name="CBX01",
        tracker_counts=(TrackerQuantity("2-STR", 1),),
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(
                    RackingEntryDraft(rackings="2+3 P", string_pattern="2+3"),
                ),
            ),
        ),
    )

    definitions = (
        TrackerDefinition("2-STR", 2),
        TrackerDefinition("3-STR", 3),
    )
    string_count, tracker_counts = summarize_node_rows(
        node,
        tracker_definitions=definitions,
    )

    assert string_count == 5
    assert tracker_counts == (
        TrackerQuantity("2-STR", 1),
        TrackerQuantity("3-STR", 1),
    )

    recalculated = recalculate_node(
        node,
        PanelOrientation.TOWARD_BOX,
        0.5,
        inherit_orientation=True,
        inherit_snap_step=True,
        tracker_definitions=definitions,
    )
    assert recalculated.tracker_counts == tracker_counts


def test_racking_edit_uses_canonical_tracker_code(qapp) -> None:
    """在 Racking 表格里改宽度后，Node 的 Tracker 型号与数量要立即重建。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中 Racking 表格编辑路径：用户在某个 Row 的 Racking 文本里写下新的宽度组合后，
    Agent3 应立刻按项目规范型号重建该 Node 的 Tracker 数量（新宽度对应新型号），同时
    保留该 Node 的表格 OCR 串数参考不被改写。

    **2. 必要性（出错时的后果）**
    Racking 是用户修正结构的主要手段。若编辑后不重建 Tracker 数量，Agent4 仍拿旧结构
    去和 OCR 值比对，用户明明改对了却看到持续的差额；若重建时把 OCR 参考一并覆盖成
    推导值，又会掩盖真实的表格与结构差异。两种错误都会让人工修正在最终校验里失去意义。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入，锁定 Racking 编辑触发结构重建、且不破坏 OCR 参考的修复。属回归用例，当前
    仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    test_manual_racking_widths_use_canonical_tracker_codes 在纯函数层校验型号命名；
    ``tests/test_agent3_workflow_ui.py`` 覆盖 Racking 表格的可编辑性与首击即编辑等
    交互，但不检查编辑后的 Tracker 重建。本用例是这条 GUI 编辑链路的唯一保护。

    **5. 何时更新或删除**
    - 更新：Racking 文本的书写格式（分隔符、极性后缀）变化时，同步调整输入与期望
      型号；若 Tracker 重建改由显式按钮触发，需同步调整触发方式。
    - 删除：仅当 Racking 表格不再直接编辑结构。删除前应把"编辑 Racking 后重建 Tracker
      数量且不覆盖 OCR 参考"迁移到替代入口的用例。
    """
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(
            TrackerDefinition("2-STR", 2),
            TrackerDefinition("3-STR", 3),
        ),
        default_panel_orientation=PanelOrientation.TOWARD_BOX,
    )
    node = NodeDraft(
        name="CBX01",
        recognition_id="p1:node:1",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(
                    RackingEntryDraft(rackings="2 P", string_pattern="2"),
                ),
            ),
        ),
        ocr_string_count=5,
        has_ocr_string_count=True,
        tracker_counts=(TrackerQuantity("2-STR", 1),),
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=1, nodes=(node,)),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                detections=(
                    ElementDetection(
                        "p1:node:1",
                        "Node",
                        0.9,
                        BoundingBox(0, 0, 100, 100),
                        1,
                    ),
                ),
                table_rows=(NodeStringTableRow("CBX01", 5),),
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    qapp.processEvents()
    changes = []
    page.review_changed.connect(changes.append)

    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0).child(0)
    )
    qapp.processEvents()
    page.racking_table.item(0, 0).setText("2+3 N")
    qapp.processEvents()

    updated = changes[-1].invs[0].nodes[0]
    assert updated.ocr_string_count == 5
    assert updated.tracker_counts == (
        TrackerQuantity("2-STR", 1),
        TrackerQuantity("3-STR", 1),
    )


def test_recalculate_node_adopts_manually_edited_racking_pattern() -> None:
    """重算时必须采纳用户手工改写的 Racking 宽度，而非恢复识别时的结构。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/review.py``
    中重算函数的约定：Racking 的显示文本是用户可直接改写的字段；当显示文本里的宽度与
    该 Node 先前保存的结构化宽度不一致时，重算应以用户写下的宽度为准，据此更新结构化
    宽度、朝向字段与 Tracker 数量，而不是把识别时的旧宽度恢复回来。

    **2. 必要性（出错时的后果）**
    用户在 Racking 里把宽度从一种规格改成另一种规格，是修正识别错误的常规操作。若重算
    只按旧的结构化字段生成显示文本，用户刚改的宽度会在下一次重算（节点、INV 或整个
    项目的 Apply）时被静默还原，Agent4 又按旧结构校验；用户会反复修改却看不到效果，
    只能怀疑软件没有保存。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入。Racking 显示文本与结构化宽度分裂、导致重算覆盖用户改动，是该提交修复的
    一部分。属回归用例，当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    test_node_apply_keeps_manually_edited_racking_pattern 从 GUI 的 Node Apply 入口
    覆盖同一约定；test_recalculate_node_keeps_typed_polarity_for_every_orientation
    覆盖"极性后缀必须保留"，但只针对显示文本、不涉及宽度采纳。``tests/test_agent3_geometry.py``
    覆盖极性朝向匹配，不覆盖手工宽度采纳。本用例是纯函数层"采纳手工宽度"的唯一保护。

    **5. 何时更新或删除**
    - 更新：重算不再从显示文本回读结构，或 Racking 文本格式变化时，同步调整输入与
      期望的宽度、极性与型号数量。
    - 删除：仅当手工编辑改为直接写结构化字段、显示文本不再是输入通道。删除前应把
      "用户改写的宽度必须在重算后保留"迁移到替代通道的用例。
    """
    definitions = (
        TrackerDefinition("13-string", 13),
        TrackerDefinition("9-string", 9),
    )
    node = NodeDraft(
        name="CBX01",
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(
                    RackingEntryDraft(
                        rackings="9 N",
                        string_pattern="13",
                        north_side=False,
                    ),
                ),
            ),
        ),
        tracker_counts=(TrackerQuantity("13-string", 1),),
    )

    updated = recalculate_node(
        node,
        PanelOrientation.POSITIVE_NORTH,
        1.0,
        tracker_definitions=definitions,
    )

    entry = updated.rows[0].racking_entries[0]
    assert entry.string_pattern == "9"
    assert entry.rackings == "9 N"
    assert entry.north_side is True
    assert updated.tracker_counts == (TrackerQuantity("9-string", 1),)


def test_recalculate_node_keeps_typed_polarity_for_every_orientation() -> None:
    """重算不得改写用户手工输入的 Racking 极性后缀，任意朝向都必须保留。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/review.py``
    中重算函数对极性的约定：当用户直接在 Racking 文本里写明极性（本用例为以北侧为准的
    写法）时，无论当前朝向是正北、正南、正东还是正西，重算都必须保留用户写下的极性，
    只按朝向调整朝向相关字段，不得把它改成按朝向与侧别推导出的另一种极性。

    **2. 必要性（出错时的后果）**
    极性决定接线走向，是业务上必须准确的信息。用户在某个朝向下手工确认过极性后切换或
    重算朝向，如果软件按朝向推导覆盖它，现场会按错误的极性施工，而界面看起来"重算
    成功"，错误不会以任何提示暴露。四种朝向逐一覆盖，正是为了防止只在某一种朝向下
    正确、其余朝向静默出错。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入；同一提交把重算的极性处理改写为优先采纳用户输入的 Racking 文本。属回归
    用例，当前仅带模块级 ``integration`` 标记。此前 ``e9bcf8c fix: Fix polarity
    determination issue`` 与 ``d3e5285`` 也涉及极性，但本用例由 ad56091 引入，不追溯
    更早的提交。

    **4. 与其他测试的关系**
    ``tests/test_agent3_geometry.py`` 的 test_recalculate_node_matches_polarity_for_side
    覆盖"没有用户输入时按朝向与侧别推导极性"，是本用例的互补面：一个验证推导，一个
    验证推导不得覆盖用户输入。test_recalculate_node_adopts_manually_edited_racking_pattern
    则覆盖宽度采纳，不涉及极性后缀。

    **5. 何时更新或删除**
    - 更新：朝向枚举新增取值，或极性的书写格式变化时，同步扩展覆盖的朝向集合与输入。
    - 删除：仅当 Racking 不再接受用户手写极性。删除前应确认"用户输入的极性优先于
      朝向推导"这条业务规则仍有等价保护。
    """
    def entry() -> RackingEntryDraft:
        return RackingEntryDraft(
            rackings="2 N",
            string_pattern="3",
            north_side=False,
        )

    for orientation in (
        PanelOrientation.POSITIVE_NORTH,
        PanelOrientation.POSITIVE_SOUTH,
        PanelOrientation.POSITIVE_EAST,
        PanelOrientation.POSITIVE_WEST,
    ):
        node = NodeDraft(
            name="CBX01",
            rows=(RowDraft("Row1", racking_entries=(entry(),)),),
        )
        updated = recalculate_node(node, orientation, 1.0)
        assert updated.rows[0].racking_entries[0].rackings == "2 N"


def test_node_apply_keeps_manually_edited_racking_pattern(qapp) -> None:
    """Node Apply 重算后必须保留用户在 Racking 里手工改写的结构。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中 Node 级 Apply 的约定：用户在 Racking 表格里把宽度改成另一种规格（本用例是在已经
    识别出一种型号的基础上改成另一种型号）后，再从属性栏执行 Node Apply 重算，Agent3
    必须保留这条手工修改后的 Racking，并据此重建 Tracker 数量，而不是恢复识别时的结构。

    **2. 必要性（出错时的后果）**
    用户改完 Racking 后常常还要顺手调整定位或朝向，再点 Apply。如果这次重算把 Racking
    恢复成识别结果，用户在同一节点上的两处修改会互相打架：定位改了、结构却退回，Agent4
    的校验结果与界面显示不一致，用户无法判断哪次修改真正生效。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入，与 test_node_apply_rematches_edited_name_and_rebuilds_only_that_node 同批，
    共同保证 Apply 不覆盖手工结构。属回归用例，当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    test_recalculate_node_adopts_manually_edited_racking_pattern 在纯函数层验证同一
    约定；本用例验证 GUI 的 Node Apply 入口确实调用了该行为，并验证重建后的型号数量。
    test_node_apply_rematches_edited_name_and_rebuilds_only_that_node 覆盖改名分支。
    两者是本文件中对 Node Apply 的两条互补保护。

    **5. 何时更新或删除**
    - 更新：Apply 的字段范围或 Racking 编辑方式变化时，同步调整流程与期望；若产品
      决定 Apply 应重置手工结构，必须显式改写本用例并说明理由。
    - 删除：仅当 Node Apply 被移除或不再重算结构。删除前应把"Apply 不得覆盖手工
      Racking"迁移到替代重算入口的用例。
    """
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(
            TrackerDefinition("13-string", 13),
            TrackerDefinition("9-string", 9),
        ),
        default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
    )
    node = NodeDraft(
        name="CBX01",
        recognition_id="p1:node:1",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(
                    RackingEntryDraft(
                        rackings="13 P",
                        string_pattern="13",
                        north_side=False,
                    ),
                ),
            ),
        ),
        tracker_counts=(TrackerQuantity("13-string", 1),),
        panel_orientation=PanelOrientation.POSITIVE_NORTH.value,
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=1, nodes=(node,)),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                detections=(
                    ElementDetection(
                        "p1:node:1",
                        "Node",
                        0.9,
                        BoundingBox(0, 0, 100, 100),
                        1,
                    ),
                ),
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    qapp.processEvents()
    changes = []
    page.review_changed.connect(changes.append)

    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(0).child(0)
    )
    qapp.processEvents()
    page.racking_table.item(0, 0).setText("9 N")
    qapp.processEvents()
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0).child(0))
    qapp.processEvents()
    page._apply_settings()

    updated = changes[-1].invs[0].nodes[0]
    assert [item.rackings for item in updated.rows[0].racking_entries] == ["9 N"]
    assert updated.tracker_counts == (TrackerQuantity("9-string", 1),)


def test_unanchored_node_rename_resolves_unique_table_count(qapp) -> None:
    """无页面锚点的自建 Node 改名后，应按评审表格里的唯一名字取回串数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中手工新增 Node 与改名的组合路径：当评审表格里列出了某 Node，而识别（YOLO）漏掉了
    它的框时，用户手工新增 Node 并输入与表格一致的名字，Agent3 应为该 Node 取回表格中
    该行的串数并标记为"有 OCR 参考"。

    **2. 必要性（出错时的后果）**
    漏检节点没有任何识别锚点，表格是它唯一的串数来源。若手工新增的 Node 不参与按名
    解析，用户在 Agent4 里永远看不到这个节点的 OCR 串数，对比表中该节点要么缺失、要么
    显示为无参考；用户会重复补录并逐渐不信任手工修正功能。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入，锁定"无锚点 Node 按名解析表格串数"的修复。属回归用例，当前仅带模块级
    ``integration`` 标记。

    **4. 与其他测试的关系**
    test_table_review_updates_ocr_reference_for_node_without_detection 覆盖表格应用时
    为无识别框 Node 补参考；test_unanchored_node_rename_requires_a_unique_table_name
    覆盖名字不唯一时不得猜测的反面约定。``tests/test_agent3_geometry.py`` 的服务层用例
    覆盖相同的解析规则。本用例是"手工新增 + 改名"这条 GUI 组合路径的保护。

    **5. 何时更新或删除**
    - 更新：手工新增 Node 的默认命名或表格匹配规则变化时，同步调整输入名字与期望串数。
    - 删除：仅当无锚点 Node 不再按名称从表格取数。删除前应把该约定迁移到新的匹配
      入口用例。
    """
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(TrackerDefinition("13-string", 13),),
        default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
    )
    detected = NodeDraft(
        name="CBX01",
        recognition_id="p1:node:1",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
        ocr_string_count=88,
        has_ocr_string_count=True,
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=1, nodes=(detected,)),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                table_rows=(
                    NodeStringTableRow("CBX01", 88),
                    NodeStringTableRow("CBX07", 54),
                ),
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    qapp.processEvents()
    changes = []
    page.review_changed.connect(changes.append)

    # The reviewed table lists CBX07 but YOLO missed its box; the user adds
    # the Node manually and types the table's spelling.
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0))
    qapp.processEvents()
    page._add_node()
    qapp.processEvents()
    page.structure_tree.topLevelItem(0).child(1).setText(0, "CBX07")
    qapp.processEvents()

    added = changes[-1].invs[0].nodes[1]
    assert added.ocr_string_count == 54
    assert added.has_ocr_string_count is True


def test_unanchored_node_rename_requires_a_unique_table_name(qapp) -> None:
    """多处评审表格出现同名节点时不得猜测，只有唯一匹配才取回串数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中按名称解析表格串数的唯一性约定：当多个页面的评审表格里出现同一个 Node 名字时，
    手工新增的无锚点 Node 改名为该名字不得取回任何串数（保持"无 OCR 参考"）；当名字在
    评审表格中唯一时才取回对应行。用例覆盖同一 Node 先遇到歧义名、再改成唯一名的连续
    操作。

    **2. 必要性（出错时的后果）**
    不同页面的表格出现同名节点在真实图纸中很常见。如果软件从多个候选中随便挑一个，
    手工节点会挂上属于另一页 INV 的串数，Agent4 的差额与通过结论全部错误，而且这种
    错误看起来"有数据"，比空值更难被发现；只有明确拒绝猜测，用户才会去核对名字。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入，与同文件 test_unanchored_node_rename_resolves_unique_table_count 同批，
    共同锁定"唯一定位才解析"的规则。属回归用例，当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    test_unanchored_node_rename_resolves_unique_table_count 覆盖唯一匹配时的正向行为；
    本用例覆盖歧义时保持空值以及切换到唯一名后的后续行为。``tests/test_agent3_geometry.py``
    的服务层用例只覆盖单页唯一匹配。本用例是"歧义不得猜测"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：若产品决定处理同名歧义（例如按页面上下文或用户确认取值），必须改写本
      用例以反映新规则，并说明如何避免取到其它 INV 的串数。
    - 删除：仅当无锚点 Node 不再按名称解析串数。删除前应保留"歧义不猜测"的等价保护。
    """
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""), ArrayLayoutPageInput(2, b"")),
        tracker_definitions=(TrackerDefinition("13-string", 13),),
        default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=1, nodes=()),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                table_rows=(NodeStringTableRow("CBX01", 88),),
            ),
            ElementPageResult(
                page_number=2,
                inv_name="INV2",
                image_width=100,
                image_height=100,
                table_rows=(
                    NodeStringTableRow("CBX01", 42),
                    NodeStringTableRow("CBX09", 63),
                ),
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    qapp.processEvents()
    changes = []
    page.review_changed.connect(changes.append)

    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0))
    qapp.processEvents()
    page._add_node()
    qapp.processEvents()
    page.structure_tree.topLevelItem(0).child(0).setText(0, "CBX01")
    qapp.processEvents()

    # Two reviewed tables carry the same name, so no count is guessed.
    ambiguous = changes[-1].invs[0].nodes[0]
    assert ambiguous.ocr_string_count == 0
    assert ambiguous.has_ocr_string_count is False

    page.structure_tree.topLevelItem(0).child(0).setText(0, "CBX09")
    qapp.processEvents()
    unique = changes[-1].invs[0].nodes[0]
    assert unique.ocr_string_count == 63
    assert unique.has_ocr_string_count is True


def _paste_source_page(qapp) -> ElementRecognitionPage:
    page = ElementRecognitionPage()
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(TrackerDefinition("2-STR", 2),),
        default_panel_orientation=PanelOrientation.TOWARD_BOX,
    )
    source = NodeDraft(
        name="CBX02",
        recognition_id="p1:node:1",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 100, 100)),
        rows=(
            RowDraft(
                "Row1",
                racking_entries=(
                    RackingEntryDraft(rackings="2 P", string_pattern="2"),
                ),
            ),
        ),
        ocr_string_count=4,
        has_ocr_string_count=True,
        tracker_counts=(TrackerQuantity("2-STR", 1),),
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(
            invs=(InvDraft(name="INV1", page=1, nodes=(source,)),),
        ),
        pages=(
            ElementPageResult(
                page_number=1,
                inv_name="INV1",
                image_width=100,
                image_height=100,
                detections=(
                    ElementDetection(
                        "p1:node:1",
                        "Node",
                        0.9,
                        BoundingBox(0, 0, 100, 100),
                        1,
                    ),
                ),
                table_rows=(NodeStringTableRow("CBX02", 4),),
            ),
        ),
    )
    page.set_request(request)
    page.set_result(result, {})
    qapp.processEvents()
    return page


def test_pasted_node_drops_all_recognition_provenance(qapp) -> None:
    """复制粘贴 Node 必须断开全部识别来源，且副本仍可按名称解析串数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中复制与粘贴的约定：粘贴出的 Node 是一个全新的业务对象，必须保留可编辑的 Row
    结构，但不得继承源节点的识别标识、页面锚点、识别标注与表格 OCR 参考；副本默认没有
    OCR 参考，之后按用户输入的名字仍可像手工新增节点一样解析串数；源节点本身保持不变。

    **2. 必要性（出错时的后果）**
    用户复制一个节点通常是为了快速录入相似节点。若副本继承页面锚点或识别标识，它会被
    当成原识别的重复对象：画布跳转指向原节点、表格串数被错误继承，Agent4 也会对同一
    识别结果重复计数，整段 INV 的合计与校验随之出错。若副本反倒不能按名称取回串数，
    用户又得另走手工新增流程，粘贴功能形同虚设。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入，锁定粘贴副本"断开识别来源但仍可解析串数"的行为。属回归用例，当前仅带
    模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_workflow_ui.py`` 的 test_agent3_tree_copy_paste_and_level_expansion
    只断言副本的识别标识为空、节点数变化以及层级展开，不检查页面锚点、标注与 OCR
    参考，强度更弱；test_pasted_inv_drops_all_recognition_provenance 覆盖整段 INV 的
    复制粘贴。本用例是 Node 级粘贴完整断开来源的唯一保护。

    **5. 何时更新或删除**
    - 更新：Node 模型新增识别来源字段（例如新的锚点或来源标注）时，必须同步扩展断言，
      确保副本依旧不继承任何识别来源。
    - 删除：仅当粘贴语义改为"引用源节点"；这属于产品行为变更，需另立用例说明引用与
      复制的区别。
    """
    page = _paste_source_page(qapp)
    changes = []
    page.review_changed.connect(changes.append)
    source = page._object_at((0, 0))

    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0).child(0))
    qapp.processEvents()
    page._copy_selected()
    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0))
    page._paste_to_selected()

    pasted = changes[-1].invs[0].nodes[1]
    assert pasted.name == "Node 2"
    assert pasted.recognition_id == ""
    assert pasted.source == SourceReference()
    assert pasted.annotations == ()
    assert pasted.ocr_string_count == 0
    assert pasted.has_ocr_string_count is False
    assert pasted.rows == source.rows
    assert changes[-1].invs[0].nodes[0] == source

    # A detached copy has no page anchor, so it behaves like a manually
    # added Node: renaming it to a name that matches exactly one reviewed
    # table row resolves that row's OCR count.
    page.structure_tree.setCurrentItem(
        page.structure_tree.topLevelItem(0).child(1)
    )
    qapp.processEvents()
    page.name_edit.setText("CBX02")
    page.name_edit.editingFinished.emit()
    assert changes[-1].invs[0].nodes[1].ocr_string_count == 4
    assert changes[-1].invs[0].nodes[1].has_ocr_string_count is True


def test_pasted_inv_drops_all_recognition_provenance(qapp) -> None:
    """复制整段 INV 时，粘贴出的 INV 与其节点都不得继承识别来源。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/views/ai_statistics/pages/element_recognition.py``
    中整段 INV 复制与粘贴的约定：粘贴出的 INV 不能继承源 INV 的页面归属与识别来源，
    其下每个 Node 同样不得继承识别标识、页面锚点、识别标注与表格 OCR 参考，而应表现为
    全新的、可由用户命名的结构。

    **2. 必要性（出错时的后果）**
    用户复制整段 INV 是为了录入结构相似的另一个逆变器。若副本保留了页面归属或识别
    标识，粘贴出的节点会被 Agent4 与源识别结果关联到同一页、同一实体，导致重复计数与
    页面错配；用户之后给副本改名也无法摆脱旧锚点，Agent4 的对比结果会持续错乱。

    **3. 回归背景**
    本用例在 ``ad56091 fix: 修复Agent3与Agent4修改后串数不同步问题``（2026-09-20）
    中引入，与 test_pasted_node_drops_all_recognition_provenance 同批，覆盖 INV 层级的
    粘贴断链。属回归用例，当前仅带模块级 ``integration`` 标记。

    **4. 与其他测试的关系**
    test_pasted_node_drops_all_recognition_provenance 覆盖单个 Node 的复制粘贴，并验证
    副本可再按名称解析串数；``tests/test_agent3_workflow_ui.py`` 的复制粘贴用例只检查
    识别标识为空。本用例专门覆盖 INV 层级的页面归属与节点来源全部断开，是这条约定的
    唯一保护。

    **5. 何时更新或删除**
    - 更新：INV 或 Node 模型新增页面与来源字段时，同步扩展断言，确保整段粘贴不继承
      任何识别来源。
    - 删除：仅当整段 INV 不再支持复制粘贴，或改为引用语义（需另立用例说明）。
    """
    page = _paste_source_page(qapp)
    changes = []
    page.review_changed.connect(changes.append)

    page.structure_tree.setCurrentItem(page.structure_tree.topLevelItem(0))
    qapp.processEvents()
    page._copy_selected()
    page._paste_to_selected()

    pasted_inv = changes[-1].invs[1]
    assert pasted_inv.name == "INV 2"
    assert pasted_inv.page is None
    assert pasted_inv.source == SourceReference()
    pasted_node = pasted_inv.nodes[0]
    assert pasted_node.name == "CBX02"
    assert pasted_node.recognition_id == ""
    assert pasted_node.source == SourceReference()
    assert pasted_node.annotations == ()
    assert pasted_node.ocr_string_count == 0
    assert pasted_node.has_ocr_string_count is False
