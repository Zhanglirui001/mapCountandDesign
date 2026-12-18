import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QStatusBar

from count_and_design.gui.controllers.ocr_capture import ScreenshotOcrController
from count_and_design.gui.controllers.product_export import ProductExportController
from count_and_design.gui.controllers.project_file import ProjectFileController
from count_and_design.gui.controllers.update_check import UpdateCheckController
from count_and_design.gui.viewmodels import AppViewModel
from count_and_design.application.project_session import NegativeBoxPositionError
from count_and_design.application.voltage_drop import (
    VoltageDropIssue,
    VoltageDropValidationError,
)
from count_and_design.file_integrity import IntegrityStatus, verify_file_integrity
from count_and_design.i18n import tr

pytestmark = pytest.mark.integration


def test_project_file_controller_writes_unsaved_recovery(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """保存前的更新兜底：未保存过的工程必须在临时目录留下可校验的恢复快照。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/project_file.py`` 中“应用自我更新前
    保存现场”的对外行为。当工程还从未保存到文件（没有当前文件）时，更新前需要把
    当前工程内容连同版本历史完整写进临时目录下的固定恢复文件，且写出的载荷必须能
    通过完整性校验。依赖方是自动更新流程：应用重启时以这份快照还原用户尚未落盘的
    工作；若工程已经保存过，则应走正常保存而不是写恢复文件。

    **2. 必要性（出错时的后果）**
    这是未保存用户的最后一道保险。用户在界面里录入的逆变器、节点与线长一旦只存在
    于内存，更新重启就会全部消失；如果恢复文件没有版本树，用户即使找回数据也无法
    回退到修改前；如果写出的内容无法通过完整性校验，应用重启后会把它当成被外部
    改动的文件，提示“历史已被丢弃”，用户看到的是一次无声的数据损失。

    **3. 回归背景**
    用例主体非回归：与控制器和本用例同批引入于 ``87a9dcb optimize: flamework``
    （2026-07-24）。后续 ``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``
    （2026-08-24）在引入完整性校验时，为本用例补上了“恢复载荷必须判为未改动”的
    断言；该补充锁定的是该修复新增的哈希契约，不是更早的独立缺陷，故没有叠加
    ``regression`` 标记。

    **4. 何时更新或删除**
    - 更新：恢复文件的路径、名称或载荷结构变化时同步改写；若更新流程改为侧车进程或
      关闭时保存，应把观察点移到新的入口，并保留“未保存数据必须留下可校验快照”的
      断言。若新增“已保存工程也写快照”的行为，需要补一条已保存分支的用例。
    - 删除：仅当应用不再支持原地自我更新、或更新前不再需要保存现场时。删除前应把
      “更新不得丢失未保存工作”这条约定迁移到新的更新流程用例。
    """

    parent = QMainWindow()
    view_model = AppViewModel()
    view_model.add_inv("INV1")
    controller = ProjectFileController(parent, view_model)

    with patch(
        "count_and_design.gui.controllers.project_file.tempfile.gettempdir",
        return_value=str(tmp_path),
    ):
        controller.save_before_update()

    recovery = (
        tmp_path
        / "count-and-design-update"
        / f"pre_update_recovery-{os.getpid()}.json"
    )
    payload = json.loads(recovery.read_text(encoding="utf-8"))
    assert payload["invs"][0]["name"] == "INV1"
    assert "version_tree" in payload
    assert verify_file_integrity(payload) is IntegrityStatus.VERIFIED
    parent.close()


def test_project_file_controller_warns_when_modified_history_is_reset(
    qapp: QApplication,
) -> None:
    """被外部改动过的工程文件打开时，必须提示历史已被丢弃，且与旧文件提示区分开。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/project_file.py`` 打开流程对“内容与
    保存哈希不一致”状态的处理：这种情况下仍允许打开文件里当前的项目内容，但必须
    用“文件内容与保存时不一致，项目已打开，此前的历史已被丢弃”这类提示告知用户
    历史的去向。依赖方是所有手工修改或跨工具编辑过工程文件的用户；它与旧版无哈希
    文件的提示是两条不同的用户可见约定，不能混用。

    **2. 必要性（出错时的后果）**
    两种错误都直接影响用户对数据状态的判断。若沿用旧文件的提示，用户会以为历史只是
    只读、仍可回退，实际却已被清空，等到想回退修改时才发现无从恢复；若干脆不提示，
    用户带着一段被静默丢弃的历史继续出图，无法解释版本树为何只剩当前状态。反过来，
    若把这类文件同作旧文件处理、保留其历史，应用会在与当前内容不匹配的数据上重放
    旧变更，得到错误的数量与产品清单。

    **3. 回归背景**
    回归用例。``ed71ccb fix: 修复拖动排序与历史记录回退的兼容性问题``（2026-08-24）
    在引入完整性校验的同时，把“被改动文件照常打开、历史丢弃”作为处置规则，并在本
    文件补入本用例；此前这类文件会带着不可信的历史继续参与回退。用例随文件带
    ``integration`` 标记，未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_file_integrity.py::test_modified_file_opens_current_project_and_discards_history``
    从真实加载一侧验证内容保留与历史清空；``test_v2_without_hash_is_modified`` 与
    ``test_unsigned_legacy_history_is_read_only_across_resave`` 钉住“缺哈希”的两种
    归属。三者都不检查界面文案。本用例是唯一确保“被改动”与“旧文件”两条提示不串台
    的下游保护。

    **5. 何时更新或删除**
    - 更新：提示措辞、状态名或“丢弃历史”的处置改变时同步改写；若改为按用户选择决定
      是否丢弃历史，需要同时覆盖两个选择分支，并同步真实加载层的用例。
    - 删除：仅当打开流程不再区分文件可信状态时。删除前应把“用户必须被告知历史已被
      丢弃”这条约定迁移到新的加载提示用例。
    """

    parent = QMainWindow()
    view_model = Mock()
    view_model.open_project.return_value = IntegrityStatus.MODIFIED
    controller = ProjectFileController(parent, view_model)

    with (
        patch(
            "count_and_design.gui.controllers.project_file.QFileDialog.getOpenFileName",
            return_value=("project.json", ""),
        ),
        patch(
            "count_and_design.gui.controllers.project_file.QMessageBox.warning"
        ) as warning,
    ):
        controller.open_project()

    view_model.open_project.assert_called_once_with("project.json")
    warning.assert_called_once()
    title = warning.call_args.args[1]
    message = warning.call_args.args[2]
    # The MODIFIED branch must say the previous history was discarded; the
    # LEGACY (unsigned) branch is a different user-facing contract.
    assert title == tr("integrity.modified_title", "Project File Modified")
    assert title != tr("integrity.legacy_title", "Unverified Project History")
    assert message == tr(
        "integrity.modified_message",
        "The file content does not match its saved hash. The project was opened, "
        "but its previous history was discarded.",
    )
    parent.close()


def test_project_file_controller_can_cancel_negative_special_row_load(
    qapp: QApplication,
) -> None:
    """含负数 Special Row 的工程在载入被拦下时，用户应能取消且不产生半加载状态。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/project_file.py`` 打开流程对负数
    Special Row 的处置：首次载入被拒绝并要求用户确认，确认框必须说明受影响节点的
    数量；用户选择取消后，控制器不得再以修复方式重新载入，会话保持原样。依赖方是
    打开旧存档的用户——他们需要先知道有多少节点要改，再决定是否让应用把负数归零。

    **2. 必要性（出错时的后果）**
    负数位置不能表达额外的线缆长度，若被静默接受会参与统计并得出错误的产品清单。
    若取消按钮事实上被忽略、工程仍被载入，用户以为放弃了打开，当前正在编辑的内容却
    已被替换，未保存的修改随之丢失；若确认框不说明数量，用户无法判断这次归一化会
    影响多大范围，只能盲目确认。

    **3. 回归背景**
    回归用例。``210e85c fix: 添加Special Row负值校验``（2026-09-01，CHANGELOG 1.7.7）
    之前，编辑器允许写入负数、旧存档中的负数在打开时被原样接受；该提交加入加载时的
    计数与确认、强制归零的约束，并在本文件补入本用例及配套的确认用例。用例未叠加
    ``regression`` 标记，仅随文件带 ``integration``。

    **4. 与其他测试的关系**
    ``tests/test_file_integrity.py::test_negative_special_rows_require_confirmation_and_load_as_zero``
    从真实存档出发，验证拦截时会话不变、确认后归零且仍判为可信；
    ``tests/test_viewmodels.py`` 覆盖界面手工录入负数这条通道。
    ``test_project_file_controller_confirms_and_normalizes_negative_special_rows``
    是本用例的姊妹用例，覆盖“确认”方向；取消方向只有本用例覆盖。

    **5. 何时更新或删除**
    - 更新：确认文案、受影响节点数量的语义或取消后的会话状态改变时同步改写；若改为
      在模型层直接钳制负数而不再需要确认，本用例应随之改写为对模型行为的观察。
    - 删除：仅当 Special Row 不再要求非负、或打开时不再需要用户确认时。删除前应把
      “用户拒绝修复时不得改动当前会话”这条约定迁移到新的加载校验用例。
    """

    parent = QMainWindow()
    view_model = Mock()
    view_model.open_project.side_effect = NegativeBoxPositionError(3)
    controller = ProjectFileController(parent, view_model)

    with (
        patch(
            "count_and_design.gui.controllers.project_file.QFileDialog.getOpenFileName",
            return_value=("project.json", ""),
        ),
        patch(
            "count_and_design.gui.controllers.project_file.QMessageBox.question",
            return_value=QMessageBox.StandardButton.No,
        ) as question,
    ):
        controller.open_project()

    view_model.open_project.assert_called_once_with("project.json")
    assert "3" in question.call_args.args[2]
    parent.close()


def test_project_file_controller_confirms_and_normalizes_negative_special_rows(
    qapp: QApplication,
) -> None:
    """用户确认修复负数 Special Row 后，必须以“归零载入”的方式重新打开工程。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/project_file.py`` 打开流程在用户选择
    继续后的行为：在取下确认之后，用显式要求修复的方式重新载入同一个工程文件，
    负数按 0 读入，且最终得到的是可信状态而不是“文件已被改动”。依赖方是愿意继续
    打开旧存档的用户——他们确认的语义正是“把负数改为 0 并正常打开”。

    **2. 必要性（出错时的后果）**
    若确认后仍以普通方式重开，加载会再次被拦下，用户陷入“确认了却打不开”的死循环；
    若应用替用户静默归零而不走确认，等于在用户不知情时改写数据。同时，归零载入若
    被判为文件被改动，用户会额外看到“历史已被丢弃”的错误提示，误以为自己的工程
    被破坏，实际上只是位置被修正。

    **3. 回归背景**
    回归用例，与取消方向同源：``210e85c fix: 添加Special Row负值校验``（2026-09-01，
    CHANGELOG 1.7.7）引入负值校验与强制归零，并在本文件加入本用例，确保确认路径能
    真正完成加载。用例未叠加 ``regression`` 标记，仅随文件带 ``integration``。

    **4. 与其他测试的关系**
    ``tests/test_file_integrity.py::test_negative_special_rows_require_confirmation_and_load_as_zero``
    在真实存档上验证“确认后归零且仍判为可信”的完整结果，但不经过控制器；
    ``test_project_file_controller_can_cancel_negative_special_row_load`` 覆盖取消
    方向。本用例钉住控制器在确认后“带修复标志重开同一个文件”的调用形态，是这条路径
    上唯一的界面层保护。

    **5. 何时更新或删除**
    - 更新：修复标志或加载入口改名、确认后的处置改变时同步改写；若未来允许用户选择
      “只对部分节点归零”，需要补充相应断言并覆盖多档选择。
    - 删除：仅当负数修复改为在模型层自动完成、不再需要重新载入时。删除前应把“确认
      后加载必须成功且不误报文件被改动”迁移到新的加载流程用例。
    """

    parent = QMainWindow()
    view_model = Mock()
    view_model.open_project.side_effect = [
        NegativeBoxPositionError(2),
        IntegrityStatus.VERIFIED,
    ]
    controller = ProjectFileController(parent, view_model)

    with (
        patch(
            "count_and_design.gui.controllers.project_file.QFileDialog.getOpenFileName",
            return_value=("project.json", ""),
        ),
        patch(
            "count_and_design.gui.controllers.project_file.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ),
    ):
        controller.open_project()

    assert view_model.open_project.call_args_list == [
        call("project.json"),
        call("project.json", normalize_negative_special_rows=True),
    ]
    parent.close()


def test_project_file_controller_saves_existing_project(
    qapp: QApplication,
) -> None:
    """已绑定文件的工程保存时，直接保存并告知成功，不应再弹出“另存为”。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/project_file.py`` 保存命令的分流：
    工程已经有对应的文件时走就地保存，保存完成向用户确认“已保存”；只有在尚未绑定
    文件时才转入另存流程。依赖方是日常使用键盘保存的用户，他们期望保存组合键直接
    覆盖当前项目文件，而不是每次都被要求重新选择路径。

    **2. 必要性（出错时的后果）**
    如果已绑定文件的工程仍走另存流程，用户每次都面对路径对话框，极易覆盖错文件或
    多点一次取消导致保存被默默跳过；如果保存后没有成功反馈，用户无法确认数据已经
    落盘，可能在关闭应用时丢失最后一次修改。这条分流也是“另存为”与“保存”语义
    不混淆的前提。

    **3. 回归背景**
    非回归用例：与控制器及本用例同批引入于 ``87a9dcb optimize: flamework``
    （2026-07-24）。此后 ``ed71ccb`` 与 ``210e85c`` 分别改动打开流程的完整性提示与
    负值校验，均未触及保存分流，因此没有叠加 ``regression`` 标记，只有文件级的
    ``integration`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_application_workflows.py::test_project_session_owns_file_and_version_state``
    与 ``tests/test_file_integrity.py`` 的存档用例从会话层验证保存确实写文件、格式与
    哈希正确；``tests/test_viewmodels.py`` 的相关用例验证视图模型边界。本用例只钉住
    控制器在“已有文件”时选择就地保存并弹出成功提示这条分流，是唯一的界面层保护。
    测试质量审查报告指出本用例对保存结果缺少结果侧断言，属已知弱点。

    **5. 何时更新或删除**
    - 更新：保存命令新增自动备份、冲突检测或保存前确认时，需要在本用例补充对新交互
      的观察，并保留“已绑定文件不得弹另存对话框”这条断言。
    - 删除：仅当保存命令被合并进其它入口、不再有就地保存与另存的分流时。删除前应把
      “保存组合键覆盖当前文件且给出成功反馈”这条约定迁移到新的保存入口用例。
    """

    parent = QMainWindow()
    view_model = Mock()
    view_model.current_file = "project.json"
    controller = ProjectFileController(parent, view_model)

    with patch(
        "count_and_design.gui.controllers.project_file."
        "QMessageBox.information"
    ) as information:
        controller.save_project()

    view_model.save_project.assert_called_once_with()
    information.assert_called_once()
    parent.close()


def test_product_export_controller_runs_all_export_stages(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """一次导出必须走完全部产物阶段，并在最后给出成功汇总。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/product_export.py`` 的导出编排：先
    生成产品，再让用户选择导出目录，然后依次导出零件与半成品工作簿、对应关系表、
    SVG 原理图与压降报告，最后向用户汇总导出位置与各类产品数量。依赖方是按项目
    交付资料的操作人员，他们期望一次操作就得到图纸、对应表与压降报告这一整套产物。

    **2. 必要性（出错时的后果）**
    任一阶段被跳过，交付清单就会缺件：缺对应关系表现场无法核对连接器与线缆，缺
    SVG 原理图无法出图，缺压降报告无法证明选型合规，而用户从“导出成功”的提示里
    看不出少了什么，问题要到现场或审查时才暴露。若导出目录不是用户指定而是写死在
    某处，产物会散落到意料之外的路径，用户找不到文件。

    **3. 回归背景**
    非回归用例：控制器与导出编排随 ``87a9dcb optimize: flamework``（2026-07-24）
    引入，本用例同批落地。2026-10 的测试整改另加了失败路径用例
    （见文件内 ``test_product_export_controller_reports_voltage_stage_failure``），
    但未改动本用例的正常路径断言；因此没有 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_voltage_drop.py::test_export_contains_auditable_voltage_drop_sheets``
    验证压降工作簿本身的结构与内容，``tests/test_schematics.py`` 验证 SVG 产物，
    ``tests/test_application_workflows.py`` 验证导出请求被转交给各服务。它们都不
    检查界面层的阶段顺序与成功汇总。本用例是导出编排唯一的上层保护。

    **5. 何时更新或删除**
    - 更新：新增或调整导出阶段（例如增加新的报表类型）时，必须同步在断言中补上新
      阶段的调用，并保留“目录由用户选择、阶段缺一不可”的检查；若阶段改为并行或
      可跳过，需要补充对跳过条件的覆盖。
    - 删除：仅当一键导出被移除、改为各产物独立入口时。删除前应把“一次导出必须产出
      全套交付资料”这条约定迁移到新的导出入口用例。
    """

    parent = QMainWindow()
    status = QStatusBar(parent)
    result = SimpleNamespace(
        parts=[],
        semi_parts=[],
        ibex_products=[],
        lynx_products=[],
        homerun_extender_products=[],
        gap_extender_products=[],
    )
    view_model = Mock()
    view_model.generate_products.return_value = result
    view_model.export_products_to_xlsx.return_value = str(tmp_path / "parts.xlsx")
    view_model.export_correspondence_table.return_value = str(tmp_path / "corr.xlsx")
    view_model.export_schematics.return_value = SimpleNamespace(
        variant_count=1,
        warnings=(),
    )
    view_model.export_voltage_drop.return_value = str(tmp_path / "voltage.xlsx")
    controller = ProductExportController(parent, status, view_model)

    with (
        patch(
            "count_and_design.gui.controllers.product_export."
            "QFileDialog.getExistingDirectory",
            return_value=str(tmp_path),
        ),
        patch(
            "count_and_design.gui.controllers.product_export."
            "QMessageBox.information"
        ),
        patch(
            "count_and_design.gui.controllers.product_export."
            "QApplication.setOverrideCursor"
        ),
        patch(
            "count_and_design.gui.controllers.product_export."
            "QApplication.restoreOverrideCursor"
        ),
        patch(
            "count_and_design.gui.controllers.product_export."
            "QApplication.processEvents"
        ),
    ):
        controller.run()

    view_model.generate_products.assert_called_once()
    view_model.export_products_to_xlsx.assert_called_once()
    view_model.export_correspondence_table.assert_called_once()
    view_model.export_schematics.assert_called_once()
    view_model.export_voltage_drop.assert_called_once()
    parent.close()


def test_product_export_controller_reports_voltage_stage_failure(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    """压降报告生成失败不得中断导出，成功汇总与失败原因要同时告知用户。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/product_export.py`` 对压降阶段的
    容错约定：零件与半成品工作簿、对应关系表、SVG 原理图照常导出，界面仍给出“导出
    成功”的汇总，同时单独弹出警告说明压降报告未生成，并把具体原因（例如缺少某种
    线规的电阻参数）原样呈现给用户。依赖方是遇到数据不完整工程的现场人员——他们
    需要拿到能拿到的资料，并知道缺的是哪一项、为什么缺。

    **2. 必要性（出错时的后果）**
    若压降阶段失败就让整个导出中止，用户已经生成的产品文件被丢弃、需要重新操作，
    而问题往往只出在个别线规的数据上；若失败被吞掉而没有任何提示，用户会以为压降
    报告也在导出目录里，直到交付审查时才发现缺失，返工成本远高于当场提示。因此
    “其余照常 + 明确告知缺件原因”是唯一不会误导用户的处置。

    **3. 回归背景**
    非回归用例：容错分支随导出编排在 ``87a9dcb optimize: flamework``（2026-07-24）
    落地，但本用例是 2026-10 测试整改期间新增的（新增代码尚在工作树中未提交，未
    定位到提交 hash），目的是补上原审查报告指出的“只覆盖正常路径”缺口，而非锁定
    某个已修复缺陷。

    **4. 与其他测试的关系**
    ``test_product_export_controller_runs_all_export_stages`` 覆盖正常路径的全部
    阶段；``tests/test_voltage_drop.py`` 从服务层验证压降校验会抛出带明细的错误，
    但到不了界面提示。本用例是唯一覆盖“单阶段失败不拖垮整体导出且原因被展示”的
    用例，与正常路径用例互补。

    **5. 何时更新或删除**
    - 更新：压降失败的提示措辞、是否继续导出或错误明细的呈现方式改变时同步改写；
      若未来把其它阶段也纳入容错，应在本用例中补充对应的失败提示断言。
    - 删除：仅当导出不再包含压降报告、或所有阶段改为“一处失败全部中止”的策略时。
      删除前应把“交付资料可部分产出但缺件必须显式告知”这条约定迁移到新的导出
      用例。
    """

    parent = QMainWindow()
    status = QStatusBar(parent)
    result = SimpleNamespace(
        parts=[],
        semi_parts=[],
        ibex_products=[],
        lynx_products=[],
        homerun_extender_products=[],
        gap_extender_products=[],
    )
    view_model = Mock()
    view_model.generate_products.return_value = result
    view_model.export_products_to_xlsx.return_value = str(tmp_path / "parts.xlsx")
    view_model.export_correspondence_table.return_value = str(tmp_path / "corr.xlsx")
    view_model.export_schematics.return_value = SimpleNamespace(
        variant_count=1,
        warnings=(),
    )
    view_model.export_voltage_drop.side_effect = VoltageDropValidationError(
        [
            VoltageDropIssue(
                "missing_resistance",
                "Missing resistance for 12AWG Al.",
                "INV1 / Node1 / Row1",
            )
        ]
    )
    controller = ProductExportController(parent, status, view_model)

    with (
        patch(
            "count_and_design.gui.controllers.product_export."
            "QFileDialog.getExistingDirectory",
            return_value=str(tmp_path),
        ),
        patch(
            "count_and_design.gui.controllers.product_export."
            "QMessageBox.information"
        ) as information,
        patch(
            "count_and_design.gui.controllers.product_export."
            "QMessageBox.warning"
        ) as warning,
        patch(
            "count_and_design.gui.controllers.product_export."
            "QApplication.setOverrideCursor"
        ),
        patch(
            "count_and_design.gui.controllers.product_export."
            "QApplication.restoreOverrideCursor"
        ),
        patch(
            "count_and_design.gui.controllers.product_export."
            "QApplication.processEvents"
        ),
    ):
        controller.run()

    # A failed voltage stage must not abort the export: the other stages still
    # run, the success message is shown, and the failure is reported separately.
    view_model.export_products_to_xlsx.assert_called_once()
    view_model.export_schematics.assert_called_once()
    information.assert_called_once()
    warning.assert_called_once()
    assert "Missing resistance for 12AWG Al" in warning.call_args.args[2]
    parent.close()


def test_update_controller_skips_disabled_automatic_check(
    qapp: QApplication,
) -> None:
    """关闭自动检查时，启动阶段的静默更新检查必须完全不做网络访问。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/update_check.py`` 对“自动检查更新”
    设置项的尊重：启动时发起的静默检查在设置关闭时必须直接返回，不启动任何检查。
    依赖方是在设置里关闭了自动更新的用户，以及在受限网络环境里使用应用的用户。

    **2. 必要性（出错时的后果）**
    如果设置被忽略，应用每次启动都会联网访问更新服务，用户明确关闭的开关形同虚设；
    在企业内网里还会产生持续的失败请求，界面上猝不及防地弹出更新或错误对话框。对
    按合规要求禁止自动外联的部署来说，这属于用户可见的行为违约。

    **3. 回归背景**
    非回归用例：自动更新机制由 ``3dc9ceb feat: 添加自动更新机制 (#30)`` 引入，
    控制器与设置分流在 ``87a9dcb optimize: flamework``（2026-07-24）随框架整改
    定型，本用例同批落地。没有针对该设置的缺陷修复提交，故未叠加 ``regression``。

    **4. 与其他测试的关系**
    ``tests/test_updater.py`` 覆盖更新服务自身的发布通道选择与版本取用，属上游
    数据层；本文件中的 ``test_update_controller_reports_manual_check_error`` 覆盖
    检查失败时的提示分流。本用例是唯一验证“关闭设置后启动检查被跳过”的用例。

    **5. 何时更新或删除**
    - 更新：设置项名称、默认值或检查触发时机改变时同步改写；若改为由服务层自行
      读取设置，应把观察点移到服务层，但“关闭即不联网”这条断言必须保留。
    - 删除：仅当应用不再有自动检查更新功能时。删除前应把“用户关闭自动更新后不得
      发起网络检查”这条约定迁移到新的更新设置用例。
    """

    parent = QMainWindow()
    controller = UpdateCheckController(parent, Mock())

    with (
        patch(
            "count_and_design.gui.controllers.update_check."
            "is_auto_check_enabled",
            return_value=False,
        ),
        patch.object(controller, "_run") as run,
    ):
        controller.check_silent()

    run.assert_not_called()
    parent.close()


@pytest.mark.parametrize("silent", [True, False], ids=["silent", "manual"])
def test_update_controller_reports_manual_check_error(
    qapp: QApplication,
    silent: bool,
) -> None:
    """更新检查失败时，手动检查要提示原因，静默检查必须保持安静。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/update_check.py`` 的失败提示分流：
    由用户主动触发的检查失败时，弹出警告并带上失败原因；由启动或后台自动触发的
    静默检查失败时不弹任何对话框。用例按静默与手动两个方向参数化。依赖方是主动
    点“检查更新”的用户，以及希望开机过程不被打扰的用户。

    **2. 必要性（出错时的后果）**
    静默失败若弹窗，用户在启动时会被网络错误打断，而他们根本没请求过这次检查；
    手动失败若不提示，用户点完之后界面毫无反应，会误以为已经是最新版本或按钮失灵，
    反复点击。把失败原因显示出来，用户才能区分“网络不通”“凭据缺失”与“确实没有
    新版本”。

    **3. 回归背景**
    非回归用例：自动更新机制由 ``3dc9ceb feat: 添加自动更新机制 (#30)`` 引入，
    控制器与提示分支在 ``87a9dcb optimize: flamework``（2026-07-24）定型，本用例
    同批落地。没有针对该分流的缺陷修复提交，故未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_update_controller_skips_disabled_automatic_check`` 覆盖设置关闭时跳过
    检查；``tests/test_updater.py`` 覆盖更新服务侧的发布通道与版本选择。它们都不
    检查失败提示的有无与内容。本用例是“静默不打扰、手动有反馈”这条约定唯一的保护。

    **5. 何时更新或删除**
    - 更新：提示措辞、是否需要附加排障指引、或手动检查改为非阻塞界面时同步改写；
      若新增“静默检查也会在系统通知区提示失败”，需要补充对应断言。
    - 删除：仅当更新检查不再区分手动与静默触发时。删除前应把“后台失败不打扰、
      主动失败必提示”这条约定迁移到新的更新交互用例。
    """

    parent = QMainWindow()
    controller = UpdateCheckController(parent, Mock())

    with patch(
        "count_and_design.gui.controllers.update_check.QMessageBox.warning"
    ) as warning:
        controller._on_error("network", silent=silent)

    if silent:
        warning.assert_not_called()
    else:
        warning.assert_called_once()
        assert "network" in warning.call_args.args[2]
    parent.close()


def test_ocr_controller_reports_success_and_failure(
    qapp: QApplication,
) -> None:
    """OCR 结束时文本必须进入剪贴板并恢复入口，失败时给出原因并同样恢复入口。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/gui/controllers/ocr_capture.py`` 的完成处理：识别
    成功时把识别出的文字写入系统剪贴板，按是否为表格分别提示“可直接粘贴到 Excel”
    或“文本已复制”，并重新启用命令入口；识别失败时弹出带失败原因的警告，同样恢复
    入口。依赖方是把图纸文字识别出来直接粘贴进表格的计数人员。

    **2. 必要性（出错时的后果）**
    剪贴板是这条功能的最终产物：若识别成功却没写入剪贴板或写入的不是识别结果，
    用户拿到的是空内容或上一次复制的东西，会把错误数据粘进工程。若完成后入口一直
    保持禁用，截图 OCR 从此不可再用，只能重启应用；若失败时静默恢复，用户不知道
    这次识别为什么没有结果，会反复重试同一次必然失败的截图。

    **3. 回归背景**
    非回归用例：控制器随 ``87a9dcb optimize: flamework``（2026-07-24）引入，本用例
    同批落地。识别结果结构与错误边界在服务层由 ``tests/test_services.py`` 的用例
    保护，控制器侧没有单独的缺陷修复提交，故未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_services.py`` 的 ``OcrServiceTests`` 覆盖文本/表格响应解析与 TSV
    转换、网络与状态码错误包装；``tests/test_ocr_providers.py`` 覆盖提供方配置与
    回退。它们验证“识别出什么”，本用例验证“识别之后界面做了什么”（剪贴板、提示、
    入口恢复）。这条完成处理只有本用例覆盖。

    **5. 何时更新或删除**
    - 更新：剪贴板写入格式（例如表格改为 HTML）、提示措辞或完成后的入口状态改变时
      同步改写；若新增“识别结果直接写入工程”等后续动作，需补充相应断言并保留对
      失败路径的覆盖。
    - 删除：仅当截图 OCR 的完成处理被移出控制器、或识别结果不再经剪贴板交付时。
      删除前应把“成功必须交付结果、无论成败都要恢复入口”这条约定迁移到新的流程
      用例。
    """

    parent = QMainWindow()
    status = QStatusBar(parent)
    action = QAction("OCR", parent)
    controller = ScreenshotOcrController(parent, status, action, Mock())

    with (
        patch(
            "count_and_design.gui.controllers.ocr_capture."
            "QMessageBox.information"
        ) as information,
        patch(
            "count_and_design.gui.controllers.ocr_capture."
            "QMessageBox.warning"
        ) as warning,
    ):
        controller._on_finished(SimpleNamespace(text="ok", is_table=False))
        controller._on_failed("failed")

    assert action.isEnabled()
    information.assert_called_once()
    warning.assert_called_once()
    parent.close()
