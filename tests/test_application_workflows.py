from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from count_and_design.application import export_workflow
from count_and_design.application.export_workflow import ExportWorkflow
from count_and_design.application.project_session import ProjectSession
from count_and_design.application.data_fill import DataFillService, DataFillWorkflow
from count_and_design.application.version_manager import VersionManager
from count_and_design.models import DataFillTarget, Inv, Project
from conftest import tr_fallback

pytestmark = pytest.mark.unit


@pytest.mark.integration
def test_project_session_owns_file_and_version_state(tmp_path: Path) -> None:
    """工程会话必须同时拥有工程内容、当前文件与版本历史，并在另存与重新打开之间完整保持三者。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/project_session.py`` 中 ``ProjectSession``
    的对外边界：会话是"当前工程 + 当前文件路径 + 版本历史"的唯一持有者。用户新增一台
    INV 时，这一步变更要立刻进入版本历史（历史不再停留在初始状态）；另存为之后，会话记住
    写入的文件路径；写出的文件里带有可恢复的版本历史；重新打开该文件时，工程内容与版本
    历史一并还原。依赖方是主窗口的打开/保存/另存控制器、崩溃恢复载荷的生成，以及所有通过
    公开入口读写工程的界面页面。

    **2. 必要性（出错时的后果）**
    版本历史若没有被写进文件、或重新打开时没有被还原，用户关闭再打开工程后会看到一条空
    的历史，之前的每一步修改都无法回退——而界面不会报错，用户只能重做；当前文件路径若没有
    随另存更新，之后的"保存"会失败或写回旧文件，覆盖用户并不想覆盖的那一份；新增 INV 若不
    进入历史，界面显示已经添加，Ctrl+Z 却撤不掉这一步，用户对"能撤销多少"的判断失效。

    **3. 回归背景**
    非回归用例：本用例与 ``project_session.py`` 由 ``87a9dcb optimize: flamework``
    （2026-07-24）随功能一并引入，此后没有针对该行为的缺陷修复提交。``ed71ccb fix:
    修复拖动排序与历史记录回退的兼容性问题``（2026-08-24）重写了打开工程的分支（改为依据
    文件完整性状态决定重建还是沿用历史、并锁定旧格式历史），但它没有改动本用例，对刚另存
    出的文件整体行为保持一致，因此文件未加 regression 标记。

    **4. 何时更新或删除**
    - 更新：会话公开接口改名、版本历史改为异步/惰性加载，或另存不再写入历史时，同步改写
      观察点；若打开工程新增完整性提示分支，可在本用例补充"提示出现但数据仍可用"的断言。
    - 删除：仅当工程不再由单一会话持有（例如改为每个页面各自打开文件）时。删除前应把
      "另存出的文件必须能还原工程与历史"迁移到新的持久化入口用例。
    """

    session = ProjectSession(tr_fallback)
    session.add_inv("INV1")
    target = tmp_path / "project.json"

    session.save_project_as(str(target))

    assert session.current_file == target
    assert session.project.invs[0].name == "INV1"
    payload = session.build_recovery_payload()
    assert payload["invs"][0]["name"] == "INV1"
    assert "version_tree" in payload

    restored = ProjectSession(tr_fallback)
    restored.open_project(str(target))
    assert restored.project.invs[0].name == "INV1"
    assert restored.version_manager.current_id != "_root"


@pytest.mark.unit
def test_export_workflow_coordinates_voltage_report() -> None:
    """压降导出必须先用同一份工程与生成结果算出报告，再把报告交给导出并返回产物路径。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/export_workflow.py`` 中
    ``ExportWorkflow.export_voltage_drop`` 的编排约定：先向压降服务要一份基于"当前工程 +
    本次生成结果"的报告，再把这份报告连同工程、用户选择的输出目录一起交给
    ``src/count_and_design/application/voltage_drop/export.py`` 落盘，并把落盘返回的路径
    原样返回；调用方未提供进度回调时，要向导出层传递"无回调"，保持其默认行为。依赖方是
    主窗口导出控制器：用户点一次"导出压降"，期待得到一份与当前图纸一致的 Excel。

    **2. 必要性（出错时的后果）**
    压降报告是用户交给现场校核线径的依据。如果这里把工程与生成结果的来源或顺序弄错，导出的
    Excel 会带着看似正常、实则算错电压降的数据，现场可能据此选出不合格的线径；如果这一层
    自行缓存或复用了上一次的报告，用户改了图纸再导出会拿到旧结果而不自知；如果输出目录没有
    传下去，文件会悄悄落在程序的工作目录，用户在选定的文件夹里找不到导出结果，还以为导出
    失败。

    **3. 回归背景**
    非回归用例：本用例与 ``export_workflow.py`` 由 ``87a9dcb optimize: flamework``
    （2026-07-24）随功能一并引入；该文件此后只有框架合并与导入路径调整，没有针对压降导出
    编排的缺陷修复提交，文件也未加 regression 标记。

    **4. 与其他测试的关系**
    ``tests/test_voltage_drop.py``（如 ``test_export_contains_auditable_voltage_drop_sheets``）
    走真实压降服务与真实 Excel，覆盖报告内容与工作表契约这一下游；本用例用替身服务只钉这一层
    的调用顺序、参数身份与返回值透传。``tests/test_main_window_controllers.py`` 的
    ``test_product_export_controller_runs_all_export_stages`` 只断言界面调用了压降导出。
    以"报告先算后导、且导出的是本次结果"为观察点保护该编排的只有本用例。

    **5. 何时更新或删除**
    - 更新：压降计算的入参顺序、导出函数的签名或输出目录语义变化时，同步修改记录到的参数
      断言；若压降导出改由其他服务直接承担，应把"先算当次报告再落盘"迁移到新服务的用例。
    - 删除：仅当界面不再经过该工作流导出压降时。删除前需确认仍有用例保护"导出的是本次生成
      的报告，而不是陈旧结果"。
    """

    project = Project()
    result = object()
    report = object()
    voltage_drop = Mock()
    voltage_drop.calculate.return_value = report
    workflow = ExportWorkflow(Mock(), voltage_drop)
    recorded: list[tuple[object, object, str, object]] = []

    def _recording_export(
        report_arg,
        project_arg,
        directory,
        progress_callback=None,
    ):
        recorded.append((report_arg, project_arg, directory, progress_callback))
        return "report.xlsx"

    with patch.object(
        export_workflow,
        "export_voltage_drop_to_xlsx",
        side_effect=_recording_export,
    ):
        path = workflow.export_voltage_drop(result, project, "output")

    assert path == "report.xlsx"
    voltage_drop.calculate.assert_called_once_with(project, result)
    assert len(recorded) == 1
    assert recorded[0][0] is report
    assert recorded[0][1] is project
    assert recorded[0][2] == "output"
    assert recorded[0][3] is None


@pytest.mark.unit
def test_data_fill_workflow_applies_one_versioned_change() -> None:
    """应用凑数据结果必须写入目标配置、归一汇总数据，并且只产生一个可撤销的版本。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/data_fill/workflow.py`` 中
    ``DataFillWorkflow.apply`` 的落库语义：把求解结果里的目标配置以独立副本写回工程
    （不与结果对象共享同一实例），保证工程里至多只有一份凑数据产生的汇总 INV，并把这次
    应用记为版本历史中的一步。依赖方是凑数据对话框的"应用"按钮及其视图模型：用户调好
    目标、应用、再按一次撤销，就应回到应用之前的状态。

    **2. 必要性（出错时的后果）**
    若写回的是同一个目标对象而不是副本，对话框或结果对象之后被复用时，工程里的配置会在
    没有版本记录的情况下被悄悄改动，用户看到目标值变了却撤不回来；若汇总数据没有被归一，
    反复应用会让节点与串数在统计和导出材料里不断累加，物料清单整体虚高；若一次应用没有
    产生版本（或产生多个），用户按一次撤销要么没有反应、要么停在中间状态，无法回到应用前，
    也就无法放心地试算不同目标。

    **3. 回归背景**
    非回归用例：应用语义随凑数据功能引入（``5d22f90 添加凑数据的功能``，2026-07-17；
    ``baa7421 完善凑数据功能``，2026-07-20），用该功能写入历史的版本描述作为关键字回查，
    可追溯到 ``5d22f90``；当前模块与本用例由 ``87a9dcb optimize: flamework``（2026-07-24）
    随独立工作流一并引入，``50cb3ef refactor: optimize framework``（2026-08-04）只调整了
    模块路径。未查到针对本行为的缺陷修复提交，文件未加 regression 标记。

    **4. 与其他测试的关系**
    ``tests/test_data_fill.py`` 的
    ``DataFillViewModelTests.test_apply_replaces_fake_persists_targets_and_records_one_version``
    走真实服务与视图模型，端到端核对替换、持久化与版本父子关系；
    ``test_zero_addition_removes_old_fake`` 覆盖"本次不需要新增"时旧汇总数据仍被清除。
    本用例用替身服务，把观察点收紧到"写入的是副本、只提交一次版本、版本快照的唯一差异就是
    目标配置"这一层协调契约，三者互补而非重复。

    **5. 何时更新或删除**
    - 更新：应用流程改为批量提交、目标配置改为增量更新，或汇总数据的识别规则变化时，同步
      改写快照差异与版本断言。
    - 删除：仅当凑数据结果不再写回工程（例如只导出为文件）时。删除前应把"一次应用对应一个
      可撤销版本、且不改动目标配置以外的工程内容"迁移到替代流程的用例。
    """

    service = Mock(spec=DataFillService)
    service.build_fake_inv.return_value = Inv(name="INV_fake")
    workflow = DataFillWorkflow(service)
    project = Project(invs=[Inv(name="INV1"), Inv(name="INV_fake")])
    version_manager = Mock(spec=VersionManager)
    target = DataFillTarget(
        target_id="t1",
        label="Target",
        target=5,
        enabled=True,
    )
    result = SimpleNamespace(
        constraints=SimpleNamespace(targets=(target,)),
    )

    workflow.apply(project, version_manager, result)

    assert [inv.name for inv in project.invs] == ["INV1", "INV_fake"]
    assert project.data_fill_targets[0] is not target
    version_manager.commit.assert_called_once()
    pre_snapshot, committed_project, _description = (
        version_manager.commit.call_args.args
    )
    assert committed_project is project
    post_snapshot = project.to_dict()
    changed = sorted(
        key
        for key in set(pre_snapshot) | set(post_snapshot)
        if pre_snapshot.get(key) != post_snapshot.get(key)
    )
    # Exactly one versioned change: the newly populated data-fill targets.
    assert changed == ["data_fill_targets"]
