import json
from pathlib import Path
import tempfile
from threading import Event

from openpyxl import load_workbook
import pytest

from conftest import wire_cu as _cu
from support_factories import project_with_rows as _shared_project_with_rows

from count_and_design.application.product_generation import ProductGenerationService
from count_and_design.application.product_generation.result import ProductGenerationResult
from count_and_design.application.catalog import PVPanelService
from count_and_design.application.voltage_drop import (
    VoltageCalculationCancelled,
    VoltageDropService,
    VoltageDropValidationError,
    format_voltage_drop_issue,
    load_resistance_table,
)
from count_and_design.application.voltage_drop.export import export_voltage_drop_to_xlsx
from count_and_design.application.voltage_drop.resistance import normalize_wire_size
from count_and_design.i18n import TranslationManager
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


def _homerun(name: str, positive_ft: float, negative_ft: float | None = None) -> ProductPreset:
    negative_ft = positive_ft if negative_ft is None else negative_ft
    return ProductPreset(
        name=name,
        product_type="Homerun_Extender",
        branch_count=1,
        branch_lines=[
            IBEXBranchCoordinate(
                1,
                Length(f"{positive_ft}ft"),
                Length(f"{negative_ft}ft"),
            )
        ],
        external_cu_wire=_cu(),
        external_cu_length_to_row_head=Length("0ft"),
        product_total_length=Length("0ft"),
    )


def _project_with_rows(
    presets: list[ProductPreset],
    rackings: list[Rackings],
    rows: list[Row],
    project_type: str = "IBEX",
) -> Project:
    """Positional adapter over the shared factory (presets, rackings, rows)."""

    return _shared_project_with_rows(
        presets, rows, rackings=rackings, project_type=project_type
    )


def _single_row_project(positive_ft: float = 1, **preset_overrides) -> Project:
    """A one-preset project whose row offset is zero, with preset overrides applied."""

    preset = _homerun("A", positive_ft)
    for key, value in preset_overrides.items():
        setattr(preset, key, value)
    return _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )


def _assign(obj, **attrs):
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


def _valid_project() -> Project:
    return _single_row_project()


@pytest.mark.unit
def test_resistance_json_contains_only_supported_intersection() -> None:
    """导线电阻率表只提供真实受支持的「线规 + 材质」组合，且线规写法归一化。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/resistance.py`` 与同目录的
    ``data/resistance.json``：加载后得到的是「线规 + 材质」到每千英尺欧姆值的映射，
    数据文件里的每一条都必须以归一化后的键出现在表里；线规写法要去掉空白、统一
    大写，并把 kcmil 的写法归并到 MCM（例如带空格的千圆密耳写法与紧写形式代表同一
    档）。压降计算的每一段导线都要按线规和材质查这张表来换算压降。

    **2. 必要性（出错时的后果）**
    归一化规则一旦改变，用户在预设里按另一种写法填写的线规就会查不到电阻率，压降
    计算报「缺少电阻率数据」并拦截导出，用户对着一个查不出原因的报错无法继续；更糟
    的是把本不支持的组合臆造成有效值，压降会按不存在的导线参数算出偏小或偏大的结
    果，用户据此选出的线径在现场要么压降超限、要么过度用料。数据文件与内存表必须
    一一对应，否则同一线规查出的欧姆值会静默漂移，全部压降结论都不可信。

    **3. 回归背景**
    非回归用例：本用例随压降功能在 ``11a35ce``（"添加了面板数量统计 添加了压降计算
    修改了统计信息面板 添加了PV Panel面板"，2026-07-16）一并引入，此后没有针对电阻
    率表或线规归一化的缺陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_internal_al_threshold.py``、``tests/test_last_branch_attributes.py``
    以及本文件的其他用例都会经由压降服务消费这张表，但它们断言的是导线材料、线规或
    最终压降数值，没有任何一个检查表的条目与归一化规则。本用例是电阻率表内容与线规
    归一化的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：数据表增删线规档位、改变支持的材质，或新增线规写法（如更松的 AWG 简写）
      时，同步调整从数据文件重算的期望映射与归一化断言；不要把这些断言换成固定的
      条数或冻结具体欧姆值，保持「数据文件即期望」的写法。
    - 删除：仅当电阻率改由外部数据源或在线查询提供、不再随应用内置时。删除前要把
      「同一线规只有一条记录、不认识的组合不得臆造、常见写法归一为同一档」这条约定
      迁移到新数据源对应的用例里。
    """
    from count_and_design.application.voltage_drop import resistance as resistance_module

    table = load_resistance_table()
    data_path = (
        Path(resistance_module.__file__).resolve().parent / "data" / "resistance.json"
    )
    raw = json.loads(data_path.read_text(encoding="utf-8"))

    # Compare against the data file structure instead of freezing a row count:
    # every stored entry must reach the table under its normalized key, and no
    # unsupported combination may be invented.
    assert table == {
        (
            normalize_wire_size(str(entry["wire_size"])),
            str(entry["material"]),
        ): float(entry["ohms_per_kft"])
        for entry in raw["entries"]
    }
    assert ("12AWG", "Al") not in table
    assert ("250MCM", "Cu") not in table
    assert normalize_wire_size("250 kcmil") == "250MCM"


@pytest.mark.unit
def test_product_preset_json_round_trips_pv_panel_without_collection_field() -> None:
    """产品预设只按名称记录所选面板，存档里不得出现第二份面板集合。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 的预设存档格式与
    ``src/count_and_design/models/project.py`` 的反序列化：产品预设只以名称字符串记录所
    选面板，预设的载荷里除该名称字段外不得出现任何并列或嵌套的面板信息；工程读回后，
    预设上的面板名称仍是原值。工程文件是用户交付与备份的载体，格式约定一旦改变，旧文
    件与新版本之间就会出现两种面板来源。

    **2. 必要性（出错时的后果）**
    如果预设里同时存了一份完整的面板对象，工程中就存在两份面板数据（预设内一份、面板
    清单一份）。用户修改面板电气参数时只有一份生效，压降会用过时参数计算，结果与面板
    页显示不一致；删除或改名的面板也会在预设里留下旧副本，界面显示一个已经不存在的型
    号，用户无从判断哪份是真的。

    **3. 回归背景**
    非回归用例：随面板选型字段在 ``11a35ce``（2026-07-16）引入。2026-10 测试整改把该用例
    由 ``test_product_preset_json_uses_only_pv_panel_field`` 改名并加固——原有断言只确认
    名称字段存在，被审查标记为名不副实，现在改为「除该名称字段外不允许出现任何名字含
    面板的键」，并补上往返断言。不针对已报告缺陷，故非回归。

    **4. 与其他测试的关系**
    ``tests/test_product_models.py`` 覆盖产品预设其他字段的往返，``tests/test_services.py``
    覆盖面板清单的维护与清理，均不检查预设载荷是否夹带面板集合。本用例是「预设只按名称
    引用面板、不复制面板对象」这条存档格式的唯一保护。

    **5. 何时更新或删除**
    - 更新：若预设改为引用面板的稳定标识而不是名称，或面板选型拆成多个字段，同步改写这里
      的往返断言与「不允许额外面板键」的检查范围。
    - 删除：仅当面板选型不再存入产品预设时。删除前要把「预设与面板清单不得各存一份」这条
      约定迁移到工程存档格式的用例中。
    """
    project = Project(product_presets=[ProductPreset(name="A", pv_panel="Brand")])

    data = project.to_dict()

    preset_data = data["product_presets"][0]  # type: ignore[index]
    assert preset_data["pv_panel"] == "Brand"  # type: ignore[index]
    # The panel is referenced by name only: no parallel/nested panel field may
    # leak into the preset payload.
    assert not [
        key
        for key in preset_data
        if key != "pv_panel" and "pv_panel" in key
    ]
    assert Project.from_dict(data).product_presets[0].pv_panel == "Brand"


@pytest.mark.integration
def test_named_pv_panels_round_trip_and_sync_from_brand() -> None:
    """在预设里填写的面板品牌要能生成可编辑的面板条目，并随工程保存往返。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/catalog/pv_panels.py`` 的面板同步行为与工程存
    档往返的组合：用户在预设上填写了面板品牌后，该品牌会出现在工程的面板清单里（供用户
    继续录入电气参数），并且这个清单随工程保存、重开后依然存在。它覆盖的是「服务同步 +
    工程序列化」这一整条链路。

    **2. 必要性（出错时的后果）**
    没有同步，面板页就是空的，用户无法为该品牌录入工作电压与电流，压降计算随即报「未找
    到面板」并阻断导出，用户看着自己刚填的品牌却无法推进；同步之后若往返丢失，重新打开
    工程时面板清单又变空，之前录入的电气参数全部作废，压降报告需要从头再做。

    **3. 回归背景**
    非回归用例：随命名面板功能在 ``11a35ce``（2026-07-16）引入，没有针对该同步或往返的
    缺陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_services.py::test_pv_panel_service_creates_reuses_and_cleans_only_unused_panels``
    更完整地钉住服务层的复用、空白名与清理规则，是本用例的上游；``tests/test_viewmodels.py``
    覆盖面板页的交互与清理展示。本用例补的是「同步 + 工程存档」的组合链路，而上游用例本身
    不做序列化往返，两者不可互相替代。

    **5. 何时更新或删除**
    - 更新：预设的选型字段或同步规则（例如忽略空白、按型号而非品牌归并）变化时同步调整这里
      的期望清单。
    - 删除：仅当面板清单不再由预设驱动时。删除前要把「填了品牌必须生成可编辑的面板条目并
      持久化」这条约定迁移到面板页或工程存档用例中。
    """
    preset = _homerun("A", 1)
    preset.pv_panel = "Brand X"
    project = Project(
        product_presets=[preset],
    )
    PVPanelService().sync_from_product_presets(project)
    assert project.pv_panels == [PVPanelInfo(name="Brand X")]
    loaded = Project.from_dict(project.to_dict())
    assert loaded.pv_panels == project.pv_panels


@pytest.mark.integration
def test_voltage_calculation_reports_monotonic_progress() -> None:
    """压降后台计算必须报告单调、总量固定、最终封顶的进度。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 中计算服务的进度回调
    契约：开始时先报零，随后完成量只增不减，总量在整次计算中保持同一个值，最后一次完成量
    等于总量且总量为正。界面上的压降按钮正是靠这些数字驱动进度条与等待状态。

    **2. 必要性（出错时的后果）**
    如果进度回退或总量漂移，进度条会来回跳动、百分比可能超过上限，用户无法判断计算还要多
    久；如果最后一次到不了总量，进度条永远停在半路、按钮不恢复，用户会以为程序卡死而强杀
    进程，或者在计算未结束时重复点击、发起第二次计算并互相覆盖结果。

    **3. 回归背景**
    非回归用例：本用例随 ``29f2c93``（"fix：生成single line；产品结构表性能改进"，
    2026-07-24）与后台计算和进度契约一同引入，属于新契约的锁定而非缺陷修复，因此不叠加
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py::test_voltage_button_runs_background_calculation`` 覆盖界面
    上的后台计算与进度控件收尾，消费的正是这条回调契约；本文件中导出工作簿的用例覆盖导出
    阶段自己的进度。本用例是计算阶段进度单调性与终值封顶的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：进度粒度或阶段划分改变（例如改为按逆变器而不是按行与节点计数）时，同步调整对
      首值、单调性和总量的观察方式，但不要放宽到「只要最后有个数就行」。
    - 删除：仅当界面不再依赖进度回调时。删除前要把「后台计算必须能报告可信的单调进度」这条
      约定迁移到新的进度通道用例中。
    """
    project = _project_with_rows(
        [_homerun("A", 1)],
        [Rackings("R", "A")],
        [
            Row("Row1", [RackingEntry("R", Length("0ft"))]),
            Row("Row2", [RackingEntry("R", Length("0ft"))]),
        ],
    )
    progress: list[tuple[int, int]] = []

    VoltageDropService().calculate(project, progress_callback=lambda done, total: progress.append((done, total)))

    assert progress[0][0] == 0
    assert progress[-1][0] == progress[-1][1]
    assert progress[-1][1] > 0
    assert [done for done, _ in progress] == sorted(done for done, _ in progress)
    assert len({total for _, total in progress}) == 1


@pytest.mark.integration
def test_voltage_calculation_can_be_cancelled_without_partial_report() -> None:
    """取消压降计算时不得把半成品报告当作已完成结果发布。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 的取消契约：一旦外部
    置起取消信号，计算在第一个工作单元之后抛出取消异常，并且最后一次进度仍未达到总量——
    即取消时绝不对外发布一份看似完成的报告。取消是用户改工程、关页面时随时会触发的正常
    路径。

    **2. 必要性（出错时的后果）**
    用户在计算途中修改了工程并取消旧计算，如果半成品被当成完整报告接受，界面会显示只算了
    一部分的压降值，导出则把缺失的行当成有效结果照常产出；旧报告本应因工程变更而失效，误
    接受会让用户按错误的压降选导线，且看不出结果是不完整的。

    **3. 回归背景**
    非回归用例：随 ``29f2c93``（2026-07-24）引入的后台计算与取消契约（与上一条进度用例同
    批），没有针对取消行为的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py::test_manual_voltage_report_is_rebound_and_preserved_after_edits``
    覆盖报告被接受后工程变更使报告失效的界面路径，是本用例的下游；本用例是「取消不得产出
    完整报告」这条服务层约定的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：取消语义改变（例如改为返回带显式标记的部分结果，或要求更早/更晚响应取消）时，
      同步改写这里对异常与最终进度的观察。
    - 删除：仅当压降计算改为不可取消时。删除前要把「取消后不得发布已完成报告」这条约定迁移
      到新的后台任务用例中。
    """
    project = _project_with_rows(
        [_homerun("A", 1)],
        [Rackings("R", "A")],
        [
            Row("Row1", [RackingEntry("R", Length("0ft"))]),
            Row("Row2", [RackingEntry("R", Length("0ft"))]),
        ],
    )
    cancel_event = Event()
    progress: list[tuple[int, int]] = []

    def cancel_after_first_unit(done: int, total: int) -> None:
        progress.append((done, total))
        if done >= 1:
            cancel_event.set()

    with pytest.raises(VoltageCalculationCancelled):
        VoltageDropService().calculate(
            project,
            progress_callback=cancel_after_first_unit,
            cancel_event=cancel_event,
        )

    # A cancelled calculation must never publish a finished report: the last
    # observed progress stays short of the total.
    assert progress
    assert progress[-1][0] < progress[-1][1]


@pytest.mark.integration
def test_voltage_drop_uses_panel_selected_by_product_preset() -> None:
    """每个产品实例必须按它自己预设选中的面板确定电压与电流基准。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 中「按预设选面板」的
    约定：报告里的面板名是该预设选中的面板，系统电压等于该面板的工作电压乘每串组件数，串
    电流等于该面板的工作电流，回路压降按这两个值算出。同一工程里不同预设可以选不同面板，
    每个产品必须各算各的。

    **2. 必要性（出错时的后果）**
    如果错用了默认面板或全局面板，高电流、高电压的面板会被按另一个面板的参数计算，压降与
    百分比会系统性偏小或偏大，用户据此选线会导致现场末端电压不足或过度用料；报告上写出的
    面板名也会与实际选型不符，审查方无法确认计算依据，整份压降报告失去可审计性。

    **3. 回归背景**
    非回归用例：随压降与命名面板功能在 ``11a35ce``（2026-07-16）引入，没有缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_services.py`` 保护面板清单维护，本文件中从预设同步面板的用例保护清单生成；
    ``tests/test_internal_al_threshold.py`` 与 ``tests/test_last_branch_attributes.py`` 覆盖
    导线材料与末端支线线规，都不涉及面板选择。本用例是「按预设选面板决定电压与电流基准」的
    唯一直接保护。

    **5. 何时更新或删除**
    - 更新：面板电气模型改变（例如加入温度修正、并联串数）时，同步调整对系统电压、串电流与
      压降的断言。
    - 删除：仅当压降改用工程级统一基准、不再逐产品选面板时。删除前要把「每个产品按其预设选
      中的面板计算」这条约定迁移到新的基准选择用例中。
    """
    preset = _homerun("A", 1)
    preset.pv_panel = "High Current"
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    project.pv_panels = [PVPanelInfo(50.0, 15.0, 20, "High Current")]
    report = VoltageDropService().calculate(project)
    product = report.products[0]
    # Fixed workload: 15A over a 2ft 12AWG copper loop (1ft each polarity).
    loop_drop = 0.0622779
    assert product.pv_panel_name == "High Current"
    assert product.string_current == 15.0
    assert product.system_voltage == 1000.0
    assert product.voltage_drop == pytest.approx(loop_drop, rel=1e-5)
    assert product.voltage_drop_percent == pytest.approx(loop_drop / 1000.0, rel=1e-5)


@pytest.mark.integration
def test_zero_node_racking_pitch_overrides_inv_and_project() -> None:
    """机架间距按节点、逆变器、工程的顺序就近取值，节点上的值优先。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对机架间距的层级解析：
    节点上的间距覆盖逆变器级，逆变器级覆盖工程级；当节点显式设为零时，由间距推得的行头引
    线长度为零，只剩行偏移参与，支线长度不被上级间距污染。间距是布置长度的乘数，决定了每
    一行引线的实际长度。

    **2. 必要性（出错时的后果）**
    层级顺序反了，用户在节点上特意设置的间距就会被忽略，行头引线凭空变长，压降偏大、导线
    被过度加粗、成本上升；反过来把上级间距当成零，会让布置被误判为紧凑、压降偏小，现场可
    能压降超限。两种错误都会让报告与用户的实际布置不一致，而用户很难从数字上看出原因。

    **3. 回归背景**
    非回归用例：随压降功能在 ``11a35ce``（2026-07-16）引入，没有针对间距层级解析的缺陷修
    复提交。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py`` 与 ``tests/test_count_tab_refactor.py`` 只验证界面不会隐式
    触发压降计算；``tests/test_internal_al_threshold.py`` 与 ``tests/test_last_branch_attributes.py``
    在固定间距下测材料与线规。本用例是间距层级覆盖顺序的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：若间距改为只允许节点级配置、或新增其他层级，同步调整这里设置的三级取值与期望
      长度。
    - 删除：仅当行头引线长度不再由间距决定时。删除前要把「就近层级优先」这条约定迁移到新的
      布置参数用例中。
    """
    preset = _homerun("A", 1)
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    project.racking_pitch = Length("10ft")
    project.invs[0].racking_pitch = Length("5ft")
    project.invs[0].nodes[0].racking_pitch = Length("0ft")
    project.invs[0].nodes[0].special_row = 0
    report = VoltageDropService().calculate(project)
    lengths = [segment.length_ft for segment in report.segments]
    assert lengths == [1.0, 1.0]


@pytest.mark.integration
def test_unresolved_length_is_reported_without_crashing() -> None:
    """无法解析的长度表达式必须不崩溃、可定位，并拦截导出。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对非法长度表达式的处
    理：预设的坐标填成无法解析的写法（如把数字和字母混在一起）时，计算不抛异常，该产品的
    压降留空，报告给出「无效或未解析长度」诊断；诊断带有「逆变器 / 节点 / 行 / 预设」路径，
    指向真正写错的那条支线正坐标并附上原始表达式；导出前的校验会拒绝这份报告，并把字段名
    与表达式写进错误消息。依赖它的是设计表里可能手滑输错长度的每一位用户，以及导出按钮后
    面的校验流程。

    **2. 必要性（出错时的后果）**
    如果遇到非法长度就整体抛异常，工程里其它本来正确的行也一起算不出来，用户只能看到崩溃
    而不知道错在哪个字段；如果静默跳过并按零长度继续，压降会偏小且导出照常产出，错误数据
    流入产品清单与图纸。必须同时做到「不崩、明确指到出错输入、拦截导出」三件事。

    **3. 回归背景**
    用例随压降功能在 ``11a35ce``（2026-07-16）引入；错误定位在 ``08b8ca7``（"提高溯源精度"，
    2026-07-17）被修正——修正前诊断会把责任指到并不存在的第二条支线坐标，修正后才指向真正
    写错的第一条支线正坐标。本用例现在锁定这次溯源修正。

    **4. 与其他测试的关系**
    ``tests/test_voltage_navigation.py`` 的端到端用例消费这份诊断，验证「定位」按钮能跳到对
    应字段并高亮，是本用例的下游；本文件中 ``f9da241`` 引入的其他溯源用例覆盖别的错误码。
    本用例是「长度解析失败不崩且精确定位」的唯一保护。

    **5. 何时更新或删除**
    - 更新：诊断字段命名或导出前校验的错误消息格式变化时同步调整；若支持新的长度语法，在本
      用例中确认非法写法仍被拒绝。
    - 删除：仅当长度改为强类型输入、不再出现无法解析的表达式时。删除前要把「解析失败必须可
      定位且阻断导出」这条约定迁移到新的长度输入校验用例中。
    """
    preset = _homerun("A", 1)
    preset.branch_lines[0].coordinate_positive = Length("1S")
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    report = VoltageDropService().calculate(project)
    assert report.products[0].voltage_drop is None
    assert any(
        issue.code == "invalid_length_expression" and "S" in issue.message
        for issue in report.issues
    )
    issue = next(issue for issue in report.issues if issue.code == "invalid_length_expression")
    assert issue.path == "INV1 / Node1 / Row1 / A"
    assert issue.params["field"] == "ProductPreset[A].branch_lines[0].coordinate_positive"
    assert issue.params["expression"] == "1S"
    assert issue.source.object_kind == "product_preset"
    assert issue.source.object_ref is preset
    assert issue.source.field_keys == ("branch_lines[0].coordinate_positive",)
    with pytest.raises(VoltageDropValidationError) as error:
        report.require_exportable()
    assert "ProductPreset[A].branch_lines[0].coordinate_positive" in str(error.value)
    assert "'1S'" in str(error.value)


@pytest.mark.integration
def test_product_voltage_drop_adds_positive_and_negative_loop_drop() -> None:
    """回路压降是正极送出段与负极返回段压降之和。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 的回路压降约定：直流
    回路中电流经正极导线送出、经负极导线返回，产品压降等于正极压降与负极压降相加；报告分
    别给出正极压降、负极压降和回路总压降。本用例的正负长度刻意不同，确保两极各算一段、再
    相加，而不是共用一个长度。

    **2. 必要性（出错时的后果）**
    只算正极或把负极当零，压降会被低估近一半，用户据此选出偏细的导线，现场末端电压不足；
    反过来若把求和结果再乘二，会造成过度选材与成本浪费。报告里的回路压降还会与产品汇总表
    的平均值、层级汇总互相矛盾，用户无法判断哪个数字可信。

    **3. 回归背景**
    非回归用例：随压降功能在 ``11a35ce``（2026-07-16）引入，没有针对回路压降求和的缺陷修复
    提交。

    **4. 与其他测试的关系**
    本文件中「只加长负极」的用例是它的区分性补充：正极不变、只改负极，能证明只有负极项在
    变化；导出用例则断言电子表格里的回路压降等于两极压降之和。三者共同保护这条公式，本用
    例锁定「两极都非零时相加」这一基础情形。

    **5. 何时更新或删除**
    - 更新：若压降模型改为三相、多回或改用单一整定公式，同步改写这里的期望值来源。
    - 删除：仅当报告不再区分正、负极压降时。删除前要把「回路压降等于正极加负极」这条约定迁
      移到新的压降模型用例中。
    """
    preset = _homerun("A", 1, 3)
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    report = VoltageDropService().calculate(project)
    product = report.products[0]
    # Fixed 10A workload over 12AWG copper: 1ft positive plus a 3ft negative
    # return; the loop drop is their sum.
    positive_drop = 0.0207593
    negative_drop = 0.0622779
    assert product.positive_drop == pytest.approx(positive_drop, rel=1e-5)
    assert product.negative_drop == pytest.approx(negative_drop, rel=1e-5)
    assert product.voltage_drop == pytest.approx(
        positive_drop + negative_drop,
        rel=1e-5,
    )


@pytest.mark.integration
def test_product_voltage_drop_tracks_negative_coordinate_alone() -> None:
    """负回归线单独变长时，只允许负极与回路压降变大。

    **1. 目的 / 保护的约定**
    保护压降服务对「只有负极走线变长」这一情形的响应：把预设的负极坐标从短距离拉长、正极
    保持不变时，正极压降必须原样不变，只有负极压降与回路总压降随之增大。负极坐标描述的是
    回程导线的实际走向长度，用户可以只改其中一极。

    **2. 必要性（出错时的后果）**
    如果负极长度被错误地算进正极、或两极共用同一个长度，当用户为回程画出更长的绕行路径时，
    报告不会反映额外的回程损耗，压降被低估、选出的线径现场不够用；反过来若正极被连带放大，
    用户会被误导去修改本来正确的送电段，越改越乱。

    **3. 回归背景**
    非回归用例：本用例是 2026-10 测试整改新增的区分性用例，所观察的回路计算行为本身随压降
    功能在 ``11a35ce``（2026-07-16）引入，没有对应的缺陷修复提交。

    **4. 与其他测试的关系**
    「两极都非零时相加」的用例锁定回路压降的求和公式；本用例固定正极、只加长负极，锁定正
    负两极的输入互不串扰。导出用例只检查相加关系，无法发现两极串扰，因此本用例不可由它们
    替代。

    **5. 何时更新或删除**
    - 更新：正、负极长度字段的语义变化（例如改为统一走线长度加偏移）时同步改写。
    - 删除：仅当两极不再分开建模时。删除前要把「加长回程不得改变送电段压降」这条约定并入
      新的压降模型用例。
    """

    preset = _homerun("A", 1, 5)
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    product = VoltageDropService().calculate(project).products[0]
    positive_drop = 0.0207593
    negative_drop = 0.1037966
    assert product.positive_drop == pytest.approx(positive_drop, rel=1e-5)
    assert product.negative_drop == pytest.approx(negative_drop, rel=1e-5)
    assert product.voltage_drop == pytest.approx(
        positive_drop + negative_drop,
        rel=1e-5,
    )


@pytest.mark.integration
def test_ibex_last_coordinate_span_is_terminal_branch_not_internal_mainline() -> None:
    """IBEX 最后一段坐标跨度属于末端支线，不并入内部主线。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对 IBEX 分段角色的划
    分：从倒数第二条支线坐标到最后一条坐标的跨度算作末端支线，而不是内部主线；内部主线只
    覆盖彼此相邻的前几段支线，且越靠近末端流经的电流越小；末端支线使用末端支线专用的线规
    设置。报告里的支线压降汇总必须等于所有末端支线段之和。

    **2. 必要性（出错时的后果）**
    如果把最后一段并进内部主线，末端支线的长度、电流和线规都会算错，压降在支线与主线之间
    被错误分摊，铜铝转接位置和线号也会算错；图纸上的线号与长度会和压降报告对不上，用户的
    支线压降汇总也会漏掉这一段，据此判断是否合格会得出错误结论。

    **3. 回归背景**
    非回归用例：随压降功能在 ``11a35ce``（2026-07-16）引入，没有针对 IBEX 分段角色划分的缺
    陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_internal_al_threshold.py`` 覆盖内部主线的铜铝阈值与材料选择，
    ``tests/test_last_branch_attributes.py`` 覆盖末端支线线规字段的回退；本用例锁定「最后一段
    坐标跨度的角色归属」与逐段电流递减，是这条分工的唯一保护。

    **5. 何时更新或删除**
    - 更新：IBEX 支线数量或坐标语义变化（例如末端支线不再由最后两个坐标定义）时同步改写期望
      的段角色与长度。
    - 删除：仅当末端支线不再是独立线段时。删除前要把「最后一段跨度属末端支线、内部主线只到
      倒数第二条」这条约定迁移到新的 IBEX 分段用例中。
    """
    preset = ProductPreset(
        name="A",
        branch_count=3,
        branch_lines=[
            IBEXBranchCoordinate(1, Length("0ft"), Length("0ft")),
            IBEXBranchCoordinate(2, Length("10ft"), Length("10ft")),
            IBEXBranchCoordinate(3, Length("30ft"), Length("30ft")),
        ],
        branch_cu_wire=_cu("12AWG"),
        external_cu_wire=_cu("12AWG"),
        internal_cu_wire=_cu("10AWG"),
        branch_length_positive=Length("0ft"),
        branch_length_negative=Length("0ft"),
        external_cu_length_to_row_head=Length("0ft"),
    )
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    report = VoltageDropService().calculate(project)
    positive = [s for s in report.segments if s.polarity == "POS"]
    internal = [s for s in positive if s.role.startswith("Internal Mainline")]
    terminal = [s for s in positive if s.role == "Terminal Branch"]
    assert [(s.length_ft, s.current_a, s.wire_size) for s in internal] == [(10.0, 20.0, "10AWG")]
    assert [(s.length_ft, s.current_a, s.wire_size) for s in terminal] == [(20.0, 10.0, "12AWG")]
    all_terminal = [s for s in report.segments if s.role == "Terminal Branch"]
    assert report.products[0].branch_drop == pytest.approx(
        sum(s.voltage_drop or 0.0 for s in all_terminal)
    )


@pytest.mark.integration
def test_node_averages_all_product_instances_not_row_averages() -> None:
    """节点压降按产品实例平均，而不是先按行平均再对行平均。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 的层级汇总口径：节点压
    降是该节点内所有产品实例（每个实例一个数值）的平均，而不是先对每一行取平均、再对这些行
    取平均。每行装多少个产品实例由该行的支架配置决定，因此实例数不同的行必须按实例数获得
    相应权重。

    **2. 必要性（出错时的后果）**
    按行平均会让实例多的行权重过低，节点汇总偏离真实平均压降；用户查看节点级数值判断是否
    需要加粗主线时会得出错误结论，而且这个数字会与导出表格里逐实例算出的平均值对不上，用户
    无法判断该信哪一个，压降报告的整体可信度受损。

    **3. 回归背景**
    非回归用例：随压降功能在 ``11a35ce``（2026-07-16）引入，没有针对层级汇总口径的缺陷修复
    提交。

    **4. 与其他测试的关系**
    本文件中「按实例数加权」的用例是它的强化版：两行实例数相差六倍，能让「按实例加权」与
    「按行平均」产生可区分的数值；本用例用较温和的两行数据锁定基础口径。``tests/test_viewmodels.py``
    只消费报告，不校验汇总公式。

    **5. 何时更新或删除**
    - 更新：层级汇总口径改变（例如改为按装机容量加权）时同步重算期望值。
    - 删除：仅当报告不再给出节点级平均值时。删除前要把「节点按实例加权平均」这条约定迁移到
      新的汇总用例中。
    """
    preset_a = _homerun("A", 1)
    preset_b = _homerun("B", 3)
    project = _project_with_rows(
        [preset_a, preset_b],
        [Rackings("RA", "A"), Rackings("RB", "BBB")],
        [
            Row("Row1", [RackingEntry("RA", Length("0ft"))]),
            Row("Row2", [RackingEntry("RB", Length("0ft"))]),
        ],
    )
    report = VoltageDropService().calculate(project)
    node = project.invs[0].nodes[0]
    row1, row2 = node.rows
    # Row1 holds one 2*0.0207593V instance; row2 three 6*0.0207593V instances.
    assert report.for_object(row1).voltage_drop == pytest.approx(
        0.0415186, rel=1e-5
    )
    assert report.for_object(row2).voltage_drop == pytest.approx(
        0.1245559, rel=1e-5
    )
    assert report.for_object(node).voltage_drop == pytest.approx(
        0.1037965, rel=1e-5
    )


@pytest.mark.integration
def test_node_average_weights_rows_by_their_instance_counts() -> None:
    """实例数悬殊的两行必须按实例等权加权，而不是按行平均。

    一个 2×unit 的实例与六个 6×unit 的实例并列时，按行平均会得到 4×unit，
    节点必须按每个产品实例等权加权，得到 (2 + 6×6) / 7 × unit。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 节点级汇总的加权口径：
    节点平均值以每个产品实例为等权单位，行内实例越多的行对节点值的贡献越大；同时每行自身
    的平均值仍只在本行实例内平均。

    **2. 必要性（出错时的后果）**
    如果实现退回按行平均，两行实例数悬殊时节点值会明显偏离真实平均（本用例中两种算法的结
    果相差约三分之一），用户按节点值决定的主线选型会偏松或偏紧；这个数字还会与产品汇总表
    里按实例算出的平均值互相矛盾，审查方无法判断哪一个是设计依据。

    **3. 回归背景**
    非回归用例：本用例是 2026-10 测试整改新增的区分性用例，所观察的汇总行为随压降功能在
    ``11a35ce``（2026-07-16）引入，没有对应的缺陷修复提交。

    **4. 与其他测试的关系**
    「节点按实例平均」的用例用实例数 1 比 3 的数据锁定同一口径；本用例用 1 比 6 让两种算法
    产生明确不同的数值，是更强的判据。二者互补，但都不可单独证明节点汇总之外的行级口径。

    **5. 何时更新或删除**
    - 更新：汇总权重规则变化（例如改为按容量、按串数加权）时同步重算期望值并保留这组悬殊数据。
    - 删除：仅当节点不再给出平均值时。删除前要把「节点按实例等权平均」这条约定并入同级汇总
      用例。
    """

    preset_a = _homerun("A", 1)
    preset_b = _homerun("B", 3)
    project = _project_with_rows(
        [preset_a, preset_b],
        [Rackings("RA", "A"), Rackings("RB", "BBBBBB")],
        [
            Row("Row1", [RackingEntry("RA", Length("0ft"))]),
            Row("Row2", [RackingEntry("RB", Length("0ft"))]),
        ],
    )
    report = VoltageDropService().calculate(project)
    node = project.invs[0].nodes[0]
    assert report.for_object(node.rows[0]).voltage_drop == pytest.approx(
        0.0415186, rel=1e-5
    )
    assert report.for_object(node.rows[1]).voltage_drop == pytest.approx(
        0.1245559, rel=1e-5
    )
    assert report.for_object(node).voltage_drop == pytest.approx(
        0.1126934, rel=1e-5
    )


@pytest.mark.integration
def test_placeholder_and_external_prefix_lengths_feed_homerun_voltage_drop() -> None:
    """占位产品的长度要累加到后继产品，homerun 前缀由行头铜线与沟长构成。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对占位产品与 homerun
    前缀长度的处理：同一支架组合里排在前面的占位产品，其产品总长度要累加进后续产品的加长
    段，而不是被当作无关类型跳过；homerun 的行偏移、行头铜线长度与延伸沟长一起构成引线前
    缀段，与主线分开呈现。占位产品常用于在支架组合里预留走线空间。

    **2. 必要性（出错时的后果）**
    占位段长度被忽略时，homerun 的主线长度少算了累加值，压降偏小、估算用料偏短，现场安装
    时才发现导线不够长、需要补料；前缀漏算沟长或行头长度同样会低估压降与用料。这类错误不会
    报错，只能在实物对不上时暴露，返工代价高。

    **3. 回归背景**
    本用例是回归用例（虽未叠加 ``regression`` 标记）：随缺陷修复 ``a6a7d9f``（"fix: 修复
    homerun extender的长度计算错误"，2026-08-25）引入。该提交修复了两处长度错误——占位产品
    类型此前完全未参与产品总长度的累加；延伸沟长此前只在存在行头引线时被计入、且未参与
    homerun 的前缀与主线拆分。用例期望的「前缀 5ft、主线 17ft（其中 10ft 坐标加 7ft 占位
    累加）」正是修复后的正确结果，锁定这两点。

    **4. 与其他测试的关系**
    本文件中「homerun 前缀保持铜线」的用例与它同批引入，覆盖修复后的材料与长度拆分；
    ``tests/test_product_generation.py`` 覆盖产品生成侧的同名长度语义，是上游的平行保护。本用
    例是压降侧「占位累加 + 前缀构成」的唯一保护。

    **5. 何时更新或删除**
    - 更新：占位产品的语义或 homerun 前缀的构成改变时同步改写期望长度。
    - 删除：仅当占位产品不再参与压降的长度链条时。删除前要把「占位段长度必须累加到后继产品」
      这条约定迁移到产品生成或布置用例中。
    """
    placeholder = ProductPreset(
        name="A", branch_count=0, product_total_length=Length("7ft")
    )
    homerun = _homerun("B", 10)
    homerun.external_cu_length_to_row_head = Length("3ft")
    homerun.external_extension_trench_length = Length("2ft")
    project = _project_with_rows(
        [placeholder, homerun],
        [Rackings("R", "AB")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )

    report = VoltageDropService().calculate(project)

    assert [product.preset_name for product in report.products] == ["B"]
    product = report.products[0]
    for polarity in ("POS", "NEG"):
        segments = [
            segment
            for segment in report.segments
            if segment.instance_id == product.instance_id
            and segment.polarity == polarity
        ]
        assert [(segment.role, segment.length_ft) for segment in segments] == [
            ("Homerun Whip", 5.0),
            ("Homerun Mainline", 17.0),
        ]


@pytest.mark.integration
def test_homerun_voltage_drop_keeps_external_prefix_copper() -> None:
    """homerun 的引线前缀始终走铜线，不参与外部铝线转接判定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 中 homerun 外部铜铝转
    接的适用范围：外部主线是否转铝，由主线长度（支线坐标加加长段）与预设的铝线阈值比较决
    定；而行偏移、行头铜线长度与延伸沟长组成的引线前缀段始终使用预设的铜线，不因总长度超
    过阈值而转铝。本用例特意让前缀合计超过阈值，前缀仍必须全部是铜。

    **2. 必要性（出错时的后果）**
    如果把前缀也算进转铝判定，本应保留铜线的引线段会被改用铝线，图纸与清单上的线材、线号和
    接头型号全部出错；铝线与铜线的压降特性和截面不同，现场可能按错误材料施工，属于安全与合
    规风险，也会造成已备料作废。

    **3. 回归背景**
    回归用例（未叠加 ``regression`` 标记）：随缺陷修复 ``a6a7d9f``（"fix: 修复homerun
    extender的长度计算错误"，2026-08-25）引入。该提交重写了 homerun 的前缀与主线拆分，把延
    伸沟长统一并入引线前缀。2026-10 测试整改把原先「长度非负」的弱断言加固为前缀长度恰为
    101ft 且材质全为铜，使其真正能发现前缀构成被改动。

    **4. 与其他测试的关系**
    本文件中「占位累加」的用例与它同批引入，锁定长度数值；``tests/test_internal_al_threshold.py``
    覆盖内部与外部主线的铝阈值分流，但使用 IBEX 预设，不含 homerun 前缀。本用例是「homerun
    前缀不参与外部转铝判定」的唯一保护。

    **5. 何时更新或删除**
    - 更新：外部线材选择规则改变（例如前缀也允许转铝、新增第二段转接）时同步改写。
    - 删除：仅当 homerun 不再拆分前缀与主线时。删除前要把「引线前缀保持铜线」这条约定并入外
      部主线的材料用例。
    """
    homerun = _homerun("A", 0)
    homerun.external_cu_wire = _cu("8AWG")
    homerun.external_al_wire = Wire("6AWG", "Al")
    homerun.external_al_threshold = Length("100ft")
    homerun.external_cu_length_to_row_head = Length("17ft")
    homerun.external_extension_trench_length = Length("14ft")
    project = _project_with_rows(
        [homerun],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("70ft"))])],
    )

    report = VoltageDropService().calculate(project)

    mainline = [
        segment
        for segment in report.segments
        if segment.role.startswith("Homerun")
    ]
    assert mainline
    assert all(segment.material == "Cu" for segment in mainline)
    # 17ft row-head + 14ft trench + 70ft row offset, all copper.
    assert all(segment.length_ft == pytest.approx(101.0) for segment in mainline)


@pytest.mark.integration
def test_lynx_node_adds_source_product_average_and_lynx_average() -> None:
    """LYNX 工程的节点压降等于上游产品平均加 LYNX 总线段压降。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对 LYNX 工程节点值的合
    成：节点值等于该节点内电源产品的平均压降加上 LYNX 总线部分的压降；LYNX 产品自身按正、
    负两极各算一份并相加，节点汇总再叠加上游平均值。LYNX 段是节点汇往逆变器的部分，必须作
    为独立一段计入整条回路。

    **2. 必要性（出错时的后果）**
    漏加 LYNX 段会让节点总压降明显偏低，用户以为整段合格，实际末端电压可能超出允许范围；重
    复叠加则会虚增压降，造成不必要的电缆加粗与成本上升。两种错误都会让报告的节点数值与现场
    实测对不上，损害用户对整套压降计算的信任。

    **3. 回归背景**
    非回归用例：随压降功能在 ``11a35ce``（2026-07-16）引入，没有针对 LYNX 节点合成的缺陷修
    复提交。

    **4. 与其他测试的关系**
    本文件其余用例覆盖 IBEX 与 homerun 的逐段压降及其节点按实例平均；``tests/test_internal_al_threshold.py``
    从内部主线的角度覆盖 LYNX 之外的阈值分流。本用例是「节点值 = 上游产品平均 + LYNX 段」这
    条合成规则的唯一保护。

    **5. 何时更新或删除**
    - 更新：LYNX 布局（每 overmold 行数、缓冲长度、节点内走线）语义变化时同步重算期望值。
    - 删除：仅当 LYNX 段不再计入节点汇总时。删除前要把这条合成规则迁移到新的节点汇总用例中。
    """
    source = _homerun("A", 0)
    lynx = ProductPreset(
        name="LA",
        product_type="LYNX",
        cluster_wire=_cu("10AWG"),
        branch_cu_wire=_cu("12AWG"),
        branch_al_wire=Wire("6AWG", "Al"),
        branch_length_cu=Length("0ft"),
        branch_length_al=Length("0ft"),
        buffer_length=Length("0ft"),
        row_per_overmold=1,
    )
    project = _project_with_rows(
        [source, lynx],
        [Rackings("R", "A")],
        [
            Row("Row1", [RackingEntry("R", Length("0ft"))]),
            Row("Row2", [RackingEntry("R", Length("0ft"))]),
        ],
        project_type="LYNX",
    )
    project.racking_pitch = Length("10ft")
    project.lynx_preset = "LA"
    project.invs[0].nodes[0].special_row = 0
    report = VoltageDropService().calculate(project)
    lynx_product = next(product for product in report.products if product.product_type == "LYNX")
    expected = 10 * (1.300078 / 1000) * 30
    assert lynx_product.positive_drop == pytest.approx(expected)
    assert lynx_product.negative_drop == pytest.approx(expected)
    assert lynx_product.voltage_drop == pytest.approx(2 * expected)
    assert report.for_object(project.invs[0].nodes[0]).voltage_drop == pytest.approx(2 * expected)


@pytest.mark.integration
def test_export_contains_auditable_voltage_drop_sheets() -> None:
    """压降导出必须产出结构完整、内容自洽、进度可跟踪的五张工作表。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/export.py`` 的导出行为：工作簿至少包
    含总览、层级、产品实例、产品汇总、线段五张表；各表表头覆盖用户据以复核的列（层级表的层
    级/名称/路径/压降/状态，实例表的实例号、预设、正负极编号、回路压降、面板、状态，汇总表的
    类型/预设/数量/串数，线段表的实例号/角色/线规/材料/长度）；实例表中回路压降等于正负极压
    降之和；导出进度单调递增并在五张表写完后到达 5/5。这是用户交给现场与审查方的正式产物。

    **2. 必要性（出错时的后果）**
    表头或列缺失会让复核者无法逐项核对——没有正负极编号就无法对图，没有材料列就无法确认铜
    铝；回路压降与两极之和不符说明报表内部不自洽，审查结论不可信；进度不推进会让界面看起来
    卡死，用户可能在文件尚未写完时就去打开目录。导出的工作簿一旦带着这些问题下发，返工和对
    外解释的成本都很高。

    **3. 回归背景**
    用例主体随压降功能在 ``11a35ce``（2026-07-16）引入；逐表进度断言由 ``1e4d227``（"工作表
    导出进度修复"，2026-07-20）加入，该提交为导出补上了每写完一张表就报一次进度的回调。2026-10
    测试整改把进度断言从固定序列改为「单调且终值为 5/5」，并把表头断言从精确相等改为「必须覆
    盖必要列」，避免列顺序调整造成误报。

    **4. 与其他测试的关系**
    ``tests/test_application_workflows.py`` 的导出工作流用例只验证请求被转交给压降服务与导出
    函数（替身层面）；``tests/test_main_window_controllers.py`` 覆盖导出失败时的界面提示。本用
    例是导出产物结构与内容语义的唯一保护。

    **5. 何时更新或删除**
    - 更新：报表新增或调整对用户可见的表与列时，同步在必需表和必需列集合中增补。
    - 删除：仅当压降报告不再导出为工作簿时。删除前要把「导出物必须自洽且含可审计列」这条约定
      迁移到新的导出格式用例中。
    """
    preset = _homerun("A", 2)
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    generation_result = ProductGenerationService().build_products(project)
    report = VoltageDropService().calculate(project, generation_result)
    with tempfile.TemporaryDirectory() as directory:
        progress: list[tuple[int, int]] = []
        path = export_voltage_drop_to_xlsx(
            report,
            project,
            directory,
            progress_callback=lambda current, total: progress.append((current, total)),
        )
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            required_sheets = {
                "Overview",
                "Hierarchy",
                "Product Instances",
                "Product Summary",
                "Line Segments",
            }
            assert required_sheets <= set(workbook.sheetnames)

            # Each report sheet must expose its auditable column contract, so the
            # check is about the report's semantics rather than exact ordering.
            required_columns = {
                "Hierarchy": {"Level", "Name", "Path", "Voltage Drop (V)", "Status"},
                "Product Instances": {
                    "Instance ID",
                    "Preset",
                    "Positive Code",
                    "Negative Code",
                    "Loop Drop (V)",
                    "PV Panel",
                    "Status",
                },
                "Product Summary": {"Type", "Preset", "Quantity", "Total Strings"},
                "Line Segments": {
                    "Instance ID",
                    "Role",
                    "Wire Size",
                    "Material",
                    "Length (ft)",
                },
            }
            for sheet_name, columns in required_columns.items():
                header = next(
                    workbook[sheet_name].iter_rows(
                        min_row=1, max_row=1, values_only=True
                    )
                )
                assert columns <= set(header), sheet_name

            instance_rows = list(
                workbook["Product Instances"].iter_rows(min_row=1, values_only=True)
            )
            row = dict(zip(instance_rows[0], instance_rows[1]))
            assert row["Type"] == "Homerun_Extender"
            assert row["Preset"] == "A"
            assert row["PV Panel"] == "Test Panel"
            assert row["Status"] == "Valid"
            assert row["Positive Code"] and row["Negative Code"]
            assert isinstance(row["Loop Drop (V)"], float)
            # The loop drop is the sum of the two polarity drops.
            assert row["Loop Drop (V)"] == pytest.approx(
                row["Positive Drop (V)"] + row["Negative Drop (V)"]
            )
        finally:
            workbook.close()

        # Progress is monotonic and reaches the five-sheet total.
        assert progress
        assert [done for done, _ in progress] == sorted(done for done, _ in progress)
        assert {total for _, total in progress} == {5}
        assert progress[-1] == (5, 5)


@pytest.mark.integration
def test_missing_resistance_blocks_voltage_drop_export() -> None:
    """缺少导线电阻率数据时必须报错、可定位并拦截导出。

    **1. 目的 / 保护的约定**
    保护「缺少电阻率数据」这条错误的完整链路：预设启用了铝线但电阻率表中没有该线规与材质的
    组合时，报告给出对应诊断，诊断指向该预设的外部铝线字段、并带上线规与材质参数；诊断按当
    前界面语言渲染成用户可读的中文；导出前的校验拒绝这份报告，不允许把不可靠的结果导出。

    **2. 必要性（出错时的后果）**
    若缺数据时静默继续，压降会被当成零或退回缺省值，用户看到一份「合格」的报表，实际用的是
    并不存在的导线参数；若导出不被拦截，这个错误结论会随正式产物下发给现场和审查方，可能导
    致按错误参数施工。诊断若不指明是哪个字段，用户面对一张预设表单无从下手，只能逐项试。

    **3. 回归背景**
    用例随压降功能在 ``11a35ce``（2026-07-16）引入；``f9da241``（"添加压降错误信息溯源"，
    2026-07-17）为它补上了诊断指向预设字段与多语言渲染的断言。此后该行为没有缺陷修复提交，
    故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    本文件中电阻率表的用例保护表内容与线规归一化，是本用例的上游数据前提；
    ``tests/test_internal_al_threshold.py`` 覆盖铝线阈值的触发，但都选用表里支持的线规。本用例
    是「缺电阻率必须报错并阻断导出」的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增线规或材质、改变错误码或文案键时同步调整这里的诊断字段与翻译期望。
    - 删除：仅当压降不再查表、改用内置公式时。删除前要把「未知组合必须阻断导出且可定位」这条
      约定迁移到新的导线参数校验用例中。
    """
    preset = _homerun("A", 2)
    preset.external_al_wire = Wire("12AWG", "Al")
    preset.external_al_threshold = Length("0ft")
    preset.branch_second_cual_suffix = Length("0ft")
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    report = VoltageDropService().calculate(project)
    assert any(issue.code == "missing_resistance" for issue in report.issues)
    issue = next(issue for issue in report.issues if issue.code == "missing_resistance")
    assert issue.source.object_ref is preset
    assert issue.source.primary_field == "external_al_wire"
    # The diagnostic parameters are the independent signal; assert them
    # directly instead of re-formatting the same template with them.
    assert issue.params == {"size": "12AWG", "material": "Al"}
    translations = TranslationManager.instance()
    previous_locale = translations.locale
    try:
        translations.locale = "zh_CN"
        assert format_voltage_drop_issue(issue) == "缺少 12AWG Al 导线的电阻率数据。"
    finally:
        translations.locale = previous_locale
    with pytest.raises(VoltageDropValidationError):
        report.require_exportable()


def _branch_count_mismatch(project: Project) -> None:
    preset = project.product_presets[0]
    _assign(preset, product_type="IBEX", branch_count=3)
    preset.branch_lines.append(IBEXBranchCoordinate(2, Length("2ft"), Length("2ft")))


@pytest.mark.parametrize(
    ("mutate", "code", "check"),
    [
        pytest.param(
            lambda p: _assign(p, project_type=""),
            "invalid_project_type",
            lambda p, i: (i.source.object_kind, i.source.primary_field)
            == ("project", "project_type"),
            id="blank-project-type",
        ),
        pytest.param(
            lambda p: _assign(
                p.invs[0].nodes[0].rows[0].racking_entries[0], rackings="Missing"
            ),
            "missing_rackings",
            lambda p, i: i.source.object_ref is p.invs[0].nodes[0].rows[0]
            and i.source.primary_field == "racking_entries[0].rackings",
            id="missing-rackings",
        ),
        pytest.param(
            lambda p: _assign(p, racking_pitch=None),
            "missing_racking_pitch",
            lambda p, i: (i.source.object_kind, i.source.primary_field)
            == ("node", "racking_pitch"),
            id="missing-racking-pitch",
        ),
        pytest.param(
            lambda p: _assign(p.product_presets[0], branch_lines=[]),
            "missing_branch_coordinate",
            lambda p, i: (i.source.object_kind, i.source.primary_field)
            == ("product_preset", "branch_lines"),
            id="missing-branch-coordinate",
        ),
        pytest.param(
            lambda p: _assign(p.product_presets[0], product_type="IBEX", branch_count=2),
            "invalid_ibex_branches",
            lambda p, i: i.source.field_keys == ("branch_count", "branch_lines"),
            id="invalid-ibex-branches",
        ),
        pytest.param(
            _branch_count_mismatch,
            "branch_count_mismatch",
            lambda p, i: i.source.primary_field == "branch_count",
            id="branch-count-mismatch",
        ),
        pytest.param(
            lambda p: _assign(p.product_presets[0], pv_panel=""),
            "missing_pv_panel",
            lambda p, i: i.source.primary_field == "pv_panel",
            id="missing-pv-panel",
        ),
        pytest.param(
            lambda p: _assign(p, project_type="LYNX", lynx_preset="Missing"),
            "missing_lynx_preset",
            lambda p, i: i.source.primary_field == "lynx_preset",
            id="missing-lynx-preset",
        ),
    ],
)
@pytest.mark.integration
def test_structural_and_preset_issues_have_actionable_sources(
    mutate, code: str, check
) -> None:
    """八类结构性错误都必须产生诊断并指向用户可直接修改的对象。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 与
    ``src/count_and_design/application/voltage_drop/models.py`` 对结构性错误的语义定位。八种
    情形——工程类型为空、行引用了不存在的支架、整个层级都没有机架间距、预设没有任何支线坐
    标、支线数不足、支线数量与坐标数不符、预设未选面板、LYNX 工程未指定有效预设——每一种都要
    产生对应错误码，并把责任落到用户能直接修改的那个对象与字段上（工程级配置、行上的支架选
    择、就近提供间距的层级、预设的支线配置、分支数量、面板选型、LYNX 预设选择）。

    **2. 必要性（出错时的后果）**
    压降报告会把问题集中成一张清单供用户逐条修复，界面据此提供「定位」跳转到对应字段。若某
    个错误码不产生，用户拿到的报告少一条问题，导出被拦却不知道原因；若定位落错对象，点击定
    位会跳到无关页面或无法高亮，用户只能逐页翻找，排查成本急剧上升。

    **3. 回归背景**
    本用例由 ``f9da241``（"添加压降错误信息溯源"，2026-07-17）引入，随错误溯源功能一起落地；
    2026-10 测试整改把它从单条示例改为八条参数化覆盖，并把原先混在其中的空工程断言拆成独立
    用例。该功能是新增能力，不针对已报告缺陷，故非回归。

    **4. 与其他测试的关系**
    本文件中空工程双层诊断、电气输入诊断、长度标识符诊断、LYNX 布局诊断、缺失预设传播、支
    架选择诊断六条用例各覆盖一族错误；``tests/test_voltage_navigation.py`` 端到端消费定位结
    果。本用例是这八类输入错误「有码可依、有位可指」的枢纽保护，不可被其中任一条替代。

    **5. 何时更新或删除**
    - 更新：新增错误码或改变其责任对象与字段时，在参数表里增改对应行，并保留「责任对象是用户
      可修改的最小对象」这一判据。
    - 删除：仅当报告不再携带语义定位、改为纯文本消息时。删除前要把各错误码到责任对象的映射迁
      移到新的诊断结构用例中。
    """
    project = Project.from_dict(_valid_project().to_dict())
    mutate(project)
    issue = next(
        i for i in VoltageDropService().calculate(project).issues if i.code == code
    )
    assert check(project, issue)


@pytest.mark.integration
def test_empty_project_reports_no_products_with_row_then_node_sources() -> None:
    """空工程要同时给出绑定到行与绑定到节点的「没有产品」诊断。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对空工程（有逆变器、
    节点和行，但没有任何可用产品）的诊断层次：既要给出绑定到该空行的「没有产品」诊断，也要
    给出绑定到节点的同码诊断；两条都在，行级在前、节点级在后，节点级以整个节点为审计目标。
    新建工程后尚未配置产品是最常见的状态。

    **2. 必要性（出错时的后果）**
    只给一条时，用户从行列表或从节点树任一入口都可能找不到问题入口；若两条指向同一个对象，
    汇总去重后只剩一处，「定位」只能跳到一个位置，另一层的问题被吞掉。用户面对一个没有压降、
    也没有任何解释的界面，只能猜测是不是软件坏了。

    **3. 回归背景**
    非回归用例：本用例是 2026-10 测试整改从「结构性错误定位」用例中拆出的独立用例——原断言只
    检查责任对象类型是行或节点，无法区分两条诊断是否都在。所观察的行为本身随错误溯源在
    ``f9da241``（2026-07-17）引入，没有缺陷修复提交。

    **4. 与其他测试的关系**
    本用例专覆盖「空工程 + 行与节点两级诊断」；「结构性错误定位」用例覆盖其他输入错误的责任对
    象。前者比后者更严格地钉住诊断数量与顺序，因此不可互相替代。

    **5. 何时更新或删除**
    - 更新：空工程的诊断层次或顺序改变（例如合并为一条、或改为只报工程级）时同步改写。
    - 删除：仅当报告不再给「没有产品」诊断时。删除前要把「行级与节点级双层定位」这条约定并入
      新的诊断用例。
    """
    empty = Project(
        name="Empty",
        project_type="IBEX",
        invs=[Inv("INV1", nodes=[Node("Node1", rows=[Row("Row1")])])],
    )
    row = empty.invs[0].nodes[0].rows[0]
    issues = VoltageDropService().calculate(empty).issues
    no_products = [issue for issue in issues if issue.code == "no_products"]
    assert len(no_products) == 2

    # The first diagnostic is bound to the empty Row itself.
    row_issue = no_products[0]
    assert row_issue.source.object_kind == "row"
    assert row_issue.source.object_ref is row
    assert row_issue.source.primary_field == "racking_entries"

    # A second, node-level diagnostic keeps the Node as its audit target.
    node_issue = no_products[1]
    assert node_issue.source.object_kind == "node"
    assert node_issue.source.object_ref is empty.invs[0].nodes[0]
    assert node_issue.source.primary_field == "__object__"


@pytest.mark.integration
def test_electrical_issues_point_to_wire_panel_and_length_inputs() -> None:
    """电气类错误必须指向具体的长度、线规与面板参数字段。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对电气输入错误的责任定
    位：预设的支线坐标取负、外部铜线未选择线规、面板的工作电压或工作电流或每串组件数不大于
    零时，分别产生对应诊断，并把责任落到该预设的支线坐标字段、外部线规字段，以及该面板的具
    体电气字段。

    **2. 必要性（出错时的后果）**
    这些都是用户在设计表里能直接修改的输入。若定位只停留在「预设」或「面板」这一层而不指到
    字段，用户看见错误却要点开整个面板或预设逐个核对；压降报告与导出前的校验都依赖这些诊断，
    定位不准就无法形成「报错—修改—重算」的闭环，用户容易改错字段或干脆放弃。

    **3. 回归背景**
    用例由 ``f9da241``（2026-07-17）引入；``08b8ca7``（"提高溯源精度"，2026-07-17）修正了负长
    度诊断的精度——修正前只给出预设里「支线某个字段」的宽泛范围，修正后才精确到真正为负的那
    条支线正坐标。本用例现在锁定这次精度修正。

    **4. 与其他测试的关系**
    「结构性错误定位」用例覆盖结构类问题，本用例覆盖电气输入类（长度、线规、面板参数）；
    ``tests/test_voltage_navigation.py`` 消费定位结果做界面跳转。两者覆盖不同错误族，不可合并。

    **5. 何时更新或删除**
    - 更新：新增电气校验项（例如线规材质不支持、面板电压超限）时在本用例追加对应断言。
    - 删除：仅当这些校验移出压降服务时。删除前要把「电气输入错误必须指到具体字段」这条约定迁
      移到新的校验用例中。
    """
    project = _single_row_project(positive_ft=-1)
    negative = next(i for i in VoltageDropService().calculate(project).issues if i.code == "negative_length")
    assert negative.source.object_ref is project.product_presets[0]
    assert negative.source.primary_field == "branch_lines[0].coordinate_positive"

    project = _single_row_project(external_cu_wire=Wire("none", "Cu"))
    missing_wire = next(i for i in VoltageDropService().calculate(project).issues if i.code == "missing_wire")
    assert missing_wire.source.primary_field == "external_cu_wire"

    project = _single_row_project()
    panel = project.pv_panels[0]
    panel.vmp = panel.imp = 0
    panel.module_per_string = 0
    report = VoltageDropService().calculate(project)
    expected = {
        "invalid_vmp": "vmp",
        "invalid_imp": "imp",
        "invalid_module_count": "module_per_string",
    }
    for code, field_name in expected.items():
        issue = next(i for i in report.issues if i.code == code)
        assert issue.source.object_ref is panel
        assert issue.source.primary_field == field_name


@pytest.mark.integration
def test_invalid_identifier_definition_targets_the_identifier_editor() -> None:
    """长度别名定义自身写错时，责任必须落到定义处而非引用处。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对长度标识符（用户自定义
    的长度别名）解析失败的定位：当预设坐标引用了某个标识符，而该标识符自身的定义无法解析时，
    诊断应把责任落到标识符定义本身，而不是引用它的产品预设坐标。

    **2. 必要性（出错时的后果）**
    用户通常在一个地方定义别名、在多处预设里引用。若定位停在引用处，用户会去改动预设却怎么
    改都不对；只有指到定义处，用户才能一次修正、所有引用同时恢复。导出被拦截时，错误消息也
    必须能把人带到标识符编辑界面，否则用户要在一堆引用中逐个排查，非常容易漏改。

    **3. 回归背景**
    非回归用例：随 ``f9da241``（"添加压降错误信息溯源"，2026-07-17）引入，是溯源能力的一部
    分，不针对已报告缺陷；此后没有针对该分支的修复提交。

    **4. 与其他测试的关系**
    「长度表达式无法解析」用例覆盖直接在预设坐标里写错、不使用别名的情况；「LYNX 行偏移解析
    失败」用例覆盖行偏移写错的情况。本用例是「错误藏在别名定义里」这一分支的唯一保护。

    **5. 何时更新或删除**
    - 更新：标识符的存储方式或编辑入口变化时同步调整对责任对象与字段的断言。
    - 删除：仅当长度别名不再是可复用的定义时。删除前要把「定义处优先于引用处」这条约定迁移到
      新的长度来源诊断用例中。
    """
    identifier = LengthIdentifier("S", Length("1Missing"))
    preset = _homerun("A", 1)
    preset.branch_lines[0].coordinate_positive = Length("1S")
    project = _project_with_rows(
        [preset],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    project.length_identifiers = [identifier]
    project.rebind_length_identifiers()

    issue = next(
        i
        for i in VoltageDropService().calculate(project).issues
        if i.code == "invalid_length_expression"
    )
    assert issue.params["detail"] == "Missing"
    assert issue.source.object_kind == "length_identifier"
    assert issue.source.object_ref is identifier
    assert issue.source.primary_field == "length"


@pytest.mark.integration
def test_lynx_layout_guard_and_missing_code_have_sources() -> None:
    """LYNX 布局参数与产品编号配对失败都要指向可排查的对象。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对两类跨阶段问题的定位：
    LYNX 预设的每 overmold 行数配置不合法时，诊断指向该 LYNX 预设的对应布局字段；压降计算拿
    到产品生成结果、但某产品的正负极编号无法配对时，诊断指向整个产品预设，而不是笼统的「对
    象」占位。

    **2. 必要性（出错时的后果）**
    布局参数写错会让 LYNX 段长度无从计算，若不指明字段，用户面对一屏布局设置无从下手；编号配
    对失败通常意味着产品生成与压降计算的口径不一致，把责任落到预设上，用户与支持人员才能从
    同一个对象开始排查。指到「对象」占位时，界面上无法高亮任何输入，问题清单形同虚设。

    **3. 回归背景**
    非回归用例：随 ``f9da241``（2026-07-17）引入，属新增溯源能力；2026-10 测试整改为 LYNX 部
    分补上了节点箱体位置，使其稳定进入被覆盖的布局分支。没有针对该行为的缺陷修复提交。

    **4. 与其他测试的关系**
    「结构性错误定位」用例覆盖 LYNX 预设缺失等结构问题；本用例覆盖 LYNX 布局参数与产品编号配
    对两类问题。``tests/test_application_workflows.py`` 只验证导出工作流转交产品生成结果，不
    校验编号配对的诊断。

    **5. 何时更新或删除**
    - 更新：LYNX 布局约束或产品编号配对规则变化时同步调整期望的责任对象与字段。
    - 删除：仅当编号不再由产品生成结果提供时。删除前要把「编号配对失败要指回预设」这条约定迁
      移到新的产品编号用例中。
    """
    source = _homerun("A", 1)
    lynx = ProductPreset(
        name="LA",
        product_type="LYNX",
        pv_panel="Test Panel",
        cluster_wire=_cu("10AWG"),
        branch_cu_wire=_cu(),
        branch_al_wire=Wire("6AWG", "Al"),
        row_per_overmold=0,
    )
    project = _project_with_rows(
        [source, lynx],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
        project_type="LYNX",
    )
    project.lynx_preset = "LA"
    project.invs[0].nodes[0].special_row = 0
    issue = next(i for i in VoltageDropService().calculate(project).issues if i.code == "invalid_lynx_layout")
    assert issue.source.object_ref is lynx
    assert issue.source.primary_field == "row_per_overmold"

    project = _project_with_rows(
        [_homerun("A", 1)],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    issue = next(
        i
        for i in VoltageDropService().calculate(project, ProductGenerationResult()).issues
        if i.code == "missing_product_code"
    )
    assert issue.source.object_ref is project.product_presets[0]
    # The user-visible diagnostic target for a missing product code is the
    # whole product preset, not the private "__object__" sentinel.
    assert issue.source.object_kind == "product_preset"


@pytest.mark.integration
@pytest.mark.parametrize("with_valid_sibling", [False, True], ids=["broken-only", "with-good-row"])
def test_missing_product_preset_source_and_propagation(with_valid_sibling: bool) -> None:
    """支架引用了不存在的产品预设时，要指回支架并传播到行与节点。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对「支架引用了不存在的
    产品预设」这条错误的定位与传播：诊断要带上缺失的预设名，责任落到该支架定义上；同一条问题
    要同时出现在受影响的行视图与节点视图里；整个工程因此判为无效；当同一节点下还有一行能正常
    解析时，好行仍要算出压降，不被坏行掩盖。

    **2. 必要性（出错时的后果）**
    支架到预设的引用错位常来自改名或删除预设。若错误不向行与节点传播，用户在行级结果里看不到
    原因，只能对着一份缺行的报告发愁；若坏行拖累了同节点的好行，用户会误以为整个节点都无法计
    算而放弃排查；若错误被好行掩盖，导出被拦却找不到责任支架，修复无从下手。

    **3. 回归背景**
    本用例由 2026-10 测试整改合并两条来源用例而来（参数化区分「只有坏行」与「坏行加好行」）。
    所观察的行为随 ``08b8ca7``（"提高溯源精度"，2026-07-17）引入——该提交把缺预设的责任从笼统
    的工程级或行级改到支架定义，并确保坏行不掩盖好行。属溯源修正。

    **4. 与其他测试的关系**
    「未选支架与无可算产品」用例覆盖更靠上游的两种空跑原因；「结构性错误定位」用例覆盖结构类
    错误。本用例专注「引用了不存在的预设」及其向上层传播，是这条链路定位精度的唯一保护。

    **5. 何时更新或删除**
    - 更新：支架与预设的关联方式（按名称、按标识）变化时同步改写。
    - 删除：仅当支架不再按名称引用预设时。删除前要把「缺引用要指回支架、坏行不掩好行」这条约
      定迁移到新的引用校验用例中。
    """
    preset = _homerun("A", 1)
    good = Rackings("Good", "A")
    broken = Rackings("Broken", "Z")
    good_row = Row("Good Row", [RackingEntry("Good", Length("0ft"))])
    broken_row = Row("Broken Row", [RackingEntry("Broken", Length("0ft"))])
    presets = [preset] if with_valid_sibling else []
    rackings = [good, broken] if with_valid_sibling else [broken]
    rows = [good_row, broken_row] if with_valid_sibling else [broken_row]
    project = _project_with_rows(presets, rackings, rows)

    report = VoltageDropService().calculate(project)
    issue = next(i for i in report.issues if i.code == "missing_product_preset")

    assert issue.params["names"] == "Z"
    assert issue.source.object_ref is broken
    assert issue.source.primary_field == "product_presets"
    assert any(i.code == "missing_product_preset" for i in report.for_object(broken_row).issues)
    assert any(
        i.code == "missing_product_preset"
        for i in report.for_object(project.invs[0].nodes[0]).issues
    )
    assert not report.project_level.valid
    if with_valid_sibling:
        # A broken sibling must not hide the row that still resolves.
        assert report.for_object(good_row).voltage_drop is not None


@pytest.mark.integration
def test_empty_and_ineligible_rackings_have_deepest_actionable_sources() -> None:
    """未选支架与支架内无可算产品，两种空跑原因要指向最深可修改对象。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对两种「没有可算产品」情
    形的责任落点：行没有选择支架时，诊断指向该行具体的那条支架选择项；行选了支架但支架内的
    产品都不适合压降计算（例如只有不参与压降的间隙件）时，诊断指向该支架的产品清单。

    **2. 必要性（出错时的后果）**
    这是新建工程最常见的两种空跑原因。若责任落到节点或工程层，用户点「定位」只能跳到节点，还
    得自己找出是哪一行、哪一条选择项；把「没选支架」和「支架里没有可算产品」混为一谈，用户会
    去改错对象——去改选型而不是补支架内容，或者反过来，越改越偏。

    **3. 回归背景**
    本用例随 ``08b8ca7``（"提高溯源精度"，2026-07-17）引入；该提交把这类「没有可用产品」的责
    任对象细化到最深一层可修改对象（行上的支架选择项、支架的产品清单），取代此前较笼统的指向。
    属溯源修正，也是这两个分支定位精度的唯一保护。

    **4. 与其他测试的关系**
    「缺失产品预设的传播」用例覆盖「选了支架但预设不存在」；「空工程双层诊断」用例覆盖完全没
    有可用产品的工程。本用例覆盖「未选」与「选了但不可算」两条相邻分支，与它们互补而不重叠。

    **5. 何时更新或删除**
    - 更新：支架选择或可算产品判定规则变化时同步调整责任对象与字段。
    - 删除：仅当压降不再从行与支架解析产品时。删除前要把「最深可修改对象优先」这条约定迁移到
      新的诊断用例中。
    """
    empty_row = Row("Empty", [RackingEntry("", Length("0ft"))])
    project = _project_with_rows([], [], [empty_row])
    issue = VoltageDropService().calculate(project).issues[0]
    assert issue.code == "missing_rackings_selection"
    assert issue.source.object_ref is empty_row
    assert issue.source.primary_field == "racking_entries[0].rackings"

    gap = ProductPreset(name="A", product_type="Gap_Extender")
    rackings = Rackings("Only Gap", "A")
    project = _project_with_rows(
        [gap],
        [rackings],
        [Row("Row1", [RackingEntry("Only Gap", Length("0ft"))])],
    )
    issue = VoltageDropService().calculate(project).issues[0]
    assert issue.code == "no_eligible_products"
    assert issue.source.object_ref is rackings
    assert issue.source.primary_field == "product_presets"


@pytest.mark.integration
def test_negative_length_sources_are_bound_to_the_actual_segment_operands() -> None:
    """负长度诊断要指到真正为负的那个操作数，而不是笼统的预设。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 对负长度诊断的定位精度：
    当预设的支线长度为负，以及行偏移为负导致 LYNX 支线为负时，诊断要分别指向「为负的那个预设
    长度字段」和「为负的那条行偏移输入」，而不是笼统地指向预设或节点。产品长度由多个来源相加
    而成，其中任一项为负都会让整段长度变成负值。

    **2. 必要性（出错时的后果）**
    一个产品的长度由坐标、行偏移、间距以及各类铜铝转接前缀后缀共同拼出。若诊断只指到预设，用
    户无法判断是坐标还是支线长度写错；若指错对象，还会让用户误改本来正确的字段，把问题越改越
    多。「排查—修改—重算」的闭环走不下去，负长度就会一直挡住导出。

    **3. 回归背景**
    本用例随 ``08b8ca7``（"提高溯源精度"，2026-07-17）引入；该提交让负长度诊断按「实际为负的操
    作数」选择责任对象——先看行偏移与间距等布置输入，再看预设长度字段，取代此前只按预设字段定
    位的做法。属溯源修正。

    **4. 与其他测试的关系**
    「电气输入诊断」用例覆盖简单预设坐标取负的情形；本用例覆盖多个操作数并存、需要判断到底哪
    一项为负的情形；「LYNX 行偏移解析失败」用例覆盖解析错误而非取负。三者互补，不可互相替代。

    **5. 何时更新或删除**
    - 更新：长度合成公式或输入来源变化时同步调整期望的责任对象。
    - 删除：仅当压降不再拼接多来源长度时。删除前要把「负长度要指到真正为负的操作数」这条约定
      迁移到新的长度诊断用例中。
    """
    wire = _cu()
    source = ProductPreset(
        name="A",
        product_type="IBEX",
        branch_count=2,
        branch_lines=[
            IBEXBranchCoordinate(1, Length("0m"), Length("0m")),
            IBEXBranchCoordinate(2, Length("1m"), Length("1m")),
        ],
        branch_cu_wire=wire,
        external_cu_wire=wire,
        internal_cu_wire=wire,
        branch_length_positive=Length("-1m"),
        branch_length_negative=Length("1m"),
    )
    lynx = ProductPreset(
        name="LA",
        product_type="LYNX",
        cluster_wire=wire,
        branch_cu_wire=wire,
        branch_al_wire=Wire("6AWG", "Al"),
        branch_length_cu=Length("0m"),
        branch_length_al=Length("0m"),
        nearby_overmold_gap=Length("0m"),
        row_per_overmold=1,
    )
    project = _project_with_rows(
        [source, lynx],
        [Rackings("R", "A")],
        [Row("Row1", [RackingEntry("R", Length("-1m"))])],
        project_type="LYNX",
    )
    project.lynx_preset = "LA"
    project.invs[0].nodes[0].special_row = 0
    project.rebind_length_identifiers()

    issues = [
        i for i in VoltageDropService().calculate(project).issues
        if i.code == "negative_length"
    ]
    branch = next(i for i in issues if i.params["role"] == "Branch 1")
    lynx_branch = next(i for i in issues if i.params["role"] == "LYNX Branch")
    assert branch.source.object_ref is source
    assert branch.source.primary_field == "branch_length_positive"
    assert lynx_branch.source.object_kind == "row"
    assert lynx_branch.source.primary_field == "racking_entries[0].offset"


@pytest.mark.integration
def test_lynx_length_parse_error_keeps_row_offset_source() -> None:
    """LYNX 计算阶段暴露的长度解析错误要保留原始行偏移定位。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 在 LYNX 工程中的定位保
    持：即使行偏移表达式是在按 LYNX 布局拼接长度时才暴露为解析失败，诊断也必须一直指向写错的
    那条行偏移输入，而不是被归到 LYNX 预设或节点。

    **2. 必要性（出错时的后果）**
    行偏移是用户按图纸逐行录入的。若定位漂到 LYNX 预设，用户会去改动布局参数，而写错的行偏移
    一直存在、反复报错；若诊断只报一次且不带具体行对象，多行工程里无法确定是哪一行，用户只能
    逐行试改，排查成本与出错概率都很高。

    **3. 回归背景**
    本用例随 ``08b8ca7``（"提高溯源精度"，2026-07-17）引入，锁定该提交对「错误在 LYNX 阶段暴露、
    但源头在行偏移」这条路径的定位保持。属溯源修正，此后无相关缺陷修复提交。

    **4. 与其他测试的关系**
    「LYNX 布局与编号诊断」用例覆盖 LYNX 布局参数自身的问题；「长度别名定义」用例覆盖别名定义
    错误；「长度表达式无法解析」用例覆盖预设坐标错误。本用例是「跨阶段诊断保留最早的行输入定
    位」的唯一保护。

    **5. 何时更新或删除**
    - 更新：LYNX 布局的长度来源或诊断路径变化时同步调整期望的行对象与字段。
    - 删除：仅当行偏移不再参与 LYNX 长度计算时。删除前要把「跨阶段诊断保留最早的行输入定位」这
      条约定迁移到新的 LYNX 诊断用例中。
    """
    source = _homerun("A", 0)
    lynx = ProductPreset(
        name="LA",
        product_type="LYNX",
        cluster_wire=_cu("10AWG"),
        branch_cu_wire=_cu(),
        branch_al_wire=Wire("6AWG", "Al"),
        row_per_overmold=1,
    )
    row = Row("Row1", [RackingEntry("R", Length("1Bad"))])
    project = _project_with_rows(
        [source, lynx], [Rackings("R", "A")], [row], project_type="LYNX"
    )
    project.lynx_preset = "LA"
    project.rebind_length_identifiers()

    issues = [
        i for i in VoltageDropService().calculate(project).issues
        if i.code == "invalid_length_expression"
    ]
    assert issues
    assert all(issue.source.object_ref is row for issue in issues)
    assert all(issue.source.primary_field == "racking_entries[0].offset" for issue in issues)
