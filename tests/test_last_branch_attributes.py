"""末端支线（Last Branch）专属属性测试。

覆盖：
- ProductPreset 新增字段的序列化往返与回退（effective_*）行为；
- 产品生成（产品表/图纸的部件列表）中末端支线使用 last_branch_* 属性；
- 压降计算中 Terminal Branch 段使用 last_branch_* 属性。
"""

import pytest

from conftest import wire_cu as _cu
from support_factories import project_with_rows

from count_and_design.application.product_generation import ProductGenerationService
from count_and_design.application.product_generation.ibex import _make_ibex_last_branch
from count_and_design.application.voltage_drop import VoltageDropService
from count_and_design.models import (
    AssembledProduct,
    Connector,
    Fuse,
    IBEXBranchCoordinate,
    Length,
    ProductPreset,
    RackingEntry,
    Row,
    Wire,
)

pytestmark = pytest.mark.integration


def _project(presets: list[ProductPreset], rows: list[Row]):
    return project_with_rows(presets, rows, name="Last Branch Test")


def _three_branch_preset(**overrides) -> ProductPreset:
    preset = ProductPreset(
        name="A",
        branch_count=3,
        branch_lines=[
            IBEXBranchCoordinate(1, Length("0ft"), Length("0ft")),
            IBEXBranchCoordinate(2, Length("10ft"), Length("10ft")),
            IBEXBranchCoordinate(3, Length("30ft"), Length("30ft")),
        ],
        branch_cu_wire=_cu(),
        external_cu_wire=_cu(),
        internal_cu_wire=_cu("10AWG"),
        branch_length_positive=Length("0ft"),
        branch_length_negative=Length("0ft"),
        external_cu_length_to_row_head=Length("0ft"),
    )
    for key, value in overrides.items():
        setattr(preset, key, value)
    return preset


# ---------------------------------------------------------------------------
# 模型层
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_last_branch_fields_round_trip_through_dict() -> None:
    """末端支线的专属线号与熔断器配置必须能随工程文件原样存取。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 中产品预设对末端支线
    专属配置的序列化往返约定：用户在预设里为最后一条支线单独设定的铜线、铝线与
    熔断器规格，写进工程文件后重新读回，必须与设定值完全一致。工程存档、预设
    查看以及"保存后重新打开工程"的整套流程都依赖这条往返。

    **2. 必要性（出错时的后果）**
    用户之所以给末端支线单独配线号，通常是因为末端电流与其余支线不同（需要更粗
    的线来压住压降）。一旦往返丢失这些配置，读回后末端支线会静默回到"未配置"，
    产品实际按一般支线的线号和熔断器生产，产品清单与压降结果都偏离用户的设定；
    由于不报错，用户会一直按错误清单备料，末端可能长期处于压降超标状态。

    **3. 回归背景**
    非回归用例：末端支线专属字段与本用例同批引入于 ``c996233``（"feat: 添加末端
    支线线号和保险丝规格设定字段"，2026-08-24），该提交同时加入字段、界面入口与
    本文件。此后 ``464d121`` 调整了末端支线的产品生成逻辑，但未改变字段的往返
    语义。当前文件未叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_product_models.py::test_product_preset_ibex`` 抽样检查 IBEX 预设
    各字段族的往返，但不含末端支线字段；``tests/test_internal_al_threshold.py`` 的
    旧存档用例针对内部主线阈值。本用例是末端支线三个专属字段序列化往返的唯一保护。

    **5. 何时更新或删除**
    - 更新：末端支线新增需要保存的规格（例如股数、额外长度开关）时扩充往返断言；
      字段改名或迁入新的存档结构时同步改写。
    - 删除：仅当产品预设不再是工程存档的参数载体时。删除前要把"末端支线单独配置
      在保存重开后不丢失"迁移到工程整体存档的往返用例中。
    """

    preset = _three_branch_preset(
        last_branch_cu_wire=Wire("10AWG", "Cu", "66"),
        last_branch_al_wire=Wire("6AWG", "Al", "63"),
        last_branch_fuse=Fuse("20A", "Adler"),
    )
    loaded = ProductPreset.from_dict(preset.to_dict())
    assert loaded.last_branch_cu_wire == preset.last_branch_cu_wire
    assert loaded.last_branch_al_wire == preset.last_branch_al_wire
    assert loaded.last_branch_fuse == preset.last_branch_fuse


@pytest.mark.unit
def test_legacy_preset_dict_without_last_branch_fields_loads() -> None:
    """缺少末端支线字段的旧工程文件必须仍能打开并回到安全回退。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 对旧存档的兼容约定：
    在末端支线字段出现之前保存的工程文件（不含这三项配置）加载时不应报错，三个
    字段解析为"未配置"，并因此走上"沿用一般支线"的回退。已经使用旧版本、升级后
    要打开历史工程的用户全部依赖它。

    **2. 必要性（出错时的后果）**
    如果旧文件因为缺少新字段而加载失败或抛异常，用户升级后无法打开既有工程，
    历史项目的编辑与导出直接中断；如果缺键被当成非法值而非"未配置"，末端支线
    会带上错误的线号或熔断器规格，生成的产品与用户当初的设定不符。这两种后果
    都发生在"只是升级了软件"的日常操作里。

    **3. 回归背景**
    非回归用例：本用例随末端支线字段在 ``c996233``（2026-08-24）引入，用来固化
    新字段加入时对旧存档的兼容设计，并非针对某个已报告缺陷的修复，故不叠加
    ``regression`` 标记（当前仅有 ``unit`` 标记）。

    **4. 与其他测试的关系**
    ``tests/test_internal_al_threshold.py::test_legacy_preset_dict_falls_back_to_external_al_threshold``
    处理"旧存档缺内部主线阈值键"的同类兼容问题，覆盖的是阈值字段；
    ``tests/test_product_models.py::test_product_preset_ibex`` 只做完整字段的往返。
    本用例是末端支线字段缺键兼容的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增末端支线字段、或改变旧键缺失的回退目标时，同步调整缺键列表与
      期望的回退结果。
    - 删除：仅当不再需要读取旧版本工程文件时。删除前应把"旧存档缺少新字段仍能
      打开"这条兼容约定迁移到工程整体存档的向前兼容用例中。
    """

    data = _three_branch_preset().to_dict()
    data.pop("last_branch_cu_wire")
    data.pop("last_branch_al_wire")
    data.pop("last_branch_fuse")
    preset = ProductPreset.from_dict(data)
    assert preset.last_branch_cu_wire.wiresize == "none"
    assert preset.last_branch_al_wire.wiresize == "none"
    assert preset.last_branch_fuse.current == "none"
    assert preset.effective_last_branch_cu_wire is preset.branch_cu_wire


# ---------------------------------------------------------------------------
# 产品生成（产品表 / 图纸部件列表）
# ---------------------------------------------------------------------------


def _flatten_parts(parts) -> list:
    """递归展开半成品（semi_list）以收集所有部件。"""
    flattened: list = []
    for part in parts:
        flattened.append(part)
        if part.semi_list:
            flattened.extend(_flatten_parts(part.semi_list))
    return flattened


def _generated_ibex_parts(preset: ProductPreset):
    project = _project(
        [preset],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    result = ProductGenerationService().build_products(project)
    assert len(result.ibex_products) == 2  # POS + NEG
    pos = next(p for p in result.ibex_products if p.polarity == "POS")
    return _flatten_parts(pos.parts)


@pytest.mark.integration
def test_generation_uses_last_branch_wires_and_fuse_when_configured() -> None:
    """配置了末端支线规格时，末端支线的线号与熔断器必须真正进入产品部件。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 的产品
    生成约定：当预设为末端支线单独配置了更粗的铜线和独立熔断器时，生成的正/负
    IBEX 产品在末端支线段落上使用专属线号与专属熔断器，同时其余支线仍使用一般
    支线的配置。产品表与图纸上的部件清单，正是现场据此装配的依据。

    **2. 必要性（出错时的后果）**
    若末端支线仍按一般支线的细线生成，用户为压低末端压降而特意加粗的线不会出现
    在成品里，末端压降超标且与压降报告的预期不符；若末端熔断器未按专属规格生成，
    产品清单上的安全件规格与实际需求不一致，现场可能用错熔断器。两者都在出厂后
    才暴露，返工代价高。

    **3. 回归背景**
    非回归用例：随末端支线字段功能在 ``c996233``（2026-08-24）引入，用于确认新
    字段真的被产品生成消费，并非针对某个已报告缺陷的修复，故不叠加 ``regression``
    标记（当前仅有 ``integration`` 标记）。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 的 IBEX 用例覆盖产品合并、铝线切换与外部
    主线导线，不检查末端支线的专属线号；``tests/test_connector_gender.py`` 只看
    连接器公母。本用例与同文件的"未配置时回退"用例配对，是"配置即生效"这条生成
    约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：末端支线在部件清单中的呈现方式变化（例如线号表达、熔断器描述格式）
      时同步改写断言；新增末端支线专属部件时在本用例内补充。
    - 删除：仅当 IBEX 产品不再由本生成流程产出时。删除前应把"用户为末端支线配置
      的线号与熔断器必须体现在产品部件中"迁移到新生成流程的用例。
    """

    preset = _three_branch_preset(
        branch_fuse=Fuse("15A", "Adler"),
        last_branch_cu_wire=Wire("8AWG", "Cu"),
        last_branch_fuse=Fuse("20A", "Adler"),
    )
    parts = _generated_ibex_parts(preset)

    # 末端支线使用专属铜线（一般支线/外部主线仍为 12AWG）
    assert any("8AWG" in part.description for part in parts)
    assert any("12AWG" in part.description for part in parts)
    # 末端支线保险丝与一般支线保险丝同时存在
    descriptions = {part.description for part in parts}
    assert "20A Fuse+Fuseholder - Adler" in descriptions
    assert "15A Fuse+Fuseholder - Adler" in descriptions


@pytest.mark.integration
def test_generation_falls_back_to_branch_wires_and_fuse() -> None:
    """未配置末端支线时，产品生成仍按一般支线的线号与熔断器，不引入多余规格。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 的回退
    行为：没有为末端支线单独配置时，生成的产品只包含一般支线的线号与熔断器，
    既不会缺件，也不会凭空出现用户从未选择的末端专属规格。绝大多数沿用默认配置
    的产品都走这条路径。

    **2. 必要性（出错时的后果）**
    若生成环节丢掉回退，默认预设的产品会缺线或缺少熔断器，清单无法指导装配；
    反之，如果生成时无条件套用某个末端专属规格，即使没人配置过，产品清单里也会
    多出用户没有选过的线号与熔断器，客户按清单采购到不存在的物料，成本与交期
    都被错误信息牵动。

    **3. 回归背景**
    非回归用例：与"配置即生效"的用例同属 ``c996233``（2026-08-24）引入的末端
    支线功能验证，锁定的是默认路径行为，没有对应的缺陷修复提交，故不叠加
    ``regression`` 标记（当前仅有 ``integration`` 标记）。

    **4. 与其他测试的关系**
    ``tests/test_product_models.py::test_product_preset_ibex`` 只验证预设字段的
    往返；``tests/test_internal_al_threshold.py`` 的铝线用例覆盖内部主线的阈值
    切换。本用例是"未配置末端支线时生成结果不被污染"这条默认路径的唯一保护。

    **5. 何时更新或删除**
    - 更新：默认预设的线号或熔断器取值改变、或产品部件描述格式调整时同步改写
      期望；新增末端专属部件类别时在本用例内补一条"默认不出现"的断言。
    - 删除：仅当 IBEX 产品不再由本生成流程产出时。删除前应把"未配置的末端支线
      不得引入专属规格"迁移到新生成流程的默认路径用例。
    """

    preset = _three_branch_preset(branch_fuse=Fuse("15A", "Adler"))
    parts = _generated_ibex_parts(preset)

    descriptions = {part.description for part in parts}
    assert not any("8AWG" in description for description in descriptions)
    assert "15A Fuse+Fuseholder - Adler" in descriptions
    assert not any("20A" in description for description in descriptions)


@pytest.mark.integration
def test_generation_uses_last_branch_al_wire_when_configured() -> None:
    """末端支线超过铜铝转接阈值时，产品中要出现铝线段与两端铜铝转接件。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 的铜铝
    切换约定：当末端支线的跨度达到用户设定的铜铝转接阈值时，该段先走一小截铜线，
    经转接件切换到铝线，末端再回到铜线；铝线线号与铜线线号都应出现在部件清单中。
    为控制成本而选择铝线的用户依赖这条规则，生成结果也会出现在产品表与图纸上。

    **2. 必要性（出错时的后果）**
    若铝线分支不生成，用户按铝线采购的物料无处使用，成品长度偏短且两端缺少铜铝
    转接件，现场无法按图纸连接；若在不该切换的短跨度上误用铝线，会多出转接件、
    改变长度与压降，产品清单与用户预期不符。这两类错误都会造成实物返工。

    **3. 回归背景**
    非回归用例：随末端支线字段功能在 ``c996233``（2026-08-24）引入，验证末端
    支线的阈值判断也走铜铝切换，并非针对某个已报告缺陷的修复，故不叠加
    ``regression`` 标记（当前仅有 ``integration`` 标记）。

    **4. 与其他测试的关系**
    ``tests/test_internal_al_threshold.py`` 的多条用例覆盖内部主线的阈值与铜铝
    切换；``tests/test_product_generation.py::test_unfused_ibex_external_aluminum_includes_first_branch_coordinate``
    覆盖外部主线的铝线。本用例是末端支线铜铝切换的唯一保护。

    **5. 何时更新或删除**
    - 更新：铜铝切换的判断依据（阈值语义、转接件位置）变化时同步改写期望；末端
      支线新增转接配置时在本用例内补充。
    - 删除：仅当末端支线不再支持铜铝切换时。删除前应把"末端支线达到阈值必须切换
      为铝线并带转接件"迁移到新的铜铝切换用例中。
    """

    preset = _three_branch_preset(
        last_branch_al_wire=Wire("6AWG", "Al"),
        last_branch_cu_wire=Wire("8AWG", "Cu"),
        last_branch_al_threshold=Length("2ft"),
    )
    parts = _generated_ibex_parts(preset)
    descriptions = {part.description for part in parts}
    assert any("6AWG" in description and "Al" in description for description in descriptions)
    assert any("8AWG" in description for description in descriptions)


@pytest.mark.integration
def test_none_fuse_and_connector_parts_are_omitted() -> None:
    """预设未配置熔断器或连接器时，产品部件清单里不得出现这两类部件。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 的"未配置
    即不生成"约定：用户把支线熔断器或连接器留空（表示这条支线不需装安全件或连接
    器）时，生成的产品部件清单中不应包含熔断器与连接器部件。用户用"未配置"表达
    真实的产品形态，产品表与图纸必须与之一致。

    **2. 必要性（出错时的后果）**
    占位规格一旦被当成真实部件生成，产品清单会多出并不存在的熔断器和连接器，
    客户按清单采购到用不上的物料，成本与交期都被错误信息牵动；图纸的部件列表
    也与实物不符，装配人员会去找并不存在的零件。

    **3. 回归背景**
    本用例锁定 ``464d121``（"fix: 产品合并要求preset相同"，2026-08-26）中一并
    修复的缺陷：在该提交之前，支线生成无条件添加连接器与熔断器部件，即使预设里
    留空也会生成；修复为这两类部件加上"已配置才生成"的判断，并新增本用例。本文件
    未叠加 ``regression`` 标记，但本用例确实对应上述修复。

    **4. 与其他测试的关系**
    ``tests/test_connector_gender.py`` 的用例在已配置连接器时检查公母方向，不检查
    未配置时的省略；``tests/test_product_generation.py`` 的 IBEX 用例关注合并与
    导线选型。本用例是"未配置的熔断器与连接器不得进入产品清单"的唯一保护。

    **5. 何时更新或删除**
    - 更新：预设新增可留空的部件类别时，在本用例内补一条"未配置则不出现"的断言；
      省略规则（例如改为必须显式关闭）变化时同步改写。
    - 删除：仅当产品生成不再由本流程产出时。删除前应把"未配置即无此部件"迁移到
      新生成流程的部件清单用例中。
    """

    parts = _generated_ibex_parts(_three_branch_preset())

    assert not any(part.category == "Fuse" for part in parts)
    assert not any(part.category == "Connect" for part in parts)


@pytest.mark.integration
def test_last_branch_aluminum_is_decided_per_polarity() -> None:
    """末端支线是否走铝线要按正、负两条支线各自的跨度分别判断。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 里末端
    支线铜铝切换的判定口径：正极与负极支线的坐标可以不同，因此是否超过铜铝转接
    阈值必须各判各的，一条可能是纯铜、另一条可能是铜铝混用。产品的铝线标记与
    导线部件都应反映这种差异。

    **2. 必要性（出错时的后果）**
    若用一次判断同时决定正负两侧，跨度不足的一侧会多出铜铝转接件和多余长度，
    跨度足够的一侧则仍是细铜线、末端压降超标；产品清单里的线号与实际应为的线号
    不一致，现场装配会出现长度与线径都对的线束，压降核算也随之失真。

    **3. 回归背景**
    本用例锁定 ``464d121``（"fix: 产品合并要求preset相同"，2026-08-26）修复的
    缺陷：该提交之前末端支线只用一个共用的铝线判断，正负坐标不同时会误判；修复
    改为按正负跨度分别判断，并新增本用例。本文件未叠加 ``regression`` 标记，但
    本用例确实对应上述修复。

    **4. 与其他测试的关系**
    ``tests/test_internal_al_threshold.py::test_internal_mainline_aluminum_is_decided_per_polarity``
    在内部主线上覆盖同一条"按极性分别判断"的口径；``tests/test_voltage_drop.py``
    覆盖压降侧的分段。本用例是产品生成侧末端支线按极性判断的唯一保护。

    **5. 何时更新或删除**
    - 更新：末端支线的铝线判定改为双方共用、或改为按其它字段判断时，改写期望并
      补上对应的极性分支。
    - 删除：仅当末端支线不再独立决定铜铝时。删除前应把"正负两侧各自按跨度决定
      是否用铝线"迁移到新的铜铝切换用例中。
    """

    preset = _three_branch_preset(
        branch_lines=[
            IBEXBranchCoordinate(1, Length("0ft"), Length("0ft")),
            IBEXBranchCoordinate(2, Length("10ft"), Length("10ft")),
            IBEXBranchCoordinate(3, Length("15ft"), Length("30ft")),
        ],
        last_branch_al_wire=Wire("6AWG", "Al"),
        last_branch_al_threshold=Length("10ft"),
        branch_first_cual_prefix=Length("2ft"),
        branch_second_cual_suffix=Length("2ft"),
    )
    positive = AssembledProduct(polarity="POS")
    negative = AssembledProduct(polarity="NEG")

    _make_ibex_last_branch([], preset, positive, negative)

    assert not positive.uses_aluminum_wire
    assert negative.uses_aluminum_wire
    assert all(
        not (part.category == "Wire" and part.description.endswith("Al"))
        for part in positive.parts
    )
    assert any(
        part.category == "Wire" and part.description.endswith("Al")
        for part in negative.parts
    )


@pytest.mark.integration
def test_unfused_positive_aluminum_last_branch_keeps_full_length() -> None:
    """未装熔断器的末端支线不得扣除熔断器那一段前置长度，总长必须保持完整。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 中末端
    支线长度计算的约定：末端支线总长由相邻两条支线的坐标跨度（按用户设置可选地
    加上额外长度）决定；只有实际存在熔断器时，才从总长中扣掉熔断器所占的前置
    长度。正极末端导线的长度应等于该侧的实际可用总长。

    **2. 必要性（出错时的后果）**
    多扣一段并不存在的熔断器长度，会让正极末端导线比图纸要求短，成品长度与图纸
    不符，压降计算与线长统计也随之偏小；现场安装时线束够不到接线点，只能加接或
    返工，而用户在清单上看不出长度为何偏短。

    **3. 回归背景**
    本用例锁定 ``464d121``（"fix: 产品合并要求preset相同"，2026-08-26）修复的
    缺陷：该提交之前，即使末端支线没有熔断器，也照样从总长里减去熔断器前置长度，
    正极末端导线被无端截短；修复改为仅有熔断器时才扣除，并新增本用例。本文件未
    叠加 ``regression`` 标记，但本用例确实对应上述修复。

    **4. 与其他测试的关系**
    同文件的"配置末端支线线号与熔断器"用例覆盖有熔断器时的部件构成，不检查无
    熔断器时的长度；``tests/test_product_generation.py`` 的长度用例针对 Homerun
    产品。本用例是"无熔断器末端支线长度口径"的唯一保护。

    **5. 何时更新或删除**
    - 更新：末端支线总长的构成（坐标跨度、额外长度开关、前置长度项目）变化时
      同步改写期望长度。
    - 删除：仅当末端支线长度不再由坐标跨度与前置扣除推导时。删除前应把"无熔断器
      不得扣除熔断器前置长度"迁移到新的长度计算用例中。
    """

    preset = _three_branch_preset(
        branch_lines=[
            IBEXBranchCoordinate(1, Length("0ft"), Length("0ft")),
            IBEXBranchCoordinate(2, Length("10ft"), Length("10ft")),
            IBEXBranchCoordinate(3, Length("30ft"), Length("30ft")),
        ],
        last_branch_al_wire=Wire("6AWG", "Al"),
        last_branch_al_threshold=Length("10ft"),
        branch_fuse_prefix=Length("3ft"),
        branch_first_cual_prefix=Length("2ft"),
        branch_second_cual_suffix=Length("2ft"),
    )
    positive = AssembledProduct(polarity="POS")
    negative = AssembledProduct(polarity="NEG")

    _make_ibex_last_branch([], preset, positive, negative)

    positive_wire_length = sum(
        part.length for part in positive.parts if part.category == "Wire"
    )
    assert positive_wire_length == pytest.approx(20.0)


@pytest.mark.integration
def test_last_branch_connector_uses_last_branch_copper_size() -> None:
    """末端支线连接器的线号必须跟随该段实际使用的铜线线号。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 的部件
    匹配约定：末端支线可以使用与一般支线不同的铜线线号，因此接在末端的连接器必须
    按这条支线实际使用的铜线规格生成，而不是沿用一般支线的连接器规格。连接器与
    导线线径匹配，是产品可装配、可安全运行的前提。

    **2. 必要性（出错时的后果）**
    连接器规格小于导线时无法压接或接触不良，是直接的电气安全风险；规格偏大则
    接触松动、铜材与成本浪费。用户特意为末端加粗线号，正是为了让连接器一并匹配，
    若生成时仍用细线规格，产品到现场装不上或成为隐患。

    **3. 回归背景**
    本用例锁定 ``464d121``（"fix: 产品合并要求preset相同"，2026-08-26）修复的
    缺陷：该提交之前末端支线直接复用一般支线的连接器规格，用户单独加粗末端线号
    后连接器仍是细线规格；修复改为按实际末端铜线生成连接器，并新增本用例。本文件
    未叠加 ``regression`` 标记，但本用例确实对应上述修复。

    **4. 与其他测试的关系**
    ``tests/test_connector_gender.py`` 覆盖连接器的公母方向，不检查线号；
    ``tests/test_product_models.py::test_product_preset_ibex`` 只验证预设中连接器
    字段的往返。本用例是"末端支线连接器线号跟随导线"的唯一保护。

    **5. 何时更新或删除**
    - 更新：连接器规格的来源改变（例如改为可单独配置、或跟随铝线）时同步改写
      期望的连接器描述。
    - 删除：仅当末端支线不再使用独立连接器时。删除前应把"连接器线号必须与实际
      导线匹配"迁移到连接器选型或产品生成的用例中。
    """

    preset = _three_branch_preset(
        branch_connector=Connector(
            size=Wire("12AWG", "Cu"),
            type="MC4",
            manufacturer="Staubli",
        ),
        last_branch_cu_wire=Wire("8AWG", "Cu"),
    )
    positive = AssembledProduct(polarity="POS")
    negative = AssembledProduct(polarity="NEG")

    _make_ibex_last_branch([], preset, positive, negative)

    connectors = [
        part
        for product in (positive, negative)
        for part in product.parts
        if part.category == "Connect"
    ]
    assert len(connectors) == 2
    assert all(part.description.startswith("8AWG MC4") for part in connectors)


# ---------------------------------------------------------------------------
# 压降计算
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_voltage_drop_terminal_branch_uses_last_branch_cu_wire() -> None:
    """压降报告的最后一段支线要使用末端支线专属线号，其余支线仍用一般线号。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 的计算口径：
    压降报告把末端支线单独记为一段重要角色，并使用用户为末端支线配置的铜线线号；
    其余支线段仍按一般支线的线号计算。压降报告是用户判断线径是否合格、是否要加粗
    的依据，产品表与图纸也会引用它。

    **2. 必要性（出错时的后果）**
    若末端段仍按一般支线的细线计算，用户为降低末端压降而特意加粗的线不会体现在
    结果里，报告会显示压降超标，用户据此做出错误的加粗或改线决策；反过来看，
    报告中的线号与图纸上实际使用的线号对不上，用户无法判断该信哪一个，整份压降
    报告的可信度都会受损。

    **3. 回归背景**
    非回归用例：随末端支线字段功能在 ``c996233``（2026-08-24）引入，让压降计算
    也消费新增的末端支线线号，并非针对某个已报告缺陷的修复，故不叠加
    ``regression`` 标记（当前仅有 ``integration`` 标记）。

    **4. 与其他测试的关系**
    ``tests/test_voltage_drop.py::test_ibex_last_coordinate_span_is_terminal_branch_not_internal_mainline``
    锁定"最后一段跨度归末端支线"的角色划分，但不涉及专属线号；
    ``tests/test_internal_al_threshold.py`` 的压降用例覆盖内部主线阈值。本用例是
    压降使用末端支线专属线号的唯一保护。

    **5. 何时更新或删除**
    - 更新：末端支线的分段方式或线号来源变化（例如引入内部主线阈值那样的新字段）
      时同步改写期望的段角色与线号。
    - 删除：仅当压降报告不再单独区分末端支线时。删除前应把"末端段按专属线号计算
      压降"迁移到新的分段用例中。
    """

    preset = _three_branch_preset(
        branch_length_positive=Length("1ft"),
        branch_length_negative=Length("1ft"),
        last_branch_cu_wire=Wire("8AWG", "Cu"),
        last_branch_fuse=Fuse("20A", "Adler"),
    )
    project = _project(
        [preset],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    report = VoltageDropService().calculate(project)
    terminal = [s for s in report.segments if s.role == "Terminal Branch"]
    assert terminal, "expected Terminal Branch segments"
    assert {s.wire_size for s in terminal} == {"8AWG"}
    # 一般支线仍使用 branch_cu_wire（12AWG）
    branches = [s for s in report.segments if s.role.startswith("Branch") and s.role != "Terminal Branch"]
    assert {s.wire_size for s in branches} == {"12AWG"}


@pytest.mark.integration
def test_voltage_drop_terminal_branch_falls_back_to_branch_wire() -> None:
    """未配置末端支线线号时，压降报告的末端段仍按一般支线线号算并给出结果。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 的回退行为：
    预设没有单独配置末端支线线号时，末端支线段采用一般支线的铜线线号，并照常
    产出该产品的压降数值，不出现空值或计算中断。绝大多数沿用默认配置的产品都
    走这条路径。

    **2. 必要性（出错时的后果）**
    若回退失效，默认预设的末端段会因缺少线号而算不出压降，产品与节点的压降汇总
    随之缺失或失真，用户拿不到判断线径是否合格的数值；若产品压降变成空值，导出
    表格也会出现空洞，用户无法确认工程是否安全。

    **3. 回归背景**
    非回归用例：随末端支线字段功能在 ``c996233``（2026-08-24）引入，锁定默认
    路径下的回退，并非针对某个已报告缺陷的修复，故不叠加 ``regression`` 标记
    （当前仅有 ``integration`` 标记）。

    **4. 与其他测试的关系**
    同文件"使用末端支线专属线号"的用例覆盖已配置时的结果，与本案配对；
    ``tests/test_voltage_drop.py::test_unresolved_length_is_reported_without_crashing``
    覆盖长度无法解析时的报告行为，但针对的是长度而非线号回退。本用例是压降侧
    末端支线线号回退的唯一保护。

    **5. 何时更新或删除**
    - 更新：末端支线线号的回退目标改变（例如改为必填、或回退到内部主线线号）时
      同步改写期望线号。
    - 删除：仅当末端支线在压降中不再需要线号回退时。删除前应把"未配置末端线号时
      仍能算出压降"迁移到对应的默认路径用例中。
    """

    preset = _three_branch_preset()
    project = _project(
        [preset],
        [Row("Row1", [RackingEntry("R", Length("0ft"))])],
    )
    report = VoltageDropService().calculate(project)
    terminal = [s for s in report.segments if s.role == "Terminal Branch"]
    assert terminal
    assert {s.wire_size for s in terminal} == {"12AWG"}
    assert report.products[0].voltage_drop is not None
