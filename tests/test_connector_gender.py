"""连接器公母属性规则回归测试。

规则（详见 DATA_TYPES.md「连接器公母属性规则」）：
1. IBEX/Homerun 正极产品：支线连接器（含末端支线）为 Male，外部主线连接器为 Female
2. IBEX/Homerun 负极产品：支线连接器（含末端支线）为 Female，外部主线连接器为 Male
3. LYNX 产品：支线连接器与相连 IBEX 同极性产品的外部主线连接器相反（正极 Male、负极 Female）
5. Gap Extender（仅生成负极产品）：第一个连接器为 Male，最后一个连接器为 Female
"""

import pytest

from count_and_design.application.product_generation import ProductGenerationService
from count_and_design.application.product_generation.parts_factory import (
    _make_connect_part,
)
from count_and_design.models import (
    Connector,
    IBEXBranchCoordinate,
    Inv,
    Length,
    Node,
    ProductPreset,
    Project,
    Rackings,
    RackingEntry,
    Row,
    Wire,
)

pytestmark = [pytest.mark.integration, pytest.mark.regression]


def _connector() -> Connector:
    return Connector(size=Wire("10AWG", "Cu"), type="MC4", manufacturer="Staubli")


def _homerun_preset(**overrides) -> ProductPreset:
    """Homerun preset carrying only the wiring common to the homerun tests."""

    preset = ProductPreset(
        name="A",
        product_type="Homerun_Extender",
        branch_count=1,
        branch_lines=[IBEXBranchCoordinate(1, Length("10ft"), Length("10ft"))],
    )
    for key, value in overrides.items():
        setattr(preset, key, value)
    return preset


@pytest.mark.parametrize("gender, gender_text", [("M", "Male"), ("F", "Female")])
def test_mc4_evo2a_connector_uses_square_brackets_for_dust_cap(
    gender: str, gender_text: str
) -> None:
    """MC4-EVO2A 连接器在描述中用方括号标注防尘帽，公母方向由传入值决定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/parts_factory.py``
    生成连接器部件时的两条对外约定：MC4-EVO2A 这一型号的防尘帽要写成方括号形式，
    与其它型号统一使用的圆括号形式区分开；公头或母头由生成阶段传入的公母方向决定，
    并落到导出用的 CAD Parts No. 上。参数化覆盖 Male / Female 两种方向。描述文本与
    CAD Parts No. 都会写入产品导出表的 Parts Reference 与产品工作表，是采购和下游
    出图程序直接读取的内容。

    **2. 必要性（出错时的后果）**
    连接器描述是客户与采购看到的物料说明。若 MC4-EVO2A 的防尘帽退回圆括号写法，
    导出的物料清单与客户约定不符，业务员得手工改表甚至重发文件；若该型号名不再被
    登记为合法连接器类型，创建部件时会直接抛错，整份产品表无法导出。

    **3. 回归背景**
    本用例随 ``34e8018 fix: 修改Dust cap``（2026-08-26）引入，锁定该提交修复的缺陷：
    改动前 MC4-EVO2A 与其它型号一样输出圆括号防尘帽，且该型号在连接器类型表中被登记
    为两个旧名称。该提交统一型号名为 MC4-EVO2A 并把防尘帽改成方括号。文件级
    ``regression`` 标记覆盖本用例。

    **4. 与其他测试的关系**
    ``tests/test_product_models.py`` 的连接器用例只校验模型字段的序列化与厂商自动
    匹配，不检查生成出来的部件描述；整个 ``tests/`` 目录没有第二个用例断言防尘帽写法
    或 MC4-EVO2A 描述。本用例是这条描述格式约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：连接器描述的拼装格式变化（线号/厂商名位置调整、防尘帽标注统一改写）时，
      同步改写期望文本；将来若还有型号需要方括号防尘帽，应扩展这里的参数而不是另建
      用例。
    - 删除：仅当 MC4-EVO2A 型号下线，或连接器描述不再由产品生成阶段产出时。删除前
      应把"导出物料描述必须区分防尘帽写法"这条约定迁移到新的描述来源用例上。
    """

    connector = Connector(
        size=Wire("10AWG", "Cu"),
        type="MC4-EVO2A",
        manufacturer="Staubli",
    )

    part = _make_connect_part([], gender, connector)

    assert part.description == (
        f"10AWG MC4-EVO2A {gender_text}-Staubli [Dust Cap]"
    )


def _walk_connectors(parts: list) -> list:
    """递归收集部件树中的所有连接器部件（含 semi_list 嵌套）。"""
    out = []
    for part in parts:
        if part.category == "Connect":
            out.append(part)
        out += _walk_connectors(getattr(part, "semi_list", []))
    return out


def _project_with_presets(
    project_type: str,
    presets: list[ProductPreset],
    racking_presets: str = "A",
    gap_extenders: list[tuple[str, int]] | None = None,
) -> Project:
    project = Project(
        name="Demo",
        project_type=project_type,
        racking_pitch=Length("10ft"),
        product_presets=presets,
        rackings_list=[
            Rackings(
                name="NW",
                product_presets=racking_presets,
                gap_extenders=gap_extenders or [],
            )
        ],
    )
    inv = Inv(name="INV1")
    node = Node(name="Node1", special_row=3)
    inv.nodes.append(node)
    project.invs.append(inv)
    node.rows.append(
        Row(name="Row1", racking_entries=[RackingEntry(rackings="NW", offset=Length("1ft"))])
    )
    return project


def _ibex_preset(branch_count: int = 3) -> ProductPreset:
    return ProductPreset(
        name="A",
        product_type="IBEX",
        branch_count=branch_count,
        branch_lines=[
            IBEXBranchCoordinate(
                index=i,
                coordinate_positive=Length("10ft"),
                coordinate_negative=Length("10ft"),
            )
            for i in range(1, branch_count + 1)
        ],
        branch_connector=_connector(),
        external_connector=_connector(),
        branch_cu_wire=Wire("10AWG", "Cu"),
        external_cu_wire=Wire("10AWG", "Cu"),
    )


def test_ibex_branch_connector_gender_is_opposite_to_external() -> None:
    """规则 1/2：IBEX 支线连接器（含末端支线）与外部主线连接器公母相反，
    正极支线 Male/外部 Female，负极支线 Female/外部 Male。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 生成 IBEX
    产品时对连接器公母方向的约定：正极产品外部主线连接器为 Female、所有支线连接器
    （含末端支线）为 Male；负极产品整个反过来。规则记在 ``DATA_TYPES.md`` 的
    「连接器公母属性规则」。安装人员按产品两端的公母对接相邻线束，产品导出表的
    CAD Parts No. 列和产品示意图上的公母接头符号都由这一方向决定。

    **2. 必要性（出错时的后果）**
    公母方向写反意味着现场交付的线束两端同为公头或同为母头，相邻产品根本插不上，
    只能返工重做或临时加转接头；示意图也会画错方向，让安装人员按错误图样施工。
    这类错误在成品出厂后才暴露，代价远高于生成阶段拦截。

    **3. 回归背景**
    本文件随 ``5247ad5 fix: 修复外部主线连接器使用错误的问题``（2026-08-24）创建，
    起因是 IBEX 外部主线连接器用错了性别；随后 ``ea4dacd fix: 修复连接器公母头方向``
    （2026-08-24）把正负极支线与外部的方向整体对调，本用例的期望值也一并翻转。两次
    都是连接器方向的真实产品缺陷修复，文件级 ``regression`` 标记覆盖本用例。

    **4. 与其他测试的关系**
    ``tests/test_last_branch_attributes.py`` 检查末端支线的专属线号与保险丝，不看
    公母；``tests/test_product_generation.py`` 的 IBEX 用例覆盖产品合并、铝线切换与
    外部主线导线，均不断言连接器性别；``tests/test_schematics.py`` 只验示意图结构。
    本用例是 IBEX 连接器公母方向的唯一保护。

    **5. 何时更新或删除**
    - 更新：``DATA_TYPES.md`` 中的公母规则变更，或某类支线（如末端支线）改为可单独
      配置性别时，同步改写本用例的期望并补充对应分支。
    - 删除：仅当 IBEX 产品不再由本生成流程产出（例如整体迁移到新生成器）时。删除前
      应把"支线连接器与外部主线连接器公母必须互补"这条约定迁移到新生成器的用例。
    """
    result = ProductGenerationService().build_products(
        _project_with_presets("IBEX", [_ibex_preset()])
    )
    assert len(result.ibex_products) == 2

    for product in result.ibex_products:
        top_connectors = [p for p in product.parts if p.category == "Connect"]
        # 顶层第一个 Connect 部件即外部主线连接器（_make_ibex_external 最先添加）
        external = top_connectors[0]
        expected_external = "Connector Female" if product.polarity == "POS" else "Connector Male"
        expected_branch = "Connector Male" if product.polarity == "POS" else "Connector Female"

        assert external.cad_parts_no == expected_external
        others = [p for p in _walk_connectors(product.parts) if p is not external]
        assert others, "产品应包含支线连接器"
        assert all(p.cad_parts_no == expected_branch for p in others)


def test_gap_extender_is_neg_only_with_male_first_female_last() -> None:
    """规则 5：Gap Extender 仅生成负极产品，第一个连接器 Male、最后一个 Female。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/gap_extender.py`` 的
    对外行为：Gap Extender 只产出负极产品，且两端连接器一公一母——首端用预设中的
    公头、末端用预设中的母头。Gap Extender 的用途是填补两段线束之间的缺口，必须能
    串接进既有的负极回路，因此两端方向是它的核心可用性约定。产品描述里也以
    "M ... F" 的形式向使用者说明这两端。

    **2. 必要性（出错时的后果）**
    若两端同为公头或同为母头，这个产品在现场无法接进缺口，安装人员只能退回或另配
    转接件；若还错误地生成正极产品，会污染只应有负极产品的物料清单，并让现场把
    负极端子接到正极回路。这些都是出厂后才会暴露的装配故障。

    **3. 回归背景**
    本用例随 ``5247ad5 fix: 修复外部主线连接器使用错误的问题``（2026-08-24）创建，
    随后 ``ea4dacd fix: 修复连接器公母头方向``（2026-08-24）把期望改为首端 Male、
    末端 Female。``CHANGELOG.md`` 的 1.7.0 还记录过更早一次「gap extender 两端均
    使用公头连接器」的修复，说明该产品两端方向历史上被反复写错。文件级
    ``regression`` 标记覆盖本用例。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 中涉及 Gap Extender 的用例只断言产品编号与
    导出表头，不检查两端连接器；``tests/`` 目录没有第二个用例断言 Gap Extender 的
    公母或极性。本用例是这两条行为约定（仅负极、首公尾母）的唯一保护。

    **5. 何时更新或删除**
    - 更新：Gap Extender 的预设字段或产品结构变化（例如改为可产出正极、两端性别可
      由用户分别指定）时，同步改写期望；若新增正极变体，应在本用例内扩展而不是只留
      负极分支。
    - 删除：仅当 Gap Extender 产品线被移除或改由其它生成流程产出时。删除前应把
      "缺口产品两端必须一公一母、且只接负极回路"这条约定迁移到新流程的用例。
    """
    ge_preset = ProductPreset(
        name="GA",
        product_type="Gap_Extender",
        connector_male=_connector(),
        connector_female=_connector(),
        cu_wire=Wire("10AWG", "Cu"),
        length=Length("10ft"),
    )
    result = ProductGenerationService().build_products(
        _project_with_presets("IBEX", [ge_preset], racking_presets="", gap_extenders=[("GA", 1)])
    )
    assert len(result.gap_extender_products) == 1
    product = result.gap_extender_products[0]
    assert product.polarity == "NEG"
    connectors = [p for p in product.parts if p.category == "Connect"]
    assert len(connectors) == 2
    assert connectors[0].cad_parts_no == "Connector Male"
    assert connectors[-1].cad_parts_no == "Connector Female"


def test_homerun_connector_gender_matches_ibex_rule() -> None:
    """规则 1/2：Homerun Extender 正极支线 Male/外部 Female，负极支线 Female/外部 Male。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/homerun_extender.py``
    生成 Homerun Extender 产品时的公母方向约定，与 IBEX 一致：正极产品的支线连接器
    为 Male、外部主线连接器为 Female，负极产品相反。除产品实物的 CAD Parts No. 外，
    产品描述也必须以 Male/Female 的形式把两端方向写清楚，供导出表的使用者核对。

    **2. 必要性（出错时的后果）**
    Homerun Extender 是 branch_count=1 的 IBEX 特例，其两端要和 IBEX 产品互补对接。
    方向写错会让同一段线路上相邻两个产品无法插接；描述文字若与实物不符，客户按描述
    备货或核对时会得出错误的搭配结论。对出口或批量订单而言，这是直接导致现场返工的
    产品缺陷。

    **3. 回归背景**
    本用例随 ``ea4dacd fix: 修复连接器公母头方向``（2026-08-24）引入，正是该缺陷的
    回归保护：改动前 Homerun 的正负极连接器方向与 IBEX 规则相反，产品描述里的
    Male/Female 文本也一并写反，该提交把实物方向与描述文本同时纠正。文件级
    ``regression`` 标记覆盖本用例。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 中大量 Homerun 用例覆盖导线合并、标签位置、
    导线编号与分类导出，但没有一条断言连接器公母；``tests/test_schematics.py`` 只
    检查示意图的段落结构；``tests/test_last_branch_attributes.py`` 关注 IBEX 末端
    支线。本用例是 Homerun 连接器公母方向及其描述文本的唯一保护。

    **5. 何时更新或删除**
    - 更新：Homerun 的公母规则调整，或产品描述改为其它表达方向的方式时，同步改写
      描述断言；若描述格式改变，应保留"描述里必须体现两端公母"这一意图。
    - 删除：仅当 Homerun Extender 不再由本生成流程产出时。删除前应把"与 IBEX 同
      规则的互补公母方向"这条约定迁移到新生成流程的用例。
    """
    homerun_preset = _homerun_preset(
        branch_connector=_connector(),
        external_connector=_connector(),
        branch_cu_wire=Wire("10AWG", "Cu"),
        external_cu_wire=Wire("10AWG", "Cu"),
    )
    result = ProductGenerationService().build_products(
        _project_with_presets("IBEX", [homerun_preset])
    )
    assert len(result.homerun_extender_products) == 2

    for product in result.homerun_extender_products:
        top_connectors = [p for p in product.parts if p.category == "Connect"]
        # 顶层第一个 Connect 部件即外部主线连接器（_make_homerun_extender_product 最先添加）
        external = top_connectors[0]
        expected_external = "Connector Female" if product.polarity == "POS" else "Connector Male"
        expected_branch = "Connector Male" if product.polarity == "POS" else "Connector Female"

        assert external.cad_parts_no == expected_external
        others = [p for p in top_connectors if p is not external]
        assert others, "产品应包含支线连接器"
        assert all(p.cad_parts_no == expected_branch for p in others)
        # 描述文本也应体现外部/支线公母（如 "MC4F/ MC4 M"）
        assert product.description.endswith("F/ MC4 M") if product.polarity == "POS" \
            else product.description.endswith("M/ MC4 F")


def test_homerun_branch_connector_uses_external_copper_wire_size() -> None:
    """Homerun Extender 的支线连接器线号跟随外部主线铜线，而非预设里的支线铜线。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/homerun_extender.py``
    的一条线号同步约定：生成支线连接器时使用外部主线铜线的线号，而不是预设中支线
    铜线的线号（``DATA_TYPES.md`` 明确记载"Homerun Extender：生成支线连接器时使用
    external_cu_wire 的线号"）。本用例故意让两处线号不同，以便区分到底跟随了哪一个：
    支线铜线是 12AWG，外部主线铜线是 8AWG。

    **2. 必要性（出错时的后果）**
    连接器是按线径选型的：若按支线铜线的 12AWG 订购连接器，而线束实际走的是 8AWG
    主线，连接器与电缆截面不匹配，现场压接或穿入都会失败，只能换料返工；导出的
    BOM 也会给出错误的连接器规格，让采购订错货。

    **3. 回归背景**
    本用例随 ``a6a7d9f fix: 修复homerun extender的长度计算错误``（2026-08-25）引入。
    该提交整体重构了 Homerun Extender 的长度与线号同步逻辑，此前支线连接器的线号
    没有跟随外部主线铜线。它保护的是这次同步逻辑修正后的行为，文件级 ``regression``
    标记覆盖本用例。

    **4. 与其他测试的关系**
    ``tests/test_product_models.py`` 校验的是 ProductPreset 自身在构造/反序列化时的
    连接器线号同步，属于模型层；本用例校验的是产品生成阶段对支线连接器线号的最终
    取值，属于生成层。``tests/test_product_generation.py`` 的 Homerun 用例关注导线
    编号、合并与标签，不看连接器线号。本用例是生成层这条线号约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：若支线连接器改为跟随别的线号来源（例如新增独立的连接器线号字段），同步
      改写期望，并说明新的取值来源。
    - 删除：仅当支线连接器不再由该生成流程创建时。删除前应把"支线连接器线号跟随
      外部主线铜线"这条约定迁移到新的连接器生成用例。
    """
    homerun_preset = _homerun_preset(
        branch_connector=_connector(),
        branch_cu_wire=Wire("12AWG", "Cu"),
        external_cu_wire=Wire("8AWG", "Cu"),
    )

    result = ProductGenerationService().build_products(
        _project_with_presets("IBEX", [homerun_preset])
    )

    for product in result.homerun_extender_products:
        branch = next(
            part
            for part in reversed(product.parts)
            if part.category == "Connect"
        )
        assert branch.description.startswith("8AWG MC4")


def test_homerun_external_prefix_does_not_trigger_aluminum_switch() -> None:
    """Homerun Extender 的外部铜线前缀不计入铝线阈值判断。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/homerun_extender.py``
    对铝线切换的判定范围：判断是否改用铝线时，只看支线坐标加延长段得到的长度，不含
    whip、到 row head 的铜线以及 trench 延长组成的外部铜线前缀。用例中的前缀约 26
    英尺、而阈值 30 英尺，只有主线段约 10 英尺参与比较，因此产品应保持纯铜；同时因为
    既无保险丝也无铜铝转换，前缀与主线要并成一根以 EP-/EN- 开头的铜延长线。

    **2. 必要性（出错时的后果）**
    若前缀被错误计入阈值，这个产品会被判为需要铝线，凭空插入铜铝转接结构、把整根线
    换成铝线。结果是物料清单多出不需要的转接件、线材成本与重量上升，而且交付的线材
    规格与客户按铜线设计的方案不一致；反之，若该合并的铜线段没有并成一根延长线，
    下游出图程序取不到正确的延长线编号，代表分表无法按约定长度写法生成。

    **3. 回归背景**
    本用例随 ``a6a7d9f fix: 修复homerun extender的长度计算错误``（2026-08-25）引入，
    锁定铝线阈值只按主线长度判断这一修正。随后 ``34eba6a fix: 修复homerun导线材料问题``
    （2026-08-26）修正了 Homerun 的导线材料处理，纯铜的前缀与主线从此合并为一根
    延长线编号的铜线，本用例的导线断言也随之改写为当前形式。文件级 ``regression``
    标记覆盖本用例，两处修复合起来是它保护的完整行为。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 的 ``test_ibex_external_copper_prefix_does_not_trigger_aluminum_switch`` 是同一规则在 IBEX 侧的对照，直接调用外部主线生成逻辑；``tests/test_internal_al_threshold.py`` 覆盖的是内部主线的另一套阈值，与本用例关注的字段不同；``test_homerun_unfused_pure_copper_merges_whip_and_mainline_before_left_label`` 也在直接生成器层面覆盖纯铜合并与编号。本用例的不同点在于走完整的产品生成入口，同时覆盖阈值排除与合并结果。

    **5. 何时更新或删除**
    - 更新：铝线阈值的判定口径变化（例如前缀纳入比较范围、新增别的长度项），或纯铜
      合并策略调整导致导线根数/编号变化时，同步改写断言与说明。
    - 删除：仅当 Homerun Extender 的铝线切换逻辑改由其它模块负责时。删除前应把
      "外部铜线前缀不参与铝线阈值"这条约定迁移到新逻辑的用例。
    """
    homerun_preset = _homerun_preset(
        external_cu_wire=Wire("10AWG", "Cu"),
        external_al_wire=Wire("6AWG", "Al"),
        external_al_threshold=Length("30ft"),
        external_cu_length_to_row_head=Length("3ft"),
        external_extension_trench_length=Length("2ft"),
        branch_second_cual_suffix=Length("2ft"),
    )

    result = ProductGenerationService().build_products(
        _project_with_presets("IBEX", [homerun_preset])
    )

    for product in result.homerun_extender_products:
        wires = [part for part in product.parts if part.category == "Wire"]
        # Helper layout: 20ft pitch distance + 1ft offset, plus 3ft row-head
        # and 2ft trench. The 26ft prefix remains excluded from the aluminum
        # threshold; coordinate + extender is only 10ft, below 30ft. Because
        # this product has neither a fuse nor Cu-Al conversion, the 26ft
        # prefix and 10ft mainline are emitted as one EP/EN copper wire.
        assert not product.uses_aluminum_wire
        assert [wire.description.rsplit(" ", 1)[-1] for wire in wires] == ["Cu"]
        assert [wire.length for wire in wires] == [36.0]
        expected_prefix = "EP-" if product.polarity == "POS" else "EN-"
        assert wires[0].code.startswith(expected_prefix)


def test_lynx_branch_connector_opposite_to_ibex_external() -> None:
    """规则 3：LYNX 支线连接器与相连 IBEX 同极性产品的外部主线连接器相反。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/lynx.py`` 生成 LYNX
    产品支线连接器时的公母约定：每条支线的连接器取与之相连的 IBEX 同极性产品外部
    主线连接器的相反方向，即正极支线为 Male、负极支线为 Female（``DATA_TYPES.md``
    的「连接器公母属性规则」第 3 条）。LYNX 注塑件把多条 IBEX 支线汇集到一起，
    支线连接器必须与 IBEX 相应极性的外部连接器对插。

    **2. 必要性（出错时的后果）**
    若 LYNX 支线连接器与 IBEX 外部连接器同向，汇集时两端的公母对不上，整组支线
    无法插入注塑件，现场只能返工；由于 LYNX 产品通常承载多条支线，一处方向错误会
    同时影响多路连接，返工量与误期风险都更大。

    **3. 回归背景**
    本文件随 ``5247ad5 fix: 修复外部主线连接器使用错误的问题``（2026-08-24）创建，
    随后 ``ea4dacd fix: 修复连接器公母头方向``（2026-08-24）把 LYNX 支线方向随其它
    产品一起纠正，本用例的期望值也由旧方向翻转为现在的结果。文件级 ``regression``
    标记覆盖本用例。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 的 LYNX 用例覆盖主线段、标签与分类导出，
    不断言支线连接器公母；``tests/test_schematics.py`` 只检查示意图结构。本用例是
    LYNX 支线连接器公母方向的唯一保护，且它是这里唯一一个通过完整项目继承链
    （项目 → 逆变器 → 节点）触发 LYNX 支线生成的公母用例。

    **5. 何时更新或删除**
    - 更新：LYNX 与 IBEX 的对插关系或公母规则变化时，同步改写期望；若 LYNX 支线
      改为按注入的 IBEX 预设逐条决定方向，应扩展本用例覆盖不同预设组合。
    - 删除：仅当 LYNX 产品不再由本生成流程产出时。删除前应把"LYNX 支线连接器与
      相连 IBEX 外部连接器公母必须互补"这条约定迁移到新流程的用例。
    """
    lynx_preset = ProductPreset(
        name="LA",
        product_type="LYNX",
        branch_cu_wire=Wire("10AWG", "Cu"),
        branch_al_wire=Wire("none", "Al"),
        external_connector=_connector(),
    )
    # LYNX preset 通过 Project → Inv → Node 继承链引用；
    # special_row=0 使 slot 覆盖 Row1，从而生成含支线连接器的注塑件
    project = _project_with_presets("LYNX", [_ibex_preset(), lynx_preset])
    project.lynx_preset = "LA"
    project.invs[0].nodes[0].special_row = 0
    result = ProductGenerationService().build_products(project)
    assert len(result.lynx_products) == 2

    for product in result.lynx_products:
        connectors = _walk_connectors(product.parts)
        assert connectors, "LYNX 产品应包含支线连接器"
        expected = "Connector Male" if product.polarity == "POS" else "Connector Female"
        assert all(p.cad_parts_no == expected for p in connectors)
