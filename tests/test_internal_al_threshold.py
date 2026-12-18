"""内部主线（Internal Mainline）铜铝转接阈值 internal_al_threshold 测试。

覆盖：
- ProductPreset 新字段的默认值、序列化往返，以及旧存档（缺少该键）回退到
  该预设 external_al_threshold 的迁移行为；
- 产品生成中内部主线是否采用铜铝转接由 internal_al_threshold 独立决定，
  不再受 external_al_threshold 影响（反之亦然）；
- 压降计算中 Internal Mainline 段使用同一阈值，与产品生成保持一致。
"""

import pytest

from conftest import wire_cu as _cu
from support_factories import project_with_rows

from count_and_design.application.product_generation import ProductGenerationService
from count_and_design.application.product_generation.ibex import (
    _make_ibex_external,
    _make_ibex_internal,
)
from count_and_design.application.voltage_drop import VoltageDropService
from count_and_design.models import (
    AssembledProduct,
    IBEXBranchCoordinate,
    Length,
    ProductPreset,
    Project,
    RackingEntry,
    Row,
    Wire,
)

pytestmark = pytest.mark.integration


def _three_branch_preset(**overrides) -> ProductPreset:
    """三条支线的 IBEX 预设：内部主线 B1->B2 的正负跨度为 10ft。"""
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
        internal_al_wire=Wire("6AWG", "Al"),
        branch_length_positive=Length("0ft"),
        branch_length_negative=Length("0ft"),
        external_cu_length_to_row_head=Length("0ft"),
    )
    for key, value in overrides.items():
        setattr(preset, key, value)
    return preset


def _has_al_wire(product: AssembledProduct) -> bool:
    return any(
        part.category == "Wire" and part.description.endswith("Al")
        for part in product.parts
    )


def _flatten_parts(parts) -> list:
    """递归展开半成品（semi_list）以收集所有部件。"""
    flattened: list = []
    for part in parts:
        flattened.append(part)
        if part.semi_list:
            flattened.extend(_flatten_parts(part.semi_list))
    return flattened


# ---------------------------------------------------------------------------
# 模型层
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_internal_al_threshold_defaults_to_100ft() -> None:
    """新建产品预设时，内部主线铜铝转接阈值必须自带 100ft 默认值。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 中 ``ProductPreset`` 的
    默认构造行为：用户新建一个产品预设、没有碰过内部主线阈值时，该预设的
    ``internal_al_threshold`` 应当是 100ft。这是界面、存档与产品生成共同依赖的
    基线值，界面首次打开某个预设时也按它回显。

    **2. 必要性（出错时的后果）**
    这个默认值决定"多长的内部主线跨接才从铜换成铝"。默认值偏小，用户什么都没改
    的新预设就可能在很短的主线段上默认用铝，选材与压降结果偏离预期；默认值偏大
    或为空，长跨接永远用铜，材料成本上升，而用户会以为自己用的是系统推荐值。
    它与外部主线阈值保持同一默认，用户才能预期两条主线从同一起点开始调整。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。
    该提交新增了这一参数；在此之前内部主线没有自己的阈值，只能跟随外部主线阈值。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py`` 的
    ``test_internal_al_threshold_is_editable_and_exposed_in_state`` 也断言界面
    初始回显为 100ft，但那走的是界面状态通道；``tests/test_product_models.py``
    覆盖预设整体的序列化字段。本用例是唯一在模型层直接锁定该字段默认值的用例。

    **5. 何时更新或删除**
    - 更新：默认转接长度调整时同步改写期望值；若默认值改为随产品类型变化，应改为
      按类型参数化。
    - 删除：仅当该阈值被移除、或不再有独立默认值（例如并入外部阈值统一承担）时。
      删除前要把"新建预设的内部主线阈值基线"这条约定迁移到替代参数的用例。
    """
    assert ProductPreset(name="A").internal_al_threshold == Length("100ft")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("external_al_threshold", "internal_al_threshold"),
    [
        (Length("1ft"), Length("50ft")),
        # 原 round-trip 用例：external 取默认值，internal 独立写入并读回。
        (Length("100ft"), Length("25ft")),
    ],
)
def test_explicit_internal_al_threshold_is_not_overridden_by_external(
    external_al_threshold: Length, internal_al_threshold: Length
) -> None:
    """显式设置的内部主线阈值在存档往返后必须原样读回，不被外部阈值覆盖。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 中产品预设的存档读写约定：
    用户分别为外部主线和内部主线设定不同阈值后，保存再打开，两个值都必须保持用户
    所设。参数化覆盖外部阈值取非默认值（1ft）与默认值（100ft）两种组合，确保不论
    外部阈值是多少，内部阈值都不会被它顶掉。

    **2. 必要性（出错时的后果）**
    用户可以对两条主线分别设阈值（例如外部段很短就转铝、内部跨接要很长才转铝）。
    如果读回时内部阈值被同预设的外部阈值覆盖，用户重新打开项目后设置被悄悄改写，
    内部主线的选材、线号与压降和保存前不一致，而界面显示的仍是用户以为保存的值，
    极难察觉，可能直接按错误材料施工。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。
    该提交让内部阈值成为可独立保存与读回的字段，修的是此前内部主线只能沿用外部
    阈值的耦合问题；``tests/AUDIT-tests.md`` 也记录本条并入了原先单列的往返用例。

    **4. 与其他测试的关系**
    ``tests/test_viewmodels.py`` 的
    ``test_internal_al_threshold_is_editable_and_exposed_in_state`` 覆盖界面编辑
    通道；``tests/test_product_models.py`` 覆盖预设字段的通用序列化。
    本用例是唯一保护"内部阈值在存档往返中不被外部阈值覆盖"的用例。

    **5. 何时更新或删除**
    - 更新：预设的存档键名或阈值语义变化时同步改写；若新增第三条主线的阈值，应把
      本用例扩展为多阈值参数化，而不是另建重复用例。
    - 删除：仅当内部与外部阈值被合并为同一参数时。删除前要把"每个主线的转接阈值
      独立保存、互不覆盖"的约定迁移到合并后的参数用例。
    """
    preset = _three_branch_preset(
        external_al_threshold=external_al_threshold,
        internal_al_threshold=internal_al_threshold,
    )
    loaded = ProductPreset.from_dict(preset.to_dict())
    assert loaded.external_al_threshold == external_al_threshold
    assert loaded.internal_al_threshold == internal_al_threshold


@pytest.mark.unit
@pytest.mark.parametrize(
    ("external_al_threshold", "expected_external", "expected_internal"),
    [
        # 旧存档保留了非默认 external：internal 必须回退到该 external。
        (Length("30ft"), Length("30ft"), Length("30ft")),
        # external 也缺失：两者都取默认 100ft。
        (None, Length("100ft"), Length("100ft")),
    ],
)
def test_legacy_preset_dict_falls_back_to_external_al_threshold(
    external_al_threshold: Length | None,
    expected_external: Length,
    expected_internal: Length,
) -> None:
    """缺少内部阈值键的旧预设存档必须回退到该预设的外部阈值，两者都缺失时才用默认值。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 对旧存档的兼容读取：升级前
    保存的项目没有内部主线阈值这个键，加载时要按"内部主线复用外部主线阈值"的旧规则
    取值，而不是直接跳到新默认值。参数化覆盖"外部阈值存在（30ft）"与"外部阈值也缺失"
    两种存档形态。

    **2. 必要性（出错时的后果）**
    老项目的内部主线材料是按外部阈值选出来的。升级后若旧存档被读成默认 100ft，内部
    主线选材会在用户没改任何设置的情况下改变：原本转铝的长跨接变成纯铜（或反之），
    图纸线号、下料清单与压降报告都与升级前不一致，用户会以为升级改坏了自己的工程。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。该提交
    在引入独立阈值的同时显式加入了对旧存档的回退读取；``tests/AUDIT-tests.md`` 记录
    本条并入了原先单列的"两个阈值都缺失时用默认值"用例。

    **4. 与其他测试的关系**
    ``test_legacy_project_file_keeps_previous_internal_mainline_behavior`` 是同一回退
    的端到端版本（经 Project 存档再跑产品生成）；
    ``test_explicit_internal_al_threshold_is_not_overridden_by_external`` 覆盖的是键
    存在时的往返。本用例是预设字典层面旧存档回退的直接保护。

    **5. 何时更新或删除**
    - 更新：回退规则改变（例如旧存档改为读新默认值而非跟随外部阈值）时同步改写；若将来
      再拆分出更多阈值，应把回退矩阵补进本用例的参数化。
    - 删除：仅当不再需要兼容没有该键的旧存档时。删除前要把"旧存档内部主线沿用外部阈值"
      这条兼容约定迁移到存档迁移说明或迁移用例中。
    """
    preset = _three_branch_preset()
    if external_al_threshold is not None:
        preset.external_al_threshold = external_al_threshold
    data = preset.to_dict()
    data.pop("internal_al_threshold")
    if external_al_threshold is None:
        data.pop("external_al_threshold")

    loaded = ProductPreset.from_dict(data)

    assert loaded.external_al_threshold == expected_external
    # 旧存档没有该键：保持“内部主线复用外部阈值”的升级前行为。
    assert loaded.internal_al_threshold == expected_internal


@pytest.mark.unit
def test_legacy_fallback_clones_threshold_instead_of_sharing_instance() -> None:
    """旧存档回退得到的内部阈值必须是独立对象，编辑它不得改动外部阈值。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 在旧存档回退时对可变长度值的
    复制行为：回退出来的内部阈值与同预设的外部阈值不能是同一个对象，用户随后编辑内部
    阈值时外部阈值保持不变。

    **2. 必要性（出错时的后果）**
    长度值在界面编辑时是就地改写的。如果回退时两条主线共享同一个对象，用户在界面上把
    内部主线阈值改小，会连带把外部主线阈值也改小：一个通道的设置悄悄改掉了另一个通道，
    外部主线选材、线号与压降随之变化，而用户只看到自己改的那一个字段，很难察觉。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。该提交
    为回退专门引入了独立副本构造，本用例锁定"回退必须复制而非共享"这一修复细节。

    **4. 与其他测试的关系**
    同文件其余用例只校验阈值的数值，不校验对象是否共享；整个 ``tests/`` 目录内没有第二
    个用例覆盖该可变值的共享问题。本用例是"回退不得共享可变长度实例"的唯一保护。

    **5. 何时更新或删除**
    - 更新：回退实现或长度值可变性改变时同步调整。
    - 删除：仅当旧存档回退逻辑整体移除时；若长度类型改为不可变值对象，"共享会互相改写"
      的担忧消失，可在确认无其它共享路径后删除，并在删除说明中记录长度已不可变。
    """
    preset = _three_branch_preset(external_al_threshold=Length("30ft"))
    data = preset.to_dict()
    data.pop("internal_al_threshold")

    loaded = ProductPreset.from_dict(data)
    assert loaded.internal_al_threshold is not loaded.external_al_threshold

    # Length 是可变对象：编辑内部阈值不得改写外部阈值。
    loaded.internal_al_threshold.set_length_str("5ft")
    assert loaded.external_al_threshold == Length("30ft")
    assert loaded.internal_al_threshold == Length("5ft")


@pytest.mark.integration
def test_legacy_project_file_keeps_previous_internal_mainline_behavior() -> None:
    """旧项目文件（无 internal_al_threshold 键）加载后内部主线输出不变。

    升级前内部主线复用 external_al_threshold；预设只把外部阈值设为 1ft 时，
    旧文件必须在迁移后仍然生成铝制内部主线（末端支线铝线未配置，因此产品中
    出现的铝线只能来自内部主线）。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 的旧存档回退与
    ``src/count_and_design/application/product_generation/ibex.py`` 的内部主线生成在
    完整流程中的配合：项目文件经 Project 加载后，预设的内部阈值应回退为外部阈值
    （1ft），随后跑完整的产品生成，内部主线仍应产出铝线。由于该预设没有配置末端支线
    铝线，产品中出现的铝线只能来自内部主线，这也锁定了铝线的来源。

    **2. 必要性（出错时的后果）**
    升级后用户打开旧项目重新出图，内部主线的材料不能变。若这条链路断开（回退没生效，
    或生成侧没有用回退后的值），旧项目会从铝制内部主线变成纯铜，图纸线号、下料清单与
    压降报告都与升级前不一致，用户会以为自己的工程在升级中被改坏。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。该提交
    在引入独立阈值的同时保证旧存档仍按"内部主线复用外部阈值"输出，本用例是其端到端验证。

    **4. 与其他测试的关系**
    ``test_legacy_preset_dict_falls_back_to_external_al_threshold`` 只校验预设字典层面
    的回退数值；``tests/test_product_generation.py`` 覆盖的是外部主线的铝切换与合并规则，
    不涉及内部主线阈值。本用例是唯一把"旧存档回退"与"内部主线实际产出铝线"连起来验证
    的端到端用例，保护的是下游输出。

    **5. 何时更新或删除**
    - 更新：旧存档兼容策略或内部主线生成规则变化时同步改写；若产品结构不再允许未配置
      末端支线铝线，应改用别的方式唯一确定铝线来源。
    - 删除：仅当不再需要兼容没有该键的旧项目文件时。删除前要把"旧项目升级后内部主线
      输出不变"这条约定迁移到存档迁移的专项用例。
    """
    preset = _three_branch_preset(external_al_threshold=Length("1ft"))
    project = _project(
        [preset], [Row("Row1", [RackingEntry("R", Length("0ft"))])]
    )
    data = project.to_dict()
    data["product_presets"][0].pop("internal_al_threshold")

    loaded = Project.from_dict(data)
    assert loaded.product_presets[0].internal_al_threshold == Length("1ft")

    result = ProductGenerationService().build_products(loaded)
    positive = next(p for p in result.ibex_products if p.polarity == "POS")
    assert any(
        part.category == "Wire" and part.description.endswith("Al")
        for part in _flatten_parts(positive.parts)
    )


# ---------------------------------------------------------------------------
# 产品生成：内部主线
# ---------------------------------------------------------------------------


def _internal_parts(preset: ProductPreset) -> tuple[AssembledProduct, AssembledProduct]:
    positive = AssembledProduct(polarity="POS")
    negative = AssembledProduct(polarity="NEG")
    _make_ibex_internal(
        [], preset, positive, negative, preset.branch_lines[0], preset.branch_lines[1]
    )
    return positive, negative


@pytest.mark.integration
def test_internal_mainline_uses_aluminum_at_or_above_threshold() -> None:
    """内部主线跨度达到或超过阈值时，正负极都必须采用铜铝转接并成对出现转接件。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 中内部主线的
    生成规则：相邻两条支线的坐标跨度达到预设的内部主线阈值时（本例跨度 10ft、阈值
    10ft），正极与负极产品都应标记使用铝线、都包含铝制导线，并且铜铝转接件成对出现
    （进出铝段各一）。阈值是"大于等于即触发"。

    **2. 必要性（出错时的后果）**
    压降计算按同一阈值判断内部主线是否用铝。若生成侧漏掉转接（达到阈值仍给纯铜），
    产品清单与压降报告会互相矛盾：报告按铝线的电阻算出更低的压降，图纸与下料却按铜线
    给出长度和接头，用户按错误材料施工后实际压降与验收结论都不可信。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。该提交
    把内部主线的选材判断从外部阈值改为自己的内部阈值，本用例锁定改进后的触发规则。

    **4. 与其他测试的关系**
    ``test_internal_mainline_stays_copper_below_threshold`` 是同一边界的下侧；
    ``tests/test_product_generation.py`` 的
    ``test_ibex_external_copper_prefix_does_not_trigger_aluminum_switch`` 覆盖外部主线；
    ``tests/test_last_branch_attributes.py`` 覆盖末端支线阈值。本用例是唯一直接验证
    内部主线达到阈值即转接的用例。

    **5. 何时更新或删除**
    - 更新：阈值比较规则（改为严格大于）或内部主线转接的产品结构变化时同步改写；新增
      转接件种类时应补充相应约定，而不是另建重复用例。
    - 删除：仅当内部主线不再有铜铝转接概念时。删除前要把"达到阈值即用铝并成对转接"
      这条约定迁移到替代的选材用例。
    """
    preset = _three_branch_preset(internal_al_threshold=Length("10ft"))

    positive, negative = _internal_parts(preset)

    for product in (positive, negative):
        assert product.uses_aluminum_wire
        assert _has_al_wire(product)
        # 铜铝转接器成对出现
        assert sum(part.category == "AC" for part in product.parts) == 2


@pytest.mark.integration
def test_internal_mainline_stays_copper_below_threshold() -> None:
    """内部主线跨度低于阈值时必须保持纯铜，不出现铝线或转接件，导线长度等于跨度。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 内部主线生成
    的下侧边界：跨度 10ft、阈值 11ft 时，正负极都应保持纯铜，既不能标记用铝、也不能
    混入铝制导线或铜铝转接件，且这段导线的长度应等于支线坐标跨度。

    **2. 必要性（出错时的后果）**
    阈值以下误转铝会让下料清单多出铝线与多余的铜铝接头，用户按错误的材料清单采购与
    施工，成本上升；同时产品材料与压降计算（按铜算）不一致，报告的压降与实物不符。
    长度若被转接前缀/后缀改写，图纸上的切割长度也会错。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。

    **4. 与其他测试的关系**
    与 ``test_internal_mainline_uses_aluminum_at_or_above_threshold`` 互为阈值边界；
    ``tests/test_product_generation.py`` 的
    ``test_ibex_external_copper_prefix_does_not_trigger_aluminum_switch`` 是外部主线的
    同型对照。本用例是内部主线"阈值以下不转接且长度不变"的唯一保护。

    **5. 何时更新或删除**
    - 更新：阈值比较规则、转接前缀/后缀长度语义或纯铜段长度算法变化时同步改写。
    - 删除：仅当内部主线不再按长度阈值选材时。删除前要把"低于阈值保持纯铜且长度等于
      跨度"的约定迁移到替代用例。
    """
    preset = _three_branch_preset(internal_al_threshold=Length("11ft"))

    positive, negative = _internal_parts(preset)

    for product in (positive, negative):
        assert not product.uses_aluminum_wire
        assert not _has_al_wire(product)
        assert not any(part.category == "AC" for part in product.parts)
        wires = [part for part in product.parts if part.category == "Wire"]
        assert [part.length for part in wires] == [pytest.approx(10.0)]


@pytest.mark.integration
def test_external_threshold_does_not_affect_internal_mainline() -> None:
    """内部主线只认 internal_al_threshold：外部阈值很小也不转接。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 中内部主线
    选材的独立性：内部阈值设为 100ft 时，即使外部主线阈值小到 1ft，内部主线也不得
    转铝。外部阈值只用于外部主线的判断。

    **2. 必要性（出错时的后果）**
    用户把外部主线的转接阈值调小，本意只是让外部段更早转铝。如果内部主线也跟着转铝，
    这个改动会连带动到内部主线的材料与压降，用户无法分别控制两条主线，下料清单被意外
    改变且难以归因。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）；该提交
    修复的正是内部主线误用外部阈值这一耦合缺陷。

    **4. 与其他测试的关系**
    与 ``test_internal_threshold_does_not_affect_external_mainline`` 构成双向独立性；
    下游压降层的对应保护是 ``test_voltage_drop_internal_mainline_ignores_external_threshold``。
    本用例是生成层"外部阈值不影响内部主线"的唯一保护。

    **5. 何时更新或删除**
    - 更新：两条主线的阈值是否合并、或新增第三条主线阈值时同步调整。
    - 删除：仅当内部与外部主线共用同一阈值时。删除前要把"两个阈值互不影响"的约定迁移
      到合并后的用例。
    """
    preset = _three_branch_preset(
        external_al_threshold=Length("1ft"),
        internal_al_threshold=Length("100ft"),
    )

    positive, negative = _internal_parts(preset)

    for product in (positive, negative):
        assert not product.uses_aluminum_wire
        assert not _has_al_wire(product)


@pytest.mark.integration
def test_internal_threshold_does_not_affect_external_mainline() -> None:
    """反向独立性：内部阈值很小，外部主线仍按 external_al_threshold 保持纯铜。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 中外部主线
    生成的独立性：外部阈值保持 100ft 时，即使内部阈值设为 0ft，外部主线也不得转铝。
    本例通过完整的外部主线生成入口验证。

    **2. 必要性（出错时的后果）**
    用户把内部阈值调到很小（例如 0ft）本意是让内部跨接更容易用铝。如果外部主线也被
    带动转铝，外部段的材料、线号与压降会在用户没碰外部设置的情况下改变，用户难以定位
    原因，下料与施工都可能按错误材料进行。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17），与
    ``test_external_threshold_does_not_affect_internal_mainline`` 共同锁定修复后的双向独立。

    **4. 与其他测试的关系**
    与 ``test_external_threshold_does_not_affect_internal_mainline`` 互为反向；
    ``tests/test_product_generation.py`` 与 ``tests/test_connector_gender.py`` 覆盖外部
    主线在其它条件下的选材，但不与内部阈值联动。本用例是"内部阈值不影响外部主线"在
    生成层的保护。

    **5. 何时更新或删除**
    - 更新：外部主线阈值语义变化或新增主线阈值时同步调整。
    - 删除：仅当两条主线合并阈值时。删除前要把"内部阈值不改动外部主线选材"的约定迁移
      到合并后的用例。
    """
    preset = _three_branch_preset(
        external_al_threshold=Length("100ft"),
        internal_al_threshold=Length("0ft"),
        external_al_wire=Wire("6AWG", "Al"),
    )
    positive = AssembledProduct(polarity="POS")
    negative = AssembledProduct(polarity="NEG")

    _make_ibex_external(
        [],
        preset,
        whip_length=Length("0ft"),
        extender_length=Length("0ft"),
        pos_product=positive,
        neg_product=negative,
    )

    for product in (positive, negative):
        assert not product.uses_aluminum_wire
        assert not _has_al_wire(product)


@pytest.mark.integration
def test_internal_mainline_aluminum_is_decided_per_polarity() -> None:
    """内部主线是否用铝按正负极各自的坐标跨度独立决定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 内部主线生成
    中的正负极分开判断：正极跨度为 10ft、负极跨度为 30ft、阈值 20ft 时，正极保持纯铜、
    负极采用铝线。实现不应以单一极性（或任一侧）的结果代替另一侧。

    **2. 必要性（出错时的后果）**
    实际支线的正负极坐标常常不对称，两侧长度差可能很大。若按同一极性决定，短的一侧会
    被强行用铝（多花钱且接头多余），或长的一侧该用铝却用铜（载流量与压降不达标），
    实物接线与压降报告都对不上。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。

    **4. 与其他测试的关系**
    ``tests/test_last_branch_attributes.py`` 覆盖末端支线正负极分别判定阈值；
    ``test_internal_mainline_uses_aluminum_at_or_above_threshold`` 用的是正负对称跨度，
    无法暴露"按单侧决定"的问题。本用例是内部主线正负极独立判定的唯一保护。

    **5. 何时更新或删除**
    - 更新：支线坐标语义或正负极判定规则变化时同步改写期望。
    - 删除：仅当内部主线不再区分正负极时。删除前要把"正负极各自按自己的跨度判断选材"
      的约定迁移到替代用例。
    """
    preset = _three_branch_preset(
        branch_lines=[
            IBEXBranchCoordinate(1, Length("0ft"), Length("0ft")),
            IBEXBranchCoordinate(2, Length("10ft"), Length("30ft")),
            IBEXBranchCoordinate(3, Length("40ft"), Length("50ft")),
        ],
        internal_al_threshold=Length("20ft"),
    )
    positive = AssembledProduct(polarity="POS")
    negative = AssembledProduct(polarity="NEG")

    _make_ibex_internal(
        [], preset, positive, negative, preset.branch_lines[0], preset.branch_lines[1]
    )

    assert not positive.uses_aluminum_wire
    assert negative.uses_aluminum_wire
    assert not _has_al_wire(positive)
    assert _has_al_wire(negative)


# ---------------------------------------------------------------------------
# 压降计算
# ---------------------------------------------------------------------------


def _project(presets: list[ProductPreset], rows: list[Row]) -> Project:
    return project_with_rows(presets, rows, name="Internal Al Threshold Test")


def _segments_by_role(preset: ProductPreset, role_prefix: str):
    project = _project(
        [preset], [Row("Row1", [RackingEntry("R", Length("0ft"))])]
    )
    report = VoltageDropService().calculate(project)
    assert not [issue for issue in report.issues if issue.code == "missing_resistance"]
    return [s for s in report.segments if s.role.startswith(role_prefix)]


@pytest.mark.integration
def test_voltage_drop_internal_mainline_uses_internal_threshold() -> None:
    """压降计算中内部主线必须按 internal_al_threshold 选材：达到阈值时铜铝段同时出现。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 中内部主线压降段
    的划分与选材：跨度 10ft、阈值 10ft 时，内部主线应同时出现铜段与铝段，铝段的线规为
    预设的内部铝线线规（本例 6AWG），并且报告中不出现缺失电阻数据的告警。

    **2. 必要性（出错时的后果）**
    压降报告与产品清单必须用同一阈值选材。若压降仍按纯铜或按外部阈值计算，报告里的材料、
    线号与压降值会和图纸、下料清单对不上；用户据此判断某段压降是否合格、是否需要加粗
    线径时会得出错误结论，现场线径也可能选错。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。该提交
    同步把压降计算的内部主线判断从外部阈值改为内部阈值。

    **4. 与其他测试的关系**
    ``tests/test_voltage_drop.py`` 覆盖 IBEX 分段角色划分、末端支线与逐段电流；
    ``test_internal_mainline_uses_aluminum_at_or_above_threshold`` 覆盖产品生成侧。
    本用例是内部阈值在压降层被采用的唯一保护。

    **5. 何时更新或删除**
    - 更新：内部主线压降分段方式或铝线线规来源变化时同步改写。
    - 删除：仅当压降不再对内部主线单独分段选材时。删除前要把"压降内部主线与产品生成
      用同一阈值选材"的约定迁移到替代用例。
    """
    preset = _three_branch_preset(internal_al_threshold=Length("10ft"))

    segments = _segments_by_role(preset, "Internal Mainline")

    assert segments
    assert {segment.material for segment in segments} == {"Cu", "Al"}
    assert {
        segment.wire_size for segment in segments if segment.material == "Al"
    } == {"6AWG"}


@pytest.mark.integration
def test_voltage_drop_internal_mainline_ignores_external_threshold() -> None:
    """压降计算中内部主线不得受外部阈值影响：外部阈值很小、内部阈值很大时全为铜。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 内部主线压降段
    选材的独立性：外部阈值 1ft、内部阈值 100ft 时，内部主线压降段应全为铜，外部阈值
    不参与内部主线的判断。

    **2. 必要性（出错时的后果）**
    用户调小外部阈值只为改变外部段。若内部主线压降段跟着转铝，报告中的内部主线材料、
    线号与压降都会偏离实际图纸，用户按报告判断压降合格与否会出错。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。

    **4. 与其他测试的关系**
    与 ``test_voltage_drop_internal_mainline_uses_internal_threshold`` 互为阈值边界；
    生成层的对应保护是 ``test_external_threshold_does_not_affect_internal_mainline``。
    本用例是压降层"外部阈值不影响内部主线"的保护。

    **5. 何时更新或删除**
    - 更新：阈值合并或新增主线阈值时同步调整。
    - 删除：仅当内部与外部主线共用阈值时。删除前要把"两个阈值在压降层互不影响"的约定
      迁移到合并后的用例。
    """
    preset = _three_branch_preset(
        external_al_threshold=Length("1ft"),
        internal_al_threshold=Length("100ft"),
    )

    segments = _segments_by_role(preset, "Internal Mainline")

    assert segments
    assert {segment.material for segment in segments} == {"Cu"}


@pytest.mark.integration
def test_voltage_drop_external_mainline_ignores_internal_threshold() -> None:
    """压降计算中外部主线不得受内部阈值影响，同时内部主线仍按内部阈值转铝。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/voltage_drop/service.py`` 中反向的独立性，
    并同时锁定两条主线各走各的判断：内部阈值 0ft、外部阈值 100ft、外部主线配置了铝线
    且外部前缀非零时，内部主线应出现铜段与铝段，而外部主线保持纯铜。

    **2. 必要性（出错时的后果）**
    用户把内部阈值调到 0ft 让内部跨接都用铝，不应影响外部主线；否则外部段的材料、线号
    与压降被意外改变，报告与图纸不一致，用户按错误线径施工会有载流量与压降风险。

    **3. 回归背景**
    回归用例，锁定 ``ca531a5``「fix: 添加内部主线铜铝转接阈值」（2026-09-17）。

    **4. 与其他测试的关系**
    与 ``test_voltage_drop_internal_mainline_ignores_external_threshold`` 互为反向；
    ``tests/test_voltage_drop.py`` 与 ``tests/test_product_generation.py`` 覆盖外部主线
    在其它条件下的选材。本用例是"内部阈值不改动外部主线压降选材"的保护。

    **5. 何时更新或删除**
    - 更新：外部主线阈值语义或前缀长度字段变化时同步调整。
    - 删除：仅当两条主线合并阈值时。删除前要把"内部阈值不改动外部主线"的约定迁移到
      合并后的用例。
    """
    preset = _three_branch_preset(
        external_al_wire=Wire("6AWG", "Al"),
        external_al_threshold=Length("100ft"),
        internal_al_threshold=Length("0ft"),
        # 非零外部前缀，确保外部主线确实产生压降段。
        external_cu_length_to_row_head=Length("5ft"),
    )

    internal = _segments_by_role(preset, "Internal Mainline")
    external = _segments_by_role(preset, "External Mainline")

    assert internal and external
    assert {segment.material for segment in internal} == {"Cu", "Al"}
    assert {segment.material for segment in external} == {"Cu"}
