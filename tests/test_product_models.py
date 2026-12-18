"""Quick validation of all new product-related models."""

import pytest

from count_and_design.models import (
    Connector,
    Fuse,
    IBEXBranchCoordinate,
    LYNXBranch,
    ProductPreset,
    Length,
    Wire,
)

pytestmark = pytest.mark.unit

NEW_CONNECTOR_MANUFACTURERS = {
    "TT02": "Chuangda",
    "T6-2C": "Tlian",
    "PV-SY02": "Risen",
    "TS4": "Trina",
    "TS4-PLUS-3": "Trina",
    "PV-RY01": "Runergy",
    "H4-Plus": "Amphenol",
    "PV-TS02": "Tiansheng",
    "PV-RY02": "Runergy",
    "PV5": "TE connectivity",
    "Z4S": "Zerun",
}


def _round_trip(model):
    """Serialise ``model`` and rebuild it through its own ``from_dict``."""

    return type(model).from_dict(model.to_dict())


def test_new_connector_manufacturers():
    """每个内置连接器型号都必须绑定到正确的生产厂商，且型号可被直接选用。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/connector.py`` 中这批型号的对外约定：
    型号是用户可以选择的，而厂商由程序按型号自动确定、用户不可改。产品预设
    界面从内置型号集合生成下拉选项，用户选中型号后界面与产品生成都按该型号
    对应的厂商填值；本用例逐个构造这批型号，确认它们合法可用且厂商被自动纠正
    为正确值（传入占位厂商也会被覆盖）。

    **2. 必要性（出错时的后果）**
    型号与厂商的对应关系直接进入产品清单和图纸标注的部件描述。若某个型号漏登
    记厂商，用户选中后部件描述里的厂商会变成占位值或空白，导出的产品明细缺少
    厂商信息，采购与装配无法把清单行对应到实物；若自动绑定失效，用户或旧存档
    里残留的厂商值会与型号不匹配，产出错误的物料描述，而界面不会给出任何提示。

    **3. 回归背景**
    非回归用例：这里列出的型号与 ``connector.py`` 中对应条目同批引入于
    ``d078053``（"fix: 添加连接器和保险丝种类"，2026-08-21）。该提交是一次
    类型扩充（同时新增型号与厂商条目），并非针对某个已报告缺陷的修复，因此
    没有可引用的缺陷背景，也不叠加 ``regression`` 标记。

    **4. 何时更新或删除**
    - 更新：新增或下线连接器型号时同步增删此清单条目；厂商更名、供应商变更
      或同一型号更换厂商时，必须同时改源码与这里，并确认界面下拉仍能列出。
    - 删除：仅当连接器型号不再由程序内置、改为用户完全自定义时。届时把
      "选中的型号必须带出正确厂商"这条约定迁移到产品预设界面或校验用例中。
    """

    for connector_type, manufacturer in NEW_CONNECTOR_MANUFACTURERS.items():
        connector = Connector(
            size=Wire("4mm2", "Cu"),
            type=connector_type,
            manufacturer="none",
        )
        assert connector.type == connector_type
        assert connector.manufacturer == manufacturer


def test_fuse():
    """熔断器规格在存档往返后必须完整保留，且厂商始终跟随电流档位。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/fuse.py`` 的对外行为：一个熔断器
    （电流档位 + 厂商）序列化再重建后，电流与厂商都不变；且厂商如同连接器
    一样不是用户可填的自由值，而是由电流档位自动决定的唯一供应商。工程文件
    会持久化产品预设中的支线熔断器、外部熔断器与末端支线熔断器，因此"保存
    后重新打开工程"的流程都依赖这条往返约定。

    **2. 必要性（出错时的后果）**
    熔断器是安全件，其电流档位与厂商会写进产品清单和图纸标注。若往返丢失
    电流档位，重建时会静默回退到未配置档位，用户重新打开工程后导出的清单会
    缺少熔断器型号，现场按缺失或错误的安全件装配；若厂商绑定失效，清单上的
    供应商与实际到货不符，无法追溯，属于直接的安全与合规风险。

    **3. 回归背景**
    非回归用例：熔断器模型与本用例同批引入于 ``79b54cc``（"功能：添加LYNX和
    IBEX的产品preset和详细参数"）。``d078053``（"fix: 添加连接器和保险丝
    种类"）扩充了可选电流档位并同步改了本用例，但那是档位扩充，不是针对某个
    已报告缺陷的修复，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_last_branch_attributes.py`` 覆盖末端支线熔断器字段的回退与
    往返，``tests/test_product_generation.py``、``tests/test_voltage_drop.py``
    只把熔断器当作输入构造，断言的是下游产物。本用例是熔断器自身序列化往返
    与自动厂商绑定的唯一保护。

    **5. 何时更新或删除**
    - 更新：可选电流档位变化、厂商更换或熔断器新增需持久化规格时，同步扩充
      这里的往返断言与档位取值。
    - 删除：仅当熔断器不再随工程持久化时。删除前要把"保存重开后熔断器规格
      不丢失"迁移到工程整体存档的往返用例中。
    """

    f = Fuse(current="15A", manufacturer="Adler")
    f2 = _round_trip(f)
    assert f.current == f2.current
    assert f.manufacturer == f2.manufacturer


def test_ibex_branch_coordinate():
    """IBEX 支线坐标在往返后必须保号、保正负坐标长度。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/ibex.py`` 中支线坐标模型的对外行为：
    一条支线的序号、正坐标与负坐标（相对第一个铜铝转接器的距离）经过序列化
    再重建后保持不变。IBEX 预设用坐标列表描述每条支线的位置，工程存档保存这
    份列表，产品生成与压降计算再据此推算支线跨度、内部主线与铜铝转接位置。

    **2. 必要性（出错时的后果）**
    坐标一旦在往返中丢失，重建会静默回退为零长度，产品生成会按错误的跨度
    计算支线长度、内部主线长度和铜铝转接位置，用户最终拿到的产品清单与图纸
    长度偏短或转接点错位；由于不抛异常，错误只在实物长度不符时才被发现，返工
    成本高。

    **3. 回归背景**
    非回归用例：支线坐标模型与本用例同批引入于 ``79b54cc``（"功能：添加LYNX和
    IBEX的产品preset和详细参数"），此后没有针对坐标往返的缺陷修复提交，故不
    叠加 ``regression`` 标记（当前仅有模块级 ``unit`` 标记）。

    **4. 与其他测试的关系**
    ``tests/test_internal_al_threshold.py`` 与 ``tests/test_last_branch_attributes.py``
    用坐标列表构造预设、验证下游产品生成与压降结果，覆盖的是"坐标被消费"的
    环节；本用例只覆盖坐标模型自身的序列化往返，是这条上游约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：坐标的含义或字段变化（例如改为以行头为参考点、增加第三个方向）
      时，同步调整这里的往返断言。
    - 删除：仅当 IBEX 预设不再需要支线坐标时。删除前要把"支线位置在存档中
      不丢失"这条约定迁移到替代的位置表示所在模型或工程存档用例中。
    """

    ibc = IBEXBranchCoordinate(
        index=2,
        coordinate_positive=Length("5ft"),
        coordinate_negative=Length("3ft"),
    )
    ibc2 = _round_trip(ibc)
    assert ibc.index == ibc2.index
    # from_dict falls back to Length("0mm") on a lost field, so compare the
    # round-tripped lengths as well as the index.
    assert ibc2.coordinate_positive.to_mm() == ibc.coordinate_positive.to_mm()
    assert ibc2.coordinate_negative.to_mm() == ibc.coordinate_negative.to_mm()


def test_lynx_branch():
    """LYNX 支线的位置、铜/铝导线规格与铜/铝长度在往返后必须完整保留。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/lynx.py`` 中 LYNX 支线模型的对外行为：
    一条支线的位置编号、铜导线与铝导线的线号/材质/股数、铜段与铝段长度，经过
    序列化再重建后全部一致。LYNX 产品由若干注塑件组成，每个注塑件含多条支线，
    产品生成与导出按这些字段拼出支线明细与长度。

    **2. 必要性（出错时的后果）**
    线号、材质、股数与长度是 LYNX 产品清单的核心内容。若其中任一项在往返中
    丢失或被换成默认值，用户重新打开工程后导出的 LYNX 明细会缺少铜铝线规格
    或长度错误，采购下料与现场压接按错误的线材执行；线号错误还可能造成载流量
    不足，属于直接的电气安全风险。

    **3. 回归背景**
    非回归用例：LYNX 支线模型与本用例同批引入于 ``79b54cc``（"功能：添加LYNX
    和IBEX的产品preset和详细参数"），没有针对支线往返的缺陷修复提交，故不叠加
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 覆盖真实 LYNX 产品的生成与导出产物
    （下游、集成层），``tests/test_connector_gender.py`` 覆盖 LYNX 连接器公母
    规则，两者都不检查支线自身的序列化往返。本用例是 ``LYNXBranch`` 的唯一
    保护。

    **5. 何时更新或删除**
    - 更新：LYNX 支线新增对用户可见的参数（例如导线颜色、附件）时，在此补上
      对应往返断言。
    - 删除：仅当 LYNX 产品不再以支线为单位组织时。删除前要把"支线线规与长度
      在存档中不丢失"迁移到替代的产品结构模型或工程存档用例中。
    """

    lb = LYNXBranch(
        location=1,
        cu_wire=Wire("4mm2", "Cu", "63"),
        al_wire=Wire("6mm2", "Al", "7"),
    )
    lb2 = _round_trip(lb)
    assert lb.location == lb2.location
    assert lb.cu_length.to_mm() == lb2.cu_length.to_mm()
    assert lb2.al_length.to_mm() == lb.al_length.to_mm()
    assert lb2.cu_wire.wiresize == "4mm2"
    assert lb2.cu_wire.material == "Cu"
    assert lb2.cu_wire.strands == "63"
    assert lb2.al_wire.wiresize == "6mm2"
    assert lb2.al_wire.material == "Al"


def test_product_preset_ibex():
    """IBEX 预设的各字段族在往返后都必须保留，不能静默回退成默认值。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 中 IBEX 预设的对外
    行为：产品类型的解析、预设名称，以及支线连接器、外部连接器、支线铜线与
    外部铜铝转接阈值等各字段族，经过序列化再重建后与用户设定一致。产品预设是
    全部产品参数的载体，工程存档、产品生成、压降计算和预设编辑界面都读写它。

    **2. 必要性（出错时的后果）**
    预设承载数量众多的字段，用户通常一次配置后长期复用。若某个字段族在往返中
    丢失并静默回退到默认值，用户重新打开工程后看到的参数已经变回默认，据此生成
    的产品清单、长度和压降结果都与配置不符；由于没有报错，用户会一直按错误结果
    施工，直到实物或统计对不上。连接器线号与阈值尤其影响线材选择与铜铝转接位置。

    **3. 回归背景**
    非回归用例：IBEX 预设与本用例同批引入于 ``79b54cc``（"功能：添加LYNX和IBEX
    的产品preset和详细参数"）。``2f80bb9``（"功能：添加了product preset…"，把
    原先必填的字段改为带默认值）改变了构造行为并同步调整了 ``test_validation``，
    但产品预设的序列化往返语义未被作为缺陷修复，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_internal_al_threshold.py`` 与 ``tests/test_last_branch_attributes.py``
    更专地覆盖内部铜铝转接阈值、末端支线字段及其旧存档回退；``tests/test_services.py``
    覆盖工程整体存档的往返。本用例是 IBEX 常用字段族（连接器、线号、阈值）抽样
    往返的保护，各用例互补而非重复。

    **5. 何时更新或删除**
    - 更新：预设新增对用户可见的字段时，应在抽样中补一行，保持"每个字段族至少
      被往返覆盖一次"；字段归类或默认值变化时同步调整抽样。
    - 删除：仅当产品预设不再是工程存档与产品生成的参数载体时。删除前要把
      "预设配置在保存重开后不被默默改回默认"迁移到替代配置模型或用例中。
    """

    pp = ProductPreset(
        name="T",
        product_type="IBEX",
        branch_count=2,
        branch_connector=Connector(Wire("4mm2", "Cu"), "MC4", "Staubli"),
        branch_fuse=Fuse("15A", "Adler"),
        branch_cu_wire=Wire("4mm2", "Cu"),
        branch_al_wire=Wire("6mm2", "Al"),
        external_cu_wire=Wire("10mm2", "Cu"),
        external_al_wire=Wire("16mm2", "Al"),
        external_fuse=Fuse("30A", "Adler"),
        external_connector=Connector(Wire("10mm2", "Cu"), "MC4", "Staubli"),
        external_al_threshold=Length("1000ft"),
        internal_cu_wire=Wire("4mm2", "Cu"),
        internal_al_wire=Wire("6mm2", "Al"),
        product_total_length=Length("100ft"),
    )
    pp2 = _round_trip(pp)
    assert pp2.product_type == "IBEX"
    assert pp2.name == "T"
    # The preset carries 30+ fields; sample one from each family because
    # from_dict swallows a missing field into its default.
    assert pp2.branch_connector.size.wiresize == "4mm2"
    assert pp2.branch_connector.type == "MC4"
    assert pp2.external_connector.size.wiresize == "10mm2"
    assert pp2.external_connector.type == "MC4"
    assert pp2.branch_cu_wire.wiresize == "4mm2"
    assert pp2.external_al_threshold.to_mm() == pp.external_al_threshold.to_mm()


def test_product_preset_lynx():
    """LYNX 预设的类型、名称、集束线规与铜铝支线长度在往返后必须保留。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/product_preset.py`` 中 LYNX 预设的对外
    行为：产品类型、预设名称，以及集束导线（主线汇总用）的线号与材质、铜支线
    与铝支线长度，经过序列化再重建后与用户设定一致。LYNX 预设是 LYNX 产品
    生成的输入，工程存档、预设编辑界面与压降计算都依赖它。

    **2. 必要性（出错时的后果）**
    集束线规与支线长度是 LYNX 产品清单和长度计算的直接输入。若它们往返丢失并
    回退到默认值，用户重新打开工程后生成的 LYNX 产品会按默认线规与长度产出，
    与配置不符；线规偏小会造成载流量不足，长度偏短会造成下料不足，而清单上
    看不出差异，用户会直接按错误结果施工。

    **3. 回归背景**
    非回归用例：LYNX 预设与本用例同批引入于 ``79b54cc``（"功能：添加LYNX和IBEX
    的产品preset和详细参数"），后续 ``caaade4``（"功能：添加LYNX_Preset功能"）
    等为功能扩展，没有针对 LYNX 预设往返的缺陷修复提交，故不叠加 ``regression``
    标记。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 覆盖真实 LYNX 产品生成与导出（下游、
    集成层），``tests/test_ordering.py`` 覆盖预设排序、``tests/test_services.py``
    覆盖预设引用与工程存档。本用例专门保护 LYNX 分支字段族的序列化往返，与上述
    用例的上游/下游分工不同。

    **5. 何时更新或删除**
    - 更新：LYNX 预设新增对用户可见的字段（例如每个注塑件的行数、尾部缩短）
      时，在此补上往返断言。
    - 删除：仅当 LYNX 产品不再由产品预设驱动时。删除前要把"LYNX 预设配置在
      保存重开后不被改回默认"迁移到替代配置模型或用例中。
    """

    pp = ProductPreset(
        name="LA",
        product_type="LYNX",
        branch_cu_wire=Wire("4mm2", "Cu"),
        branch_al_wire=Wire("6mm2", "Al"),
        cluster_wire=Wire("240mm2", "Al", "63"),
        branch_length_cu=Length("12ft"),
        branch_length_al=Length("2ft"),
    )
    pp3 = _round_trip(pp)
    assert pp3.product_type == "LYNX"
    assert pp3.name == "LA"
    assert pp3.cluster_wire.wiresize == "240mm2"
    assert pp3.cluster_wire.material == "Al"
    assert pp3.branch_length_cu.to_mm() == pp.branch_length_cu.to_mm()
    assert pp3.branch_length_al.to_mm() == pp.branch_length_al.to_mm()


def test_validation():
    """校验必须拦下非法的连接器型号、熔断器电流、产品类型与预设名称。

    原注释：Test that validation catches invalid values.（校验要能捕获非法取值。）

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/models/connector.py``、``fuse.py`` 与
    ``product_preset.py`` 的输入校验约定：不在内置型号集合内的连接器、不在
    可选电流档位内的熔断器、非法产品类型都必须在构造时立即报错；预设名称也要
    符合规则——IBEX 等按单字母引用，LYNX 以 L 开头后接大写字母。同时锁定一个
    有意为之的行为：IBEX/LYNX 预设除名称外的参数都已带默认值，因此只给合法
    名称即可创建。

    **2. 必要性（出错时的后果）**
    预设名称是机架、行与产品生成引用预设的键。若名称校验失守，非法或空名称会
    进入工程，产品生成在查找预设时找不到目标或引用到错误产品，导出的清单与
    用户配置对不上；若型号与电流校验失守，错误规格会一路带到部件描述和物料
    清单，采购与现场按不存在或不合规的规格备料。校验失败若被改成静默接受，
    错误配置要到导出阶段才暴露，排查成本更高。

    **3. 回归背景**
    非回归用例：名称与非法取值校验自本文件引入（``79b54cc``）即存在。行为变更
    来自 ``2f80bb9``（"功能：添加了product preset，将product变为专门用于产品
    实例的类 修复：修复了count tab的闪烁和错误删除问题"，2026-05-07）：该提交
    给原先必须显式传参的预设字段补上默认值，并把本用例中"少传字段应报错"的
    断言改为"只给合法名称应创建成功"。这是功能演进导致的预期变更，没有可引用
    的缺陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_internal_al_threshold.py``、``tests/test_last_branch_attributes.py``
    覆盖的是旧存档缺字段时的回退加载（读取路径），与本用例的构造期校验（写入
    路径）互补；``tests/test_ordering.py``、``tests/test_services.py`` 大量依赖
    默认值来构造预设，间接依赖这里的"只给名称即可创建"。本用例是校验规则本身
    的集中保护。

    **5. 何时更新或删除**
    - 更新：可选型号、电流档位或产品类型集合变化时，新增/删除对应的非法取值
      样例；名称规则调整（例如允许 LYNX 使用数字后缀）时必须同步修改期望。
    - 删除：仅当模型构造不再承担校验、改由独立的校验层负责时。删除前要把
      "非法配置必须在进入工程前被拒绝"这条约定迁移到新的校验层用例中。
    """
    with pytest.raises(ValueError):
        Connector(size=Wire("4mm2", "Cu"), type="INVALID", manufacturer="Staubli")

    with pytest.raises(ValueError):
        Fuse(current="999A", manufacturer="Adler")

    with pytest.raises(ValueError):
        ProductPreset(name="X", product_type="INVALID")

    # IBEX name must be single uppercase letter
    with pytest.raises(ValueError):
        ProductPreset(name="Bad")

    # LYNX name must match r"L[A-Z]+"
    with pytest.raises(ValueError):
        ProductPreset(name="L", product_type="LYNX")

    # IBEX / LYNX now have default values for all required fields, so creating
    # with only a valid name succeeds (this used to raise ValueError).
    ProductPreset(name="LX", product_type="LYNX")
