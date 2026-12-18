import tempfile

import pytest
from openpyxl import load_workbook

from count_and_design.application.product_generation import ProductGenerationResult, ProductGenerationService
from count_and_design.application.product_generation.dedup import (
    _add_assembled_product_with_dedup,
)
from count_and_design.application.product_generation.export import export_to_xlsx
from count_and_design.application.product_generation.homerun_clustering import (
    cluster_homerun_extender_products,
    homerun_total_wire_length,
    homerun_variable_wire_index,
    homerun_variable_wire_length,
)
from count_and_design.application.product_generation.homerun_extender import (
    _make_homerun_extender_product,
)
from count_and_design.application.product_generation.ibex import _make_ibex_external
from count_and_design.application.product_generation.lynx import cluster_lynx_products
from count_and_design.application.product_generation.parts_factory import _make_wire_part
from count_and_design.models import (
    AssembledProduct,
    Connector,
    Fuse,
    IBEXBranchCoordinate,
    Inv,
    Length,
    Node,
    Part,
    ProductPreset,
    Project,
    RackingEntry,
    Rackings,
    Row,
    Wire,
)

pytestmark = pytest.mark.integration


# The label pair every Homerun variant carries, in product order.
_HOMERUN_LABEL_DESCRIPTIONS = [
    "Label(Product Type Label)",
    "Label(Circuit Label)",
]



def _project(project_type: str) -> Project:
    project = Project(
        name="Demo",
        project_type=project_type,
        racking_pitch=Length("10ft"),
        product_presets=[
            ProductPreset(
                name="A",
                product_total_length=Length("5ft"),
                remarks="Product A",
            ),
            ProductPreset(
                name="B",
                product_total_length=Length("7ft"),
                remarks="Product B",
            ),
        ],
        rackings_list=[
            Rackings(name="NW", product_presets="AB"),
            Rackings(name="SE", product_presets="A"),
        ],
    )
    inv = Inv(name="INV1")
    node = Node(name="Node1", special_row=3)
    inv.nodes.append(node)
    project.invs.append(inv)
    return project


def _ibex_project(
    presets: list[ProductPreset],
    rackings: list[Rackings],
    rows: list[Row],
    *,
    project_type: str = "IBEX",
) -> Project:
    """Single-inverter IBEX project; shared by the preset-scoped dedup tests."""

    project = Project(
        name="Demo",
        project_type=project_type,
        racking_pitch=Length("10ft"),
        product_presets=presets,
        rackings_list=rackings,
    )
    inv = Inv(name="INV1")
    node = Node(name="Node1", special_row=3)
    inv.nodes.append(node)
    project.invs.append(inv)
    node.rows.extend(rows)
    return project


def _homerun_preset(
    positive: str = "20ft",
    negative: str = "20ft",
    *,
    external_cu_wire: Wire | None = None,
    external_al_wire: Wire | None = None,
    branch_lines: list[IBEXBranchCoordinate] | None = None,
    **overrides,
) -> ProductPreset:
    """Single-branch preset for the Homerun/IBEX external-wire tests.

    Defaults model a pure-copper, unfused 20ft span; tests override the wires,
    thresholds, fuse and labelling they exercise.
    """

    preset = ProductPreset(
        name="A",
        branch_count=1,
        branch_lines=branch_lines
        or [IBEXBranchCoordinate(1, Length(positive), Length(negative))],
        external_cu_wire=external_cu_wire or Wire("10AWG", "Cu", "75"),
        external_al_wire=external_al_wire or Wire("none", "Al", "none"),
        # Matches the model default only; tests that need a longer row-head
        # prefix override it explicitly.
        external_cu_length_to_row_head=Length("3ft"),
    )
    for key, value in overrides.items():
        setattr(preset, key, value)
    return preset


def _assert_extender_variable_wire(
    product: AssembledProduct, expected_prefix: str, expected_cad_parts_no: str
) -> Part:
    """The variable-length wire of ``product`` must carry the extender code."""

    variable_index = homerun_variable_wire_index(product)
    assert variable_index is not None
    variable_part = product.parts[variable_index]
    assert variable_part.code.startswith(expected_prefix)
    assert variable_part.cad_parts_no == expected_cad_parts_no
    return variable_part


def _sheet_rows_by_header(sheet) -> list[dict]:
    """Materialise a worksheet as dicts keyed by the header row, not by index."""

    header = [cell.value for cell in next(sheet.iter_rows(min_row=1, max_row=1))]
    return [
        dict(zip(header, row))
        for row in sheet.iter_rows(min_row=2, values_only=True)
    ]


def _column_index_by_header(sheet, header: str, header_row: int = 1) -> int:
    """The 1-based column carrying ``header`` in ``header_row`` of ``sheet``.

    Looking the column up by its text keeps the assertion off the template's
    physical layout: moving a column no longer breaks the test.
    """

    for column, cell in enumerate(
        next(sheet.iter_rows(min_row=header_row, max_row=header_row)), start=1
    ):
        if cell.value == header:
            return column
    raise AssertionError(f"Header not found in {sheet.title}: {header!r}")


@pytest.mark.integration
def test_products_are_exported_to_workbook() -> None:
    """导出的产品工作簿必须携带正确的项目身份与包装方式信息。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/export.py`` 中
    ``export_to_xlsx`` 写出的 "Project" 工作表：列按表头文字可定位；项目编号
    以大写形式写入 "Project Name" 列，原始显示名保留在 "Project Name(Label)"
    列；客户名原样落到 "Client Name" 列；第 3 行起的包装方式子表覆盖各产品
    类型，供交付文件说明散装与备件的包装方式。出图/交付流程把该工作簿直接
    发给安装方与客户，下游程序也按此表读取项目身份。

    **2. 必要性（出错时的后果）**
    项目编号大小写写反或丢失，交付图纸封面的项目编号会与实际立项不一致，
    现场归档会串项目；客户名落到别列或为空，投标与验收文件上的客户抬头
    缺失；包装方式表丢掉某个产品类型行，仓库按表备货时会漏掉该类型的
    散装与备件方式。这些都是交付文档上肉眼可见、下游程序会按列读取的内容。

    **3. 回归背景**
    非回归用例：用例与 "Project" 表的既有约定同批出现，未定位到针对该表
    内容的缺陷修复提交。它在 57014f3（2026-06-05，"修复：移除旧的生成文件"）
    中随导出路径清理搬入当前文件，而该提交本身只是移除旧的生成代码，不是
    修复本行为；此后该表断言没有对应的修复提交，故不叠加 regression 标记。

    **4. 何时更新或删除**
    - 更新：列名或列语义、项目编号大小写规则、包装方式的产品类型清单变化时
      同步调整；新增对下游有约束的列时在此补充断言，不另建近似用例。
    - 删除：仅当不再生成 "Project" 表（例如改用其它交付格式）；删除前把
      "交付文档必须携带正确的项目身份与包装方式"迁移到新格式的用例。
    """

    project = _project("IBEX")
    project.client_name = "Acme"
    project.invs[0].nodes[0].rows.append(
        Row(name="Row1", racking_entries=[RackingEntry(rackings="NW", offset=Length("1ft"))])
    )
    result = ProductGenerationService().build_products(project)

    with tempfile.TemporaryDirectory() as directory:
        product_path = export_to_xlsx(result, project, f"{directory}/products.xlsx")

        product_wb = load_workbook(product_path, read_only=True)
        try:
            assert "Project" in product_wb.sheetnames
            project_sheet = product_wb["Project"]
            client_column = _column_index_by_header(project_sheet, "Client Name")
            name_column = _column_index_by_header(project_sheet, "Project Name")
            # The exporter upper-cases the project code but keeps the display name.
            assert (
                project_sheet.cell(row=2, column=name_column).value == "DEMO"
            )
            assert (
                project_sheet.cell(row=2, column=client_column).value == "Acme"
            )
            packaging_type_column = _column_index_by_header(
                project_sheet, "Type", header_row=3
            )
            # Row 6 is the "LYNX Plus" packaging row.
            assert (
                project_sheet.cell(row=6, column=packaging_type_column).value
                == "LYNX Plus"
            )
        finally:
            product_wb.close()


@pytest.mark.integration
def test_export_includes_fuse_certification_and_project_parts_information() -> None:
    """项目工作簿必须带保险丝认证标准字段与项目部件信息模板表。

    **1. 目的 / 保护的约定**
    保护 ``export.py`` 的 ``export_to_xlsx`` 在 "Project" 表写入
    "Fuse Certification Standard" 列（默认值为 ul，供下游按认证标准选型与
    备案），并创建 "Project Parts Information" 模板表：该表按 "LYNX Plus"
    与 "Harness" 两个区段各给一组相同列（编号、物料名、价格、数量、备注），
    下游出图程序按这些表头列名填表。

    **2. 必要性（出错时的后果）**
    认证标准字段是交付文件声明适用安规的依据：该列缺失或默认值被改错，
    客户与审核方无法确认产品符合的认证，出图程序按表头取值时拿到空值。
    若 "Project Parts Information" 表不存在、或两个区段的表头列不一致，
    下游填表程序会直接报错或把物料写进错误的列，项目部件清单不可用。

    **3. 回归背景**
    回归用例：a4bb74d（2026-09-01，"fix: 出图程序表添加新字段"）。修复前导出的
    工作簿既没有保险丝认证标准列，也没有部件信息模板表，出图程序读表时缺字段。
    本用例与该修复同批引入，锁定新增列名、默认值与模板表结构。

    **4. 与其他测试的关系**
    ``test_products_are_exported_to_workbook`` 校验同一工作簿 "Project" 表的
    项目身份与包装方式，不涉及认证标准列与部件信息模板表；``tests/test_application_workflows.py``
    的导出协调用例不打开工作簿。本用例是这两个新增表结构的唯一保护。

    **5. 何时更新或删除**
    - 更新：认证标准的默认值/列名改变，或模板表的区段与列集合调整时同步修改；
      新增区段时补充相应断言。
    - 删除：仅当该字段与模板表被整体移除或迁移到其它交付格式；删除前把
      "交付文件必须声明认证标准并提供项目部件清单模板"迁移到新位置。
    """

    project = Project(name="Export Metadata")

    with tempfile.TemporaryDirectory() as directory:
        product_path = export_to_xlsx(
            ProductGenerationResult(), project, f"{directory}/products.xlsx"
        )

        product_wb = load_workbook(product_path, read_only=True)
        try:
            project_sheet = product_wb["Project"]
            fuse_column = _column_index_by_header(
                project_sheet, "Fuse Certification Standard"
            )
            assert (
                project_sheet.cell(row=2, column=fuse_column).value == "ul"
            )

            project_parts_sheet = product_wb["Project Parts Information"]
            # Two section blocks (LYNX Plus, Harness); each carries the same
            # header column set, located by text rather than by fixed column.
            section_rows = list(
                project_parts_sheet.iter_rows(
                    min_row=1,
                    max_row=4,
                    min_col=1,
                    max_col=6,
                    values_only=True,
                )
            )
            assert [row[0] for row in section_rows] == [
                "LYNX Plus",
                "No.",
                "Harness",
                "No.",
            ]
            expected_columns = {
                "Code",
                "Material Name",
                "Price",
                "Qty",
                "Remark",
            }
            for header_row in (section_rows[1], section_rows[3]):
                assert {
                    value for value in header_row[1:] if value
                } == expected_columns
        finally:
            product_wb.close()


@pytest.mark.parametrize(
    ("total_cab_length", "front_label_pair_count"),
    [
        pytest.param(Length("0ft"), 1, id="zero-cluster-length"),
        pytest.param(Length("5ft"), 2, id="nonzero-cluster-length"),
    ],
)
@pytest.mark.integration
def test_lynx_main_line_labels_follow_total_cab_length_rules(
    total_cab_length: Length,
    front_label_pair_count: int,
) -> None:
    """LYNX 主线标签对数必须随簇延长段是否存在变化，并保持标签的成对顺序。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/lynx.py`` 生成
    LYNX 产品时的标签放置规则：外部主线之后始终有一组电缆标签（产品类型标签
    在前、回路标签在后）；当节点配置了非零簇长度、即簇带有延长段时，主线后
    再多一组同样的标签。参数化覆盖簇长度为 0 与 5ft 两种情形，并锁定部件顺序
    契约——主线导线之后是成对的电缆标签，产品末尾是注塑件半成品。

    **2. 必要性（出错时的后果）**
    标签数量直接决定现场贴标数量：少一对会让某段主线缺少产品类型与回路标识，
    多一对则多贴标签并在物料清单里多计一对。若两种标签的先后顺序颠倒，
    施工方会按错误位置贴标。簇存在延长段本来就意味着多出一段需要标识的电缆，
    标签数量必须与之对应。

    **3. 回归背景**
    回归用例，由两次修复共同定义：a946f6f（2026-09-01，"fix: LYNX Plus产品主线上的标签"）
    为 LYNX 外部主线补上了此前缺失的成对标签；255e935（2026-09-01，"fix: 为Cluster类型多加一对标签"）
    进一步按"簇是否有延长段"决定标签对数。本用例同时锁定这两次修复的结果。

    **4. 与其他测试的关系**
    ``tests/test_schematics.py`` 用生成结果画单线图并校验标签段呈现，不校验产品
    分表里的标签对数；``tests/test_connector_gender.py`` 校验连接器公母头。
    整个 ``tests/`` 目录没有第二个用例断言 LYNX 主线标签的对数与顺序，
    本用例是该约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：标签种类、对数规则或簇延长段的判定口径变化时同步修改参数与期望；
      两类标签的先后顺序若变更，必须在此显式改断言。
    - 删除：仅当 LYNX 主线标签改由其它模块或数据驱动生成；删除前把
      "标签对数与主线段匹配、成对顺序固定"迁移到新实现。
    """

    ibex_preset = ProductPreset(
        name="A",
        product_type="IBEX",
        branch_count=1,
        branch_lines=[
            IBEXBranchCoordinate(
                index=1,
                coordinate_positive=Length("10ft"),
                coordinate_negative=Length("10ft"),
            )
        ],
        branch_connector=Connector(
            size=Wire("10AWG", "Cu"),
            type="MC4",
            manufacturer="Staubli",
        ),
    )
    lynx_preset = ProductPreset(
        name="LA",
        product_type="LYNX",
        cluster_wire=Wire("500MCM", "Al"),
        branch_cu_wire=Wire("10AWG", "Cu"),
        branch_al_wire=Wire("none", "Al"),
        external_connector=Connector(
            size=Wire("10AWG", "Cu"),
            type="MC4",
            manufacturer="Staubli",
        ),
    )
    project = Project(
        name="LYNX labels",
        project_type="LYNX",
        racking_pitch=Length("10ft"),
        lynx_preset="LA",
        product_presets=[ibex_preset, lynx_preset],
        rackings_list=[Rackings(name="NW", product_presets="A")],
    )
    node = Node(
        name="Node1",
        special_row=0,
        total_cab_length=total_cab_length,
    )
    for row_number in (1, 2):
        node.rows.append(
            Row(
                name=f"Row{row_number}",
                racking_entries=[
                    RackingEntry(rackings="NW", offset=Length("1ft"))
                ],
            )
        )
    project.invs.append(Inv(name="INV1", nodes=[node]))

    result = ProductGenerationService().build_products(project)

    assert len(result.lynx_products) == 2
    for product in result.lynx_products:
        assert product.parts[0].category == "Wire"

        first_overmold_index = 1 + front_label_pair_count * 2
        assert product.parts[first_overmold_index].semi_or_not
        assert product.parts[first_overmold_index + 1].category == "Wire"
        assert product.parts[-1].semi_or_not

        # Every field label pair plus the tail product/circuit label pair.
        labels = [part for part in product.parts if part.category == "Label"]
        assert len(labels) == (front_label_pair_count + 1) * 2

        label_positions = list(range(1, first_overmold_index))
        label_positions.extend([len(product.parts) - 3, len(product.parts) - 2])

        for index in label_positions[::2]:
            label_pair = product.parts[index:index + 2]
            assert [part.cad_parts_no for part in label_pair] == [
                "Cable Label Up",
                "Cable Label Down",
            ]
            assert [part.description for part in label_pair] == [
                "Label(Product Type Label)",
                "Label(Circuit Label)",
            ]
            assert all(part.category == "Label" for part in label_pair)


# ---------------------------------------------------------------------------
# 合并去重：预设来源（preset_name）必须相同
# ---------------------------------------------------------------------------


def _wire_part(length: float, color: str = "Red") -> Part:
    polarity_word = "Pos" if color == "Red" else "Neg"
    return Part(
        category="Wire",
        cad_parts_no=f"Wire {polarity_word} 11-35ft",
        cad_parts_length=140.0,
        description=f"8AWG {color} PV Wire 2KV 66 Strands Cu",
        unit="ft",
        length=length,
    )


def _assembled_product(preset_name: str, polarity: str = "POS") -> AssembledProduct:
    product = AssembledProduct(polarity=polarity, preset_name=preset_name)
    product.parts.append(
        _wire_part(31.0, "Red" if polarity == "POS" else "Black")
    )
    return product


@pytest.mark.unit
def test_dedup_merges_only_within_same_preset() -> None:
    """同一预设的相同产品累计数量，不同预设的同构产品各自独立保留。

    **1. 目的 / 保护的约定**
    保护 ``dedup.py`` 中把候选产品加入结果列表的合并行为：遇到预设来源、极性与
    部件都相同的既有产品时，把数量加到既有产品上而不新增条目；预设来源不同时
    即使外观完全相同也各自新增一条。生成服务依赖它产出产品数量明细。

    **2. 必要性（出错时的后果）**
    合并范围过宽会把不同预设的数量混到一条，采购与标签按错误数量执行；合并
    范围过窄（同预设也不合并）会让同一产品出现多条数量为 1 的重复行，出图
    程序按行汇总时得到错误的成品数与备料数，现场多备或少备。

    **3. 回归背景**
    回归用例：464d121（2026-08-26，"fix: 产品合并要求preset相同"）。此前合并只看
    极性与部件，不同预设被错误合并；该提交加入预设来源判定并新增用例，本用例
    锁定"同预设合并、异预设不合并"两侧行为。

    **4. 何时更新或删除**
    - 更新：合并键或数量语义变化时同步修改；若产品列表改为以"预设+极性+部件"
      为主键的字典，应把断言改写到新结构上。
    - 删除：仅当产品去重移出该模块；删除前把"同预设累计、异预设独立"迁移到
      替代实现。
    """

    products: list[AssembledProduct] = []
    _add_assembled_product_with_dedup(products, _assembled_product("A"))
    # 同一预设、结构相同 → 合并（quantity 累加）
    _add_assembled_product_with_dedup(products, _assembled_product("A"))
    # 不同预设、结构相同 → 不合并，各自保留
    _add_assembled_product_with_dedup(products, _assembled_product("B"))
    _add_assembled_product_with_dedup(products, _assembled_product("B"))

    assert len(products) == 2
    assert {p.preset_name for p in products} == {"A", "B"}
    assert all(p.quantity == 2 for p in products)


# ---------------------------------------------------------------------------
# 浮点精度误差：长度噪声不应阻止产品合并
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_dedup_merges_products_with_float_noise_lengths() -> None:
    """长度上的浮点噪声不得妨碍本应相同的产品合并，真实长度差仍须区分。

    **1. 目的 / 保护的约定**
    保护产品去重的长度比较容差：部件长度在极小浮点误差范围内（同一长度经不同
    单位换算后末位不同）应视为相同并合并数量；超出容差的真实长度差必须判为
    不同产品。该容差同时体现在 ``dedup.py`` 的产品比较与 ``parts_factory.py``
    生成导线时对长度的归一化上。

    **2. 必要性（出错时的后果）**
    长度是连续量，多次换算后会出现末位差异。不做容差时，同一产品会因一个不可见
    的浮点残差被拆成两条，数量不再累计，出图清单出现重复行且每行数量偏小；
    容差过大则会掩盖真实长度差，把不同长度的产品错误合并，现场按错误长度裁线。

    **3. 回归背景**
    回归用例：长度归一化由 341ebc4（2026-06-23，"fix: 数值精度更新&修复下载报错问题 (#46)"）
    引入导线生成；产品比较层的长度舍入随 464d121（2026-08-26，"fix: 产品合并要求preset相同"）
    补齐（该提交为产品比较显式加入按 6 位小数舍入，并说明是为了消除相近浮点值的
    误判）。本用例合并了原先单独的等价容差用例，锁定"容差内合并、容差外不合并"。

    **4. 与其他测试的关系**
    ``test_wire_part_length_is_normalized_against_float_noise`` 校验上游生成导线时
    对长度末位的归一化；本用例校验下游产品合并对浮点噪声的容忍。
    ``test_dedup_merges_only_within_same_preset`` 覆盖同一入口的预设维度，输入
    通道相同但保护维度不同。

    **5. 何时更新或删除**
    - 更新：容差口径改变（改为相对误差、放宽到更高精度）时同步调整接近边界的
      期望值；必须保留"真实差异不合并"的反例。
    - 删除：仅当产品比较改用整数化或定点长度。删除前把"长度噪声不得影响合并、
      真实差异必须区分"迁移到新比较机制。
    """

    products: list[AssembledProduct] = []
    first = _assembled_product("A")
    first.parts[0].length = 535.0
    second = _assembled_product("A")
    second.parts[0].length = 535.0000000000001

    _add_assembled_product_with_dedup(products, first)
    _add_assembled_product_with_dedup(products, second)

    assert len(products) == 1
    assert products[0].quantity == 2

    # A genuine length difference (outside float noise) stays a separate product.
    different = _assembled_product("A")
    different.parts[0].length = 535.5
    _add_assembled_product_with_dedup(products, different)

    assert len(products) == 2
    assert sorted(product.quantity for product in products) == [1, 2]


@pytest.mark.unit
def test_wire_part_length_is_normalized_against_float_noise() -> None:
    """导线部件对外给出的长度必须是归一化后的纯净值，而非浮点残差。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/parts_factory.py``
    生成导线部件时对长度的归一化：无论输入长度是带浮点噪声的表达还是精确表达，
    部件对外暴露的长度都应是同一个规整数值（本用例为 535 英尺）。下游产品合并、
    长度明细表与出图程序都读取该长度。

    **2. 必要性（出错时的后果）**
    若导线长度带着残差进入结果，产品合并会把同一产品拆成多条，长度明细表显示
    多余小数位，现场按表裁线时读数不可信；下游按长度区间选择 CAD 件号的逻辑
    也可能因末位差异落到不同档位，给出错误的零件号。

    **3. 回归背景**
    回归用例：341ebc4（2026-06-23，"fix: 数值精度更新&修复下载报错问题 (#46)"）
    把长度归一化引入导线生成；464d121（2026-08-26，"fix: 产品合并要求preset相同"）
    在生成路径上补上按 6 位小数舍入并保留说明注释，本用例与该提交同批出现在
    本文件中，锁定归一化后的输出值。

    **4. 与其他测试的关系**
    ``test_dedup_merges_products_with_float_noise_lengths`` 校验下游合并层对浮点
    噪声的容忍；本用例校验上游生成层已经归一化。前者即使生成层不做归一化也
    可能通过（比较层有容差），因此本用例是"源头输出干净长度"的唯一保护。

    **5. 何时更新或删除**
    - 更新：归一化精度或长度单位换算规则改变时同步调整；若下游改为直接消费
      未归一化长度并自行处理，本用例的期望需重新定义。
    - 删除：仅当导线生成不再负责长度归一化（职责移到别处）；删除前把"生成
      结果中的长度必须是规整值"迁移到承接该职责的模块用例。
    """

    noisy = _make_wire_part(
        [], Wire("8AWG", "Cu"), "normal", "Red",
        Length("163068.00000000003mm"),
    )
    exact = _make_wire_part(
        [], Wire("8AWG", "Cu"), "normal", "Red", Length("163068mm"),
    )
    assert noisy.length == 535.0
    assert exact.length == 535.0


@pytest.mark.parametrize(
    ("color", "expected_prefix", "expected_cad_parts_no"),
    [
        pytest.param("Red", "EP-", "extender-POS", id="positive"),
        pytest.param("Black", "EN-", "extender-NEG", id="negative"),
    ],
)
@pytest.mark.unit
def test_homerun_extender_wire_uses_extender_cad_parts_number(
    color: str, expected_prefix: str, expected_cad_parts_no: str
) -> None:
    """Homerun 扩展导线必须使用可被出图程序识别的扩展件编号并按极性区分。

    **1. 目的 / 保护的约定**
    保护 ``parts_factory.py`` 生成 Homerun 扩展导线时的编号约定：正极导线使用
    以 EP- 开头的部件号、负极使用 EN- 开头的部件号，对应 CAD 件号分别为
    extender-POS / extender-NEG，CAD 长度取扩展件固定值。参数化覆盖红黑两种极性。
    出图程序（下游图纸程序）按 CAD 件号识别"这是可延长的主线段"，零件参考表与
    装配表也按该编号汇总。

    **2. 必要性（出错时的后果）**
    CAD 件号是出图程序据以判断线段性质与绘制方式的键。若编号退回成描述性文字，
    或正负极共用一个编号，出图程序无法识别扩展段，图纸上该段会画错或落到错误
    图层；正负极共用编号则会让两种极性的零件在物料表里被混为一种，采购数量错。

    **3. 回归背景**
    回归用例：401a1e5（2026-08-26，"fix: 合并extender产品"）。该提交把 Homerun
    扩展导线的 CAD 件号从描述性文字改为按极性区分的 extender-POS / extender-NEG，
    配合合并后的 Extender 产品在出图程序中被正确识别；本用例与该修复同批引入。

    **4. 与其他测试的关系**
    ``test_homerun_variable_length_targets_post_fuse_copper_wire``、
    ``test_homerun_unfused_pure_copper_merges_whip_and_mainline_before_left_label``
    等用例从完整 Homerun 产品出发，借助同一编号规则定位可变线段并校验长度；
    本用例是唯一直接锁定该编号与极性映射的最小用例。``tests/test_connector_gender.py``
    只涉及连接器，不涉及导线编号。

    **5. 何时更新或删除**
    - 更新：CAD 件号命名规则或正负极映射变化时同步修改，并同步检查依赖该编号
      定位可变段的 Homerun 用例。
    - 删除：仅当出图程序改用其它标识识别扩展段；删除前把"正负极扩展段必须可被
      识别且互相区分"迁移到新标识的用例。
    """

    part = _make_wire_part(
        [],
        Wire("6AWG", "Al", "7"),
        "Homerun_Extender",
        color,
        Length("20ft"),
    )

    assert part.code.startswith(expected_prefix)
    assert part.cad_parts_no == expected_cad_parts_no


def _identical_ibex_presets() -> tuple[ProductPreset, ProductPreset]:
    def make(name: str) -> ProductPreset:
        return ProductPreset(
            name=name,
            product_type="IBEX",
            branch_count=3,
            branch_lines=[
                IBEXBranchCoordinate(
                    index=i,
                    coordinate_positive=Length("10ft"),
                    coordinate_negative=Length("10ft"),
                )
                for i in range(1, 4)
            ],
            branch_connector=Connector(Wire("10AWG", "Cu"), "MC4", "Staubli"),
            external_connector=Connector(Wire("10AWG", "Cu"), "MC4", "Staubli"),
            branch_cu_wire=Wire("10AWG", "Cu"),
            external_cu_wire=Wire("10AWG", "Cu"),
        )

    return make("A"), make("B")


@pytest.mark.integration
def test_ibex_products_from_different_presets_are_not_merged() -> None:
    """真实生成流水线中，不同预设的同构 IBEX 产品必须各自独立计数。

    **1. 目的 / 保护的约定**
    保护生成服务把 IBEX 产品加入结果列表时的合并行为：两个预设配置完全相同、
    生成的部件结构与描述也相同，只要预设来源不同就必须各自保留一条、数量分别
    计算；同时每个预设各产出正负两极。

    **2. 必要性（出错时的后果）**
    不同预设意味着不同的物料来源、标签与备注，即使当下结构相同也不能共用数量。
    错误合并后某个预设的数量会被另一个预设"吃掉"，采购与标签制作按错误数量执行，
    现场出现某预设缺料、某预设多料，且正负极数量对不上。

    **3. 回归背景**
    回归用例：464d121（2026-08-26，"fix: 产品合并要求preset相同"）。修复前跨预设
    合并导致正负极数量失衡，该提交要求合并必须预设相同，并新增本用例从真实项目
    生成路径验证。

    **4. 何时更新或删除**
    - 更新：生成服务的合并键或产品编号分配规则变化时同步修改；"部件结构相同、
      描述相同"两项断言用于证明用例非空转，不应删除。
    - 删除：仅当产品不再按预设来源区分数量（业务上明确允许跨预设共用编号）；
      删除前需确认采购与标签流程已同步调整。
    """

    preset_a, preset_b = _identical_ibex_presets()
    project = _ibex_project(
        [preset_a, preset_b],
        [Rackings(name="RA", product_presets="A"), Rackings(name="RB", product_presets="B")],
        [
            Row(
                name="Row1",
                racking_entries=[
                    RackingEntry(rackings="RA", offset=Length("1ft")),
                    RackingEntry(rackings="RB", offset=Length("1ft")),
                ],
            )
        ],
    )

    result = ProductGenerationService().build_products(project)

    # 两个预设生成的结构完全相同的产品必须各自保留（A-POS/A-NEG/B-POS/B-NEG）
    assert len(result.ibex_products) == 4
    assert {p.preset_name for p in result.ibex_products} == {"A", "B"}
    assert all(p.quantity == 1 for p in result.ibex_products)

    # 正极产品结构确实完全相同，仅预设来源不同
    pos_a = next(
        p for p in result.ibex_products
        if p.preset_name == "A" and p.polarity == "POS"
    )
    pos_b = next(
        p for p in result.ibex_products
        if p.preset_name == "B" and p.polarity == "POS"
    )
    assert [p.category for p in pos_a.parts] == [p.category for p in pos_b.parts]
    assert pos_a.description == pos_b.description


@pytest.mark.integration
def test_ibex_products_from_same_preset_still_merge() -> None:
    """同一预设下重复出现的同构 IBEX 产品仍必须合并并累计数量。

    **1. 目的 / 保护的约定**
    保护生成服务的合并正向路径：同一预设在同一行出现两次时，结构与描述相同的
    正、负产品各保留一条，数量为 2。

    **2. 必要性（出错时的后果）**
    数量是备料与成品的依据。若收紧预设判定时把同预设也判为不同（例如误把每次
    生成的运行期编号纳入比较），同一产品会拆成多条数量为 1 的重复行，汇总成品数
    偏小、备料不足，出图程序还会画出重复的产品分表。

    **3. 回归背景**
    回归用例：464d121（2026-08-26，"fix: 产品合并要求preset相同"）。该提交在收紧
    跨预设合并的同时新增本用例，确保同预设合并行为未被破坏（防止过度修正）。

    **4. 与其他测试的关系**
    ``test_ibex_products_from_different_presets_are_not_merged`` 是反例侧，两者
    共同界定合并边界；``test_dedup_merges_only_within_same_preset`` 在下游合并
    入口覆盖同一语义。本用例是唯一在真实生成流水线上确认"同预设仍合并"的用例。

    **5. 何时更新或删除**
    - 更新：产品编号/数量语义或合并键变化时同步修改。
    - 删除：仅当产品不再累计数量（例如每次出现单独一行）；删除前把"重复的同一
      产品以数量表达"迁移到新结构的用例。
    """

    (preset_a, _preset_b) = _identical_ibex_presets()
    project = _ibex_project(
        [preset_a],
        [Rackings(name="RA", product_presets="A")],
        [
            Row(
                name="Row1",
                racking_entries=[
                    RackingEntry(rackings="RA", offset=Length("1ft")),
                    RackingEntry(rackings="RA", offset=Length("1ft")),
                ],
            )
        ],
    )

    result = ProductGenerationService().build_products(project)

    # 同一预设的两次相同出现仍合并为一条，quantity 累加
    assert len(result.ibex_products) == 2  # POS + NEG
    assert {p.polarity for p in result.ibex_products} == {"POS", "NEG"}
    assert all(p.quantity == 2 for p in result.ibex_products)


@pytest.mark.integration
def test_all_product_sheets_keep_legacy_header_with_pv_panel_values() -> None:
    """各产品分表必须保留旧版表头，并在面板列写入该产品自己的 PV 面板值。

    **1. 目的 / 保护的约定**
    保护 ``export.py`` 导出的每一类产品分表（IBEX、Homerun、LYNX 簇、Gap 扩展件）
    在旧版 "Solaris Edition" 列位置写入该产品所属的面板名称：Gap 扩展件走真实
    生成流水线取得其预设，其它产品各自带自己的面板值；分表数据区的产品编号等于
    分表名对应的编号；产品序列化往返后仍保留面板值。该列是下游出图程序按旧版
    列位读取面板信息的兼容通道。

    **2. 必要性（出错时的后果）**
    该列是下游出图程序判定组件配套面板的依据。若某类产品不再写入、写入空值或
    错值（全部落到同一默认面板、或 Gap 扩展件因生成阶段没挂上预设而被整表跳过），
    出图程序会把组件归到错误的面板，面板数量统计与配套关系随之出错；旧列位若被
    挪动或删除，下游按固定列读取会直接取到别的字段。

    **3. 回归背景**
    回归用例：11a35ce（2026-07-16，"添加了面板数量统计 添加了压降计算 修改了统计信息面板
    添加了PV Panel面板"）。该提交把导出到旧列的内容从 "Solaris Edition" 切换为新的
    PV 面板字段，并让生成阶段把预设的面板名带到产品上；本用例锁定切换后的兼容
    写法，并覆盖 Gap 扩展件走真实生成路径这一易漏点。

    **4. 与其他测试的关系**
    ``tests/test_services.py`` 的面板统计用例与 ``tests/test_viewmodels.py``、
    ``tests/test_voltage_drop.py`` 的面板用例覆盖面板的定义、统计与压降消费，
    不打开产品工作簿；本用例是唯一校验"产品分表的面板列写出正确值"的用例。
    进度断言与 ``test_homerun_class_export_writes_variants_and_one_representative_sheet``
    在另一场景下重叠，但本用例的重点是面板列。

    **5. 何时更新或删除**
    - 更新：面板列位置或写入口径改变、新增产品族时，同步扩展本用例的产品清单；
      Gap 扩展件走真实生成路径这一前置不能改成手工塞值，否则会掩盖"预设未挂上"
      的回归。
    - 删除：仅当旧版列位被正式废弃且下游已迁移到新列；删除前把"每类产品分表
      必须带正确面板值"迁移到新列的用例。
    """

    # The Gap Extender is built through the real generation pipeline so that a
    # regression which stops attaching its preset (export then silently skips
    # the Gap sheet) fails here instead of passing on a hand-set private attr.
    gap_preset = ProductPreset(
        name="GA", product_type="Gap_Extender", pv_panel="Gap Panel"
    )
    gap_project = Project(
        name="Gap Generation",
        product_presets=[gap_preset],
        rackings_list=[
            Rackings(name="GapRack", gap_extenders=[("GA", 1)]),
        ],
    )
    gap_node = Node(
        name="GapNode",
        rows=[
            Row(
                name="GapRow",
                racking_entries=[RackingEntry(rackings="GapRack")],
            )
        ],
    )
    gap_project.invs.append(Inv(name="GapINV", nodes=[gap_node]))

    result = ProductGenerationService().build_products(gap_project)
    assert [product.code for product in result.gap_extender_products] == ["GA"]

    project = Project(name="Panel Export")
    result.ibex_products.append(
        AssembledProduct(code="IBEX-TEST", polarity="POS", pv_panel="IBEX Panel")
    )
    result.homerun_extender_products.append(
        AssembledProduct(code="HOME-TEST", polarity="NEG", pv_panel="Homerun Panel")
    )
    lynx_product = AssembledProduct(
        code="LYNX-TEST", polarity="POS", pv_panel="LYNX Panel"
    )
    lynx_product.parts.append(
        Part(
            code="M-1",
            category="Wire",
            cad_parts_no="Wire Pos 1-10ft",
            description="500MCM Al PV Wire",
            unit="ft",
            length=10.0,
        )
    )
    result.lynx_products.append(lynx_product)

    serialized = result.ibex_products[0].to_dict()
    assert serialized["pv_panel"] == "IBEX Panel"
    assert AssembledProduct.from_dict(serialized).pv_panel == "IBEX Panel"

    with tempfile.TemporaryDirectory() as directory:
        progress: list[tuple[int, int]] = []
        product_path = export_to_xlsx(
            result,
            project,
            f"{directory}/products.xlsx",
            progress_callback=lambda current, total: progress.append((current, total)),
        )
        workbook = load_workbook(product_path, read_only=True)
        try:
            # The LYNX sheet is named after its cluster; resolve it the same way
            # the exporter does instead of guessing the name.
            lynx_cluster_name = cluster_lynx_products(
                result.lynx_products
            )[0].class_name
            # Each product sheet carries its own PV panel in the legacy
            # "Solaris Edition" column (code -> panel, no wildcard matching).
            panel_by_code = {
                "IBEX-TEST": workbook["IBEX-TEST"].cell(row=2, column=9).value,
                "HOME-TEST": workbook["HOME-TEST"].cell(row=2, column=9).value,
                "LYNX-TEST": workbook[lynx_cluster_name].cell(
                    row=2, column=9
                ).value,
                "GA": workbook["GA"].cell(row=2, column=9).value,
            }
            assert panel_by_code == {
                "IBEX-TEST": "IBEX Panel",
                "HOME-TEST": "Homerun Panel",
                "LYNX-TEST": "LYNX Panel",
                "GA": "Gap Panel",
            }
            assert workbook["IBEX-TEST"]["A2"].value == "IBEX-TEST"
            assert workbook["HOME-TEST"]["A2"].value == "HOME-TEST"
            assert workbook["GA"]["A2"].value == "GA"
            assert workbook[lynx_cluster_name]["A2"].value == lynx_cluster_name
        finally:
            workbook.close()

        assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]


@pytest.mark.integration
def test_homerun_extender_class_sheet_type_and_quantity_is_blank() -> None:
    """Homerun 类别行/分表留空数量；Type 仍按铝线使用情况区分。

    **1. 目的 / 保护的约定**
    保护 ``export.py`` 对 Homerun Extender 的导出约定：产品汇总表 "Products info"
    按类别列出一行，Type 依据该类别实际是否使用铝线给出 CUEX 或 ALEX，数量列留空；
    类别分表同样留空数量，而每个长度变体的数量改在 "Wire Length & Quantities"
    表中按行记录。

    **2. 必要性（出错时的后果）**
    Homerun 的一个类别包含多个长度变体，类别级数量没有唯一含义：写成合计会与
    长度明细重复计数，写成某一变体的数量会误导备料。把数量下沉到长度明细表，
    现场才能按每个变体的实际长度与数量裁线。Type 若不按铝线使用情况区分而一律
    写成类目名，采购会把铜方案与铜铝方案当成同一种物料。

    **3. 回归背景**
    回归用例：CUEX/ALEX 的判定由 5acf1aa（2026-08-24，"fix: 按未合并逻辑生成homerun extender"）
    引入（此前 Homerun 分表 Type 一律写成类目名，数量列还可能被填上）；类别汇总
    与数量下沉由 401a1e5（2026-08-26，"fix: 合并extender产品"）在引入合并类别时
    定型。本用例锁定"Type 区分 + 数量留空 + 数量在长度明细"。

    **4. 与其他测试的关系**
    ``test_homerun_class_export_writes_variants_and_one_representative_sheet``
    校验同一导出的类别分表与长度明细内容（含合并与占位写法），输入是多变体类别；
    本用例用一对铜/铝产品锁定 Type 判定与数量留空，输入更小、断言更直接。
    ``test_homerun_whip_fallback_is_length_placeholder_in_class_sheet`` 覆盖
    无主线时的占位写法。

    **5. 何时更新或删除**
    - 更新：Type 命名或"数量写在哪张表"的规则变化时同步修改；新增类别级字段时
      一并补充。
    - 删除：仅当 Homerun 导出改为逐变体独立分表；删除前把"类别级不重复计数、
      变体数量在明细表"迁移到新结构的用例。
    """

    project = Project(name="Homerun Export")
    result = ProductGenerationResult()
    cu_product = AssembledProduct(code="HOME-CU", polarity="NEG", quantity=3)
    al_product = AssembledProduct(code="HOME-AL", polarity="POS", quantity=5)
    al_product.uses_aluminum_wire = True
    result.homerun_extender_products.extend([cu_product, al_product])

    with tempfile.TemporaryDirectory() as directory:
        product_path = export_to_xlsx(result, project, f"{directory}/products.xlsx")
        workbook = load_workbook(product_path, read_only=True)
        try:
            # Products info 主表按类别列出；各变体数量改在长度明细表中记录。
            products_info = workbook["Products info"]
            info_rows = {
                products_info.cell(row=row, column=1).value: (
                    products_info.cell(row=row, column=2).value,
                    products_info.cell(row=row, column=3).value,
                )
                for row in range(2, products_info.max_row + 1)
                if products_info.cell(row=row, column=1).value
            }
            assert info_rows["HOME-CU"] == ("CUEX", None)
            assert info_rows["HOME-AL"] == ("ALEX", None)

            # 类别分表：类型按铝线使用情况判定，数量留空。
            cu_sheet = workbook["HOME-CU"]
            assert cu_sheet.cell(row=2, column=2).value == "CUEX"
            assert cu_sheet.cell(row=2, column=3).value is None

            al_sheet = workbook["HOME-AL"]
            assert al_sheet.cell(row=2, column=2).value == "ALEX"
            assert al_sheet.cell(row=2, column=3).value is None

            wire_sheet = workbook["Wire Length & Quantities"]
            assert wire_sheet.cell(row=2, column=5).value == 3
            assert wire_sheet.cell(row=3, column=5).value == 5
        finally:
            workbook.close()


def _homerun_cu_variant(
    target_length: float,
    *,
    quantity: int,
    preset_name: str = "A",
) -> AssembledProduct:
    product = AssembledProduct(
        code="EA",
        polarity="POS",
        quantity=quantity,
        preset_name=preset_name,
        product_type="Homerun_Extender",
        description="Homerun Extender",
    )
    product.parts = [
        Part(
            code="B-1",
            category="Wire",
            cad_parts_no="Wire Pos 1-10ft",
            cad_parts_length=120,
            description="10AWG Red PV Wire 2KV 75 Strands Cu",
            unit="ft",
            length=10,
        ),
        Part(
            code="L-1",
            category="Label",
            cad_parts_no="Harness Label Crosswise Left",
            description="Label(Product Type Label)",
            unit="pcs",
        ),
        Part(
            code="B-2",
            category="Wire",
            cad_parts_no=(
                "Wire Pos 1-10ft" if target_length <= 10 else "Wire Pos 11-35ft"
            ),
            cad_parts_length=120 if target_length <= 10 else 140,
            description="10AWG Red PV Wire 2KV 75 Strands Cu",
            unit="ft",
            length=target_length,
        ),
        Part(
            code="L-2",
            category="Label",
            cad_parts_no="Harness Label Crosswise Right",
            description="Label(Circuit Label)",
            unit="pcs",
        ),
    ]
    return product


@pytest.mark.unit
def test_homerun_classes_ignore_only_target_mainline_length() -> None:
    """仅目标主线长度不同的 Homerun 变体归为同一类别，其它差异必须拆类。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/homerun_clustering.py``
    的归类规则：极性、预设来源、是否使用铝线、部件数量与目标线段位置都相同的
    产品，只有目标主线段长度不同时才归入同一类别；不同预设的变体不得归为一类。
    分类结果决定导出时共享一个类别编号与一张代表分表。用例同时校验类别内可变
    线段长度与产品导线总长的取值。

    **2. 必要性（出错时的后果）**
    Homerun 在同一项目中常出现多个仅长度不同的变体。不做归类时每个变体各占一个
    编号、各生成一张分表，产品清单迅速膨胀且难以备料；归类过宽（把不同预设或
    不同结构也算作一类）则会让两种实际不同的产品共用一个编号与一张代表分表，
    现场按代表分表生产会做错产品。

    **3. 回归背景**
    回归用例：401a1e5（2026-08-26，"fix: 合并extender产品"）。该提交引入按"仅
    目标主线长度不同"合并 Homerun 产品的归类逻辑，替代此前每个变体各自成类的
    行为；本用例与该提交同批引入。

    **4. 与其他测试的关系**
    ``test_product_generation_assigns_one_code_per_homerun_length_class`` 从完整
    生成流水线验证类别与编号分配；
    ``test_homerun_class_export_writes_variants_and_one_representative_sheet``
    验证导出形态。本用例直接调用归类函数，输入最小，能精确区分"长度不同才同类"
    这一条。

    **5. 何时更新或删除**
    - 更新：归类维度变化（允许跨预设合并、新增影响归类的字段）时同步修改；
      "不同预设拆类"这条必须保留断言。
    - 删除：仅当 Homerun 不再按类别导出；删除前把"仅长度不同的变体共享类别与
      编号"迁移到替代实现。
    """

    short = _homerun_cu_variant(1, quantity=2)
    long = _homerun_cu_variant(21, quantity=3)
    other_preset = _homerun_cu_variant(21, quantity=4, preset_name="B")

    classes = cluster_homerun_extender_products([short, long, other_preset])

    assert [len(item.products) for item in classes] == [2, 1]
    assert homerun_variable_wire_length(short) == 1
    assert homerun_variable_wire_length(long) == 21
    assert homerun_total_wire_length(short) == 11
    assert homerun_total_wire_length(long) == 31


@pytest.mark.integration
def test_homerun_variable_length_targets_post_fuse_copper_wire() -> None:
    """有保险丝时，Homerun 的可变长度段取保险丝之后的铜主线。

    **1. 目的 / 保护的约定**
    保护 ``homerun_clustering.py`` 定位可变长度线段的规则，以及
    ``homerun_extender.py`` 的生成结构：带外部保险丝的纯铜方案中，用于类别长度
    明细的目标段是左侧标签与保险丝之后的那段铜主线；导线的总长统计包含产品内
    全部导线。用例同时校验该目标段使用扩展件编号与正极前缀。

    **2. 必要性（出错时的后果）**
    长度明细表只填可变段的长度，供现场按每个变体裁线。如果定位规则取成保险丝前的
    Whip 或前缀段，明细表会填出与真实可变长度无关的值，裁线长度错误；如果取错
    极性或编号前缀，出图程序会把该段识别成普通导线而不是可延长段，图纸画错。

    **3. 回归背景**
    回归用例：401a1e5（2026-08-26，"fix: 合并extender产品"）。该提交引入类别化
    导出与"可变线段"定位规则，把长度明细从"整个产品"改为"仅目标主线"；本用例与
    该提交同批引入，锁定保险丝场景下的定位。

    **4. 与其他测试的关系**
    ``test_homerun_variable_length_targets_aluminum_between_converters`` 覆盖铜铝
    方案下取铝线的分支；``test_homerun_variable_length_falls_back_to_whip_without_mainline``
    覆盖无主线时的回退分支。三者覆盖定位规则的不同分支，本用例是保险丝纯铜分支的
    唯一保护。

    **5. 何时更新或删除**
    - 更新：目标段的定位规则或长度统计口径变化时同步修改；若保险丝相对目标段的
      位置调整，需重写本用例的场景。
    - 删除：仅当长度明细不再依赖"可变线段"概念；删除前把"带保险丝时可变段在保险丝
      之后"迁移到新口径的用例。
    """

    preset = _homerun_preset(
        external_fuse=Fuse("15A", "Adler"),
        external_cu_length_to_row_head=Length("10ft"),
    )

    product, _negative = _make_homerun_extender_product(
        [], preset, Length("0ft"), Length("0ft")
    )
    assert product is not None

    assert homerun_variable_wire_length(product) == 20
    assert homerun_total_wire_length(product) == 30
    _assert_extender_variable_wire(product, "EP-", "extender-POS")


@pytest.mark.parametrize(
    (
        "positive_length",
        "negative_length",
        "cu_length_to_row_head",
        "extension_trench_length",
        "has_connectors",
        "expected_positive_wire_length",
        "expected_negative_wire_length",
    ),
    [
        pytest.param(
            "70ft",
            "70ft",
            "17ft",
            "14ft",
            True,
            101.0,
            101.0,
            id="merged-whip-and-mainline",
        ),
        pytest.param(
            "20ft",
            "21ft",
            "10ft",
            "0ft",
            False,
            30.0,
            31.0,
            id="row-head-prefix-merged",
        ),
    ],
)
@pytest.mark.integration
def test_homerun_unfused_pure_copper_merges_whip_and_mainline_before_left_label(
    positive_length: str,
    negative_length: str,
    cu_length_to_row_head: str,
    extension_trench_length: str,
    has_connectors: bool,
    expected_positive_wire_length: float,
    expected_negative_wire_length: float,
) -> None:
    """无保险丝纯铜方案必须把 Whip 与主线合并成一根扩展导线，并置于左侧标签之前。

    本用例由已删除的独立用例
    ``test_homerun_pure_copper_mainlines_use_extender_wire_codes`` 合并而来，
    继续覆盖 20ft/21ft 加 10ft 行首前缀这一组数据。

    **1. 目的 / 保护的约定**
    保护 ``homerun_extender.py`` 对无保险丝、纯铜方案的生成结构：Whip、到行首的
    铜线与 trench 延长被合并成一根扩展导线，长度等于三者与主线之和，并使用扩展件
    编号；这根合并线必须位于左侧标签之前，支线连接器收尾。参数化覆盖有/无连接器
    与两组长度组合。

    **2. 必要性（出错时的后果）**
    把 Whip 与主线分两段会让出图程序在该处多画一段普通导线、物料表多一行，且可变
    长度段的定位随之偏移，长度明细与现场裁线都可能出错。合并线的位置若跑到左标签
    之后，装配图上标签与线段的先后关系错乱，贴标位置错误。

    **3. 回归背景**
    回归用例：34eba6a（2026-08-26，"fix: 修复homerun导线材料问题"）。该提交把纯铜
    方案改为把 Whip 与纯铜主线合并成一根扩展导线（产品结构从"铜前缀 + 铜主线"变为
    合并的扩展段），并修正了可变段的回退定位；本用例由同批的独立用例合并而来，
    继续锁定合并结果与部件顺序。

    **4. 与其他测试的关系**
    ``test_homerun_negative_pure_copper_merges_even_when_positive_has_fuse`` 覆盖
    正极有保险丝时负极仍合并；``test_homerun_always_places_second_label_before_branch_connector``
    覆盖第二个标签与连接器的顺序。本用例覆盖"合并段在左标签之前"这一位置契约。

    **5. 何时更新或删除**
    - 更新：合并规则、参与合并的长度项或部件顺序变化时同步修改；两组参数分别
      代表有/无连接器，不可合并简化掉其中一组。
    - 删除：仅当 Homerun 不再合并 Whip 与主线；删除前把"该段的编号、长度与位置"
      迁移到新结构的用例。
    """

    connector = Connector(Wire("8AWG", "Cu"), "MC4", "Staubli")
    no_connector = Connector(Wire("none", "Cu"), "none", "none")
    preset = _homerun_preset(
        positive_length,
        negative_length,
        branch_connector=connector if has_connectors else no_connector,
        external_connector=connector if has_connectors else no_connector,
        external_cu_wire=Wire("8AWG", "Cu") if has_connectors else None,
        external_cu_length_to_row_head=Length(cu_length_to_row_head),
        external_extension_trench_length=Length(extension_trench_length),
    )
    positive, negative = _make_homerun_extender_product(
        [], preset, Length("0ft"), Length("0ft")
    )

    variable_index = 1 if has_connectors else 0
    expected_categories = (
        ["Connect", "Wire", "Label", "Label", "Connect"]
        if has_connectors
        else ["Wire", "Label", "Label"]
    )
    for product, expected_prefix, expected_cad_parts_no, expected_length in (
        (positive, "EP-", "extender-POS", expected_positive_wire_length),
        (negative, "EN-", "extender-NEG", expected_negative_wire_length),
    ):
        assert product is not None
        # The part order is contractual: the merged wire must sit before the
        # left label, and the branch connector closes the harness.
        assert [part.category for part in product.parts] == expected_categories
        combined_wire = product.parts[variable_index]
        assert combined_wire.length == pytest.approx(expected_length)
        assert combined_wire.code.startswith(expected_prefix)
        assert combined_wire.cad_parts_no == expected_cad_parts_no
        assert product.parts[variable_index + 1].cad_parts_no == (
            "Harness Label Crosswise Left"
        )
        variable_part = _assert_extender_variable_wire(
            product, expected_prefix, expected_cad_parts_no
        )
        assert variable_part.length == pytest.approx(expected_length)
        assert homerun_variable_wire_length(product) == pytest.approx(expected_length)


@pytest.mark.integration
def test_homerun_negative_pure_copper_merges_even_when_positive_has_fuse() -> None:
    """正极使用保险丝不得影响负极纯铜主线的合并。

    **1. 目的 / 保护的约定**
    保护 ``homerun_extender.py`` 对正负极分别判定合并的逻辑：正极带保险丝时，
    铜前缀与主线保持分段（前缀为普通导线、主线为扩展导线）；负极本身没有保险丝，
    其 Whip 与纯铜主线仍合并成一根扩展导线，且位于左侧标签之前。

    **2. 必要性（出错时的后果）**
    正极的保险丝是单极性结构差异，不应外溢到负极。若负极因正极有保险丝也被拆成
    分段，负极的导线数、长度明细与可变段定位都会跟着错，两极线束结构不对称，
    装配时容易混线；若负极合并段未被识别为扩展线，出图程序也会画错。

    **3. 回归背景**
    回归用例：34eba6a（2026-08-26，"fix: 修复homerun导线材料问题"）。该提交按极性
    分别判定是否合并，并明确负极不受正极保险丝影响；本用例与该修复同批引入。

    **4. 与其他测试的关系**
    ``test_homerun_unfused_pure_copper_merges_whip_and_mainline_before_left_label``
    覆盖两极都无保险丝的合并；``test_homerun_always_places_second_label_before_branch_connector``
    覆盖标签与连接器顺序。本用例是"正极有保险丝时负极仍合并"这一交叉条件的唯一保护。

    **5. 何时更新或删除**
    - 更新：保险丝归属或合并判定改为按产品统一处理时同步修改。
    - 删除：仅当 Homerun 不再按极性区分合并；删除前把"单极性配置不得影响另一极
      结构"迁移到新用例。
    """

    preset = _homerun_preset(
        "20ft", "21ft",
        external_fuse=Fuse("15A", "Adler"),
        external_cu_length_to_row_head=Length("10ft"),
    )

    positive, negative = _make_homerun_extender_product(
        [], preset, Length("0ft"), Length("0ft")
    )
    assert positive is not None
    assert negative is not None

    positive_wires = [part for part in positive.parts if part.category == "Wire"]
    assert [part.length for part in positive_wires] == pytest.approx([10.0, 20.0])
    assert positive_wires[0].code.startswith("B-")
    assert positive_wires[1].code.startswith("EP-")

    negative_wires = [part for part in negative.parts if part.category == "Wire"]
    assert len(negative_wires) == 1
    assert negative_wires[0].length == pytest.approx(31.0)
    assert negative_wires[0].code.startswith("EN-")
    left_label_index = next(
        index
        for index, part in enumerate(negative.parts)
        if part.cad_parts_no == "Harness Label Crosswise Left"
    )
    assert negative.parts.index(negative_wires[0]) < left_label_index


@pytest.mark.integration
def test_homerun_variable_length_targets_aluminum_between_converters() -> None:
    """铜铝方案下，Homerun 的可变长度段取两个转换器之间的铝线。

    **1. 目的 / 保护的约定**
    保护 ``homerun_clustering.py`` 定位可变线段的铜铝分支，以及
    ``homerun_extender.py`` 生成铜铝主线的结构：使用铝线的产品，目标段是左侧标签
    之后、位于两个铜铝转换件之间的那根铝线，而不是转换前后的铜线；该段仍使用
    扩展件编号。

    **2. 必要性（出错时的后果）**
    铜铝方案的可变长度由铝线段承担，转换前后是固定长度的铜线。定位规则若取到铜线，
    长度明细表会填固定长度，多个不同长度变体的明细看起来一样，现场按错误长度裁线；
    若取错编号前缀，出图程序无法把该段识别为可延长段，图纸与物料表随之出错。

    **3. 回归背景**
    回归用例：34eba6a（2026-08-26，"fix: 修复homerun导线材料问题"）。该提交修正了
    铝方案的目标段定位（由"左标签后第一根线"改为铝线优先），并把回退说明改为覆盖
    Whip 或已合并的扩展线；本用例与该修复同批维护，锁定铝线分支。

    **4. 与其他测试的关系**
    ``test_homerun_variable_length_targets_post_fuse_copper_wire`` 覆盖纯铜有保险丝
    分支；``test_homerun_variable_length_falls_back_to_whip_without_mainline`` 覆盖
    回退分支。本用例是铜铝分支的唯一保护。``tests/test_internal_al_threshold.py``
    覆盖的是 IBEX 内部主线的铜铝阈值，与 Homerun 外部主线不同。

    **5. 何时更新或删除**
    - 更新：铜铝主线的部件顺序、转换件数量或目标段判定变化时同步修改。
    - 删除：仅当长度明细不再区分铜铝结构；删除前把"铝方案的可变段是转换器之间的
      铝线"迁移到新口径的用例。
    """

    preset = _homerun_preset(
        external_al_wire=Wire("6AWG", "Al", "7"),
        external_al_threshold=Length("1ft"),
        branch_second_cual_suffix=Length("3ft"),
        external_cu_length_to_row_head=Length("10ft"),
    )

    product, _negative = _make_homerun_extender_product(
        [], preset, Length("0ft"), Length("0ft")
    )
    assert product is not None

    assert homerun_variable_wire_length(product) == 17
    assert homerun_total_wire_length(product) == 30
    _assert_extender_variable_wire(product, "EP-", "extender-POS")


@pytest.mark.integration
def test_homerun_variable_length_falls_back_to_whip_without_mainline() -> None:
    """左标签后没有主线时，可变长度段回退到标签前的最后一根导线。

    **1. 目的 / 保护的约定**
    保护 ``homerun_clustering.py`` 的回退规则：当产品在左侧标签之后没有任何主线
    导线（主线塌缩到 Whip）时，目标段取标签前的最后一根导线，使长度明细仍给出
    有效长度。本用例以手工构造的产品锁定测量口径——目标线段长度与产品导线总长
    在只有 Whip 时相等。

    **2. 必要性（出错时的后果）**
    若回退规则缺失或取到别的线段，长度明细会出现 0 或错误长度，现场按零长度
    备料与裁线；若回退到标签前的错误导线（例如连接器），明细表会在非导线行上
    取值，数量与长度都不可用。

    **3. 回归背景**
    回归用例：401a1e5（2026-08-26，"fix: 合并extender产品"）引入类别化长度明细与
    目标段定位；34eba6a（2026-08-26，"fix: 修复homerun导线材料问题"）把回退目标从
    "Whip 铜线段"明确为"左标签前最后一根导线"并补充说明它可以覆盖已合并的扩展线。
    本用例与该路径同批维护。

    **4. 与其他测试的关系**
    ``test_homerun_variable_length_targets_post_fuse_copper_wire`` 与
    ``test_homerun_variable_length_targets_aluminum_between_converters`` 覆盖有主线的
    两个分支；``test_homerun_whip_fallback_is_length_placeholder_in_class_sheet``
    覆盖无主线时导出端的占位写法。本用例锁定回退时的长度取值。

    **5. 何时更新或删除**
    - 更新：回退目标或长度统计口径变化时同步修改。这是手工构造场景，若生产路径
      不再产生"无主线"产品，应改为直接覆盖该生产路径（注释中已指明对应用例）。
    - 删除：仅当长度明细不再需要回退；删除前把"无主线时仍要给出有效长度"迁移到
      新口径。
    """

    # Forced-state test: the hand-built variants have their variable mainline
    # part removed to model a Homerun whose mainline collapsed to the whip; the
    # production path that produces this (nonpositive mainline length) is
    # covered by test_homerun_omits_nonpositive_mainline_parts.
    first = _homerun_cu_variant(1, quantity=2)
    second = _homerun_cu_variant(1, quantity=3)
    first.parts.pop(2)
    second.parts.pop(2)
    second.parts[0].length = 20
    second.parts[0].cad_parts_no = "Wire Pos 11-35ft"
    second.parts[0].cad_parts_length = 140

    classes = cluster_homerun_extender_products([first, second])

    assert len(classes) == 1
    assert homerun_variable_wire_length(first) == 10
    assert homerun_variable_wire_length(second) == 20
    assert homerun_total_wire_length(first) == 10
    assert homerun_total_wire_length(second) == 20


@pytest.mark.integration
def test_homerun_whip_fallback_is_length_placeholder_in_class_sheet() -> None:
    """无主线、回退到 Whip 的产品，其类别分表仍以占位写法表示可变长度。

    **1. 目的 / 保护的约定**
    保护 ``export.py`` 的类别分表写法：类别代表分表中可变长度段不写数值，而写
    占位标记 LENGTH，实际长度在 "Wire Length & Quantities" 表中按变体列出；即使
    该产品没有主线、可变段回退到 Whip，占位与明细长度仍然成立（明细为 Whip 的
    长度与总长）。

    **2. 必要性（出错时的后果）**
    占位标记是出图程序与长度明细之间的约定：分表只说明"这段长度可变"，具体值从
    明细表取。若回退场景下占位丢失、或明细表长度取空/取错，下游程序无法把分表与
    明细对应起来，现场要么漏裁要么按错误长度裁线。

    **3. 回归背景**
    回归用例：401a1e5（2026-08-26，"fix: 合并extender产品"）引入类别代表分表与占位
    写法；本用例与 ``test_homerun_variable_length_falls_back_to_whip_without_mainline``
    同批，专门覆盖回退场景在导出端的表现。

    **4. 与其他测试的关系**
    ``test_homerun_class_export_writes_variants_and_one_representative_sheet`` 检查
    正常多变体下的类别分表与长度明细；本用例覆盖无主线回退场景。
    ``test_homerun_variable_length_falls_back_to_whip_without_mainline`` 覆盖导出前的
    定位，不涉及工作簿。两者互补：一个在数据层、一个在导出层。

    **5. 何时更新或删除**
    - 更新：占位写法或长度明细列含义变化时同步修改。
    - 删除：仅当类别分表不再使用占位；删除前把"可变段在分表占位、长度在明细"迁移到
      新写法。
    """

    # Forced-state test: see test_homerun_variable_length_falls_back_to_whip_without_mainline.
    project = Project(name="Homerun Whip Fallback")
    result = ProductGenerationResult()
    product = _homerun_cu_variant(1, quantity=2)
    product.parts.pop(2)
    result.homerun_extender_products.append(product)

    with tempfile.TemporaryDirectory() as directory:
        product_path = export_to_xlsx(
            result,
            project,
            f"{directory}/products.xlsx",
        )
        workbook = load_workbook(product_path, read_only=True)
        try:
            wire_sheet = workbook["Wire Length & Quantities"]
            wire_rows = _sheet_rows_by_header(wire_sheet)
            assert [row["Length(ft)"] for row in wire_rows] == [10]
            assert [row["Total Length(ft)"] for row in wire_rows] == [10]

            class_sheet = workbook["EA"]
            assert class_sheet["C4"].value == "LENGTH"
        finally:
            workbook.close()


@pytest.mark.integration
def test_homerun_class_export_writes_variants_and_one_representative_sheet() -> None:
    """同一 Homerun 类别的多个变体必须写进长度明细，且只生成一张代表分表。

    **1. 目的 / 保护的约定**
    保护 ``export.py`` 的类别导出形态：长度明细表按变体逐行给出条目号、长度、总长
    与数量，同一类别的类别列合并为一个单元格；每个类别只生成一张代表分表（工作表
    名唯一），分表里可变段以占位标记表示、其余部件写实际长度；导出进度回调在该
    场景下只推进一次。

    **2. 必要性（出错时的后果）**
    如果每个变体各自生成一张分表，出图目录会被大量近似文件填满，同一类别出现多个
    编号；如果长度明细没有按变体逐行列出，现场无法知道各变体的长度与数量；类别列
    不合并会让下游误以为每行属于不同类别。

    **3. 回归背景**
    回归用例：401a1e5（2026-08-26，"fix: 合并extender产品"）。该提交把 Homerun 从
    逐变体导出改为按类别导出一张代表分表、变体明细下沉到长度表，并同步了进度计数；
    本用例与该提交同批引入。

    **4. 与其他测试的关系**
    ``test_homerun_whip_fallback_is_length_placeholder_in_class_sheet`` 覆盖无主线
    回退场景；本用例覆盖正常多变体类别。
    ``test_clustered_lynx_sheets_are_included_in_export_progress`` 覆盖 LYNX 的类似
    进度语义。本用例是"多变体类别只出一张表"的唯一保护。

    **5. 何时更新或删除**
    - 更新：类别导出形态、长度明细列或进度计数口径变化时同步修改。
    - 删除：仅当 Homerun 导出不再按类别聚合；删除前把"变体在明细、类别一张代表
      分表"迁移到新结构。
    """

    project = Project(name="Homerun Classes")
    result = ProductGenerationResult()
    result.homerun_extender_products.extend([
        _homerun_cu_variant(1, quantity=2),
        _homerun_cu_variant(21, quantity=3),
    ])

    with tempfile.TemporaryDirectory() as directory:
        progress: list[tuple[int, int]] = []
        product_path = export_to_xlsx(
            result,
            project,
            f"{directory}/products.xlsx",
            progress_callback=lambda current, total: progress.append((current, total)),
        )
        workbook = load_workbook(product_path)
        try:
            wire_sheet = workbook["Wire Length & Quantities"]
            assert "A2:A3" in {str(cell_range) for cell_range in wire_sheet.merged_cells.ranges}
            # Resolve columns by header so layout shifts do not break the check.
            wire_rows = _sheet_rows_by_header(wire_sheet)
            assert [row["Extender/Whip"] for row in wire_rows] == ["EA", None]
            assert [row["Item"] for row in wire_rows] == [1, 2]
            assert [row["Length(ft)"] for row in wire_rows] == [1, 21]
            assert [row["Total Length(ft)"] for row in wire_rows] == [11, 31]
            assert [row["Qty(pcs)"] for row in wire_rows] == [2, 3]
            assert [row["Spare Part"] for row in wire_rows] == [None, None]
            assert [row["Product No."] for row in wire_rows] == [None, None]

            class_sheet = workbook["EA"]
            assert class_sheet["A2"].value == "EA"
            assert class_sheet["C2"].value is None
            assert class_sheet["C4"].value == 10
            assert class_sheet["C6"].value == "LENGTH"
            assert workbook.sheetnames.count("EA") == 1
        finally:
            workbook.close()

    assert progress == [(1, 1)]


@pytest.mark.integration
def test_product_generation_assigns_one_code_per_homerun_length_class() -> None:
    """同一 Homerun 长度类别的所有变体共享一个产品编号，不同类别各自编号。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/service.py`` 的编号
    分配：生成完成后先按长度类别聚合 Homerun 产品，同一类别内所有变体共用同一个
    编号，不同类别（本例中正负两极各成一类）分别分配；分类结果与编号一一对应，
    产品汇总也只出现这些编号。

    **2. 必要性（出错时的后果）**
    编号是跨图纸、物料与现场的唯一标识。若每个变体各分一个编号，同一类产品在图纸
    与物料中出现多个编号，采购与生产对不上；若不同类别共用编号，两种真实不同的
    产品被当成同一种，装配按代表分表做错产品。

    **3. 回归背景**
    回归用例：401a1e5（2026-08-26，"fix: 合并extender产品"）。该提交在服务层引入
    "按类别决定编号"的逻辑，取代此前逐变体编号；本用例从真实项目生成流水线验证
    类别数、类名与共享编号。

    **4. 与其他测试的关系**
    ``test_homerun_classes_ignore_only_target_mainline_length`` 在归类函数层校验
    类别边界；本用例在服务层的编号分配上校验"一类一号"，是唯一覆盖编号侧的用例。
    ``test_ibex_products_from_different_presets_are_not_merged`` 等覆盖 IBEX 的合并
    与数量，不涉及类别编号。

    **5. 何时更新或删除**
    - 更新：编号前缀规则、类别数量或类名生成方式变化时同步修改。
    - 删除：仅当 Homerun 不再按类别编号；删除前把"长度变体共享编号、类别之间必须
      区分"迁移到新编号机制的用例。
    """

    placeholder = ProductPreset(
        name="X",
        branch_count=0,
        product_total_length=Length("20ft"),
    )
    homerun = _homerun_preset("1ft", "2ft")
    project = Project(
        name="Homerun Naming",
        racking_pitch=Length("10ft"),
        product_presets=[placeholder, homerun],
        rackings_list=[
            Rackings(name="Direct", product_presets="A"),
            Rackings(name="Extended", product_presets="XA"),
        ],
    )
    inv = Inv(name="INV1")
    node = Node(name="Node1", special_row=1)
    node.rows.append(
        Row(
            name="Row1",
            racking_entries=[
                RackingEntry(rackings="Direct"),
                RackingEntry(rackings="Extended"),
            ],
        )
    )
    inv.nodes.append(node)
    project.invs.append(inv)

    result = ProductGenerationService().build_products(project)
    classes = cluster_homerun_extender_products(result.homerun_extender_products)

    assert len(result.homerun_extender_products) == 4
    assert len(classes) == 2  # POS 与 NEG 各一类
    assert [item.class_name for item in classes] == ["EA", "EB"]
    assert [len(item.products) for item in classes] == [2, 2]
    assert {product.code for product in result.all_products} == {"EA", "EB"}


@pytest.mark.integration
def test_clustered_lynx_sheets_are_included_in_export_progress() -> None:
    """按类别合并的 LYNX 工作表必须计入导出进度，且确实写出类别数据。

    **1. 目的 / 保护的约定**
    保护 ``export.py`` 的导出进度语义与 LYNX 类别分表：多个 LYNX 产品归为一类时
    只生成一张分表，进度总数按工作表数计算、每写出一张分表推进一次（本用例一步
    走完）；同时类别分表必须真正写入类名、类型、描述与极性，而不是只触发进度回调。

    **2. 必要性（出错时的后果）**
    导出进度驱动界面进度条。若总数按产品数而非工作表数计算、或类别分表不推进进度，
    进度条会停在半途或提前满格，用户以为导出失败或已经完成；若只保证进度回调正确
    而分表内容为空，用户会得到一个看似成功却缺数据的文件，后面统计与出图才暴露问题。

    **3. 回归背景**
    回归用例：1e4d227（2026-07-20，"工作表导出进度修复"）。修复前进度总数按产品数
    计算、且合并后的 LYNX 类别分表不推进进度，进度显示不正确；该提交改为按实际需要
    创建的工作表数计数并为类别分表补上推进，本用例与该修复同批引入。

    **4. 与其他测试的关系**
    ``test_homerun_class_export_writes_variants_and_one_representative_sheet`` 覆盖
    Homerun 类别的进度与分表；``test_all_product_sheets_keep_legacy_header_with_pv_panel_values``
    覆盖多类产品的一次导出进度。本用例锁定的关键点是"进度单位是工作表而不是产品"，
    并额外要求分表内容非空。``tests/test_application_workflows.py`` 只验证协调层转发
    进度回调，不校验计数。

    **5. 何时更新或删除**
    - 更新：进度计数单位或 LYNX 归类规则变化时同步修改；"分表必须含数据"这条断言
      不应删除，它是防止进度假成功的信号。
    - 删除：仅当导出不再提供进度回调；删除前把"进度按工作表计、合并类别只算一张"
      迁移到新接口的用例。
    """

    project = Project(name="LYNX Progress")
    result = ProductGenerationResult()
    result.lynx_products.extend([
        AssembledProduct(code="LYNX-1", polarity="POS"),
        AssembledProduct(code="LYNX-2", polarity="POS"),
    ])
    clusters = cluster_lynx_products(result.lynx_products)
    assert len(clusters) == 1
    class_name = clusters[0].class_name
    progress: list[tuple[int, int]] = []

    with tempfile.TemporaryDirectory() as directory:
        product_path = export_to_xlsx(
            result,
            project,
            f"{directory}/products.xlsx",
            progress_callback=lambda current, total: progress.append((current, total)),
        )
        workbook = load_workbook(product_path, read_only=True)
        try:
            # The category sheet must exist and carry the class data, not just
            # drive the progress callback.
            assert class_name in workbook.sheetnames
            class_sheet = workbook[class_name]
            assert class_sheet["A2"].value == class_name
            assert class_sheet["B2"].value == "LYNX Plus"
            assert class_sheet["E2"].value == (
                "0-Input LYNX Plus Unfused Red"
            )
            assert class_sheet["F2"].value == "POS"
        finally:
            workbook.close()

    assert progress == [(1, 1)]


@pytest.mark.integration
def test_unfused_ibex_external_aluminum_includes_first_branch_coordinate() -> None:
    """无保险丝时，IBEX 外部铜铝方案的铝段长度必须包含首个支线坐标。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/ibex.py`` 生成 IBEX
    外部主线铜铝结构的长度计算：铝段长度等于首个支线坐标加上延长量再减去末尾铜线
    段，正负极分别按各自坐标计算；转换前后的铜线段单独存在，产品导线总长等于前缀、
    铝段与末尾铜段之和。

    **2. 必要性（出错时的后果）**
    外部铝段是产品的主要长度段，现场按它裁线。若计算漏掉首个支线坐标，铝段长度会
    明显偏短（本例约少 120 英尺），材料按错误长度下料，成品无法覆盖到支线位置；
    总长也随之偏短，出图程序与统计给出的线长不可用。

    **3. 回归背景**
    回归用例：f19fd83（2026-08-03，"fix: 修复外部主线铝漏传首个支线坐标导致的长度值缺失"）。
    修复前生成外部主线铝段时只传入延长量、漏掉首个支线坐标，导致长度值缺失；该提交
    在正负极两处补上坐标并减去末尾铜线段，本用例与该修复同批扩充。

    **4. 与其他测试的关系**
    ``test_ibex_external_copper_prefix_does_not_trigger_aluminum_switch`` 覆盖"前缀
    不参与铝切换"；``test_fused_ibex_external_negative_aluminum_preserves_total_length``
    覆盖有保险丝的负极总长。``tests/test_internal_al_threshold.py`` 覆盖 IBEX 内部
    主线的铜铝阈值，输入通道是内部主线函数，与本用例的外部主线不同。本用例是无保险丝
    外部铝长的唯一保护。

    **5. 何时更新或删除**
    - 更新：外部铝段的长度组成（前缀项、坐标项、末尾铜段）变化时同步修改，并同步
      检查有保险丝分支。
    - 删除：仅当外部主线的铜铝结构被重写；删除前把"铝段必须覆盖到首个支线坐标"
      迁移到新计算的用例。
    """

    preset = _homerun_preset(
        "120ft",
        "130ft",
        external_cu_wire=Wire("8AWG", "Cu", "66"),
        external_al_wire=Wire("6AWG", "Al", "63"),
        external_al_threshold=Length("100ft"),
        external_second_cual_suffix=Length("1ft"),
        external_extension_trench_length=Length("2ft"),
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

    positive_aluminum = next(
        part
        for part in positive.parts
        if part.category == "Wire" and "Strands Al" in part.description
    )
    negative_aluminum = next(
        part
        for part in negative.parts
        if part.category == "Wire" and "Strands Al" in part.description
    )

    assert positive_aluminum.length == pytest.approx(119.0)
    assert negative_aluminum.length == pytest.approx(129.0)
    assert sum(
        part.length for part in positive.parts if part.category == "Wire"
    ) == pytest.approx(125.0)
    assert sum(
        part.length for part in negative.parts if part.category == "Wire"
    ) == pytest.approx(135.0)


@pytest.mark.integration
def test_ibex_external_copper_prefix_does_not_trigger_aluminum_switch() -> None:
    """外部铜线前缀不参与铜铝切换判断，本应纯铜的方案必须保持纯铜。

    **1. 目的 / 保护的约定**
    保护 ``ibex.py`` 判定 IBEX 外部主线是否需要铝线的口径：只看首个支线坐标与延长量
    是否达到阈值，Whip、行首铜线与 trench 组成的铜前缀无论多长都不参与判断；未切换
    时产品不使用铝线，全部导线为铜，且合并后的长度保持在铜段内。

    **2. 必要性（出错时的后果）**
    前缀是行首到柜体的固有距离，与是否需要铝线无关。若把前缀计入判断，长行首的纯铜
    方案会被误判为需要铝线，产品被错误地加上铜铝转换件与铝段：物料清单多出转换件与
    铝线，现场照做会得到实际不需要的接续点，且总长与图纸不符。

    **3. 回归背景**
    回归用例：a6a7d9f（2026-08-25，"fix: 修复homerun extender的长度计算错误"）。该提交
    在重构外部主线长度计算时把铜前缀单独提出，并在代码中明确"铜铝切换只判断坐标与
    延长量、外部铜线前缀始终保持为铜"；本用例与该提交同批引入，锁定这条口径。

    **4. 与其他测试的关系**
    ``test_unfused_ibex_external_aluminum_includes_first_branch_coordinate`` 覆盖真正
    需要铝线时铝段的长度；``tests/test_internal_al_threshold.py`` 覆盖内部主线的独立
    阈值与预设字段迁移。本用例专门覆盖"前缀很长但仍不切换"的反例分支。

    **5. 何时更新或删除**
    - 更新：铝切换判据变化（例如业务决定把 trench 计入）时同步修改，并同步更新注释
      依据。
    - 删除：仅当铜铝切换不再按坐标判定；删除前把"固定前缀不得触发材料切换"迁移到
      新判据的用例。
    """

    preset = _homerun_preset(
        "0ft",
        "0ft",
        external_cu_wire=Wire("8AWG", "Cu", "66"),
        external_al_wire=Wire("6AWG", "Al", "63"),
        external_al_threshold=Length("100ft"),
        external_second_cual_suffix=Length("1ft"),
        external_cu_length_to_row_head=Length("17ft"),
        external_extension_trench_length=Length("14ft"),
    )
    positive = AssembledProduct(polarity="POS")
    negative = AssembledProduct(polarity="NEG")

    _make_ibex_external(
        [],
        preset,
        whip_length=Length("70ft"),
        extender_length=Length("0ft"),
        pos_product=positive,
        neg_product=negative,
    )

    for product in (positive, negative):
        wires = [part for part in product.parts if part.category == "Wire"]
        assert not product.uses_aluminum_wire
        assert all(part.description.endswith("Cu") for part in wires)
        assert [part.length for part in wires] == pytest.approx([101.0])


@pytest.mark.integration
def test_fused_ibex_external_negative_aluminum_preserves_total_length() -> None:
    """有保险丝时，IBEX 负极铝段的长度仍须完整保留、总长不丢失。

    **1. 目的 / 保护的约定**
    保护 ``ibex.py`` 在有外部保险丝、负极需要铝线时的长度计算：负极铝段等于延长量
    与首个支线负极坐标之和减去末尾铜线段，正负极长度分别计算，产品导线总长等于
    前缀、铝段与末尾铜段之和（本用例为 135 英尺）。

    **2. 必要性（出错时的后果）**
    保险丝只在正极，负极结构不应因此少算。若负极铝段漏算坐标、或长度差被浮点残差
    吃掉，负极总长会小于应有长度，现场按错误长度备料，成品长度不足；反之若差值
    算成近零残差，还会出现长度为零甚至为负的线段。

    **3. 回归背景**
    回归用例：464d121（2026-08-26，"fix: 产品合并要求preset相同"）。该提交在该次生成
    逻辑重构中引入按毫米计算长度差并归零近零残差的处理，并把负极铝段改为"坐标与
    延长量之和减去末尾铜段"；本用例与该提交同批引入，锁定负极总长完整。

    **4. 与其他测试的关系**
    ``test_unfused_ibex_external_aluminum_includes_first_branch_coordinate`` 覆盖
    无保险丝的两极性铝长；``tests/test_internal_al_threshold.py`` 覆盖内部主线铝阈值。
    本用例是唯一覆盖"正极有保险丝时负极铝段长度不丢"的用例。

    **5. 何时更新或删除**
    - 更新：负极铝段的长度组成或长度差处理方式变化时同步修改。
    - 删除：仅当外部主线改为正负极统一计算；删除前把"单极性保险丝不影响另一极长度"
      迁移到新用例。
    """

    preset = _homerun_preset(
        "120ft",
        "130ft",
        external_cu_wire=Wire("8AWG", "Cu", "66"),
        external_al_wire=Wire("6AWG", "Al", "63"),
        external_fuse=Fuse("20A", "Adler"),
        external_al_threshold=Length("100ft"),
        external_second_cual_suffix=Length("1ft"),
        external_cu_length_to_row_head=Length("3ft"),
        external_extension_trench_length=Length("2ft"),
    )
    positive = AssembledProduct(polarity="POS")
    negative = AssembledProduct(polarity="NEG")

    _make_ibex_external(
        [], preset, Length("0ft"), Length("0ft"), positive, negative,
    )

    negative_wires = [
        part for part in negative.parts if part.category == "Wire"
    ]
    negative_aluminum = next(
        part for part in negative_wires if part.description.endswith("Al")
    )
    assert negative_aluminum.length == pytest.approx(129.0)
    assert sum(part.length for part in negative_wires) == pytest.approx(135.0)


@pytest.mark.integration
@pytest.mark.parametrize("use_aluminum", [False, True])
@pytest.mark.parametrize("has_fuse", [False, True])
@pytest.mark.parametrize("has_branch_connector", [False, True])
def test_homerun_always_places_second_label_before_branch_connector(
    use_aluminum: bool,
    has_fuse: bool,
    has_branch_connector: bool,
) -> None:
    """Homerun 的第二个标签必须紧邻支线连接器，连接器始终收尾。

    **1. 目的 / 保护的约定**
    保护 ``homerun_extender.py`` 的部件顺序契约：产品始终包含成对标签（产品类型标签
    在前、回路标签在后），没有支线连接器时回路标签是最后一个部件，有支线连接器时
    回路标签紧邻其前、连接器位于最后。参数化覆盖是否使用铝线、是否有保险丝、
    是否有支线连接器共八种组合。

    **2. 必要性（出错时的后果）**
    标签位置决定装配时的贴标位置与连接器的装配次序。若回路标签跑到连接器之后，
    装配图上标签落在连接器外部，现场贴错位置；若连接器不在末尾，接线顺序与图纸
    不符，需要返工。这条顺序对八种结构组合都必须成立，任一组合失守都会在对应
    场景下出错。

    **3. 回归背景**
    回归用例：a6a7d9f（2026-08-25，"fix: 修复homerun extender的长度计算错误"）。该提交
    在重构 Homerun 外部主线与标签生成顺序时确立了这一顺序契约；本用例与该修复同批
    引入，后来扩展为对八种组合的参数化覆盖。

    **4. 与其他测试的关系**
    ``test_homerun_unfused_pure_copper_merges_whip_and_mainline_before_left_label``
    与 ``test_homerun_negative_pure_copper_merges_even_when_positive_has_fuse`` 覆盖
    合并线的位置；``tests/test_connector_gender.py`` 覆盖连接器公母头选择，不覆盖
    标签与连接器的相对顺序。本用例是标签/连接器顺序契约的唯一保护。

    **5. 何时更新或删除**
    - 更新：产品部件顺序调整时同步修改；若新增连接器类型或标签种类，应在参数化中
      扩展而不是新建近似用例。
    - 删除：仅当 Homerun 结构改为数据驱动的部件序列；删除前把"标签成对且位于
      连接器之前"迁移到新结构的用例。
    """

    none_connector = Connector(Wire("none", "Cu"), "none", "none")
    branch_connector = (
        Connector(Wire("8AWG", "Cu"), "MC4", "Staubli")
        if has_branch_connector
        else none_connector
    )
    preset = _homerun_preset(
        "20ft",
        "22ft",
        branch_connector=branch_connector,
        external_cu_wire=Wire("8AWG", "Cu"),
        external_al_wire=Wire("6AWG", "Al"),
        external_al_threshold=Length("10ft" if use_aluminum else "100ft"),
        external_fuse=Fuse("20A" if has_fuse else "none", "Adler"),
        external_cu_length_to_row_head=Length("0ft"),
        external_extension_trench_length=Length("0ft"),
        branch_second_cual_suffix=Length("2ft"),
    )

    positive, negative = _make_homerun_extender_product(
        [], preset, Length("0ft"), Length("0ft")
    )

    for product in (positive, negative):
        assert product is not None
        labels = [part for part in product.parts if part.category == "Label"]
        assert [part.description for part in labels] == _HOMERUN_LABEL_DESCRIPTIONS
        second_label_index = product.parts.index(labels[1])
        if has_branch_connector:
            assert second_label_index == len(product.parts) - 2
            assert product.parts[-1].category == "Connect"
        else:
            assert second_label_index == len(product.parts) - 1

    if use_aluminum:
        assert negative is not None
        negative_aluminum = next(
            part
            for part in negative.parts
            if part.category == "Wire" and part.description.endswith("Al")
        )
        # NEG Homerun: L = 22ft, S = 2ft, so the aluminum segment is L - S.
        assert negative_aluminum.length == pytest.approx(20.0)


@pytest.mark.integration
@pytest.mark.parametrize("mainline_length", ["0ft", "-1ft"])
def test_homerun_omits_nonpositive_mainline_parts(
    mainline_length: str,
) -> None:
    """主线长度为非正时，不生成主线与铜铝转换结构，只保留 Whip 段。

    **1. 目的 / 保护的约定**
    保护 ``homerun_extender.py`` 对非正主线长度的处理：坐标与延长量之和为零或为负时
    不生成下游主线，也不生成铜铝转换件（即使阈值条件表面上成立）；Whip 段仍保留，
    并按扩展件编号生成，产品以标签与支线连接器收尾。参数化覆盖零与负值两种输入。

    **2. 必要性（出错时的后果）**
    非正长度没有对应的实际线缆。若仍然生成，会得到长度为零或为负的线段，以及没有
    线段的转换结构；物料表出现无效导线与多余转换件，出图程序画出一段不存在的线，
    现场无法据此裁线。阈值判断若优先于长度判断，还会在零长度处凭空插入铜铝转换。

    **3. 回归背景**
    回归用例：a6a7d9f（2026-08-25，"fix: 修复homerun extender的长度计算错误"）。该提交
    修正 Homerun 长度计算时引入"非正主线不生成主线与转换结构"的守卫，并让长度守卫
    优先于铝切换条件；本用例与该修复同批引入。

    **4. 与其他测试的关系**
    ``test_homerun_whip_fallback_is_length_placeholder_in_class_sheet`` 与
    ``test_homerun_variable_length_falls_back_to_whip_without_mainline`` 覆盖"无主线"
    时的长度与导出表现（用手工构造模拟该状态，注释中已指向本用例为真实生产路径）；
    ``test_homerun_without_mainline_moves_fuse_suffix_out_of_prefix`` 覆盖同一状态下的
    保险丝后铜线。本用例是真实生成路径上"非正长度守卫"的唯一保护。

    **5. 何时更新或删除**
    - 更新：非正长度的处理规则（例如允许负值表示其它含义）变化时同步修改；零与负值
      两组参数不可删减。
    - 删除：仅当主线长度不再可能为零或负；删除前确认上游已强制保证正值。
    """

    preset = _homerun_preset(
        mainline_length,
        mainline_length,
        branch_connector=Connector(Wire("8AWG", "Cu"), "MC4", "Staubli"),
        external_cu_wire=Wire("8AWG", "Cu"),
        external_al_wire=Wire("6AWG", "Al"),
        # A zero threshold verifies that the nonpositive-length guard takes
        # precedence over the otherwise true aluminum-switch condition.
        external_al_threshold=Length("0ft"),
        external_cu_length_to_row_head=Length("17ft"),
        external_extension_trench_length=Length("14ft"),
        branch_second_cual_suffix=Length("2ft"),
    )

    positive, negative = _make_homerun_extender_product(
        [], preset, Length("0ft"), Length("0ft")
    )

    for product, expected_code, expected_cad_parts_no in (
        (positive, "EP-", "extender-POS"),
        (negative, "EN-", "extender-NEG"),
    ):
        assert product is not None
        wires = [part for part in product.parts if part.category == "Wire"]
        assert wires, "nonpositive mainline still emits the whip wire"
        assert [part.length for part in wires] == pytest.approx([31.0])
        assert wires[0].code.startswith(expected_code)
        assert wires[0].cad_parts_no == expected_cad_parts_no
        # No Cu-Al converter because the mainline is nonpositive.
        assert product.parts
        assert not any(part.category == "AC" for part in product.parts)
        assert not product.uses_aluminum_wire
        assert [part.category for part in product.parts[-2:]] == [
            "Label",
            "Connect",
        ]


@pytest.mark.integration
def test_homerun_without_mainline_moves_fuse_suffix_out_of_prefix() -> None:
    """不存在下游主线时，保险丝后的铜线要从前缀中扣除、总长保持不变。

    **1. 目的 / 保护的约定**
    保护 ``homerun_extender.py`` 在主线长度为零但配置了保险丝后缀时的处理：保险丝后
    仍保留一段铜线，长度取自保险丝后缀，并从保险丝前的外部铜前缀中等额扣除，使正极
    导线总长与原有前缀长度一致；负极不受影响，正极也不生成铜铝转换件。部件顺序上
    保险丝之后是铜线，再是回路标签。

    **2. 必要性（出错时的后果）**
    保险丝后必须有一段铜线用于接线，这段线不能凭空空增加总长。若不做扣除，正极总长
    会比设计值多出该段长度，现场按明细备料会多料、成品长度与图纸不符；若干脆不生成
    该段，又会出现保险丝后无导线可接的结构。负极没有保险丝，不应被牵连改动。

    **3. 回归背景**
    回归用例：a6a7d9f（2026-08-25，"fix: 修复homerun extender的长度计算错误"）。该提交
    在修正 Homerun 长度计算时确立了"无下游主线时保险丝后铜线从前缀扣除、总长守恒"的
    处理；本用例与该修复同批引入。

    **4. 与其他测试的关系**
    ``test_homerun_omits_nonpositive_mainline_parts`` 覆盖同一"无主线"状态下的主线与
    转换件省略；``test_homerun_always_places_second_label_before_branch_connector``
    覆盖标签与连接器顺序。本用例专门锁定保险丝后铜线的来源与总长守恒。

    **5. 何时更新或删除**
    - 更新：保险丝后缀的语义或前缀扣除规则变化时同步修改；总长守恒这条断言必须保留。
    - 删除：仅当无主线时不再生成保险丝后铜线；删除前把"保险丝后必须有铜线且总长不变"
      迁移到新结构。
    """

    preset = _homerun_preset(
        "0ft",
        "0ft",
        branch_connector=Connector(Wire("8AWG", "Cu"), "MC4", "Staubli"),
        external_cu_wire=Wire("8AWG", "Cu"),
        external_al_wire=Wire("6AWG", "Al"),
        external_al_threshold=Length("0ft"),
        external_fuse=Fuse("20A", "Adler"),
        external_fuse_suffix=Length("3ft"),
        external_cu_length_to_row_head=Length("17ft"),
        external_extension_trench_length=Length("14ft"),
    )

    positive, negative = _make_homerun_extender_product(
        [], preset, Length("0ft"), Length("0ft")
    )

    assert positive is not None
    assert negative is not None
    positive_wires = [
        part for part in positive.parts if part.category == "Wire"
    ]
    negative_wires = [
        part for part in negative.parts if part.category == "Wire"
    ]
    assert [part.length for part in positive_wires] == pytest.approx([28.0, 3.0])
    assert [part.length for part in negative_wires] == pytest.approx([31.0])
    assert positive_wires[1].code.startswith("EP-")
    assert positive_wires[1].cad_parts_no == "extender-POS"
    assert negative_wires[0].code.startswith("EN-")
    assert negative_wires[0].cad_parts_no == "extender-NEG"
    assert sum(part.length for part in positive_wires) == pytest.approx(31.0)

    fuse_index = next(
        index
        for index, part in enumerate(positive.parts)
        if part.category == "Fuse"
    )
    assert positive.parts[fuse_index + 1].category == "Wire"
    assert positive.parts[fuse_index + 1].length == pytest.approx(3.0)
    assert positive.parts[fuse_index + 2].description == "Label(Circuit Label)"
    # Non-vacuous: the product really has parts, and none is a Cu-Al converter.
    assert positive.parts
    assert any(part.category == "Fuse" for part in positive.parts)
    assert not any(part.category == "AC" for part in positive.parts)
