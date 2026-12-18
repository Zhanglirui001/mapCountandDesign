from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtSvg import QSvgRenderer

from count_and_design.application.product_generation import (
    ProductGenerationService,
    build_schematic_variants,
    export_schematics,
)
from count_and_design.models import (
    Connector,
    Fuse,
    Inv,
    Length,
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


SVG = {"svg": "http://www.w3.org/2000/svg"}


def _preset(
    name: str = "A",
    branch_count: int = 3,
    panel_name: str = "Panel X",
) -> ProductPreset:
    connector = Connector(Wire("12AWG", "Cu"), "MC4", "Staubli")
    preset = ProductPreset(
        name=name,
        branch_count=branch_count,
        pv_panel=panel_name,
        product_total_length=Length("20ft"),
        branch_cu_wire=Wire("12AWG", "Cu"),
        branch_al_wire=Wire("6AWG", "Al"),
        external_cu_wire=Wire("12AWG", "Cu"),
        external_al_wire=Wire("6AWG", "Al"),
        internal_cu_wire=Wire("12AWG", "Cu"),
        internal_al_wire=Wire("6AWG", "Al"),
        branch_connector=connector,
        external_connector=connector,
        branch_fuse=Fuse("15A", "Adler"),
        external_fuse=Fuse("15A", "Adler"),
        external_al_threshold=Length("2ft"),
        last_branch_al_threshold=Length("2ft"),
    )
    coordinates = [
        ("5ft", "3ft"),   # POS is at the tail.
        ("2ft", "7ft"),   # NEG is at the tail.
        ("10ft", "10ft"), # Equal: both are at the head.
    ]
    for branch, (positive, negative) in zip(
        preset.branch_lines, coordinates
    ):
        branch.coordinate_positive = Length(positive)
        branch.coordinate_negative = Length(negative)
    return preset


def _project(
    *,
    module_count: int = 12,
    entries: list[RackingEntry] | None = None,
    rackings_name: str = "Rack A",
    preset: ProductPreset | None = None,
    presets: list[ProductPreset] | None = None,
    racking_pitch: Length | None = Length("10ft"),
    special_row: float | None = 1,
) -> Project:
    """Build the shared single-rack IBEX project used by most schematic tests.

    ``special_row=None`` leaves the ``Node`` default in place (0.0) for the few
    tests that rely on it.
    """

    product_presets = presets or [preset or _preset()]
    preset_names = "".join(product_preset.name for product_preset in product_presets)
    project = Project(
        name="Schematic Demo",
        project_type="IBEX",
        racking_pitch=racking_pitch,
        product_presets=product_presets,
        pv_panels=[
            PVPanelInfo(
                name="Panel X",
                module_per_string=module_count,
                vmp=40,
                imp=10,
            )
        ],
        rackings_list=[
            Rackings(name=rackings_name, product_presets=preset_names),
            Rackings(name="Unused", product_presets=preset_names),
        ],
    )
    row = Row(
        name="Row 1",
        racking_entries=entries
        or [RackingEntry(rackings=rackings_name, offset=Length("0ft"))],
    )
    node_kwargs: dict[str, object] = {"name": "Node 1", "rows": [row]}
    if special_row is not None:
        node_kwargs["special_row"] = special_row
    project.invs = [Inv(name="INV 1", nodes=[Node(**node_kwargs)])]
    return project


def _class_elements(root: ET.Element, class_name: str) -> list[ET.Element]:
    return [
        element
        for element in root.iter()
        if class_name in element.attrib.get("class", "").split()
    ]


def test_product_generation_records_concrete_racking_products() -> None:
    """产品生成必须为图中每一处实际使用的支架留下一条可追溯的实例记录。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/service.py`` 中
    ``ProductGenerationService.build_products`` 的对外约定：项目里每一个被行引用
    的支架条目都要在生成结果里留下一条独立的支架实例，记录它属于哪个逆变器、哪个
    节点、哪一行、是该行的第几个条目，以及按顺序引用了哪些产品预设；每条预设记录
    下正极与负极各自对应一件已组装产品，标明极性且带有实际部件。下游的简图导出、
    对应关系表和部件统计都从这份结果读取。

    **2. 必要性（出错时的后果）**
    现场按"每处支架一张简图"施工，这条记录是图纸与实物位置的唯一对应关系。如果
    同一行里的多个支架条目被合并成一条，简图会少画位置，安装队会漏装一处支架；
    反过来，若正负极产品被写反或某一极缺失，简图的两条线束会互换或断线，现场可能
    把红黑主线接反。部件为空则说明产品没有真正组装出来，导出会显示已生成产品却给
    不出任何下料清单。

    **3. 回归背景**
    非回归用例：本用例与 ``service.py`` 中该行为、以及整套简图导出功能都由
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）一并引入，
    此后该函数只做过与长度计算相关的修正，没有针对"实例记录"本身的缺陷修复提交，
    因此不叠加 ``regression`` 标记（本文件仅有模块级 ``integration`` 标记）。当前
    工作树中本用例的写法由未提交的测试整改加固（把正负极断言从"非空"改为同时校验
    极性与部件），未改变被测行为。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 覆盖的是这批产品的下一层——每个产品由哪些
    部件和导线组成、以及 xlsx 图纸各工作表的呈现，不检查"每处支架一条实例"；
    ``tests/test_main_window_controllers.py`` 的导出用例只验证流程会调用简图环节，
    用的是替身结果。本文件其余用例全部以本用例保护的结果结构为输入，因此它是这份
    数据结构的唯一直接保护。

    **5. 何时更新或删除**
    - 若生成结果改为按其他粒度记录支架位置（例如改为按逆变器或按行聚合），应同步
      改写本用例对实例条数与条目索引的观察，并保留"每个实际位置都追溯到正负极
      产品"这条约定。
    - 若产品的极性字段改名或改由别处承载，需在本用例内更新断言目标，不能因为字段
      变动就删掉极性校验。
    - 仅当生成入口不再产出支架实例、或整个产品生成入口被替换时才可随实现删除本
      用例；删除前要把"实例—正负极产品"的对应关系迁移到新入口的用例中。
    """

    project = _project()
    result = ProductGenerationService().build_products(project)

    assert len(result.racking_instances) == 1
    instance = result.racking_instances[0]
    assert instance.rackings_name == "Rack A"
    assert instance.preset_names == ("A",)
    assert len(instance.preset_products) == 1
    positive = instance.preset_products[0].positive
    negative = instance.preset_products[0].negative
    assert positive is not None and negative is not None
    assert (positive.polarity, negative.polarity) == ("POS", "NEG")
    assert positive.parts and negative.parts


def test_terminal_orientation_uses_each_branch_coordinates() -> None:
    """每条支路的正负出线端，按各自的两个坐标比较结果落在行的首端或尾端。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 在
    构建简图变体时对支路出线端的判定：逐条支路比较正极坐标与负极坐标在整行长度上的
    位置，坐标更靠行尾的一极画在尾端、另一极画在首端；两者相等时正负共用首端（图
    上用很小的错位把两条线分开，逻辑上仍是同一个端点）。本用例用三条支路分别覆盖
    "正在尾/负在首""负在尾/正在首""两者相等"三种情形。

    **2. 必要性（出错时的后果）**
    安装队按简图决定正负主线从行的哪一端引出，并据此裁剪、铺设线缆。若两侧判定被
    颠倒，现场会朝相反方向接线，轻则返工重铺，重则正负接反带来短路风险；若在坐标
    相等时把正负端强行画到行的两端，图纸会暗示现场存在两个实际并不存在的引出点，
    接线时多开孔、多放线。

    **3. 回归背景**
    非回归用例：本用例、该判定逻辑与整套简图功能由
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）一并引入；
    后续 ``dad384f`` 只把整张图的绘制方向由纵向改为横向，没有改变"按坐标比较决定
    首尾端"的判定。全历史（``git log --follow`` 该源文件）中未见针对出线端判定的
    缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 中
    ``test_unfused_ibex_external_aluminum_includes_first_branch_coordinate`` 覆盖的
    是首条支路坐标如何参与电缆长度计算（上游下料逻辑），不涉及简图上端点画在首端
    还是尾端。本文件其余用例关心产品组成、文案与画布，只有本用例锁定出线端方向，
    因此是该约定的唯一保护。

    **5. 何时更新或删除**
    - 若图纸改为按其他规则呈现端点（例如统一从行首引出），应先确认这是产品决定而非
      渲染权宜，再改写本用例的三种情形，保留"坐标决定端侧"的语义。
    - 若支路坐标的来源字段更名，需同步更新本用例构造的输入，不能删掉"坐标相等"这
      一分支。
    - 仅当简图不再区分正负出线端时才可删除；删除前需把该约定迁移到承接它的接线图
      用例中。
    """

    project = _project()
    result = ProductGenerationService().build_products(project)
    variant = build_schematic_variants(result, project)[0]
    strings = variant.sections[0].strings

    assert (strings[0].positive_terminal, strings[0].negative_terminal) == (
        "tail",
        "head",
    )
    assert (strings[1].positive_terminal, strings[1].negative_terminal) == (
        "head",
        "tail",
    )
    assert (strings[2].positive_terminal, strings[2].negative_terminal) == (
        "head",
        "head",
    )


@pytest.mark.parametrize(
    ("module_count", "expected_panels", "expected_ellipsis"),
    [(30, 90, 0), (31, 24, 3)],
)
def test_module_count_expands_30_and_collapses_31(
    module_count: int, expected_panels: int, expected_ellipsis: int
) -> None:
    """模组数不超过 30 时逐块画全，超过 30 时折叠但必须写明真实总数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 的
    串绘制约定：每组串的模组数不超过 30 时把每一块都画出来；超过 30 时只画首尾
    各四块、中间用一个省略号表示，同时必须在串下方给出"共 N 块"的文字标注，且每条
    串在图元上标记真实模组数。面板保持横向长方形（宽约为高的两倍）。参数化分别
    覆盖边界两侧：恰好 30 块与 31 块。

    **2. 必要性（出错时的后果）**
    大型项目一组串可达数十块，逐块绘制会让图纸与文件体积失控、图面难以阅读；但折叠
    之后如果省略号或总数标注丢失，工程师会把折叠图当成只有八块的短串，据此估算串
    长、线缆用量和屋顶占用都会严重偏低。总数标注还必须写真实数值，不能只靠"图里
    某处出现过这个数字"来证明，否则改文案时很容易把数字弄丢而测试仍然通过。

    **3. 回归背景**
    非回归用例：模组折叠与总数标注随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）引入，当时的
    用例用循环覆盖 30 与 31；当前工作树的参数化写法由未提交的测试整改完成。git
    历史中未见针对 30/31 边界或总数标注的缺陷修复提交。

    **4. 与其他测试的关系**
    整个 ``tests/`` 目录中没有第二个用例检查模组折叠、省略号或"共 N 块"标注；同文件
    ``test_svg_contains_required_product_glyphs_and_wire_metadata`` 只查图元种类、
    ``test_schematic_draws_strings_horizontally_on_landscape_canvas`` 只查面板排布
    方向，都不涉及模组数量。本用例是折叠规则的唯一保护。

    **5. 何时更新或删除**
    - 若折叠阈值或首尾可见块数调整，同步改写参数表，并保留边界两侧各一条数据。
    - 若"共 N 块"改为多语言文案，需确认标注仍以真实模组数渲染，参数表保留 31 这条
      折叠数据。
    - 仅当简图不再展示 PV 串模组时才能删除；删除前应把"折叠必须标注真实总数"这条
      约定迁到新的串呈现用例。
    """

    project = _project(module_count=module_count)
    result = ProductGenerationService().build_products(project)
    with tempfile.TemporaryDirectory() as directory:
        exported = export_schematics(result, project, directory)
        root = ET.parse(exported.paths[0]).getroot()
        assert len(_class_elements(root, "panel")) == expected_panels
        first_panel = _class_elements(root, "panel")[0]
        assert float(first_panel.attrib["width"]) / float(
            first_panel.attrib["height"]
        ) == 2.0
        strings = _class_elements(root, "pv-string")
        assert all(
            item.attrib["data-module-count"] == str(module_count)
            for item in strings
        )
        assert len(_class_elements(root, "panel-ellipsis")) == expected_ellipsis
        if expected_ellipsis:
            # The collapsed branch exposes the user-visible module-count label,
            # rather than relying on the number appearing anywhere in SVG text.
            assert {
                element.text for element in _class_elements(root, "module-count")
            } == {f"{module_count} modules total"}


def test_svg_contains_required_product_glyphs_and_wire_metadata() -> None:
    """简图必须画出线束的关键图元，并为每条导线带上描述与长度。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 的
    画法约定：T 形转接、公母连接器、保险丝、铜铝过渡件以及正负极标记都要作为独立
    可见图元出现；每条导线都要携带可读的描述与英尺长度，图面上出现长度单位；两段
    拓扑之间的连续性用成对的连接引导线表示，而不是画成一根实心电缆。导出的是用户
    直接打开的成品 SVG 文件。

    **2. 必要性（出错时的后果）**
    现场按图核对每串线束上装了哪些部件。缺少某类图元会让人以为该部件没有安装，据此
    少订料或漏装；导线没有长度标注就无法下料和核料。把拓扑连续性画成实线则更隐蔽：
    读图者会把引导线当成一段真实电缆，多算长度并多备料。这些信息一旦在图里缺失，
    用户只能回到部件表逐条比对，简图就失去了核对价值。

    **3. 回归背景**
    非回归用例：图元与导线元数据随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）引入。后续
    ``dad384f fix: 将Single Line的绘制方向改为横向``（2026-08-04）改为横向绘制时
    同步调整了本用例对连接引导线的断言；未提交的测试整改删去了其中一条恒真断言
    （按当时的渲染结构，"表示真实电缆"的线不可能是别的东西），未改变被测行为。git
    历史中未见针对图元齐全性的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_connector_gender.py`` 覆盖的是部件层公母归属，其用例说明里明确写到
    ``tests/test_schematics.py`` 只验示意图结构、不断言公母；``tests/test_product_generation.py``
    覆盖 xlsx 部件表与导线编号。图元齐全性与导线元数据只有本用例保护。

    **5. 何时更新或删除**
    - 新增可见部件类别或导线元数据时应扩充本用例，而不是另建同构用例。
    - 若连接引导线被取消、连续性改用其他画法，"不得凭空画出实线电缆"的约定要迁移
      到替代画法的用例；若导线长度改以其他单位呈现，需同步更新单位断言。
    - 仅当简图不再逐件绘制线束时可删，删前把上述约定迁到新的线束呈现用例。
    """

    project = _project()
    result = ProductGenerationService().build_products(project)
    with tempfile.TemporaryDirectory() as directory:
        exported = export_schematics(result, project, directory)
        root = ET.parse(exported.paths[0]).getroot()

        assert _class_elements(root, "tee")
        assert _class_elements(root, "male")
        assert _class_elements(root, "female")
        assert _class_elements(root, "fuse")
        assert _class_elements(root, "cu-al")
        assert _class_elements(root, "pos")
        assert _class_elements(root, "neg")
        wires = _class_elements(root, "wire")
        assert wires
        assert all("data-description" in wire.attrib for wire in wires)
        assert all("data-length-ft" in wire.attrib for wire in wires)
        assert "ft" in "".join(root.itertext())
        guides = _class_elements(root, "connection-guide")
        assert guides
        assert all(len(guide.findall("svg:line", SVG)) == 2 for guide in guides)


def test_variants_deduplicate_visible_instances_but_keep_length_changes() -> None:
    """外观与长度都相同的支架只出一张图，长度不同的必须各出一张。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 中
    ``build_schematic_variants`` 的归并约定：生成结果里每处实际支架条目都保留记录
    （本例三处），但导出前按"支架名 + 图纸内容"归并——两处完全一致时合成一个变体并
    在图上注明用于几处，只要线束长度（含引出线与跨接长度）不同就必须拆成两个变体。

    **2. 必要性（出错时的后果）**
    用户拿到的是每个变体一个 SVG 文件，且导出对话框按变体数汇报。过度合并会把长度
    不同的两处当成同一张图，现场按同一尺寸下料，某一处的线缆就会偏短或偏长；归并
    不足则同一设计在导出目录里出现多份重复文件，变体数与实际不符，用户无法判断是否
    漏画或重复发货。

    **3. 回归背景**
    非回归用例：``build_schematic_variants`` 与该用例随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）一并引入，
    之后没有针对变体归并逻辑的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 的 ``test_dedup_merges_only_within_same_preset``
    与 ``test_ibex_products_from_same_preset_still_merge`` 覆盖的是部件级去重（把
    相同部件合并进同一产品的清单），与"是否出一张图"是不同层次；导出是否真的只写
    这几个文件由本文件的文件名与清理用例覆盖。简图级归并只有本用例保护。

    **5. 何时更新或删除**
    - 若归并键扩充（例如把备注、颜色也纳入比较），需在本用例内补上"这些差异会拆图"
      的输入，保留"长度不同必须分开"的核心断言。
    - 若将来改为每个位置都出图，应把本用例改写为"重复位置合并出的说明必须正确"，
      而不是直接删除。
    - 仅当归并逻辑与简图导出整体移除时可删；删除前把"长度不同必须分开出图"的约定
      迁移到承接导出的用例中。
    """

    entries = [
        RackingEntry(rackings="Rack A", offset=Length("0ft")),
        RackingEntry(rackings="Rack A", offset=Length("0ft")),
        RackingEntry(rackings="Rack A", offset=Length("1ft")),
    ]
    project = _project(entries=entries)
    result = ProductGenerationService().build_products(project)
    variants = build_schematic_variants(result, project)

    assert len(result.racking_instances) == 3
    assert len(variants) == 2
    assert len(variants[0].sources) == 2
    assert len(variants[1].sources) == 1
    assert {variant.rackings_name for variant in variants} == {"Rack A"}


def test_multi_preset_racking_includes_ibex_and_homerun_sections() -> None:
    """一个支架按顺序引用多个产品时，简图分区段并标出后段跨过了前段。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 与
    ``service.py`` 在多产品支架上的对外行为：同一支架条目依次引用 IBEX 与
    Homerun_Extender 时，生成的变体按引用顺序包含两个区段，分别标明产品类型与支路
    数；后一个区段要记录它跨过的是哪个前置预设、跨了多少英尺。导出的 SVG 中，后段
    线束要带上"跨过哪个预设、跨了多少"的信息，且整张图所有线束从同一个外部起点
    出发。

    **2. 必要性（出错时的后果）**
    现场必须知道后一段 Homerun 的一部分长度是在替前一段 IBEX 走完的跨接段，否则会
    把多出的 20 英尺当成错误长度而自行截短，或按错误长度下料。若各区段线束的起点
    不一致，图上正负线束与前后段会横向错位，读图者看不出它们属于同一处支架，也
    无法判断跨接关系。

    **3. 回归背景**
    非回归用例：多预设区段与跨接长度随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）引入；后续
    ``dad384f fix: 将Single Line的绘制方向改为横向``（2026-08-04）改为横向绘制时，
    把本用例检查的起点坐标由纵轴改为横轴，属于同一修复的测试同步，未改变被测行为。
    与长度相关的 ``a6a7d9f`` 另加了占位预设用例，与本用例不重叠。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 的 homerun 系列用例（如
    ``test_homerun_classes_ignore_only_target_mainline_length``）覆盖产品编号与
    变长线规则，不画简图；本文件
    ``test_placeholder_is_hidden_but_accumulates_into_following_homerun`` 覆盖"不
    生成产品的预设如何贡献长度"，与本用例分别覆盖区段呈现与预设隐藏。多区段布局
    及跨接标注的唯一保护是本用例。

    **5. 何时更新或删除**
    - 若区段划分或跨接标注的字段/文案变化，同步更新对区段顺序、跨接长度与起点一致
      性的断言。
    - 若将来不再在图上标注跨接，需把"跨接段必须对用户可见"的约定迁移到别的呈现
      （例如图纸附表），不能随断言一起消失。
    - 仅当简图不再分区段时可删。
    """

    ibex = _preset(name="A", branch_count=2)
    homerun = _preset(name="B", branch_count=1)
    project = _project(
        presets=[ibex, homerun],
        module_count=10,
        rackings_name="Combined Rack",
        special_row=None,
    )
    result = ProductGenerationService().build_products(project)
    variants = build_schematic_variants(result, project)

    assert len(variants) == 1
    assert [section.preset_name for section in variants[0].sections] == [
        "A",
        "B",
    ]
    assert [section.product_type for section in variants[0].sections] == [
        "IBEX",
        "Homerun_Extender",
    ]
    assert [len(section.strings) for section in variants[0].sections] == [2, 1]
    assert variants[0].sections[1].crossed_presets == "A"
    assert variants[0].sections[1].crossed_length_ft == 20.0

    with tempfile.TemporaryDirectory() as directory:
        exported = export_schematics(result, project, directory)
        root = ET.parse(exported.paths[0]).getroot()
        harnesses = _class_elements(root, "harness")
        later = [
            harness
            for harness in harnesses
            if harness.attrib.get("data-preset") == "B"
        ]
        assert len(later) == 2
        assert all(
            harness.attrib["data-crossed-presets"] == "A"
            and harness.attrib["data-crossed-length-ft"] == "20"
            for harness in later
        )
        assert len(
            {harness.attrib["data-external-origin-x"] for harness in harnesses}
        ) == 1


def test_placeholder_is_hidden_but_accumulates_into_following_homerun() -> None:
    """占位预设不出现在产品与图纸里，但它的长度要计入后续产品。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/service.py`` 与
    ``schematics.py`` 的约定：被支架引用、类型为 Placeholder 的预设不生成 IBEX 或
    Homerun 产品，也不作为简图区段出现；它的总长度要累计到它之后生成的那个产品上
    （本用例为 7 英尺），并由后续产品在图上以跨接长度呈现。

    **2. 必要性（出错时的后果）**
    占位预设用于给某段不带产品的行程留出长度。修复前它的长度既不产生产品、也不
    累加给后面的 Homerun，导致后续 Homerun 的跨接长度少算，现场按图下料会短一截，
    需要临时加接头或返工；反向出错、把占位预设也画成一个区段时，用户会在图纸上看到
    一个并不发货的产品，导出产品数与实际发货不符。

    **3. 回归背景**
    回归用例。缺陷：Homerun Extender 的长度计算错误——一方面引出线长度在行号差异
    不为零时被多加了一段外部沟槽长度，另一方面 Placeholder（以及支路数为 0 的预设）
    没有被纳入"不生成产品、但把总长度累加给后续产品"的处理，导致后继产品长度偏短。
    由 ``a6a7d9f fix: 修复homerun extender的长度计算错误``（2026-08-25）修复：
    该提交改动了 ``service.py`` 的长度计算分支，并在同一提交内新增本用例（见该提交
    对 ``tests/test_schematics.py`` 的改动）。

    **4. 与其他测试的关系**
    ``tests/test_product_generation.py`` 的 homerun 用例覆盖产品级的长度与编号规则；
    本文件 ``test_multi_preset_racking_includes_ibex_and_homerun_sections`` 覆盖
    "两个预设都会生成产品"时的区段呈现。占位预设的隐藏与长度累加只有本用例保护。

    **5. 何时更新或删除**
    - 若 Placeholder 改为会生成产品，或长度累加改为按节点/按行结算，应先确认业务
      意图再改写本用例的断言目标，并保留"占位长度必须出现在后续产品上"的约定。
    - 若占位预设的名称或类型标识变更，同步更新本用例构造的输入，不能删掉"不生成
      IBEX 产品"这条断言。
    - 仅当该产品类型被彻底移除时可删；删除前把"占位长度不可丢失"的约定迁到长度
      计算用例。
    """

    placeholder = ProductPreset(
        name="A", branch_count=0, product_total_length=Length("7ft")
    )
    homerun = _preset(name="B", branch_count=1)
    project = _project(
        presets=[placeholder, homerun],
        module_count=10,
        rackings_name="Rack",
        racking_pitch=Length("0ft"),
        special_row=1,
    )

    result = ProductGenerationService().build_products(project)
    variants = build_schematic_variants(result, project)

    assert placeholder.product_type == "Placeholder"
    assert len(result.homerun_extender_products) == 2
    assert not result.ibex_products
    assert [section.preset_name for section in variants[0].sections] == ["B"]
    assert variants[0].sections[0].crossed_presets == "A"
    assert variants[0].sections[0].crossed_length_ft == 7.0


def _external_clearance(preset: ProductPreset) -> float:
    """Distance between the harness origin and the first panel of the export."""

    project = _project(preset=preset)
    result = ProductGenerationService().build_products(project)
    with tempfile.TemporaryDirectory() as directory:
        exported = export_schematics(result, project, directory)
        root = ET.parse(exported.paths[0]).getroot()
        origins = {
            float(harness.attrib["data-external-origin-x"])
            for harness in _class_elements(root, "harness")
        }
        assert len(origins) == 1
        first_panel_x = min(
            float(panel.attrib["x"]) for panel in _class_elements(root, "panel")
        )
        return first_panel_x - origins.pop()


def test_external_component_clearance_is_driven_by_component_count() -> None:
    """外部主线区段的预留宽度由外部元件数量决定，而不是恒等于固定下限。

    默认预设携带的外部元件足以让按数量算出的预留宽度超过固定下限，因此断言无法仅靠
    下限满足；此外，首条支路坐标为零时也不能把面板拉进预留带。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 渲染
    变体时对画布左侧"外部主线区"的宽度预留：该宽度取固定下限与"外部元件数量 × 单件
    间距 + 余量"两者中的较大值，面板必须整体位于预留带之后，外部元件越多预留带越宽。
    本用例用默认预设验证预留确实由数量驱动（超过下限），并用首条支路坐标为零的
    输入验证面板不会被反推进预留带。

    **2. 必要性（出错时的后果）**
    左侧预留带内要摆放保险丝、连接器、铜铝过渡件等外部元件。预留不足时这些图元会与
    PV 面板重叠，读图者分不清哪些是线束起点、哪些是面板，也无法判断外部主线的走向；
    若无视元件数量只给固定宽度，元件越多重叠越严重。零坐标分支则防止首条支路贴着
    画布起点时把面板位置算到预留带里。

    **3. 回归背景**
    非回归用例：本用例的前身（零坐标预留）随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）引入；后续
    ``dad384f fix: 将Single Line的绘制方向改为横向``（2026-08-04）改为横向绘制后，
    检查的坐标轴由纵向改为横向。当前写法在未提交的测试整改中加固：审查发现原来的
    断言仅靠固定下限即可满足、实际上测不到"按数量预留"（见 ``tests/AUDIT-tests.md``
    的加固清单），因此补上默认预设超过下限的断言并抽出公共的间隙计算辅助。未定位到
    对应的缺陷修复提交 hash。

    **4. 与其他测试的关系**
    本文件 ``test_schematic_draws_strings_horizontally_on_landscape_canvas`` 只查
    整体画布的横竖与面板排布，``test_svg_contains_required_product_glyphs_and_wire_metadata``
    只查图元种类；``tests/test_product_generation.py`` 不涉及画布布局。画布左侧预留
    带只有本用例保护。

    **5. 何时更新或删除**
    - 若预留公式改变（例如取消固定下限），本用例的"数量决定宽度"断言需改为两类元件
      数量的对比，而不是直接删除。
    - 若首条支路坐标不再参与布局，删除零坐标分支并说明原因。
    - 仅当简图不再为外部元件单独预留区段时可删；删除前把"元件不得与面板重叠"的
      约定迁到新的布局用例。
    """

    assert _external_clearance(_preset(branch_count=2)) > 210.0

    # A zero first coordinate must not pull the panels into the reserved band:
    # the clearance still respects the floor.
    zero_first = _preset(branch_count=2)
    zero_first.branch_lines[0].coordinate_positive = Length("0ft")
    zero_first.branch_lines[0].coordinate_negative = Length("1ft")
    assert _external_clearance(zero_first) >= 210.0


def test_schematic_draws_strings_horizontally_on_landscape_canvas() -> None:
    """简图按横向画布绘制：PV 串自左向右排开，整串处于同一水平线。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 的
    画布方向：导出图的视口宽大于高（横向画布），第一条 PV 串的 12 块面板纵坐标
    完全相同、横坐标两两不同，即模组沿水平方向依次排列成一行。

    **2. 必要性（出错时的后果）**
    简图是给现场按行阅读的单一走向图：一行支架从行首到行尾，对应图上从左到右。若
    退回纵向排布，读图者需要上下对照才能确定顺序，且行的长度被画成高度，很容易把
    行首行尾看反，安装时线缆方向和长度会跟着出错；横向画布也更适合打印和嵌入手册。

    **3. 回归背景**
    回归用例。缺陷：Single Line 此前按纵向绘制（线束与支路自上而下展开），与现场按
    行横向阅读的方式不符。由 ``dad384f fix: 将Single Line的绘制方向改为横向``
    （2026-08-04）修复，本用例在同一提交内新增；该提交同时把另外两处用例检查的起点
    与端点坐标由纵轴改为横轴，可佐证方向确实发生了翻转。

    **4. 与其他测试的关系**
    本文件 ``test_external_component_clearance_is_driven_by_component_count`` 只
    关心左侧预留带宽度，``test_svg_contains_required_product_glyphs_and_wire_metadata``
    只关心图元种类，``test_module_count_expands_30_and_collapses_31`` 只关心模组
    折叠。画布方向只有本用例保护。

    **5. 何时更新或删除**
    - 若将来支持由用户选择纵向/横向两种版式，应把本用例改为对两种版式各自断言，
      而不是删除。
    - 若串的排布规则调整（例如按行列网格），需同步更新对同串面板纵坐标一致、横坐标
      递增的观察。
    - 仅当简图被其他格式（例如交互式视图）整体取代时可删；删除前把"按行横向阅读"
      的约定迁移到新呈现的用例。
    """

    project = _project()
    result = ProductGenerationService().build_products(project)

    with tempfile.TemporaryDirectory() as directory:
        exported = export_schematics(result, project, directory)
        root = ET.parse(exported.paths[0]).getroot()
        view_box = [float(value) for value in root.attrib["viewBox"].split()]
        panels = _class_elements(root, "panel")

        assert view_box[2] > view_box[3]
        assert len({panel.attrib["y"] for panel in panels[:12]}) == 1
        assert len({panel.attrib["x"] for panel in panels[:12]}) == 12


def test_missing_panel_produces_placeholder_and_warning() -> None:
    """预设引用了不存在的 PV 面板时，图纸给出占位与警告而不是悄悄画空。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 对
    无效 PV 面板的降级约定：当预设引用的面板名在项目面板表里找不到、或该面板的串内
    模组数无效时，仍为每条支路画出带警示样式的占位表示（本例 3 条支路对应 3 处），
    图上给出警告文字，同时导出结果携带警告文本供界面提示。

    **2. 必要性（出错时的后果）**
    组串缺少有效模组数时图纸无法给出真实块数。若默默跳过该串，用户拿到的是一张少了
    串的图，可能以为设计本来如此；若画出占位却不报警告，用户会以为图上的问号框只是
    样式，不会去补面板配置。导出流程会把警告汇总弹给用户，因此警告文本是否产生，
    直接决定用户能否发现"预设指向了不存在的面板"这一配置错误。

    **3. 回归背景**
    非回归用例：无效面板的警告与占位随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）引入，
    ``git log --follow`` 该源文件中未见针对这条降级路径的缺陷修复提交。

    **4. 与其他测试的关系**
    本文件 ``test_used_racking_without_generated_products_gets_warning_svg`` 覆盖
    "用到的支架完全没有可画产品"，警告来自另一种成因；二者都断言导出带警告，但输入
    通道（无效面板 vs 无支路且无行间距）与图上表现不同，不可互相替代。
    ``src/count_and_design/i18n/translations/`` 下简图相关文案没有被其他用例覆盖。
    本用例是无效面板降级的唯一保护。

    **5. 何时更新或删除**
    - 若面板缺失改为直接拒绝导出，应把本用例改成断言该拒绝行为，并保留"用户必须被
      明确告知原因"这条约定。
    - 若占位框的表示方式改变（例如改用图标），更新对占位图元数量的断言。
    - 仅当图纸不再为无效面板画占位时才能删；删除前把"配置错误不得静默"的约定迁到
      导出校验用例。
    """

    preset = _preset(panel_name="Missing Panel")
    project = _project(preset=preset)
    result = ProductGenerationService().build_products(project)

    with tempfile.TemporaryDirectory() as directory:
        exported = export_schematics(result, project, directory)
        root = ET.parse(exported.paths[0]).getroot()
        assert exported.warnings
        assert len(_class_elements(root, "panel-placeholder")) == 3
        assert _class_elements(root, "warning")


def test_used_racking_without_generated_products_gets_warning_svg() -> None:
    """用到的支架若生成不出任何可画产品，仍要输出一张带警告的图。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 的
    兜底行为：项目里被引用的支架即使没有生成任何 IBEX 或 Homerun 产品（本例为
    0 支路的预设且缺少行间距），导出仍产生一个变体并写出一个 SVG 文件，图上有警告
    行文字，导出结果携带警告。

    **2. 必要性（出错时的后果）**
    用户勾选导出后期待每处用到的支架都有图。如果这种情况被静默跳过，导出对话框显示
    的变体数会比实际用到的支架少，导出目录里也没有对应文件，用户会把它当成导出失败
    或漏画而反复重试、甚至上报故障；带警告的占位图则明确告诉用户这是配置问题，可以
    自己回去检查预设与行间距。

    **3. 回归背景**
    非回归用例：该兜底随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）引入，
    ``git log --follow`` 该源文件中未见针对它的缺陷修复提交。

    **4. 与其他测试的关系**
    ``test_missing_panel_produces_placeholder_and_warning`` 覆盖的是有支路但面板无效
    的情形；本用例覆盖连可画产品都没有的情形，属于更靠后的兜底，两者输入通道与图上
    表现均不同。导出是否只写变体数对应的文件由本文件的文件名与清理用例覆盖。本用例
    是该兜底的唯一保护。

    **5. 何时更新或删除**
    - 若产品改为"无图即不输出文件"，需先确认界面会明确说明原因，再改写本用例并把
      "不能静默跳过"的约定迁到导出统计用例。
    - 若警告行的呈现方式变化，更新对警告图元的断言。
    - 仅当导出不再允许空变体时可删。
    """

    preset = _preset(branch_count=0)
    project = _project(preset=preset)
    project.racking_pitch = None
    result = ProductGenerationService().build_products(project)

    with tempfile.TemporaryDirectory() as directory:
        exported = export_schematics(result, project, directory)
        root = ET.parse(exported.paths[0]).getroot()
        assert exported.variant_count == 1
        assert exported.warnings
        assert _class_elements(root, "warning-line")


def test_only_used_rackings_export_and_managed_cleanup_is_safe() -> None:
    """只导出用到的支架，文件名安全化，且清理旧产物时不误删用户文件。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 导出
    侧的三条对外约定：只为实际用到的支架出图（项目中未被引用的同名支架不出现在文件
    名里）；文件名中的非法字符替换为安全字符，但图内标题仍保留支架原名；导出前依据
    本功能自己维护的清单清理上一次产生的旧文件，同时保留用户手工放进目录的其他文件。
    本用例用含 ``<>:"/\\|?*`` 的支架名覆盖这套行为。

    **2. 必要性（出错时的后果）**
    用户会反复导出到同一个 schematics 目录。旧变体文件若不清理，文件夹会积累过期
    图纸，现场可能照着旧图施工；清理时若误删用户自己放入的图纸或与本次无关的文件，
    属于不可逆的数据损失。支架名允许包含用户自定义字符，直接拿来做文件名在 Windows
    上会写入失败；而图内标题若也被改写，用户就认不出这张图对应哪个支架。

    **3. 回归背景**
    非回归用例：导出、清单与文件名安全化随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）引入，
    ``git log --follow`` 该源文件中未见针对文件名或清理逻辑的缺陷修复提交。

    **4. 与其他测试的关系**
    ``tests/test_main_window_controllers.py`` 的两个导出控制器用例只验证控制器会
    调用简图导出（使用替身结果），不检查文件落地；本文件其余用例都只管图内容。目录
    清理、文件名安全化与标题保留只有本用例保护。

    **5. 何时更新或删除**
    - 若清单格式版本升级或改为按内容命名，需同步更新本用例对"旧文件被清理、无关
      文件被保留"的观察。
    - 若将来不再自动清理，删除"旧文件消失"的断言，并把清理责任迁到调用方用例。
    - 仅当简图不再写文件（例如只在内存中展示）时可删；删除前把"不误删用户文件"的
      约定迁到承接写入的用例。
    """

    project = _project(rackings_name='Rack <A>:"/\\|?*')
    result = ProductGenerationService().build_products(project)
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        unrelated = output / "keep.svg"
        unrelated.write_text("<svg/>", encoding="utf-8")
        stale = output / "old-generated.svg"
        stale.write_text("<svg/>", encoding="utf-8")
        (output / ".schematics-manifest.json").write_text(
            json.dumps({"version": 1, "files": [stale.name]}),
            encoding="utf-8",
        )

        exported = export_schematics(result, project, directory)

        assert exported.variant_count == 1
        assert "Unused" not in Path(exported.paths[0]).name
        assert not any(char in Path(exported.paths[0]).name for char in '<>:"/\\|?*')
        assert unrelated.exists()
        assert not stale.exists()
        root = ET.parse(exported.paths[0]).getroot()
        title = root.find("svg:title", SVG)
        assert title is not None
        assert title.text == 'Rack <A>:"/\\|?*'


def test_generated_svg_is_valid_for_qt_renderer() -> None:
    """导出的 SVG 必须是任何标准查看器都能打开的合法矢量图。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/product_generation/schematics.py`` 最终
    产物的格式正确性：写出的文件是结构完整、带正确命名空间的 SVG，能被一个与本项目
    渲染无关的标准渲染器加载，并给出非零的默认尺寸（说明确有可见内容）。

    **2. 必要性（出错时的后果）**
    用户会用浏览器、看图工具或打印流程直接打开这些文件，也可能把它贴进文档。若文档
    结构被破坏（例如命名空间写成内部前缀、画布尺寸为零），文件要么打不开，要么打开
    后一片空白；而导出流程此时仍会报告"导出成功"，问题被推迟到用户打开文件时才
    暴露。用一个独立的渲染器校验，能抓住"自己解析没问题、外部工具打不开"的情况。

    **3. 回归背景**
    非回归用例：本用例随简图功能在
    ``29f2c93 fix：生成single line；产品结构表性能改进``（2026-07-24）引入；未提交
    的测试整改删去了其中仅为凑数而创建的 Qt 应用对象，未改变被测行为。
    ``git log --follow`` 该源文件中未见针对 SVG 合法性的缺陷修复提交。

    **4. 与其他测试的关系**
    本文件其余用例都用 XML 解析结果做结构断言，不检查文件能否被通用查看器打开；
    ``tests/test_main_window_controllers.py`` 只验证导出被调用。文件级可打开性只有
    本用例保护。

    **5. 何时更新或删除**
    - 若导出格式由 SVG 改为其他（例如 PDF 或 PNG），应把本用例改为对新格式的等效
      校验（能被通用查看器打开且尺寸非零）。
    - 若渲染器依赖从测试环境移除，应换用另一个独立校验手段，而不是删除本用例。
    - 仅当不再导出可直接打开的图形文件时可删。
    """

    project = _project()
    result = ProductGenerationService().build_products(project)
    with tempfile.TemporaryDirectory() as directory:
        exported = export_schematics(result, project, directory)
        renderer = QSvgRenderer(exported.paths[0])
        assert renderer.isValid()
        assert renderer.defaultSize().width() > 0
        assert renderer.defaultSize().height() > 0
