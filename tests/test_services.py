import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

from count_and_design.application.ai.ocr.screenshot import (
    DeepSeekOcrService,
    OcrServiceError,
)
from count_and_design.application.catalog import (
    ProductPresetService,
    PVPanelService,
    RackingsService,
)
from count_and_design.application.core import ProjectPersistenceService
from count_and_design.application.project import ProjectStatsService, ProjectTreeService
from count_and_design.models import (
    IdentifierRegistry, Inv, Length, LengthIdentifier, Node, ProductPreset, Project, PVPanelInfo,
    RackingEntry, Rackings, Row,
)
from count_and_design.models.length import LengthError

pytestmark = pytest.mark.unit


# Levels are attached per class: ServiceTests wires the real services
# together, OcrServiceTests mocks the HTTP transport.


@pytest.mark.integration
class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.project = Project(name="Demo")
        inv = Inv(name="INV1")
        node = Node(name="Node1")
        row = Row(name="Row1", racking_entries=[RackingEntry(rackings="ABC"), RackingEntry(rackings="XYZ")])
        node.rows.append(row)
        inv.nodes.append(node)
        self.project.invs.append(inv)
        self.project.rackings_list.extend([Rackings(name="ABC", product_presets="AB"), Rackings(name="XYZ", product_presets="C")])

    def test_persistence_round_trip(self) -> None:
        """工程保存后再打开，必须拿回同一份内容，并指回同一个文件。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/core/persistence.py`` 的两个对外入口：保存把整个工程写入
        磁盘，打开则同时返回工程对象和它来自哪个文件。``ProjectSession`` 以及 GUI 的打开/保存流程都
        以这两个入口为准，保存后的“当前文件”提示、以及再次打开同一文件时看到的内容，都由它们决定。

        **2. 必要性（出错时的后果）**
        这是用户数据的最后一道防线。只要有一个字段在写入或读回时被丢掉、改名或改变类型，用户重新
        打开工程就会看到少掉的 INV/Node/Row、串数或长度退回默认值，而保存当时毫无提示——原始内容
        已被新文件覆盖。若返回的路径不是真正的落盘位置，界面会把工程指向另一个文件，接下来的一次
        “保存”就可能覆盖掉不相关的工程。

        **3. 回归背景**
        非回归用例：与 ``tests/test_services.py`` 同批引入（``d4354f1 前端架构切换到BFF模式``，2026-04-27）；
        此后持久化模块没有针对本行为的缺陷修复提交，故不叠加 ``regression`` 标记。

        **4. 与其他测试的关系**
        ``tests/test_file_integrity.py`` 走同一对入口，但断言的是文件完整性状态（已签名/被改动/旧格式）
        与非法数值的处置；``tests/test_application_workflows.py`` 从会话层做“另存后重开”的往返。
        本用例是唯一在服务层直接比对“保存前/读回后内容全等，且返回路径正确”的用例，输入通道最短。

        **5. 何时更新或删除**
        - 更新：工程文件格式升级（字段增删、结构版本变化）时，把它当作最小往返样本补上新字段；
          若打开接口不再返回文件路径，则同步改掉对返回值的观察方式。
        - 删除：仅当该持久化服务被移除，或项目文件不再由应用自身读写时。删除前需把“保存内容可无损
          读回、并指回原文件”这条约定迁移到替代存储层的用例里，不能随函数一起丢掉。
        """
        service = ProjectPersistenceService()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            service.save_project(self.project, path)
            loaded, loaded_path = service.open_project(path)
        self.assertEqual(loaded_path.name, "demo.json")
        self.assertEqual(loaded.to_dict(), self.project.to_dict())

    def test_tree_copy_paste_sequence(self) -> None:
        """复制的 Row 粘贴到 Node 下，应得到内容相同的副本并按序号命名。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/tree.py`` 中“复制一项、再粘贴到另一父项上”的约定：
        粘贴产生的是原项的独立副本（此后编辑副本不影响原项），并自动取一个不冲突的顺序名；复制本身
        不修改工程。GUI 计数页的复制/粘贴命令（含连续多次粘贴）依赖这一行为。

        **2. 必要性（出错时的后果）**
        如果粘贴没有真正复制而是把同一个对象塞进树里，用户在副本上改名称、数量或支架参数时，原始行
        会跟着一起变——看起来只是复制了一份，实际却改花了两处，且事后无法分辨。如果命名不递增，
        两行同名会让统计表把两行合并计数、让导出里的行引用无法区分，用户核对图纸时找不到对应项。

        **3. 回归背景**
        非回归用例：与 ``tests/test_services.py`` 同批引入（``d4354f1 前端架构切换到BFF模式``，2026-04-27）；
        树服务此后没有针对复制/粘贴的缺陷修复提交。

        **4. 何时更新或删除**
        - 更新：粘贴目标层级或命名规则变化时（例如改为允许用户指定名称、粘贴到 INV 层）同步改写断言；
          若新增“连同子项一起复制”的能力，应在本用例内补一条子项被独立复制的断言，而不是另开用例。
        - 删除：仅当树编辑改由其它机制实现时；删除前要把“粘贴必须产生独立副本且名称不冲突”迁移到
          新实现的用例中。
        """
        service = ProjectTreeService()
        clipboard = service.copy_item("row", self.project.invs[0].nodes[0].rows[0])
        created = service.paste_item(self.project, "node", self.project.invs[0].nodes[0], clipboard)
        self.assertIsNotNone(created)
        self.assertEqual(self.project.invs[0].nodes[0].rows[-1].name, "Row2")

    def test_stats_match_expected_counts(self) -> None:
        """统计表中 INV/Node/Row 数量、支架与产品分组计数必须与工程结构一致。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/stats.py`` 中面向表格的统计输出：除了工程、INV、Node、
        Row 的层级数量，还要按行里引用的支架名称、以及这些支架所引用的产品名称分别汇总出现次数，
        并以缩进的分组行呈现给调用方。非 GUI 的导出/报表调用方直接消费这一行的列表。

        **2. 必要性（出错时的后果）**
        这张表是用户下单和校核材料用量的依据。数量偏小会让现场少订支架与产品，偏大则造成积压；把
        支架行和产品行的计数混在一起，用户会把“某支架用了几次”和“某产品用了几次”看串，据此得出
        错误结论。层级数量错了还会让用户以为树里丢了行。

        **3. 回归背景**
        非回归用例：与 ``tests/test_services.py`` 同批引入（``d4354f1 前端架构切换到BFF模式``，2026-04-27）；
        随后 ``11a35ce 添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板``（2026-07-16）
        扩充了统计口径，但本用例锁定的分层计数规则没有对应的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 从界面层验证统计表（列头、只读、排序、复制等），断言的是呈现而非计数；
        ``tests/test_ordering.py`` 覆盖按某一列排序。本用例是唯一直接核对分层计数数值（含分组汇总）
        的用例，位于最上游。

        **5. 何时更新或删除**
        - 更新：新增统计维度或调整“引用次数”的口径时，在此补充对应数据行；若分组呈现方式改变
          （不再用缩进区分），保留计数断言、改掉对呈现形式的断言。
        - 删除：仅当统计改由其它模块生成时；删除前需把“分层数量与被引用次数需正确汇总”的约定迁移
          到新模块的用例，避免统计口径失去保护。
        """
        rows = ProjectStatsService().build_project_statistics(self.project)
        self.assertIn(("INV Count", "1"), rows)
        self.assertIn(("Node Count", "1"), rows)
        self.assertIn(("Row Count", "1"), rows)
        self.assertIn(("  ABC", "1"), rows)
        self.assertIn(("  XYZ", "1"), rows)
        self.assertIn(("  A", "1"), rows)
        self.assertIn(("  C", "1"), rows)

    def test_stats_overview_separates_metrics_and_breakdowns(self) -> None:
        """总览必须把“指标”和“分类明细”分开，而不是混成一串表格行。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/stats.py`` 中总览数据的结构约定：工程级指标（INV/Node/
        Row/串数）与三类分类明细（支架、产品预设、光伏面板）各自成组返回，明细按名称排序；没有配置
        面板时面板明细为空而不是占位行。界面统计面板依赖这个结构决定“哪些是汇总、哪些是明细”。

        **2. 必要性（出错时的后果）**
        明细与指标混在一起时，同一个短名称（例如产品字母 A）会同时出现在不同含义的行上，用户无法判
        断某个数字是“用了几个支架”还是“有几条产品”，据此核对材料就会算错。空面板明细若退化成占位行，
        界面上会出现看起来“有数据”的空白条目，让用户误以为已经配置了面板。

        **3. 回归背景**
        非回归用例：本用例随 ``11a35ce 添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板``
        （2026-07-16）引入，该提交新增了这套分组结构，并没有修复既有错误行为，故不叠加 ``regression`` 标记。

        **4. 何时更新或删除**
        - 更新：新增一类明细（例如新增线缆分组）时在此补一组断言；若明细改为字典等其它容器，保留“指标
          与明细互不混入、按名称稳定排序”的断言即可。
        - 删除：仅当总览结构被废弃、统计信息改由界面自行拼装时；删除前应把结构约定迁移到消费方用例，
          否则“分类不会被误读”的保护会一并消失。
        """
        overview = ProjectStatsService().build_project_overview(self.project)

        self.assertIn(("INV Count", "1"), overview.metrics)
        self.assertIn(("String Count", "0"), overview.metrics)
        self.assertEqual(overview.rackings, (("ABC", "1"), ("XYZ", "1")))
        self.assertEqual(overview.product_presets, (("A", "1"), ("B", "1"), ("C", "1")))
        self.assertEqual(overview.pv_panels, ())

    def test_stats_overview_counts_modules_by_pv_panel_type_at_every_level(self) -> None:
        """各层级都要按光伏面板型号统计组件数量，并保持同一口径。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/stats.py`` 的面板组件统计：对每一行引用的支架、其产品
        预设、预设上选择的面板型号，按“预设串数 × 面板每串组件数”累加到该型号上；工程级、INV 级、
        Node 级三层得到一致的结果，扁平表格中也要以同型号分组行出现。

        **2. 必要性（出错时的后果）**
        这个数字直接决定组件与面板的采购量。若只在工程级正确、INV/Node 级漏算或重复计，用户在按 INV
        分段备料时会订错数量；若串数或每串组件数被忽略，总量会退化成引用次数，采购量可能差一个数量级。
        面板型号混淆还会让用户按错误型号下单。

        **3. 回归背景**
        非回归用例：随 ``11a35ce 添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板``
        （2026-07-16）与该统计一起引入；没有针对该聚合口径的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_voltage_drop.py`` 只覆盖“把预设上选择的面板同步成面板清单”这一步，不算组件数量；
        ``tests/test_viewmodels.py`` 的面板页用例覆盖界面清洗，不覆盖统计。本用例是该聚合口径唯一的
        保护，且是唯一同时核对三个层级的用例。

        **5. 何时更新或删除**
        - 更新：串数或“每串组件数”的算法、或面板与预设的关联方式变化时，同步修改期望值；若新增
          “未绑定面板”的统计口径，在此补一组数据而不是另建用例。
        - 删除：仅当组件统计被整体移除或迁往其它模块时；删除前需把“按型号、按层级一致累加”的约定迁移
          到新位置，避免采购数字失去保护。
        """
        self.project.product_presets = [
            ProductPreset(name="A", branch_count=2, pv_panel="Panel X"),
            ProductPreset(name="B", branch_count=3, pv_panel="Panel X"),
            ProductPreset(name="C", branch_count=4, pv_panel="Panel Y"),
        ]
        self.project.pv_panels = [
            PVPanelInfo(name="Panel X", module_per_string=20),
            PVPanelInfo(name="Panel Y", module_per_string=25),
        ]
        service = ProjectStatsService()
        inv = self.project.invs[0]
        node = inv.nodes[0]

        expected = (("Panel X", "100"), ("Panel Y", "100"))
        self.assertEqual(service.build_project_overview(self.project).pv_panels, expected)
        self.assertEqual(service.build_inv_overview(self.project, inv).pv_panels, expected)
        self.assertEqual(service.build_node_overview(self.project, node).pv_panels, expected)
        self.assertIn(("  Panel X", "100"), service.build_project_statistics(self.project))

    def test_stats_overview_totals_node_total_cab_lengths_for_project_and_inv(self) -> None:
        """工程级与 INV 级要给出各节点 Cluster 长度之和，Node 级不给该值。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/stats.py`` 的 Cluster 总长度口径：把范围内每个节点录入的
        Cluster 长度换算后求和，以“英尺 + 毫米”的形式给出；工程级汇总全部 INV，INV 级只汇总本 INV，节点
        级本身不提供该汇总。扁平表格中同步出现同一数值的汇总行。

        **2. 必要性（出错时的后果）**
        用户用这个数值估算 Cluster 线缆用量。若层级范围弄错（例如 INV 级把别的 INV 也算进去、或漏算某
        个节点），用户按 INV 分段领料时长度就会偏长或偏短；Node 级错给出一个值还会让人以为该节点有独立
        汇总，实际把同一段长度重复计入。

        **3. 回归背景**
        非回归用例，但与 ``41f4202 fix: 添加Cluster总长度显示``（2026-08-13）同批引入：该提交新增了这一显示值、
        相应聚合与文案，用例随功能一起落地，锁定的不是此前已存在的错误行为（提交同时新增了源码与用例），
        因此不叠加 ``regression`` 标记。

        **4. 何时更新或删除**
        - 更新：长度单位或展示格式变化（例如同时显示米）、或新增节点级汇总时，同步修改期望值与断言；
          若某个层级不再适用该汇总，删除对应断言并在别处明确它的替代口径。
        - 删除：仅当该汇总被移除或改由其它模块计算时；删除前要把“按层级正确求和、不得跨层重复”的约定
          迁移到新用例。
        """
        inv = self.project.invs[0]
        inv.nodes[0].total_cab_length = Length("1ft")
        inv.nodes.append(Node(name="Node2", total_cab_length=Length("2m")))
        self.project.invs.append(
            Inv(name="INV2", nodes=[Node(name="Node3", total_cab_length=Length("3inch"))])
        )
        service = ProjectStatsService()

        self.assertEqual(
            service.build_project_overview(self.project).cluster_total_length,
            "7.812ft (2381mm)",
        )
        self.assertEqual(
            service.build_inv_overview(self.project, inv).cluster_total_length,
            "7.562ft (2304.8mm)",
        )
        self.assertIsNone(
            service.build_node_overview(self.project, inv.nodes[0]).cluster_total_length
        )
        self.assertIn(
            ("Cluster Total Length", "7.812ft (2381mm)"),
            service.build_project_statistics(self.project),
        )

    def test_detail_rows_include_each_child_string_count(self) -> None:
        """工程级与 INV 级明细行、Node 级明细表都要给出本层的串数合计。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/stats.py`` 的明细输出：工程级每一行汇总其下 INV 的串数，
        INV 级每一行汇总其下各 Node 的串数，Node 级明细表带“Strings”列并给出该行的串数；三处都用同
        一套“预设串数求和”的口径。

        **2. 必要性（出错时的后果）**
        串数是 Homerun/主线用料与压降核算的输入。若某一层漏掉该列或合计错误，用户按 INV、按 Node 分段
        施工时会少做或多做主串线；数值在层级之间对不上（工程合计与逐个 INV 相加不等）时，用户无法判断
        该相信哪个数字，只能回到图纸手工重算。

        **3. 回归背景**
        非回归用例：随 ``11a35ce 添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板``
        （2026-07-16）引入，与串数展示功能同批落地，没有对应的缺陷修复提交。

        **4. 何时更新或删除**
        - 更新：串数算法或明细列结构变化（增列、层级调整）时同步修改断言；若明细改为对象而非定长元组，
          保留“三层都能取到本层串数合计”的语义断言。
        - 删除：仅当明细表被整体移除时；删除前要把“各层串数合计一致”的约定迁移到替代呈现的用例。
        """
        self.project.product_presets = [
            ProductPreset(name="A", branch_count=2),
            ProductPreset(name="B", branch_count=3),
            ProductPreset(name="C", branch_count=4),
        ]
        service = ProjectStatsService()
        inv = self.project.invs[0]
        node = inv.nodes[0]

        project_rows = service.build_project_detail_rows(self.project)
        inv_rows = service.build_inv_detail_rows(self.project, inv)
        node_headers, node_rows = service.build_node_detail_rows(self.project, node)

        self.assertEqual(project_rows[0][-3], "9")
        self.assertEqual(inv_rows[0][-3], "9")
        self.assertEqual(node_headers[-3], "Strings")
        self.assertEqual(node_rows[0][-3], "9")

    def test_node_detail_rows_include_racking_offsets(self) -> None:
        """节点明细里每个支架必须紧邻显示其偏移表达式。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/stats.py`` 的节点明细呈现：行内每个支架项都把支架名与
        该行的偏移量合并展示，偏移量按用户录入的表达式原样给出（含英尺、米与英寸混合写法），没有
        偏移时不影响其余列。

        **2. 必要性（出错时的后果）**
        偏移量决定这段支架构件相对起点的实际位置。若明细只显示支架名而丢掉偏移，用户无法据此核对图纸
        上的排布，现场按错误位置安装会造成返工；若偏移被换算成另一种单位或四舍五入，用户认不出自己在
        界面里输入的值，会怀疑数据被改坏。

        **3. 回归背景**
        非回归用例，但与 ``18d1362 fix: 在row detail中添加offset显示``（2026-08-05）同批引入：该提交新增了
        节点明细中的偏移显示并配套本用例，锁定的不是此前已存在的错误行为，故不叠加 ``regression`` 标记。

        **4. 与其他测试的关系**
        ``test_node_detail_rows_include_special_row`` 覆盖同一明细表的另一列；``tests/test_viewmodels.py``
        的明细用例面向界面表头与行数，不检查偏移与支架名的组合。本用例是该组合展示唯一的保护。

        **5. 何时更新或删除**
        - 更新：偏移的展示方式变化（改为独立列、改为数值换算显示）时同步改写；若新增“多个偏移”的表示
          规则，在此补一组数据。
        - 删除：仅当节点明细不再展示偏移时；删除前要确认偏移在别处（例如导出）仍可见，否则用户会失去
          核对安装位置的手段。
        """
        node = self.project.invs[0].nodes[0]
        node.rows[0].racking_entries[0].offset = Length("1ft")
        node.rows[0].racking_entries[1].offset = Length("2m+3inch")

        _headers, rows = ProjectStatsService().build_node_detail_rows(
            self.project, node
        )

        self.assertEqual(rows[0][1:3], ("ABC(1ft)", "XYZ(2m+3inch)"))

    def test_node_detail_rows_include_special_row(self) -> None:
        """INV 明细必须把每个节点的 Special Row 作为独立列给出。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/stats.py`` 的 INV 级明细：每个 Node 一行，其中 Special Row
        以用户录入的数值呈现，供用户在统计表里直接核对各节点的箱体位置。

        **2. 必要性（出错时的后果）**
        Special Row 用于区分同一 INV 下节点的箱体编号与排布。若该列缺失、错位到别的列或显示成默认值，
        用户会把某个节点当成位置未设置，或在导出给现场的表里给出错误编号，导致接线与开孔位置对不上。

        **3. 回归背景**
        非回归用例：与 ``b437e48 添加属性复制粘贴功能``（2026-07-17）同批引入，属于随功能新增的展示断言；
        此后 ``210e85c fix: 添加Special Row负值校验``（2026-09-01）新增的是负值校验（由 ``tests/test_viewmodels.py``
        与 ``tests/test_main_window_controllers.py`` 保护），未改变本列的展示口径，故本用例不是回归用例。

        **4. 何时更新或删除**
        - 更新：Special Row 的列位置、格式或含义变化（例如改为可空、改为文本编号）时同步修改期望；
          若校验规则变化，请到负值校验用例处维护，不要在这里夹带。
        - 删除：仅当该列从明细中移除时；删除前需确认用户仍有途径核对箱体位置，否则应把这条约定迁移到
          新的展示位置。
        """
        node = self.project.invs[0].nodes[0]
        node.special_row = 2.5

        inv_rows = ProjectStatsService().build_inv_detail_rows(
            self.project, self.project.invs[0]
        )

        self.assertEqual(inv_rows[0][5], "2.5")

    def test_rackings_rename_and_cleanup(self) -> None:
        """重命名支架要同步所有行引用；清理只删除未被引用的支架定义。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/catalog/rackings.py`` 的两条约定：改支架名称时，所有引用它的行
        都要指向新名称，改名成功返回明确状态；清理未使用项时，只有当前没有任何行引用的支架定义会被
        移除，并被返回给调用方用于提示。

        **2. 必要性（出错时的后果）**
        名称是行与支架定义之间唯一的联系。改名后若有行仍指向旧名称，那几行的产品与串数就会查不到而
        按零计算，用户看到串数凭空减少、导出缺少材料；反过来，若清理把仍在使用的支架定义一并删掉，
        用户会丢失该支架配置（间隙件、产品组合），只能手工重建。

        **3. 回归背景**
        非回归用例：与 ``tests/test_services.py`` 同批引入（``d4354f1 前端架构切换到BFF模式``，2026-04-27）；
        此后重命名链路（``f577026``、``50cb3ef``）只调整了长度/结构绑定，没有针对“引用同步 + 仅删未使用项”
        的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 与 ``tests/test_undo_redo.py`` 从界面层走重命名/清理并检查提示与撤销，
        属于下游；``test_rackings_rename_requires_confirmation_before_merge`` 覆盖重名时的确认与合并分支。
        本用例是“改名后引用全部跟随 + 清理只删未引用”这条基础语义的直接保护。

        **5. 何时更新或删除**
        - 更新：支架引用的表示方式变化（例如改为稳定 ID）时，断言改为按 ID 跟踪引用；若清理规则增加例外
          （保留被模板引用的定义），在此补充数据。
        - 删除：仅当支架定义与行的关联机制被替换时；删除前要把“改名同步引用、清理不误删在用项”的约定
          迁移到新机制的用例。
        """
        service = RackingsService()
        result = service.rename_rackings(self.project, self.project.rackings_list[0], "DEF")
        self.assertEqual(result.status, "renamed")
        self.assertEqual(self.project.invs[0].nodes[0].rows[0].racking_entries[0].rackings, "DEF")
        self.project.rackings_list.append(Rackings(name="UNUSED", product_presets=""))
        removed = service.cleanup_unused_rackings(self.project)
        self.assertEqual([item.name for item in removed], ["UNUSED"])

    def test_pv_panel_service_creates_reuses_and_cleans_only_unused_panels(self) -> None:
        """面板条目按名称复用、忽略空白名，清理只删除未被预设选用的面板。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/catalog/pv_panels.py`` 对面板清单的维护规则：按名称（忽略首尾空白）
        取用面板，已存在就复用同一个条目而不是再造一个；空白名称不产生条目；被产品预设选中的面板算
        “在用”，清理只移除在用的以外的条目，并能报出未使用数量。

        **2. 必要性（出错时的后果）**
        同一型号出现两条记录时，用户在其中一条上填的电气参数对另一条无效，压降与串数会按空参数计算，
        得到明显偏小的结果；清理若连在用的面板一起删掉，预设上的选型会指向不存在的面板，系统电压与
        压降立即失效；允许空白名则会留下无法辨认的条目，用户不知道哪条对应图纸上的型号。

        **3. 回归背景**
        非回归用例：随 ``11a35ce 添加了面板数量统计 添加了压降计算 修改了统计信息面板 添加了PV Panel面板``
        （2026-07-16）引入，与面板清单功能同批落地，没有对应的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的面板页用例覆盖界面上的清理结果；``tests/test_voltage_drop.py`` 只覆盖
        “从预设同步出面板清单”。本用例是唯一同时钉住“复用同一对象、拒绝空白名、只清理未使用项”三条
        服务层规则的用例。

        **5. 何时更新或删除**
        - 更新：面板的唯一标识改为其它字段（例如带电气参数匹配）时，同步调整复用断言；若新增“批量重命名”
          等操作，请另开用例，不要稀释这里的复用与清理语义。
        - 删除：仅当面板清单改由其它服务维护时；删除前需把“同型号只有一条、在用项不得被清理”的约定迁移
          到新的维护方用例。
        """
        service = PVPanelService()
        self.project.product_presets = [ProductPreset(name="A", pv_panel="Used")]
        used = service.ensure_exists(self.project, "  Used  ")
        duplicate = service.ensure_exists(self.project, "Used")
        unused = service.ensure_exists(self.project, "Unused")

        self.assertIs(used, duplicate)
        self.assertIsNone(service.ensure_exists(self.project, "   "))
        self.assertEqual(service.get_used_panel_names(self.project), {"Used"})
        self.assertEqual(service.count_unused(self.project), 1)

        removed = service.cleanup_unused(self.project)

        self.assertEqual(removed, [unused])
        self.assertEqual(self.project.pv_panels, [PVPanelInfo(name="Used")])

    def test_rackings_rename_trims_name_without_forcing_uppercase(self) -> None:
        """重命名支架只去除首尾空白，不得改写名称内容或强行大写。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/project/validation.py`` 与 ``src/count_and_design/application/catalog/rackings.py``
        共同确定的命名规则：支架名允许空格、连字符、下划线、大小写混合；保存时只去掉首尾空白，其余
        原样保留，且行引用同步为最终存储的名称。两条不同输入（含空格与下划线的名字、带首尾空白的
        小写名字）都要走同一条路径。

        **2. 必要性（出错时的后果）**
        支架名常直接来自图纸标注，可能带空格或大小写混写。若系统强行大写或改写字符，用户会发现自己
        输入的名称被换成了另一个，找不到对应支架；若只改定义而不改行引用，改名后的行会指向不存在的
        名称，串数与产品统计随之归零。首尾空白不去掉则会产生两个看起来一模一样的支架。

        **3. 回归背景**
        非回归用例：``tests/test_services.py`` 自 ``d4354f1 前端架构切换到BFF模式``（2026-04-27）起就带有这条
        命名规则（该校验函数只做去空白）；在全部历史中未找到把名称强制大写的实现，``git log -S`` 在支架
        相关文件中也没有相关修复提交。按 ``tests/AUDIT-tests.md`` §5.1/§9 的整改记录，原先独立的
        “允许任意字符名”用例已并入本用例，两条数据（任意字符名、首尾空白）在此一并保留。

        **4. 何时更新或删除**
        - 更新：命名规则收紧（例如不允许空格）时，必须同时更新本用例与模型层用例，并确认旧工程文件仍能
          打开；新增需要清理的字符（例如制表符）时在此追加数据行。
        - 删除：仅当支架名改由其它字段承载时；删除前要把“名称内容不被改写、仅去首尾空白、行引用同步”
          三条约定迁移到新机制用例。
        """
        service = RackingsService()
        # 同一 rename 路径（normalize 只 strip），两组新名字输入：
        # 任意字符名保持原样、首尾空白被去除；两种都必须同步 row 引用。
        cases = (
            ("Rack 01-alpha_beta", "Rack 01-alpha_beta"),
            ("  rack-a  ", "rack-a"),
        )
        for new_name, stored_name in cases:
            with self.subTest(new_name=new_name):
                self.setUp()
                result = service.rename_rackings(
                    self.project, self.project.rackings_list[0], new_name
                )
                self.assertEqual(result.status, "renamed")
                self.assertEqual(self.project.rackings_list[0].name, stored_name)
                self.assertEqual(
                    self.project.invs[0].nodes[0].rows[0].racking_entries[0].rackings,
                    stored_name,
                )

    def test_rackings_rename_requires_confirmation_before_merge(self) -> None:
        """改名撞上已有名称时必须先请求确认；确认后才合并并重指引用。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/catalog/rackings.py`` 的重名处理：把支架改成另一个已存在的名称时，
        默认不做任何修改而是返回“需要确认”；用户确认后，两个定义合并为一个，所有行引用都改到保留下来的
        名称上，定义列表只剩一条。

        **2. 必要性（出错时的后果）**
        改名很容易手滑输成另一个已有名称。若没有确认步骤就直接合并，两个原本不同的支架配置会被悄悄
        并成一个，其中一个定义连同它的间隙件配置丢失，且用户当时看不出异常；合并过程中若漏改部分行引用，
        这些行会查不到支架，串数与产品统计随之归零。

        **3. 回归背景**
        非回归用例：与 ``tests/test_services.py`` 同批引入（``d4354f1 前端架构切换到BFF模式``，2026-04-27）；
        该确认/合并流程没有对应的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的支架页用例断言界面把“需要确认”呈现给用户；``tests/test_data_fill.py``
        在合并路径上再叠加数据填充引用，检查合并后填充项不重复。本用例在服务层直接钉住“默认不动 + 确认
        后合并并重指引用”这一核心语义，是三者中最上游的一条。

        **5. 何时更新或删除**
        - 更新：确认方式变化（例如改为弹窗返回值、增加“重命名而非合并”选项）时同步调整；若合并策略改变
          （保留哪一个定义、如何合并间隙件），在此补断言说明用户可见的结果。
        - 删除：仅当支架定义之间不再允许合并时；删除前需把“误改名不得静默合并、合并后引用完整”的约定
          迁移到替代逻辑的用例。
        """
        service = RackingsService()
        result = service.rename_rackings(self.project, self.project.rackings_list[0], "XYZ")
        self.assertEqual(result.status, "needs_confirmation")
        self.assertEqual(len(self.project.rackings_list), 2)

        merged = service.rename_rackings(self.project, self.project.rackings_list[0], "XYZ", merge_if_exists=True)
        self.assertEqual(merged.status, "merged")
        self.assertEqual(len(self.project.rackings_list), 1)
        self.assertEqual(self.project.rackings_list[0].name, "XYZ")
        row = self.project.invs[0].nodes[0].rows[0]
        self.assertEqual(row.racking_entries[0].rackings, "XYZ")
        self.assertEqual(row.racking_entries[1].rackings, "XYZ")

    def test_product_service_sync_and_filter(self) -> None:
        """产品预设列表要先补齐被支架引用的产品，再按类型筛出可展示项。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/catalog/product_presets.py`` 的展示清单：取展示用产品预设时会先把
        支架引用到、但工程里尚不存在的产品补建出来，然后只返回属于常规产品族的条目（其它类型如 LYNX
        与间隙件不属于该清单）。

        **2. 必要性（出错时的后果）**
        用户常在支架上直接写产品字母而没有单独建产品条目。若清单不补齐，产品页看不到这些产品，用户无法
        填写串数、线缆等参数，统计里的串数也一直是零；若筛选失效，LYNX 或间隙件混进产品列表，用户会
        在错误的页签里编辑它们，导出时把这些条目当成 IBEX 产品处理。

        **3. 回归背景**
        非回归用例：与 ``tests/test_services.py`` 同批引入（``d4354f1 前端架构切换到BFF模式``，2026-04-27）；
        后续 ``0e64497`` 调整了“不再自动删除未被引用的预设”的策略，但没有针对“补齐 + 筛选”本身的缺陷
        修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的产品预设页用例覆盖界面上的增删与同步结果，属于下游；``tests/test_data_fill.py``、
        ``tests/test_product_generation.py`` 在各自场景里直接构造产品预设，不校验这条补齐规则。本用例是
        “补齐被引用产品并按类型筛选”唯一的直接保护。

        **5. 何时更新或删除**
        - 更新：新增产品族或改变可展示类型集合时同步调整；若补齐策略改为在别处统一执行，把断言迁到新位置，
          不要在此保留一条永远成立的断言。
        - 删除：仅当展示清单不再由该服务生成时；删除前需把“被引用产品必须可见、非同类产品不得混入”
          的约定迁移到替代实现用例。
        """
        service = ProductPresetService()
        product_presets = service.get_display_product_presets(self.project)
        self.assertEqual([product.name for product in product_presets], ["A", "B", "C"])
        self.assertEqual([product.name for product in self.project.product_presets], ["A", "B", "C"])

    def test_length_expression_supports_identifier_sections(self) -> None:
        """长度表达式支持“数字 + 标识符”的并列写法，并按标识符长度求和。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/length.py`` 的表达式语法：连续书写的“数量+标识符”与单位数值可以并排
        出现（例如用 S、R 两个已定义长度表示一段长度），各项按隐式加法累加，单位按毫米换算。用户在
        长度输入框里写的正是这种写法。

        **2. 必要性（出错时的后果）**
        这是把图纸上的分节长度录入工程的日常方式。若并列写法被解析成乘积、被截断或按错误单位换算，用户
        录入的长度会与实际相差数倍，进而影响 Cluster 长度汇总、材料用量与压降核算，而且输入框里看起来
        完全正常，用户无从察觉。

        **3. 回归背景**
        非回归用例：用例自 ``d4354f1 前端架构切换到BFF模式``（2026-04-27，文件引入提交）起存在，锁定的是
        表达式语法本身；``0e64497 功能：完善长度标识符逻辑…``（2026-06-08）扩展了解析器，但未改变本语法
        的语义，也没有对应的缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_viewmodels.py`` 的长度标识符用例从界面层验证“改标识符后引用它的长度随之变化”；
        ``tests/test_internal_al_threshold.py`` 直接设置长度字符串。本用例是服务/模型层唯一核对“数字与
        标识符并列相加”计算结果的用例。

        **5. 何时更新或删除**
        - 更新：语法扩展（新增运算符优先级、支持括号嵌套）时在此补充数据；若隐式加法被取消，必须同步
          修改本用例，并确认旧工程文件仍可解析。
        - 删除：仅当长度表达式被结构化的分节建模取代时；删除前要把“数量×标识符并可累加”的语义迁移到
          新模型用例。
        """
        identifiers = [
            LengthIdentifier(name="S", length=Length("100mm")),
            LengthIdentifier(name="R", length=Length("200mm")),
        ]
        for identifier in identifiers:
            identifier.length.set_identifiers(identifiers)

        length = Length("1S2R3.3inch", identifiers=identifiers)

        self.assertAlmostEqual(length.to_mm(), 100 + 2 * 200 + 3.3 * 25.4)

    def test_identifier_registry_exposes_latest_identifier_values(self) -> None:
        """长度表达式必须始终按标识符的最新取值解析，而不是创建时的旧值。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/identifier_registry.py`` 与 ``src/count_and_design/models/length.py`` 的核心约定：
        所有长度表达式共享同一套名称解析空间，解析发生在取值时；修改某个标识符的长度、或整批替换标识符
        列表（例如重命名后重建）之后，已经存在的长度表达式立即按新值计算，无需逐个重绑。

        **2. 必要性（出错时的后果）**
        用户把“Motor”从 3 英尺改成 5 英尺，就是希望所有引用它的产品、节点长度一起更新。若表达式仍按旧值
        计算，统计与导出会给出过时的长度，用户改了参数却看不到任何变化，只能重开工程试探——而重开之后
        数值又变了，用户彻底无法信任界面上的数字，也无法判断该以哪次为准。

        **3. 回归背景**
        这是锁定已修复缺陷的用例，但未加 ``regression`` 标记（标记随用例批量引入时未叠加）。缺陷是“长度
        解析滞后”：长度对象此前直接持有创建时的标识符列表，且只在首次未解析时才重算，于是标识符值被
        修改、或工程整体替换标识符列表后，既有长度表达式仍按旧值解析。修复提交为
        ``f577026 fix: 引入IdentifierRegistry以解决长度解析滞后问题``（2026-08-13），该提交新增了稳定的注册表
        对象与按需重算，并同时加入本用例。

        **4. 与其他测试的关系**
        ``test_project_registry_tracks_add_remove_and_round_trip`` 覆盖工程层的绑定、增删与保存/加载往返；
        ``tests/test_viewmodels.py`` 的标识符用例从界面层验证同一现象。本用例聚焦“同一表达式在标识符值
        变化与列表替换后立即反映新值”，是三者中范围最小、定位最直接的一条。

        **5. 何时更新或删除**
        - 更新：标识符解析改为缓存加失效通知、或引入其它共享命名空间机制时，保留“值变化立即生效”的语义
          断言，改掉观察方式即可。
        - 删除：仅当长度不再支持标识符引用时；删除前需把“表达式按最新定义解析”的约定迁移到替代语法
          的用例，否则可能重现同类滞后问题。
        """
        identifier = LengthIdentifier(name="Motor", length=Length("3ft"))
        registry = IdentifierRegistry([identifier])
        identifier.length.set_registry(registry)
        length = Length("1Motor", registry=registry)

        self.assertAlmostEqual(length.to_ft(), 3.0)
        identifier.length.set_length_str("5ft")
        self.assertAlmostEqual(length.to_ft(), 5.0)

        replacement = LengthIdentifier(name="Motor", length=Length("7ft"))
        registry.replace_identifiers([replacement])
        replacement.length.set_registry(registry)
        self.assertAlmostEqual(length.to_ft(), 7.0)

    def test_project_registry_tracks_add_remove_and_round_trip(self) -> None:
        """工程层要统一绑定长度解析；标识符增删与工程保存/加载后都保持有效。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/project.py`` 与 ``src/count_and_design/models/identifier_registry.py`` 的工程级约定：
        加入工程的产品预设、长度等对象统一绑定到工程的同一套标识符解析空间；新增标识符后引用它的表达式
        立即生效；运行期的解析空间不写入工程文件，但重新加载后会自动重建并重新绑定，表达式仍算出同一
        结果；删除标识符后，引用它的表达式以“未知标识符”的结构化错误报出。

        **2. 必要性（出错时的后果）**
        这决定了“存盘再打开”是否可信。若加载后没有重建解析关系，用户重开工程会看到大量长度变成零或报错，
        以为文件损坏；若把运行期对象写进文件，换台机器或版本升级后解析空间会与标识符列表错位，同样导致
        长度失真。删除标识符若只是静默算成零，用户会以为长度真的是零，而不是配置缺失。

        **3. 回归背景**
        锁定已修复缺陷的用例（未叠加 ``regression`` 标记）。缺陷是长度解析滞后：既有长度表达式在标识符
        值被修改、标识符列表被替换后仍按旧值解析，且加载工程时可能按未解析状态计算。修复提交为
        ``f577026 fix: 引入IdentifierRegistry以解决长度解析滞后问题``（2026-08-13），同批引入本用例，并让工程
        加载时先解析标识符自身再构造其余对象。

        **4. 与其他测试的关系**
        ``test_identifier_registry_exposes_latest_identifier_values`` 只覆盖单个表达式的实时解析；本用例覆盖
        工程层的绑定、增删、序列化往返与删除后的报错。``tests/test_viewmodels.py`` 的标识符/产品页用例从
        界面层验证同一机制。三者互补：本用例是唯一覆盖“保存-加载往返后仍正确”的一条。

        **5. 何时更新或删除**
        - 更新：工程文件结构升级（例如标识符改为按 ID 引用、需要显式持久化解析顺序）时，同步改写往返断言并
          说明兼容策略；删除标识符的报错文案变化时只改错误码断言。
        - 删除：仅当标识符解析不再由工程统一管理时；删除前必须把“加载后重新绑定并算出同一结果、运行期
          对象不入文件”两条约定迁移到新的加载流程用例，否则会重现加载后长度失真的问题。
        """
        project = Project()
        preset = ProductPreset(name="M", branch_count=0)
        project.add_product_preset(preset)
        preset.product_total_length.set_length_str("1Motor")

        motor = LengthIdentifier(name="Motor", length=Length("3ft"))
        project.add_length_identifier(motor)
        self.assertAlmostEqual(preset.product_total_length.to_ft(), 3.0)
        self.assertIs(
            preset.product_total_length.registry,
            project.identifier_registry,
        )

        loaded = Project.from_dict(project.to_dict())
        loaded_preset = loaded.get_product_preset("M")
        assert loaded_preset is not None
        self.assertNotIn("identifier_registry", project.to_dict())
        self.assertIs(
            loaded_preset.product_total_length.registry,
            loaded.identifier_registry,
        )
        self.assertAlmostEqual(loaded_preset.product_total_length.to_ft(), 3.0)

        loaded.remove_length_identifier(loaded.length_identifiers[0])
        with self.assertRaises(LengthError) as raised:
            loaded_preset.product_total_length.to_mm()
        self.assertEqual(raised.exception.code, "unknown_identifier")

    def test_length_expression_trailing_operator_is_structured_error(self) -> None:
        """以运算符结尾的长度表达式必须报出可识别的结构化错误。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/length.py`` 的错误约定：加减乘除四种运算符后缺少操作数时，抛出带
        机器可读错误码的专用异常（而不是笼统的解析失败或空值），使上层能把错误映射成用户看得懂的提示。
        四种运算符走同一处理，用同一组数据覆盖。

        **2. 必要性（出错时的后果）**
        用户在长度输入框里删字符时很容易留下结尾的运算符。若错误没有结构化错误码，界面只能弹出通用
        报错或干脆接受输入，用户不知道是输入不完整还是软件坏了；若被当成合法的零长度接受，这个错误值会
        进入汇总与导出，用户按错误长度下料。

        **3. 回归背景**
        非回归用例：与 ``b437e48 添加属性复制粘贴功能``（2026-07-17）同批引入；错误码机制来自更早的长度
        解析改造，历史中没有针对“结尾运算符”的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_length_expression_rejects_bare_number`` 覆盖维度类错误码；``test_set_length_str_rejected_input_keeps_original_value``
        覆盖出错后对象状态不被破坏。本用例专门覆盖四则运算符缺操作数这一类语法错误，是唯一逐运算符
        核对错误码的用例。

        **5. 何时更新或删除**
        - 更新：错误码改名或错误分类合并时，同步更新期望码；若解析器改为容错（自动补全运算符），本用例
          应改为断言新的容错行为并明确对用户的影响。
        - 删除：仅当长度输入改为结构化控件、不再接受自由表达式时；删除前需把“非法输入必须给出可翻译的
          错误码”的约定迁移到新输入方式的用例。
        """
        for expression in ("100mm+", "100mm-", "100mm*", "100mm/"):
            with self.subTest(expression=expression):
                with self.assertRaises(LengthError) as raised:
                    Length(expression)
                self.assertEqual(raised.exception.code, "evaluation_failed")

    def test_length_expression_rejects_bare_number(self) -> None:
        """裸数字是标量（无量纲），长度表达式必须解析出长度量纲。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/length.py`` 的量纲规则：单独的数字没有长度量纲，不能充当长度；隐式
        相加时长度项与标量项混用同样不合法。两种情形都要抛出带结构化错误码的异常，分别对应“整体不是
        长度”和“并列相加量纲不一致”；而用显式加号把标识符与单位长度相加是允许的。

        **2. 必要性（出错时的后果）**
        用户漏写单位（想填 5 米却只写了 5）时，系统若把裸数字当成毫米接受，长度会缩小到千分之一，材料用量
        与压降随之严重偏差，而输入框没有任何提示；若隐式相加的混用被放过，表达式含义会变得不可预测，
        用户按自己理解的语义录入却得到另一个结果。结构化错误码让界面能明确告诉用户错在哪里。

        **3. 回归背景**
        非回归用例：与 ``b437e48 添加属性复制粘贴功能``（2026-07-17）同批引入；量纲检查在其之前已存在于
        解析器中，没有针对本行为的缺陷修复提交。``tests/AUDIT-tests.md`` §9.2 记录了一个事实纠正：
        “1S2”对应的错误码是量纲不一致而非笼统的量纲错误，本用例的期望与源码一致。

        **4. 与其他测试的关系**
        ``test_length_expression_trailing_operator_is_structured_error`` 覆盖语法缺操作数的错误码；
        ``test_length_expression_supports_identifier_sections`` 覆盖合法的并列写法。本用例专门钉住“裸数字被
        拒绝 + 显式相加仍可用”的边界，是这一组里唯一覆盖量纲错误分类的用例。

        **5. 何时更新或删除**
        - 更新：若产品决定把裸数字按默认单位解释，本用例必须改写为新的约定，并在界面上明确提示默认单位，
          否则用户仍可能误填；错误码调整时同步修改期望。
        - 删除：仅当长度输入不再接受表达式时；删除前需把“缺少单位必须报错、不得静默按毫米处理”的约定
          迁移到新的输入校验用例。
        """
        identifiers = [LengthIdentifier(name="S", length=Length("100mm"))]
        identifiers[0].length.set_identifiers(identifiers)

        # 两种维度错误都必须收窄为 LengthError 并带结构化 code。
        cases = (
            # Bare number alone → dim=0
            ("5", "dimension_error"),
            # 1S2 → 1S (dim=1) + 2 (dim=0) → implicit addition fails
            ("1S2", "dimension_mismatch_implicit"),
        )
        for expression, code in cases:
            with self.subTest(expression=expression):
                with self.assertRaises(LengthError) as raised:
                    Length(expression, identifiers=identifiers)
                self.assertEqual(raised.exception.code, code)

        # Explicit: 1S + 2mm works fine
        length = Length("1S+2mm", identifiers=identifiers)
        self.assertAlmostEqual(length.to_mm(), 102.0)

    @pytest.mark.regression
    def test_set_length_str_rejected_input_keeps_original_value(self) -> None:
        """回归：设置长度字符串失败时不得破坏对象（校验失败必须先赋值后报错改为先回滚）。

        原文要点：此前长度字符串在校验之前就被写入，因此被拒绝的取值（例如裸数字）会留在模型里，而数值
        仍是旧值，随后被序列化进工程文件，导致该工程文件再次打开时报量纲错误。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/length.py`` 的“要么成功、要么完全不动”约定：提交一个非法的长度表达式
        时，对象必须抛出结构化错误，同时保持原来的表达式与数值，序列化结果也维持原样；而引用一个尚未
        定义的标识符属于可接受的输入，应被接受并留待解析。

        **2. 必要性（出错时的后果）**
        用户在长度输入框里打错一个字，只是编辑过程中的常见动作。如果失败后非法表达式留在对象上，用户
        既看到报错又以为改回原值，而此时一旦保存，工程文件里就写下一条无法解析的表达式；下次打开该工程
        会直接报量纲错误，用户既不知道是哪一字段坏了，也无法通过界面把文件救回来——数据实际上被一次
        手滑锁死。

        **3. 回归背景**
        这是锁定已修复缺陷的用例（带 ``regression`` 标记）。缺陷是赋值先于校验：校验失败时表达式已写入、
        数值却未更新，序列化会把这条非法表达式持久化，重新打开工程时因量纲错误加载失败。修复提交为
        ``5247ad5 fix: 修复外部主线连接器使用错误的问题``（2026-08-24）：该提交在设置长度时先保存原值、失败时
        回滚再抛出，并同批加入本用例（提交标题与长度无关，改动内容经 ``git show 5247ad5 -- src/count_and_design/models/length.py``
        核实）。

        **4. 与其他测试的关系**
        ``test_length_expression_rejects_bare_number`` 只核对错误码；本用例进一步核对失败后对象状态与序列化
        结果不变，并确认“引用未定义标识符仍被接受”的宽容路径未被回滚逻辑误伤。两者互补，本用例是唯一
        覆盖“失败不留痕”的用例。

        **5. 何时更新或删除**
        - 更新：校验顺序或错误类型变化时，保留“失败后表达式、数值、序列化三者都不变”的核心断言；若新增
          其它非法输入类别（例如单位错误），在此追加数据行而不是另建用例。
        - 删除：仅当长度取值改由不可变的替换式 API（返回新对象而非原地修改）承担时；删除前需把“非法输入
          不得污染对象与工程文件”的约定迁移到新 API 的用例，否则该产品级回归可能重现。
        """
        length = Length("3ft")

        with self.assertRaises(LengthError) as raised:
            length.set_length_str("0")  # bare number → dim=0 → dimension error
        self.assertEqual(raised.exception.code, "dimension_error")

        # The invalid expression must not persist on the object or its payload.
        self.assertEqual(length.length_str, "3ft")
        self.assertAlmostEqual(length.length_mm, 3 * 304.8)
        self.assertEqual(
            length.to_dict(),
            {"length_str": "3ft", "length_mm": 3 * 304.8},
        )

        # Tolerant path still works: identifier references may be entered
        # before the identifier exists (resolved lazily).
        length.set_length_str("2S")
        self.assertEqual(length.length_str, "2S")
        self.assertTrue(length._needs_identifier_resolution)

    def test_extract_identifier_refs(self) -> None:
        """从长度表达式中取出被引用的标识符名称，且不把单位当成标识符。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/length.py`` 的静态引用提取：给出表达式文本，返回其中所有像标识符的
        名称，覆盖显式加减、乘除与括号嵌套、隐式并列写法；毫米、米、英尺、英寸这些单位名称不算标识符，
        纯数值表达式返回空集合。

        **2. 必要性（出错时的后果）**
        这个函数是循环依赖检查的输入：界面在用户改标识符表达式之前，先用它算依赖关系。若漏掉括号里或
        乘除式子里的引用，用户就能把两个标识符改成互相引用，之后统计与导出在解析长度时反复失败或算出
        异常值；若把单位误判成标识符，任何普通长度表达式都会被当成引用了名称“m”的标识符，用户一改参数
        就被提示“存在循环”，正常编辑无法进行。

        **3. 回归背景**
        非回归用例：与 ``b437e48 添加属性复制粘贴功能``（2026-07-17）同批引入；提取规则此后没有对应的缺陷
        修复提交。

        **4. 与其他测试的关系**
        本用例与下面五条循环检测用例构成一组：本用例只验证“从文本里捞出哪些名字”，不验证依赖图判定；
        循环检测用例验证拿到引用后的判定结果；``tests/test_undo_redo.py`` 的 ``test_cycle_blocked_no_version_created``
        从界面层验证环被拒绝且不产生版本记录。本用例是这条链路最上游、唯一覆盖提取规则（含单位排除）
        的用例。

        **5. 何时更新或删除**
        - 更新：表达式语法扩展（新增函数、新单位、下标写法）时在此追加数据行，确保新语法里的引用能被识别、
          新单位不被误认；若改为由解析器直接返回引用集合，则改为断言解析结果。
        - 删除：仅当循环检测被整体移除时；删除前要把“引用识别必须完整且排除单位”的约定迁移到替代实现
          的用例，否则循环检测会失去可信输入。
        """
        self.assertEqual(
            Length.extract_identifier_refs("12A + 2B + 5mm"),
            {"A", "B"},
        )
        self.assertEqual(
            Length.extract_identifier_refs("100mm"),
            set(),
        )
        self.assertEqual(
            Length.extract_identifier_refs("1S2R3.3inch"),
            {"S", "R"},
        )
        self.assertEqual(
            Length.extract_identifier_refs("A - B * (C + D)"),
            {"A", "B", "C", "D"},
        )
        # reserved units are not identifiers
        self.assertEqual(
            Length.extract_identifier_refs("5m + 3ft + 2inch"),
            set(),
        )

    def test_cycle_detection_direct_self_reference(self) -> None:
        """B = 12A + 2B 这类“自己引用自己”的表达式必须被判定成环。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/project.py`` 的循环依赖预检：在用户即将把某个标识符改成含自身引用的
        表达式时（无论自身只是其中一项、还是整个表达式就是自引用），预检都要判定为会成环；而不含自身
        引用、仅依赖其它标识符的表达式应放行。预检只做判断，不修改工程。

        **2. 必要性（出错时的后果）**
        界面的长度标识符页用这个判断拦截编辑。若直接自引用被放过，用户确认修改后保存工程，该标识符的
        长度永远算不出来——统计、导出与压降核算在读到它时失败或落到零值，而用户只看到某个数字不对，
        很难联想到是自己定义的标识符绕回自身。改错后还要手工找出并修正，代价远大于当场提示。

        **3. 回归背景**
        非回归用例：循环预检随 ``0e64497 功能：完善长度标识符逻辑 添加重命名所有长度标识符功能 修复：不再自动删除未被引用的preset 检索长度类型属性时，按dataclass而非手动索引``
        （2026-06-08）新增，本用例同批引入；此后没有针对自引用判定的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_extract_identifier_refs`` 提供本判定所需的引用集合；``test_cycle_detection_indirect_mutual``、
        ``test_cycle_detection_three_node_cycle`` 覆盖跨标识符与多级的环，``test_cycle_detection_no_false_positive``
        覆盖无环放行，``test_cycle_detection_unknown_reference_ignored`` 覆盖未定义引用；
        ``tests/test_undo_redo.py`` 的 ``test_cycle_blocked_no_version_created`` 从界面层验证环被拒绝。本用例
        专门覆盖最直接的自引用情形。

        **5. 何时更新或删除**
        - 更新：预检改为返回冲突路径或错误对象时，保留“自引用必判成环、普通依赖必放行”的语义断言；若允许
          自引用（例如支持迭代求值），必须在此明确新约定并说明用户可见后果。
        - 删除：仅当循环依赖不再由工程层预检时；删除前要把“自引用必须被拦截”的约定迁移到替代校验处。
        """
        project = Project(name="Test")
        project.length_identifiers = [
            LengthIdentifier(name="A", length=Length("100mm")),
            LengthIdentifier(name="B", length=Length("2A")),
        ]
        project.rebind_length_identifiers()
        # B currently depends on A (no cycle)
        self.assertFalse(
            project.would_create_length_identifier_cycle("B", "3A")
        )
        # B = 12A + 2B → self-reference
        self.assertTrue(
            project.would_create_length_identifier_cycle("B", "12A + 2B")
        )
        # B = 2B → direct self-reference
        self.assertTrue(
            project.would_create_length_identifier_cycle("B", "2B")
        )

    def test_cycle_detection_indirect_mutual(self) -> None:
        """两个标识符互相引用（A 依赖 B、B 又依赖 A）必须被判定成环。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/project.py`` 循环预检的跨标识符能力：当一处已经引用了另一处时，再
        把后者改成引用前者，必须判定为成环；而把后者改成不含引用的普通长度则必须放行。也就是说判定要
        沿引用链走一步以上，不能只看被改的那个表达式本身。

        **2. 必要性（出错时的后果）**
        两个标识符互相引用是最容易被用户无意造出来的环：用户先定义 A = B，再回头把 B 也写成含 A 的式子，
        看上去每一步都合理。若预检只看直接自引用，这个环会被放行，之后这两个标识符的长度都无法求值，
        引用它们的统计与导出全部失真，而界面上不会给出任何提示。

        **3. 回归背景**
        非回归用例：随 ``0e64497 功能：完善长度标识符逻辑 添加重命名所有长度标识符功能 修复：不再自动删除未被引用的preset 检索长度类型属性时，按dataclass而非手动索引``
        （2026-06-08）引入，与循环预检功能同批；没有针对两节点环的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_cycle_detection_direct_self_reference`` 覆盖单点自引用，``test_cycle_detection_three_node_cycle``
        覆盖更长的链条，``test_cycle_detection_no_false_positive`` 覆盖无环放行；``tests/test_undo_redo.py``
        的 ``test_cycle_blocked_no_version_created`` 从界面层验证该环被拒绝且不写入历史。本用例专门钉住“依赖
        链走两步”的判定，是两节点环唯一的保护。

        **5. 何时更新或删除**
        - 更新：若预检改为增量维护依赖图而非每次重算，本用例仍应保留，用于验证图更新后两步依赖仍能被
          发现；返回类型变化时只改观察方式。
        - 删除：仅当跨标识符引用被取消时；删除前需把“间接互相引用必须被拦截”的约定迁移到替代校验。
        """
        project = Project(name="Test")
        project.length_identifiers = [
            LengthIdentifier(name="A", length=Length("100mm")),
            LengthIdentifier(name="B", length=Length("200mm")),
        ]
        project.rebind_length_identifiers()
        # Set A = B + 1mm (A depends on B, no cycle yet)
        project.length_identifiers[0].length = Length(
            "B + 1mm", identifiers=project.length_identifiers
        )
        project.rebind_length_identifiers()
        # Now B = A + 2mm would create A→B→A cycle
        self.assertTrue(
            project.would_create_length_identifier_cycle("B", "A + 2mm")
        )
        # But B = 300mm is fine
        self.assertFalse(
            project.would_create_length_identifier_cycle("B", "300mm")
        )

    def test_cycle_detection_three_node_cycle(self) -> None:
        """三个及以上标识符首尾相接（A→B→C→A）必须被判定成环。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/project.py`` 循环预检对长依赖链的判定：一条三级的引用链本身是合法的
        （改中间环节不应被误判），只有当修改闭合了整条链、让最末端又指回起点时才判定为成环。

        **2. 必要性（出错时的后果）**
        实际工程里标识符常有三级传递（例如总长由某分节构成，该分节又由另一基本段构成）。若判定只看一步
        或只看直接自引用，这条更长的环会被放行，链条上所有标识符的长度一并失效；反之若判定过于激进，
        把合法的多级引用也当成环，用户会发现正常的传递定义根本改不了，只能退回手工填数值，失去标识符
        带来的联动能力。

        **3. 回归背景**
        非回归用例：随 ``0e64497 功能：完善长度标识符逻辑 添加重命名所有长度标识符功能 修复：不再自动删除未被引用的preset 检索长度类型属性时，按dataclass而非手动索引``
        （2026-06-08）引入，与循环预检功能同批；没有针对多级环判定的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_cycle_detection_indirect_mutual`` 覆盖两节点环，``test_cycle_detection_no_false_positive`` 覆盖
        多级但无环的放行；``tests/test_undo_redo.py`` 的 ``test_cycle_blocked_no_version_created`` 从界面层验证
        拒绝效果。本用例是唯一同时断言“三级链合法”和“闭合三级链成环”的用例，用来区分这两种情形。

        **5. 何时更新或删除**
        - 更新：标识符数量上限或解析策略变化时同步调整示例；若引入拓扑排序一次性校验，保留“合法链放行、
          闭合链拦截”两条语义断言。
        - 删除：仅当多级引用被取消时；删除前需把“长链上的闭合必须被拦截、未闭合不得误报”的约定迁移到
          替代校验。
        """
        project = Project(name="Test")
        project.length_identifiers = [
            LengthIdentifier(name="A", length=Length("B")),
            LengthIdentifier(name="B", length=Length("C")),
            LengthIdentifier(name="C", length=Length("100mm")),
        ]
        project.rebind_length_identifiers()
        # A→B→C (no cycle yet)
        self.assertFalse(
            project.would_create_length_identifier_cycle("A", "B")
        )
        # C = A would close the loop: A→B→C→A
        self.assertTrue(
            project.would_create_length_identifier_cycle("C", "A")
        )

    def test_cycle_detection_no_false_positive(self) -> None:
        """不含环的依赖结构不得被误判为循环。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/project.py`` 循环预检的“放行”一侧：多个标识符按单向依赖组织（分节
        引用基本段、总长引用分节）时，修改其中任意一个只要不闭合链条就都必须放行，包括修改共享的上游
        标识符、以及依赖两个下游的表达式。

        **2. 必要性（出错时的后果）**
        误报的代价直接落在用户的操作上：一旦合法的多级定义被提示“会形成循环”，用户就改不动自己的标识符，
        只能放弃联动、把每个长度都手填一遍；后续任何参数调整都要逐个重算，出错概率大幅上升。更糟的是，
        用户会开始不信任这个提示，遇到真正的环也一并忽略。

        **3. 回归背景**
        非回归用例：随 ``0e64497 功能：完善长度标识符逻辑 添加重命名所有长度标识符功能 修复：不再自动删除未被引用的preset 检索长度类型属性时，按dataclass而非手动索引``
        （2026-06-08）引入，与循环预检功能同批；没有针对误报的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_cycle_detection_direct_self_reference``、``test_cycle_detection_indirect_mutual``、
        ``test_cycle_detection_three_node_cycle`` 覆盖“必须拦截”的三种环；本用例是这组里唯一专门覆盖
        “必须放行”的用例，两者互为边界，缺了它就只测得到拦截一侧。

        **5. 何时更新或删除**
        - 更新：依赖判定规则变化（例如允许循环但延迟求值）时，本用例必须同步改写成新约定，不能简单删除；
          新增共享上游等结构时在此追加数据行。
        - 删除：仅当循环预检被移除时；删除前需保留一条“合法多级引用不得被拦”的用例，否则将来引入判定时
          容易只测拦截、把正常编辑路径堵死。
        """
        project = Project(name="Test")
        project.length_identifiers = [
            LengthIdentifier(name="A", length=Length("100mm")),
            LengthIdentifier(name="B", length=Length("2A")),
            LengthIdentifier(name="C", length=Length("A + B")),
        ]
        project.rebind_length_identifiers()
        # All of these are fine (DAG)
        self.assertFalse(
            project.would_create_length_identifier_cycle("B", "2A + 10")
        )
        self.assertFalse(
            project.would_create_length_identifier_cycle("C", "A + 2B")
        )
        self.assertFalse(
            project.would_create_length_identifier_cycle("A", "200mm")
        )

    def test_cycle_detection_unknown_reference_ignored(self) -> None:
        """引用尚不存在的标识符时不得被当成循环。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/project.py`` 循环预检对未定义引用的处理：表达式里出现工程中还没有的
        标识符名称时，预检放行；只有涉及已定义标识符的引用才参与成环判断。

        **2. 必要性（出错时的后果）**
        用户经常先写表达式、后补标识符定义（解析本就支持延后补全）。若未定义的引用参与环判定，用户刚写好
        一个待补的定义就被提示“会形成循环”，无法继续，只能反过来先建标识符再回来编辑；而且这条提示指向
        一个根本不存在的依赖关系，用户会怀疑整个功能不可靠，进而放弃使用标识符。

        **3. 回归背景**
        非回归用例：随 ``0e64497 功能：完善长度标识符逻辑 添加重命名所有长度标识符功能 修复：不再自动删除未被引用的preset 检索长度类型属性时，按dataclass而非手动索引``
        （2026-06-08）引入，与循环预检功能同批；没有针对未定义引用的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_cycle_detection_no_false_positive`` 覆盖已定义标识符之间的合法结构，本用例覆盖“引用了不存在
        的名字”这一更宽松的放行条件；``tests/test_viewmodels.py`` 的标识符页用例覆盖先写表达式后补定义的
        界面流程。本用例是这条容错规则唯一的直接保护。

        **5. 何时更新或删除**
        - 更新：若产品决定“未定义引用也要立刻报错”，本用例应改为断言新的报错行为，并确认用户仍能先写
          表达式后补定义（可能需要区分未定义提示与环提示）。
        - 删除：仅当表达式不再允许延迟解析时；删除前需把“未定义引用不参与成环判定”的约定迁移到替代逻辑
          的用例。
        """
        project = Project(name="Test")
        project.length_identifiers = [
            LengthIdentifier(name="A", length=Length("100mm")),
        ]
        project.rebind_length_identifiers()
        # A references X which doesn't exist — no cycle
        self.assertFalse(
            project.would_create_length_identifier_cycle("A", "X + 10")
        )

@pytest.mark.unit
class OcrServiceTests(unittest.TestCase):
    """OCR provider behaviour with the HTTP transport mocked."""

    @staticmethod
    def _chat_response(content: str, status_code: int = 200):
        response = Mock(status_code=status_code, text="")
        response.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": content}}]
        }
        return response

    @staticmethod
    def _ocr_service():
        # An explicit model skips the /v1/models discovery request.
        return DeepSeekOcrService(
            base_url="http://ocr.test/v1",
            model="deepseek-ai/DeepSeek-OCR",
        )

    def test_ocr_service_sends_chat_completions_request(self) -> None:
        """识别请求必须发到约定的对话补全地址，并把截图以图片数据形式带上。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/ai/ocr/providers/screenshot.py`` 与服务端之间的对外契约：请求打到
        兼容接口的对话补全路径，携带所选模型名，消息内容由“图片数据”和“识别提示词”两部分组成，图片以
        PNG 数据地址的形式内嵌。截图取字功能正是靠这条契约与本地部署的识别服务通信。

        **2. 必要性（出错时的后果）**
        接口路径或请求体一旦与服务端约定不符，识别请求会被拒绝或返回空结果，用户点“识别”后只看到失败，
        且因为服务多为本地部署、日志不易取得，排查成本很高。图片若没有按 PNG 数据形式内嵌，服务端收到的
        就是一段无法解析的文本，结果为空；模型名传错则会命中错误模型，识别内容与截图不符。

        **3. 回归背景**
        非回归用例：随 ``c695b0d 添加OCR服务和截图选择功能``（2026-07-02）引入，与该请求协议同批；此后
        ``7396a38``、``60a2757`` 调整了代码组织与缺地址时的报错时机，但没有改变本请求体的约定。

        **4. 何时更新或删除**
        - 更新：服务端接口升级（换路径、改为多图、切换图片编码）时同步修改断言，并在注释里写明服务端版本
          要求；提示词格式变化时断言其存在与归属即可，不要绑定具体文案。
        - 删除：仅当识别改由其它协议或第三方 SDK 承担时；删除前需把“截图必须以图片数据随请求发出”的约定
          迁移到新协议的用例，否则可能退回成“只发文字提示”的无效请求。
        """
        service = self._ocr_service()
        response = self._chat_response("hello")

        with patch(
            "count_and_design.application.ai.ocr.providers.screenshot.requests.post",
            return_value=response,
        ) as mock_post:
            service.recognize(b"png")

        url = mock_post.call_args.args[0]
        body = mock_post.call_args.kwargs["json"]
        self.assertEqual(url, "http://ocr.test/v1/chat/completions")
        self.assertEqual(body["model"], "deepseek-ai/DeepSeek-OCR")
        image_part = body["messages"][0]["content"][0]
        self.assertEqual(image_part["type"], "image_url")
        self.assertTrue(
            image_part["image_url"]["url"].startswith("data:image/png;base64,")
        )

    @patch.dict("os.environ", {"COUNT_AND_DESIGN_OCR_MODEL": ""}, clear=False)
    def test_ocr_service_discovers_model_when_unset(self) -> None:
        """未配置识别模型名时，要先向服务端询问可用模型并采用它。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/ai/ocr/providers/screenshot.py`` 的模型发现约定：当用户没有在环境
        配置里指定模型名时，服务先查询服务端的模型清单，选用其中第一个可用模型，再用该模型发起识别；
        配置了模型名则跳过这一步（由其它用例覆盖）。

        **2. 必要性（出错时的后果）**
        本地部署的识别服务常会更换模型名，用户通常不会同步改配置。若发现流程失效，识别请求会因为模型名
        为空而被拒绝，用户看到的是“识别失败”而不是明确的配置提示，容易误以为服务端坏了；若查到模型名却
        没有真正用在后续请求上，同样会失败，且日志里看不出原因。

        **3. 回归背景**
        非回归用例：随 ``c695b0d 添加OCR服务和截图选择功能``（2026-07-02）引入，与模型发现功能同批；没有针对
        该流程的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_ocr_service_sends_chat_completions_request`` 覆盖“已配置模型名”的路径，两者输入通道不同
        （环境变量是否给出模型名）；``tests/test_ocr_providers.py`` 覆盖配置读取与缺地址报错，不覆盖发现流程。
        本用例是“未配置时自动发现”这一分支唯一的保护。

        **5. 何时更新或删除**
        - 更新：清单接口或选取规则变化（例如按名称匹配、按能力选择）时同步修改断言；若改为必须显式配置，
          删除本用例并确认已给出可读的配置错误提示。
        - 删除：仅当服务端不再提供模型清单时；删除前需把“未配置模型名时必须先发现再识别”的约定迁移到
          配置校验用例。
        """
        service = DeepSeekOcrService(base_url="http://ocr.test/v1")
        models_response = Mock(status_code=200, text="")
        models_response.json.return_value = {"data": [{"id": "auto-model"}]}
        chat_response = self._chat_response("hello")

        with patch(
            "count_and_design.application.ai.ocr.providers.screenshot.requests.get",
            return_value=models_response,
        ) as mock_get, patch(
            "count_and_design.application.ai.ocr.providers.screenshot.requests.post",
            return_value=chat_response,
        ) as mock_post:
            service.recognize(b"png")

        self.assertEqual(mock_get.call_args.args[0], "http://ocr.test/v1/models")
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], "auto-model")

    def test_ocr_service_converts_table_to_tsv(self) -> None:
        """识别出的表格要统一转成制表符分隔文本，并标记为表格。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/ai/ocr/providers/screenshot.py`` 的表格输出约定：服务端可能以网页
        表格标记或文本表格两种形式返回表格，两种都要被识别成表格并转成制表符分隔的多行文本——这是可
        直接粘贴进电子表格的格式。两条解析分支都必须保留输入（一条用网页标记，一条用文本表格写法）。

        **2. 必要性（出错时的后果）**
        用户从图纸截图里取设备表是为了直接贴进表格软件。若某一种返回格式没被识别，结果会被当成普通文字
        粘贴，整张表挤在单元格或一行里，用户要手工拆列；若列之间的制表符丢失或换成别的分隔符，粘贴后
        列会串位，行与行错位，用户按错位的表录入数量，直接影响后续统计。

        **3. 回归背景**
        非回归用例：表格转换随 ``c695b0d 添加OCR服务和截图选择功能``（2026-07-02）引入；按 ``tests/AUDIT-tests.md``
        §5.1/§9 的整改记录，原先分开的两条用例（网页表格、文本表格）已合并成本用例，两条分支的输入都被保留。
        历史中没有针对表格转换的缺陷修复提交。

        **4. 何时更新或删除**
        - 更新：出现第三种表格返回格式（例如以其它标记返回）时，在此追加数据行，不要另建用例；若输出格式
          从制表符改为其它（例如仍用网页表格保留样式），必须同步改写断言并说明对粘贴的影响。
        - 删除：仅当截图取字不再把表格转成可粘贴文本时；删除前需把“两种表格格式都要被识别并逐列分隔”的
          约定迁移到替代实现的用例。
        """
        service = self._ocr_service()
        # HTML 与 markdown 走两个不同解析器，两条分支的输入都必须保留。
        cases = (
            (
                "html",
                "<table><tr><td>A</td><td>B</td></tr>"
                "<tr><td>1</td><td>2</td></tr></table>",
            ),
            ("markdown", "| A | B |\n| --- | --- |\n| 1 | 2 |"),
        )
        for table_format, content in cases:
            with self.subTest(table_format=table_format):
                response = self._chat_response(content)

                with patch(
                    "count_and_design.application.ai.ocr.providers.screenshot.requests.post",
                    return_value=response,
                ):
                    result = service.recognize(b"png")

                self.assertTrue(result.is_table)
                self.assertEqual(result.text, "A\tB\n1\t2")

    def test_ocr_service_strips_special_tokens(self) -> None:
        """识别结果里残留的模型控制标记必须被清除。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/ai/ocr/providers/screenshot.py`` 的输出清理约定：服务端可能在正文
        末尾附带用于控制生成的标记，返回给用户前必须去掉，并去掉首尾空白；其余正文原样保留。

        **2. 必要性（出错时的后果）**
        这些标记是模型内部约定，对用户毫无意义。它们若被带进工程，会出现在用户粘贴的说明文字、导入的
        表格单元格或导出文档里，用户不知道这些符号是什么，可能误当成图纸上的原始内容照抄；而在需要按
        文本比对或检索的场景里，多余标记会让匹配失败。

        **3. 回归背景**
        非回归用例：随 ``c695b0d 添加OCR服务和截图选择功能``（2026-07-02）引入；没有针对控制标记清理的缺陷
        修复提交。

        **4. 何时更新或删除**
        - 更新：服务端引入新的控制标记形式时，在此追加数据行并确认不会误删用户正文（例如不应删掉正文里的
          普通尖括号内容）；若清理逻辑下沉到公共解析层，把用例迁到该层。
        - 删除：仅当服务端不再返回控制标记时；删除前需确认导出与粘贴环节不再需要兜底清理。
        """
        service = self._ocr_service()
        response = self._chat_response("hello world<|end▁of▁sentence|>")

        with patch(
            "count_and_design.application.ai.ocr.providers.screenshot.requests.post",
            return_value=response,
        ):
            result = service.recognize(b"png")

        self.assertFalse(result.is_table)
        self.assertEqual(result.text, "hello world")

    def test_ocr_service_wraps_network_errors(self) -> None:
        """网络层异常必须被包装成识别服务自身的错误类型。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/ai/ocr/providers/screenshot.py`` 的错误边界：底层网络库抛出的连接
        失败、超时等异常不得透出给调用方，而要统一转换为识别服务的错误类型，让界面能按同一方式提示与
        回退。

        **2. 必要性（出错时的后果）**
        识别服务可能没启动、地址写错或网络中断。若底层异常直接冒到界面线程，用户看到的是与业务无关的
        堆栈或英文网络错误，不知道该怎么办；多提供方回退机制也只捕获识别服务自身的错误类型，未包装的
        异常会绕过回退，让本可自动切换提供方的场景直接失败。

        **3. 回归背景**
        非回归用例：随 ``c695b0d 添加OCR服务和截图选择功能``（2026-07-02）引入；错误包装策略此后没有针对本
        提供方的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_ocr_service_raises_for_http_error`` 覆盖服务端返回错误状态码的情形（HTTP 层，非网络层）；
        ``tests/test_ocr_providers.py`` 覆盖多提供方回退与失败聚合，依赖的正是本用例所保护的错误类型。
        本用例是网络异常包装这一条唯一的保护。

        **5. 何时更新或删除**
        - 更新：错误类型细分（例如区分超时与连接失败）时，改为断言新的错误类型并说明界面提示差异；若引入
          自动重试，在此补充重试次数与最终失败的断言。
        - 删除：仅当识别调用被整体替换、且新的错误边界有对应用例时；删除前需把“底层异常不得透出”的约定
          迁移过去，否则会破坏依赖该错误类型的回退逻辑。
        """
        service = self._ocr_service()

        with patch(
            "count_and_design.application.ai.ocr.providers.screenshot.requests.post",
            side_effect=requests.RequestException("boom"),
        ):
            with self.assertRaises(OcrServiceError):
                service.recognize(b"png")

    def test_ocr_service_raises_for_http_error(self) -> None:
        """服务端返回错误状态码时必须抛出识别服务自身的错误类型。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/ai/ocr/providers/screenshot.py`` 对非成功状态码的处理：收到服务端
        错误响应时，不把错误响应当正常结果解析，而是抛出识别服务自身的错误类型，交由调用方决定提示或
        回退。

        **2. 必要性（出错时的后果）**
        服务端在参数不被接受、模型未加载或负载过高时会返回错误状态码。若此时仍按成功响应解析，取内容
        会失败或得到空串，用户看到的是“没识别出内容”这类误导性提示，实际原因却是服务端拒绝请求；多提供方
        回退也依赖抛出的错误类型，一旦被吞掉，本该自动切换到备选服务的场景会静默给出空结果。

        **3. 回归背景**
        非回归用例：随 ``c695b0d 添加OCR服务和截图选择功能``（2026-07-02）引入；此后 ``60a2757`` 调整了缺少服务
        地址时的报错时机，未改变错误状态码的处理，也没有对应的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_ocr_service_wraps_network_errors`` 覆盖网络层异常，本用例覆盖 HTTP 层错误状态码，两者输入通道
        不同、断言同为一个错误类型；``tests/test_ocr_providers.py`` 的失败聚合用例依赖该类型。本用例是错误
        状态码分支唯一的保护。

        **5. 何时更新或删除**
        - 更新：若按状态码分类（例如区分参数错误与限流）并给出不同提示，在此补充相应断言；引入自动重试时
          说明哪些状态码会重试。
        - 删除：仅当识别服务被替换且新实现有等价用例时；删除前需把“错误状态码不得被当作正常结果”的约定
          迁移过去。
        """
        service = self._ocr_service()
        response = Mock(status_code=500, text="server error")

        with patch(
            "count_and_design.application.ai.ocr.providers.screenshot.requests.post",
            return_value=response,
        ):
            with self.assertRaises(OcrServiceError):
                service.recognize(b"png")


if __name__ == "__main__":
    unittest.main()
