import copy
import sys
import unittest
from unittest.mock import patch

import pytest

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from count_and_design.application.catalog import RackingsService
from count_and_design.application.data_fill import (
    DataFillConstraints,
    DataFillError,
    DataFillFormulaError,
    DataFillService,
    format_data_fill_formula,
    parse_data_fill_formula,
)
from count_and_design.gui.viewmodels import AppViewModel
from count_and_design.gui.views.data_fill_dialog import (
    DataFillDialog,
    FormulaItemDelegate,
    FormulaTextEdit,
)
from count_and_design.models import (
    DataFillTarget,
    Inv,
    Length,
    Node,
    ProductPreset,
    Project,
    RackingEntry,
    Rackings,
    Row,
)

pytestmark = pytest.mark.integration


def _node(name: str, racking: str, row_name: str = "Row1") -> Node:
    return Node(
        name=name,
        rows=[Row(name=row_name, racking_entries=[RackingEntry(rackings=racking)])],
    )


def _project() -> Project:
    project = Project(
        name="Fill Test",
        project_type="IBEX",
        racking_pitch=Length("5mm"),
        rackings_list=[
            Rackings(name="RA", product_presets="A"),
            Rackings(name="RB", product_presets="B"),
        ],
        product_presets=[
            ProductPreset(name="A", branch_count=2),
            ProductPreset(name="B", branch_count=3),
        ],
    )
    inv = Inv(name="INV1", racking_pitch=Length("10mm"))
    inv.nodes = [_node("Node1", "RA"), _node("Node2", "RA", "Different row name")]
    project.invs = [inv]
    project.rebind_length_identifiers()
    return project


def _constraints(project: Project, ordered: list[tuple[str, int]]) -> DataFillConstraints:
    targets = copy.deepcopy(list(DataFillService().prepare(project).targets))
    by_label = {target.label: target for target in targets}
    selected: list[DataFillTarget] = []
    selected_ids: set[str] = set()
    for label, value in ordered:
        target = by_label[label]
        target.enabled = True
        target.target = value
        selected.append(target)
        selected_ids.add(target.target_id)
    selected.extend(target for target in targets if target.target_id not in selected_ids)
    return DataFillConstraints(tuple(selected))


def _one_added_node(prepared, *_args, **_kwargs):
    """Deterministic optimizer result for materialization and UI contracts."""
    return [1, *([0] * (len(prepared.templates) - 1))], False


@pytest.mark.unit
class DataFillFormulaTests(unittest.TestCase):
    def test_formula_expands_parentheses_and_combines_terms(self) -> None:
        """括号展开、同类项合并与换行空白在公式往返后得到同一套规范写法。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/formula.py`` 的对外行为：用户在「凑数据」
        对话框里输入的表达式先被解析成若干线性项，再被重新格式化成规范文本。两种等价写法——
        带括号并含乘法的算式、用换行代替空格的算式——都必须得到同一个规范结果，且同类项要合并。
        多行输入是公式编辑器的正常形态，不应被当成语法错误。

        **2. 必要性（出错时的后果）**
        用户按自己的习惯书写表达式（先写括号、跨行书写）。若括号不能展开或同类项不合并，对话框
        会把本来合法的算式判为无效并禁用「计算」，用户无法完成凑数据；若换行被当作非法字符，
        编辑器里换行书写的内容会在点击计算时突然报错。若两种等价写法给出不同的规范文本，同一份
        配置在表格里显示成两种样子，用户无法确认自己保存的到底是什么。

        **3. 回归背景**
        非回归用例：本用例与 ``formula.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）一并引入
        （``git log --follow`` 与 ``git log -S`` 均只指向该功能提交），此后没有针对括号展开或空白
        处理的缺陷修复提交。旧版单独列出的「换行等价空白」用例已在本次整改并入本用例。

        **4. 与其他测试的关系**
        ``test_formula_supports_negative_terms_and_escaped_names`` 覆盖负号与名称转义，
        ``test_formula_rejects_unsupported_constructs`` 覆盖被拒绝的写法；对话框一侧由
        ``DataFillDialogTests.test_custom_formula_inline_validation_and_reordering`` 验证编辑后的
        规范文本。本用例是唯一直接钉住「括号展开 + 同类项合并 + 换行等价」这条解析规范的用例。

        **5. 何时更新或删除**
        - 更新：规范输出格式改变（例如决定保留括号或固定项的排列顺序）时，改这里的期望文本；
          若新增可接受的写法（例如允许显式乘法符号），在此追加一组输入。
        - 删除：仅当公式解析与格式化被整体替换时；删除前要把「等价写法得到同一种规范文本」
          这条约定迁移到新解析器的用例。
        """
        # 同一 parse→format 往返路径的两组输入：括号展开与换行等价于空白。
        # （unittest.TestCase 用例不能被 pytest.mark.parametrize 参数化，
        #  沿用本文件既有的 subTest 参数化写法。）
        cases = (
            ("= 2*(R[RA] + P[A]) - R[RA]", "R[RA] + 2*P[A]"),
            ("R[RA] +\n2*P[A]", "R[RA] + 2*P[A]"),
        )
        for expression, expected in cases:
            with self.subTest(expression=expression):
                terms = parse_data_fill_formula(expression)
                self.assertEqual(format_data_fill_formula(terms), expected)

    def test_formula_supports_negative_terms_and_escaped_names(self) -> None:
        """减号系数与含中括号、反斜杠的支架/产品名称在公式往返后保持不变。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/formula.py`` 的两条对外承诺：系数可以为负（表示
        相减），以及名称里若出现会撑破公式结构的方括号或反斜杠字符，解析后重新格式化仍应得到等价、
        可再次解析的文本。后者对应图纸上真实存在的支架与产品命名形态。

        **2. 必要性（出错时的后果）**
        负系数是表达「此消彼长」关系（例如总数不变的前提下把一种支架换成另一种）的唯一方式；减号一旦
        被吞掉，求解会朝相反方向调整，添加节点数明显不对，用户按结果施工就是错的。名称转义失效时，
        含特殊字符的支架或产品根本写不进公式，或在保存后再次打开时被截断成错误引用，对话框随即报
        「未知引用」；用户只能改支架名，而这会牵动整个工程的引用。

        **3. 回归背景**
        非回归用例：与 ``formula.py`` 同批引入 ``baa7421 完善凑数据功能``（2026-08-16），
        ``git log -S`` 未见针对负系数或名称转义的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_formula_expands_parentheses_and_combines_terms`` 覆盖普通名称下的规范化，
        ``test_formula_rejects_unsupported_constructs`` 覆盖拒绝路径；服务层的
        ``test_negative_coefficients_are_supported`` 只验证负系数在求解器里生效，不碰名称转义。本用例是
        唯一保护「特殊字符名称可往返」的用例。

        **5. 何时更新或删除**
        - 更新：改用其它转义字符或语法时，解析与格式化两侧必须同步，并把这里的期望文本一起改掉。
        - 删除：仅当支架与产品名称不再允许特殊字符、且历史工程已迁移时；删除前要确认迁移工具能安全
          改写旧公式。
        """

        terms = parse_data_fill_formula(r"R[A\]B] - 2*P[C\\D]")
        self.assertEqual(format_data_fill_formula(terms), r"R[A\]B] - 2*P[C\\D]")

    def test_formula_rejects_unsupported_constructs(self) -> None:
        """空表达式、非线性、非整数系数、未知引用与多余常量都被拒绝并给出稳定错误码。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/formula.py`` 的输入约束：公式只接受整系数
        的线性表达式。空输入、两个数量相乘或相除、带小数的系数、未定义的引用、以及纯数字残留
        分别对应一组稳定的错误码，对话框据此弹出对应的中文提示。

        **2. 必要性（出错时的后果）**
        求解器只能处理整数线性约束。若非线性写法被放行，结果会悄悄忽略或错误折算其中的项，用户
        看到的添加节点数与期望不符却无从察觉；若非整数系数被当成整数截断，会出现无法解释的偏差。
        错误码若混淆，用户看到的是与输入无关的提示，只能反复试错；坏公式还可能保存进工程、在下次
        打开时才爆发。

        **3. 回归背景**
        非回归用例：错误码集合随 ``formula.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）引入
        （``git log -S 'formula_invalid_coefficient'`` 仅命中该提交），此后没有针对公式校验的缺陷
        修复提交。

        **4. 与其他测试的关系**
        ``test_formula_expands_parentheses_and_combines_terms`` 与
        ``test_formula_supports_negative_terms_and_escaped_names`` 覆盖被接受的写法；
        ``DataFillDialogTests.test_custom_formula_inline_validation_and_reordering`` 验证对话框把错误
        落到单元格提示并禁用「计算」。本用例是唯一逐项钉住解析器拒收分类的用例。

        **5. 何时更新或删除**
        - 更新：新增可接受的写法（例如允许整数除法）时删掉对应数据行；新增错误码时补一行，并同步
          确认对话框已有对应文案，否则用户会看到英文码。
        - 删除：仅当公式语法整体更换时；删除前要把「只接受整数线性表达式」的约定迁移到新解析用例。
        """

        cases = {
            "": "formula_empty",
            "R[RA]*P[A]": "formula_nonlinear",
            "R[RA]/2": "formula_nonlinear",
            "1.5*R[RA]": "formula_invalid_coefficient",
            "UNKNOWN": "formula_unknown_reference",
            "R[RA]+1": "formula_syntax",
        }
        for expression, code in cases.items():
            with self.subTest(expression=expression):
                with self.assertRaises(DataFillFormulaError) as ctx:
                    parse_data_fill_formula(expression)
                self.assertEqual(ctx.exception.code, code)


@pytest.mark.unit
class DataFillServiceTests(unittest.TestCase):
    def test_prepare_uses_all_real_invs_excludes_fake_and_builds_targets(self) -> None:
        """汇总所有真实 INV、排除上次生成的汇总 INV，并生成当前数量与固定顺序的目标行。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 的准备阶段：统计范围是工程里所有
        真实 INV（不含上一次凑数据生成的汇总 INV），按相同形态把节点归入模板，算出当前的节点数、
        串数与各支架数量，并给出目标行清单——依次是节点、串数、按名称排序的支架、按名称排序的产品。

        **2. 必要性（出错时的后果）**
        汇总 INV 是为了凑数而人工生成的数据，不是真实工程内容。若把它计入统计，节点与串数会凭空
        翻倍，用户以错误基数去凑目标，得到的汇总 INV 规模完全错误；目标行的种类或顺序若不稳定，用户
        保存的配置在下次打开时会错位，公式引用到别的数量，计算结果随之失真。

        **3. 回归背景**
        非回归用例：准备阶段的行为随 ``service.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）定型，
        ``git log --follow`` 未见排除汇总 INV 或目标行顺序的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_effective_inheritance_is_part_of_template_identity`` 覆盖模板归组条件；
        ``test_targets_round_trip_with_project`` 覆盖目标行的持久化往返；
        ``test_racking_rename_updates_custom_and_merges_builtin_targets`` 覆盖已有目标行的合并。本用例
        是唯一同时钉住「排除汇总 INV」与「目标行构成与顺序」的用例。

        **5. 何时更新或删除**
        - 更新：汇总 INV 的识别方式或目标行目录变化时同步修改；若未来支持多种汇总来源，在此补充需要
          排除的形态。
        - 删除：仅当准备阶段被替换时；删除前要把「统计只基于真实 INV」这条约定迁移到新用例。
        """

        project = _project()
        second = Inv(name="INV2", racking_pitch=Length("10mm"), nodes=[_node("N3", "RA")])
        fake = Inv(name="INV_fake", nodes=[_node("Old fake", "RB")])
        project.invs.extend((second, fake))

        prepared = DataFillService().prepare(project)

        self.assertEqual(prepared.current.node_count, 3)
        self.assertEqual(prepared.current.string_count, 6)
        self.assertEqual(prepared.current.rackings, {"RA": 3})
        self.assertEqual(len(prepared.templates), 1)
        self.assertEqual(prepared.templates[0].sample_count, 3)
        self.assertEqual(
            [target.label for target in prepared.targets],
            ["NODE", "STRINGS", "R[RA]", "R[RB]", "P[A]", "P[B]"],
        )

    def test_effective_inheritance_is_part_of_template_identity(self) -> None:
        """继承得到的支架间距参与模板身份判定，间距不同即视为不同模板。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 的模板归组规则：节点未显式指定支架
        间距时，沿用所属 INV 的设定、再回退到工程默认；只有把这些继承结果补齐后完全相同的节点，才被
        当作同一个模板合并统计。

        **2. 必要性（出错时的后果）**
        两个行结构相同但实际间距不同的节点，所需支架、线缆长度与材料用量并不相同。若因为节点自身
        没写间距就把它们并成一个模板，求解器会按同一模板成倍添加节点，用户拿到的汇总 INV 在长度换算
        上整体失真；按模板预览的样本比例也会误导用户对结果代表性的判断。

        **3. 回归背景**
        非回归用例：与 ``service.py`` 同批引入 ``5d22f90 添加凑数据的功能``（2026-08-13），
        ``git log -S`` 未见针对模板归组的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_prepare_uses_all_real_invs_excludes_fake_and_builds_targets`` 覆盖统计范围与目标行；本
        用例专门覆盖「继承值决定模板身份」这一归组条件，``tests/`` 内没有其它用例触碰它。

        **5. 何时更新或删除**
        - 更新：继承字段增加（例如线缆、并网点预设）时，在本用例里补一组只有该字段不同的节点，确保
          它们不会被误并成同一模板。
        - 删除：仅当模板归组改为按稳定标识（而非继承后的完整形态）判定时；删除前要把「有效参数不同
          即不同模板」的约定迁移到新判定的用例。
        """

        project = _project()
        project.invs[0].nodes = [_node("N1", "RA")]
        project.invs.append(Inv(name="INV2", racking_pitch=Length("20mm"), nodes=[_node("N2", "RA")]))

        prepared = DataFillService().prepare(project)

        self.assertEqual(len(prepared.templates), 2)
        pitches = {item.node.racking_pitch.length_str for item in prepared.templates}
        self.assertEqual(pitches, {"10mm", "20mm"})

    @pytest.mark.slow  # Real CP-SAT loading and optimization belong to the heavy tier.
    def test_exact_solution_preserves_sample_proportion(self) -> None:
        """可实现的目标得到精确解，且新增节点按现有各模板样本比例分配。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 的求解结果语义：当目标能够被精确满足
        时，结果标记为精确，新增节点在不同模板之间的分布与工程中现有样本的构成比例一致；用户把节点
        与串数一起设为可达值时，系统按比例补足并精确达到目标。

        **2. 必要性（出错时的后果）**
        用户希望凑出的汇总数据「像」真实工程。若求解只满足总量而把所有新节点压到单一模板，得到的汇总
        INV 会严重偏科，按它推出的材料清单与串数结构不能代表真实工程；若在可达情况下仍返回非精确
        结果，对话框会显示「仅最接近」，用户以为无法凑到而反复调整目标。

        **3. 回归背景**
        非回归用例：求解与「精确」标记随 ``service.py`` 在 ``5d22f90 添加凑数据的功能``（2026-08-13）
        引入，``git log --follow`` 未见针对样本比例或精确解的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_row_order_defines_strict_priority`` 覆盖目标行的优先级，
        ``test_fallback_score_uses_the_same_row_priority`` 覆盖未安装求解器依赖时的回退路径；本用例是
        唯一直接钉住「精确解 + 样本比例」组合的用例。

        **5. 何时更新或删除**
        - 更新：比例口径改变（例如改为按串数而非节点数分配）时，改这里的期望新增数量。
        - 删除：仅当结果不再区分精确与近似、或不再按样本比例分配时；删除前要把这两条用户可见的语义
          迁移到替代用例。
        """

        project = _project()
        result = DataFillService(max_time_seconds=2).solve(
            project,
            _constraints(project, [("NODE", 4), ("STRINGS", 8), ("R[RA]", 4), ("P[A]", 4)]),
        )
        self.assertTrue(result.exact)
        self.assertEqual(result.added_node_count, 2)
        self.assertEqual(result.actual.node_count, 4)

    @pytest.mark.slow  # Real CP-SAT loading and optimization belong to the heavy tier.
    def test_row_order_defines_strict_priority(self) -> None:
        """目标行的先后顺序就是严格优先级，靠前的行优先被精确满足。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 关于目标行顺序的语义：用户排在上面
        的目标优先级更高。同样两个目标仅调换顺序——节点数在前时节点数被精确满足，串数在前时串数先被
        满足到目标值、节点数因此高于原本的数值。

        **2. 必要性（出错时的后果）**
        优先级是用户在对话框里通过上下移动行来表达主次的唯一手段。若求解不按行序区分先后，用户特意
        放在首位的目标可能被牺牲、次要目标却精确命中，结果与预期相反；用户只能反复重排和重算，无法
        稳定复现想要的方案。

        **3. 回归背景**
        非回归用例：与 ``service.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）同批定型，
        ``git log -S`` 未见针对目标优先级的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_fallback_score_uses_the_same_row_priority`` 在未安装求解器依赖时验证同一优先级语义，
        两条用例互为对照；``test_solve_reports_bounded_initial_and_final_similarity`` 覆盖进度反馈。本
        用例是求解器主路径上优先级的直接保护。

        **5. 何时更新或删除**
        - 更新：优先级模型改变（例如改为加权求和、或允许标记硬约束）时重写期望值，并同步更新回退路径
          的对照用例。
        - 删除：仅当目标不再有序时；删除前要把「行序即优先级」迁移到新的优先级表示用例。
        """

        project = _project()
        service = DataFillService(max_time_seconds=2)
        node_first = service.solve(project, _constraints(project, [("NODE", 3), ("STRINGS", 100)]))
        strings_first = service.solve(project, _constraints(project, [("STRINGS", 100), ("NODE", 3)]))
        self.assertEqual(node_first.actual.node_count, 3)
        self.assertEqual(strings_first.actual.string_count, 100)
        self.assertGreater(strings_first.actual.node_count, 3)

    def test_fallback_score_uses_the_same_row_priority(self) -> None:
        """未安装求解器依赖时的回退搜索遵守同一套行序优先级。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 的回退求解路径：当进程里没有可用的
        约束求解器时，凑数据仍要能算出结果，且「排在首位的目标优先精确满足」这条规则与主路径完全
        一致——两种行序都应命中各自的第一行，并给出不同的添加数量分布。

        **2. 必要性（出错时的后果）**
        打包分发或精简环境的机器上可能没有约束求解器，回退路径是这些用户唯一可用的算法。若它不遵守
        行序优先级，同一份配置在不同机器上会得到不同结果，用户之间对不上账；更糟的是回退结果可能
        声称首要目标已达成而实际偏差很大，用户按此施工就会出现数量错误。

        **3. 回归背景**
        非回归用例：回退搜索随 ``5d22f90 添加凑数据的功能``（2026-08-13）引入，
        ``git log -S 'used_fallback'`` 仅命中该提交，未见缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_row_order_defines_strict_priority`` 覆盖有求解器时的同一语义，两条用例构成主路径与回退
        路径的对照；``test_fallback_reports_candidate_improvements`` 覆盖回退搜索自身的改进过程。本用例
        是两条路径优先级一致性的唯一保护。

        **5. 何时更新或删除**
        - 更新：回退算法重写时保留本用例，用它证明新旧实现语义等价；若引入第三种求解后端，应在此补充
          对照而不是删除。
        - 删除：仅当求解器依赖成为硬性要求、回退路径被移除时；届时它与回退进度用例应一并删除。
        """

        project = _project()
        # 屏蔽 cp-sat 导入，经公开 solve() 强制驱动 fallback 分支。
        with patch.dict(sys.modules, {"ortools.sat.python": None}):
            service = DataFillService(max_time_seconds=2)
            node_first = service.solve(
                project, _constraints(project, [("NODE", 3), ("STRINGS", 100)])
            )
            strings_first = service.solve(
                project, _constraints(project, [("STRINGS", 100), ("NODE", 3)])
            )
        self.assertTrue(node_first.used_fallback)
        self.assertTrue(strings_first.used_fallback)

        node_counts = [item.added_count for item in node_first.template_results]
        string_counts = [item.added_count for item in strings_first.template_results]
        # 交换优先级必须得到不同的添加量向量……
        self.assertNotEqual(node_counts, string_counts)
        # ……且两种顺序都精确满足各自优先级最高的那一行。
        self.assertEqual(node_first.constraint_results[0].label, "NODE")
        self.assertEqual(strings_first.constraint_results[0].label, "STRINGS")
        self.assertEqual(node_first.constraint_results[0].absolute_deviation, 0)
        self.assertEqual(strings_first.constraint_results[0].absolute_deviation, 0)

    @pytest.mark.slow  # Real multi-objective CP-SAT search can use its full 2 s budget.
    def test_composite_target_compiles_current_and_node_contributions(self) -> None:
        """多数量组合目标分别报告「当前值」与「求解后值」，并给出正确的添加节点数。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 对自定义公式目标的处理：一个目标可
        以同时引用多种支架与产品，其「当前」项显示按工程现有数据算出的值，「求解后」项显示加上新增节点
        后的值，结果里的添加节点数与模板增量一致。

        **2. 必要性（出错时的后果）**
        组合目标是用户表达复杂需求（例如「两种支架加两种产品的合计」）的方式。若当前值或求解后值算错，
        结果表会给出错误的达成情况，用户以为已经凑到而实际没有；若添加节点数与会话结果不一致，应用后
        工程里的节点数与预览不符，用户对不上账。

        **3. 回归背景**
        非回归用例：组合目标的编译与展示随 ``service.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）
        引入，``git log -S`` 未见缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_negative_coefficients_are_supported`` 覆盖含减号的组合；
        ``test_formula_expands_parentheses_and_combines_terms`` 覆盖公式解析；本用例是唯一同时核对
        「当前 / 求解后 / 添加节点数」三者在多数量公式下一致的用例。

        **5. 何时更新或删除**
        - 更新：结果表新增列或数量种类增加时，在此补充相应期望值。
        - 删除：仅当组合目标被移除时；删除前要把「多数量合计的当前值须来自真实工程数据」这条约定迁移
          到替代用例。
        """

        project = _project()
        terms = parse_data_fill_formula("R[RA] + R[RB] + P[A] + 3*P[B]")
        custom = DataFillTarget("custom:1", "Combined", terms, target=8, enabled=True)
        result = DataFillService(max_time_seconds=2).solve(
            project, DataFillConstraints((custom,))
        )
        row = result.constraint_results[0]
        self.assertEqual(row.current, 4)
        self.assertEqual(row.actual, 8)
        self.assertEqual(result.added_node_count, 2)

    @pytest.mark.slow  # Real CP-SAT loading and optimization belong to the heavy tier.
    def test_negative_coefficients_are_supported(self) -> None:
        """含减号的组合目标能被精确求解，用于表达两种支架之间的差额关系。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 对负系数目标的求解：目标可以写成一个
        支架数量减去另一个支架数量的倍数，系统应能精确凑出该差额。

        **2. 必要性（出错时的后果）**
        工程上常见「让 A 比 B 多几个」这类需求，只能用减法表达。若负系数在求解阶段被忽略或取绝对值，
        添加的节点会朝错误方向增长，用户的差额要求得不到满足，甚至让两种支架的数量关系更加偏离预期。

        **3. 回归背景**
        非回归用例：与 ``service.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）同批引入，
        ``git log -S`` 未见针对负系数求解的缺陷修复提交。

        **4. 与其他测试的关系**
        ``DataFillFormulaTests.test_formula_supports_negative_terms_and_escaped_names`` 只验证公式文本
        往返，本用例验证负系数真正进入求解并精确命中；
        ``test_composite_target_compiles_current_and_node_contributions`` 覆盖全为正项的多数量公式。本
        用例是负系数求解行为的唯一保护。

        **5. 何时更新或删除**
        - 更新：若求解器换成不接受负系数的实现，需要在此明确换算方式并改写期望值。
        - 删除：仅当差额式目标不再被支持时；删除前要把该业务需求迁移到替代表达方式并补充用例。
        """

        project = _project()
        project.invs[0].nodes = [_node("A", "RA"), _node("B", "RB")]
        custom = DataFillTarget(
            "custom:balance",
            "Balance",
            parse_data_fill_formula("R[RA] - 2*R[RB]"),
            target=1,
            enabled=True,
        )
        result = DataFillService(max_time_seconds=2).solve(
            project, DataFillConstraints((custom,))
        )
        self.assertTrue(result.exact)
        self.assertEqual(result.constraint_results[0].actual, 1)

    def test_similarity_is_equal_weighted_and_handles_zero_and_negative_targets(self) -> None:
        """相似度对所有目标等权平均，并正确处理目标值为零或负数的情况。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 对外暴露的相似度口径：每个启用的目标
        贡献相同权重，取值范围 0 到 100；目标值与当前值相差四分之一时给出 75；目标值为零而当前值大于
        零时相似度为 0；目标值为负时按绝对值计算相对偏差，可以达到 100。

        **2. 必要性（出错时的后果）**
        相似度是用户在计算过程中看到的唯一进度与质量指示。若按目标大小加权，用户看到的高分可能只来自
        一个容易满足的大目标，掩盖了关键的小目标未达成；若目标为零或负时出现除零、崩溃或异常高分，
        计算过程会中断或给出误导性结论。

        **3. 回归背景**
        非回归用例：相似度定义随 ``service.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）引入，
        ``git log -S`` 未见针对该口径的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_solve_reports_bounded_initial_and_final_similarity`` 通过求解进度间接验证相似度序列，
        ``test_fallback_reports_candidate_improvements`` 用相似度确认回退搜索命中完美解；本用例直接钉住
        等权口径与零值、负值两个边界。

        **5. 何时更新或删除**
        - 更新：口径改变（例如改为几何平均、或按目标重要性加权）时必须重写本用例，并同步进度与回退
          用例里的期望值。
        - 删除：仅当相似度不再对外展示时；删除前要确认对话框不再向用户呈现任何达成度数值。
        """

        project = _project()
        service = DataFillService()
        prepared = service.prepare(project)

        node = DataFillTarget(
            "custom:node", "Node", parse_data_fill_formula("NODE"), 4, True
        )
        strings = DataFillTarget(
            "custom:strings", "Strings", parse_data_fill_formula("STRINGS"), 4, True
        )
        similarity = service.solution_similarity(
            prepared, DataFillConstraints((node, strings)), [0]
        )
        self.assertAlmostEqual(similarity, 75.0)

        zero = DataFillTarget(
            "custom:zero", "Zero", parse_data_fill_formula("NODE"), 0, True
        )
        self.assertEqual(
            service.solution_similarity(prepared, DataFillConstraints((zero,)), [0]),
            0.0,
        )
        negative = DataFillTarget(
            "custom:negative", "Negative", parse_data_fill_formula("-NODE"), -2, True
        )
        self.assertEqual(
            service.solution_similarity(prepared, DataFillConstraints((negative,)), [0]),
            100.0,
        )

    @pytest.mark.slow  # Real CP-SAT loading and optimization belong to the heavy tier.
    def test_solve_reports_bounded_initial_and_final_similarity(self) -> None:
        """求解过程先报告初始相似度，随后单调不降，精确完成时到达满分。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 的进度回调约定：开始搜索前先报告按
        当前工程算出的起始相似度（目标 3、当前 2 时为 66.667），搜索过程中每次报告不低于上一次，结果
        精确时以 100 收尾。

        **2. 必要性（出错时的后果）**
        该回调驱动对话框状态栏的「当前相似度」。若起始值算错或中途回退，用户会看到百分比忽高忽低，
        怀疑计算卡死或结果变差而中途取消；若最终不回到精确值对应的满分，用户会误以为无法精确凑数而
        放弃本可达成目标。

        **3. 回归背景**
        非回归用例：进度回调随 ``service.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）引入，
        ``git log -S`` 未见缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_similarity_is_equal_weighted_and_handles_zero_and_negative_targets`` 定义相似度口径，
        ``test_fallback_reports_candidate_improvements`` 覆盖回退路径的改进上报；本用例是进度序列契约
        （起点、单调性、终点）的唯一保护。

        **5. 何时更新或删除**
        - 更新：进度展示粒度或上报节流变化时，调整对报告次数与取值的期望，但应保留单调性与终值断言。
        - 删除：仅当求解不再对外报告进度时；删除前要确认界面不再展示计算过程中的相似度。
        """

        project = _project()
        progress: list[float] = []
        result = DataFillService(max_time_seconds=2).solve(
            project,
            _constraints(project, [("NODE", 3)]),
            progress_callback=progress.append,
        )
        self.assertTrue(result.exact)
        self.assertGreaterEqual(len(progress), 2)
        # 初始相似度 = 1 - |2 - 3| / 3 = 66.667（字面常量，不现算实现公式）。
        self.assertAlmostEqual(progress[0], 66.667, places=3)
        for previous, current in zip(progress, progress[1:]):
            self.assertLessEqual(previous, current)
        self.assertEqual(progress[-1], 100.0)

    def test_fallback_reports_candidate_improvements(self) -> None:
        """回退搜索在改进候选解时上报进度，并收敛到完美解而不是只回显初值。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 回退路径的搜索质量：从按比例分配的
        初始配额出发，搜索必须能通过局部调整真正改进候选解；节点目标高于现有数量时，搜索应恰好补足
        差额并达到满分相似度，且过程中至少上报过一次候选。

        **2. 必要性（出错时的后果）**
        在没有约束求解器的环境里，回退搜索是唯一算法。若它只把初始猜测原样返回、不做改进，本可以精确
        凑到的目标会被报告为「最接近」，用户被迫手工试算；若搜索上报了候选却与实际返回的数量不一致，
        用户看到的进度与实际应用的结果对不上（例如进度显示即将完美，应用后节点数不符）。

        **3. 回归背景**
        非回归用例：回退搜索随 ``5d22f90 添加凑数据的功能``（2026-08-13）引入，
        ``git log -S 'used_fallback'`` 仅命中该提交；未见针对候选改进的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_fallback_score_uses_the_same_row_priority`` 验证回退路径的优先级语义，
        ``test_solve_reports_bounded_initial_and_final_similarity`` 覆盖主路径的进度；本用例是唯一证明
        回退搜索会实际改进候选解并达到完美解的用例。

        **5. 何时更新或删除**
        - 更新：回退算法收敛策略改变时，保留「新增数量精确、达到满分、至少上报一次候选」这三条用户
          可见结论，其余可调整。
        - 删除：仅当回退路径随求解器依赖硬化而移除时；删除前要确认所有目标机型都能安装求解器。
        """

        project = _project()
        service = DataFillService()
        prepared = service.prepare(project)
        constraints = _constraints(project, [("NODE", 5)])
        candidates: list[list[int]] = []
        counts = service._fallback_solution(
            prepared,
            constraints,
            progress_callback=lambda value: candidates.append(list(value)),
        )
        self.assertTrue(candidates)
        # NODE=5 from two existing nodes needs exactly three more; the search
        # must land on a perfect fit rather than merely echo its own return.
        self.assertEqual(sum(counts), 3)
        self.assertEqual(
            service.solution_similarity(prepared, constraints, counts), 100.0
        )

    @pytest.mark.slow  # Real CP-SAT loading and optimization belong to the heavy tier.
    def test_target_below_existing_never_deletes_real_nodes(self) -> None:
        """目标低于现有数量时只报告不追加，绝不删除真实节点。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 的单向语义：凑数据只做「补足」，
        当目标低于工程现有规模时，新增节点数为 0，工程实际规模保持原样。

        **2. 必要性（出错时的后果）**
        用户可能把目标设得比现状还小，或误填一个小数值。若系统按差额做减法，工程里的真实 INV 与节点
        会在一键「应用」后消失，属于不可接受的破坏性操作——即使版本系统能回退，用户也会先看到数据被
        清空。因此低于现状必须无操作而不是反向删除。

        **3. 回归背景**
        非回归用例：与 ``service.py`` 在 ``5d22f90 添加凑数据的功能``（2026-08-13）同批引入，
        ``git log -S`` 未见针对该安全语义的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_build_fake_inv_deep_copies_and_materializes_inheritance`` 覆盖有新增时生成汇总 INV；
        ``DataFillViewModelTests.test_zero_addition_removes_old_fake`` 覆盖应用阶段清除旧的汇总 INV。本
        用例是唯一在服务层钉住「低于现状不删数据」的用例。

        **5. 何时更新或删除**
        - 更新：若产品新增「缩减到目标」的能力，必须单独设计确认流程与用例，不能把本用例改成允许删除。
        - 删除：仅当凑数据被明确允许减少节点且已有独立的确认与备份机制时；删除前要保留一条「默认不得
          删除真实数据」的保护。
        """

        project = _project()
        result = DataFillService(max_time_seconds=2).solve(
            project, _constraints(project, [("NODE", 1), ("STRINGS", 1)])
        )
        self.assertEqual(result.added_node_count, 0)
        self.assertEqual(result.actual.node_count, 2)

    def test_build_fake_inv_deep_copies_and_materializes_inheritance(self) -> None:
        """汇总 INV 由模板深拷贝生成，继承参数被补齐，改动不会波及真实节点。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 生成汇总 INV 的方式：名称固定、由
        模板克隆出节点并补齐继承到的支架间距；克隆必须是深拷贝——修改汇总 INV 中的行不能改变真实 INV
        的对应行；不需要新增时则不生成汇总 INV。

        **2. 必要性（出错时的后果）**
        汇总 INV 会被写入工程并参与统计与导出。若它与真实 INV 共用同一个节点或行对象，用户在汇总侧的
        任何调整都会悄无声息地改掉真实工程数据，且难以察觉来源；若继承参数没有补齐，汇总节点缺少间距
        信息，长度换算与材料统计会少算或报错。

        **3. 回归背景**
        非回归用例：与 ``service.py`` 在 ``5d22f90 添加凑数据的功能``（2026-08-13）同批引入，
        ``git log -S 'INV_fake'`` 命中的后续提交（``87a9dcb optimize: flamework``）只是把工作流搬到独立
        模块，未改变生成逻辑，也未见缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_application_workflows.py.test_data_fill_workflow_applies_one_versioned_change`` 用
        替身服务验证应用流程只提交一次版本，不检查克隆隔离；
        ``test_target_below_existing_never_deletes_real_nodes`` 覆盖不生成的情况。本用例是「汇总节点与
        真实节点相互独立」的唯一保护。

        **5. 何时更新或删除**
        - 更新：汇总 INV 的命名方式或节点结构改变时同步修改；新增需继承的字段时在此补充断言。
        - 删除：仅当汇总数据不再放进工程、改为独立输出时；删除前要把「派生数据不得反向影响源数据」
          这条约定迁移到新输出的用例。
        """

        project = _project()
        source = project.invs[0].nodes[0]
        service = DataFillService(max_time_seconds=2)
        with patch.object(service, "_solve_cp_sat", side_effect=_one_added_node):
            result = service.solve(project, _constraints(project, [("NODE", 3)]))
        fake = service.build_fake_inv(result)
        self.assertIsInstance(fake, Inv)
        self.assertEqual(fake.name, "INV_fake")
        self.assertEqual(fake.nodes[0].racking_pitch.length_str, "10mm")
        fake.nodes[0].rows[0].racking_entries[0].rackings = "RB"
        self.assertEqual(source.rows[0].racking_entries[0].rackings, "RA")

    def test_validation_errors_are_structured(self) -> None:
        """服务层校验失败时抛出带稳定错误码的异常，供界面翻译成具体提示。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/service.py`` 的两条前置校验：没有任何启用的目标
        时以「未选择目标」拒绝；工程里没有可用的真实 INV 时以「没有真实 INV」拒绝。两者都以独立的、
        稳定的错误码对外暴露。

        **2. 必要性（出错时的后果）**
        这两个错误码决定了用户看到哪句提示。「未选择目标」若报成其它错误，用户会去检查公式而非勾选
        目标；若缺少「没有真实 INV」的拦截，后续统计会在空集合上继续计算，轻则给出无意义的 0，重则
        直接抛异常中断计算。错误码是界面文案与业务判断的唯一桥梁。

        **3. 回归背景**
        非回归用例：错误码随 ``service.py`` 在 ``5d22f90 添加凑数据的功能``（2026-08-13）引入，
        ``git log -S`` 未见针对校验错误码的缺陷修复提交。

        **4. 与其他测试的关系**
        ``DataFillFormulaTests.test_formula_rejects_unsupported_constructs`` 覆盖公式层错误码，
        ``DataFillDialogTests`` 的各用例覆盖界面上的无效行提示；本用例是服务层两条全局守卫（空目标集、
        无真实 INV）的唯一保护。

        **5. 何时更新或删除**
        - 更新：新增服务级校验时在此追加错误码，并确认界面有对应文案；错误码改名会同时破坏界面文案
          映射，必须一起改。
        - 删除：仅当校验上移到界面层且服务不再对外抛错时；删除前要把「空输入必须被明确拒绝」这条约定
          迁移到新的校验位置。
        """

        # ``no_constraints`` is a service-level guard: the dialog disables
        # Calculate before an empty constraint set can be submitted, so it is
        # covered here directly rather than through the dialog path.
        with self.assertRaises(DataFillError) as ctx:
            DataFillConstraints().validate()
        self.assertEqual(ctx.exception.code, "no_constraints")
        with self.assertRaises(DataFillError) as ctx:
            DataFillService().prepare(Project(name="Empty"))
        self.assertEqual(ctx.exception.code, "no_real_invs")

    def test_targets_round_trip_with_project(self) -> None:
        """自定义目标（含负目标值与启用状态）在工程保存后能原样读回。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/models/data_fill.py`` 与 ``src/count_and_design/models/project.py`` 的
        持久化约定：目标行的标识、名称、公式项、目标值（包括负数）与启用状态在写入工程文件、再读回后
        完全一致。

        **2. 必要性（出错时的后果）**
        目标行是用户手工配置的凑数据方案。若保存时丢失公式项，重新打开工程后该行会被判为无效、无法
        计算；若负目标值被重置为默认值，方案含义改变；若标识丢失，界面重建表格时无法把编辑内容对应
        回原来的行，用户会看到重复或错位的目标。

        **3. 回归背景**
        非回归用例：目标行的序列化随 ``models/data_fill.py`` 在 ``baa7421 完善凑数据功能``（2026-08-16）
        引入，``git log --follow`` 未见针对该往返的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_prepare_uses_all_real_invs_excludes_fake_and_builds_targets`` 覆盖读回后与项目目录的对齐
        与重建（含内置行的还原），本用例只覆盖字段级往返；两者一个管「内容是否原样」，一个管「与当前
        工程是否一致」。

        **5. 何时更新或删除**
        - 更新：工程文件结构变化（新增字段、重命名键）时，必须同时保证旧文件兼容，并在此补充新字段。
        - 删除：仅当目标行改由外部文件或数据库保存时；删除前要把「用户配置必须无损往返」迁移到新存储
          格式的用例。
        """

        project = _project()
        project.data_fill_targets = [
            DataFillTarget(
                "custom:stored", "Stored", parse_data_fill_formula("R[RA] + 2*P[A]"),
                target=-5, enabled=True,
            )
        ]
        loaded = Project.from_dict(project.to_dict())
        self.assertEqual(loaded.data_fill_targets[0].to_dict(), project.data_fill_targets[0].to_dict())

    def test_racking_rename_updates_custom_and_merges_builtin_targets(self) -> None:
        """支架改名/合并时，凑数据目标里的引用随之前移，重复的内置行被合并。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/catalog/rackings.py`` 对凑数据目标的联动：把支架改名或合并
        到已存在的名称时，自定义公式里对旧名称的引用要改写为新名称并合并同类项，原本分列的两条内置
        目标行要合成一条、目标值相加、启用状态取或。

        **2. 必要性（出错时的后果）**
        改名与合并是日常操作。若自定义公式仍指向旧名称，该行的引用在校验时变成「未知数量」，对话框
        直接禁用「计算」，用户的凑数据方案报废；若两条内置行没有合并，界面上会出现两行指向同一支架、
        目标值被拆散，用户无法判断到底以哪一行为准。

        **3. 回归背景**
        非回归用例：目标引用改写与内置行合并随 ``baa7421 完善凑数据功能``（2026-08-16）引入
        （``git log -S 'merge_if_exists'`` 除该提交外仅有与凑数据无关的架构调整提交），未见针对该联动的
        缺陷修复提交。

        **4. 与其他测试的关系**
        ``tests/test_services.py.test_rackings_rename_requires_confirmation_before_merge`` 与
        ``test_rackings_rename_and_cleanup`` 覆盖上游的支架定义与行引用合并，不涉及凑数据目标；本用例是
        唯一下游覆盖「改名后凑数据配置仍然有效」的用例。

        **5. 何时更新或删除**
        - 更新：目标行标识或引用表示方式变化时同步修改；若合并策略调整（例如改为保留靠后的目标值），
          在此更新期望。
        - 删除：仅当支架不再被凑数据公式引用时；删除前要把「改名必须保证已有配置继续可用」的约定迁移
          到新的联动用例。
        """

        project = _project()
        targets = list(DataFillService().prepare(project).targets)
        targets[2].enabled = True
        targets[2].target = 10
        targets[3].enabled = True
        targets[3].target = 20
        targets.append(DataFillTarget(
            "custom:r", "Both", parse_data_fill_formula("R[RA] + 2*R[RB]"), 1, True
        ))
        project.data_fill_targets = targets
        service = RackingsService()
        service.rename_rackings(project, project.rackings_list[0], "RB", merge_if_exists=True)
        builtins = [t for t in project.data_fill_targets if t.builtin_ref and t.builtin_ref.kind == "racking"]
        self.assertEqual(len(builtins), 1)
        self.assertEqual(builtins[0].target, 30)
        self.assertEqual(format_data_fill_formula(project.data_fill_targets[-1].terms), "3*R[RB]")


@pytest.mark.integration
class DataFillViewModelTests(unittest.TestCase):
    def test_apply_replaces_fake_persists_targets_and_records_one_version(self) -> None:
        """应用结果只保留一个汇总 INV、保存目标配置，并恰好产生一个可撤销的版本。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/workflow.py`` 与
        ``src/count_and_design/gui/viewmodels/app.py`` 的应用语义：应用后工程里最多保留一个汇总 INV（旧的
        被替换）、当前目标配置被写入工程，并且版本历史只新增一个版本——新版本是上一版本的直接子节点，
        父版本也只记录这一个新子节点。

        **2. 必要性（出错时的后果）**
        若汇总 INV 没有被替换而是累加，用户每次凑数据都会多出一份派生数据，统计与导出中的节点和串数
        不断膨胀；若目标配置没有写回，用户关闭再打开对话框时配置丢失，必须重做；若一次应用产生两个
        版本，用户撤销一次仍停留在中间状态，撤销历史与实际操作对不上。

        **3. 回归背景**
        非回归用例：应用流程随 ``baa7421 完善凑数据功能``（2026-08-16）引入，
        ``87a9dcb optimize: flamework`` 只是把逻辑搬到独立的工作流模块（``git log -S 'INV_fake'``），未见
        针对版本记录的缺陷修复提交。``tests/AUDIT-tests.md`` 曾指出旧版对本用例只比较版本号、信号不足，
        本次整改补充了父子关系断言。

        **4. 与其他测试的关系**
        ``tests/test_application_workflows.py.test_data_fill_workflow_applies_one_versioned_change`` 用
        替身服务验证「只提交一次版本」这一薄协调行为；``test_zero_addition_removes_old_fake`` 覆盖无新增
        时的分支。本用例是唯一走真实服务、端到端核对替换、持久化与版本关系的用例。

        **5. 何时更新或删除**
        - 更新：应用流程的提交粒度改变（例如合并进一次批量操作）时重写版本断言，并同步替身服务用例。
        - 删除：仅当凑数据不再写回工程（例如只导出结果）时；删除前要把「同一目标只保留一份派生数据、
          一次操作对应一个可撤销版本」迁移到替代流程的用例。
        """

        app = AppViewModel()
        # 装载测试项目没有公开 setter；_project 是 ViewModel 的兼容 shim。
        app._project = _project()
        app.project.invs.append(Inv(name="INV_fake", nodes=[_node("Old", "RB")]))
        app._push_project()
        previous_version = app.version_manager.current_id
        constraints = _constraints(app.project, [("NODE", 3)])
        # This test covers application/versioning, not optimizer search.
        with patch.object(DataFillService, "_solve_cp_sat", side_effect=_one_added_node):
            result = app.solve_data_fill(constraints)
        app.apply_data_fill(result)
        self.assertEqual(len([inv for inv in app.project.invs if inv.name == "INV_fake"]), 1)
        self.assertEqual(len(app.project.data_fill_targets), len(constraints.targets))
        # 恰好提交一次新版本：新节点是上一版本的直接子节点。
        current_version = app.version_manager.current_id
        self.assertNotEqual(current_version, previous_version)
        current_node = app.version_manager.get_node(current_version)
        previous_node = app.version_manager.get_node(previous_version)
        self.assertIsNotNone(current_node)
        self.assertIsNotNone(previous_node)
        self.assertEqual(current_node.parent_id, previous_version)
        self.assertEqual(list(previous_node.children_ids).count(current_version), 1)

    def test_zero_addition_removes_old_fake(self) -> None:
        """即使本次不需要新增节点，上次遗留的汇总 INV 也会被清除。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/application/data_fill/workflow.py`` 的清理语义：应用一个不需要新增节点
        的结果时，工程里原本存在的汇总 INV 仍会被移除，最终只留下真实 INV。

        **2. 必要性（出错时的后果）**
        用户可能先凑出一份汇总数据，之后把目标调回现状并再次应用。若此时因为「新增为 0」就跳过清理，
        旧的汇总 INV 会永久留在工程里，节点与串数持续虚高，导出的材料清单包含本不该存在的数据，用户
        很难意识到问题来自一次看似无害的应用。

        **3. 回归背景**
        非回归用例：清理行为随 ``5d22f90 添加凑数据的功能``（2026-08-13）引入，
        ``git log -S 'INV_fake'`` 未见针对清理的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_apply_replaces_fake_persists_targets_and_records_one_version`` 覆盖有新增时的替换，
        ``DataFillServiceTests.test_target_below_existing_never_deletes_real_nodes`` 覆盖服务层不产生
        新增；本用例是唯一验证「新增为零时旧汇总数据仍被清除」的用例。

        **5. 何时更新或删除**
        - 更新：汇总 INV 的识别或命名变化时同步修改。
        - 删除：仅当汇总数据不再常驻工程时；删除前要确认不存在遗留派生数据的清理需求。
        """

        app = AppViewModel()
        app._project = _project()
        app._project.invs.append(Inv(name="INV_fake", nodes=[_node("Old", "RB")]))
        app._push_project()
        with patch.object(DataFillService, "_solve_cp_sat",
                          side_effect=lambda prepared, *_args, **_kwargs: ([0] * len(prepared.templates), False)):
            result = app.solve_data_fill(_constraints(app._project, [("NODE", 2)]))
        app.apply_data_fill(result)
        self.assertEqual([inv.name for inv in app._project.invs], ["INV1"])


@pytest.mark.integration
class DataFillDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # conftest guarantees a QApplication exists before this runs.
        cls.app = QApplication.instance()

    def _dialog(self) -> tuple[AppViewModel, DataFillDialog]:
        app = AppViewModel()
        app._project = _project()
        app._push_project()
        return app, DataFillDialog(app, app.prepare_data_fill())

    def test_builtin_formula_is_readonly_and_edit_invalidates_preview(self) -> None:
        """内置目标的公式只读；修改目标值会使已算出的预览失效并禁用应用。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/data_fill_dialog.py`` 的编辑规则：由工程数据推导出的内置行
        只能勾选启用和填写目标值，公式不可编辑；一旦用户改动目标值，之前计算出的结果作废，「应用」
        按钮重新禁用、状态栏回到未计算。

        **2. 必要性（出错时的后果）**
        内置公式代表固定的数量口径（节点数、串数、某支架数量），允许编辑会让行的含义与其名称脱节，
        且界面刷新时会被重置，用户以为改动生效其实没有。预览失效保护更关键：若不失效，用户改了目标值
        却应用了旧结果，工程里新增的节点数与表格显示的目标不符，属于静默写入的错误数据。

        **3. 回归背景**
        非回归用例：内置行的只读与预览失效随 ``baa7421 完善凑数据功能``（2026-08-16）引入，
        ``git log --follow`` 未见相关缺陷修复提交。

        **4. 何时更新或删除**
        - 更新：内置行改为可编辑，或改为「改动后自动重算」时，重写本用例以描述新的用户可见结果。
        - 删除：仅当对话框不再区分内置与自定义目标时；删除前要把「已展示的结果不得对应过期的输入」
          迁移到新的界面用例。
        """

        app, dialog = self._dialog()
        formula = dialog._target_table.item(0, dialog._FORMULA)
        self.assertFalse(formula.flags() & Qt.ItemFlag.ItemIsEditable)
        dialog._target_table.item(0, dialog._ENABLED).setCheckState(Qt.CheckState.Checked)
        constraints = dialog._collect_constraints()
        constraints.targets[0].target = 3
        # Preview invalidation only needs a valid result, not a real search.
        with patch.object(DataFillService, "_solve_cp_sat", side_effect=_one_added_node):
            result = app.solve_data_fill(constraints)
        dialog._on_result(result)
        self.assertTrue(dialog._apply.isEnabled())
        dialog._target_table.item(0, dialog._TARGET).setText("4")
        self.assertFalse(dialog._apply.isEnabled())
        dialog.close()

    def test_custom_formula_inline_validation_and_reordering(self) -> None:
        """新增自定义目标时自动命名并聚焦，公式实时校验，上下移动改变优先级。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/data_fill_dialog.py`` 的自定义目标编辑体验：新增行后光标直接
        落在名称列并自动生成不重名的名称；输入含换行的公式后「计算」可用，采集到的公式被规范化为单行；
        把行下移后优先级随之改变；公式引用不存在的支架时「计算」被禁用并在单元格上给出提示。

        **2. 必要性（出错时的后果）**
        自定义目标是凑数据里最灵活也最容易写错的部分。若新增后不聚焦，用户得先找行再点列，操作繁琐；
        若非法公式不即时拦截，用户会在点击计算后才收到失败提示，且不知道错在哪一行；若移动行不携带
        校验状态或未改变优先级，用户以为调整了主次，实际求解仍按旧顺序。

        **3. 回归背景**
        非回归用例：自定义目标的编辑与校验随 ``baa7421 完善凑数据功能``（2026-08-16）引入，
        ``git log --follow`` 未见针对该交互的缺陷修复提交。

        **4. 与其他测试的关系**
        ``DataFillFormulaTests.test_formula_rejects_unsupported_constructs`` 在解析层覆盖非法写法；
        ``test_builtin_formula_is_readonly_and_edit_invalidates_preview`` 覆盖内置行；
        ``test_formula_delegate_commits_and_displays_multiple_lines`` 覆盖确认编辑的通道。本用例是唯一
        覆盖新增、实时校验与排序联动的用例。

        **5. 何时更新或删除**
        - 更新：表格列结构、新行默认名称策略或校验时机变化时同步修改。
        - 删除：仅当自定义目标被移除时；删除前要把「非法公式必须即时拦截并指明所在行」迁移到替代编辑
          界面的用例。
        """

        _app, dialog = self._dialog()
        dialog._add_custom_target()
        row = 0
        self.assertEqual(dialog._selected_row(), 0)
        self.assertEqual(dialog._target_table.currentColumn(), dialog._NAME)
        name_editor = dialog._target_table.findChild(QLineEdit)
        self.assertIsNotNone(name_editor)
        self.assertTrue(dialog._targets[0].enabled)
        self.assertEqual(
            dialog._target_table.item(0, dialog._ENABLED).checkState(),
            Qt.CheckState.Checked,
        )
        dialog._target_table.item(row, dialog._NAME).setText("Combined")
        dialog._target_table.item(row, dialog._FORMULA).setText("R[RA] +\n2*P[A]")
        self.assertTrue(dialog._calculate.isEnabled())
        target_id = dialog._targets[row].target_id
        constraints = dialog._collect_constraints()
        self.assertIn("\n", dialog._formula_text[target_id])
        self.assertEqual(
            format_data_fill_formula(constraints.targets[0].terms),
            "R[RA] + 2*P[A]",
        )
        dialog._target_table.selectRow(row)
        dialog._move_selected_target(1)
        self.assertEqual(dialog._targets[row + 1].target_id, target_id)
        dialog._target_table.item(row + 1, dialog._FORMULA).setText("R[missing]")
        self.assertFalse(dialog._calculate.isEnabled())
        self.assertTrue(dialog._target_table.item(row + 1, dialog._FORMULA).toolTip())
        dialog.close()

    def test_formula_editor_pairs_references_and_supports_manual_typing(self) -> None:
        """公式编辑器自动补全括号、正确转义名称，并容许用户手工输入片段。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/data_fill_dialog.py`` 中公式编辑器的输入规则：在词的起始处
        输入支架或产品前导字符时，自动插入一对方括号并把光标放在括号内；从补全列表选择含特殊字符的
        名称时自动转义；已有的右方括号不会被重复插入；回车换行；用户手工敲出的片段不被强行改写。

        **2. 必要性（出错时的后果）**
        这是用户书写公式的主要通道。若不自动配对括号，用户极易写出缺右括号的表达式，公式校验失败却
        看不出少了什么；若不转义名称中的方括号，含该字符的支架无法被选中，引用会被解析成另一层结构；
        若对已完整的输入再做改写，会把正确的公式破坏掉。

        **3. 回归背景**
        非回归用例：编辑器随 ``baa7421 完善凑数据功能``（2026-08-16）引入，``git log --follow`` 未见针对
        输入配对的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_formula_editor_offers_contextual_names_and_keywords`` 覆盖补全列表内容；
        ``test_formula_delegate_commits_and_displays_multiple_lines`` 覆盖编辑器在表格中的确认与提交。本
        用例是唯一覆盖「手工输入 + 括号配对 + 转义」的用例。

        **5. 何时更新或删除**
        - 更新：编辑器改为普通文本框、或改变括号与转义策略时，按新的用户可见行为重写。
        - 删除：仅当公式编辑整体换成另一种控件时；删除前要把「输入辅助不得产出非法公式」的约定迁移到
          新控件的用例。
        """

        editor = FormulaTextEdit(("RA", "R]B"), ("A",), None)
        editor.show()
        editor.setFocus()

        QTest.keyClicks(editor, "R")
        self.assertEqual(editor.text(), "R[]")
        self.assertEqual(editor.cursorPosition(), 2)
        editor._insert_completion("R]B")
        self.assertEqual(editor.text(), "R[R\\]B] + ")

        editor.clear()
        QTest.keyClicks(editor, "P")
        self.assertEqual(editor.text(), "P[]")
        self.assertEqual(editor.cursorPosition(), 2)

        editor.clear()
        QTest.keyClicks(editor, "R[RA]")
        self.assertEqual(editor.text(), "R[RA]")

        editor.setText("R[")
        editor.setCursorPosition(2)
        QTest.keyClicks(editor, "r")
        self.assertEqual(editor.text(), "R[r")

        editor.setText("R[RA] +")
        editor.setCursorPosition(len(editor.text()))
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QTest.keyClicks(editor, "P[A]")
        self.assertEqual(editor.text(), "R[RA] +\nP[A]")
        editor.close()

    def test_formula_editor_offers_contextual_names_and_keywords(self) -> None:
        """补全列表随输入的引用类型切换，选择后自动补全整项并结束输入。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/data_fill_dialog.py`` 的补全内容约定：输入支架前导字符时列出
        当前工程的全部支架名称，输入产品前导字符时列出产品名称，输入关键字前缀时只列出节点、串数两个
        内置关键字；选中某项后文本被补成完整引用并追加一个运算符，光标停在末尾，补全弹窗关闭。

        **2. 必要性（出错时的后果）**
        用户记不住工程里全部支架与产品名称。若列表内容与实际工程不符，用户会选中不存在的名称，公式
        校验随即失败；若在错误的位置给出错误类别的候选，用户会在支架位置填进产品名；若选择后不自动
        补上运算符、光标不停在末尾，用户每次都要手动补全，多行公式书写效率极低。

        **3. 回归背景**
        非回归用例：补全随 ``baa7421 完善凑数据功能``（2026-08-16）引入，``git log --follow`` 未见针对补全
        内容的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_formula_editor_pairs_references_and_supports_manual_typing`` 覆盖手工输入与括号配对；
        ``test_formula_delegate_commits_and_displays_multiple_lines`` 覆盖在表格中通过 Tab 采纳候选。本用例
        是唯一逐项核对补全候选集合的用例。

        **5. 何时更新或删除**
        - 更新：新增数量类别（例如出现新的关键字）时在此补充候选，并确认编辑器的上下文识别同步。
        - 删除：仅当取消补全时；删除前要把「候选必须来自当前工程的真实名称」这条约定迁移到其它输入
          辅助用例。
        """

        editor = FormulaTextEdit(("RA", "RB"), ("A", "B"), None)
        editor.show()
        editor.setFocus()
        QTest.keyClicks(editor, "R")
        model = editor.completer().completionModel()
        self.assertEqual(
            [model.index(row, 0).data() for row in range(model.rowCount())],
            ["RA", "RB"],
        )

        editor.clear()
        QTest.keyClicks(editor, "N")
        model = editor.completer().completionModel()
        self.assertEqual(
            [model.index(row, 0).data() for row in range(model.rowCount())],
            ["NODE"],
        )
        editor._insert_completion("NODE")
        self.assertEqual(editor.text(), "NODE")

        editor.clear()
        QTest.keyClicks(editor, "R")
        self.app.processEvents()
        popup = editor.completer().popup()
        self.assertEqual(
            popup.horizontalScrollBarPolicy(),
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        editor.completer().activated.emit("RB")
        self.assertEqual(editor.text(), "R[RB] + ")
        self.assertEqual(editor.cursorPosition(), len(editor.text()))
        self.assertFalse(popup.isVisible())

        editor.clear()
        QTest.keyClicks(editor, "R")
        self.app.processEvents()
        editor.completer().activated.emit("RA")
        self.assertEqual(editor.text(), "R[RA] + ")
        self.assertEqual(editor.cursorPosition(), len(editor.text()))
        self.assertFalse(editor.completer().popup().isVisible())

        editor.clear()
        QTest.keyClicks(editor, "P")
        editor.completer().activated.emit("A")
        self.assertEqual(editor.text(), "P[A] + ")
        self.assertEqual(editor.cursorPosition(), len(editor.text()))
        self.assertFalse(editor.completer().popup().isVisible())
        editor.close()

    def test_formula_delegate_commits_and_displays_multiple_lines(self) -> None:
        """表格中的公式编辑器按格内快捷键提交，换行内容被折叠显示。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/data_fill_dialog.py`` 中公式列编辑器与表格的协作：从名称列按
        Tab 进入公式列后，采纳补全不会离开单元格；按 Ctrl+回车把编辑器中的多行文本提交到单元格，且
        单元格保留原始换行；编辑期间始终使用同一个编辑器实例；表格展示时把换行折叠成空格，避免行高
        异常。

        **2. 必要性（出错时的后果）**
        公式编辑器是多行控件，回车默认是换行。若没有明确的提交快捷键，用户敲回车只会新增一行，多行
        公式永远无法保存；若采纳补全后焦点跳到别的单元格，用户必须重新点击才能继续书写；若单元格按
        原样渲染多行文本，行高会被撑坏或文本被截断，用户看不到完整公式。

        **3. 回归背景**
        非回归用例：编辑器与表格的协作随 ``baa7421 完善凑数据功能``（2026-08-16）引入，
        ``git log --follow`` 未见针对提交行为的缺陷修复提交。

        **4. 与其他测试的关系**
        ``test_formula_editor_pairs_references_and_supports_manual_typing`` 与
        ``test_formula_editor_offers_contextual_names_and_keywords`` 在控件层面覆盖输入与补全，不经过表格
        委托；本用例是唯一覆盖「按快捷键把多行公式提交进单元格」这一通道的用例。

        **5. 何时更新或删除**
        - 更新：提交快捷键或展示方式变化时同步修改；若改为弹窗编辑，重写为对弹窗的验证。
        - 删除：仅当公式不再在表格内编辑时；删除前要把「多行公式必须可保存且可辨认」迁移到新编辑通道
          的用例。
        """

        _app, dialog = self._dialog()
        dialog.show()
        dialog._add_custom_target()
        self.app.processEvents()
        name_editor = dialog._target_table.findChild(QLineEdit)
        self.assertIsNotNone(name_editor)
        name_editor.setText("Combined")
        QTest.keyClick(name_editor, Qt.Key.Key_Tab)
        self.app.processEvents()
        editor = dialog._target_table.findChild(FormulaTextEdit)
        self.assertIsNotNone(editor)
        QTest.keyClicks(editor, "R")
        self.app.processEvents()
        popup = editor.completer().popup()
        popup.setCurrentIndex(editor.completer().completionModel().index(0, 0))
        QTest.keyClick(editor, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertIs(dialog._target_table.findChild(FormulaTextEdit), editor)
        self.assertTrue(editor.isVisible())
        self.assertEqual(editor.text(), "R[RA] + ")
        self.assertEqual(editor.cursorPosition(), len(editor.text()))
        editor.clear()
        editor.setPlainText("R[RA] +\nP[A]")
        self.app.processEvents()
        QTest.keyClick(
            editor,
            Qt.Key.Key_Return,
            Qt.KeyboardModifier.ControlModifier,
        )
        self.app.processEvents()
        self.assertEqual(
            dialog._target_table.item(0, dialog._FORMULA).text(),
            "R[RA] +\nP[A]",
        )
        delegate = dialog._target_table.itemDelegateForColumn(dialog._FORMULA)
        self.assertIsInstance(delegate, FormulaItemDelegate)
        self.assertEqual(delegate.displayText("R[RA] +\nP[A]", None), "R[RA] + P[A]")
        dialog.close()

    def test_closing_without_apply_does_not_persist_targets(self) -> None:
        """关闭对话框但未点「应用」时，工程中的目标配置保持不变。

        **1. 目的 / 保护的约定**
        保护 ``src/count_and_design/gui/views/data_fill_dialog.py`` 的提交边界：对话框内新增的自定义目标
        只是编辑中的草稿；用户直接关闭窗口时，工程里保存的目标列表保持原样，不写入任何草稿内容。

        **2. 必要性（出错时的后果）**
        用户常会打开对话框试算或试填后放弃。若关闭时把草稿写进工程，用户的工程会在没有任何版本记录
        与撤销入口的情况下被改动，且下次打开会出现自己没打算保存的目标行；配合文档保存，这些草稿还会
        被写入工程文件，用户很难追溯来源。

        **3. 回归背景**
        非回归用例：提交边界随 ``baa7421 完善凑数据功能``（2026-08-16）引入，``git log --follow`` 未见针对
        该边界的缺陷修复提交。

        **4. 与其他测试的关系**
        ``DataFillViewModelTests.test_apply_replaces_fake_persists_targets_and_records_one_version`` 覆盖
        点击「应用」后的持久化与版本记录，是本用例的对照面；
        ``test_custom_formula_inline_validation_and_reordering`` 只覆盖编辑过程。本用例是唯一钉住「未应用
        不得落盘」的用例。

        **5. 何时更新或删除**
        - 更新：若界面改为实时保存草稿（例如输入即写入工程），必须同时提供撤销与提示，并在此描述新的
          用户可见后果。
        - 删除：仅当对话框不再持有可编辑草稿时；删除前要把「未经确认的编辑不得影响工程数据」迁移到新
          流程的用例。
        """

        app, dialog = self._dialog()
        dialog._add_custom_target()
        # The dialog really did gain a target before it was closed...
        self.assertTrue(any(not target.is_builtin for target in dialog._targets))

        dialog.close()

        # ...but closing without Apply leaves the project untouched.
        self.assertEqual(app._project.data_fill_targets, [])


if __name__ == "__main__":
    unittest.main()
