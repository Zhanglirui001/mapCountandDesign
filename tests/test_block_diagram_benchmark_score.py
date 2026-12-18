from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark_score import (
    load_ground_truth,
    normalize_project_type,
    score_prediction,
)


pytestmark = pytest.mark.unit


def test_normalize_project_type_maps_recognizer_labels() -> None:
    """识别器输出的项目类型标注必须先归一到标注答案口径，才能进入评分。

    **1. 目的 / 保护的约定**
    保护 ``tests/benchmark_score.py`` 的项目类型归一入口：识别侧与人工标注
    侧对同一类设备使用不同写法（识别结果里的 IBEX 对应标注答案里的 CBX，LBD 对应
    LYNX），函数必须把前一种写法归到后一种，规范写法原样通过，其它未知写法原样
    返回。消费方是 ``test_scripts/run_block_diagram_benchmark.py``：它在对每条预测
    打分前先对齐双方项目类型，再把结果写进 ``benchmark/results/benchmark_report.md``
    与 ``benchmark_report.json``，供团队对比 mineru_glm / yolo_glm / yolo_glm
    三种识别策略并决定用哪一套。

    **2. 必要性（出错时的后果）**
    项目类型参与评分：它决定一次识别能否算项目类型正确，并直接影响能否算完全命中。
    若不再归一，识别正确 CBX 表的策略会被记成项目类型错误，完全命中数与项目类型
    正确率被系统性压低，报告显示"识别器分不清设备类型"——而真实原因只是两套标注
    写法不同。团队据此可能误判某策略不可用、回退到更差方案，或去排查一个并不存在
    的识别缺陷；反过来，若把两类项目类型混淆着归一，错误预测也会被当成正确。

    **3. 回归背景**
    回归保护：``98ba4e5``（"chore: optimize yolo recognize"，2026-09-09）在同一提交
    中新增了本项目类型归一函数与本用例。此前评分直接取双方项目类型字面比较，识别
    结果里的 IBEX/LBD 与标注答案里的 CBX/LYNX 对不上，正确识别被计为项目类型错误。
    该提交以 chore 命名、未按 fix 标注，但改动内容同时包含归一函数与随后的端到端
    评分用例，修的是既有评分口径缺陷。

    **4. 与其他测试的关系**
    ``tests/test_block_diagram_table.py`` 的
    ``test_normalize_equipment_family_maps_table_labels`` 与
    ``test_build_result_maps_lbd_equipment_family_to_lynx`` 保护的是上游：源文件
    ``src/count_and_design/application/ai_statistics/element_recognition/block_diagram_table/common.py``
    把设备类别归成 CBX/LBD 并据此给出 IBEX/LYNX 项目类型，断言的是识别结果本身。
    本用例处于其下游，保护 benchmark 评分侧把两套标注口径对齐；``tests/`` 中没有
    第二个用例导入 ``benchmark_score``，本用例是这条归一约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：标注答案改口径（例如 ``benchmark/ground_truth`` 日后直接用 IBEX/LYNX），
      或识别器改为直接输出 CBX/LBD 时，应同步调整别名映射与本用例期望，并确认报告
      口径变化已被团队知悉。
    - 删除：仅当 benchmark 评分工具整体移除，或归一职责上移到标注加载/结果导出层时。
      删除前应把"两套标注口径必须先对齐再比较"这条约定迁移到新的承载位置。
    """
    assert normalize_project_type("IBEX") == "CBX"
    assert normalize_project_type("CBX") == "CBX"
    assert normalize_project_type("LBD") == "LYNX"
    assert normalize_project_type("LYNX") == "LYNX"


def test_score_prediction_exact_match() -> None:
    """预测与标注答案完全一致时，评分必须判定成功、完全命中且各项指标为满分。

    **1. 目的 / 保护的约定**
    保护 ``tests/benchmark_score.py`` 打分入口的满分基准：项目类型与设备行
    完全一致（此处含两条"节点-串数"记录）时，结果应标记成功、完全命中、项目类型
    正确，且 F1 与串数准确率为 1。消费方是 ``test_scripts/run_block_diagram_benchmark.py``，
    它把该结论写入 ``benchmark/results/benchmark_report.md`` 与 ``benchmark_report.json``，
    作为识别策略对比的基准线。

    **2. 必要性（出错时的后果）**
    满分基准是报告可信度的锚点。如果连逐字一致的输入都拿不到成功与满分，报告里
    所有策略的成功率与完全命中率都会偏低，团队无法判断某次模型或提示词调整究竟是
    变好还是变坏，也无法拿 benchmark 结果支撑发布决策；反过来，若一致性检查放松到
    把不同行数或不同串数也算满分，报告会把错误识别包装成全对，掩盖真实回归。

    **3. 回归背景**
    非回归用例：本用例随评分工具在 ``a6ea2c6``（"optimize: block diagram ocr
    structure"，2026-08-12）一并引入，此后没有针对完全命中判定的缺陷修复提交，故
    不叠加 regression 标记（当前仅有模块级 unit 标记）。

    **4. 与其他测试的关系**
    同文件的 ``test_score_prediction_counts_project_type_and_string_errors`` 是其
    否定面：项目类型与行集合都不同的输入必须判失败。``tests/`` 内没有其它用例导入
    ``benchmark_score`` 的完全命中判定，本用例是该满分基准的唯一保护。

    **5. 何时更新或删除**
    - 更新：评分结果字段或"完全命中"的定义变化时（例如把项目类型正确与否从完全命中
      中拆出）同步改写期望；若 benchmark 引入权重或分档计分，应在本用例之后补充新口径。
    - 删除：仅当打分入口或 benchmark 报告移除时。删除前要把"逐字一致即成功且指标
      满分"这条约定迁移到新的评分用例。
    """
    ground_truth = {
        "project_type": "CBX",
        "string_info": [
            {"node": "CBX-01", "string_number": 12},
            {"node": "CBX-02", "string_number": 18},
        ],
    }
    prediction = json.loads(json.dumps(ground_truth))
    score = score_prediction(
        stem="sample",
        strategy="mineru_glm",
        ground_truth=ground_truth,
        prediction=prediction,
    )
    assert score.success is True
    assert score.exact_match is True
    assert score.project_type_ok is True
    assert score.f1 == 1.0
    assert score.string_accuracy == 1.0


def test_score_prediction_counts_project_type_and_string_errors() -> None:
    """项目类型不符、缺节点又多了陌生节点时，评分要如实记失败并指出缺了/多了谁。

    **1. 目的 / 保护的约定**
    保护 ``tests/benchmark_score.py`` 打分的差异归因：标注答案为 LYNX、
    识别结果给了 CBX，且双方节点集合不同（少一个标注节点、多一个标注里没有的节点）
    时，必须判为失败、项目类型错误，召回与精确率各为一半，共有节点的串数仍算全对，
    并把缺失节点与多余节点分别列出。``test_scripts/run_block_diagram_benchmark.py``
    把这些差异写进 ``benchmark/results/benchmark_report.md`` 的缺失/多余明细行，
    供排查识别漏读与多读。

    **2. 必要性（出错时的后果）**
    缺失与多余节点清单是团队定位识别问题的直接线索。若两者被记错、记反，或项目
    类型错误时仍算完全命中，排查者会照着错误的清单去修提示词或模型，把漏检当成多检；
    若召回与精确率的算法改变却没有断言，报告给出的策略优劣就会失真，发布前无法区分
    "模型漏读一个节点"与"模型把图例也识别成节点"这两类完全不同的缺陷。

    **3. 回归背景**
    非回归用例：本用例随评分工具在 ``a6ea2c6``（"optimize: block diagram ocr
    structure"，2026-08-12）引入；此后仅 ``1c066f0``（"chore: clear unused service"，
    2026-09-02）把用例里的策略名从已移除的写法改为 mineru_glm，属标签更名，断言
    未变，不锁定任何缺陷修复。

    **4. 与其他测试的关系**
    ``test_score_prediction_exact_match`` 覆盖同一打分路径的满分情形，本用例补充
    差异情形；``tests/test_block_diagram_table.py`` 覆盖识别器如何产出节点行（上游），
    不检查评分差异归因。本文件是 ``tests/`` 中唯一触碰该评分差异明细的用例。

    **5. 何时更新或删除**
    - 更新：评分新增对用户可见的差异维度（例如按行序、按串数误差分级）或召回/精确率
      口径调整时同步扩展；若报告明细格式变化，应保证缺失与多余节点仍逐个可读。
    - 删除：仅当打分入口移除时。删除前要把"项目类型不符与节点集合差异必须分别如实
      记录"这条约定迁移到新的评分用例。
    """
    ground_truth = {
        "project_type": "LYNX",
        "string_info": [
            {"node": "LBD-01", "string_number": 18},
            {"node": "LBD-02", "string_number": 16},
        ],
    }
    prediction = {
        "project_type": "CBX",
        "string_info": [
            {"node": "LBD-01", "string_number": 18},
            {"node": "LBD-03", "string_number": 16},
        ],
    }
    score = score_prediction(
        stem="sample",
        strategy="mineru_glm",
        ground_truth=ground_truth,
        prediction=prediction,
    )
    assert score.success is False
    assert score.project_type_ok is False
    assert score.recall == 0.5
    assert score.precision == 0.5
    assert score.string_accuracy == 1.0
    assert score.missing_nodes == ("LBD-02",)
    assert score.extra_nodes == ("LBD-03",)


def test_load_ground_truth_strips_review_fields(tmp_path: Path) -> None:
    """人工标注答案文件里的复核备注字段不得进入评分，业务字段必须完整读出。

    **1. 目的 / 保护的约定**
    保护 ``tests/benchmark_score.py`` 的标注答案加载：``benchmark/ground_truth``
    下由人工维护的 JSON，除项目类型、节点行等答案字段外还带有以特殊前缀标记的复核
    备注（例如标注可信度），加载后只保留答案字段，备注不得混入。消费方是
    ``test_scripts/run_block_diagram_benchmark.py``，它对每张图先加载标注再打分，并把
    结果写进 ``benchmark/results``。

    **2. 必要性（出错时的后果）**
    标注文件由人工持续累加，复核者会随手留下备注或存疑标记；加载函数是这些人工内容
    进入评分的唯一关口。若备注不再被剔除，它们会被当成答案数据一路带进打分与报告，
    出现标注人本意只是"存疑"的字段被当作正式答案来比对的后果，报告随之基于非答案
    内容给出成功或失败结论；此外任何转存或转发结果的人也会看到这些内部备注，把复核
    过程的临时信息当成基准答案传播。

    **3. 回归背景**
    非回归用例：本用例随评分工具在 ``a6ea2c6``（"optimize: block diagram ocr
    structure"，2026-08-12）引入，其行为自引入以来未变（``git log -S
    "def load_ground_truth"`` 仅命中该提交），没有对应的缺陷修复，故不叠加
    regression 标记。

    **4. 与其他测试的关系**
    ``tests/`` 中没有第二个用例加载 ``benchmark/ground_truth``：``tests/test_block_diagram_table.py``
    覆盖的是模型返回内容的解析，与本用例的输入通道（人工标注文件）不同。本用例是
    "标注备注不进入评分"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：标注文件结构变化时同步调整，例如备注改为嵌套在独立元数据块下、或答案
      字段本身改由目录结构表达。
    - 删除：仅当标注答案改由其它格式（数据库、专用标注工具导出）承载、该加载函数被
      移除时。删除前要把"复核备注与答案字段必须隔离"这条约定迁移到新的加载实现。
    """
    path = tmp_path / "sample.json"
    path.write_text(
        json.dumps(
            {
                "_confidence": "high",
                "project_type": "CBX",
                "string_info": [{"node": "CBX-01", "string_number": 1}],
            }
        ),
        encoding="utf-8",
    )
    payload = load_ground_truth(path)
    assert "_confidence" not in payload
    assert payload["project_type"] == "CBX"
