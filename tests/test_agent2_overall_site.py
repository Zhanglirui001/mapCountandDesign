from __future__ import annotations

from config_fixtures import config_fixture

from concurrent.futures import Future
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Event, Thread
from unittest.mock import ANY, Mock, patch

from PIL import Image, ImageDraw
import pytest

from conftest import png_bytes
from count_and_design.application.ai import (
    BoundingBox,
    DetectionResult,
    LlmCompletionResult,
    MinerUParseResult,
    OpenRouterLlmConfig,
    OpenRouterLlmProvider,
)
from count_and_design.application.ai_statistics import (
    AIStatisticsStage,
    AIStatisticsStageStatus,
    AIStatisticsWorkflow,
    Agent2Cancelled,
    Agent2OverallSiteError,
    Agent2OverallSiteRecognizer,
    DrawingPageType,
    LazyPageImages,
    OverallSiteExtractionConfig,
    InvOcrRow,
    NumStrDetail,
    OverallSiteExtraction,
    PageClassification,
    PageClassificationResult,
    TrackerFieldValue,
    TrackerOcrFields,
    build_agent4_input,
    build_agent4_json,
    build_agent4_validation_input,
)


def _claude_extraction() -> dict:
    return {
        "extraction_scope": (
            "overall_site_tracker_fields_and_inv_summary"
        ),
        "detected_module_column_count": 1,
        "tracker_ocr_fields": [
            {
                "column_index": 1,
                "module_model": {
                    "label": "MODULE MODEL",
                    "meaning": "board brand/model",
                    "value": "ABC-620",
                    "source": "| MODULE MODEL | ABC-620 |",
                },
                "module_stc_dc_rating_w": {
                    "label": "MODULE STC DC RATING (W)",
                    "meaning": "module wattage",
                    "value": "620W",
                    "source": "| MODULE STC DC RATING (W) | 620 |",
                },
                "string_count": {
                    "label": "STRING COUNT",
                    "meaning": "total string count",
                    "value": "9767",
                    "source": "| STRING COUNT | 9767 |",
                },
                "num_str": {
                    "label": "Num-STR",
                    "meaning": "specific string types",
                    "value": "3-STR, 2-STR",
                    "source": "tracker rows",
                },
                "num_str_details": [
                    {
                        "num_str": "3-STR",
                        "count": "2779",
                        "source": "| 3 STRING TRACKER | 2779 |",
                    },
                    {
                        "num_str": "2-STR",
                        "count": "715",
                        "source": "| 2 STRING TRACKER | 715 |",
                    },
                ],
            }
        ],
        "inv_list": ["INV1101", "inv 1102", "INV 1101", "TOTAL"],
        "inv_rows": [
            {
                "identifier": "INV1101",
                "string_counts": [
                    {
                        "column_index": 1,
                        "label": "JINKO 590W MODULE STRINGS",
                        "count": "0",
                        "source": "INV1101 row",
                    },
                    {
                        "column_index": 2,
                        "label": "JINKO 595W MODULE STRINGS",
                        "count": "353",
                        "source": "INV1101 row",
                    },
                ],
            },
            {
                "identifier": "inv 1102",
                "string_counts": [
                    {
                        "column_index": 1,
                        "label": "JINKO 590W MODULE STRINGS",
                        "count": "116",
                        "source": "inv 1102 row",
                    },
                    {
                        "column_index": 2,
                        "label": "JINKO 595W MODULE STRINGS",
                        "count": "238",
                        "source": "inv 1102 row",
                    },
                ],
            },
        ],
        "inv_count": 99,
        "warnings": [],
    }


def _response(payload: dict, *, nested: bool = False) -> Mock:
    response = Mock(status_code=200)
    response.text = ""
    text = json.dumps(payload)
    response.json.return_value = (
        {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": text}],
                }
            ]
        }
        if nested
        else {"output_text": text}
    )
    return response


pytestmark = pytest.mark.integration

# The schedule detector expands each YOLO box by the configured 1% ratio, so
# the bbox literals below only need to match to within a few pixels.
BBOX_TOLERANCE = 1.0


def _assert_bboxes(actual, expected) -> None:
    """Compare nested bbox lists within the 1% expansion tolerance."""

    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got == pytest.approx(want, abs=BBOX_TOLERANCE)


_png = partial(png_bytes, 1000, 700)


def _layout(*boxes: list[int], markdown: str = "ignored OCR text") -> MinerUParseResult:
    return MinerUParseResult(
        markdown=markdown,
        content_list=[{"type": "table", "bbox": box} for box in boxes],
    )


def _completion(payload: dict) -> LlmCompletionResult:
    return LlmCompletionResult(content=json.dumps(payload))


def _mineru_config(**kwargs) -> OverallSiteExtractionConfig:
    return config_fixture(OverallSiteExtractionConfig, strategy="mineru_glm", **kwargs)


def _yolo_recognizer(
    *,
    mineru=None,
    detections=(),
    detect_side_effect=None,
    completions=None,
    config=None,
):
    """Build a ``yolo_glm`` recognizer over a stubbed detector and LLM.

    Returns ``(recognizer, mineru, detector, bedrock)`` so each test keeps the
    handles it needs to assert on.
    """

    mineru = mineru if mineru is not None else Mock()
    detector = Mock()
    if detect_side_effect is not None:
        detector.detect.side_effect = detect_side_effect
    else:
        detector.detect.return_value = list(detections)
    bedrock = Mock()
    if completions is not None:
        bedrock.complete_with_image.side_effect = list(completions)
    else:
        bedrock.complete_with_image.return_value = _completion(
            _claude_extraction()
        )
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=config or config_fixture(OverallSiteExtractionConfig, strategy="yolo_glm"),
        bedrock=bedrock,
        overall_schedule_detector=detector,
    )
    return recognizer, mineru, detector, bedrock


def test_agent2_config_reads_its_own_bedrock_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent2 的 Bedrock 输出预算必须由它自己的环境变量决定。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/config.py 里 Agent2 抽取配置的读取约定：
    加载 .env 或环境变量时，Agent2 视觉模型的输出 token 预算取自它专属的
    ``AGENT2_BEDROCK_MAX_TOKENS``，而不是复用其它 AI 阶段的通用设置。现场运维通过
    该变量为 Agent2 单独放宽或收紧预算，识别器再把它带给视觉模型请求。

    **2. 必要性（出错时的后果）**
    整站布局图纸中的系统规格表行数很多，一次抽取的回复很容易接近预算上限。若 Agent2
    不读自己的变量，运维按现场情况调大的值不会生效：长表在生成 JSON 中途被截断，
    抽取连续失败，用户看到的是"整站信息识别失败"，而不是"预算不足"；反过来若错读成
    别的阶段更小的值，本可完成的图纸也会失败。配置项失效比配置项缺失更难排查。

    **3. 回归背景**
    非回归用例：用例与"Agent2 自带输出预算"这一行为由 `ad7687d feat: add
    bedrock_max_tokens configuration and enhance JSON extraction retries`
    （2026-09-15）同批引入，此前没有对应的缺陷修复提交，用例也没有 regression 标记。

    **4. 与其他测试的关系**
    同文件 ``test_agent2_config_prefers_its_own_openrouter_model`` 保护的是另一个
    Agent2 专属变量（视觉模型名）的优先级；``test_agent2_retries_invalid_json_and_logs_redacted_diagnostics``
    与 ``test_agent2_retries_invalid_batch_json_once`` 只验证这份预算被真正传进请求，
    不验证它从哪个变量读取。tests/ 下没有其它用例检查该变量的来源，本用例是唯一保护。

    **5. 何时更新或删除**
    - 更新：变量改名或改由别的配置源（如项目级设置）提供时，同步改环境变量名与断言；
      若预算语义变化（例如改为按剩余上下文动态计算），改成断言实际发送的预算。
    - 删除：仅当 Agent2 不再为视觉请求单独设置输出预算时。删前应把"现场能单独调
      Agent2 预算"这条运维约定迁移到新的配置用例。
    """

    monkeypatch.setenv("AGENT2_BEDROCK_MAX_TOKENS", "9876")

    config = OverallSiteExtractionConfig.from_env("missing-agent2.env")

    assert config.bedrock_max_tokens == 9876


@pytest.mark.parametrize(
    ("agent2_model", "shared_model", "expected_model"),
    [
        pytest.param(
            "agent2/model",
            "shared/model",
            "agent2/model",
            id="own-model-wins-over-shared",
        ),
        pytest.param(
            None,
            "z-ai/glm-5.3-flash:nitro",
            "z-ai/glm-5.3-flash:nitro",
            id="falls-back-to-shared-model",
        ),
    ],
)
def test_agent2_config_prefers_its_own_openrouter_model(
    monkeypatch: pytest.MonkeyPatch,
    agent2_model: str | None,
    shared_model: str,
    expected_model: str,
) -> None:
    """Agent2 的模型名优先用自己的变量，未设置时才回退到共享模型变量。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/config.py 中 Agent2 视觉模型的取值优先级：
    设置了 Agent2 专属的模型变量时以它为准；没有设置时回退到 OpenRouter 的共享模型
    变量。参数化覆盖"自有值胜出"与"缺失时回退"两个方向。

    **2. 必要性（出错时的后果）**
    现场常按项目给某个 Agent 单独指定模型（例如整站表格识别换用更擅长表格的模型）。
    若优先级写反，运维为 Agent2 指定的模型会被共享变量覆盖，识别的准确率与成本会与
    预期不符，而且现象是"配置改了没反应"，很难定位；若缺失时不回退，则所有沿用共享
    模型的部署会在识别时报"没有可用模型"。

    **3. 回归背景**
    非回归用例：该优先级由 `0c6a720 feat: 将Agent2表格识别切换到GLM5.3flash`
    （2026-09-17）随 GLM 通道一起引入。原先"回退到共享模型"由独立用例覆盖，测试质量
    审查（tests/AUDIT-tests.md）判定两者只有数据不同、已合并进本用例，故两条分支现在
    由同一个参数化用例保护。

    **4. 与其他测试的关系**
    同文件 ``test_agent2_config_reads_its_own_bedrock_max_tokens`` 保护另一个 Agent2
    专属变量的读取；``test_agent2_defaults_to_glm_vision`` 只断言默认模型名，不涉及
    环境变量优先级。tests/ 下没有其它用例覆盖这条优先级链，本用例是唯一保护。

    **5. 何时更新或删除**
    - 更新：变量改名、或引入第三级回退（如项目级模型设置）时，同步补充参数与期望；
      若缓存或校验逻辑使未设置的变量表现不同，必须把该情况也参数化进来。
    - 删除：仅当 Agent2 不再支持单独指定模型时。删前应把"Agent2 专属模型优先、共享
      变量兜底"这条约定迁移到新的配置用例。
    """

    monkeypatch.setenv("OPENROUTER_MODEL", shared_model)
    if agent2_model is None:
        monkeypatch.delenv(
            "AGENT2_OVERALL_TABLE_OPENROUTER_MODEL",
            raising=False,
        )
    else:
        monkeypatch.setenv(
            "AGENT2_OVERALL_TABLE_OPENROUTER_MODEL",
            agent2_model,
        )

    config = OverallSiteExtractionConfig.from_env("missing-agent2.env")

    assert config.openrouter_model == expected_model


def test_agent2_uses_mineru_coordinates_then_claude_vision() -> None:
    """MinerU 负责定位表格，Claude 负责按完整 schema 读表并落成结构化结果。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中"MinerU 定位 + Claude 视觉读表"这条链路的对外约定：系统规格表按 OCR 模式解析出
    表格坐标，表格区域被裁剪拼成一张图交给视觉模型；给模型的提示词必须覆盖解析器随后
    要消费的全部字段；返回的页面号、INV 清单、模块字段逐项落进结构化抽取结果，表格
    数量与坐标也一并记录。

    **2. 必要性（出错时的后果）**
    这是整站识别的读表路径之一。若提示词漏掉某个字段，模型就不会返回它，解析器只能
    得到空值，Agent4 的项目合计随之缺项；若坐标来源被换掉或裁剪错位，视觉模型看到的
    是错误区域，会给出貌似合理的错误型号与串数。两者都不会报错，只会让最终报表失准。

    **3. 回归背景**
    非回归用例：该链路由 `c24b12c Refactor Agent2 overall site extraction to use
    Claude Vision for table extraction`（2026-08-26）把整站抽取改为 Claude 视觉时
    引入，用例与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_mineru_glm_reads_tables_with_openrouter`` 是同一定位方式换用 GLM 的
    变体；``test_agent2_fails_when_mineru_returns_no_table_coordinates`` 覆盖 MinerU
    无法给出坐标的失败分支。本用例是把"提示词字段面 + 结果解析"合在一起断言的那条，
    覆盖强度最高。

    **5. 何时更新或删除**
    - 更新：JSON schema 增删字段时，必须同步更新提示词里被断言覆盖的字段集合；定位或
      裁剪方式变化时改断言表格坐标的来源与数量。
    - 删除：仅当 MinerU 定位通道整体移除时。删前应把"视觉模型必须收到覆盖解析器的
      完整字段清单"这条约定迁移到替代定位方式的新用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout(
        [100, 100, 900, 300],
        [50, 400, 450, 650],
    )
    bedrock = Mock()
    bedrock.complete_with_image.return_value = _completion(_claude_extraction())
    recognizer = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    )

    result = recognizer.recognize_page(7, _png())

    mineru.parse_file.assert_called_once_with(
        ANY,
        filename="overall-page-7.png",
        parse_method="ocr",
        formula_enable=False,
        table_enable=True,
        image_analysis=False,
        return_content_list=True,
    )
    call = bedrock.complete_with_image.call_args
    # The user prompt must name every schema field the parser consumes.
    for key in (
        "tracker_ocr_fields",
        "inv_list",
        "warnings",
        "detected_module_column_count",
        "num_str_details",
        "module_stc_dc_rating_w",
    ):
        assert key in call.args[0]
    assert isinstance(call.args[1], bytes)
    assert call.kwargs["system_prompt"].startswith("You extract structured")
    assert "temperature" not in call.kwargs
    assert result.raw["table_count"] == 2
    _assert_bboxes(
        result.raw["table_bboxes"],
        [
            [97, 68, 903, 212],
            [47, 278, 453, 457],
        ],
    )

    assert result.page_number == 7
    assert result.inv_list == ("INV1101", "inv 1102")
    assert result.inv_count == 2
    assert result.inv_rows == (
        InvOcrRow(identifier="INV1101"),
        InvOcrRow(identifier="inv 1102"),
    )
    tracker = result.tracker_ocr_fields[0]
    assert tracker.module_model.value == "ABC-620"
    assert tracker.string_count.value == "9767"
    assert tracker.num_str_details[1].count == "715"


def test_agent2_mineru_glm_reads_tables_with_openrouter() -> None:
    """mineru_glm 用 MinerU 定位、用 GLM 读表，绝不走 Bedrock。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中 mineru_glm 策略的服务商路由约定：表格坐标来自 MinerU，抽取请求发给 OpenRouter
    的 GLM 客户端；诊断信息记录的服务商是 openrouter，Bedrock 客户端一次都不应被触碰。

    **2. 必要性（出错时的后果）**
    该策略是现场在只用 OpenRouter 凭据时的选择。如果它意外把读表请求发到 Bedrock，
    调用会因缺少凭据直接失败；更糟的是在两种凭据都配置的机器上，图纸数据会被发往非
    预期的服务商。这类错误从结果上完全看不出来，只有路由断言能拦住。

    **3. 回归背景**
    非回归用例：mineru_glm 通道由 `0c6a720 feat: 将Agent2表格识别切换到GLM5.3flash`
    （2026-09-17）引入，用例与通道同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_uses_mineru_coordinates_then_claude_vision`` 覆盖同一定位方式走
    Claude 的一侧；``test_agent2_default_strategy_uses_glm_not_bedrock`` 只验证默认
    策略选到哪个客户端，不涉及 MinerU 定位组合。本用例是 mineru_glm 组合的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增 GLM 家族策略、或服务商路由规则变化时，扩展策略参数并保持"不触碰
      Bedrock"的断言。
    - 删除：仅当 GLM 通道被移除时。删前应把"MinerU 定位可与 OpenRouter 读表组合、
      且不得越界到其它服务商"这条约定迁移到新通道用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout(
        [100, 100, 900, 300],
        [50, 400, 450, 650],
    )
    glm = Mock()
    glm.complete_with_image.return_value = _completion(_claude_extraction())
    bedrock = Mock()
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=config_fixture(OverallSiteExtractionConfig, strategy="mineru_glm"),
        bedrock=bedrock,
        glm=glm,
    )

    result = recognizer.recognize_page(7, _png())

    glm.complete_with_image.assert_called()
    bedrock.complete_with_image.assert_not_called()
    bedrock.complete_with_images.assert_not_called()
    assert result.raw["vision_provider"] == "openrouter"
    assert result.inv_list == ("INV1101", "inv 1102")


def test_agent2_default_strategy_uses_glm_not_bedrock() -> None:
    """用出厂默认配置构造的识别器必须真的走 GLM，Claude 只在其被选中时启用。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中识别器的默认构造与视觉客户端选择：不传策略时按出厂默认走 GLM；把配置改成
    Claude 策略后，同一个识别器应改用 Bedrock 客户端。这条约定决定生产环境里
    "不显式配置时到底调用谁"。

    **2. 必要性（出错时的后果）**
    生产代码与工作流都可能在未注入识别器时按默认参数构造它。如果默认构造选错了视觉
    客户端，默认部署会在运行时缺少对应凭据而失败；如果策略切换不生效，运维显式改成
    Claude 也不会改变实际调用，排查时会产生"配置正确但行为不符"的错觉。

    **3. 回归背景**
    非回归用例：默认切到 GLM 由 `0c6a720 feat: 将Agent2表格识别切换到GLM5.3flash`
    （2026-09-17）完成，用例随切换引入，属于功能选型变更而非缺陷修复，没有 regression
    标记。

    **4. 何时更新或删除**
    - 更新：默认策略或客户端选择逻辑变化时，同步更新默认策略与切换后的期望客户端。
    - 删除：仅当识别器不再自带默认策略（例如策略成为必填参数）时。删前应把"缺省
      构造走 GLM、显式 Claude 走 Bedrock"这条约定迁移到新的构造用例。
    """

    mineru = Mock()
    glm = Mock()
    bedrock = Mock()
    # No explicit strategy: this exercises the shipped default.
    recognizer = Agent2OverallSiteRecognizer(mineru, bedrock=bedrock, glm=glm)

    assert recognizer.config.strategy == "yolo_glm"
    assert recognizer._vision_llm() is glm

    recognizer.config = config_fixture(OverallSiteExtractionConfig, strategy="mineru_glm")

    assert recognizer._vision_llm() is glm


def test_agent2_vision_llm_uses_agent2_model_and_shared_fallback() -> None:
    """*_glm 策略用 Agent2 主模型覆盖，兜底模型始终来自共享 OpenRouter 配置。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中识别器的视觉提供方构建：未注入 provider 时，``*_glm`` 策略用 OpenRouter 配置构造
    客户端，主模型替换为 Agent2 配置的值，兜底模型则原样保留共享配置
    （``OPENROUTER_FALLBACK_MODEL``）的值——Agent2 与 Agent3 共用同一条兜底模型。

    **2. 必要性（出错时的后果）**
    Agent2 与 Agent3 共用一条 OpenRouter 模型链。若这里把共享的兜底模型一起替换或丢弃，
    Agent2 在主模型空结果时会换到另一个（或空的）兜底模型：审核要求的"两个 Agent 共用
    GLM 兜底"失效，现场按共享变量调整兜底时整站识别不生效，而且流程不会报错，属于静默
    分叉；反之若主模型不按 Agent2 配置覆盖，遗留的整站专用模型配置也会失效。

    **3. 回归背景**
    非回归用例：Agent2 主模型覆盖由 ``e4a566f chore: indepedent openrouter model``
    （2026-09-17）引入；兜底模型改为共享由本次变更按审核意见调整（原先在 Agent2 配置里
    单独定义），本用例把 provider 构建处的"主模型覆盖 + 兜底共享"一起锁定。

    **4. 何时更新或删除**
    - 更新：provider 构建方式或模型链配置字段变化时同步修改。
    - 删除：仅当整站读表不再区分 Agent2 专用主模型或不再有共享兜底模型时；删除前应把
      "主模型可覆盖、兜底模型共享"的约定迁移到配置用例。
    """

    recognizer = Agent2OverallSiteRecognizer(
        Mock(),
        config=config_fixture(OverallSiteExtractionConfig,
            strategy="yolo_glm",
            openrouter_model="openrouter/primary",
        ),
    )
    with patch(
        "count_and_design.application.ai_statistics.info_recognition."
        "overall_site.OpenRouterLlmConfig.from_env",
        return_value=config_fixture(OpenRouterLlmConfig,
            api_key="test-key",
            model="openrouter/env-primary",
            fallback_model="openrouter/env-fallback",
        ),
    ):
        provider = recognizer._vision_llm()

    assert isinstance(provider, OpenRouterLlmProvider)
    assert provider.config.model == "openrouter/primary"
    assert provider.config.fallback_model == "openrouter/env-fallback"


@pytest.mark.parametrize("label", ["inv_tree", "tracker_table"])
def test_agent2_uses_single_confident_yolo_table_without_mineru(label: str) -> None:
    """单个高置信度检测框应被直接采用，不额外调用 MinerU 定位。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中 YOLO 主路径的约定：当模型对一张表格给出足够高的置信度时，无论它被识别为设备
    清单表还是系统规格表，都直接以该框作为识别区域，不再走 MinerU；框按配置比例外扩，
    类别标签随坐标一起保留，供界面叠加显示与人工核对。

    **2. 必要性（出错时的后果）**
    这是整体布局页最常见的情形。若明明有可信检测框仍去调用 MinerU，每张图纸都要多付
    一次 OCR 的等待与配额，批量识别会明显变慢；若反过来忽略这个框，当 MinerU 在同一
    页给不出坐标时整页就会识别失败。标签若在传递中丢失，界面叠加会显示成普通表格，
    评审人员无法判断模型把这一区域当成了哪类表。

    **3. 回归背景**
    非回归用例：YOLO 定位主路径由 `0728dde feat: integrate YOLO model for overall
    site layout detection and enhance configuration`（2026-09-11）引入，用例与实现
    同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_falls_back_to_mineru_for_low_confidence_yolo`` 覆盖置信度不足时的
    相反分支；``test_agent2_expands_narrow_inv_tree_uniformly_by_configured_ratio``
    专门覆盖窄长框的外扩；``test_agent2_keeps_plausible_weak_inv_beside_confident_tracker``
    覆盖弱框被一并保留的情形。本用例是"单框直采"这一默认路径的唯一保护。

    **5. 何时更新或删除**
    - 更新：检测类别、外扩规则或标签传播方式变化时，同步更新参数与对坐标来源、标签的
      期望；若引入新的定位方式，应在本用例中补上其优先级断言。
    - 删除：仅当 YOLO 不再是整站默认定位方式时。删前应把"高置信度检测框可直接使用、
      无需二次定位"这条约定迁移到新定位用例。
    """

    recognizer, mineru, detector, _bedrock = _yolo_recognizer(
        detections=[
            DetectionResult(
                label=label,
                confidence=0.95,
                class_id=0,
                box=BoundingBox(100, 100, 900, 300),
                source="onnxruntime:overall_schedule",
            )
        ]
    )

    result = recognizer.recognize_page(7, _png())

    detector.detect.assert_called_once_with(ANY, confidence=0.5)
    mineru.parse_file.assert_not_called()
    assert result.raw["table_bbox_source"] == "yolo"
    assert result.raw["yolo_confidence"] == pytest.approx(0.95)
    assert result.raw["yolo_labels"] == [label]
    # Each detected label reaches the overlay label list unchanged.
    assert result.raw["table_bbox_labels"] == [label]
    assert result.raw["table_count"] == 1
    _assert_bboxes(result.raw["table_bboxes"], [[89, 96, 911, 304]])
    assert result.raw["yolo_bbox_expansion_ratio"] == pytest.approx(0.01)


def test_agent2_falls_back_to_mineru_for_low_confidence_yolo() -> None:
    """置信度不足的检测框必须让位给 MinerU 定位，而不是硬用这个框。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中定位兜底的约定：当最佳检测框的置信度低于配置的接受阈值时，改用 MinerU 给出的
    表格坐标；诊断信息同时记录定位来源与该次检测的置信度，便于事后判断这一页为何走了
    兜底路径。

    **2. 必要性（出错时的后果）**
    介于"明显是表格"和"明显不是"之间的检测框，多半偏移或范围不准。若直接采用，裁给
    视觉模型的就是一块缺角或越界的区域，模型会照常返回型号与串数，错误数值进入项目
    合计却没有任何告警；若在低置信度时既不采用也不兜底，这一页会直接识别失败。两种
    后果都比多花一次 MinerU 调用严重得多。

    **3. 回归背景**
    非回归用例：YOLO 定位与兜底由 `0728dde feat: integrate YOLO model for overall
    site layout detection and enhance configuration`（2026-09-11）引入，用例与实现
    同批出现。此后兜底阈值在 `cfcb617` 与 `3e0dcaf` 中调整过，但本用例锁定的"低于
    阈值即兜底"这一行为本身不是针对已修复缺陷，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_uses_single_confident_yolo_table_without_mineru`` 覆盖阈值之上的
    采纳分支，与本用例互为对照；``test_agent2_fails_when_mineru_returns_no_table_coordinates``
    覆盖兜底也失败时的报错。本用例是"低置信度 → 兜底"这一分支的唯一保护。

    **5. 何时更新或删除**
    - 更新：兜底阈值或定位优先级变化时，同步更新构造配置与对定位来源、置信度记录的
      期望；若引入第三种定位方式，需补上它在低置信度情形的取舍。
    - 删除：仅当 MinerU 兜底被整体移除时。删前应把"检测不可信时必须换用可靠定位，
      不得硬裁"这条约定迁移到新定位用例。
    """

    recognizer, mineru, _detector, _bedrock = _yolo_recognizer(
        detections=[
            DetectionResult(
                label="inv_tree",
                confidence=0.89,
                class_id=0,
                box=BoundingBox(100, 100, 900, 300),
                source="onnxruntime:overall_schedule",
            )
        ],
        config=config_fixture(OverallSiteExtractionConfig,
            strategy="yolo_glm",
            yolo_fallback_confidence=0.9,
        ),
    )
    mineru.parse_file.return_value = _layout([100, 100, 900, 300])

    result = recognizer.recognize_page(7, _png())

    mineru.parse_file.assert_called_once()
    assert result.raw["table_bbox_source"] == "mineru"
    assert result.raw["yolo_confidence"] == pytest.approx(0.89)
    assert result.raw["table_count"] == 1


def test_agent2_keeps_plausible_weak_inv_beside_confident_tracker() -> None:
    """在高置信度规格表旁边，位置合理的弱置信度设备清单框应被一并保留。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中弱 INV 框的保留约定：当同一页已经有一个可信的系统规格表检测框，且另一个设备
    清单框置信度不高但位置与它相关、面积也合理时，应把该框一起送去识别，并把它标记为
    弱检测结果，供界面区分。

    **2. 必要性（出错时的后果）**
    设备清单表（INV 树的数据来源）在整站图纸上常常字号小、框线密，模型置信度天然偏低。
    如果一律按高阈值丢弃，这一页就只读到模块与串数，INV 清单为空，Agent3 建不出节点树、
    后续命名与匹配全部无从进行；如果反过来不做合理性筛选照单全收，又会把页面角落的
    误检小框当成清单表，产生虚假设备名。

    **3. 回归背景**
    非回归用例：弱 INV 保留规则由 `d8f1857 feat: enhance YOLO detection with weak INV
    confidence and companion ROI logic`（2026-09-14）引入，用例与实现同批出现；其中
    伴生区域逻辑后来在 `20bd619` 被移除，但"合理弱框仍然保留"这一行为由本用例继续
    锁定，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_rejects_implausible_weak_inv_without_companion_roi`` 覆盖同一规则的
    拒绝侧（框过小、位置无关）；``test_agent2_uses_single_confident_yolo_table_without_mineru``
    只覆盖单框直采。本用例是"弱框被保留并被标记"这条正向约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：弱框合理性规则、标记方式或阈值变化时，同步更新检测数据与对标签、数量、
      标记的期望。
    - 删除：仅当不再区分强/弱检测结果时。删前应把"合理弱框要保留、不可因低置信度
      丢掉 INV 来源"这条约定迁移到新的筛选用例。
    """

    recognizer, mineru, _detector, _bedrock = _yolo_recognizer(
        detections=[
            DetectionResult(
                label="tracker_table",
                confidence=0.96,
                class_id=0,
                box=BoundingBox(100, 100, 900, 300),
                source="onnxruntime:overall_schedule",
            ),
            DetectionResult(
                label="inv_tree",
                confidence=0.6,
                class_id=1,
                box=BoundingBox(50, 400, 450, 650),
                source="onnxruntime:overall_schedule",
            ),
        ]
    )

    result = recognizer.recognize_page(7, _png())

    mineru.parse_file.assert_not_called()
    assert result.raw["table_bbox_source"] == "yolo"
    assert result.raw["yolo_labels"] == ["tracker_table", "inv_tree"]
    assert result.raw["weak_yolo_labels"] == ["inv_tree"]
    assert result.raw["table_count"] == 2


def test_agent2_expands_narrow_inv_tree_uniformly_by_configured_ratio() -> None:
    """窄而高的设备清单框也要按配置比例向四周均匀外扩。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中检测框外扩的约定：外扩量按每个框自身的宽高计算，四周一致，窄长框与宽扁框同样
    适用；外扩后的坐标既决定送去识别的裁剪范围，也决定界面上叠加显示的框，两者必须
    一致。

    **2. 必要性（出错时的后果）**
    设备清单表通常是窄长的一列标识符，紧贴表框的文字与表头很容易落在检测框边界之外。
    如果外扩只对某一类尺寸生效或只向个别方向扩展，这类表在裁剪时会被切掉边缘标识符，
    INV 清单随之缺项；若送识别用的裁剪与界面叠加用的是两套坐标，评审人员看到的框与
    模型实际读到的区域不符，人工核对就失去意义。

    **3. 回归背景**
    非回归用例：外扩规则由 `3e0dcaf feat: update YOLO confidence thresholds and add
    bounding box expansion ratio`（2026-09-16）引入并随用例锁定，属于主动的策略增强，
    没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_uses_single_confident_yolo_table_without_mineru`` 在外扩后的坐标上
    只做通用校验；本用例专门用窄长框验证外扩比例按框自身尺寸、四向一致地生效。
    tests/ 下没有第二个用例覆盖窄长框的外扩行为，本用例是唯一保护。

    **5. 何时更新或删除**
    - 更新：外扩算法改为按页面尺寸或按类别区分时，同步更新检测数据与对裁剪范围的
      期望，并确认界面叠加仍与裁剪同源。
    - 删除：仅当不再对检测框做外扩时。删前应把"窄长清单表裁剪时必须留有边缘余量"
      这条约定迁移到裁剪逻辑的用例。
    """

    recognizer, mineru, _detector, _bedrock = _yolo_recognizer(
        detections=[
            DetectionResult(
                label="inv_tree",
                confidence=0.94,
                class_id=1,
                box=BoundingBox(80, 200, 160, 550),
                source="onnxruntime:overall_schedule",
            )
        ]
    )

    result = recognizer.recognize_page(7, _png())

    mineru.parse_file.assert_not_called()
    _assert_bboxes(result.raw["table_bboxes"], [[76, 194, 164, 556]])


def test_agent2_ignores_legacy_inv_row_string_counts() -> None:
    """模型即使返回按逆变器分列的组串数，Agent2 也只保留设备标识符。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中抽取结果的字段边界：整站识别只产出 INV 标识符清单，不再携带每个标识符旁的组串数
    明细；即使视觉模型沿旧格式返回了这些列，解析时也必须忽略。交给 Agent4 校验的
    payload 会把这些标识符列出来，但组串数保持空，而不是凭空填零。

    **2. 必要性（出错时的后果）**
    这些按逆变器分列的组串数已明确移出 Agent2 的职责（组串数由后续环节提供）。若旧
    字段被重新接受，Agent4 会同时拿到两套来源不一致的组串数：轻则重复计入、合计偏大，
    重则与后续环节的数据互相矛盾，评审人员无法判断该信哪一份，最终报表出现无法解释的
    差额。

    **3. 回归背景**
    行为移除类用例：按逆变器分列的组串数在 `4cae44c chore: remove string number in
    Agent2`（2026-09-17）中被移出整站抽取契约，本用例与这次调整同批出现，锁定的是
    新的字段边界，而不是某个已修复缺陷；用例没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_build_agent4_input_preserves_duplicate_module_columns`` 与
    ``test_build_agent4_input_normalizes_varied_string_type_rows`` 覆盖模块列与组串
    类型汇总；tests/test_ai_statistics_workflow.py 的 Agent4 用例覆盖校验链路整体。
    本用例是"旧组串数列必须被忽略、且不得变成 0"这条边界约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：若将来重新让 Agent2 承担某个粒度的组串数，需先更新契约与提示词，再把本
      用例改为期望新字段；不要只改断言。
    - 删除：仅当整站抽取不再产出 INV 标识符清单时。删前应把"Agent2 的 INV 行只带
      标识符、不带组串数"这条约定迁移到新的字段边界用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([0, 0, 1000, 1000])
    payload = _claude_extraction()
    payload["inv_list"] = ["PCU-11B01", "PCU-11B02"]
    payload["inv_rows"] = [
        {
            "identifier": "PCU-11B01",
            "string_counts": [
                {
                    "column_index": 1,
                    "label": "FIRST SOLAR SERIES 6 PLUS 470W STRINGS",
                    "count": "1750",
                    "source": "PCU-11B01 row",
                }
            ],
        },
    ]
    bedrock = Mock()
    bedrock.complete_with_image.return_value = _completion(payload)

    result = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    ).recognize_page(1, _png())

    assert result.inv_list == ("PCU-11B01", "PCU-11B02")
    assert result.inv_rows == (
        InvOcrRow(identifier="PCU-11B01"),
        InvOcrRow(identifier="PCU-11B02"),
    )
    assert build_agent4_validation_input((result,))["inv_string_counts"] == [
        {
            "identifier": "PCU-11B01",
            "string_counts": [],
            "total": {},
        },
        {
            "identifier": "PCU-11B02",
            "string_counts": [],
            "total": {},
        },
    ]


def test_agent2_rejects_implausible_weak_inv_without_companion_roi() -> None:
    """低置信度且位置、面积都不合理的框必须被丢弃，仅保留可信的表格。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中对弱检测结果的合理性筛选：置信度低于弱框下限、又落在页面边缘角落、面积微不足道
    的框，不参与识别，也不出现在界面叠加里；只有可信的检测框进入后续流程。

    **2. 必要性（出错时的后果）**
    图纸边缘常有图签、页码和各种零碎图形。如果这些框因"附近有可信表格"而被连带保留，
    每一个都会被裁下来交给视觉模型，模型往往会顺从地在里面"找出"设备名或数字，导致
    INV 清单混入虚假标识符、模块列凭空多出；评审人员面对来源不明的条目只能逐条猜测
    哪些是真的。

    **3. 回归背景**
    非回归用例：本用例由 `20bd619 refactor: remove companion ROI logic and update
    related tests`（2026-09-14）在移除伴生区域兜底逻辑时引入，用例名中的
    "companion_roi" 是历史说法，实际锁定的是"没有伴生区域也不再保留不合理弱框"这一
    结论；用例与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_keeps_plausible_weak_inv_beside_confident_tracker`` 覆盖同一规则的
    保留侧（位置相关、面积合理）；``test_agent2_uses_single_confident_yolo_table_without_mineru``
    不含弱框。本用例是弱框拒绝侧的唯一保护。

    **5. 何时更新或删除**
    - 更新：合理性判据（面积下限、与可信框的位置关系、弱框置信度下限）调整时，同步
      更新检测数据与对保留标签、数量、叠加标签的期望。
    - 删除：仅当不再对弱检测结果做合理性筛选时。删前应把"页面边缘的零碎误检不得进入
      识别"这条约定迁移到新的筛选用例。
    """

    recognizer, mineru, _detector, _bedrock = _yolo_recognizer(
        detections=[
            DetectionResult(
                label="tracker_table",
                confidence=0.96,
                class_id=0,
                box=BoundingBox(100, 100, 900, 300),
                source="onnxruntime:overall_schedule",
            ),
            DetectionResult(
                label="inv_tree",
                confidence=0.4,
                class_id=1,
                box=BoundingBox(990, 690, 999, 699),
                source="onnxruntime:overall_schedule",
            ),
        ]
    )

    result = recognizer.recognize_page(7, _png())

    mineru.parse_file.assert_not_called()
    assert result.raw["yolo_labels"] == ["tracker_table"]
    assert result.raw["weak_yolo_labels"] == []
    assert result.raw["table_count"] == 1
    assert result.raw["table_bbox_labels"] == ["tracker_table"]


def test_agent2_recovers_inv_from_wide_right_side_mineru_table() -> None:
    """YOLO 只找到规格表时，应从 MinerU 发现的旁侧宽表中补救 INV 清单。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中 INV 补救链路的约定：当检测到的表格读完却没有得到 INV 清单时，回退到 MinerU 找
    出未被检测框覆盖、且外形像标识符表的表格（包括位于页面右侧、跨度较宽的表格），把
    它们加入识别范围再读一次；补救成功时记录 INV 来源与状态，并保留原先已读到的规格表
    字段不被覆盖。

    **2. 必要性（出错时的后果）**
    INV 清单是后续建节点树、匹配设备名的基础。若认定"没有检测到清单表"就此收手，这一
    页的 INV 全为空，Agent3 无法建树，评审人员只能手工补录整页设备；若补救时用新结果
    整体覆盖，本来正确的模块型号与串数可能被第二轮回复改坏，等于修一个错、引入另一个。

    **3. 回归背景**
    非回归用例：INV 补救逻辑由 `d8f1857 feat: enhance YOLO detection with weak INV
    confidence and companion ROI logic`（2026-09-14）引入，用例与实现同批出现；后续
    弱框与伴生逻辑有调整，但"从 MinerU 旁侧表补救 INV"这一行为由本用例锁定，没有
    regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_does_not_use_mineru_text_when_claude_omits_inv`` 说明补救不是从 OCR
    文本里抠标识符，而是重新裁剪表格再读；``test_agent2_accepts_first_pcs_column_as_inv_tree_identifiers``
    覆盖标识符形态。本用例是"旁侧宽表补救 INV 且不动规格表"这条链路的唯一保护。

    **5. 何时更新或删除**
    - 更新：补救候选的筛选与排序规则、补救次数上限或合并策略变化时，同步更新页面
      坐标数据、补救状态与对规格表字段的期望。
    - 删除：仅当 YOLO 路径不再需要 MinerU 补救时。删前应把"检测漏掉的清单表必须
      设法补读、且补救不得覆盖已读对的规格表"这条约定迁移到新流程用例。
    """

    first = _claude_extraction()
    first["inv_list"] = []
    first["inv_count"] = 0
    recovered = _claude_extraction()
    recovered["tracker_ocr_fields"] = []
    recovered["detected_module_column_count"] = 0
    recovered["inv_list"] = ["INV1101", "INV11A02"]
    recognizer, mineru, _detector, bedrock = _yolo_recognizer(
        detections=[
            DetectionResult(
                label="tracker_table",
                confidence=0.96,
                class_id=0,
                box=BoundingBox(400, 50, 900, 300),
                source="onnxruntime:overall_schedule",
            )
        ],
        completions=[_completion(first), _completion(recovered)],
    )
    mineru.parse_file.return_value = _layout(
        [400, 70, 900, 420],
        [400, 450, 900, 850],
    )

    result = recognizer.recognize_page(17, _png())

    mineru.parse_file.assert_called_once()
    assert bedrock.complete_with_image.call_count == 2
    assert result.raw["table_bbox_source"] == "yolo+mineru"
    assert result.raw["inv_recovery"] == "recovered"
    assert result.inv_list == ("INV1101", "INV11A02")
    assert result.tracker_ocr_fields[0].module_model.value == "ABC-620"
    assert result.raw["table_count"] == 2


def test_agent2_downscales_large_pages_before_yolo() -> None:
    """超大页面在送入检测前必须等比缩小，避免检测阶段拖垮运行。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中检测前缩放的约定：当页面超出检测器可承受的边长时，按比例缩到上限以内再检测，且
    保持原始宽高比；检测得到的框随后映射回页面原始坐标系，后续裁剪仍按原始尺寸进行。

    **2. 必要性（出错时的后果）**
    整站布局图纸分辨率很高，直接交给检测模型会占用大量内存与时间，在共享界面进程里
    表现为长时间卡顿。若不做缩放，部分图纸会因超出模型输入而失败；若缩放时压扁了宽高
    比或忘记把坐标映射回原尺寸，检测框会整体错位，裁下来的区域与真实表格不符，识别
    结果看似合理却对应到错误位置。

    **3. 回归背景**
    非回归用例：检测前缩放与图像缓存由 `cfcb617 refactor: update YOLO fallback
    confidence and enhance overall site recognition workflow`（2026-09-11）引入，
    用例与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_uses_single_confident_yolo_table_without_mineru`` 使用小尺寸页面，
    不触发缩放；``test_workflow_renders_uncached_overall_pages_outside_the_gui_process``
    覆盖页面渲染阶段而非检测前缩放。本用例是"检测前等比缩放"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：检测器输入上限、缩放算法或坐标映射方式变化时，同步更新输入图像尺寸与对
      缩放后边长、宽高比的期望。
    - 删除：仅当检测不再需要缩放输入（例如模型支持任意分辨率）时。删前应把"大页面
      必须先等比缩小、坐标再映射回原图"这条约定迁移到新的检测输入用例。
    """

    seen: dict[str, tuple[int, int] | None] = {"size": None}

    def detect(image, confidence=0.25):
        seen["size"] = getattr(image, "size", None)
        return [
            DetectionResult(
                label="tracker_table",
                confidence=0.95,
                class_id=0,
                box=BoundingBox(10, 10, 100, 40),
                source="onnxruntime:overall_schedule",
            )
        ]

    recognizer, mineru, _detector, _bedrock = _yolo_recognizer(
        detect_side_effect=detect
    )

    recognizer.recognize_page(7, png_bytes(3000, 2100))

    mineru.parse_file.assert_not_called()
    size = seen["size"]
    assert size is not None
    # The 3000x2100 source is downscaled below the detector's cap, keeping
    # its aspect ratio.
    assert max(size) <= 1280
    assert size[1] / size[0] == pytest.approx(2100 / 3000, abs=0.01)


def test_agent2_rejects_non_json_claude_output_after_retry() -> None:
    """模型始终返回非 JSON 内容时，必须报错而不是当成"没有表格"。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中抽取失败的约定：视觉模型的回复无法解析成 JSON 对象时先重试一次；重试后仍不是
    合法 JSON，就抛出明确的"输出不是有效 JSON"错误，让调用方把这一页标记为识别失败。

    **2. 必要性（出错时的后果）**
    模型偶发返回解释性文字或半截内容时，若被当成空结果吞掉，用户会看到一页"成功但没有
    任何数据"的结果：模块列为空、INV 清单为空，报表合计缺项，而运行状态显示正常。错的
    是数据却没有任何提示，评审人员只能自己发现缺漏。显式失败才能触发界面上的失败提示
    与重试入口。

    **3. 回归背景**
    非回归用例：失败与重试语义由 `ad7687d feat: add bedrock_max_tokens configuration
    and enhance JSON extraction retries`（2026-09-15）强化，用例与实现同批出现，没有
    regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_retries_invalid_json_and_logs_redacted_diagnostics`` 覆盖"重试后
    成功"的一侧；``test_agent2_accepts_fenced_claude_json`` 覆盖本可解析的围栏格式；
    ``test_agent2_retries_invalid_batch_json_once`` 是批量通道的对应分支。本用例是
    "重试耗尽后必须失败"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：重试次数或错误文案变化时同步更新断言；若改为返回带告警的空结果，必须先
      确认界面会把这页标成失败，再改本用例。
    - 删除：仅当抽取不再以 JSON 作为模型输出契约时。删前应把"无法解析的模型输出必须
      显式失败、不得静默成空结果"这条约定迁移到新契约的用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([0, 0, 1000, 1000])
    bedrock = Mock()
    bedrock.complete_with_image.return_value = LlmCompletionResult(content="no json")
    recognizer = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    )

    with pytest.raises(Agent2OverallSiteError, match="not valid JSON"):
        recognizer.recognize_page(1, _png())

    assert bedrock.complete_with_image.call_count == 2


def test_agent2_retries_invalid_json_and_logs_redacted_diagnostics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """被截断的回复要带着明确的纠正指令重试，且诊断日志不得泄露图纸数据。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中重试与日志两条约定：解析失败时第二次请求必须携带"上次不是完整 JSON、请只返回
    严格 JSON"的纠正指令，并按配置的输出预算发送；记录诊断信息时只写停止原因、用量、
    结构特征（如出现过的 schema 字段名），绝不把模型原文或已识别出的设备标识符写进日志。

    **2. 必要性（出错时的后果）**
    输出被截断是长表格最常见的失败方式。若第二次请求只是重发原文，模型往往再次截断，
    用户反复失败却看不到原因。另一侧，识别内容里包含业主的设备编号等敏感信息：一旦被
    整段写入日志，日志在排障、上报和归档过程中会把图纸数据带到项目之外，这是不可接受
    的泄露。两条约定必须同时成立。

    **3. 回归背景**
    非回归用例：纠正重试与脱敏诊断由 `ad7687d feat: add bedrock_max_tokens
    configuration and enhance JSON extraction retries`（2026-09-15）引入，用例与实现
    同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_rejects_non_json_claude_output_after_retry`` 覆盖重试失败的一侧；
    ``test_agent2_retries_invalid_batch_json_once`` 覆盖批量通道的纠正重试。本用例是
    "重试提示不同 + 日志脱敏"这条组合约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：纠正提示措辞、诊断字段或脱敏范围变化时同步更新断言；新增可能含业务数据的
      字段时，必须补上"不得出现在日志里"的断言。
    - 删除：仅当抽取不再有重试或不再记录诊断时。删前应把"图纸识别内容不得进入日志"
      这条安全约定迁移到新的日志用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([0, 0, 1000, 1000])
    secret_response = (
        '{"inv_list":["CONFIDENTIAL-INV-1101"],'
        '"inv_rows":['
    )
    bedrock = Mock()
    bedrock.complete_with_image.side_effect = [
        LlmCompletionResult(
            content=secret_response,
            finish_reason="max_tokens",
            usage={
                "inputTokens": 100,
                "outputTokens": 12000,
                "totalTokens": 12100,
            },
        ),
        _completion(_claude_extraction()),
    ]
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=config_fixture(OverallSiteExtractionConfig,
            strategy="mineru_glm",
            bedrock_max_tokens=12000,
        ),
        bedrock=bedrock,
    )

    with caplog.at_level("WARNING"):
        result = recognizer.recognize_page(1, _png())

    assert result.inv_list == ("INV1101", "inv 1102")
    assert bedrock.complete_with_image.call_count == 2
    calls = bedrock.complete_with_image.call_args_list
    assert all(call.kwargs["max_completion_tokens"] == 12000 for call in calls)
    assert "CORRECTION" in calls[1].args[0]
    assert "stopReason='max_tokens'" in caplog.text
    assert "outputTokens" in caplog.text
    assert "CONFIDENTIAL-INV-1101" not in caplog.text
    assert "schema_keys" in caplog.text


def test_agent2_accepts_fenced_claude_json() -> None:
    """模型用 Markdown 代码围栏包住 JSON 时也应直接接受，不必重试。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中 JSON 解析的容错约定：回复被 ```json 之类的围栏包裹时，解析器要剥掉围栏取出真
    正的 JSON 对象并按正常结果处理，不消耗重试机会，也不因此报错。

    **2. 必要性（出错时的后果）**
    视觉模型相当常见地会给 JSON 加上围栏。若解析器只认裸 JSON，每次这样的回复都会先
    被判为失败、多花一次请求与等待，甚至两次都被围栏包裹时整页识别失败；对一个本可
    直接读取的结果反复重试，也会推高调用成本。

    **3. 回归背景**
    非回归用例：围栏解析随 Claude 视觉抽取由 `c24b12c Refactor Agent2 overall site
    extraction to use Claude Vision for table extraction`（2026-08-26）引入，用例与
    实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_rejects_non_json_claude_output_after_retry`` 覆盖真正无法解析的一侧；
    ``test_agent2_retries_invalid_json_and_logs_redacted_diagnostics`` 覆盖被截断的
    恢复。本用例是"围栏包装不算失败"这条容错约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：改由结构化输出接口约束模型、不再需要容忍围栏时，应删除本用例并确认新
      契约有对应保护；解析器支持的包装形式增加时，在本用例内参数化补充。
    - 删除：仅当解析器不再面对文本型 JSON 回复时。删前应把"带围栏的 JSON 必须可读"
      这条约定迁移到新输出契约的用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([0, 0, 1, 1])
    bedrock = Mock()
    bedrock.complete_with_image.return_value = LlmCompletionResult(
        content=f"```json\n{json.dumps(_claude_extraction())}\n```"
    )
    recognizer = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    )

    result = recognizer.recognize_page(1, _png())

    assert result.inv_list == ("INV1101", "inv 1102")
    bedrock.complete_with_image.assert_called_once()


def test_agent2_tolerates_scalar_and_list_tracker_fields() -> None:
    """模块字段无论以标量还是列表形式返回，都要被规整成可用的模块列与组串类型。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中对模型返回形态的容错：模块型号、功率、总串数可能被返回成纯字符串或数字，组串
    类型可能被返回成对象列表；这些都要被规整成模块列字段，并把项目各异的组串行标签
    归一成"<数字>-string"形式，供后续汇总使用。

    **2. 必要性（出错时的后果）**
    现场图纸对同类行的叫法五花八门（表、支架、线束等后缀各不相同），模型返回的形态也
    随之变化。若只接受某一种形态，其余图纸的模块列或组串行会被整段丢弃：项目合计缺
    行少列，而且因为其它页面可能正常，缺漏不容易被察觉，最终报表与设计清册对不上。

    **3. 回归背景**
    非回归用例：字段规整与组串类型归一由 `8b4cd56 feat: Consolidate duplicate
    overall-site pages and enhance tracker extraction logic`（2026-08-24）引入，用例
    与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_build_agent4_input_normalizes_varied_string_type_rows`` 覆盖同一归一规则在
    Agent4 汇总侧的落点；``test_agent2_retries_when_claude_drops_a_physical_module_column``
    覆盖列数缺失的补救。本用例是"模型返回形态容错"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：契约收紧为只接受规范形态时，应改用例为拒绝非规范输入；归一规则新增后缀
      形式时在本用例内补充数据行。
    - 删除：仅当解析器不再做形态容错时。删前应把"项目各异的组串行标签归一为数字-
      string"这条约定迁移到提示词或汇总层的用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([0, 0, 1000, 1000])
    payload = _claude_extraction()
    tracker = payload["tracker_ocr_fields"][0]
    tracker["module_model"] = "BYD PHK-36"
    tracker["module_stc_dc_rating_w"] = 330
    tracker["string_count"] = "5266"
    tracker["num_str"] = [
        {"num_str": "4 STRING HARNESS COUNT", "count": "1271"},
        {"num_str": "2 STRING HARNESS COUNT", "count": "91"},
    ]
    tracker["num_str_details"] = []
    bedrock = Mock()
    bedrock.complete_with_image.return_value = _completion(payload)

    result = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    ).recognize_page(
        1,
        _png(),
    )

    parsed = result.tracker_ocr_fields[0]
    assert parsed.module_model.value == "BYD PHK-36"
    assert parsed.module_stc_dc_rating_w.value == "330"
    assert parsed.string_count.value == "5266"
    assert parsed.num_str.value == (
        "4 STRING HARNESS COUNT, 2 STRING HARNESS COUNT"
    )
    assert parsed.num_str_details == (
        NumStrDetail("4 STRING HARNESS COUNT", "1271"),
        NumStrDetail("2 STRING HARNESS COUNT", "91"),
    )
    tracker_payload = build_agent4_input((result,))
    assert [row["tracker_type"] for row in tracker_payload["tracker_totals"]] == [
        "4-string",
        "2-string",
    ]


def test_agent2_retries_when_claude_drops_a_physical_module_column() -> None:
    """模型少返回一个物理模块列时，要带着上一版结果要求它重新读全。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中模块列完整性校验与纠正重试的约定：当模型自报的物理列数与实际返回的模块列数量
    不一致时，第二次请求必须带上"上一版 JSON"与完整性要求，明确指出要按物理列逐列
    重读；重试成功时以补齐后的列为准。

    **2. 必要性（出错时的后果）**
    同一张表里出现两个型号与功率完全相同的模块列是常见情形，模型很容易把它们并成一
    列。一旦合并，这一页会少一组模块与串数，项目合计随之偏小；而这种缺漏在界面上只是
    "少一行"，不比对原始图纸根本发现不了。带上上一版结果的重试能让模型明确知道少了
    哪一列，比单纯重发问题更容易纠正。

    **3. 回归背景**
    非回归用例：该重试由 `c24b12c Refactor Agent2 overall site extraction to use
    Claude Vision for table extraction`（2026-08-26）引入，完整性校验细节随后在
    `5d7186d` 中增强，但"列数不足要纠正重试"这一行为由本用例锁定，没有 regression
    标记。

    **4. 与其他测试的关系**
    ``test_agent2_tolerates_scalar_and_list_tracker_fields`` 覆盖字段形态；本用例覆盖
    列数不足的补救；``test_recognize_pages_batches_multiple_page_images_into_one_claude_call``
    覆盖批量通道。批量路径目前只对列数不足追加告警而不重读，两者是有意的差异。

    **5. 何时更新或删除**
    - 更新：完整性判据或纠正提示结构变化时，同步更新模型返回值与对提示内容的期望；
      若批量路径也改为重读，应另加用例而不是改本用例。
    - 删除：仅当不再校验模块列完整性时。删前应把"物理模块列一个都不能少、少了要
      按上一版结果纠正重读"这条约定迁移到新的校验用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([0, 0, 1000, 1000])
    incomplete = _claude_extraction()
    incomplete["detected_module_column_count"] = 2
    complete = json.loads(json.dumps(incomplete))
    second = json.loads(json.dumps(complete["tracker_ocr_fields"][0]))
    second["column_index"] = 2
    second["module_stc_dc_rating_w"]["value"] = "540W"
    second["string_count"]["value"] = "2090"
    second["num_str_details"] = [
        {"num_str": "3-STR", "count": "530", "source": None},
        {"num_str": "2-STR", "count": "250", "source": None},
    ]
    complete["tracker_ocr_fields"].append(second)
    bedrock = Mock()
    bedrock.complete_with_image.side_effect = [
        _completion(incomplete),
        _completion(complete),
    ]

    result = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    ).recognize_page(
        1,
        _png(),
    )

    assert len(result.tracker_ocr_fields) == 2
    assert result.tracker_ocr_fields[1].module_stc_dc_rating_w.value == "540W"
    assert bedrock.complete_with_image.call_count == 2
    first_prompt = bedrock.complete_with_image.call_args_list[0].args[0]
    retry_prompt = bedrock.complete_with_image.call_args_list[1].args[0]
    # The retry is a distinct prompt that feeds the previous JSON and the
    # schema keys back to the model instead of repeating the first request.
    assert retry_prompt != first_prompt
    assert json.dumps(incomplete, ensure_ascii=False) in retry_prompt
    assert "detected_module_column_count" in retry_prompt
    assert "tracker_ocr_fields" in retry_prompt


def test_agent2_accepts_numeric_and_alphanumeric_inv_identifiers() -> None:
    """纯数字、带前缀、带空格或连字符的设备标识符都要被接受并原样保留。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中 INV 标识符的接受与保留约定：数字形态、字母数字混合、带 INV 前缀、带空格或
    连字符的编号都算有效标识符；保留模型读到的原始大小写与分隔符，按表格顺序去重，
    合计行这类非设备值不计入。

    **2. 必要性（出错时的后果）**
    设备标识符是整站识别与后续节点树之间的钥匙：Agent3 依赖它与图纸、与模型返回的
    名称对齐。如果解析时擅自统一大小写、补上或去掉前缀、压掉空格，同一个设备在两处
    就会变成两个不同的名字，出现大量"匹配不上"的告警，评审人员只能手工核对；如果
    合计行被当成设备，节点树里会多出一个不存在的设备。

    **3. 回归背景**
    非回归用例：标识符接受规则由 `02976ad feat: Enhance INV identifier extraction and
    recognition process in Agent2OverallSiteRecognizer`（2026-08-24）引入，用例与实现
    同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_inv_identity_rejects_area_block_zone_labels`` 覆盖拒绝侧（地图分区标签）；
    ``test_agent2_accepts_first_pcs_column_as_inv_tree_identifiers`` 覆盖 PCS 命名的
    设备列；``test_agent2_ignores_legacy_inv_row_string_counts`` 只覆盖字段边界。
    本用例是"多种合法编号形态都要保留原样"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：现场出现新的编号规范而当前规则会误拒时，先改实现再在本用例补数据行；
      去重口径（忽略前缀与空白）变化时同步调整期望顺序与数量。
    - 删除：仅当 INV 标识符不再由本模块解析时。删前应把"合法设备编号必须原样保留、
      合计行不得进入清单"这条约定迁移到新解析用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([0, 0, 1000, 1000])
    payload = _claude_extraction()
    payload["inv_list"] = [
        "11A01",
        "INV11A02",
        "inv 11b01",
        "INV-12A03",
        "INV 1101",
        "INV11A01",
        "TOTAL",
    ]
    bedrock = Mock()
    bedrock.complete_with_image.return_value = _completion(payload)

    result = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    ).recognize_page(
        1,
        _png(),
    )

    assert result.inv_list == (
        "11A01",
        "INV11A02",
        "inv 11b01",
        "INV-12A03",
        "INV 1101",
    )
    assert result.inv_count == 5


def test_agent2_accepts_first_pcs_column_as_inv_tree_identifiers() -> None:
    """标识符列以 PCS 命名时，其中的设备编号同样要成为 INV 树的输入。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中按内容而非表头识别设备列、并接受 PCS 编号的约定：表头写成 PCS、PCS ID 或带工程
    前缀的编号（如 PCS-0001、带厂区前缀的同类编号）时，这些编号必须整体进入 INV 清单
    并保持各自写法，规格表字段不受影响，也不额外触发重读。

    **2. 必要性（出错时的后果）**
    不同设计院的汇总表表头并不统一。若实现要求表头必须是 INV，使用 PCS 命名的项目会
    得到空的 INV 清单，后续节点树无法建立，整页设备只能人工录入；若接受了编号却按
    "INV 前缀"规则改写它们，又会与图纸和后续环节的名字对不上，产生成片的匹配告警。

    **3. 回归背景**
    修复背景用例：本用例由 `7693160 feat: update INV identifier handling to preserve
    first-column PCS values and improve test coverage`（2026-08-31）引入，锁定的是
    "PCS 命名的首列编号曾被漏掉或改写"这个问题被修正后的行为。用例未叠加 regression
    标记，但该提交正是针对这一行为的修复，测试质量审查（tests/AUDIT-tests.md）还把
    另一条只差数据的用例合并进来，故它是该修复唯一的保护。

    **4. 与其他测试的关系**
    ``test_agent2_accepts_numeric_and_alphanumeric_inv_identifiers`` 覆盖编号形态的
    接受与保留；``test_agent2_does_not_use_mineru_text_when_claude_omits_inv`` 覆盖
    "不臆造清单"的一侧。本用例专指"表头非 INV 的设备列也要识别"。

    **5. 何时更新或删除**
    - 更新：设备列识别策略或表头白名单变化时，同步更新模型返回的表头与编号数据，并
      保持"PCS 编号原样保留、规格表不动"的断言。
    - 删除：仅当设备列不再由模型按内容判定时。删前应把"表头可因设计院而异，设备列
      按内容识别"这条约定迁移到新的列选择用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([0, 0, 1000, 1000])
    incorrect = _claude_extraction()
    incorrect["inv_list"] = [
        "PCS-0001",
        "PCS-0002",
        "01ED-PCS-0001",
        "01ED-PCS-0002",
    ]
    bedrock = Mock()
    bedrock.complete_with_image.return_value = _completion(incorrect)

    result = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    ).recognize_page(
        1,
        _png(),
    )

    assert result.inv_list == (
        "PCS-0001",
        "PCS-0002",
        "01ED-PCS-0001",
        "01ED-PCS-0002",
    )
    assert result.inv_count == 4
    assert result.inv_rows == (
        InvOcrRow(identifier="PCS-0001"),
        InvOcrRow(identifier="PCS-0002"),
        InvOcrRow(identifier="01ED-PCS-0001"),
        InvOcrRow(identifier="01ED-PCS-0002"),
    )
    assert result.tracker_ocr_fields[0].module_model.value == "ABC-620"
    assert bedrock.complete_with_image.call_count == 1


def test_agent2_does_not_use_mineru_text_when_claude_omits_inv() -> None:
    """视觉模型没给出 INV 清单时，不得从 OCR 文本里搜刮标识符来凑数。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    的数据来源约定：INV 清单只以视觉模型的结构化结果为准。即使 MinerU 返回的文本里
    出现了看似设备编号的片段，模型明确给出空清单时结果就必须为空，不得从文本中抽取
    补入。

    **2. 必要性（出错时的后果）**
    OCR 文本是版面的原始文字流，里面混着区域标题、图例和其它无关编号。如果拿它来
    兜底，AREA/BLOCK 之类的分区名和残缺字符串会被当成设备标识符，节点树里出现大量
    不存在的设备；更麻烦的是这些条目有一定合理性，评审人员很难逐条判断真伪，宁可为空
    也不该造假。

    **3. 回归背景**
    非回归用例：该约束随 Claude 视觉抽取由 `c24b12c Refactor Agent2 overall site
    extraction to use Claude Vision for table extraction`（2026-08-26）确立，用例与
    实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_recovers_inv_from_wide_right_side_mineru_table`` 展示 MinerU 的正
    确用法是定位表格并重新裁剪识别，而不是读它的文本；``test_inv_identity_rejects_area_block_zone_labels``
    覆盖文本中常见分区名的拒绝。本用例是"不以 OCR 文本兜底 INV"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：若将来允许从 OCR 文本提取 INV，必须先给出可核验的来源标记与本用例的替代
      断言，不能只放宽期望。
    - 删除：仅当 MinerU 不再返回文本或整站识别不再有该数据源时。删前应把"设备清单
      必须来自表格图像的结构化读取"这条约定迁移到新流程用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout(
        [0, 0, 1000, 1000],
        markdown="AREA 1 INV11A01 AREA 2 INV 11B02 INV11A01",
    )
    payload = _claude_extraction()
    payload["inv_list"] = []
    bedrock = Mock()
    bedrock.complete_with_image.return_value = _completion(payload)

    result = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    ).recognize_page(
        1,
        _png(),
    )

    assert result.inv_list == ()
    mineru.parse_file.assert_called_once()


def test_agent2_fails_when_mineru_returns_no_table_coordinates() -> None:
    """MinerU 只返回文字、给不出表格坐标时，重试到上限后必须明确报错。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中定位失败的约定：OCR 结果里没有任何带有效坐标的表格时，按配置次数重试；重试仍未
    拿到坐标，就抛出包含"没有表格坐标"信息的错误，把这一页交给失败处理。

    **2. 必要性（出错时的后果）**
    拿不到坐标就无法裁剪，也就没有任何可读的区域。若此时静默返回空结果，用户会看到
    一页"识别成功但什么都没有"的数据，报表合计缺项却不报警；评审人员只能靠人工比对
    图纸发现这页根本没被读过。明确报错才能让界面提示失败、允许重试或换策略。

    **3. 回归背景**
    非回归用例：该失败语义随 Claude 视觉抽取由 `c24b12c Refactor Agent2 overall site
    extraction to use Claude Vision for table extraction`（2026-08-26）确立，用例与
    实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_uses_mineru_coordinates_then_claude_vision`` 覆盖正常拿到坐标的一侧；
    ``test_agent2_falls_back_to_mineru_for_low_confidence_yolo`` 覆盖 YOLO 转为 MinerU
    兜底后的成功路径。本用例是"兜底也拿不到坐标时必须失败"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：重试次数或错误文案变化时同步更新断言；若改为返回带告警的空结果，必须先
      确认界面会把这页标成失败。
    - 删除：仅当不再以表格坐标作为识别前提时。删前应把"无法定位表格必须显式失败"
      这条约定迁移到新定位流程的用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = MinerUParseResult(markdown="table text")
    recognizer = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=Mock()
    )

    # Stub the retry wait; these attempts must not cost real seconds.
    with patch(
        "count_and_design.application.ai_statistics.info_recognition."
        "overall_site._sleep_with_cancellation"
    ), pytest.raises(Agent2OverallSiteError, match="no table coordinates"):
        recognizer.recognize_page(1, _png())

    assert mineru.parse_file.call_count == 3


def _field(label: str, value: str | None) -> TrackerFieldValue:
    return TrackerFieldValue(label=label, meaning="", value=value)


def _tracker(model: str | None, count: str | None) -> TrackerOcrFields:
    return TrackerOcrFields(
        module_model=_field("MODULE MODEL", model),
        module_stc_dc_rating_w=_field("POWER", "660W" if model else None),
        string_count=_field("STRING COUNT", count),
        num_str=_field("Num-STR", "2-STR" if count else None),
        num_str_details=(
            (NumStrDetail("2-STR", "10"),) if count else ()
        ),
    )


def _overall_layout_png(*, colored: bool) -> bytes:
    image = Image.new("RGB", (640, 420), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 18, 620, 400), outline="black", width=3)
    draw.rectangle(
        (35, 40, 235, 145),
        outline="black",
        fill="#d9f2ee" if colored else "#eeeeee",
        width=2,
    )
    for offset in range(0, 180, 30):
        draw.line((45 + offset, 45, 45 + offset, 140), fill="black", width=1)
    draw.rectangle(
        (285, 85, 555, 310),
        outline="black",
        fill="#b9e8de" if colored else "#dddddd",
        width=3,
    )
    draw.line((285, 195, 555, 195), fill="black", width=3)
    draw.line((420, 85, 420, 310), fill="black", width=3)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_recognize_pages_batches_multiple_page_images_into_one_claude_call() -> None:
    """多张整站布局页要合并成一次视觉请求，并保证页与图一一对应。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中批量识别的约定：一次运行的多个整体布局页共用一次视觉请求，提示词按顺序列出
    "第几张图对应第几页"，返回结果按页面号还原为逐页抽取结果，并记录本批包含的页数；
    进度按"定位"和"读取"两个阶段连续上报。

    **2. 必要性（出错时的后果）**
    整站图纸往往有十几张布局页，逐页请求会让识别时间成倍增长。若页与图的对应关系错位，
    一张页面的模块型号与串数会被记到另一页名下：数据本身看起来都正常，但每个组串的
    归属都错了，后续按页核对和节点建树全部失准，这类错配极难反向定位。

    **3. 回归背景**
    非回归用例：批量识别由 `ffa9ae8 feat: implement batch processing for overall site
    recognition with Claude integration`（2026-09-14）引入，用例与实现同批出现，没有
    regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_retries_invalid_batch_json_once`` 覆盖批量回复被截断的重试；
    ``test_recognize_pages_runs_mineru_before_claude_batch`` 覆盖批量前的定位顺序；
    ``test_recognize_pages_consolidates_duplicate_visual_versions`` 覆盖批量之后的
    去重。本用例是"页图映射与两阶段进度"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：批量上限、映射提示格式或进度口径变化时，同步更新输入页与对映射、进度序列
      的期望；若批量关闭，应另有用例覆盖逐页路径而不是删掉本用例。
    - 删除：仅当不再有批量通道时。删前应把"多页共请求且页图必须一一对应"这条约定
      迁移到逐页流程的用例。
    """

    mineru = Mock()
    detector = Mock()
    detector.detect.return_value = [
        DetectionResult(
            label="tracker_table",
            confidence=0.96,
            class_id=0,
            box=BoundingBox(80, 40, 560, 210),
            source="onnxruntime:overall_schedule",
        ),
        DetectionResult(
            label="inv_tree",
            confidence=0.88,
            class_id=1,
            box=BoundingBox(80, 230, 560, 390),
            source="onnxruntime:overall_schedule",
        ),
    ]
    page_17 = _claude_extraction()
    page_17["page_number"] = 17
    page_17["inv_list"] = ["INV1701"]
    page_18 = _claude_extraction()
    page_18["page_number"] = 18
    page_18["inv_list"] = ["INV1801"]
    bedrock = Mock()
    bedrock.complete_with_images.return_value = _completion(
        {"pages": [page_17, page_18]}
    )
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=config_fixture(OverallSiteExtractionConfig, strategy="yolo_glm"),
        bedrock=bedrock,
        overall_schedule_detector=detector,
    )
    progress: list[tuple[int, int]] = []

    results = recognizer.recognize_pages(
        {
            17: _overall_layout_png(colored=False),
            18: _overall_layout_png(colored=True),
        },
        on_progress=lambda completed, total: progress.append(
            (completed, total)
        ),
    )

    bedrock.complete_with_images.assert_called_once()
    bedrock.complete_with_image.assert_not_called()
    call = bedrock.complete_with_images.call_args
    # The batch prompt maps image order to page numbers, one image per page.
    mapping = re.findall(r"^- Image (\d+): page (\d+)$", call.args[0], re.M)
    assert mapping == [("1", "17"), ("2", "18")]
    assert len(call.args[1]) == 2
    assert [result.page_number for result in results] == [17, 18]
    assert [result.inv_list for result in results] == [
        ("INV1701",),
        ("INV1801",),
    ]
    assert all(result.raw["claude_batch_size"] == 2 for result in results)
    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    mineru.parse_file.assert_not_called()


@pytest.mark.parametrize("recovers", [True, False])
def test_agent2_retries_only_the_invalid_batch_page(recovers: bool) -> None:
    detector = Mock()
    detector.detect.return_value = [
        DetectionResult(
            label="tracker_table",
            confidence=0.96,
            class_id=0,
            box=BoundingBox(80, 40, 560, 210),
            source="onnxruntime:overall_schedule",
        ),
    ]
    good = {**_claude_extraction(), "page_number": 17, "inv_list": ["INV1701"]}
    bad = {**_claude_extraction(), "page_number": 18, "inv_list": {}}
    vision = Mock()
    vision.complete_with_images.return_value = _completion({"pages": [good, bad]})
    vision.complete_with_image.return_value = _completion(
        {**bad, "inv_list": ["INV1801"]} if recovers else bad
    )
    recognizer = Agent2OverallSiteRecognizer(
        Mock(), glm=vision, overall_schedule_detector=detector,
    )

    first_image = _overall_layout_png(colored=False)
    second_image = _overall_layout_png(colored=True)
    first, second = recognizer.recognize_pages({17: first_image, 18: second_image})

    vision.complete_with_images.assert_called_once()
    vision.complete_with_image.assert_called_once()
    assert (first.page_number, first.inv_list) == (17, ("INV1701",))
    assert second.page_number == 18
    if recovers:
        assert second.inv_list == ("INV1801",)
        assert second.raw.get("extraction_status") != "failed"
    else:
        assert second.raw["extraction_status"] == "failed"
        assert "Page 18" in second.warnings[0]
        assert "inv_list" in second.warnings[0]
        assert second.tracker_ocr_fields == ()
        assert second.inv_list == ()


def test_agent2_single_page_uses_fallback_for_invalid_fields() -> None:
    def response(payload):
        result = Mock(status_code=200)
        result.json.return_value = {
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }
        return result

    good = _claude_extraction()
    bad = {**good, "inv_list": {}}
    provider = OpenRouterLlmProvider(config_fixture(OpenRouterLlmConfig, api_key="test-key"))
    recognizer = Agent2OverallSiteRecognizer(Mock(), glm=provider)

    with patch(
        "count_and_design.application.ai.llm.providers.openrouter_runtime.httpx.AsyncClient.post",
        side_effect=[response(bad), response(good)],
    ) as post:
        assert recognizer._extract(_overall_layout_png(colored=False)) == good

    assert [call.kwargs["json"]["model"] for call in post.call_args_list] == [
        provider.config.model, provider.config.fallback_model,
    ]


def test_agent2_retries_invalid_batch_json_once() -> None:
    """批量回复被截断时，先带纠正指令重试一次，成功后正常还原各页结果。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中批量解析失败的约定：批量信封不是合法 JSON 时，第二次请求携带"上次不是完整
    JSON"的纠正指令，并沿用同一份输出预算；重试成功后仍按批内页序还原逐页结果。

    **2. 必要性（出错时的后果）**
    批量请求要在一份回复里装下多页数据，比单页更容易撞上输出上限而被截断。若不做
    纠正重试，一次截断就会让整批页面识别失败，用户重跑仍可能撞上同样的上限；若重试时
    忘了带预算或改变页序，又可能得到内容不全或页序错乱的结果。

    **3. 回归背景**
    非回归用例：批量重试由 `ad7687d feat: add bedrock_max_tokens configuration and
    enhance JSON extraction retries`（2026-09-15）引入，用例与实现同批出现，没有
    regression 标记。

    **4. 与其他测试的关系**
    ``test_recognize_pages_batches_multiple_page_images_into_one_claude_call`` 覆盖
    批量成功路径与页图映射；``test_agent2_retries_invalid_json_and_logs_redacted_diagnostics``
    是单页通道的对应分支。本用例是"批量截断可纠正恢复"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：批量信封格式、重试次数或纠正提示变化时，同步更新模型返回值与对提示内容的
      期望。
    - 删除：仅当批量通道整体移除时。删前应把"批量截断要带纠正指令重试"这条约定迁移
      到新的批量或单页流程用例。
    """

    mineru = Mock()
    detector = Mock()
    detector.detect.return_value = [
        DetectionResult(
            label="tracker_table",
            confidence=0.96,
            class_id=0,
            box=BoundingBox(80, 40, 560, 210),
            source="onnxruntime:overall_schedule",
        )
    ]
    page_17 = _claude_extraction()
    page_17["page_number"] = 17
    page_17["inv_list"] = ["INV1701"]
    page_18 = _claude_extraction()
    page_18["page_number"] = 18
    page_18["inv_list"] = ["INV1801"]
    bedrock = Mock()
    bedrock.complete_with_images.side_effect = [
        LlmCompletionResult(
            content='{"pages":[',
            finish_reason="max_tokens",
        ),
        _completion({"pages": [page_17, page_18]}),
    ]
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=config_fixture(OverallSiteExtractionConfig,
            strategy="yolo_glm",
            bedrock_max_tokens=10000,
        ),
        bedrock=bedrock,
        overall_schedule_detector=detector,
    )

    results = recognizer.recognize_pages(
        {
            17: _overall_layout_png(colored=False),
            18: _overall_layout_png(colored=True),
        }
    )

    assert [result.page_number for result in results] == [17, 18]
    assert bedrock.complete_with_images.call_count == 2
    calls = bedrock.complete_with_images.call_args_list
    assert all(call.kwargs["max_completion_tokens"] == 10000 for call in calls)
    assert "CORRECTION" in calls[1].args[0]


def test_recognize_pages_runs_mineru_before_claude_batch() -> None:
    """MinerU 定位要在批量读取之前完成，全部页定位完再合并成一次读取。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中多页处理顺序的约定：选择 MinerU 定位时，先逐页解析出表格坐标并裁剪，等所有页的
    定位都完成后，再对全部页发起一次视觉读取；页序保持稳定地还原为逐页结果。

    **2. 必要性（出错时的后果）**
    顺序错乱会破坏批量识别的前提：裁剪图还没准备齐就发请求，模型拿不到对应页的图像；
    若为了"边定位边读取"而退回逐页请求，多页图纸的等待时间与调用成本都会成倍增加，
    批量优化形同虚设。

    **3. 回归背景**
    非回归用例：先定位后批量读取的流程由 `6b87a5c refactor: streamline overall site
    recognition process with new page preparation and extraction methods`（2026-09-14）
    重构形成，用例与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_recognize_pages_batches_multiple_page_images_into_one_claude_call`` 覆盖
    YOLO 定位下的批量识别；本用例覆盖 MinerU 定位下的同一批量流程与先后顺序。两者在
    定位方式上互补，但都保护"多页共一次读取"。

    **5. 何时更新或删除**
    - 更新：改为并行定位、或批量与定位交错执行时，同步改用例对顺序的观测方式，并保证
      仍能验证"读取前裁剪已就绪"。
    - 删除：仅当不再有"先定位后读取"的两阶段结构时。删前应把"多页识别必须先完成
      定位再统一读取"这条约定迁移到新流程用例。
    """

    mineru = Mock()
    mineru.parse_file.return_value = _layout([100, 100, 900, 900])
    page_17 = _claude_extraction()
    page_17["page_number"] = 17
    page_17["inv_list"] = ["INV1701"]
    page_18 = _claude_extraction()
    page_18["page_number"] = 18
    page_18["inv_list"] = ["INV1801"]
    bedrock = Mock()
    order: list[str] = []

    def _mineru_parse(*_args, **_kwargs):
        order.append("mineru")
        return _layout([100, 100, 900, 900])

    def _claude_batch(*_args, **_kwargs):
        order.append("claude")
        return _completion({"pages": [page_17, page_18]})

    mineru.parse_file.side_effect = _mineru_parse
    bedrock.complete_with_images.side_effect = _claude_batch
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=config_fixture(OverallSiteExtractionConfig, strategy="mineru_glm"),
        bedrock=bedrock,
    )

    results = recognizer.recognize_pages(
        {
            17: _overall_layout_png(colored=False),
            18: _overall_layout_png(colored=True),
        }
    )

    assert mineru.parse_file.call_count == 2
    bedrock.complete_with_images.assert_called_once()
    bedrock.complete_with_image.assert_not_called()
    assert order == ["mineru", "mineru", "claude"]
    assert [result.page_number for result in results] == [17, 18]


def test_recognize_pages_keeps_other_pages_when_mineru_location_fails() -> None:
    mineru = Mock()
    mineru.parse_file.return_value = _layout([100, 100, 900, 900])
    bedrock = Mock()
    payload = _claude_extraction()
    payload["inv_list"] = ["INV14"]
    bedrock.complete_with_image.return_value = _completion(payload)
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=config_fixture(OverallSiteExtractionConfig, strategy="mineru_glm", batch_claude_enabled=False),
        bedrock=bedrock,
    )
    run_mineru = recognizer._run_mineru

    def locate_page(number, image, **kwargs):
        if number == 2:
            raise Agent2OverallSiteError("MinerU returned no table coordinates.")
        return run_mineru(number, image, **kwargs)

    partial = Mock()
    image = _overall_layout_png(colored=False)
    with patch.object(recognizer, "_run_mineru", side_effect=locate_page):
        failed, successful = recognizer.recognize_pages({2: image, 14: image}, on_partial=partial)

    assert failed.page_number == 2
    assert failed.raw["extraction_status"] == "failed"
    assert "Page 2" in failed.warnings[0]
    assert "MinerU returned no table coordinates" in failed.warnings[0]
    assert successful.page_number == 14
    assert successful.inv_list == ("INV14",)
    partial.assert_called_with((failed, successful))


def test_recognize_pages_consolidates_duplicate_visual_versions() -> None:
    """同一张整体布局图的多个版本要合并为一份结果，避免重复计入。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中重复页合并的约定：当多页的 INV 集合高度重叠时，判定为同一张图的不同视觉版本，
    只保留一份抽取结果——保留字段更完整、INV 更多的版本作为代表，把各版本的 INV 按
    顺序去重合并，并记录被合并的原始页码；下游的模块列数量不应因此翻倍。

    **2. 必要性（出错时的后果）**
    实际图纸集里同一张整体布局图常以黑白、彩版或修订版重复出现。若不合并，同一批模块
    会被重复列成两列甚至三列，Agent4 的项目合计随之成倍偏大，最终清册数量严重失真；
    合并若保留错版本，则会丢掉字段更全的那一版读数。

    **3. 回归背景**
    非回归用例：重复页合并由 `8b4cd56 feat: Consolidate duplicate overall-site pages
    and enhance tracker extraction logic`（2026-08-24）引入，用例与实现同批出现，没有
    regression 标记。

    **4. 与其他测试的关系**
    ``test_recognize_pages_consolidates_duplicate_layouts_when_inv_is_empty`` 覆盖 INV
    为空时改按版面指纹合并；``test_recognize_pages_keeps_distinct_overall_scopes_separate``
    覆盖不该合并的一侧（INV 范围不同）。三者分别覆盖"按 INV 合并""按版面合并""拒绝
    合并"。

    **5. 何时更新或删除**
    - 更新：重复判定阈值、代表页挑选规则或合并后记录方式变化时，同步更新输入结果与对
      代表页、合并清单、下游列数的期望。
    - 删除：仅当不再对整体布局页去重时。删前应把"同一张图的多个版本只能计入一次"
      这条约定迁移到新的去重用例。
    """

    page_12 = OverallSiteExtraction(
        page_number=12,
        tracker_ocr_fields=(_tracker(None, None),),
        inv_list=("INV 1101", "INV 1102", "INV 1103"),
        inv_count=3,
        raw={"table_bboxes": [[20, 30, 40, 50]]},
    )
    page_13 = OverallSiteExtraction(
        page_number=13,
        tracker_ocr_fields=(_tracker("TRINA", "100"),),
        inv_list=("INV1101", "INV1102", "INV1103", "INV1104"),
        inv_count=4,
        raw={"table_bboxes": [[60, 70, 80, 90]], "table_bbox_labels": ["tracker_table"]},
    )
    recognizer = Agent2OverallSiteRecognizer(Mock(), bedrock=Mock())

    with patch.object(recognizer, "_prepare_all_overall_pages", return_value=[]):
        with patch.object(
            recognizer,
            "_extract_prepared_pages",
            return_value=[page_12, page_13],
        ):
            results = recognizer.recognize_pages({12: b"bw", 13: b"color"})

    assert len(results) == 1
    assert results[0].page_number == 13
    assert results[0].tracker_ocr_fields == page_13.tracker_ocr_fields
    assert results[0].inv_list == (
        "INV1101",
        "INV1102",
        "INV1103",
        "INV1104",
    )
    assert results[0].raw["consolidated_page_numbers"] == (12, 13)
    assert results[0].raw["table_overlays_by_page"] == {
        "12": {"table_bboxes": [[20, 30, 40, 50]], "table_bbox_labels": []},
        "13": {"table_bboxes": [[60, 70, 80, 90]], "table_bbox_labels": ["tracker_table"]},
    }
    assert len(build_agent4_input(results)["module_columns"]) == 1


def test_recognize_pages_consolidates_duplicate_layouts_when_inv_is_empty() -> None:
    """拿不到 INV 清单时，按版面指纹判断重复页；空白页则不参与合并。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中重复页合并的补充判据：当页面没有可用的 INV 清单、但模块与组串读数完全一致时，
    再用版面的视觉指纹判断是否为同一张图；指纹高度相似的重复页合并为一份结果，而完全
    空白、提不出指纹的页面各自独立，不能被并到一起。

    **2. 必要性（出错时的后果）**
    有些整体布局图本身不含 INV 清单，只有系统规格表。若此时只能靠 INV 判断重复，这类
    重复页永远不会被合并，模块列被重复统计，项目合计偏大；反过来若把空白页也当作
    "版面相同"合并，不同页面的模块列会被错误地串成一个范围，结果同样不可信。

    **3. 回归背景**
    非回归用例：指纹合并与列处理增强由 `5d7186d feat: Enhance tracker column handling
    and add retry logic for incomplete columns`（2026-08-24）引入，用例与实现同批出现，
    没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_recognize_pages_consolidates_duplicate_visual_versions`` 覆盖按 INV 合并的
    主路径；本用例覆盖无 INV 时的指纹兜底与空白页不合并；``test_recognize_pages_keeps_distinct_overall_scopes_separate``
    覆盖拒绝合并。三者的判据与后果各不相同。

    **5. 何时更新或删除**
    - 更新：指纹算法、相似度阈值或空白页判定变化时，同步更新输入图像与对合并结果的
      期望；新增"提不出指纹"的页面类型时补充断言。
    - 删除：仅当不再做版面指纹比对时。删前应把"无 INV 的重复布局图也必须去重、空白
      页不得被并入"这条约定迁移到新的去重用例。
    """

    tracker = _tracker("JINKO", "13795")
    page_16 = OverallSiteExtraction(
        page_number=16,
        tracker_ocr_fields=(tracker,),
    )
    page_17 = OverallSiteExtraction(
        page_number=17,
        tracker_ocr_fields=(tracker,),
    )
    recognizer = Agent2OverallSiteRecognizer(Mock(), bedrock=Mock())
    layout_png = _overall_layout_png(colored=False)

    def _consolidate(page_images):
        # The vision stages are stubbed: this test isolates the
        # post-extraction consolidation, which fingerprints page images.
        with patch.object(
            recognizer, "_prepare_all_overall_pages", return_value=[]
        ):
            with patch.object(
                recognizer,
                "_extract_prepared_pages",
                return_value=[page_16, page_17],
            ):
                return recognizer.recognize_pages(page_images)

    # Two identical rendered layouts merge even though INV is empty.
    results = _consolidate({16: layout_png, 17: layout_png})
    assert len(results) == 1
    assert results[0].raw["consolidated_page_numbers"] == (16, 17)
    assert len(build_agent4_input(results)["module_columns"]) == 1

    # A blank page has no layout fingerprint, so it stays a separate scope.
    distinct = _consolidate({16: layout_png, 17: png_bytes(640, 420)})
    assert [result.page_number for result in distinct] == [16, 17]


def test_recognize_pages_keeps_distinct_overall_scopes_separate() -> None:
    """INV 范围不同的整站页面必须各自保留，不能被误并成一份。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中合并判定的边界：当两页的设备清单几乎没有交集时，它们属于不同的整站范围，必须
    分别保留为独立结果，且不得带上"已合并页码"的标记。

    **2. 必要性（出错时的后果）**
    一个大型项目可能有多张整体布局图，各自覆盖不同的设备。若把它们误判为重复版本，
    其中一页的模块与组串会被丢掉或被并进另一页的范围，Agent4 的项目合计缺项，且界面
    上只显示合并后的页码，评审人员无法从结果里看出少了一张图的设备，误差被完全掩盖。

    **3. 回归背景**
    非回归用例：该边界随重复页合并功能由 `8b4cd56 feat: Consolidate duplicate
    overall-site pages and enhance tracker extraction logic`（2026-08-24）一起引入，
    用例与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_recognize_pages_consolidates_duplicate_visual_versions`` 与
    ``test_recognize_pages_consolidates_duplicate_layouts_when_inv_is_empty`` 覆盖
    应合并的两种情形；本用例覆盖不应合并的对照面。三者共同定义合并的适用边界。

    **5. 何时更新或删除**
    - 更新：合并判据放宽或收紧时，用具有部分重叠的页面数据在本用例中补上边界情形，
      确保"不同范围不被误并"仍然成立。
    - 删除：仅当不再对整体布局页做合并时。删前应把"设备范围不同的页面必须独立保留"
      这条约定迁移到新的识别流程用例。
    """

    page_12 = OverallSiteExtraction(
        page_number=12,
        inv_list=("INV1101", "INV1102"),
        inv_count=2,
    )
    page_13 = OverallSiteExtraction(
        page_number=13,
        inv_list=("INV1401", "INV1402"),
        inv_count=2,
    )
    recognizer = Agent2OverallSiteRecognizer(Mock(), bedrock=Mock())

    # The vision stages are stubbed so this test isolates consolidation; the
    # assertions below check that different INV scopes survive uncollapsed.
    with patch.object(recognizer, "_prepare_all_overall_pages", return_value=[]):
        with patch.object(
            recognizer,
            "_extract_prepared_pages",
            return_value=[page_12, page_13],
        ):
            results = recognizer.recognize_pages({12: b"first", 13: b"second"})

    assert [result.page_number for result in results] == [12, 13]
    assert [result.inv_list for result in results] == [
        ("INV1101", "INV1102"),
        ("INV1401", "INV1402"),
    ]
    assert all(
        "consolidated_page_numbers" not in result.raw for result in results
    )


def test_build_agent4_input_preserves_duplicate_module_columns() -> None:
    """model 与功率完全相同的物理模块列也要各自成列，统计按列归属。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中交给 Agent4 的汇总结构：每个物理模块列获得独立的列标识，即使型号与功率看起来
    一模一样；组串类型按列汇总，形成列级组串数、项目串数合计与总跟踪器数；序列化给
    Agent4 的 JSON 与内存结构一致；给校验环节的载荷则改按功率归并同名功率的计数。

    **2. 必要性（出错时的后果）**
    大项目常在同一张表里并列多个同型号模块列，各自的组串数不同。若因为型号相同就合并
    成一列，其中几列的组串会被漏计，报表的项目总量偏小；若界面按列评审而汇总按功率
    归并，两者口径不一致也会让评审人员无法把汇总数追回到具体某一列。

    **3. 回归背景**
    非回归用例：模块列标识与汇总结构由 `ab462cc feat: Enhance overall site extraction
    with improved module handling and UI updates`（2026-08-19）引入，用例与实现同批
    出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_build_agent4_input_uses_empty_objects_for_missing_values`` 覆盖缺失值的表示；
    ``test_build_agent4_input_normalizes_varied_string_type_rows`` 覆盖组串类型归一；
    tests/test_ai_statistics_workflow.py 的 Agent4 用例覆盖汇总载荷进入报表的链路。
    本用例是"物理列不合并"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：列标识规则、汇总字段或校验载荷口径变化时，同步更新期望结构；若产品决定
      按功率合并模块列，必须先确认界面评审口径同步调整，再改用例。
    - 删除：仅当不再生成 Agent4 汇总载荷时。删前应把"相同型号的物理模块列必须分别
      统计"这条约定迁移到新的汇总用例。
    """

    extraction = OverallSiteExtraction(
        page_number=1,
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=_field("MODULE MODEL", "First Solar Series 6+"),
                module_stc_dc_rating_w=_field("POWER", "460W"),
                string_count=_field("STRING COUNT", "21,344"),
                num_str=_field("Num-STR", "18-STR, 14-STR, 10-STR"),
                num_str_details=(
                    NumStrDetail("18-STR", "679"),
                    NumStrDetail("14-STR", "498"),
                    NumStrDetail("10-STR", "215"),
                ),
            ),
            TrackerOcrFields(
                module_model=_field("MODULE MODEL", "First Solar Series 6+"),
                module_stc_dc_rating_w=_field("POWER", "460W"),
                string_count=_field("STRING COUNT", "11616"),
                num_str=_field("Num-STR", "18-STR, 14-STR, 10-STR"),
                num_str_details=(
                    NumStrDetail("18-STR", "401"),
                    NumStrDetail("14-STR", "137"),
                    NumStrDetail("10-STR", "248"),
                ),
            ),
            TrackerOcrFields(
                module_model=_field("MODULE MODEL", "TRINA"),
                module_stc_dc_rating_w=_field("POWER", "395W"),
                string_count=_field("STRING COUNT", "533"),
                num_str=_field("Num-STR", "3-STR, 2-STR"),
                num_str_details=(
                    NumStrDetail("3-STR", "145"),
                    NumStrDetail("2-STR", "49"),
                ),
            ),
        ),
    )

    payload = build_agent4_input((extraction,))

    assert payload == {
        "module_columns": [
            {
                "column_id": "module_1",
                "module_stc_dc_rating_w": "460W",
                "module_model": "First Solar Series 6+",
                "string_count": 21344,
                "tracker_count": 1392,
            },
            {
                "column_id": "module_2",
                "module_stc_dc_rating_w": "460W",
                "module_model": "First Solar Series 6+",
                "string_count": 11616,
                "tracker_count": 786,
            },
            {
                "column_id": "module_3",
                "module_stc_dc_rating_w": "395W",
                "module_model": "TRINA",
                "string_count": 533,
                "tracker_count": 194,
            },
        ],
        "string_count_total": 33493,
        "tracker_totals": [
            {
                "tracker_type": "18-string",
                "module_counts": {
                    "module_1": 679,
                    "module_2": 401,
                    "module_3": {},
                },
                "total": 1080,
            },
            {
                "tracker_type": "14-string",
                "module_counts": {
                    "module_1": 498,
                    "module_2": 137,
                    "module_3": {},
                },
                "total": 635,
            },
            {
                "tracker_type": "10-string",
                "module_counts": {
                    "module_1": 215,
                    "module_2": 248,
                    "module_3": {},
                },
                "total": 463,
            },
            {
                "tracker_type": "3-string",
                "module_counts": {
                    "module_1": {},
                    "module_2": {},
                    "module_3": 145,
                },
                "total": 145,
            },
            {
                "tracker_type": "2-string",
                "module_counts": {
                    "module_1": {},
                    "module_2": {},
                    "module_3": 49,
                },
                "total": 49,
            },
        ],
        "grand_total": 2372,
    }
    assert json.loads(build_agent4_json((extraction,))) == payload

    assert build_agent4_validation_input((extraction,)) == {
        "tracker_totals": [
            {
                "tracker_type": "18-string",
                "power_counts": {"460W": 1080},
                "total": 1080,
            },
            {
                "tracker_type": "14-string",
                "power_counts": {"460W": 635},
                "total": 635,
            },
            {
                "tracker_type": "10-string",
                "power_counts": {"460W": 463},
                "total": 463,
            },
            {
                "tracker_type": "3-string",
                "power_counts": {"395W": 145},
                "total": 145,
            },
            {
                "tracker_type": "2-string",
                "power_counts": {"395W": 49},
                "total": 49,
            },
        ],
        "grand_total": 2372,
        "inv_string_counts": [],
    }


def test_build_agent4_input_uses_empty_objects_for_missing_values() -> None:
    """读不到的值必须以空对象表示，绝不能当作 0 写进汇总。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中缺失值语义的约定：模块列中读不到的字段、没有组串行时的合计，都用空对象表示；
    没有可信计数时不产出数字型合计，也不会给模块列填一个看似成立的跟踪器数。

    **2. 必要性（出错时的后果）**
    空值与零在业务上是两回事：读不到可能是图纸遮挡或识别失败，而零意味着"确认没有"。
    若缺失被写成 0，报表会给出确定但错误的数量结论，评审人员据此认为该模块确实没有
    组串，漏掉整整一列设备；下游按 0 参与合计时还会掩盖真正的问题来源。

    **3. 回归背景**
    非回归用例：该表示法随整站结果的展示与汇总由 `fa9c662 Refactor InfoRecognitionPage
    and enhance UI components`（2026-08-18）引入，用例与实现同批出现，没有 regression
    标记。

    **4. 与其他测试的关系**
    ``test_build_agent4_input_preserves_duplicate_module_columns`` 覆盖有值时的正常
    汇总；``test_agent2_ignores_legacy_inv_row_string_counts`` 也检查缺失组串数不得
    变成 0，但那是 INV 行层面；本用例覆盖模块列与总合计层面的空值语义。

    **5. 何时更新或删除**
    - 更新：缺省值表示改为 null 或省略字段时，同步更新期望结构，并确认界面与 Agent4
      仍能区分"未知"与"零"。
    - 删除：仅当汇总载荷不再区分缺失与零时。删前应把"未知数量不得写成 0"这条约定
      迁移到新的汇总用例。
    """

    extraction = OverallSiteExtraction(
        page_number=1,
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=_field("MODULE MODEL", None),
                module_stc_dc_rating_w=_field("POWER", None),
                string_count=_field("STRING COUNT", None),
                num_str=_field("Num-STR", None),
            ),
        ),
    )

    assert build_agent4_input((extraction,)) == {
        "module_columns": [
            {
                "column_id": "module_1",
                "module_stc_dc_rating_w": {},
                "module_model": {},
                "string_count": {},
                "tracker_count": {},
            }
        ],
        "string_count_total": {},
        "tracker_totals": [],
        "grand_total": {},
    }


def test_build_agent4_input_normalizes_varied_string_type_rows() -> None:
    """项目各异的组串行叫法都要归到统一的"数字-string"类型上。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中组串类型归一与汇总的约定：无论图纸上写成什么后缀（表、线束、支架等），只要行首
    是数字加 STR/STRING，就归为同一种"N-string"跟踪器类型，其计数进入该类型合计与
    项目总合计。

    **2. 必要性（出错时的后果）**
    不同设计院对同一类跟踪器的叫法不同。若归一规则只认某一种后缀，写着其它后缀的组串
    行会被当成未知类型丢弃或另立一类：项目合计漏掉这些组串，报表数量偏小；若按原样
    各立一类，同一种跟踪器在汇总里被拆成多项，评审人员也无法把它与设计清册对齐。

    **3. 回归背景**
    非回归用例：组串类型归一由 `8b4cd56 feat: Consolidate duplicate overall-site
    pages and enhance tracker extraction logic`（2026-08-24）引入，用例与实现同批
    出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_tolerates_scalar_and_list_tracker_fields`` 覆盖同一归一规则在解析侧
    的落点；``test_build_agent4_input_preserves_duplicate_module_columns`` 覆盖列级
    汇总结构。本用例专门覆盖"多种叫法归为一类"及其对合计的影响。

    **5. 何时更新或删除**
    - 更新：归一正则或新增可识别的行命名方式时，在本用例补充数据行并调整期望合计。
    - 删除：仅当组串类型不再需要归一（例如绘图标准统一命名）时。删前应把"行首数字
      决定跟踪器类型、后缀不影响归类"这条约定迁移到新的汇总用例。
    """

    extraction = OverallSiteExtraction(
        page_number=1,
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=_field("MODULE MODEL", "BYD PHK-36"),
                module_stc_dc_rating_w=_field("POWER", "330W"),
                string_count=_field("STRING COUNT", "5266"),
                num_str=_field(
                    "Num-STR",
                    "4 STRING TABLE, 2 STRING HARNESS COUNT",
                ),
                num_str_details=(
                    NumStrDetail("4 STRING TABLE", "1271"),
                    NumStrDetail("2 STRING HARNESS COUNT", "91"),
                ),
            ),
        ),
    )

    payload = build_agent4_input((extraction,))

    assert payload["tracker_totals"] == [
        {
            "tracker_type": "4-string",
            "module_counts": {"module_1": 1271},
            "total": 1271,
        },
        {
            "tracker_type": "2-string",
            "module_counts": {"module_1": 91},
            "total": 91,
        },
    ]
    assert payload["grand_total"] == 1362


def test_agent2_retries_mineru_and_reports_two_stage_progress() -> None:
    """MinerU 的瞬时故障要重试，整站识别的进度要按定位与读取两阶段上报。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中定位重试与进度上报的约定：MinerU 因连接被重置等原因失败时按配置次数重试，成功后
    继续识别；无论单页还是多页，进度都按"定位"与"读取"两个阶段推进，界面进度条因此
    能反映真实阶段而不是长时间停在原处。

    **2. 必要性（出错时的后果）**
    OCR 服务偶发断连很常见。若一次失败就整页报错，用户需要反复手工重跑，长图纸集几乎
    无法一次跑完；若进度不按阶段上报，用户在等待读取若干页时会以为程序卡死而取消，
    重来一次又要重新付出定位成本。

    **3. 回归背景**
    非回归用例：重试与两阶段进度由 `2a231b5 feat: Enhance Agent2 overall site
    recognition with progress tracking and improved error handling`（2026-08-17）引入，
    用例与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_fails_when_mineru_returns_no_table_coordinates`` 覆盖重试耗尽后的
    失败；``test_recognize_pages_batches_multiple_page_images_into_one_claude_call``
    覆盖多页批量的阶段进度。本用例是"定位瞬时故障可恢复"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：重试次数、退避策略或进度阶段划分变化时，同步更新模型侧效应与对进度序列的
      期望。
    - 删除：仅当定位不再重试或进度不再分阶段时。删前应把"瞬时故障要重试、进度要如实
      反映阶段"这条约定迁移到新的调度用例。
    """

    mineru = Mock()
    mineru.parse_file.side_effect = [
        ConnectionResetError(10054, "reset"),
        _layout([0, 0, 1000, 1000]),
    ]
    bedrock = Mock()
    bedrock.complete_with_image.return_value = _completion(_claude_extraction())
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=_mineru_config(mineru_max_attempts=3),
        bedrock=bedrock,
    )
    progress = []

    # Stub the retry wait; these attempts must not cost real seconds.
    with patch(
        "count_and_design.application.ai_statistics.info_recognition."
        "overall_site._sleep_with_cancellation"
    ):
        recognizer.recognize_page(
            1,
            _png(),
            on_progress=lambda completed, total: progress.append(
                (completed, total)
            ),
        )

    assert mineru.parse_file.call_count == 2
    assert progress == [(1, 2), (2, 2)]


def test_agent2_cancels_after_mineru_before_bedrock() -> None:
    """用户在定位完成后取消时，不得再发起任何视觉读取请求。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中协作取消的检查点约定：定位阶段结束后、送入视觉模型之前必须重新检查取消标志；
    一旦收到取消请求，立即停止并抛出取消异常，不再产生新的服务调用。

    **2. 必要性（出错时的后果）**
    用户取消往往是因为挑错了图纸或想先处理别的事。如果取消后仍把表格送去读取，这一次
    请求既不会改善结果（结果会被丢弃），又会产生真实费用与等待，还会占用共享的视觉
    服务配额；取消按钮给人的印象也会变成"点了没用"。

    **3. 回归背景**
    非回归用例：取消支持由 `127275c feat: implement cancellation handling for Agent2
    processes and update related classes`（2026-09-07）引入，用例与实现同批出现，没有
    regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_cancels_during_mineru_retry_wait`` 覆盖重试等待期间的取消；
    ``test_agent2_cancel_does_not_wait_for_blocking_mineru_call`` 覆盖阻塞调用期间的
    取消。三者分别覆盖阶段之间、等待期间与调用期间，缺一不可。

    **5. 何时更新或删除**
    - 更新：新增识别阶段或调整取消检查点时，确保每个阶段边界都有对应断言。
    - 删除：仅当识别不再支持用户取消时。删前应把"取消后不得再产生模型调用"这条约定
      迁移到新的任务控制用例。
    """

    cancelled = False
    mineru = Mock()

    def finish_mineru(*_args, **_kwargs):
        nonlocal cancelled
        cancelled = True
        return _layout([0, 0, 1000, 1000])

    mineru.parse_file.side_effect = finish_mineru
    bedrock = Mock()
    recognizer = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=bedrock
    )

    with pytest.raises(Agent2Cancelled):
        recognizer.recognize_page(
            1,
            _png(),
            is_cancelled=lambda: cancelled,
        )

    bedrock.complete_with_image.assert_not_called()


def test_agent2_cancel_does_not_wait_for_blocking_mineru_call() -> None:
    """MinerU 调用阻塞期间取消，也必须立刻返回，而不是等这次调用结束。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中取消响应的约定：视觉或 OCR 服务的单次调用可能长时间不返回，取消信号到达时识别
    流程必须在短时间内结束并抛出取消异常，不能被动等待外部服务。

    **2. 必要性（出错时的后果）**
    OCR 服务偶尔会长时间无响应。若取消只能在调用返回后生效，用户点了取消仍要等数十秒
    甚至更久，界面看起来像卡死；用户往往会强杀进程，导致半完成的识别状态和缓存被破坏，
    下次运行还要重新付出全部定位成本。

    **3. 回归背景**
    非回归用例：可取消的阻塞调用由 `127275c feat: implement cancellation handling
    for Agent2 processes and update related classes`（2026-09-07）引入，用例与实现
    同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_cancels_after_mineru_before_bedrock`` 覆盖阶段之间的取消检查；
    ``test_agent2_cancels_during_mineru_retry_wait`` 覆盖退避等待。本用例专门覆盖
    "调用本身阻塞时取消仍要生效"这一最难的情形。

    **5. 何时更新或删除**
    - 更新：取消机制改为进程级终止或引入超时上限时，同步改用例的观测方式，但必须保持
      "取消后短时间内结束"的断言强度。
    - 删除：仅当外部调用不再可能长时间阻塞时。删前应把"取消不能被阻塞调用拖住"这条
      约定迁移到新的任务控制用例。
    """

    started = Event()
    release = Event()
    cancelled = Event()
    mineru = Mock()

    def blocking_mineru(*_args, **_kwargs):
        started.set()
        # Unbounded: the ``finally`` block below always sets this Event, so a
        # slow machine cannot turn the cancel-flag assertion into a flake.
        release.wait()
        return _layout([0, 0, 1000, 1000])

    def cancel_after_start() -> None:
        assert started.wait(30.0)
        cancelled.set()

    mineru.parse_file.side_effect = blocking_mineru
    recognizer = Agent2OverallSiteRecognizer(
        mineru, config=_mineru_config(), bedrock=Mock()
    )
    canceller = Thread(target=cancel_after_start)
    canceller.start()

    try:
        with pytest.raises(Agent2Cancelled):
            recognizer.recognize_page(
                1,
                _png(),
                is_cancelled=cancelled.is_set,
            )
    finally:
        release.set()
        canceller.join()


def test_agent2_cancels_during_mineru_retry_wait() -> None:
    """在定位重试的等待间隙取消，应立即停止且不再尝试下一次。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中退避等待可被取消的约定：重试之间会等待一小段时间，等待期间必须周期性检查取消
    标志；收到取消就立刻抛出取消异常，不发起后续的定位尝试。

    **2. 必要性（出错时的后果）**
    定位失败后的等待是用户最想放弃的时刻（服务不可用，等待只是白等）。如果这几秒内
    取消无效，用户还是会看到程序继续重试并再次失败，取消按钮形同虚设；多次重试还会
    反复把无效请求打到已经异常的服务上。

    **3. 回归背景**
    非回归用例：可取消的退避等待由 `127275c feat: implement cancellation handling
    for Agent2 processes and update related classes`（2026-09-07）引入，用例与实现
    同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_agent2_cancels_after_mineru_before_bedrock`` 覆盖阶段边界；
    ``test_agent2_cancel_does_not_wait_for_blocking_mineru_call`` 覆盖单次调用阻塞。
    本用例覆盖重试之间的等待，是三种取消时机中唯一针对退避的。

    **5. 何时更新或删除**
    - 更新：退避策略或取消检查粒度变化时，同步改用例对等待实现的替身，并保持"取消后
      不再重试"的断言。
    - 删除：仅当定位不再重试或不再有等待时。删前应把"重试等待期间取消必须立即生效"
      这条约定迁移到新的重试用例。
    """

    cancelled = False
    mineru = Mock()
    mineru.parse_file.side_effect = ConnectionResetError(10054, "reset")
    recognizer = Agent2OverallSiteRecognizer(
        mineru,
        config=_mineru_config(mineru_max_attempts=3),
        bedrock=Mock(),
    )

    def request_cancel(*_args) -> None:
        nonlocal cancelled
        cancelled = True

    with patch(
        "count_and_design.application.ai_statistics.info_recognition."
        "overall_site._sleep_with_cancellation",
        side_effect=request_cancel,
    ), pytest.raises(Agent2Cancelled):
        recognizer.recognize_page(
            1,
            _png(),
            is_cancelled=lambda: cancelled,
        )

    assert mineru.parse_file.call_count == 1


def test_workflow_runs_agent2_only_on_reviewed_overall_pages(tmp_path) -> None:
    """Agent2 只处理已审核为"整体布局"的页面，并在完成后等待人工确认。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/workflow.py 中整站识别阶段的
    编排约定：启动整站识别后，只把页面分类结果里被标记为该类型的页面交给识别器，其它
    类型（如阵列布局）不参与；识别完成后把结果写入工作流状态，阶段进入"待确认"，此时
    确认按钮可用、可再次运行整站识别，并且可以重新进入运行状态。

    **2. 必要性（出错时的后果）**
    阵列布局页上也有表格，但含义与整站页完全不同。如果 Agent2 把它们一并识别，抽取
    出的模块与串数会混进整站汇总，项目合计虚假增大；如果完成后阶段状态没有进入待
    确认，用户看不到结果也无法推进到下一阶段，整条识别流程卡住。

    **3. 回归背景**
    非回归用例：整站识别阶段本身由 `d377c63 feat: Implement Agent2 for overall site
    extraction and integrate with Qwen API`（2026-08-14）引入，本用例是工作流层面的
    早期保护，与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_workflow_renders_uncached_overall_pages_outside_the_gui_process`` 覆盖
    页面渲染环节；tests/test_ai_statistics_workflow.py 覆盖重跑判定、Agent4 衔接与
    后续失效逻辑；tests/test_ai_statistics_tab.py 覆盖界面上的运行与取消。本用例是
    "只处理已审核的整体布局页"这条页面筛选约定的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：页面类型枚举或筛选口径变化时，同步更新分类结果数据与对提交给识别器的页面
      集合的期望；阶段状态机调整时改断言目标状态。
    - 删除：仅当整站识别不再由工作流阶段编排时。删前应把"只识别已审核的整体布局页"
      这条约定迁移到新的编排用例。
    """

    recognizer = Mock()
    recognizer.recognize_pages.return_value = (
        # A compact valid object is enough at the workflow boundary.
        Mock(page_number=2),
    )
    workflow = AIStatisticsWorkflow(overall_site_recognizer=recognizer)
    workflow.load_pdf(tmp_path / "drawing.pdf", 2)
    workflow.begin_page_classification()
    workflow.complete_page_classification(
        PageClassificationResult(
            pages=(
                PageClassification(
                    page_number=1,
                    page_type=DrawingPageType.ARRAY_LAYOUT.value,
                ),
                PageClassification(
                    page_number=2,
                    page_type=DrawingPageType.OVERALL_LAYOUT.value,
                ),
            ),
            page_images={1: b"array", 2: b"overall"},
        )
    )
    workflow.confirm_current_stage()

    results = workflow.run_overall_site_recognition()

    recognizer.recognize_pages.assert_called_once_with({2: b"overall"})
    assert results[0].page_number == 2
    assert workflow.snapshot.overall_site_extractions == results
    assert workflow.status_for(AIStatisticsStage.INFO_RECOGNITION) == (
        AIStatisticsStageStatus.NEEDS_CONFIRM
    )
    assert workflow.is_confirm_enabled(AIStatisticsStage.INFO_RECOGNITION)
    assert workflow.is_overall_site_run_enabled()

    workflow.begin_overall_site_recognition()

    assert workflow.status_for(AIStatisticsStage.INFO_RECOGNITION) == (
        AIStatisticsStageStatus.RUNNING
    )


class _ImmediateProcessPool:
    created: list[dict] = []

    def __init__(self, **kwargs):
        type(self).created.append(kwargs)

    def submit(self, _fn, page_index, _width, _height):
        future: Future = Future()
        future.set_result((page_index, f"rendered-{page_index + 1}".encode()))
        return future

    def shutdown(self, wait=True, cancel_futures=True):
        return None


def test_workflow_renders_uncached_overall_pages_outside_the_gui_process(
    tmp_path,
    monkeypatch,
) -> None:
    """未缓存的整站页面必须在工作进程中渲染，不能在界面进程里打开图纸。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/workflow.py 中页面准备的约定：
    识别器需要的高分辨率整站页图，若页面上还没有缓存，就在独立的工作进程中渲染；渲染
    结果回填缓存后交给识别器。工作进程在启动时获得图纸路径作为初始化参数，界面进程
    自身绝不调用底层图纸打开接口。

    **2. 必要性（出错时的后果）**
    界面进程同时持有 Qt 的图纸文档。在同一进程里再次用底层库打开同一个文件，首次运行
    可能长时间停滞，用户会以为程序死机并强制结束；即使勉强打开，也会与界面自身的文档
    句柄互相干扰。若缓存回填缺失，下一次识别或界面预览还要重新渲染，整站识别反复变慢。

    **3. 回归背景**
    非回归用例：工作进程渲染与缓存由 `cfcb617 refactor: update YOLO fallback
    confidence and enhance overall site recognition workflow`（2026-09-11）引入，用例
    与实现同批出现，没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_workflow_runs_agent2_only_on_reviewed_overall_pages`` 覆盖页面筛选与阶段
    状态；tests/test_ai_statistics_workflow.py 的 Agent3 侧也有类似的工作进程渲染覆盖，
    但针对的是元素识别阶段。本用例是"整站页渲染不得在界面进程进行"这条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：页面渲染改由别的机制（线程池、外部服务）承担时，同步改用例的替身与断言，
      但必须保持"界面进程不打开图纸"的约束；缓存键或渲染尺寸变化时更新期望。
    - 删除：仅当不再需要渲染整站页图时。删前应把"图纸渲染必须隔离出界面进程并回填
      缓存"这条约定迁移到新的图像准备用例。
    """

    _ImmediateProcessPool.created = []
    monkeypatch.setattr(
        "count_and_design.application.ai_statistics.workflow.ProcessPoolExecutor",
        _ImmediateProcessPool,
    )

    def fail_in_process(*_args, **_kwargs):
        raise AssertionError(
            "Agent2 must not open PDFium in the GUI process"
        )

    monkeypatch.setattr(
        "count_and_design.application.ai_statistics.workflow."
        "render_high_resolution_page",
        fail_in_process,
    )
    monkeypatch.setattr(
        "count_and_design.application.ai_statistics.pdf_rendering."
        "render_high_resolution_page",
        fail_in_process,
    )

    recognizer = Mock()
    recognizer.recognize_pages.return_value = (Mock(page_number=2),)
    workflow = AIStatisticsWorkflow(overall_site_recognizer=recognizer)
    pdf_path = tmp_path / "drawing.pdf"
    pdf_path.write_bytes(b"%PDF")
    lazy = LazyPageImages(pdf_path, 2, width=600, height=900)
    workflow.load_pdf(pdf_path, 2)
    workflow.begin_page_classification()
    workflow.complete_page_classification(
        PageClassificationResult(
            pages=(
                PageClassification(
                    page_number=1,
                    page_type=DrawingPageType.ARRAY_LAYOUT.value,
                ),
                PageClassification(
                    page_number=2,
                    page_type=DrawingPageType.OVERALL_LAYOUT.value,
                ),
            ),
            page_images=lazy,
        )
    )
    workflow.confirm_current_stage()

    results = workflow.run_overall_site_recognition()

    recognizer.recognize_pages.assert_called_once_with({2: b"rendered-2"})
    assert results[0].page_number == 2
    assert lazy.cached_items({2}) == {2: b"rendered-2"}
    assert _ImmediateProcessPool.created
    assert _ImmediateProcessPool.created[0]["initializer"] is not None


def test_agent2_limits_onnx_threads_in_the_gui_process(monkeypatch) -> None:
    """整站检测模型在界面进程里必须限制自身并行度，避免拖住界面。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中检测器初始化时设置并行度的约定：按需创建的整站检测器在界面进程内被显式限制为
    较低的并行配置，而不是使用默认的"占满所有核心"。

    **2. 必要性（出错时的后果）**
    识别与界面共用同一进程。模型默认会用尽 CPU 核心做首次会话初始化与推理，用户在第一
    次识别时会看到窗口长时间无响应、进度条几乎不动，甚至误以为程序已经崩溃。限制并行
    度是用少量检测速度换取界面仍然可操作，这个取舍必须被固定下来。

    **3. 回归背景**
    非回归用例：并行度限制由 `cfcb617 refactor: update YOLO fallback confidence and
    enhance overall site recognition workflow`（2026-09-11）引入，用例与实现同批出现，
    没有 regression 标记。

    **4. 与其他测试的关系**
    ``test_workflow_renders_uncached_overall_pages_outside_the_gui_process`` 解决的是
    图纸渲染对界面进程的干扰，与本用例同属"不让识别拖垮界面"这一目标，但针对不同资源
    （图纸句柄与 CPU）。本用例是检测器并行度约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：识别改为在独立进程运行、或并行度策略调整时，同步更新替身与期望；若产品
      希望利用更多核心，必须先确认界面响应性有别的保障。
    - 删除：仅当整站检测不再在界面进程内执行时。删前应把"共享界面进程的模型必须限制
      并行度"这条约定迁移到新的执行模型用例。
    """

    created: list[object] = []

    class _FakeDetector:
        def __init__(self, *_args, **_kwargs):
            self.parallelism = None
            created.append(self)

        def configure_parallelism(self, workers, intra_op_threads):
            self.parallelism = (workers, intra_op_threads)

        def warmup(self, *, image=None):
            del image

    monkeypatch.setattr(
        "count_and_design.application.ai_statistics.info_recognition."
        "overall_site.OnnxRuntimeYoloDetector",
        _FakeDetector,
    )
    monkeypatch.setattr(
        "count_and_design.application.ai_statistics.info_recognition."
        "overall_site.resolve_yolo_model_path",
        lambda *_args, **_kwargs: Path("overall.onnx"),
    )

    recognizer = Agent2OverallSiteRecognizer(
        mineru=Mock(),
        bedrock=Mock(),
    )
    detector = recognizer._schedule_detector()

    assert created == [detector]
    assert detector.parallelism == (1, 4)


def test_inv_identity_rejects_area_block_zone_labels() -> None:
    """分区类地图标注（区域/区块/分区）一律不得当作设备标识符。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/application/ai_statistics/info_recognition/overall_site.py
    中设备标识符的判定与结果解析约定：以"区域""区块""分区"开头的地图标注不是设备，
    既不作为标识符保留，也不会生成 INV 行；当候选清单里只剩这类标注时，清单为空并附带
    一条说明原因的告警，而不是静默丢弃。合法编号（如数字型与带前缀的厂区编号）仍然被
    接受。

    **2. 必要性（出错时的后果）**
    整站图纸上区域分区名和图例编号与设备编号混排，形态上都是"文字加数字"。若被当作
    设备，节点树里会凭空多出一批不存在的设备，后续命名与匹配到处报"找不到对应设备"，
    评审人员需要逐条人工排除；若被静默丢弃而不留告警，评审人员又会以为图纸本来就没有
    INV 信息，可能漏掉整页设备。

    **3. 回归背景**
    修复背景用例：本用例与"排除区域/区块/分区标注"这一行为由 `98f69c7 feat: refine
    INV list processing to exclude AREA, BLOCK, and ZONE labels`（2026-09-14）同批
    引入，锁定的是这些地图标注曾被当成设备标识符的问题被修正后的结果。用例没有叠加
    regression 标记，但该提交正是针对这一行为的修复。

    **4. 与其他测试的关系**
    ``test_agent2_accepts_numeric_and_alphanumeric_inv_identifiers`` 与
    ``test_agent2_accepts_first_pcs_column_as_inv_tree_identifiers`` 覆盖接受侧；
    ``test_agent2_does_not_use_mineru_text_when_claude_omits_inv`` 覆盖另一条可能引入
    此类文本的通道。本用例是拒绝侧与告警语义的唯一保护。

    **5. 何时更新或删除**
    - 更新：现场出现新的分区命名（例如其它语言的标注）而会被误收时，先用真实图纸确认，
      再改实现并在本用例补数据；告警文案变化时同步更新。
    - 删除：仅当 INV 标识符不再在本地判定时。删前应把"分区类标注不得进入设备清单、
      过滤后要有告警"这条约定迁移到新解析用例。
    """

    from count_and_design.application.ai_statistics.info_recognition.overall_site import (
        _inv_identity,
        _parse_extraction,
    )

    assert _inv_identity("AREA 1") is None
    assert _inv_identity("BLOCK A") is None
    assert _inv_identity("ZONE 3") is None
    assert _inv_identity("11A01") == "11A01"
    assert _inv_identity("PCU-0001") == "PCU-0001"

    payload = _claude_extraction()
    payload["inv_list"] = ["AREA 1", "AREA 2"]
    payload["inv_rows"] = [
        {"identifier": "AREA 1", "string_counts": []},
        {"identifier": "AREA 2", "string_counts": []},
    ]
    result = _parse_extraction(1, "", payload)

    assert result.inv_list == ()
    assert any("AREA/BLOCK/ZONE" in warning for warning in result.warnings)


def test_table_bbox_overlays_from_metadata() -> None:
    """识别页面要能把结果里的表格坐标还原成可叠加到图纸上的框与标签。

    **1. 目的 / 保护的约定**
    保护 src/count_and_design/gui/views/ai_statistics/pages/info_recognition.py 中
    结果到界面叠加层的转换约定：抽取结果里记录的表格坐标与对应类别标签被还原成一个个
    叠加框；普通表格类别不被标记为推测性来源，坐标与标签按顺序一一对应。

    **2. 必要性（出错时的后果）**
    整站识别是"模型看图读数"的过程，评审人员要靠图纸上的框确认模型到底读了哪一块。
    如果转换拿不到坐标、或坐标与标签错位，页面上要么不显示任何框，要么在错误位置标出
    错误的类别，评审人员会据此判断某块区域已正确识别或根本没被识别，从而放过真实的
    漏读；坐标正确但标签丢失，则无法区分模型把该区域当成了哪类表。

    **3. 回归背景**
    非回归用例：表格坐标叠加由 `6b9b2be feat: enhance overall site recognition with
    table bounding box labels and completeness diagnostics`（2026-09-14）引入，用例与
    实现同批出现；随后的 `82bfd4e` 与 `20bd619` 移除了配套的完整性诊断与伴生区域逻辑，
    但"坐标与标签要能还原成叠加框"这一行为由本用例继续锁定，没有 regression 标记。

    **4. 与其他测试的关系**
    tests/test_ai_statistics_tab.py 覆盖识别页面的整体展示与预览控件复用，但不直接
    验证结果到叠加层的转换；tests/ 下没有第二个用例调用该转换。本用例是这条界面约定
    唯一的保护。

    **5. 何时更新或删除**
    - 更新：叠加类别、颜色或推测性标记规则变化时同步更新期望；若结果中改用新的坐标
      字段，需同步修改转换与本用例。
    - 删除：仅当识别页面不再在图纸上叠加表格框时。删前应把"评审必须能看到模型实际
      读取的区域及其类别"这条约定迁移到新的可视化用例。
    """

    from count_and_design.gui.views.ai_statistics.pages.info_recognition import (
        _table_bbox_overlays_from_metadata,
    )

    result = OverallSiteExtraction(
        page_number=22,
        raw={
            "table_bboxes": [[10, 20, 100, 200]],
            "table_bbox_labels": ["inv_tree"],
        },
    )

    overlays = _table_bbox_overlays_from_metadata(result.raw)

    assert len(overlays) == 1
    assert overlays[0].bbox == (10, 20, 100, 200)
    assert overlays[0].label == "inv_tree"
    assert overlays[0].speculative is False
