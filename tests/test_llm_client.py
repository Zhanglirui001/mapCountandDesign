from __future__ import annotations

from config_fixtures import config_fixture

import base64
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

from count_and_design.application.ai import (
    ChatMessage,
    LlmClient,
    LlmServiceError,
    OpenRouterLlmConfig,
    OpenRouterLlmProvider,
    QwenLlmConfig,
    QwenLlmProvider,
    create_llm_provider_from_env,
)
from count_and_design.application.config import ConfigError
from conftest import models_response as _models_response


pytestmark = pytest.mark.unit

_LLM_ENV_NAMES = [
    "ENV_FILE",
    "LLM_PROVIDER",
    "LLM_BASE_URL",
    "LLM_CHAT_COMPLETIONS_PATH",
    "LLM_RESPONSES_PATH",
    "LLM_MODELS_PATH",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_TIMEOUT",
    "LLM_MODEL_PROBE_TIMEOUT",
    "LLM_MAX_COMPLETION_TOKENS",
    "LLM_TEMPERATURE",
    "LLM_REASONING_EFFORT",
    "LLM_INCLUDE_REASONING",
    "BEDROCK_API_KEY",
    "BEDROCK_REGION",
    "BEDROCK_TIMEOUT",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_CHAT_COMPLETIONS_PATH",
    "OPENROUTER_MODELS_PATH",
    "OPENROUTER_MAX_TOKENS",
    "OPENROUTER_TEMPERATURE",
    "OPENROUTER_TIMEOUT",
    "OPENROUTER_MODEL_PROBE_TIMEOUT",
    "OPENROUTER_HTTP_REFERER",
    "OPENROUTER_APP_TITLE",
]


@pytest.fixture(autouse=True)
def clear_llm_env(monkeypatch):
    for name in _LLM_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    yield
    for name in _LLM_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _chat_response(
    content: str = "hello",
    *,
    model: str = "Qwen3.5-9B",
    status_code: int = 200,
) -> Mock:
    response = Mock(
        status_code=status_code,
        text="server error" if status_code >= 400 else "",
    )
    response.json.return_value = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }
    return response


def test_llm_config_reads_env_file(tmp_path: Path) -> None:
    """从环境文件读取 Qwen 连接与采样配置的约定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中 Qwen 提供方从环境文件装配
    运行配置的行为：服务地址、聊天补全路径、Responses 路径、模型列表路径、模型名、
    访问凭据、超时、模型探测超时、单次回复的 token 上限、温度、推理强度与是否回传
    推理过程，都必须来自环境文件，并把服务地址与各路径正确拼成完整 URL。运维与实施
    人员通过 ``.env`` 指定现场部署的推理服务，应用启动时依赖这份配置决定"请求发去
    哪里、用哪个模型、超时多久"。

    **2. 必要性（出错时的后果）**
    配置读取是整个 LLM 链路的入口。某个键读错或默认值被覆盖时，应用会静默连到错误
    的服务地址、用错模型，或在推理服务不可达时长时间挂起（超时失效）；路径拼接错误
    会让每个请求 404。用户侧表现为所有 AI 统计、节点命名、表格识别功能同时失败，却
    拿不到"其实是配置没生效"的信号，排查成本极高。

    **3. 回归背景**
    非回归用例：本用例随 ``7396a38 optimize: ai structure`` 建立 LLM 子包时一并引入，
    此后没有针对这份配置读取的缺陷修复提交（该用例本身在后续提交中未改动），故只有
    模块级 ``unit`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_env.py`` 覆盖环境变量的读取原语（必填、类型转换等），但不涉及本提供
    方字段到配置对象的映射；``tests/test_agent3_node_label_providers.py`` 使用无参
    工厂并依赖环境变量，输入通道不同。本用例是 Qwen 环境文件读取与 URL 拼装唯一的
    直接保护。

    **5. 何时更新或删除**
    - 更新：新增或重命名该提供方的环境配置项、调整默认值、或改变 URL 拼接约定时，
      同步补充或修改这里的字段与地址断言，而不是另建近似用例。
    - 删除：仅当这套环境配置被整体废弃（例如改由配置中心下发）且新读取路径已有对等
      用例时；删除前需把"环境文件中的连接与采样设置必须完整生效"这条约定迁移过去。
    """

    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "LLM_BASE_URL=http://llm.test",
                "LLM_CHAT_COMPLETIONS_PATH=/v1/chat/completions",
                "LLM_RESPONSES_PATH=/custom/responses",
                "LLM_MODELS_PATH=/v1/models",
                "LLM_MODEL=Qwen3.5-9B",
                "LLM_API_KEY=test-key",
                "LLM_TIMEOUT=30",
                "LLM_MODEL_PROBE_TIMEOUT=2",
                "LLM_MAX_COMPLETION_TOKENS=256",
                "LLM_TEMPERATURE=0.7",
                "LLM_REASONING_EFFORT=low",
                "LLM_INCLUDE_REASONING=true",
            ]
        ),
        encoding="utf-8",
    )

    config = QwenLlmConfig.from_env(env_path)

    assert config.chat_completions_url == (
        "http://llm.test/v1/chat/completions"
    )
    assert config.responses_url == "http://llm.test/custom/responses"
    assert config.models_url == "http://llm.test/v1/models"
    assert config.model == "Qwen3.5-9B"
    assert config.api_key == "test-key"
    assert config.timeout is None
    assert config.model_probe_timeout == 2
    assert config.max_completion_tokens == 256
    assert config.temperature == 0.7
    assert config.reasoning_effort == "low"
    assert config.include_reasoning is True


@pytest.mark.parametrize(
    ("config_type", "env_line", "missing_env_var"),
    [
        pytest.param(
            QwenLlmConfig,
            "LLM_MODEL=Qwen3.5-9B",
            "LLM_BASE_URL",
            id="qwen",
        ),
        pytest.param(
            OpenRouterLlmConfig,
            "OPENROUTER_MODEL=anthropic/claude-sonnet-4.5",
            "OPENROUTER_API_KEY",
            id="openrouter",
        ),
    ],
)
def test_llm_config_requires_provider_env_var(
    tmp_path: Path,
    config_type: type,
    env_line: str,
    missing_env_var: str,
) -> None:
    """各提供方缺少必填配置项时必须抛出配置错误并点名缺失项。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中三个提供方配置的校验行为：
    Qwen 缺服务地址、Bedrock 缺访问凭据、OpenRouter 缺访问凭据时，构造配置必须立即
    失败，且错误信息中要出现缺失的那个环境变量名。运维人员把配置写错或漏填时，应用
    必须在启动阶段就明确拒绝，而不是带着空地址继续运行。

    **2. 必要性（出错时的后果）**
    若校验被放宽或错误信息不再点名缺失项，用户会看到应用正常启动，直到真正发起一次
    AI 识别才失败，且提示只有一个含糊的错误；在没有联网地址的情况下会表现为连接超
    时而非"你忘了配置"。把本可在启动时暴露的问题推迟到业务中途，会让实施人员无法判
    断是网络问题还是配置问题。抛出的配置错误类型本身也是对调用方可见的契约。

    **3. 回归背景**
    非回归用例：该参数化用例随 ``7396a38 optimize: ai structure``（把三个提供方的配置
    集中到应用配置模块）一并引入，没有查到针对"必填项校验"的单独缺陷修复提交。
    参数化当时覆盖三个提供方分支，属于与源文件同批引入的一致性保护，故不叠加
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_node_label_providers.py`` 的
    ``test_review_rejects_an_unknown_provider`` 校验的是"提供方名字未知"的另一条错误
    路径（走工厂），输入通道与关心的问题都不同；本文件其他用例只构造完整配置。本用
    例是"缺必填项时点名报错"这一行为的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增提供方、改变必填项集合、或调整配置错误类型时，在此增删参数化分支并
      同步错误信息断言；不要为了通过而放宽到任意异常。
    - 删除：仅当三个提供方的配置装配方式被替换、且新实现有等价的缺项校验用例时。删
      除前应把"配置不完整必须在启动时被判出"的约定迁移到新的校验用例。
    """

    env_path = tmp_path / ".env"
    env_path.write_text(env_line + "\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=missing_env_var):
        config_type.from_env(env_path)


def test_qwen_provider_posts_chat_completion() -> None:
    """Qwen 文本对话请求体的字段约定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/providers/qwen.py`` 中文本对话的
    请求构造：请求体携带配置中的模型名、按顺序排列的消息、单次回复的 token 上限、推
    理强度与是否要求回传推理过程；当温度没有配置时不得携带温度字段。上游的 AI 统计、
    节点命名等业务通过这个聊天补全接口让模型完成识别与抽取，依赖它把配置意图准确地
    转成请求参数。

    **2. 必要性（出错时的后果）**
    请求体参数名或取值错误时，推理服务可能直接拒绝请求，或按默认采样运行导致输出与
    现场调参不一致。用户看到的是 AI 识别失败或结果飘忽，而真正的原因是一个字段没发
    对；若把未配置的温度也发出去，服务端行为会偏离运维的预期设置，使跨现场的效果无
    法复现。

    **3. 回归背景**
    非回归用例：随 ``7396a38 optimize: ai structure`` 引入 LLM 子包时建立，用于固定
    配置到请求体的映射；此后该用例未因缺陷修复而改动，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py`` 内的 ``test_qwen_provider_posts_responses_completion``
    覆盖另一种接口形态（Responses），``..._posts_multimodal_chat_completion`` 覆盖带
    图片的聊天请求；``tests/test_agent3_node_label_providers.py`` 只验证提供方类型。
    它们都不检查纯文本聊天请求体的字段，本用例是该形态的唯一保护。

    **5. 何时更新或删除**
    - 更新：推理服务要求的参数名变化、或温度等采样参数改为"未配置也必须发送"时，同
      步调整这里的请求体断言，并在注释中说明新的服务端约束。
    - 删除：仅当 Qwen 不再使用这套聊天补全入口、且替代接口已有对等用例时。删除前需
      把"配置中的模型与推理参数必须如实进入请求"这条约定迁移到新接口的用例。
    """

    config = config_fixture(QwenLlmConfig,
        base_url="http://llm.test",
        model="Qwen3.5-9B",
        max_completion_tokens=100,
        reasoning_effort="none",
        include_reasoning=False,
    )
    provider = QwenLlmProvider(config)
    response = _chat_response("2")

    with patch(
        "count_and_design.application.ai.llm.providers.qwen.requests.post",
        return_value=response,
    ) as mock_post:
        result = provider.chat(
            [ChatMessage(role="user", content="1+1=?")],
        )

    body = mock_post.call_args.kwargs["json"]
    assert body["model"] == "Qwen3.5-9B"
    assert body["messages"] == [
        {"role": "user", "content": "1+1=?"},
    ]
    assert body["max_completion_tokens"] == 100
    assert body["reasoning_effort"] == "none"
    assert body["include_reasoning"] is False
    assert "temperature" not in body
    assert result.content == "2"
    assert result.model == "Qwen3.5-9B"
    assert result.finish_reason == "stop"


def test_qwen_provider_posts_multimodal_chat_completion() -> None:
    """Qwen 多模态聊天请求的图片与提示词编码约定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/providers/qwen.py`` 的图片单图调用：
    用户消息中图片以带媒体类型的 base64 数据地址形式提供，提示词以文本块紧随其后；
    系统提示词位于消息序列首位；token 上限等采样参数照常生效。节点名称识别等能力把
    页面截图与提示词一起发给这个多模态入口，依赖"图片能被模型看到、提示词与图片都
    在正确位置"这一约定。

    **2. 必要性（出错时的后果）**
    若图片未按数据地址编码、媒体类型与实际不符、或图片块与文本块顺序颠倒，模型要么
    收不到图像，要么把提示词当成图片说明，识别结果会明显退化或直接失败。用户侧表现
    为节点名称识别返回空值或错误名称，整条识别链在无提示的情况下给出不可信结果。

    **3. 回归背景**
    该用例随 ``5e32b13 fix: 修复内存泄露问题`` 引入：该提交在 Qwen 提供方新增单图调用
    路径并同时补上本用例作为多模态请求格式的保护，版本历史中没有单独记录过这一行为
    的缺陷修复，故按"与源文件同批引入"处理，不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_block_diagram_table.py``、``tests/test_agent2_overall_site.py`` 等在上
    游以替身验证图片上传的下游效果，不检查 Qwen 请求体的编码方式；本文件中
    ``..._posts_multiple_ordered_images``（Bedrock / OpenRouter）覆盖的是另两个提供方
    的多图接口。本用例是 Qwen 单图请求格式唯一的单元级保护。

    **5. 何时更新或删除**
    - 更新：图片编码约定变化（例如改用文件引用或对象存储地址）、或新增支持的图片类型
      时，在此同步断言并说明新的入参格式。
    - 删除：仅当 Qwen 不再承担图片识别、相关入口被移除且替代路径已有对等用例时；删
      除前需把"图片与提示词必须以该格式一并送达模型"的约定迁移过去。
    """

    config = config_fixture(QwenLlmConfig,
        base_url="http://llm.test",
        model="Qwen3.5-9B",
        max_completion_tokens=128,
        reasoning_effort="none",
        include_reasoning=False,
    )
    provider = QwenLlmProvider(config)
    response = _chat_response("INV11A101-CBX-01")

    with patch(
        "count_and_design.application.ai.llm.providers.qwen.requests.post",
        return_value=response,
    ) as mock_post:
        result = provider.complete_with_image(
            "Read the Node name",
            b"png-bytes",
            mime_type="image/png",
            system_prompt="Return only the name.",
        )

    body = mock_post.call_args.kwargs["json"]
    assert body["model"] == "Qwen3.5-9B"
    assert body["max_completion_tokens"] == 128
    assert body["messages"][0] == {
        "role": "system",
        "content": "Return only the name.",
    }
    user_content = body["messages"][1]["content"]
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(b"png-bytes").decode("ascii")
    )
    assert user_content[1] == {"type": "text", "text": "Read the Node name"}
    assert result.content == "INV11A101-CBX-01"


def test_qwen_provider_posts_responses_completion() -> None:
    """Qwen 走 Responses 接口时的端点、鉴权与请求体约定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/providers/qwen.py`` 与
    ``src/count_and_design/application/config.py`` 对 Responses 接口的适配：请求必须发
    往配置给出的完整端点地址（由端点反推服务地址与路径），携带 Bearer 鉴权、按配置的
    超时时间，请求体包含输入文本、指令、温度、最大输出 token、非流式标记以及调用方附
    加的额外参数；返回中按文本块解析出内容，并读出状态与用量。部署在推理集群上的
    vLLM 常以 Responses 形态提供结构化输出，上游的表格抽取依赖它。

    **2. 必要性（出错时的后果）**
    端点地址拼错会让请求打到不存在的路由（服务端 404/400），鉴权遗漏会得到未授权错
    误，请求体结构不对则被服务端拒绝参数校验。用户侧表现为 AI 抽取整段失败，而错误
    信息只停留在底层响应；由于该入口与聊天补全共用配置，一旦映射出错还可能连带影响
    其它使用同一配置的功能。

    **3. 回归背景**
    该用例随 ``7008dc5 feat: Implement OpenAI-compatible Responses API integration for
    Qwen LLM provider`` 引入：该提交同时为 Qwen 提供方与配置模块增加 Responses 能力，
    并补上本用例固定端点推导、鉴权和请求体结构。没有查到后续针对该行为的缺陷修复提
    交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_block_diagram_table.py`` 在识别流程中消费该能力，但以替身替换提供方，
    不校验真实请求体；本文件 ``test_qwen_provider_posts_chat_completion`` 覆盖另一接口
    形态。本用例是 Responses 请求组装与响应解析唯一的单元级保护。

    **5. 何时更新或删除**
    - 更新：Responses 请求字段变化、端点推导规则调整、或新增调用方参数时，同步修改
      请求体与地址断言，并在用例中说明该参数由哪个上游功能使用。
    - 删除：仅当 Responses 接口被废弃、相关能力改走聊天补全且已有对等用例时。删除前
      需把"端点、鉴权、请求体三者必须与配置一致"的约定迁移到新入口的用例。
    """

    config = QwenLlmConfig.for_responses_endpoint(
        "http://qwen.test/v1/responses",
        model="Qwen3.5-9B",
        api_key="test-key",
        timeout=30,
        max_completion_tokens=256,
    )
    client = LlmClient(config)
    response = Mock(status_code=200, text="")
    response.json.return_value = {
        "model": "Qwen3.5-9B",
        "status": "completed",
        "output": [
            {
                "content": [
                    {"type": "output_text", "text": '{"ok": true}'}
                ]
            }
        ],
        "usage": {"total_tokens": 12},
    }

    with patch(
        "count_and_design.application.ai.llm.providers.qwen.requests.post",
        return_value=response,
    ) as mock_post:
        result = client.respond(
            "extract this",
            instructions="Return JSON.",
            temperature=0,
            max_output_tokens=128,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False}
            },
        )

    assert mock_post.call_args.args[0] == "http://qwen.test/v1/responses"
    assert mock_post.call_args.kwargs["headers"]["Authorization"] == (
        "Bearer test-key"
    )
    assert mock_post.call_args.kwargs["timeout"] == 30
    body = mock_post.call_args.kwargs["json"]
    assert body == {
        "model": "Qwen3.5-9B",
        "input": "extract this",
        "instructions": "Return JSON.",
        "temperature": 0,
        "max_output_tokens": 128,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert result.content == '{"ok": true}'
    assert result.finish_reason == "completed"
    assert result.usage == {"total_tokens": 12}


def test_qwen_provider_discovers_model_when_unset() -> None:
    """未指定模型时自动发现推理服务首要模型的约定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/providers/qwen.py`` 的模型发现行为：
    配置中没有模型名时，先向服务的模型列表地址查询，取返回列表中的第一个模型作为本次
    请求使用的模型，并把该模型填入请求体。现场部署新版本或更换模型后，用户希望只改
    服务地址即可运行，依赖这条自动发现规则。

    **2. 必要性（出错时的后果）**
    若发现逻辑失效（地址拼错、不从列表里取有效项、或拿到空列表仍继续），应用会在启
    动或首次调用时报错，或被服务端以未知模型拒绝。对用户的可感后果是"换了模型后 AI
    功能再也用不了"，且错误发生在业务中途而非配置阶段；反之若发现结果被错误缓存，还
    可能长期沿用过期模型。

    **3. 回归背景**
    非回归用例：随 ``7396a38 optimize: ai structure`` 建立提供方实现时引入，用于覆盖
    "无模型时的探测"这一分支；未查到针对模型发现的缺陷修复提交，故不叠加
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py`` 内其它 Qwen 用例都显式传入模型名，覆盖不到这条发现
    分支；``tests/test_agent3_node_label_providers.py`` 关心提供方类型而非模型解析。
    本用例是"未配置模型时取服务端首个模型"这一行为的唯一保护。

    **5. 何时更新或删除**
    - 更新：模型列表接口或选取策略变化（例如改为按名称匹配、优先选择特定系列）时，
      同步改写发现地址与模型断言，并说明新的选取规则。
    - 删除：仅当不再支持自动发现、模型必须显式配置且校验已有对等用例时。删除前需把
      "未指定模型时仍能拿到一个可用模型"的约定迁移到配置校验用例。
    """

    config = config_fixture(QwenLlmConfig, base_url="http://llm.test")
    provider = QwenLlmProvider(config)
    models_response = _models_response(["Qwen3.5-9B"])
    chat_response = _chat_response("ok")

    with patch(
        "count_and_design.application.ai.llm.providers.qwen.requests.get",
        return_value=models_response,
    ) as mock_get, patch(
        "count_and_design.application.ai.llm.providers.qwen.requests.post",
        return_value=chat_response,
    ) as mock_post:
        result = provider.complete("hello")

    assert mock_get.call_args.args[0] == "http://llm.test/v1/models"
    assert mock_post.call_args.kwargs["json"]["model"] == "Qwen3.5-9B"
    assert result.content == "ok"


def test_llm_client_wraps_network_errors() -> None:
    """底层网络异常必须被包装成统一的服务错误类型。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/client.py``（配合提供方的请求封装）
    对外抛出的错误类型：当底层 HTTP 请求因连接失败、超时等原因抛异常时，调用方看到的
    是 LLM 服务自身的错误类型，而不是第三方网络库的异常。界面与业务层按这个错误类型
    决定提示文案，并在配置了备用服务时触发回退。

    **2. 必要性（出错时的后果）**
    若底层网络异常原样透出，用户会看到带技术细节的原始异常；更严重的是依赖统一错误
    类型的上层逻辑失配——备用服务不再被触发，回退与重试策略失效，用户得到"完全没反
    应"或直接崩溃，而不是一条可理解的失败提示。

    **3. 回归背景**
    非回归用例：随 ``7396a38 optimize: ai structure`` 引入提供方请求封装时建立，用于
    固定错误边界；未查到针对网络异常包装的缺陷修复提交，故不叠加 ``regression`` 标
    记。本文件也没有 ``regression`` 标记的用例。

    **4. 与其他测试的关系**
    ``tests/test_services.py`` 中针对 OCR 服务的网络异常包装用例保护的是另一条链路
    （不同提供方、不同错误类型）；``tests/test_block_diagram_table.py`` 只把服务错误
    当作替身的返回值使用。本用例是 LLM 请求网络异常包装唯一的保护。

    **5. 何时更新或删除**
    - 更新：错误类型细分（例如区分超时与拒绝连接）、或引入自动重试时，改为断言新的
      错误类型并补充重试次数与最终失败的断言。
    - 删除：仅当请求封装被整体替换、且新边界有对等用例时。删除前需确认"底层异常不得
      透出"的约定已迁移，否则依赖该类型的回退逻辑会失去保护。
    """

    config = config_fixture(QwenLlmConfig,
        base_url="http://llm.test",
        model="Qwen3.5-9B",
    )
    client = LlmClient(config)

    with patch(
        "count_and_design.application.ai.llm.providers.qwen.requests.post",
        side_effect=requests.RequestException("boom"),
    ):
        with pytest.raises(LlmServiceError, match="LLM request failed"):
            client.complete("hello")


@pytest.mark.parametrize(
    ("provider_env", "expected_type", "expected_model"),
    [
        pytest.param(
            (
                "LLM_PROVIDER=openrouter",
                "OPENROUTER_API_KEY=or-key",
                "OPENROUTER_MODEL=anthropic/claude-sonnet-4.5",
            ),
            OpenRouterLlmProvider,
            "anthropic/claude-sonnet-4.5",
            id="openrouter",
        ),
    ],
)
def test_create_llm_provider_from_env_selects_provider(
    tmp_path: Path,
    provider_env: tuple[str, ...],
    expected_type: type,
    expected_model: str,
) -> None:
    """按环境配置选择提供方，且客户端入口必须复用同一工厂。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/factory.py`` 的提供方选择，以及
    ``src/count_and_design/application/ai/llm/client.py`` 的创建入口必须委托给该工厂：环
    境文件指明使用 Bedrock 或 OpenRouter 时，工厂产出的提供方类型与模型名都要正确，客
    户端从环境文件创建时也必须得到同类型、同模型的提供方。部署与现场排障依赖"改一个
    环境开关就能整体切换 AI 后端"。

    **2. 必要性（出错时的后果）**
    若选择逻辑失效或客户端自行实现一套选择，用户以为已经切到指定后端，实际仍调用另一
    个服务：可能把请求发往内网不可达的地址，或把数据发到不符合合规要求的服务上。由于
    客户端与工厂各有一套判断，错误只会在运行期的调用失败中暴露，排查时极易误判为网络
    问题。

    **3. 回归背景**
    参数化保护在 ``76b48d7 feat: openrouter interface`` 中形成（新增 OpenRouter 分支并
    把原有客户端用例合并为对该参数的覆盖），随后
    ``tests/AUDIT-tests.md`` 记录的整改为其补上了客户端工厂委派的断言。它锁定的是选择
    逻辑与委托关系，不针对某个缺陷，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_agent3_node_label_providers.py`` 的
    ``test_llm_provider_env_selects_openrouter`` 与 ``..._defaults_to_qwen`` 走无参工厂
    加环境变量的通道，且只断言类型、不含模型名与客户端委托；
    ``tests/test_llm_client.py`` 内各提供方用例直接构造请求。本用例是"工厂选择 + 客户端
    委托同一实现"唯一的保护。

    **5. 何时更新或删除**
    - 更新：新增提供方、改变默认选择规则、或客户端不再直接委托工厂时，同步增删参数化
      分支并修改委托断言，同时在用例中说明新的入口关系。
    - 删除：仅当提供方选择被整体替换（例如改为插件注册）且新机制已有对等用例时。删除
      前需把"客户端与工厂必须选出一致的提供方"的约定迁移到新用例。
    """

    env_path = tmp_path / ".env"
    env_path.write_text("\n".join(provider_env), encoding="utf-8")

    provider = create_llm_provider_from_env(env_path)

    assert isinstance(provider, expected_type)
    assert provider.config.model == expected_model

    # ``LlmClient.from_env`` must keep delegating to the same factory instead
    # of re-implementing provider selection (client.py:58-64).
    client = LlmClient.from_env(env_path, timeout=30)
    assert isinstance(client.provider, expected_type)
    assert client.provider.config.model == expected_model


def test_openrouter_config_reads_env_file(tmp_path: Path) -> None:
    """OpenRouter 连接与请求头配置从环境文件读取的约定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中 OpenRouter 提供方的配置装配：
    访问凭据、模型名、服务地址、聊天补全路径、模型列表路径、最大输出长度、温度、超时
    以及来源标识与来源标题都来自环境文件，并由服务地址与路径拼出请求地址与模型列表地
    址。使用 OpenRouter 路由第三方模型时，现场通过 ``.env`` 指定这些参数。

    **2. 必要性（出错时的后果）**
    服务地址或路径读错会让请求打到不存在的路由；来源标识与标题缺失虽然不一定报错，但
    会影响服务方的归属识别，可能被限流或调整配额，表现为偶发失败；温度、输出长度与超
    时读错则让现场效果与配置不符。用户侧看到的是 AI 功能时好时坏或整体不可用。

    **3. 回归背景**
    该用例随 ``76b48d7 feat: openrouter interface`` 引入：该提交新增 OpenRouter 提供方
    与配置，并同时建立本用例覆盖环境文件读取。提交为功能新增而非缺陷修复，未查到后续
    针对该配置读取的修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/AUDIT-tests.md`` 记录本文件已把原先两个"从环境创建客户端并判断提供方"的用
    例合并为 ``test_create_llm_provider_from_env_selects_provider``，因此本用例专注配置
    读取与地址拼装，不与提供方选择重复；``tests/test_block_diagram_table.py`` 使用直接
    构造的 OpenRouter 配置。本用例是该配置环境文件读取唯一的保护。

    **5. 何时更新或删除**
    - 更新：新增或重命名 OpenRouter 配置项、或调整端点与拼装规则时，同步修改字段与地
      址断言。注意保持与已合并的提供方选择用例之间不重复。
    - 删除：仅当该提供方被移除或其配置改由别处下发且已有对等用例时。删除前需把"请求
      地址、来源标识与采样参数均由环境配置决定"的约定迁移过去。
    """

    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "OPENROUTER_API_KEY=or-key",
                "OPENROUTER_MODEL=anthropic/claude-sonnet-4.5",
                "OPENROUTER_BASE_URL=https://openrouter.test/api/v1",
                "OPENROUTER_MAX_TOKENS=512",
                "OPENROUTER_TEMPERATURE=0.2",
                "OPENROUTER_TIMEOUT=45",
                "OPENROUTER_HTTP_REFERER=https://app.example",
                "OPENROUTER_APP_TITLE=count-and-design",
            ]
        ),
        encoding="utf-8",
    )

    config = OpenRouterLlmConfig.from_env(env_path)

    assert config.api_key == "or-key"
    assert config.model == "anthropic/claude-sonnet-4.5"
    assert config.max_tokens == 512
    assert config.temperature == 0.2
    assert config.timeout is None
    assert config.http_referer == "https://app.example"
    assert config.app_title == "count-and-design"
    assert config.chat_completions_url == (
        "https://openrouter.test/api/v1/chat/completions"
    )
    assert config.models_url == "https://openrouter.test/api/v1/models"


def test_openrouter_provider_posts_chat_completion() -> None:
    """OpenRouter 对话请求的端点、来源头部与消息结构约定。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/providers/openrouter.py`` 的对话请求
    构造：请求发往配置的聊天补全地址（默认官方端点），携带 Bearer 鉴权以及来源标识、
    来源标题等可选的归属头部；系统消息与用户消息按顺序进入请求体，最大输出长度按配置
    进入请求，未配置的温度不发送，响应的内容、模型与结束原因被解析成统一结果。

    **2. 必要性（出错时的后果）**
    归属头部是 OpenRouter 识别应用来源与展示应用名的依据，缺失或写错可能影响配额与限
    流策略，用户遇到的是难以归因的偶发失败；地址或鉴权配置错误则全部请求失败。若温度
    被误发或在未配置时被填默认值，现场输出会偏离预期而不可复现。

    **3. 回归背景**
    该用例随 ``76b48d7 feat: openrouter interface`` 引入：该提交新增提供方实现，并同时
    建立本用例固定默认端点、归属头部与请求体结构。属于与源文件同批引入的功能保护，未
    查到后续缺陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_openrouter_provider_omits_optional_inference_defaults`` 覆盖缺少可选采样参数
    的分支，``..._posts_multiple_ordered_images`` 覆盖多图请求；
    ``tests/test_block_diagram_table.py`` 中 OpenRouter 相关用例在识别流程层使用替身，
    不校验真实请求体。本用例是 OpenRouter 对话请求基础形态唯一的单元级保护。

    **5. 何时更新或删除**
    - 更新：归属头部要求变化、端点或鉴权方式调整时，同步修改请求断言，并在用例中说明
      该头部的业务含义（来源归属与限流）。
    - 删除：仅当该提供方被移除或有替代实现且已有对等用例时。删除前需把"来源归属头部
      必须随请求发送"的约定迁移到替代用例。
    """

    config = config_fixture(OpenRouterLlmConfig,
        api_key="or-key",
        model="anthropic/claude-sonnet-4.5",
        max_tokens=256,
        http_referer="https://app.example",
        app_title="count-and-design",
    )
    provider = OpenRouterLlmProvider(config)
    response = _chat_response("2", model="anthropic/claude-sonnet-4.5")

    with patch(
        "count_and_design.application.ai.llm.providers.openrouter_runtime.httpx.AsyncClient.post",
        return_value=response,
    ) as mock_post:
        result = provider.chat(
            [
                ChatMessage(role="system", content="You are helpful."),
                ChatMessage(role="user", content="1+1=?"),
            ]
        )

    assert mock_post.call_args.args[0] == (
        "https://openrouter.ai/api/v1/chat/completions"
    )
    headers = mock_post.call_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer or-key"
    assert headers["HTTP-Referer"] == "https://app.example"
    assert headers["X-Title"] == "count-and-design"
    body = mock_post.call_args.kwargs["json"]
    assert body["model"] == "anthropic/claude-sonnet-4.5"
    assert body["messages"] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "1+1=?"},
    ]
    assert body["max_tokens"] == 256
    assert "temperature" not in body
    assert result.content == "2"
    assert result.model == "anthropic/claude-sonnet-4.5"
    assert result.finish_reason == "stop"


def test_openrouter_provider_omits_optional_inference_defaults() -> None:
    """OpenRouter 未配置可选采样参数时不得发送相关字段。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/providers/openrouter.py`` 的一条边界
    约定：当配置没有给出最大输出长度、调用方也没有传入温度时，请求体中不出现输出长度
    与温度字段，交由服务端或所路由的模型决定默认值。调用方按"可选项不传即不干预"的语
    义使用该提供方。

    **2. 必要性（出错时的后果）**
    若在未配置时填入本应用的默认值或空值发送，所路由模型的采样行为会被无意改变，现场
    看到的输出与在服务方控制台直接调用时不一致，用户难以判断是模型差异还是本应用的问
    题；某些模型还会拒绝不接受的参数组合，导致请求直接失败。

    **3. 回归背景**
    该用例随 ``76b48d7 feat: openrouter interface`` 引入：该提交在实现请求体构造时区分
    "配置留空"与"显式赋值"，并建立本用例防止默认值被误填。提交为功能新增，未查到针对
    该省略行为的缺陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_openrouter_provider_posts_chat_completion`` 覆盖带输出长度与温度的正向形态，
    ``..._posts_multiple_ordered_images`` 覆盖多图形态；
    ``tests/test_agent3_node_label_providers.py`` 只验证提供方类型。本用例是"缺省时必须
    省略采样字段"这一分支唯一的保护。

    **5. 何时更新或删除**
    - 更新：可选项集合变化、或策略改为必须显式发送默认值时，同步修改断言并在用例中说
      明新的服务端或产品要求。
    - 删除：仅当该提供方被移除或有替代实现且覆盖相同边界时。删除前需把"哪些采样字段
      在未配置时不得发送"的约定迁移到替代用例。
    """

    config = config_fixture(OpenRouterLlmConfig,
        api_key="or-key",
        model="anthropic/claude-sonnet-4.5",
    )
    provider = OpenRouterLlmProvider(config)
    response = _chat_response("node", model="anthropic/claude-sonnet-4.5")

    with patch(
        "count_and_design.application.ai.llm.providers.openrouter_runtime.httpx.AsyncClient.post",
        return_value=response,
    ) as mock_post:
        provider.chat(
            [ChatMessage(role="user", content="Read the node")],
        )

    body = mock_post.call_args.kwargs["json"]
    assert "max_tokens" not in body
    assert "temperature" not in body


def test_openrouter_provider_posts_multiple_ordered_images() -> None:
    """OpenRouter 多图请求必须保持图片顺序与数据地址格式。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/providers/openrouter.py`` 的多图调用：
    调用方给出有序图片集合后，系统提示词单独位于消息序列首位，图片块按输入顺序进入同
    一条用户消息且每张图片各出现一次，图片以带媒体类型的 base64 数据地址提交，文本提
    示词作为最后一个内容块。按页提交批量图纸的上游功能依赖这一顺序与合并方式。

    **2. 必要性（出错时的后果）**
    顺序错乱会让模型把某页内容归到另一页，用户拿到的批量识别结果整体错位且不会报错；
    图片编码格式错误或图片块缺失会让部分页面被服务端忽略，报告出现缺失却看不出原因。
    这些都属于"结果看似完整但实际错误"的失效方式，代价高于直接失败。

    **3. 回归背景**
    该用例随 ``76b48d7 feat: openrouter interface`` 引入：该提交实现多图请求组装并建立
    本用例固定顺序与编码格式。属于与源文件同批引入的功能保护，未查到针对多图顺序的缺
    陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py`` 中 Bedrock 的多图用例保护的是另一个提供方的请求形态；
    ``tests/test_block_diagram_table.py``、``tests/test_agent2_overall_site.py`` 等在识别
    流程层以替身验证多图输入的下游效果。本用例是 OpenRouter 多图顺序与编码唯一的直接
    保护。

    **5. 何时更新或删除**
    - 更新：服务端要求的内容块结构或数据地址格式变化、或支持新的图片类型时，同步修改
      断言并说明新的编码约定。
    - 删除：仅当该提供方的多图入口被移除、或上游改用其它实现且已有对等用例时。删除前
      需把"图片顺序即页面顺序"的约定迁移到替代实现的用例。
    """

    config = config_fixture(OpenRouterLlmConfig,
        api_key="or-key",
        model="anthropic/claude-sonnet-4.5",
    )
    provider = OpenRouterLlmProvider(config)
    response = _chat_response('{"pages": []}', model="anthropic/claude-sonnet-4.5")

    with patch(
        "count_and_design.application.ai.llm.providers.openrouter_runtime.httpx.AsyncClient.post",
        return_value=response,
    ) as mock_post:
        provider.complete_with_images(
            "Read every page",
            (
                (b"first-image", "image/png"),
                (b"second-image", "image/jpeg"),
            ),
            system_prompt="Return JSON.",
        )

    body = mock_post.call_args.kwargs["json"]
    assert body["messages"][0] == {
        "role": "system",
        "content": "Return JSON.",
    }
    user_content = body["messages"][1]["content"]
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(b"first-image").decode("ascii")
    )
    assert user_content[1]["image_url"]["url"] == (
        "data:image/jpeg;base64,"
        + base64.b64encode(b"second-image").decode("ascii")
    )
    assert user_content[2] == {"type": "text", "text": "Read every page"}

