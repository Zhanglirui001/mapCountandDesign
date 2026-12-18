"""OpenRouter model chain: primary model first, fallback model on no answer.

Agent2 table extraction and Agent3 Node-name reading both read images with
the OpenRouter provider. Those flows call ``deepseek/deepseek-v4.1-flash-1017:
nitro`` first and retry the very same request on ``z-ai/glm-5.3-flash``
whenever the primary request yields nothing usable (empty content, a length
limit, a timeout or an HTTP failure). These tests pin that chain at the
provider boundary, with the HTTP call patched, so they never touch the
network.
"""

from __future__ import annotations

from config_fixtures import config_fixture

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import httpx

from count_and_design.application.ai import (
    LlmServiceError,
    OpenRouterLlmConfig,
    OpenRouterLlmProvider,
)

pytestmark = pytest.mark.unit

_POST_PATH = (
    "count_and_design.application.ai.llm.providers.openrouter_runtime.httpx.AsyncClient.post"
)

_PRIMARY = "deepseek/deepseek-v4.1-flash-1017:nitro"
_FALLBACK = "z-ai/glm-5.3-flash"
_TRANSPORT_ATTEMPTS = 3


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Keep the host machine and the working copy's .env out of assertions."""

    for name in (
        "ENV_FILE",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    yield


def _chat_response(
    content: str = "",
    *,
    model: str = _PRIMARY,
    finish_reason: str = "stop",
    status_code: int = 200,
) -> Mock:
    response = Mock(
        status_code=status_code,
        text="server error" if status_code >= 400 else "",
    )
    response.json.return_value = {
        "id": "chatcmpl-test",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {},
    }
    return response


def _provider(
    *,
    model: str = _PRIMARY,
    fallback_model: str = _FALLBACK,
) -> OpenRouterLlmProvider:
    return OpenRouterLlmProvider(
        config_fixture(OpenRouterLlmConfig,
            api_key="or-key",
            model=model,
            fallback_model=fallback_model,
        )
    )


def _models_called(mock_post) -> list[str]:
    return [call.kwargs["json"]["model"] for call in mock_post.call_args_list]


def _read_image(provider: OpenRouterLlmProvider):
    return provider.complete_with_image(
        "Read the table",
        b"\x89PNG-fake",
        mime_type="image/png",
        system_prompt="Return JSON.",
        max_completion_tokens=12000,
    )


def test_openrouter_default_model_chain_prefers_deepseek_then_glm(
    tmp_path: Path,
) -> None:
    """出厂默认必须先调用 DeepSeek，再把 GLM 作为兜底模型。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中 OpenRouter 模型链的默认值：
    未做任何环境覆盖时，主模型是 ``deepseek/deepseek-v4.1-flash-1017:nitro``，兜底模型是
    ``z-ai/glm-5.3-flash``；环境文件可用 ``OPENROUTER_MODEL`` 与
    ``OPENROUTER_FALLBACK_MODEL`` 分别覆盖两者。

    **2. 必要性（出错时的后果）**
    这条默认值是 Agent2 读表与 Agent3 读 Node 名称的出厂路径。若兜底模型被写空，主模型
    偶发超时或返回空内容时就不会有任何补救，现场表现为整页识别直接失败或全部 Node 名称
    为空；若默认主模型被悄悄改回 GLM，就退化成本次变更之前的单模型路径，用户拿不到
    DeepSeek 的识别结果，且日志里看不出差异。

    **3. 回归背景**
    非回归用例：模型链由本次变更引入（把原先只调用 ``z-ai/glm-5.3-flash`` 的单模型流程改为
    主模型 + 兜底模型），用例与实现同批落地，用于锁定出厂默认值与环境覆盖通道，不针对
    某个已修复缺陷。

    **4. 与其他测试的关系**
    ``tests/test_agent2_overall_site.py`` 与 ``tests/test_block_diagram_table.py`` 在各自
    配置类上验证同一组默认值与传递链路，``test_agent3_node_label_providers.py`` 验证工厂
    仍产出带兜底配置的 OpenRouter 提供方。本用例是"模型链默认值与环境解析"的唯一保护。

    **5. 何时更新或删除**
    - 更新：更换默认主模型或兜底模型、或模型链改为多级时，同步修改常量与断言，并在
      提交说明中写明对现场成本与耗时的影响。
    - 删除：仅当 OpenRouter 不再承担 Agent2/Agent3 的读图职责时；删除前应把"主模型失败
      必须有兜底"的约定迁移到新的提供方用例。
    """

    config = config_fixture(OpenRouterLlmConfig, api_key="or-key")

    assert config.model == _PRIMARY
    assert config.fallback_model == _FALLBACK

    env_path = tmp_path / "chain.env"
    env_path.write_text(
        "OPENROUTER_API_KEY=env-key\n"
        "OPENROUTER_MODEL=openrouter/primary\n"
        "OPENROUTER_FALLBACK_MODEL=openrouter/fallback\n",
        encoding="utf-8",
    )
    parsed = OpenRouterLlmConfig.from_env(env_path)

    assert parsed.model == "openrouter/primary"
    assert parsed.fallback_model == "openrouter/fallback"


def test_openrouter_primary_answer_skips_fallback() -> None:
    """主模型给出内容时不得再调用兜底模型。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 的模型链入口：主模型第一次就返回可用的
    非空内容时，请求次数必须恰好一次，返回结果保留主模型的原始内容，且结果里不出现
    兜底诊断信息。

    **2. 必要性（出错时的后果）**
    正常路径占绝大多数。如果每次成功也额外调用一次兜底模型，读表与读 Node 名称的调用
    量与费用直接翻倍，耗时也大幅上升，而结果没有任何改善；这类退化不会报错，只能在
    账单与耗时上体现。

    **3. 回归背景**
    非回归用例：模型链由本次变更引入，本用例固定"成功不重试"这一半行为，避免兜底逻辑
    退化为无条件双调用。

    **4. 与其他测试的关系**
    ``test_openrouter_empty_primary_retries_fallback_model`` 覆盖需要兜底的另一半；
    ``tests/test_llm_client.py`` 的 OpenRouter 用例只校验请求体形态，不涉及调用次数。

    **5. 何时更新或删除**
    - 更新：若改为"始终双模型投票"等新策略，重写本用例并说明新的调用次数预期。
    - 删除：仅当提供方不再有模型链时；删除前需把"成功路径只调用一次"的约定迁走。
    """

    provider = _provider()
    response = _chat_response('{"ok": true}', model=_PRIMARY)

    with patch(_POST_PATH, return_value=response) as mock_post:
        result = _read_image(provider)

    assert _models_called(mock_post) == [_PRIMARY]
    assert result.content == '{"ok": true}'
    assert result.model == _PRIMARY
    assert "model_fallback" not in result.raw


def test_openrouter_empty_primary_retries_fallback_model() -> None:
    """主模型返回空内容时，必须用同一请求立即改调 GLM。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 的核心兜底约定：主模型返回空内容（或纯空白）
    时，同一次调用内向兜底模型重发完全相同的请求体（除模型名外），并把兜底结果作为本次
    调用的结果返回；结果的 ``raw["model_fallback"]`` 记录主模型名、失败原因与兜底模型名。

    **2. 必要性（出错时的后果）**
    空内容是这条链路最常见的失败形态（推理模型把输出预算耗在思考上，或服务端意外返回
    空字符串）。若空内容被当成正常结果直接返回，Agent2 会解释为"模型没有读出表格"并让
    整页识别失败，Agent3 会把该 Node 当作无名称留待人工复核；现场看到的是一整批缺失，
    却没有任何提示指向模型侧。改调兜底模型能让同一次识别继续完成。

    **3. 回归背景**
    非回归用例：兜底流程由本次变更引入，取代原先"空结果即为最终结果"的单模型行为，用例
    与实现同批落地。

    **4. 何时更新或删除**
    - 更新：兜底诊断字段改名、或重试改为携带额外提示词时，同步修改断言。
    - 删除：仅当模型链被移除时；删除前需把"空结果必须立即改调兜底模型"的约定迁走。
    """

    provider = _provider()
    responses = [
        _chat_response("", model=_PRIMARY),
        _chat_response('{"rows": []}', model=_FALLBACK),
    ]

    with patch(_POST_PATH, side_effect=responses) as mock_post:
        result = _read_image(provider)

    assert _models_called(mock_post) == [_PRIMARY, _FALLBACK]
    primary_body = mock_post.call_args_list[0].kwargs["json"]
    fallback_body = mock_post.call_args_list[1].kwargs["json"]
    assert {
        key: value for key, value in primary_body.items() if key != "model"
    } == {
        key: value for key, value in fallback_body.items() if key != "model"
    }
    assert result.content == '{"rows": []}'
    assert result.model == _FALLBACK
    assert result.raw["model_fallback"] == {
        "primary_model": _PRIMARY,
        "primary_failure": "returned an empty result",
        "fallback_model": _FALLBACK,
        "fallback_empty": False,
    }


def test_openrouter_timeout_primary_retries_fallback_model() -> None:
    """主模型调用超时时，必须立即改调兜底模型而不是让整次识别失败。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 对传输层异常的处理：主模型请求抛出超时异常
    （HTTPX 的传输层异常）时，只要总时限还有余量，提供方要用同一请求
    改调兜底模型；兜底成功时返回其结果，诊断信息说明主模型是"failed"而非"空结果"。

    **2. 必要性（出错时的后果）**
    超时是长耗时视觉请求的常态风险（图纸大、模型排队、:nitro 路由抖动）。若超时直接上抛，
    Agent2 会把整页识别判为失败、Agent3 会中断该页的 Node 读取，用户只能整页重跑；而
    兜底模型往往在同一时间可用，本可以继续完成。

    **3. 回归背景**
    非回归用例：超时兜底随本次变更引入，属于"任何原因导致无结果都改调兜底模型"这一约定的
    一部分，用例与实现同批落地。

    **4. 与其他测试的关系**
    ``test_openrouter_http_error_primary_retries_fallback_model`` 覆盖 HTTP 错误码分支，
    ``test_openrouter_both_models_fail_raises_error_naming_both`` 覆盖两者都失败时仍要报错
    的分支；``tests/test_llm_client.py`` 的 Qwen 用例保护的是另一个提供方的异常包装。

    **5. 何时更新或删除**
    - 更新：错误类型细分（例如区分超时与连接拒绝并设置不同超时策略）时，同步修改异常类型。
    - 删除：仅当提供方不再把传输异常纳入兜底范围时；删除前应说明超时的新处理方式。
    """

    provider = _provider()
    timeouts = [httpx.ReadTimeout("read timed out")] * _TRANSPORT_ATTEMPTS
    responses = [*timeouts, _chat_response("INV2001-CBX-01", model=_FALLBACK)]

    with patch(_POST_PATH, side_effect=responses) as mock_post:
        result = _read_image(provider)

    assert _models_called(mock_post) == [_PRIMARY] * _TRANSPORT_ATTEMPTS + [_FALLBACK]
    assert result.content == "INV2001-CBX-01"
    assert result.raw["model_fallback"]["primary_failure"].startswith("failed:")
    assert "read timed out" in result.raw["model_fallback"]["primary_failure"]


def test_openrouter_truncated_primary_retries_fallback_model() -> None:
    """主模型因输出长度上限被截断时，必须按"无结果"改调兜底模型。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 对截断响应的判定：``finish_reason`` 为
    ``length``（或 ``max_tokens``）时，即使返回了半截文本也视为没有得到答案，立即改调
    兜底模型，并返回兜底模型的完整答案。

    **2. 必要性（出错时的后果）**
    Agent2 总表与 Agent3 组串表提取都要求完整 JSON。推理模型一旦把预算耗在思考上，常见
    结果是半截 JSON 加 ``finish_reason=length``；若把它当正常结果，下游解析失败后只能整页
    重跑，重跑仍可能被同一预算截断。把截断当作空结果改调兜底模型，才能在同一请求内拿到
    可解析的答案。

    **3. 回归背景**
    非回归用例：截断判定随本次变更引入，属于"长度限制等任何原因导致结果为空"这一约定的
    落地，用例与实现同批落地。

    **4. 与其他测试的关系**
    ``test_openrouter_empty_primary_retries_fallback_model`` 覆盖纯空内容，
    ``test_openrouter_primary_answer_skips_fallback`` 保证正常完整答案不会被误判为截断。

    **5. 何时更新或删除**
    - 更新：新增表示截断的结束原因取值时，扩展判定集合并同步本用例。
    - 删除：仅当不再把截断视为无结果时；删除前需说明截断响应的新处理方式。
    """

    provider = _provider()
    responses = [
        _chat_response('{"rows": [', model=_PRIMARY, finish_reason="length"),
        _chat_response('{"rows": []}', model=_FALLBACK),
    ]

    with patch(_POST_PATH, side_effect=responses) as mock_post:
        result = _read_image(provider)

    assert _models_called(mock_post) == [_PRIMARY, _FALLBACK]
    assert result.content == '{"rows": []}'
    assert result.raw["model_fallback"]["primary_failure"] == (
        "returned an empty result"
    )


def test_openrouter_http_error_primary_retries_fallback_model() -> None:
    """主模型返回 HTTP 错误时，必须改调兜底模型。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 的状态码处理：主模型请求得到非 2xx 响应
    （服务端过载、模型不可用、限流等）时，不得直接把错误上抛，而要用同一请求改调兜底
    模型；兜底成功则正常返回内容。

    **2. 必要性（出错时的后果）**
    单个模型在 OpenRouter 上偶发 5xx 或限流很常见，且往往只影响该模型。若错误直接上抛，
    Agent2 会把整页识别判为失败、Agent3 会中断该页的 Node 读取；而换一个模型通常立即
    恢复，这是兜底模型最直接的价值。

    **3. 回归背景**
    非回归用例：HTTP 错误兜底随本次变更引入，与超时、空内容、截断共同组成"任何原因导致
    无结果都改调兜底模型"的约定。

    **4. 与其他测试的关系**
    ``test_openrouter_timeout_primary_retries_fallback_model`` 覆盖传输超时，
    ``test_openrouter_primary_failure_without_fallback_still_raises`` 覆盖未配置兜底模型时
    仍要按原有行为报错。

    **5. 何时更新或删除**
    - 更新：状态码分类策略变化（例如 4xx 不再重试）时，同步修改用例与说明。
    - 删除：仅当提供方不再对 HTTP 错误做兜底时。
    """

    provider = _provider()
    responses = [
        _chat_response("", model=_PRIMARY, status_code=502),
        _chat_response("INV3001-LBD-02", model=_FALLBACK),
    ]

    with patch(_POST_PATH, side_effect=responses) as mock_post:
        result = _read_image(provider)

    assert _models_called(mock_post) == [_PRIMARY, _FALLBACK]
    assert result.content == "INV3001-LBD-02"
    assert "HTTP 502" in result.raw["model_fallback"]["primary_failure"]


def test_openrouter_both_models_fail_raises_error_naming_both() -> None:
    """主模型与兜底模型都以异常失败时，错误信息必须同时点名两个模型。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 的失败契约：主模型异常、兜底模型也异常时，
    抛出 ``LlmServiceError``，消息同时包含主模型名、主模型失败原因与兜底模型名，调用方据
    此能判断问题不在某一个模型上。

    **2. 必要性（出错时的后果）**
    两个模型同时失败通常意味着凭据、网络或服务端整体故障。若错误只提兜底模型，排障会被
    引向错误的模型；若吞掉错误返回空结果，Agent2/Agent3 会把它当成"图纸里没有内容"，
    表错过真正的配置问题，而且日志里没有任何线索。

    **3. 回归背景**
    非回归用例：双模型失败的错误契约随本次变更引入；此前单模型的错误信息由提供方原样
    上抛，本用例确保兜底逻辑没有吞掉它。

    **4. 何时更新或删除**
    - 更新：错误信息格式或异常类型变化时同步修改；若新增第三次尝试，需扩展消息断言。
    - 删除：仅当模型链被移除时。
    """

    provider = _provider()
    timeouts = [httpx.ReadTimeout("read timed out")] * _TRANSPORT_ATTEMPTS
    responses = [*timeouts, _chat_response("", status_code=503, model=_FALLBACK)]

    with patch(_POST_PATH, side_effect=responses) as mock_post:
        with pytest.raises(LlmServiceError) as excinfo:
            _read_image(provider)

    assert _models_called(mock_post) == [_PRIMARY] * _TRANSPORT_ATTEMPTS + [_FALLBACK]
    message = str(excinfo.value)
    assert _PRIMARY in message
    assert _FALLBACK in message
    assert "HTTP 503" in message


def test_openrouter_empty_fallback_model_disables_retry() -> None:
    """兜底模型配置为空字符串时必须保留单模型行为。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 的关闭开关：``fallback_model`` 为空时不做
    任何兜底请求，空结果原样返回，保持本次变更之前的行为。

    **2. 必要性（出错时的后果）**
    留空是部署方显式关闭兜底的唯一方式。若空了仍去请求（模型名为空），请求会因缺少
    模型标识被服务端拒绝，反而把原本"安静的失败"变成报错；若空值被当成默认兜底模型，
    部署方无法用配置关闭这条链路。

    **3. 回归背景**
    非回归用例：关闭开关随本次变更引入，保证旧部署可以通过留空维持单模型路径。

    **4. 何时更新或删除**
    - 更新：若关闭方式改为独立布尔开关，同步修改用例与配置说明。
    - 删除：仅当不再支持关闭兜底时。
    """

    provider = _provider(fallback_model="")

    with patch(_POST_PATH, return_value=_chat_response("")) as mock_post:
        result = _read_image(provider)

    assert _models_called(mock_post) == [_PRIMARY]
    assert result.content == ""


def test_openrouter_primary_failure_without_fallback_still_raises() -> None:
    """未配置兜底模型时，主模型失败仍按原行为抛出 ``LlmServiceError``。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 的向后兼容：兜底模型留空且主模型请求失败时，
    ``LlmServiceError`` 必须原样上抛（消息保持提供方原文），调用方原有的错误处理路径
    完全不变。

    **2. 必要性（出错时的后果）**
    关闭兜底的部署与所有既有调用方都依赖这个异常来区分"请求失败"与"模型没读到内容"。
    若它被兜底逻辑吞掉或包装成别的异常类型，Agent2 的失败提示与 Agent3 的整页中断逻辑
    会失效，用户看到的是"没有结果"而不是"调用失败"。

    **3. 回归背景**
    非回归用例：本用例固定本次变更之前的单模型错误行为，确保新增兜底没有改变无兜底配置
    下的语义。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py`` 的 OpenRouter 用例覆盖成功路径与请求体；
    ``test_openrouter_both_models_fail_raises_error_naming_both`` 覆盖带兜底模型时的双模型
    错误信息。

    **5. 何时更新或删除**
    - 更新：异常类型或消息前缀变化时同步修改。
    - 删除：仅当 OpenRouter 失败不再抛 ``LlmServiceError`` 时。
    """

    provider = _provider(fallback_model="")

    with patch(
        _POST_PATH,
        return_value=_chat_response("", status_code=500),
    ) as mock_post:
        with pytest.raises(LlmServiceError, match="HTTP 500"):
            _read_image(provider)

    assert _models_called(mock_post) == [_PRIMARY]


def test_openrouter_batch_images_use_fallback_model() -> None:
    """多图批量读表也必须走同一条模型链。

    **1. 目的 / 保护的约定**
    保护 ``.../llm/providers/openrouter.py`` 的多图入口：批量识别（Agent2 一次提交多张表格
    切图）与单图入口共用模型链，主模型空结果时同样改调兜底模型，且所有图片仍按原顺序
    进入兜底请求。

    **2. 必要性（出错时的后果）**
    批量路径是 Agent2 在整站多表场景下的主要入口。若兜底只接在单图入口上，批量识别遇到
    空结果会直接失败，且失败方式与单页不同，现场很难判断是模型问题还是批量参数问题；
    图片顺序若在重发时丢失，兜底结果会被归到错误的页。

    **3. 回归背景**
    非回归用例：多图入口的兜底随本次变更引入，锁定"两个入口共用同一模型链"的约定。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py::test_openrouter_provider_posts_multiple_ordered_images``
    保护多图请求体的顺序与编码，本用例只在其上验证模型链；单图行为由
    ``test_openrouter_empty_primary_retries_fallback_model`` 覆盖。

    **5. 何时更新或删除**
    - 更新：批量入口签名或图片组织方式变化时同步修改。
    - 删除：仅当批量识别不再走 OpenRouter 时。
    """

    provider = _provider()
    responses = [_chat_response("", model=_PRIMARY), _chat_response('{"pages": []}')]

    with patch(_POST_PATH, side_effect=responses) as mock_post:
        result = provider.complete_with_images(
            "Read every page",
            ((b"first-image", "image/png"), (b"second-image", "image/jpeg")),
            system_prompt="Return JSON.",
        )

    assert _models_called(mock_post) == [_PRIMARY, _FALLBACK]
    fallback_user_content = mock_post.call_args_list[1].kwargs["json"]["messages"][-1]
    image_urls = [
        block["image_url"]["url"]
        for block in fallback_user_content["content"]
        if block.get("type") == "image_url"
    ]
    assert len(image_urls) == 2
    assert result.content == '{"pages": []}'
