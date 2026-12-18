from __future__ import annotations

from config_fixtures import config_fixture

from pathlib import Path
from threading import Barrier, Event, Lock
from unittest.mock import Mock, patch

import pytest

from count_and_design.application.ai import (
    DRAWING_CLASSIFICATION_PROMPT,
    EmbeddingClient,
    EmbeddingConfig,
    EmbeddingResult,
    EmbeddingServiceError,
    embed_drawing_image,
)
from count_and_design.application.config import ConfigError
from conftest import models_response as _models_response


pytestmark = pytest.mark.unit

_EMBED_ENV_NAMES = [
    "ENV_FILE",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_ENDPOINT_PATH",
    "EMBEDDING_MODELS_PATH",
    "EMBEDDING_MODEL",
    "AGENT1_EMBEDDING_TIMEOUT_SECONDS",
    "EMBEDDING_MODEL_PROBE_TIMEOUT",
    "EMBEDDING_MAX_CONCURRENCY",
    "EMBEDDING_DIMENSIONS",
    "EMBEDDING_ENCODING_FORMAT",
    "EMBEDDING_IMAGE_DETAIL",
    "EMBEDDING_ADD_GENERATION_PROMPT",
    "EMBEDDING_SYSTEM_PROMPT",
]


@pytest.fixture(autouse=True)
def clear_embedding_env(monkeypatch):
    for name in _EMBED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    yield
    for name in _EMBED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _embedding_response(vector=None, *, model: str = "embed-model", status_code: int = 200):
    response = Mock(status_code=status_code, text="server error" if status_code >= 400 else "")
    response.json.return_value = {
        "model": model,
        "data": [
            {
                "index": 0,
                "embedding": vector or [0.1, 0.2, 0.3],
            }
        ],
    }
    return response


def test_embedding_config_reads_env_file(tmp_path: Path) -> None:
    """嵌入配置必须把部署文件里的每一项都映射到运行期配置对象。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中 ``EmbeddingConfig.from_env``
    的字段映射，以及由基地址与路径拼出的嵌入、模型列表两个地址。运维在现场用配置文件
    下发嵌入服务地址、模型名、超时、并发数、向量维度、编码格式与系统提示词；Agent1 图纸
    分类、命令行脚本 ``test_scripts/run_embedding.py`` 以及 ``EmbeddingClient`` 的默认
    构造都经由这个入口读取它们，因此"配置文件里写的值就是程序实际使用的值"是部署约定。

    **2. 必要性（出错时的后果）**
    任何一项映射错位或回落到内置默认值，都会造成"现场改了配置却没反应"：地址读错会连到
    错误的推理服务；维度或编码格式读错会让返回向量与打包的类别向量对不上，Agent1 把图纸
    页面判成低置信或错误类别，后续统计全部失真；超时与并发读错则表现为大批量 PDF 长时间
    卡住或超时失败。这类故障通常不报错，只留下难以定位的错误结果。

    **3. 回归背景**
    非回归用例。该配置随 ``43bc1d6 feat: add configurable AI service framework`` 建立；
    ``522b8cb feat: Enhance Agent1 page classification with thumbnail support and improved
    rendering logic`` 移除了其中的图片细节与生成提示两项设置，本用例同步删掉对应断言；
    此后未再因缺陷修复改动，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_env.py`` 保护的是环境变量与配置文件的发现、叠加和优先级，不检查嵌入配置
    各字段的落值；``tests/test_ai_statistics_agent1.py`` 断言的是另一个配置类（图纸分类的
    并发策略）；``tests/test_llm_client.py`` 的 ``test_llm_config_reads_env_file`` 覆盖
    同构但不同的 LLM 配置。本用例是嵌入服务配置字段映射的唯一保护。

    **5. 何时更新或删除**
    - 更新：新增或重命名嵌入配置项、改变地址拼接规则时，在此增删对应断言；不要为了让新
      默认值通过而删掉既有字段的检查。
    - 删除：仅当嵌入配置改为不由配置文件驱动（例如统一配置中心）时。删除前应把"现场配置
      必须完整映射到运行期配置"的约定迁移到新配置入口的用例。
    """

    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "EMBEDDING_BASE_URL=http://embed.test",
                "EMBEDDING_ENDPOINT_PATH=/v1/embeddings",
                "EMBEDDING_MODELS_PATH=/v1/models",
                "EMBEDDING_MODEL=vl-embedding",
                "AGENT1_EMBEDDING_TIMEOUT_SECONDS=9.5",
                "EMBEDDING_MODEL_PROBE_TIMEOUT=2.5",
                "EMBEDDING_MAX_CONCURRENCY=4",
                "EMBEDDING_DIMENSIONS=128",
                "EMBEDDING_ENCODING_FORMAT=float",
                "EMBEDDING_SYSTEM_PROMPT=Represent input.",
            ]
        ),
        encoding="utf-8",
    )

    config = EmbeddingConfig.from_env(env_path)

    assert config.endpoint_url == "http://embed.test/v1/embeddings"
    assert config.models_url == "http://embed.test/v1/models"
    assert config.model == "vl-embedding"
    assert config.timeout == 9.5
    assert config.model_probe_timeout == 2.5
    assert config.max_concurrency == 4
    assert config.dimensions == 128
    assert config.system_prompt == "Represent input."


def test_embedding_config_requires_base_url(tmp_path: Path) -> None:
    """缺少嵌入服务基地址时必须在装配阶段点名报错。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中 ``EmbeddingConfig.from_env``
    对必填项的处理：配置里没有嵌入服务基地址时抛出配置错误，并指明缺失的是哪一项。应用
    启动装配配置，以及未显式传入客户端的 Agent1 分类流程，都依赖它尽早失败。

    **2. 必要性（出错时的后果）**
    若缺失基地址被静默接受（空串或占位默认值），问题会推迟到真正发起嵌入请求时才爆发，
    用户看到的是连接失败、地址解析错误或请求了一个不存在的服务，而控制台不提示"配置
    缺项"，排查时会误判为服务端故障或网络问题；更糟的是若回落到某个可用地址，请求会被
    发往非预期的服务。无法在启动时判出，等于把配置错误伪装成运行期网络故障。

    **3. 回归背景**
    非回归用例：随 ``43bc1d6 feat: add configurable AI service framework`` 引入必填校验
    时建立，用于固定"缺项即报错并点名"。此后未因缺陷修复改动，故不叠加 ``regression``
    标记。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py`` 的 ``test_llm_config_requires_provider_env_var`` 保护同类
    但不同配置（LLM 提供方必填项）的缺项报错；本文件第一条用例只验证配置齐全时的映射，
    不覆盖缺项路径。本用例是嵌入基地址必填这一行为的唯一保护。

    **5. 何时更新或删除**
    - 更新：必填项集合或错误类型变化（例如基地址改为可选并有明确默认）时，同步调整期望与
      该约定。
    - 删除：仅当嵌入配置不再要求基地址、或改由统一的配置校验覆盖时。删除前应确认新校验
      能在启动时点名缺项。
    """

    env_path = tmp_path / ".env"
    env_path.write_text("EMBEDDING_MODEL=vl-embedding\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="EMBEDDING_BASE_URL"):
        EmbeddingConfig.from_env(env_path)


def test_embed_text_sends_openai_compatible_completion_request() -> None:
    """文本嵌入请求必须按 OpenAI 兼容协议构造，且不携带鉴权头。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/providers/openai.py`` 中文本嵌入
    的请求构造：请求发往配置拼出的嵌入地址，正文携带待嵌入文本、配置的模型名、向量维度
    与编码格式，超时取自配置；内网嵌入服务不需要鉴权，因此请求头中不出现授权信息。
    ``EmbeddingClient`` 的文本嵌入能力经此实现对下游可用。

    **2. 必要性（出错时的后果）**
    字段名或取值不符合服务端约定时，服务会直接拒绝请求，表现为 AI 统计整体失败；维度或
    编码格式发错，即使请求成功，返回向量也与打包的类别向量不在同一空间，分类分数失真；
    若误加了授权头，内网无鉴权的服务可能直接拒绝；超时未按配置发送，现场调大超时后仍会
    被过早掐断，在慢服务上表现为反复超时。

    **3. 回归背景**
    非回归用例：文本嵌入请求随 ``43bc1d6 feat: add configurable AI service framework``
    引入，``7396a38 optimize: ai structure`` 重组目录时保持不变。未发现针对该请求体的缺陷
    修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同一文件的图片嵌入用例覆盖的是聊天式图片请求体，输入通道与消息结构不同；
    ``tests/test_ai_statistics_agent1.py`` 用返回固定向量的替身替换嵌入客户端，验证的是
    下游分类，不检查真实请求体。本用例是文本嵌入请求体的唯一保护。

    **5. 何时更新或删除**
    - 更新：嵌入服务的接口约定或配置项变化（新增采样参数、调整维度传递方式）时同步修改
      断言；鉴权从无到有时，应明确删除"无授权头"的期望并说明依据。
    - 删除：仅当文本嵌入改走另一种协议或库时。删除前应把"请求体字段与配置一致"的约定
      迁移到新实现的用例。
    """

    client = EmbeddingClient(
        config_fixture(EmbeddingConfig,
            base_url="http://embed.test",
            endpoint_path="/v1/embeddings",
            model="vl-embedding",
            dimensions=128,
            timeout=5,
        )
    )
    response = _embedding_response([0.4, 0.5])

    with patch(
        "count_and_design.application.ai.embedding.providers.openai.requests.post",
        return_value=response,
    ) as mock_post:
        result = client.embed_text("hello drawing")

    assert result.embedding == [0.4, 0.5]
    assert result.model == "embed-model"
    assert mock_post.call_args.args[0] == "http://embed.test/v1/embeddings"
    assert "Authorization" not in mock_post.call_args.kwargs["headers"]
    assert 0 < mock_post.call_args.kwargs["timeout"] <= 5
    body = mock_post.call_args.kwargs["json"]
    assert body["input"] == "hello drawing"
    assert body["model"] == "vl-embedding"
    assert body["dimensions"] == 128
    assert body["encoding_format"] == "float"


@pytest.mark.parametrize(
    ("prompt", "expected_user_text"),
    [
        pytest.param(None, "", id="no-prompt"),
        pytest.param(
            "Classify drawing.",
            "Classify drawing.",
            id="with-prompt",
        ),
    ],
)
def test_embed_image_sends_chat_request_with_data_uri(
    tmp_path: Path,
    prompt: str | None,
    expected_user_text: str,
) -> None:
    """``prompt=None`` 必须变成空的用户文本，且图片嵌入的消息布局不可替换。

    打包的类别向量是在"空用户文本 + 空的助手结尾轮次"这一布局下生成的，因此 None 分支是
    必须守住的不变量，而不是普通的格式细节。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/providers/openai.py`` 中图片嵌入
    的消息构造：系统提示词作为文本消息、图片以 data URI 内联、用户文本在未提供提示词时
    为空、并以空的助手轮次结尾；请求需启用"延续末尾消息"和特殊标记，且不得携带生成提示
    标志。Agent1 图纸分类（``page_classification.py``）在空提示词下逐页取得页面向量，再与
    打包的类别库做余弦比对，因此这条消息布局是模型侧向量空间的一部分。参数化覆盖有提示词
    与无提示词两种输入。

    **2. 必要性（出错时的后果）**
    消息布局一改，同一张图会落到另一个向量空间，与打包类别向量的余弦分数整体塌陷：Agent1
    要么把页面全部判成低置信、要么错判成别的类别，用户在统计界面看到与图纸内容不符的分类。
    用户文本从空变为非空同样会移动向量，属于静默的错误而非报错，现场很难联想到是提示词
    格式导致的。

    **3. 回归背景**
    本用例锁定一次已修复的布局缺陷：``522b8cb feat: Enhance Agent1 page classification with
    thumbnail support and improved rendering logic`` 把旧的"生成提示 + 图片细节"写法改为
    "空的助手结尾轮次 + 延续末尾消息"，以对齐打包类别向量生成时的布局；源文件的说明也明确
    警告换回生成提示会让余弦分数塌陷。当前未加 ``regression`` 标记，但保护的正是这次修复的
    结论。

    **4. 与其他测试的关系**
    本用例由 ``tests/AUDIT-tests.md`` 记录的合并而来：原先独立的"无提示词发送空用户文本"
    用例已并入此处的参数化分支，避免重复。``tests/test_ai_statistics_agent1.py`` 在下游用
    替身向量验证分类与阈值，断言的是页面结果而非请求布局。本用例是图片嵌入消息布局的唯一
    保护。

    **5. 何时更新或删除**
    - 更新：消息布局随服务端或打包向量一起变更时（例如重新生成类别向量并采用新布局），必须
      同时更新本用例与向量说明；新增输入分支（自定义系统提示、多图）时在此扩展参数化，不要
      另建近乎相同的用例。
    - 删除：仅当图片嵌入不再走聊天式消息（改为专用嵌入端点）时。删除前应把"页面向量必须与
      打包类别向量同空间"这一约定迁移到新实现的用例与向量生成脚本说明中。
    """

    image = tmp_path / "drawing.png"
    image.write_bytes(b"png-bytes")
    client = EmbeddingClient(
        config_fixture(EmbeddingConfig,
            base_url="http://embed.test",
            model="vl-embedding",
            dimensions=256,
            system_prompt="Represent input.",
        )
    )
    response = _embedding_response([0.7, 0.8])

    with patch(
        "count_and_design.application.ai.embedding.providers.openai.requests.post",
        return_value=response,
    ) as mock_post:
        result = client.embed_image(image, prompt=prompt)

    assert result.embedding == [0.7, 0.8]
    body = mock_post.call_args.kwargs["json"]
    assert body["model"] == "vl-embedding"
    assert body["dimensions"] == 256
    assert body["continue_final_message"] is True
    assert body["add_special_tokens"] is True
    assert "add_generation_prompt" not in body
    assert body["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": "Represent input."}],
    }
    user_content = body["messages"][1]["content"]
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert user_content[1] == {"type": "text", "text": expected_user_text}
    assert body["messages"][2] == {
        "role": "assistant",
        "content": [{"type": "text", "text": ""}],
    }


def test_embedding_client_discovers_and_caches_model(monkeypatch) -> None:
    """未配置模型名时只探测一次模型列表并复用探测结果。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/client.py`` 与
    ``src/count_and_design/application/ai/embedding/providers/openai.py`` 的模型发现约定：
    配置未指定模型时，客户端向配置的模型列表地址查询，取服务公布的模型用于后续嵌入请求，
    并把结果缓存，后续请求不再重复探测；嵌入步骤中的探测共享该步骤的剩余时间。运维可以只填服务地址而
    不写死模型名。

    **2. 必要性（出错时的后果）**
    若每次都重新探测，批量分类每页都会多打一次模型列表请求，既拖慢整批 PDF，也可能触发
    服务限流；若探测结果没有被真正用于嵌入请求，服务端会因模型名缺失或未知而拒绝，表现为
    "服务地址正确却一直失败"。缓存若失效或探测沿用长超时，还会让服务不可达时启动长时间
    无响应。

    **3. 回归背景**
    非回归用例：模型发现与缓存随 ``43bc1d6 feat: add configurable AI service framework``
    引入，``7396a38 optimize: ai structure`` 迁移到提供方子包时保持行为。未发现针对该行为
    的缺陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_llm_client.py`` 的 ``test_qwen_provider_discovers_model_when_unset`` 覆盖
    同构但不同链路（LLM 未配置模型时取首个模型）的发现行为，那里不检查缓存；同链路的
    LLM 用例对模型列表只断言配置拼出的地址。``tests/test_ai_statistics_agent1.py`` 以替身
    客户端绕过真实 HTTP。本用例是"模型发现一次并复用于嵌入请求"的唯一保护。

    **5. 何时更新或删除**
    - 更新：模型发现协议、缓存失效策略（如支持刷新）或探测超时来源变化时，同步调整期望；
      新增刷新入口时应在同一用例内补充"刷新确实重新探测"的分支。
    - 删除：仅当不再支持自动发现模型、必须显式配置模型名时。删除前应把"自动发现需缓存且
      结果必须用于请求"的约定迁移到相应配置用例。
    """

    from count_and_design.application.ai.llm import deadline
    monkeypatch.setattr(deadline, "monotonic", lambda: 100.0)
    client = EmbeddingClient(config_fixture(EmbeddingConfig, base_url="http://embed.test"))

    with (
        patch(
            "count_and_design.application.ai.embedding.providers.openai.requests.get",
            return_value=_models_response(["detected-model", "other-model"]),
        ) as mock_get,
        patch(
            "count_and_design.application.ai.embedding.providers.openai.requests.post",
            return_value=_embedding_response(),
        ) as mock_post,
    ):
        client.embed_text("first")
        client.embed_text("second")

    assert client.list_models() == ["detected-model", "other-model"]
    mock_get.assert_called_once_with(
        "http://embed.test/v1/models",
        headers={"Content-Type": "application/json"},
        timeout=client.config.timeout,
    )
    assert mock_post.call_count == 2
    assert all(
        call.kwargs["json"]["model"] == "detected-model"
        for call in mock_post.call_args_list
    )


def test_embed_images_runs_concurrently_and_preserves_order() -> None:
    """批量嵌入必须按配置并发执行，并把结果按输入顺序返回。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/client.py`` 中批量图片嵌入的约定：
    同时最多运行配置数量的嵌入任务，返回值与输入图片一一对应且顺序不变，进度回调按"已完成
    数/总数"单调递增。Agent1 分类按页顺序取向量，界面进度条消费进度回调，因此顺序与进度
    都是对外可感知的约定。

    **2. 必要性（出错时的后果）**
    结果顺序一旦错位，页面向量会被贴到别的页码上，统计报表出现张冠李戴的分类与数量；若不
    并发或并发度没有真正生效，几百页的 PDF 会退化为串行，用户等待时间成倍增加；进度回调
    缺失或错报会让界面进度条停住或跳变，用户以为程序卡死而反复重试。

    **3. 回归背景**
    非回归用例（针对产品行为）：并发与保序随 ``43bc1d6 feat: add configurable AI service
    framework`` 引入。用例本身在本仓库工作区被加固过——按 ``tests/AUDIT-tests.md`` 的记录，
    原先用睡眠时长间接制造乱序（依赖真实时钟、易 flaky），现改为线程栅栏强制三个任务同时
    在飞、并强制逆序完成，使"保序"成为真实信号；该加固在工作区中尚未提交，本用例当前无
    ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件的 ``test_embed_images_falls_back_per_failed_image`` 把并发度设为 1 以串行观察
    逐图回退，关心的是失败处理而非并发与顺序；``tests/test_ai_statistics_agent1.py`` 在
    整条分类流水线中验证多进程渲染与多线程嵌入的协作，但用替身客户端，不检查批量嵌入自身
    的顺序保证。本用例是批量嵌入并发与保序的唯一直接保护。

    **5. 何时更新或删除**
    - 更新：并发参数含义、进度回调语义或返回值形态变化时同步调整；并发模型替换（如改用
      异步）时，应保留"同时达到配置并发上限"与"保持输入顺序"两条断言。
    - 删除：仅当批量嵌入接口被移除或不再承诺保序时。删除前必须确认调用方已不再依赖逐页
      对应关系，并把新的顺序约定写入其用例。
    """

    client = EmbeddingClient(
        config_fixture(EmbeddingConfig,
            base_url="http://embed.test",
            model="vl-embedding",
            max_concurrency=3,
        )
    )
    lock = Lock()
    active = 0
    max_active = 0
    progress: list[tuple[int, int]] = []
    # All three workers must be in flight at once; completion order is then
    # forced to 2, 1, 0 so input-order preservation is real signal.
    overlap = Barrier(3, timeout=5)
    done = [Event(), Event(), Event()]

    def fake_embed(image, **_kwargs):
        nonlocal active, max_active
        index = int(image.decode("ascii"))
        with lock:
            active += 1
            max_active = max(max_active, active)
        overlap.wait()
        if index < 2:
            assert done[index + 1].wait(5)
        with lock:
            active -= 1
        done[index].set()
        return EmbeddingResult(embedding=[float(index)])

    with patch.object(client, "embed_image", side_effect=fake_embed):
        results = client.embed_images(
            [b"0", b"1", b"2"],
            on_progress=lambda completed, total: progress.append(
                (completed, total)
            ),
        )

    assert [result.embedding for result in results] == [
        [0.0],
        [1.0],
        [2.0],
    ]
    assert max_active == 3, "configured concurrency must be reached"
    assert progress == [(1, 3), (2, 3), (3, 3)]


def test_embedding_client_uses_optional_fallback() -> None:
    """主服务失败时必须自动改用备用嵌入服务完成同一请求。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/client.py`` 的回退约定：当主服务
    以服务错误（如 HTTP 5xx）回应时，同一个嵌入操作会在备用服务上重试一次，并把备用服务
    的结果作为成功结果返回。运维常把内网服务设为主、外部服务设为备，以应对内网推理服务
    临时不可用。

    **2. 必要性（出错时的后果）**
    若主服务一次瞬时 5xx 就直接失败，整份 PDF 的图纸分类会中断，用户看到的是一次可自动
    恢复的抖动被放大成任务失败；若回退没有真正切换地址，请求仍打在已故障的主服务上，回退
    形同虚设。反过来若主服务正常也被备用抢先，则会无谓消耗外部配额。

    **3. 回归背景**
    非回归用例：回退机制随 ``43bc1d6 feat: add configurable AI service framework`` 引入，
    ``7396a38 optimize: ai structure`` 重组门面时保留。未发现针对该回退路径的缺陷修复提交，
    故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件的 ``test_embedding_client_accepts_external_provider_fallback`` 用外部提供方对象
    验证回退与错误汇总，``test_embed_images_falls_back_per_failed_image`` 验证批量场景下
    逐图回退；本用例覆盖"纯 HTTP 主服务失败后切到备用地址"这一输入通道。

    **5. 何时更新或删除**
    - 更新：回退触发条件（哪些错误算可回退）、重试次数或备用选择策略变化时同步修改；新增
      多级回退时在此扩展而不是复制用例。
    - 删除：仅当去掉备用服务配置时。删除前应确认产品不再承诺"主服务故障可自动切换"，并
      移除相关部署说明。
    """

    fallback = EmbeddingClient(
        config_fixture(EmbeddingConfig,
            base_url="http://fallback.test",
            model="fallback-model",
        )
    )
    client = EmbeddingClient(
        config_fixture(EmbeddingConfig,
            base_url="http://primary.test",
            model="primary-model",
        ),
        fallback=fallback,
    )

    with patch(
        "count_and_design.application.ai.embedding.providers.openai.requests.post",
        side_effect=[
            _embedding_response(status_code=503),
            _embedding_response([0.8], model="fallback-model"),
        ],
    ) as mock_post:
        result = client.embed_text("drawing")

    assert result.embedding == [0.8]
    assert [call.args[0] for call in mock_post.call_args_list] == [
        "http://primary.test/v1/embeddings",
        "http://fallback.test/v1/embeddings",
    ]


def test_embedding_client_accepts_external_provider_fallback() -> None:
    """门面必须接受外部提供方对象，原样转发输入，并在双方都失败时点名两者。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/client.py`` 对可替换提供方的约定：
    客户端既能用内置的 OpenAI 兼容提供方，也能用外部实现的提供方作为主或备；图片嵌入的
    提示词与媒体类型会原样转交给被调用的提供方；主备都失败时抛出的服务错误同时说明主服务
    与备用服务的失败原因。需要接入自研或第三方嵌入能力、或在测试中注入替身的集成方依赖它。

    **2. 必要性（出错时的后果）**
    若门面把提示词或媒体类型吞掉，外部提供方拿不到分类所需输入，向量与类别库不匹配；若错误
    只报其中一方，运维在两端都异常时只能看到半截原因，无法判断是内网还是外部服务的问题，
    排障时间被拉长；若不允许外部提供方，接入方只能改源码，违背扩展点约定。

    **3. 回归背景**
    非回归用例：可替换提供方与错误汇总随 ``43bc1d6 feat: add configurable AI service
    framework`` 引入，``7396a38 optimize: ai structure`` 把内置提供方拆到子包后仍保留该
    扩展点。未发现针对它的缺陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件 ``test_embedding_client_uses_optional_fallback`` 走的是"内置服务地址"通道，只
    验证切换地址；本用例走"外部提供方对象"通道，并额外断言输入原样转发与双方失败时的错误
    内容。二者互补，本用例是外部提供方扩展点的唯一保护。

    **5. 何时更新或删除**
    - 更新：提供方接口签名、转发参数或错误汇总格式变化时同步调整；新增更多提供方类型时在
      此扩展断言。
    - 删除：仅当客户端不再支持注入外部提供方时。删除前应把"输入原样转发、失败点名双方"的
      约定迁移到新的集成入口用例。
    """

    primary = Mock()
    primary.embed_image.side_effect = EmbeddingServiceError(
        "internal unavailable"
    )
    external = Mock()
    external.embed_image.return_value = EmbeddingResult(
        embedding=[0.6],
        model="external-model",
    )
    client = EmbeddingClient(
        provider=primary,
        fallback=external,
    )

    result = client.embed_image(b"image")

    assert result.embedding == [0.6]
    assert result.model == "external-model"
    # The primary provider is attempted first and the facade forwards the
    # prompt/mime_type unchanged to both providers.
    primary.embed_image.assert_called_once_with(
        b"image",
        prompt=None,
        mime_type=None,
    )
    external.embed_image.assert_called_once_with(
        b"image",
        prompt=None,
        mime_type=None,
    )

    # When both services fail, the error names both attempts.
    both_fail_primary = Mock()
    both_fail_primary.embed_image.side_effect = EmbeddingServiceError(
        "internal unavailable"
    )
    both_fail_fallback = Mock()
    both_fail_fallback.embed_image.side_effect = EmbeddingServiceError(
        "external unavailable"
    )
    both_fail_client = EmbeddingClient(
        provider=both_fail_primary,
        fallback=both_fail_fallback,
    )

    with pytest.raises(EmbeddingServiceError) as excinfo:
        both_fail_client.embed_image(b"image")

    assert "primary service" in str(excinfo.value)
    assert "fallback service" in str(excinfo.value)


def test_embed_images_falls_back_per_failed_image() -> None:
    """批量嵌入中单张图片失败时只回退该图，其余图片继续用主服务。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/client.py`` 批量路径下的回退粒度：
    当批次中某一页在主服务失败，该页改由备用服务完成，批次不中断，后续页面仍优先使用主
    服务；整批结果的数量与顺序保持与输入一致。含个别损坏或特殊页面的多页 PDF 分类依赖它。

    **2. 必要性（出错时的后果）**
    若一张图失败就放弃整批，用户会因为某一页的服务端抖动而重跑整份图纸；若一旦触发回退就
    把整批都改走备用服务，会无谓消耗外部配额、并让同一份 PDF 的向量来自两个不同服务，分类
    口径不一致；若失败页被静默跳过，页数与分类结果对不上，统计缺页。

    **3. 回归背景**
    非回归用例：逐图回退依赖客户端门面已有的回退约定，随 ``43bc1d6 feat: add configurable
    AI service framework`` 引入；批处理并行能力在 ``7396a38 optimize: ai structure`` 重组后
    保持。未发现针对逐图回退的缺陷修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件 ``test_embedding_client_uses_optional_fallback`` 只覆盖单条文本嵌入的回退，
    ``test_embed_images_runs_concurrently_and_preserves_order`` 覆盖批量并发与顺序但不触发
    失败；本用例是串行批次中"失败图单独回退、恢复后回到主服务"的唯一保护。

    **5. 何时更新或删除**
    - 更新：回退粒度或批次失败策略变化时（例如改为整批重试）同步改写期望；新增"部分失败
      是否中止"的配置项也要在此体现。
    - 删除：仅当批量嵌入不再支持备用服务时。删除前应把"单页失败不拖垮整份 PDF"的约定迁移
      到批处理用例。
    """

    fallback = EmbeddingClient(
        config_fixture(EmbeddingConfig,
            base_url="http://fallback.test",
            model="fallback-model",
        )
    )
    client = EmbeddingClient(
        config_fixture(EmbeddingConfig,
            base_url="http://primary.test",
            model="primary-model",
        ),
        fallback=fallback,
    )

    with patch(
        "count_and_design.application.ai.embedding.providers.openai.requests.post",
        side_effect=[
            _embedding_response(status_code=503),
            _embedding_response([1.0], model="fallback-model"),
            _embedding_response([2.0], model="primary-model"),
        ],
    ) as mock_post:
        results = client.embed_images(
            [b"first", b"second"],
            max_concurrent=1,
        )

    assert [result.embedding for result in results] == [[1.0], [2.0]]
    assert [call.args[0] for call in mock_post.call_args_list] == [
        "http://primary.test/v1/embeddings",
        "http://fallback.test/v1/embeddings",
        "http://primary.test/v1/embeddings",
    ]


def test_embed_drawing_image_uses_env_file(tmp_path: Path) -> None:
    """图纸嵌入便捷入口必须读取指定配置文件，并在未给提示词时套用分类提示。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/drawing.py`` 中
    ``embed_drawing_image`` 的对外约定：从传入的配置文件装配客户端，使用其中配置的模型与
    向量维度，按文件类型生成图片内联数据，并在调用方没有提供提示词时自动采用图纸分类提示
    词。``test_scripts/run_embedding.py`` 等一次性脚本与分类流程都依赖这个"一步取得图纸
    向量"的入口。

    **2. 必要性（出错时的后果）**
    若忽略了传入的配置文件，脚本会去读进程环境或仓库根目录的配置，把图纸发往错误服务或
    使用错误模型；若未给提示词时反而发送空文本或其它提示，向量会偏离打包类别向量所在的
    空间，分类分数塌陷；若媒体类型判断错误，服务可能拒收图片。这些都是静默的语义错误，
    用户只看到分类不准或请求失败。

    **3. 回归背景**
    非回归用例：图纸嵌入便捷函数随 ``43bc1d6 feat: add configurable AI service framework``
    引入，``7396a38 optimize: ai structure`` 只调整了包结构。未发现针对该入口的缺陷修复
    提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件 ``test_embed_image_sends_chat_request_with_data_uri`` 在提供方层验证消息布局与
    空提示词不变量，输入的是显式提示词；本用例在便捷入口层验证"配置来自指定文件 + 默认
    分类提示词 + 按扩展名判断媒体类型"。``tests/test_ai_statistics_agent1.py`` 覆盖下游
    分类。本用例是该便捷入口的唯一保护。

    **5. 何时更新或删除**
    - 更新：默认分类提示词、配置来源或媒体类型判定规则变化时同步调整；新增按扩展名分流的
      支持类型时应扩充本用例。
    - 删除：仅当该便捷函数被移除、调用方改走客户端对象时。删除前应把"默认采用分类提示词"
      的约定迁移到客户端或分类流程的用例。
    """

    env_path = tmp_path / ".env"
    image = tmp_path / "drawing.jpg"
    image.write_bytes(b"jpg-bytes")
    env_path.write_text(
        "\n".join(
            [
                "EMBEDDING_BASE_URL=http://embed.test",
                "EMBEDDING_MODEL=vl-embedding",
                "EMBEDDING_DIMENSIONS=64",
            ]
        ),
        encoding="utf-8",
    )
    response = _embedding_response([0.9])

    with patch(
        "count_and_design.application.ai.embedding.providers.openai.requests.post",
        return_value=response,
    ) as mock_post:
        result = embed_drawing_image(image, env_path=env_path)

    assert result.embedding == [0.9]
    body = mock_post.call_args.kwargs["json"]
    assert body["model"] == "vl-embedding"
    assert body["dimensions"] == 64
    assert body["messages"][1]["content"][0]["image_url"]["url"].startswith(
        "data:image/jpeg;base64,"
    )
    assert body["messages"][1]["content"][1] == {
        "type": "text",
        "text": DRAWING_CLASSIFICATION_PROMPT,
    }


def test_embedding_client_wraps_http_errors() -> None:
    """HTTP 错误状态必须被包装成统一的嵌入服务错误，并保留状态码。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/embedding/providers/openai.py`` 的错误归一化
    约定：服务返回非成功状态码时，客户端抛出统一的嵌入服务错误，且错误信息包含具体的 HTTP
    状态码，而不是把底层网络库的异常原样抛出。上层回退逻辑、Agent1 分类的失败处理以及界面
    错误提示都以这个异常类型与其中的状态码为依据。

    **2. 必要性（出错时的后果）**
    若底层异常类型直接外泄，门面的回退不会触发（回退只识别服务错误），主服务 5xx 会变成
    整批失败；若错误信息不含状态码，运维无法区分鉴权失败、路径错误、限流与服务端故障，只能
    看到一句笼统的失败；界面也可能显示原始异常，对用户没有可读信息。

    **3. 回归背景**
    非回归用例：错误归一化随 ``43bc1d6 feat: add configurable AI service framework`` 引入，
    ``7396a38 optimize: ai structure`` 迁移 provider 目录时保留。未发现针对该错误包装的缺陷
    修复提交，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件两条回退用例依赖本用例锁定的"统一服务错误"作为回退触发条件，但关注的是切换与
    汇总，不检查状态码是否出现在信息中；``tests/test_llm_client.py`` 的
    ``test_llm_client_wraps_network_errors`` 覆盖的是底层网络异常（连接失败/超时）的包装，
    与本用例的"非成功状态码"是不同错误来源。本用例是嵌入请求 HTTP 错误归一化的唯一直接
    保护。

    **5. 何时更新或删除**
    - 更新：错误类型或信息格式调整时同步改写；新增按状态码分类的可重试策略时，应在此补充
      区分性断言。
    - 删除：仅当错误处理改由公共层统一实现时。删除前应把"状态码必须暴露给调用者"的约定
      迁移到公共错误处理的用例。
    """

    client = EmbeddingClient(
        config_fixture(EmbeddingConfig,
            base_url="http://embed.test",
            model="vl-embedding",
        )
    )
    response = _embedding_response(status_code=500)

    with patch(
        "count_and_design.application.ai.embedding.providers.openai.requests.post",
        return_value=response,
    ):
        with pytest.raises(EmbeddingServiceError, match="HTTP 500"):
            client.embed_text("hello")
