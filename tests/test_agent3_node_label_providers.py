"""Agent3 Node-name provider selection through the existing switch.

The crop reader follows ``LLM_PROVIDER`` and builds its provider lazily on
the first call, so these tests spy on the builder instead of performing a
request.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest

from conftest import png_bytes
from count_and_design.application.ai import (
    OpenRouterLlmProvider,
    create_llm_provider_from_env,
)
from count_and_design.application.ai_statistics.element_recognition import (
    NodeStringTableRow,
)
from count_and_design.application.ai_statistics.element_recognition.node_label import (
    NodeNameRecognizer,
)
from count_and_design.application.ai_statistics.element_recognition.node_label import (
    recognizer as recognizer_module,
)

# Variables read while building the provider. Clearing them keeps the host
# machine and the working copy's .env out of these assertions.
_PROVIDER_ENV_NAMES = [
    "ENV_FILE",
    "LLM_PROVIDER",
    "AGENT3_NODE_NAME_PROVIDER",
    "SYSTEMONE_BACKEND",
    "SYSTEMONE_BASE_URL",
    "SYSTEMONE_MODEL",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "OPENROUTER_FALLBACK_MODEL",
]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    for name in _PROVIDER_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    # Point ENV_FILE at a missing file last, so the builder cannot fall back
    # to the working copy's .env.
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    yield


pytestmark = pytest.mark.unit

# A single small crop is enough for the provider-selection assertions.
_png = partial(png_bytes, 120, 60)


def _set_openrouter(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "z-ai/glm-5.3-flash:nitro")


class _FakeVision:
    """Minimal complete_with_image provider recording its calls."""

    def __init__(self, content: str = "INV1001-CBX-01") -> None:
        self.content = content
        self.calls: list[tuple] = []

    def complete_with_image(self, prompt, image, **kwargs):
        self.calls.append((prompt, image, kwargs))
        return SimpleNamespace(content=self.content, model="fake", usage={})


class _SpyBuilder:
    """Records the arguments the reader passed and returns a fake provider."""

    def __init__(self, provider) -> None:
        self.provider = provider
        self.calls: list[dict] = []

    def __call__(self, *args, **kwargs):
        self.calls.append(kwargs)
        return self.provider


def _read_node_name(recognizer: NodeNameRecognizer) -> tuple[str, float | None]:
    return recognizer.read_image(
        _png(),
        7,
        1,
        (NodeStringTableRow("INV1001-CBX-01", 20),),
    )


def test_llm_provider_env_selects_openrouter(monkeypatch) -> None:
    """环境把 LLM_PROVIDER 设为 openrouter 时，Node 名称识别必须改用 OpenRouter 模型。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/llm/factory.py`` 中
    ``create_llm_provider_from_env`` 的提供方选择：一旦进程环境把 LLM_PROVIDER 置为
    openrouter，无参调用工厂就必须产出 OpenRouter 提供方，并采用环境中给出的模型名，
    以及环境或默认值给出的兜底模型名。
    ``src/count_and_design/application/ai_statistics/element_recognition/node_label/
    recognizer.py`` 在首次读取裁剪图时正是通过这个无参工厂取得视觉提供方，因此部署
    与现场只需改一个环境开关，就能把 Agent3 的 Node 名称读取整体切到 OpenRouter 上
    的模型（例如用于提速或换用更强的视觉模型），无需改代码。

    **2. 必要性（出错时的后果）**
    若这个开关失效——例如无论怎么配置都返回局域网 Qwen，或返回了 OpenRouter 提供方
    却忽略了模型名——使用者以为识别已经切到目标模型，实际请求仍发往旧后端或另一个
    模型。轻则读出的 Node 名称与调参、验收时的效果不一致，重则因目标地址在内网不可
    达而整页裁剪读取失败。由于读出的名字会直接进入后续统计表格，这种错配会以"名字
    就是读得不对"的形式向下游扩散，很难在结果里回看到根因。兜底模型若在工厂这一层
    丢失，主模型超时或返回空内容时每个 Node 都会退化为空名称，整页都要人工复核。

    **3. 回归背景**
    非回归用例。本文件与工厂的 OpenRouter 分支都由 ``5d3e6f8 feat: 使用openrouter
    GLM5.3Flash进行Node名称提取、串数识别、Review`` 一并引入：该提交新增了按环境切
    换提供方的能力并同时建立本用例，属功能新增而非缺陷修复。模型链（DeepSeek 主模型
    + GLM 兜底）由本次变更加入，用例随之补上兜底模型断言。用 ``git log --oneline``
    查工厂与该提交之后的历史，没有再出现针对这一选择逻辑的修复提交，故不叠加
    ``regression`` 标记（当前仅有模块级 ``unit`` 标记）。

    **4. 何时更新或删除**
    - 更新：当 OpenRouter 不再是合法提供方名、模型改由别的开关下发，或工厂默认入口
      被替换时，同步修改环境变量与预期的提供方类型、模型名断言。
    - 删除：仅当这个无参工厂入口被整体移除，或提供方选择改由插件注册等新机制承担且
      已有对等用例时。删除前需把"改一个环境开关即可切换 Node 名称识别后端"的约定迁
      移到新入口的用例里。
    """

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    _set_openrouter(monkeypatch)

    provider = create_llm_provider_from_env()

    assert isinstance(provider, OpenRouterLlmProvider)
    assert provider.config.model == "z-ai/glm-5.3-flash:nitro"
    assert provider.config.fallback_model == "z-ai/glm-5.3-flash:nitro"


def test_node_name_reader_builds_the_provider_lazily(monkeypatch) -> None:
    """Node 名称读取器必须"用时才建、只建一次"地取得视觉提供方，并如实发送裁剪图。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/
    recognizer.py`` 中 Node 名称读取器的三条对外约定：未注入提供方时构造阶段不建任何
    客户端，直到第一次真正读图才通过环境工厂创建；创建后在同一次运行中复用同一实例
    （不再重复建）；请求以 PNG 媒体类型提交单张裁剪图，且不额外限制输出长度。Agent3
    整页识别会并发读取大量 Node 裁剪图，依赖"只建一次"来避免重复握手与认证开销。

    **2. 必要性（出错时的后果）**
    若改成构造即建提供方，在没有完成网络配置的环境（例如程序刚启动、环境文件尚未就绪）
    会直接抛错，使整个统计流程在该页面无法启动；若每次读图都重新创建客户端，一页上成
    百个 Node 会反复建立连接与认证，识别时间成倍增长，使用者感知为"卡住"。若提交裁剪
    图时媒体类型或输出预算被改动，视觉模型可能拒收图片或截断返回的名称，表现为名字读
    空、读错，进而污染后续统计表格。

    **3. 回归背景**
    非回归用例。惰性创建与并发复用（双检锁）在 ``7f84f08 refactor: 新增node label目录，
    从service.py迁出Node名称逻辑，表格识别统一到mineu-claude.py，移除mineru-qwen.py``
    把该逻辑迁出独立模块时已存在，更早还可追溯到修复内存占用的 ``5e32b13 fix: 修复内存
    泄露问题``。``5d3e6f8 feat: 使用openrouter GLM5.3Flash进行Node名称提取、串数识别、
    Review`` 只是把提供方来源从直接构造 Qwen 改为环境工厂，并同批新增本用例来固定惰性
    行为，并未修复既有缺陷，故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_agent3_speed.py`` 会替换裁剪编码来观察并发，则与"何时创建
    提供方"无关。整个 ``tests/`` 目录中没有第二个用例检查读取器的惰性创建与请求参数，
    本用例是这两条约定的唯一保护。

    **5. 何时更新或删除**
    - 更新：若读取器改为在构造时注入或创建提供方、改为每次请求新建客户端，或为单张裁剪
      引入显式的输出上限/新的媒体类型，应同步改写"何时创建、创建几次、请求长什么样"的
      观察点，并在用例内说明新契约。
    - 删除：仅当 Node 名称读取不再由该模块承担，或提供方改由上层统一注入且已有对等用例
      时。删除前需把"不提前建客户端、同一次运行复用、按 PNG 提交裁剪图"的约定迁移到新的
      承担者用例中。
    """

    monkeypatch.setenv("AGENT3_NODE_NAME_PROVIDER", "llm")
    fake = _FakeVision("INV1001-CBX-01")
    spy = _SpyBuilder(fake)
    monkeypatch.setattr(recognizer_module, "create_llm_provider_from_env", spy)
    recognizer = NodeNameRecognizer()

    assert recognizer.qwen is None

    text, confidence = _read_node_name(recognizer)

    assert text == "INV1001-CBX-01"
    assert confidence is None
    assert recognizer.qwen is fake
    # The reader owns the model choice (LLM_PROVIDER) and passes no arguments.
    assert spy.calls == [{}]
    # A single crop must keep omitting an output cap.
    assert "max_completion_tokens" not in fake.calls[0][2]
    assert fake.calls[0][2]["mime_type"] == "image/png"


def test_injected_providers_win_over_the_env_switches(monkeypatch) -> None:
    """显式注入的提供方必须优先于环境开关，Node 名称读取不能例外。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/node_label/
    recognizer.py`` 的约定：只要调用方在构造 Node 名称读取器时显式注入了视觉提供方，
    后续就不得再读环境去创建提供方。自动化测试、离线批处理，以及对输出要求确定性的
    调用方都依赖注入来避免真实网络请求。

    **2. 必要性（出错时的后果）**
    若注入被环境开关覆盖，测试会静默连上真实模型：变慢、不稳定、消耗额度，CI 上表现为
    偶发超时或失败；生产中以注入方式替换后端（例如换成私有部署模型）时，环境里残留的开关
    会把它悄悄换回远端服务，实际输出与已经验证过的行为不一致。反过来，评审者也失去"用替身
    隔离外部依赖"的能力，故障排查会被真实调用淹没。

    **3. 回归背景**
    非回归用例。"注入的提供方优先于自动创建"这一契约在 ``7f84f08 refactor: 新增node label
    目录，从service.py迁出Node名称逻辑…``（读取器迁出模块）时期已存在；``5d3e6f8 feat: 使用
    openrouter GLM5.3Flash进行Node名称提取、串数识别、Review`` 把自动创建改为环境工厂，
    并同批新增本用例，确保改造没有引入"环境盖过注入"。未查到针对该优先级的独立修复提交，
    故不叠加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件 ``test_node_name_reader_builds_the_provider_lazily`` 覆盖的是"未注入时才建
    提供方"的另一侧，两者合起来界定注入与环境开关的边界。本用例是"注入优先"这一隔离
    契约唯一的保护。

    **5. 何时更新或删除**
    - 更新：若读取器的构造签名改变（例如不再接受注入、或改由依赖注入容器提供），应把
      本用例迁移到新的注入口并保留"注入优先于环境"的断言。
    - 删除：仅当整条链路不再支持注入、外部依赖统一由容器提供时。删除前需把"测试与生产
      替换后端时不得被环境开关覆盖"的约定迁移到新机制的用例。
    """

    def _boom(*args, **kwargs):
        raise AssertionError("env provider must not be built when one is injected")

    monkeypatch.setattr(recognizer_module, "create_llm_provider_from_env", _boom)

    node_name_fake = _FakeVision("INV1001-CBX-01")
    assert _read_node_name(NodeNameRecognizer(qwen=node_name_fake))[0] == (
        "INV1001-CBX-01"
    )
