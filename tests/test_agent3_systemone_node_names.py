"""Agent3 Node-name recognition on the System One decision service.

The service answers by scoring candidate labels, so these tests cover the
three things that make that different from a prompted vision model: the
candidate list is built from the page's schedule rows, only a supplied
candidate can come back, and the chosen candidate's probability becomes the
reading's confidence. The HTTP client tests pin the request/response shape of
``/v1/systemone`` without touching the network.
"""

from __future__ import annotations

from config_fixtures import config_fixture

import base64
from io import BytesIO
from threading import Thread
from types import SimpleNamespace

import pytest
from PIL import Image

from conftest import png_bytes
from count_and_design.application.ai import BoundingBox, DetectionResult
from count_and_design.application.ai.llm import LlmServiceError
from count_and_design.application.ai.llm import deadline as deadline_module
from count_and_design.application.ai.llm.deadline import recognition_deadline
from count_and_design.application.ai.systemone import (
    SystemOneChoice,
    SystemOneClient,
    SystemOneError,
)
from count_and_design.application.ai.systemone import client as client_module
from count_and_design.application.ai_statistics.element_recognition import (
    Agent3ElementRecognizer,
    ArrayLayoutPageInput,
    BlockDiagramTableResult,
    ElementRecognitionRequest,
    NodeStringTableRow,
    TrackerDefinition,
)
from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.common import (
    BlockDiagramTableRow,
)
from count_and_design.application.ai_statistics.element_recognition.node_label import (
    NodeNameRecognizer,
    SystemOneNodeNameReader,
)
from count_and_design.application.ai_statistics.element_recognition.node_label import (
    recognizer as recognizer_module,
)
from count_and_design.application.ai_statistics.element_recognition.node_label import (
    systemone_reader as systemone_reader_module,
)
from count_and_design.application.config import SystemOneNodeConfig
from count_and_design.application.env import ConfigError

pytestmark = pytest.mark.unit

_CONFIG = config_fixture(SystemOneNodeConfig, base_url="http://systemone.test", retry_below=0.0)

# Settings the new switch and client read. Clearing them keeps the host
# machine and this working copy's .env out of the assertions; ENV_FILE points
# at a missing file so no .env can be loaded at all.
_PROVIDER_ENV_NAMES = [
    "AGENT3_NODE_NAME_PROVIDER",
    "SYSTEMONE_BACKEND",
    "SYSTEMONE_BASE_URL",
    "SYSTEMONE_ENDPOINT_PATH",
    "SYSTEMONE_MODEL",
    "SYSTEMONE_API_KEY",
    "SYSTEMONE_MAX_CONCURRENCY",
    "SYSTEMONE_MAX_CANDIDATES",
    "SYSTEMONE_NODE_MIN_CONFIDENCE",
    "SYSTEMONE_RETRY_BELOW",
    "OPENROUTER_API_KEY",
    "LLM_PROVIDER",
]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    for name in _PROVIDER_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    yield


def _rows(*names: str) -> tuple[NodeStringTableRow, ...]:
    return tuple(NodeStringTableRow(name, 20) for name in names)


class _FakeClient:
    """Stands in for SystemOneClient and records every decision request."""

    def __init__(self, *choices: SystemOneChoice) -> None:
        self.config = _CONFIG
        self._choices = list(choices)
        self.calls: list[dict] = []

    def choose(self, state, criteria, **kwargs):
        self.calls.append({"state": state, "criteria": dict(criteria), **kwargs})
        return self._choices.pop(0)


def _choice(choice: str, confidence: float = 0.9) -> SystemOneChoice:
    return SystemOneChoice(
        choice=choice,
        confidence=confidence,
        probabilities={choice: confidence},
    )


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = "" if status_code == 200 else "boom"

    def json(self) -> dict:
        return self._payload


def _answer_payload() -> dict:
    return {
        "answers": {
            "answer": {
                "type": "choice",
                "choice": "INV1001-CBX-01",
                "confidence": 1.0,
                "probabilities": {"INV1001-CBX-01": 1.0},
            }
        }
    }


def _ssl_eof() -> Exception:
    """The transport failure a middlebox produces when it drops a handshake."""

    return client_module.requests.exceptions.SSLError(
        "HTTPSConnectionPool(host='openrouter.ai', port=443): Max retries "
        "exceeded (Caused by SSLError(SSLEOFError(8, 'EOF occurred in "
        "violation of protocol')))"
    )


class _FakeSession:
    """Stands in for the client's pooled requests session."""

    def __init__(self, post) -> None:
        self.post = post


def _patch_transport(monkeypatch, post) -> None:
    """Route the client through `post` so no request leaves the process."""

    session = _FakeSession(post)
    monkeypatch.setattr(
        client_module.SystemOneClient,
        "_session",
        lambda self: session,
    )


def test_reader_offers_every_schedule_row_plus_no_match() -> None:
    """每个表格行都要成为一个候选，重复行与占位标签不进入候选列表。

    **1. 目的 / 保护的约定**
    保护 ``node_label/systemone_reader.py`` 的候选构造：该页计划表里的每个 Node
    名称都必须作为一条 criteria 发给决策服务，重复行只发一次，与 "No Match"
    占位标签同名（忽略大小写）的行必须被排除，且最后一条永远是"无匹配"候选。

    **2. 必要性（出错时的后果）**
    候选就是这套方案唯一的答案空间。若漏掉某些行，对应 Node 永远读不出正确名称，
    只能落到占位名并进入人工复核；若重复行进入 criteria，JSON 对象会静默丢掉重复
    键，实际候选数与调用方以为的不一致；若表格里恰好有一行与占位标签同名，
    该行会与"无匹配"合并，正确名称被当成空读。

    **3. 回归背景**
    非回归用例：随 System One 读取器首次引入，用于固定"候选来自页面表格"
    这一新数据流。

    **4. 与其他测试的关系**
    同文件 ``test_reader_returns_the_exact_table_spelling`` 校验选定后的返回值，
    ``test_reader_splits_large_pages_into_bounded_requests`` 校验分批；只有本用例
    检查候选集合本身。

    **5. 何时更新或删除**
    - 更新：若候选来源从"页面表格行"改为其他数据（例如含 Agent2 提供的 INV 列表或
      分组候选），同步改写入参与断言。
    - 删除：仅当读取器不再使用候选打分、改回生成式读数时。
    """

    reader = SystemOneNodeNameReader(_FakeClient(), config=_CONFIG)

    criteria = reader.criteria(
        reader.candidate_names(
            _rows(
                "INV1001-CBX-01",
                "INV1001-CBX-02",
                "INV1001-CBX-01",
                "no match",
                "",
                "INV1001-CBX-03",
            )
        )
    )

    assert list(criteria) == [
        "INV1001-CBX-01",
        "INV1001-CBX-02",
        "INV1001-CBX-03",
        "No Match",
    ]
    assert "INV1001-CBX-02" in criteria["INV1001-CBX-02"]


def test_reader_returns_the_exact_table_spelling() -> None:
    """决策服务选中的候选必须以表格原文返回，并把其概率作为置信度。

    **1. 目的 / 保护的约定**
    保护 ``SystemOneNodeNameReader.read`` 的返回约定：文本是该候选在页面表格里的
    原始拼写（不做归一化、不改分隔符），置信度是服务给出的选中概率，图片以
    ``image/png`` 提交且只提交一次。

    **2. 必要性（出错时的后果）**
    下游 ``_match_table_name`` 依赖原始拼写与表格行做归一化匹配，也依赖置信度参与
    读取排序与调试导出。若读取器把名称改写成自己的格式（例如统一成 ``CBX``），
    或把置信度丢掉，表格匹配与后续整页复核看到的"读到什么"与实际决策不一致，
    排查时无法判断是模型选错还是匹配改写错。

    **3. 回归背景**
    非回归用例：新增能力的核心正向路径。

    **4. 何时更新或删除**
    - 更新：若返回结构增加字段（例如返回完整决策对象），把断言迁移到新结构。
    - 删除：仅当读取器被替换。
    """

    client = _FakeClient(_choice("INV1001-CBX-07", 0.91))
    reader = SystemOneNodeNameReader(client, config=_CONFIG)
    image = png_bytes(120, 60)

    name, confidence = reader.read(
        image,
        _rows("INV1001-CBX-07", "INV1001-CBX-08"),
        page_number=4,
        index=2,
    )

    assert (name, confidence) == ("INV1001-CBX-07", 0.91)
    assert client.calls[0]["images"] == ((image, "image/png"),)
    assert client.calls[0]["criteria"]["No Match"]
    assert "INV1001-CBX-08" in client.calls[0]["criteria"]


def test_reader_splits_large_pages_into_bounded_requests() -> None:
    """候选超过上限时必须分批请求，并在各批的真实候选之间取最可信的一个。

    **1. 目的 / 保护的约定**
    保护 ``max_candidates`` 分批策略：每批最多 ``max_candidates`` 个表格行（另加
    一条"无匹配"候选），批数按行数上取整；合并时忽略"无匹配"结果，只在真实候选
    里取概率最高者；全部批次都无匹配时返回空读数。

    **2. 必要性（出错时的后果）**
    一页可能有上百个 Node，全部塞进一次请求会撞上服务端 8192 token 的上下文上限，
    整页每个 Node 都以 HTTP 错误结束。分批后若合并规则写错（例如把"无匹配"
    的高概率当成赢家），大页会出现"读到名字却返回空"的系统性漏读。

    **3. 回归背景**
    非回归用例：分批是为适配部署模型上下文而加入的保护。

    **4. 何时更新或删除**
    - 更新：若分批策略改为按 INV 分组或按批次顺序短路（首个非无匹配即返回），
      同步改写调用次数与返回值断言。
    - 删除：仅当服务端不再有上下文上限、改为单请求。
    """

    config = config_fixture(SystemOneNodeConfig,
        base_url="http://systemone.test",
        max_candidates=2,
        retry_below=0.0,
    )
    client = _FakeClient(
        _choice("No Match", 0.7),
        _choice("No Match", 0.3),
        _choice("INV1001-CBX-05", 0.6),
    )
    reader = SystemOneNodeNameReader(client, config=config)
    rows = _rows(
        "INV1001-CBX-01",
        "INV1001-CBX-02",
        "INV1001-CBX-03",
        "INV1001-CBX-04",
        "INV1001-CBX-05",
    )

    name, confidence = reader.read(png_bytes(120, 60), rows)

    assert len(client.calls) == 3
    assert [len(call["criteria"]) for call in client.calls] == [3, 3, 2]
    assert (name, confidence) == ("INV1001-CBX-05", 0.6)


def test_reader_returns_nothing_without_schedule_rows() -> None:
    """表格为空时不得调用决策服务，也不得猜测名称。

    **1. 目的 / 保护的约定**
    保护"没有候选就不猜"的底线：``table_rows`` 为空（表格识别失败或该页没有计划表）
    时读取器直接返回空读数且不发出任何请求，调用方保留占位名与疑点。

    **2. 必要性（出错时的后果）**
    决策服务只能从候选里选一个。若在没有候选时仍发请求，服务端要么以 422/400
    失败（每个 Node 记一条 OCR 失败），要么只带回"无匹配"，两种结果都会让页面
    看起来"服务坏了"而不是"这页没有表格可依据"。若为了凑出候选而从别处复制名称，
    则会产出未经图纸证据支持的设备名。

    **3. 回归背景**
    非回归用例：空表格路径在生成式读取器里由提示词兜底，这里必须显式短路。

    **4. 何时更新或删除**
    - 更新：若空表格改为触发另一种识别（例如回落到生成式读取器），在此记录新路径
      并调整断言。
    - 删除：仅当读取器不再依赖页面表格。
    """

    client = _FakeClient()
    reader = SystemOneNodeNameReader(client, config=_CONFIG)

    assert reader.read(png_bytes(120, 60), ()) == ("", None)
    assert client.calls == []


def test_reader_asks_again_when_the_decision_is_close(monkeypatch) -> None:
    """胜出概率偏低时必须再问一次，并保留两次里更可信的那个答案。

    **1. 目的 / 保护的约定**
    保护 ``SYSTEMONE_RETRY_BELOW`` 的两条约定：置信度高于阈值时不追加请求；低于
    阈值时同一裁剪图再问一次，最终结果在两次采样之间按置信度取高者（可能是名称，
    也可能是 No Match）。

    **2. 必要性（出错时的后果）**
    实测发现同一张窄长裁剪图仅因四周多了几像素图纸内容，就会在
    "INV1101-LBD-01(0.6)" 与 "No Match(0.5)" 之间摇摆：胜出概率低说明判别依据弱，
    单次采样会把这种摇摆直接变成"读空"。若阈值被忽略，边缘裁剪会随机丢名；若不在
    两次之间取高者而总是取第一次，重问就完全无效。

    **3. 回归背景**
    非回归用例：2026-11-16 在 clover 图纸第 15 页的 21 个 Node 中观察到 1 个
    Node 因裁剪取景差异被判 No Match，两次采样后恢复为正确名称。

    **4. 与其他测试的关系**
    同文件 ``test_reader_returns_the_exact_table_spelling``（0.9）与
    ``test_reader_splits_large_pages_into_bounded_requests`` 都在阈值之上或关闭了
    重问；本用例单独覆盖"低置信度→再问一次"的路径。

    **5. 何时更新或删除**
    - 更新：若改为固定次数投票（例如三次取多数）或服务端提供确定性模式，改写断言。
    - 删除：仅当裁剪取景不再影响决策、重问机制被移除。
    """

    config = config_fixture(SystemOneNodeConfig, base_url="http://systemone.test", retry_below=0.8)
    close = _FakeClient(
        _choice("No Match", 0.5),
        _choice("INV1001-CBX-01", 0.9),
    )
    decided = SystemOneNodeNameReader(close, config=config)

    assert decided.read(png_bytes(120, 60), _rows("INV1001-CBX-01")) == (
        "INV1001-CBX-01",
        0.9,
    )
    assert len(close.calls) == 2

    # A confident answer is not paid for twice.
    clear = _FakeClient(_choice("INV1001-CBX-01", 0.95))
    confident = SystemOneNodeNameReader(clear, config=config)

    assert confident.read(png_bytes(120, 60), _rows("INV1001-CBX-01")) == (
        "INV1001-CBX-01",
        0.95,
    )
    assert len(clear.calls) == 1

    # When the second sample is the more convincing no-match, the name is
    # dropped rather than kept because it appeared first.
    flipped = _FakeClient(
        _choice("INV1001-CBX-01", 0.55),
        _choice("No Match", 0.9),
    )
    refused = SystemOneNodeNameReader(flipped, config=config)

    assert refused.read(png_bytes(120, 60), _rows("INV1001-CBX-01")) == ("", 0.9)


def test_reader_discards_a_candidate_it_did_not_offer(monkeypatch) -> None:
    """服务返回未经提供的候选时必须丢弃，不能把未核对字符串写进 Node 名称。

    **1. 目的 / 保护的约定**
    保护"读数只会是表格行"这条不变式：即使服务端返回了一个不在本次 criteria 里的
    名称（例如被其它客户端/别的页面的候选污染），读取器也必须把它当作无匹配，
    而不是原样透传给调用方。

    **2. 必要性（出错时的后果）**
    下游的表格匹配、整页复核和统计都假定名称来自本页表格。一个未经核对的字符串
    会绕过全部校验，直接成为设备名，而且因为它"看起来合理"，几乎没有排查线索。

    **3. 回归背景**
    非回归用例：随读取器引入的防御性校验。

    **4. 与其他测试的关系**
    ``test_reader_returns_the_exact_table_spelling`` 覆盖合法候选；本用例覆盖越界
    候选，两者共同钉住"候选即答案空间"。

    **5. 何时更新或删除**
    - 更新：若服务端可返回自由文本（不再只是候选项），该防御与断言都应重新设计。
    - 删除：仅当上游已经保证候选集合封闭。
    """

    client = _FakeClient(_choice("INV1001-CBX-77", 0.95))
    reader = SystemOneNodeNameReader(client, config=_CONFIG)

    name, confidence = reader.read(png_bytes(120, 60), _rows("INV1001-CBX-01"))

    assert name == ""
    assert confidence == 0.95


def test_low_confidence_floor_turns_a_read_into_a_placeholder() -> None:
    """配置了置信度下限时，低于下限的读数必须退化为空读数。

    **1. 目的 / 保护的约定**
    保护 ``SYSTEMONE_NODE_MIN_CONFIDENCE`` 的语义：大于 0 时，选中候选的概率低于
    阈值就把读数置空（保留置信度供调试），使该 Node 进入人工复核而不是带着一个
    把握不大的名字继续流向统计。

    **2. 必要性（出错时的后果）**
    服务总会给出一个候选，包括"最接近但不对"的那种。若阈值被忽略，现场无法用配置
    收紧质量控制；若误把高于阈值的读数也清空，正常识别会被大面积打回人工复核，
    用户会认为新链路"什么都读不出来"。

    **3. 回归背景**
    非回归用例：阈值是随读取器引入的可选质量闸门，默认 0（不启用）保持旧行为。

    **4. 与其他测试的关系**
    其余用例都用默认阈值 0；本用例同时验证阈值两侧（低于清空、高于保留），
    与 ``test_reader_returns_the_exact_table_spelling`` 的默认行为互为对照。

    **5. 何时更新或删除**
    - 更新：若阈值改为按页面自适应或移到服务端，改写构造方式与断言。
    - 删除：仅当该配置项被移除。
    """

    config = config_fixture(SystemOneNodeConfig,
        base_url="http://systemone.test",
        min_confidence=0.5,
        retry_below=0.0,
    )
    below = SystemOneNodeNameReader(_FakeClient(_choice("INV1001-CBX-01", 0.3)), config=config)
    above = SystemOneNodeNameReader(_FakeClient(_choice("INV1001-CBX-01", 0.8)), config=config)

    assert below.read(png_bytes(120, 60), _rows("INV1001-CBX-01")) == ("", 0.3)
    assert above.read(png_bytes(120, 60), _rows("INV1001-CBX-01")) == (
        "INV1001-CBX-01",
        0.8,
    )


def test_recognizer_follows_the_node_name_provider_switch(monkeypatch) -> None:
    """Node 名称读取器必须按开关在 System One 与提示式视觉提供方之间切换。

    **1. 目的 / 保护的约定**
    保护 ``NodeNameRecognizer`` 的读取提供方选择：``AGENT3_NODE_NAME_PROVIDER``
    默认走 systemone 候选打分的决策读取器（懒创建、只建一次），显式设置为 llm 时
    通过 ``LLM_PROVIDER`` 选择提示式视觉提供方。显式注入的读取器优先于开关。

    **2. 必要性（出错时的后果）**
    这是"把 Node 名称识别整体切到新部署"的唯一入口。若开关被忽略，现场改了环境变量
    却仍在调用旧的 OpenRouter/Qwen 路径，费用与延迟都不变，用户还以为已经切换到内网
    决策服务。

    **3. 回归背景**
    非回归用例：随新增开关引入，与 ``tests/test_agent3_node_label_providers.py``
    中既有的"LLM_PROVIDER 选择 openrouter/qwen"用例互补。

    **4. 与其他测试的关系**
    ``tests/test_agent3_node_label_providers.py`` 覆盖提示式路径与惰性创建；
    本用例只覆盖新开关的两侧，以及注入优先。

    **5. 何时更新或删除**
    - 更新：若开关改名或默认值随版本改变，同步修改环境变量与断言。
    - 删除：仅当读取提供方改为统一工厂注册机制且有对等用例。
    """

    monkeypatch.setenv("AGENT3_NODE_NAME_PROVIDER", "llm")
    vision = SimpleNamespace(
        calls=[],
        complete_with_image=lambda prompt, image, **kwargs: (
            vision.calls.append(kwargs) or SimpleNamespace(content="INV1001-CBX-01")
        ),
    )
    monkeypatch.setattr(
        recognizer_module,
        "create_llm_provider_from_env",
        lambda *args, **kwargs: vision,
    )
    llm_reader = NodeNameRecognizer()
    assert llm_reader.provider == "llm"
    assert llm_reader.read_image(png_bytes(120, 60), 1, 1, _rows("INV1001-CBX-01")) == (
        "INV1001-CBX-01",
        None,
    )
    assert llm_reader.systemone is None

    built: list[str] = []
    fake_decision = SystemOneNodeNameReader(
        _FakeClient(_choice("INV1001-CBX-01", 0.88), _choice("INV1001-CBX-01", 0.88)),
        config=_CONFIG,
    )

    def _build_reader(*args, **kwargs):
        built.append("built")
        return fake_decision

    monkeypatch.setattr(
        systemone_reader_module.SystemOneNodeNameReader,
        "from_env",
        _build_reader,
    )
    monkeypatch.delenv("AGENT3_NODE_NAME_PROVIDER")
    monkeypatch.setenv("SYSTEMONE_BASE_URL", "http://systemone.test")
    decision_reader = NodeNameRecognizer()
    assert decision_reader.provider == "systemone"

    result = decision_reader.read_image(png_bytes(120, 60), 1, 1, _rows("INV1001-CBX-01"))
    decision_reader.read_image(png_bytes(120, 60), 1, 2, _rows("INV1001-CBX-01"))

    assert result == ("INV1001-CBX-01", 0.88)
    assert built == ["built"]
    assert decision_reader.systemone is fake_decision
    # Successful System One decisions complete without a vision request.
    assert decision_reader.qwen is None
    assert len(vision.calls) == 1


@pytest.mark.parametrize(
    ("reply", "reading"),
    [("01ED-DCB-0001-01", ("01ED-DCB-0001-01", None)), ("No Match", ("", 0.95))],
)
def test_explicit_systemone_no_match_transcribes_under_remaining_budget(
    monkeypatch, reply, reading,
):
    now = 100.0
    monkeypatch.setattr(deadline_module, "monotonic", lambda: now)
    monkeypatch.setenv("AGENT3_NODE_NAME_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("LLM_PROVIDER", "qwen")
    client = _FakeClient(_choice("Unlisted", 0.95))
    choose = client.choose

    def decide(*args, **kwargs):
        nonlocal now
        now = 117.0
        return choose(*args, **kwargs)

    client.choose = decide
    config = config_fixture(
        SystemOneNodeConfig, base_url="http://systemone.test",
        no_match_label="Unlisted", retry_below=0.0,
    )
    image = png_bytes(120, 60)
    calls = []

    def complete(prompt, crop, *, mime_type, system_prompt):
        assert crop is image and mime_type == "image/png"
        assert "Copy the identifier as printed" in prompt
        assert "01ED-DCB-0001-CBX-01" not in prompt
        assert "43-second time limit" in system_prompt
        assert deadline_module.remaining() == 43
        calls.append("complete")
        return SimpleNamespace(content=reply)

    def create_provider(*, provider):
        assert provider == "openrouter"
        calls.append("create")
        return SimpleNamespace(complete_with_image=complete)

    monkeypatch.setattr(recognizer_module, "create_llm_provider_from_env", create_provider)
    recognizer = NodeNameRecognizer(
        systemone=SystemOneNodeNameReader(client, config=config), provider="systemone"
    )
    assert recognizer.read_image(image, 20, 1, _rows("01ED-DCB-0001-CBX-01")) == reading
    assert list(client.calls[0]["criteria"]) == ["01ED-DCB-0001-CBX-01", "Unlisted"]
    assert calls == ["create", "complete"]


@pytest.mark.parametrize("choice", [None, "INV1001-CBX-01", "unoffered"])
def test_systemone_other_empty_results_do_not_use_openrouter(monkeypatch, choice):
    config = config_fixture(
        SystemOneNodeConfig, base_url="http://systemone.test",
        min_confidence=0.8, retry_below=0.0,
    )
    client = _FakeClient(*([_choice(choice, 0.3)] if choice else []))

    def create_provider(**_kwargs):
        pytest.fail("Only an explicit System One No Match should use OpenRouter")

    monkeypatch.setattr(recognizer_module, "create_llm_provider_from_env", create_provider)
    recognizer = NodeNameRecognizer(
        systemone=SystemOneNodeNameReader(client, config=config), provider="systemone"
    )
    rows = _rows("INV1001-CBX-01") if choice else ()
    assert recognizer.read_image(png_bytes(120, 60), 1, 1, rows) == (
        "", 0.3 if choice else None,
    )


def test_systemone_no_match_cannot_start_openrouter_after_deadline(monkeypatch):
    now = 100.0
    monkeypatch.setattr(deadline_module, "monotonic", lambda: now)
    monkeypatch.setenv("AGENT3_NODE_NAME_TIMEOUT_SECONDS", "60")
    client = _FakeClient()

    def decide(*args, **kwargs):
        nonlocal now
        now = 160.0
        return _choice("No Match")

    def create_provider(**_kwargs):
        pytest.fail("A spent Node deadline should prevent starting OpenRouter")

    client.choose = decide
    monkeypatch.setattr(recognizer_module, "create_llm_provider_from_env", create_provider)
    recognizer = NodeNameRecognizer(
        systemone=SystemOneNodeNameReader(client, config=_CONFIG), provider="systemone"
    )
    with pytest.raises(LlmServiceError, match="time limit"):
        recognizer.read_image(png_bytes(120, 60), 1, 1, _rows("INV1001-CBX-01"))


def test_agent3_matches_a_transcribed_short_label_to_its_table_row(monkeypatch):
    canonical = "01ED-DCB-0001-CBX-01"
    printed = "01ED-DCB-0001-01"
    systemone = SystemOneNodeNameReader(_FakeClient(_choice("No Match")), config=_CONFIG)
    node = DetectionResult("Node", 0.95, BoundingBox(0, 0, 400, 240))
    yolo = SimpleNamespace(detect=lambda _image, **_kwargs: SimpleNamespace(detections=[node]))
    table = SimpleNamespace(recognize=lambda _image: BlockDiagramTableResult(
        project_type="IBEX",
        equipment_family="CBX",
        string_info=(BlockDiagramTableRow(canonical, 20),),
    ))
    vision = SimpleNamespace(
        complete_with_image=lambda _prompt, _image, **_kwargs: SimpleNamespace(content=printed)
    )
    monkeypatch.setenv("AGENT3_NODE_NAME_PROVIDER", "systemone")
    monkeypatch.setattr(SystemOneNodeNameReader, "from_env", lambda: systemone)
    monkeypatch.setattr(recognizer_module, "create_llm_provider_from_env", lambda *, provider: vision)

    result = Agent3ElementRecognizer(yolo=yolo, table_recognizer=table).recognize(
        ElementRecognitionRequest(
            pages=(ArrayLayoutPageInput(1, png_bytes(400, 240)),),
            tracker_definitions=(TrackerDefinition("2-STR", 2),),
        )
    )

    draft = result.reviewed_tree.invs[0].nodes[0]
    assert draft.name == canonical
    assert draft.has_ocr_string_count and draft.ocr_string_count == 20
    assert not any(issue.code == "node_name_no_match" for issue in result.pages[0].issues)
    reading = result.raw["debug_pages"][0]["ocr_node_names"][0]
    assert reading["selected"]["text"] == printed
    assert reading["matched_table_name"] == canonical


def test_unknown_node_name_provider_is_rejected(monkeypatch) -> None:
    """非法开关值必须立即报配置错误，并在消息里指出该值。

    **1. 目的 / 保护的约定**
    保护开关校验：``AGENT3_NODE_NAME_PROVIDER`` 只接受 systemone / llm，
    其它值抛出 ``ConfigError`` 并带上原值，而不是静默回落到某个后端。

    **2. 必要性（出错时的后果）**
    开关拼错是现场最常见的配置事故。静默回落会让用户以为已经切到新服务，
    实际仍在调用旧后端（或反之），排障时看不到任何线索，只能从费用或延迟变化反推。

    **3. 回归背景**
    非回归用例：与审核开关"非法提供方必须报错"的既有约定（``test_agent3_node_label_providers.py``）
    保持一致。

    **4. 与其他测试的关系**
    同文件其余用例使用合法值；本用例只覆盖非法值。

    **5. 何时更新或删除**
    - 更新：若新增合法读取器名称，同步更新允许集合与断言。
    - 删除：仅当开关被移除。
    """

    monkeypatch.setenv("AGENT3_NODE_NAME_PROVIDER", "gemini")

    with pytest.raises(ConfigError, match="gemini"):
        NodeNameRecognizer().provider


def _hosted_config(**overrides) -> SystemOneNodeConfig:
    values = {
        "base_url": "https://openrouter.ai/api",
        "backend": "openrouter",
        "model": "typesafe/jev-1.13",
        "api_key": "sk-openrouter",
    }
    values.update(overrides)
    return config_fixture(SystemOneNodeConfig, **values)


def _posted_body(monkeypatch, config: SystemOneNodeConfig) -> dict:
    """Run one decision against a fake server and return the request body."""

    calls: list[dict] = []
    payload = {
        "answers": {
            "answer": {
                "type": "choice",
                "choice": "INV1001-CBX-01",
                "confidence": 1.0,
                "probabilities": {"INV1001-CBX-01": 1.0},
            }
        }
    }

    def _post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers})
        return _FakeResponse(payload)

    _patch_transport(monkeypatch, _post)
    SystemOneClient(config).choose(
        "crop description",
        {"INV1001-CBX-01": "prints 01", "No Match": "prints nothing"},
        images=((png_bytes(120, 60), "image/png"),),
    )
    return calls[0]


def test_config_requires_a_base_url_for_the_local_backend(monkeypatch) -> None:
    """local 后端缺少 SYSTEMONE_BASE_URL 时必须明确报配置错误。

    **1. 目的 / 保护的约定**
    保护本地后端的必填项：局域网 SGLang 部署没有合理默认地址，缺
    ``SYSTEMONE_BASE_URL`` 时必须抛出 ``ConfigError`` 并指出该变量，而不是回退到
    OpenRouter 或某个写死的 IP。

    **2. 必要性（出错时的后果）**
    静默回退会让"内网识别"把整页图纸裁剪发往外部服务；直接回退写死地址则会在换机器后
    全部超时。两种情形都难以从结果里看出根因。

    **3. 回归背景**
    非回归用例：本地后端是首个实现，本用例固定其必填契约。

    **4. 何时更新或删除**
    - 更新：若本地地址改由服务发现提供，改写断言。
    - 删除：仅当 local 后端被移除。
    """

    monkeypatch.setenv("SYSTEMONE_BACKEND", "local")

    with pytest.raises(ConfigError, match="SYSTEMONE_BASE_URL"):
        SystemOneNodeConfig.from_env()


def test_config_rejects_an_unknown_backend(monkeypatch) -> None:
    """SYSTEMONE_BACKEND 的非法值必须报错并带上该值。

    **1. 目的 / 保护的约定**
    保护后端名的校验：只接受 local / openrouter，其它值抛 ``ConfigError``。

    **2. 必要性（出错时的后果）**
    拼错后端名是常见配置事故；静默选择一个后端会让"改了配置却还是老路径"无从察觉。

    **3. 回归背景**
    非回归用例：与读取器开关的校验约定一致。

    **4. 与其他测试的关系**
    同文件 ``test_unknown_node_name_provider_is_rejected`` 覆盖读取器开关；
    本用例覆盖后端开关。

    **5. 何时更新或删除**
    - 更新：新增后端时同步更新允许集合。
    - 删除：仅当后端开关被移除。
    """

    monkeypatch.setenv("SYSTEMONE_BACKEND", "bedrock")

    with pytest.raises(ConfigError, match="bedrock"):
        SystemOneNodeConfig.from_env()


def test_node_lane_budget_follows_the_backend(monkeypatch) -> None:
    """Node 通道的并发预算按后端取默认值，并允许 SYSTEMONE_MAX_CONCURRENCY 覆盖。

    **1. 目的 / 保护的约定**
    保护 ``SystemOneNodeConfig.concurrency_from_env``：托管后端（OpenRouter 上的
    Jev）默认沿用 OpenRouter 通道的 300 路并发，本地单卡后端默认 16；显式设置
    ``SYSTEMONE_MAX_CONCURRENCY`` 时以后者为准。该值同时决定识别运行的 Node 工作池
    大小，因此必须在没有完整端点配置时也能取到。

    **2. 必要性（出错时的后果）**
    若预算被写死成 16，托管后端即便能承受 300 路并发，整页 Node 也只能 16 个一批，
    大页/多页的识别时长成倍增加，用户会误以为"新链路更慢"；若本地后端被误设成 300，
    一整页的裁剪会同时压到单卡上，排队超时后整页 Node 读空。

    **3. 回归背景**
    非回归用例：随"托管并发按 300 放开"的需求引入。

    **4. 何时更新或删除**
    - 更新：后端默认并发改变时同步修改期望值。
    - 删除：仅当工作池不再由该配置决定。
    """

    monkeypatch.setenv("SYSTEMONE_BACKEND", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")

    assert SystemOneNodeConfig.concurrency_from_env() == 300

    monkeypatch.setenv("SYSTEMONE_BACKEND", "local")
    assert SystemOneNodeConfig.concurrency_from_env() == 16

    monkeypatch.setenv("SYSTEMONE_MAX_CONCURRENCY", "42")
    assert SystemOneNodeConfig.concurrency_from_env() == 42


def test_hosted_backend_puts_fitted_images_in_the_state(monkeypatch) -> None:
    """OpenRouter 后端必须把缩放并补齐后的图片放进 state 内容数组。

    **1. 目的 / 保护的约定**
    保护托管后端的两个实测契约：顶层 ``images`` 会被 400 拒绝，图片必须以
    ``{"type": "image_url"}`` 放进 ``state`` 数组；且托管模型只接受每边
    280-1568 像素的图片，因此窄小的 Node 裁剪必须先缩放/补白（本用例的 120x60
    裁剪必须扩到 280x280 的白底画布）再发送。

    **2. 必要性（出错时的后果）**
    发成顶层 images 会得到
    ``Top-level images is not supported``；不满足尺寸上限会得到
    ``Invalid image dimensions``。两种情况都是整页每个 Node 失败，且错误信息只会
    指向服务端规则，排查者很难联想到是客户端图片格式问题。

    **3. 回归背景**
    非回归用例：两个契约均在 2026-11-16 对 OpenRouter 托管的
    ``typesafe/jev-1.13`` 实测确认（400 提示与尺寸限制）。

    **4. 与其他测试的关系**
    ``test_client_posts_a_choice_question_with_candidates`` 覆盖 local 后端的顶层
    images；本用例覆盖 openrouter 后端的 state 数组与尺寸补齐。

    **5. 何时更新或删除**
    - 更新：托管服务改为接受顶层 images 或改变尺寸限制时，同步修改断言与
      ``client.HOSTED_*`` 常量。
    - 删除：仅当托管后端被移除。
    """

    body = _posted_body(monkeypatch, _hosted_config())["json"]

    assert "images" not in body
    parts = body["state"]
    assert parts[0] == {"type": "text", "text": "crop description"}
    image_part = parts[1]
    assert image_part["type"] == "image_url"
    data_url = image_part["image_url"]["url"]
    assert data_url.startswith("data:image/png;base64,")
    sent = Image.open(
        BytesIO(base64.b64decode(data_url.split(",", 1)[1]))
    )
    assert sent.size == (280, 280)
    assert body["model"] == "typesafe/jev-1.13"


def test_hosted_backend_downsizes_a_tall_crop(monkeypatch) -> None:
    """超高的 Node 裁剪必须先按长边缩到 1568 像素以内再发送。

    **1. 目的 / 保护的约定**
    保护长边缩放：真实 Node 裁剪常见 150x1100 甚至更高，托管模型对每边有 1568 像素
    上限，客户端必须先等比缩小长边、再把短边补到 280，最终两个方向都落在
    280-1568 之间。

    **2. 必要性（出错时的后果）**
    不缩放会触发 ``Invalid image dimensions``；只缩放不补短边则短边仍低于 280，
    同样被拒。两者都会让高位裁剪的 Node 全部读不出来。

    **3. 回归背景**
    非回归用例：尺寸规则来自托管服务实测。

    **4. 与其他测试的关系**
    ``test_hosted_backend_puts_fitted_images_in_the_state`` 覆盖短边补齐；
    本用例覆盖长边缩放。

    **5. 何时更新或删除**
    - 更新：托管尺寸上限变化时同步修改断言。
    - 删除：仅当客户端不再负责适配尺寸。
    """

    calls: list[dict] = []

    def _post(url, json=None, headers=None, timeout=None):
        calls.append({"json": json})
        return _FakeResponse(
            {
                "answers": {
                    "answer": {
                        "type": "choice",
                        "choice": "INV1001-CBX-01",
                        "confidence": 1.0,
                        "probabilities": {},
                    }
                }
            }
        )

    _patch_transport(monkeypatch, _post)
    SystemOneClient(_hosted_config()).choose(
        "crop description",
        {"INV1001-CBX-01": "prints 01"},
        images=((png_bytes(200, 2400), "image/png"),),
    )

    data_url = calls[0]["json"]["state"][1]["image_url"]["url"]
    sent = Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
    assert max(sent.size) == client_module.HOSTED_MAX_SIDE
    assert min(sent.size) >= client_module.HOSTED_MIN_SIDE


def test_client_posts_a_choice_question_with_candidates(monkeypatch) -> None:
    """客户端必须按 /v1/systemone 的请求契约提交状态、图片与候选问题。

    **1. 目的 / 保护的约定**
    保护 ``SystemOneClient.choose`` 的线上契约：URL 是 ``SYSTEMONE_BASE_URL`` +
    ``SYSTEMONE_ENDPOINT_PATH``，模型名来自配置，``state`` 为文本，``images`` 是
    data URL 数组，``questions`` 下的问题为 ``type: choice`` 且 ``criteria`` 原样
    保留候选，返回的 choice/confidence/probabilities 被解析成 ``SystemOneChoice``。

    **2. 必要性（出错时的后果）**
    该服务的路由与普通 OpenAI 聊天接口不同（``/v1/chat/completions`` 会直接返回
    400 并提示改投 systemone）。若请求体字段名或结构写错，所有 Node 读取都会以
    HTTP 错误结束；若 ``criteria`` 被改写或丢项，选出的候选与页面表格脱节。

    **3. 回归背景**
    非回归用例：固定实测确认的服务契约（``openapi.json`` 的 SystemOneRequest）。

    **4. 与其他测试的关系**
    ``tests/test_agent3_systemone_node_names.py`` 的读取器用例都以假客户端运行，
    不检查 HTTP；本用例与下面的失败用例是唯一校验线上契约的地方。

    **5. 何时更新或删除**
    - 更新：服务端契约变化（字段改名、choice 结构变化）时同步修改断言。
    - 删除：仅当客户端被替换为官方 SDK。
    """

    calls: list[dict] = []
    payload = {
        "model": "clef-27b-fp8",
        "answers": {
            "answer": {
                "type": "choice",
                "choice": "INV1001-CBX-01",
                "confidence": 0.91,
                "probabilities": {
                    "INV1001-CBX-01": 0.91,
                    "No Match": 0.09,
                },
            }
        },
        "usage": {"input_tokens": 2233, "output_tokens": 0},
    }

    def _post(url, json=None, headers=None, timeout=None):
        calls.append(
            {"url": url, "json": json, "headers": headers, "timeout": timeout}
        )
        return _FakeResponse(payload)

    _patch_transport(monkeypatch, _post)
    client = SystemOneClient(
        config_fixture(SystemOneNodeConfig,
            base_url="http://systemone.test/",
            model="clef-27b-fp8",
            api_key="EMPTY",
        )
    )

    answer = client.choose(
        "crop description",
        {"INV1001-CBX-01": "prints 01", "No Match": "prints nothing"},
        images=((b"png", "image/png"),),
        instructions="pick one",
    )

    assert calls[0]["url"] == "http://systemone.test/v1/systemone"
    assert calls[0]["headers"]["Authorization"] == "Bearer EMPTY"
    body = calls[0]["json"]
    assert body["state"] == "crop description"
    assert body["images"][0]["url"].startswith("data:image/png;base64,")
    question = body["questions"]["answer"]
    assert question["type"] == "choice"
    assert question["instructions"] == "pick one"
    assert list(question["criteria"]) == ["INV1001-CBX-01", "No Match"]
    assert answer.choice == "INV1001-CBX-01"
    assert answer.confidence == pytest.approx(0.91)
    assert answer.probabilities["No Match"] == pytest.approx(0.09)


def test_client_reports_http_failures_and_bad_payloads(monkeypatch) -> None:
    """HTTP 错误与不合契约的响应必须归一为 SystemOneError。

    **1. 目的 / 保护的约定**
    保护客户端的失败归一化：非 2xx 响应、非 JSON 响应、缺少 answers 或 lack
    choice 的响应都抛出 ``SystemOneError``（带状态码或原因），而不是把半截数据
    当成答案，也不让 ``requests``/``json`` 的原始异常穿透到业务层。

    **2. 必要性（出错时的后果）**
    调用方按领域异常记录"该 Node 读取失败"并继续其它 Node。若异常类型不统一，
    页面级流程会中断；若把缺字段的响应猜成某个候选，会写出错误设备名而无任何告警。

    **3. 回归背景**
    非回归用例：固定失败路径，避免服务端改版时静默降级。

    **4. 与其他测试的关系**
    同文件 ``test_client_posts_a_choice_question_with_candidates`` 覆盖成功路径。

    **5. 何时更新或删除**
    - 更新：若新增可重试状态码或降级策略，补充对应断言。
    - 删除：仅当客户端不再直接处理 HTTP。
    """

    _patch_transport(
        monkeypatch,
        lambda *args, **kwargs: _FakeResponse({}, status_code=500),
    )
    client = SystemOneClient(_CONFIG)

    with pytest.raises(SystemOneError, match="500"):
        client.choose("state", {"a": "a"})

    _patch_transport(
        monkeypatch,
        lambda *args, **kwargs: _FakeResponse({"answers": {}}),
    )
    with pytest.raises(SystemOneError, match="answer"):
        client.choose("state", {"a": "a"})

    with pytest.raises(SystemOneError, match="twice"):
        client.choose("state", {"a": "a", "a ": "b"})


def test_client_skips_a_request_when_the_task_deadline_is_spent(monkeypatch) -> None:
    """页面预算耗尽后不得再发请求，必须立刻以超时错误结束该 Node。

    **1. 目的 / 保护的约定**
    保护"一个任务的 60 秒预算覆盖排队与请求"这一约定：决策客户端在发送前读取
    剩余预算，预算为 0 时直接抛 ``SystemOneError``，不占用连接、不影响同页其它
    已完成时长的 Node。

    **2. 必要性（出错时的后果）**
    没有这道检查时，靠后的 Node 仍会各自再等一个完整超时，整页耗时随 Node 数线性
    膨胀；用户看到的是"识别卡住"，而实际上预算早已用完。

    **3. 回归背景**
    非回归用例：与 OpenRouter 运行时共享同一 deadline 语义。

    **4. 与其他测试的关系**
    ``tests/test_openrouter_execution.py`` 覆盖 OpenRouter 侧的同一约定；
    本用例只覆盖决策客户端。

    **5. 何时更新或删除**
    - 更新：若预算机制改为取消令牌或超时中队形，改写断言。
    - 删除：仅当客户端不再受任务预算约束。
    """

    def _post(*args, **kwargs):
        raise AssertionError("no request may be sent after the budget is spent")

    _patch_transport(monkeypatch, _post)
    client = SystemOneClient(_CONFIG)

    with pytest.raises(SystemOneError, match="time limit"):
        with recognition_deadline(-1):
            client.choose("state", {"a": "a"})


class _FakeClock:
    """Deterministic clock: a stalled attempt then costs no real time."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_client_retries_a_cut_handshake(monkeypatch) -> None:
    """被切断的握手必须自动重试，不能让一个 Node 因此丢掉名称。

    **1. 目的 / 保护的约定**
    保护客户端的传输重试：SSL EOF、连接重置这类没有服务端答复的失败，会以同一个请求
    重发，最多 ``_DECISION_ATTEMPTS`` 次；重试之间按指数退避并加抖动，且整体仍受
    ``AGENT3_NODE_NAME_TIMEOUT_SECONDS`` 这一步的预算约束。

    **2. 必要性（出错时的后果）**
    一页会有上百个 Node 同时发起请求，每个请求各自建立 TLS 连接。企业代理、VPN 或做
    TLS 检查的防火墙偶发会切断其中个别握手（表现为 UNEXPECTED_EOF_WHILE_READING）。
    没有重试时，这一次抖动就永久变成该 Node 的 node_name_ocr_failed：用户看到"偶现
    某个 Node 读不出名字"，而服务、图纸与密钥其实都正常。

    **3. 回归背景**
    回归用例。现场在受限网络下偶现 SSLError(SSLEOFError(8, ...)) 并导致单 Node
    失败；requests 默认 max_retries=0，客户端此前没有任何重试。

    **4. 与其他测试的关系**
    ``test_client_stops_after_the_last_attempt`` 覆盖重试次数上限，
    ``test_client_does_not_retry_http_errors`` 覆盖"HTTP 状态码不重试"，
    ``test_client_keeps_retries_inside_the_step_budget`` 覆盖预算不足时不重试。

    **5. 何时更新或删除**
    - 更新：若改为连接池级重试或增加熔断，同步改断言。
    - 删除：仅当客户端不再直接发起 HTTP 请求。
    """

    calls: list[int] = []
    sleeps: list[float] = []

    def _post(url, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise _ssl_eof()
        return _FakeResponse(_answer_payload())

    monkeypatch.setattr(client_module, "sleep", sleeps.append)
    monkeypatch.setattr(client_module, "random", lambda: 1.0)
    _patch_transport(monkeypatch, _post)

    answer = SystemOneClient(_CONFIG).choose("state", {"a": "a"})

    assert answer.choice == "INV1001-CBX-01"
    assert len(calls) == 3
    # Exponential backoff, still inside the decision budget.
    assert sleeps == [pytest.approx(0.25), pytest.approx(0.5)]


def test_client_stops_after_the_last_attempt(monkeypatch) -> None:
    """重试用尽后必须报出读取失败，并在消息里带上是第几次尝试。

    **1. 目的 / 保护的约定**
    保护重试的上限与失败语义：连续传输失败时只尝试三次就放弃，抛 SystemOneError 且
    消息注明尝试次数与总耗时，调用方据此记 node_name_ocr_failed。

    **2. 必要性（出错时的后果）**
    若上限失效，一个不可达的服务会让每个 Node 无限重试，整页耗时爆炸；若吞掉异常
    返回空读数，用户会以为"这页没有名称"而不是"网络读不到"，排查方向完全错位。

    **3. 回归背景**
    非回归用例：与重试同批引入。

    **4. 与其他测试的关系**
    ``test_client_retries_a_cut_handshake`` 覆盖恢复路径，本用例覆盖放弃路径。

    **5. 何时更新或删除**
    - 更新：若改用别的错误类型或消息文案，同步改断言。
    - 删除：仅当客户端不再重试。
    """

    calls: list[int] = []

    def _post(url, **kwargs):
        calls.append(1)
        raise _ssl_eof()

    monkeypatch.setattr(client_module, "sleep", lambda seconds: None)
    monkeypatch.setattr(client_module, "random", lambda: 1.0)
    _patch_transport(monkeypatch, _post)

    with pytest.raises(SystemOneError, match="after 3 attempts"):
        SystemOneClient(_CONFIG).choose("state", {"a": "a"})

    assert len(calls) == 3


def test_client_does_not_retry_http_errors(monkeypatch) -> None:
    """HTTP 状态码是服务端的答复，不属于传输失败，绝不能重试。

    **1. 目的 / 保护的约定**
    保护重试的边界：只有"没有答复"的传输错误重试；4xx/5xx 是服务端明确答复，必须
    立刻抛出，同一次请求重发只会放大服务端压力。

    **2. 必要性（出错时的后果）**
    把 4xx（例如候选超长导致的 400）当成可重试错误，会让同一页每个 Node 都多发两次
    注定失败的请求，服务恢复前耗时翻三倍，日志里还出现三条一样的错误。

    **3. 回归背景**
    非回归用例：与重试同批引入，防止重试退化成"所有错误都重试"。

    **4. 与其他测试的关系**
    ``test_client_reports_http_failures_and_bad_payloads`` 覆盖错误归一，本用例补充
    "只发一次"。

    **5. 何时更新或删除**
    - 更新：若对 429 引入按 Retry-After 的退避重试，同步修改本用例。
    - 删除：仅当客户端不再处理 HTTP 状态。
    """

    calls: list[int] = []

    def _post(url, **kwargs):
        calls.append(1)
        return _FakeResponse({}, status_code=503)

    monkeypatch.setattr(client_module, "sleep", lambda seconds: None)
    _patch_transport(monkeypatch, _post)

    with pytest.raises(SystemOneError, match="503"):
        SystemOneClient(_CONFIG).choose("state", {"a": "a"})

    assert len(calls) == 1


def test_client_keeps_retries_inside_the_step_budget(monkeypatch) -> None:
    """预算不足以下一次尝试时不能重试，必须在本次预算内以超时错误结束。

    **1. 目的 / 保护的约定**
    保护"重试不额外申请预算"：决策总预算取 ``AGENT3_NODE_NAME_TIMEOUT_SECONDS``，
    退避后剩余时间不足一次握手时直接放弃，不 sleep、不发第二次请求。

    **2. 必要性（出错时的后果）**
    若重试不受预算约束，一个抖动的 Node 会拖过整页的预期时长，排队中的其它 Node 被
    一起拖慢，用户感知为"整页卡住"。

    **3. 回归背景**
    非回归用例：重试只消耗所属步骤的预算，不另开 provider 上限。

    **4. 与其他测试的关系**
    ``test_client_shares_the_budget_between_attempts`` 覆盖"预算够但单次尝试不能独占"，
    本用例覆盖"预算合法但不足以重试"。

    **5. 何时更新或删除**
    - 更新：若引入可跨 Node 共享的全局预算，迁移到对应用例。
    - 删除：仅当客户端不再受单次决策预算约束。
    """

    calls: list[int] = []

    def _post(url, **kwargs):
        calls.append(1)
        raise _ssl_eof()

    def _no_sleep(seconds):
        raise AssertionError("no backoff may be spent without budget")

    monkeypatch.setattr(client_module, "sleep", _no_sleep)
    _patch_transport(monkeypatch, _post)

    # 消息要说明重试被跳过（没有 "after N attempts"），否则现场只会看到一次
    # 没有尝试次数的传输错误，无法判断到底重试过没有。
    with pytest.raises(SystemOneError, match="after 1 attempt of 3"):
        SystemOneClient(_CONFIG).choose("state", {"a": "a"}, timeout=0.05)

    assert len(calls) == 1


def test_client_reuses_one_session_per_worker_thread(monkeypatch) -> None:
    """每个工作线程复用自己的连接，避免一页上百次 TLS 握手。

    **1. 目的 / 保护的约定**
    保护连接复用：同一线程的多次决策共用同一个 requests.Session（keep-alive），
    不同线程各自一份——Session 持有可变请求状态，不能在多线程间共享。

    **2. 必要性（出错时的后果）**
    逐 Node 新建连接意味着每页上百次 TLS 握手，在代理/VPN 链路上正是抖动来源；若误
    把同一个 Session 共享给所有线程，并发请求会互相覆盖会话状态，表现为随机串包或
    认证头丢失。

    **3. 回归背景**
    回归用例：System One 客户端此前每次调用都新建连接。

    **4. 与其他测试的关系**
    其余用例通过 ``_patch_transport`` 直接替换传输，不检查 Session 的归属；本用例是
    "每线程一份"的唯一保护。

    **5. 何时更新或删除**
    - 更新：若改用连接池库（httpx）或共享 Session + 锁，改写断言。
    - 删除：仅当客户端不再持有连接状态。
    """

    built: list[object] = []

    class _RecordingSession:
        def __init__(self) -> None:
            built.append(self)
            self.post = lambda url, **kwargs: _FakeResponse(_answer_payload())
            self.mount = lambda prefix, adapter: None

        def merge_environment_settings(
            self, url, proxies, stream, verify, cert
        ):
            return {
                "verify": True,
                "proxies": {},
                "stream": stream,
                "cert": cert,
            }

    monkeypatch.setattr(client_module.requests, "Session", _RecordingSession)
    client = SystemOneClient(_CONFIG)

    client.choose("state", {"a": "a"})
    client.choose("state", {"a": "a"})
    assert len(built) == 1

    failures: list[BaseException] = []

    def _worker() -> None:
        try:
            client.choose("state", {"a": "a"})
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            failures.append(exc)

    worker = Thread(target=_worker)
    worker.start()
    worker.join()

    assert failures == []
    assert len(built) == 2


def test_client_shares_the_budget_between_attempts(monkeypatch) -> None:
    """单次尝试只能用预算的一部分，握手卡死时必须给重试留下机会。

    **1. 目的 / 保护的约定**
    保护"一次尝试不吞掉整份预算"：决策预算 60 秒、最多三次，第一次尝试的超时是剩余
    预算除以剩余尝试次数（20 秒），卡死的握手超时后仍有约 40 秒重试；只有最后一次
    尝试才拿走剩下的全部时间。连接与读取共用这一份份额，不另设 provider 上限。

    **2. 必要性（出错时的后果）**
    现场的失败形态是"请求卡住约一分钟、然后连接被对端关闭"。读超时等于整份预算时，
    第一次尝试就吃掉 60 秒，重试因剩余不足被跳过——用户看到的正是没有尝试次数后缀的
    System One request failed: ...SSLEOFError...。按尝试均分后，同一类失败会先以
    超时结束第一次尝试，再用剩下的机会拿到答案。

    **3. 回归背景**
    回归用例：重试引入时仍把整份预算交给第一次尝试，本用例钉住按尝试均分。

    **4. 与其他测试的关系**
    ``test_client_stops_after_the_last_attempt`` 覆盖次数上限，
    ``test_client_keeps_retries_inside_the_step_budget`` 覆盖"预算太小直接放弃"，
    本用例覆盖"预算够但单次尝试不能独占"。

    **5. 何时更新或删除**
    - 更新：若改为按剩余时间自适应或引入全局 deadline，同步改期望的超时值。
    - 删除：仅当客户端不再限制单次尝试的时长。
    """

    clock = _FakeClock()
    timeouts: list[float] = []

    def _post(url, json=None, headers=None, timeout=None):
        timeouts.append(timeout)
        # A stalled handshake burns exactly the time it was given.
        clock.advance(timeout)
        raise _ssl_eof()

    monkeypatch.setattr(client_module, "monotonic", clock)
    monkeypatch.setattr(client_module, "sleep", clock.advance)
    monkeypatch.setattr(client_module, "random", lambda: 1.0)
    _patch_transport(monkeypatch, _post)

    with pytest.raises(SystemOneError, match="after 3 attempts"):
        SystemOneClient(_CONFIG).choose("state", {"a": "a"}, timeout=60.0)

    assert timeouts == [
        pytest.approx(20.0),
        pytest.approx(19.875),
        pytest.approx(19.375),
    ]
    # Three attempts, all inside the one decision budget.
    assert clock.now == pytest.approx(60.0)


def test_client_retries_a_stalled_response(monkeypatch) -> None:
    """对端一直不回应（读超时）也要重试，不能直接算作读取失败。

    **1. 目的 / 保护的约定**
    保护重试的覆盖范围：没有答复的传输失败包括两种形态——握手被切断，以及请求发出
    后对端不再返回任何字节。两者都重发同一个请求，最多三次。

    **2. 必要性（出错时的后果）**
    SSLEOFError 只是失败形态之一；同一条链路上更常见的是连接建立后长时间无响应，
    requests 抛 ReadTimeout。若只把握手错误算作可重试，这类失败会绕过整条重试路径，
    直接变成 node_name_ocr_failed。

    **3. 回归背景**
    回归用例：最初的传输重试只登记了 SSLError / ConnectionError /
    ChunkedEncodingError。

    **4. 与其他测试的关系**
    ``test_client_retries_a_cut_handshake`` 覆盖握手被切断，本用例覆盖"有连接无响应"。

    **5. 何时更新或删除**
    - 更新：若引入按错误类型区分的退避策略，同步改断言。
    - 删除：仅当客户端不再重试传输失败。
    """

    calls: list[int] = []

    def _post(url, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise client_module.requests.exceptions.ReadTimeout(
                "HTTPSConnectionPool(host='openrouter.ai', port=443): "
                "Read timed out. (read timeout=20)"
            )
        return _FakeResponse(_answer_payload())

    monkeypatch.setattr(client_module, "sleep", lambda seconds: None)
    monkeypatch.setattr(client_module, "random", lambda: 1.0)
    _patch_transport(monkeypatch, _post)

    answer = SystemOneClient(_CONFIG).choose("state", {"a": "a"})

    assert answer.choice == "INV1001-CBX-01"
    assert len(calls) == 2


def test_client_shares_one_tls_context_across_sessions(monkeypatch) -> None:
    """所有工作线程共用一份 TLS 上下文，连接时不再重新解析 CA 包。

    **1. 目的 / 保护的约定**
    保护 TLS 上下文的复用：进程内按 CA 包只构建一次上下文，每个工作线程的 Session
    都复用它，并且不再把 CA 包路径留在连接上（urllib3 会因此每建一条连接就重新解析
    一次）。

    **2. 必要性（出错时的后果）**
    打包版固定使用 Python 3.13.5 / OpenSSL 3.0.16：这份 OpenSSL 每次
    load_verify_locations 都要重新解析 certifi 的 150 多张证书（实测约 0.3-0.4 秒），
    而源码环境的 3.12 / OpenSSL 3.5.6 首次 0.015 秒、之后 0 秒。urllib3 是每建一条
    连接就解析一次，于是同一页 22 个 Node 的并发请求在 GIL 上排队解析，最后一条连接
    TCP 已建立却要等约 7 秒才发出 ClientHello——这正是打包版偶发（服务器/中间盒把
    迟迟不握手的连接掐掉）而源码版几乎不出现的差异；机器一忙，等待会更长。

    **3. 回归背景**
    回归用例：随"共享 TLS 上下文"引入，用于解释并消除打包版与源码版的行为差异。

    **4. 与其他测试的关系**
    ``test_client_reuses_one_session_per_worker_thread`` 覆盖 Session 归属，本用例
    覆盖 Session 之下的 TLS 上下文与 CA 解析次数。

    **5. 何时更新或删除**
    - 更新：若改用 httpx 或自建连接池，同步改写断言。
    - 删除：仅当客户端不再自行管理 TLS 上下文。
    """

    loads: list[object] = []
    original = client_module.ssl.SSLContext.load_verify_locations

    def _counting(self, cafile=None, capath=None, cadata=None):
        loads.append(cafile if cafile is not None else capath)
        return original(self, cafile, capath, cadata)

    monkeypatch.setattr(
        client_module.ssl.SSLContext,
        "load_verify_locations",
        _counting,
    )
    monkeypatch.setattr(client_module, "_SSL_CONTEXTS", {})
    # A developer machine may point requests at a corporate bundle; the count
    # below is about calls, not about which bundle wins.
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)

    first = client_module.shared_ssl_context()
    second = client_module.shared_ssl_context()

    assert first is second
    assert len(loads) == 1

    client = SystemOneClient(_CONFIG)
    session = client._session()
    adapter = session.get_adapter("https://openrouter.ai/api/v1/systemone")
    assert isinstance(adapter, client_module._SharedContextAdapter)

    conn = SimpleNamespace(
        ca_certs="bundle.pem",
        ca_cert_dir="certs",
        ca_cert_data="blob",
        cert_reqs=None,
    )
    adapter.cert_verify(
        conn, "https://openrouter.ai/api/v1/systemone", True, None
    )
    # The pinned context already trusts these roots; the path must be gone
    # so urllib3 does not parse the bundle again for every connection.
    assert conn.ca_certs is None
    assert conn.ca_cert_dir is None
    assert conn.ca_cert_data is None
    assert conn.cert_reqs == "CERT_REQUIRED"

    unverified = SimpleNamespace(
        ca_certs="keep.pem",
        ca_cert_dir=None,
        ca_cert_data=None,
        cert_reqs=None,
    )
    adapter.cert_verify(
        unverified, "https://openrouter.ai/api/v1/systemone", False, None
    )
    # requests itself clears the bundle for an unverified connection; the
    # adapter must not put it back.
    assert unverified.ca_certs is None
    assert unverified.cert_reqs == "CERT_NONE"
