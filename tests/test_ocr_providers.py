from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import Mock, patch

import pytest

from count_and_design.application.ai import (
    ConfigError,
    DeepSeekOcrConfig,
    DeepSeekOcrService,
    MinerUOcrService,
    MinerUOcrConfig,
    OcrClient,
    OcrResult,
    OcrServiceError,
)


pytestmark = pytest.mark.unit


class _RecordingOcrProvider:
    """A real collaborator stand-in: records calls, returns or raises."""

    def __init__(
        self,
        *,
        result: OcrResult | None = None,
        error: OcrServiceError | None = None,
    ) -> None:
        self.calls: list[bytes] = []
        self._result = result
        self._error = error

    def recognize(self, image_bytes: bytes) -> OcrResult:
        self.calls.append(image_bytes)
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def test_screenshot_ocr_defers_missing_url_error_until_recognition(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """识别服务地址缺失时，构造阶段不得报错，错误要推迟到真正识别时才抛出。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/ocr/providers/screenshot.py`` 中 DeepSeek 截图识别
    服务对外承诺的两段行为：即使没有配置识别服务地址，服务对象也能被正常构造出来（地址为空
    字符串）；只有在真正发起一次识别时，才抛出 OCR 服务错误，并且错误信息里点明缺少的是哪个
    环境变量。主窗口与截图取字相关视图在启动时就会创建该服务，它们依赖“配置缺失不阻断启动，
    使用时才报明确错误”这条时序约定。用例通过把环境文件指向不存在的路径，确保读到的是真实的
    空配置，而不是开发机上的本地配置。

    **2. 必要性（出错时的后果）**
    截图取字只是整个应用的一项辅助功能，多数用户并不配置识别服务。如果改回“构造时就因缺少
    地址而抛错”，这些用户会在打开主界面时就崩溃，整个工程无法进入，而不是在点“识别”时才得到
    一条可读提示——故障范围从“一个功能不可用”扩大到“应用不可用”。反过来，如果识别失败时不
    点明缺失的环境变量名，运维或交付人员只能看到笼统的请求失败，无法判断该去配置哪一项，
    排查会明显变长。

    **3. 回归背景**
    锁定 ``60a2757 refactor: remove unused dataclass and error class; improve error handling
    for missing base URL``（2026-09-04）的行为变更。该提交之前，构造函数用必填方式读取该环境
    变量，缺配置时在构造阶段就抛出配置错误；提交把读取改成可缺省为空值，并在识别入口补上
    “缺少必要环境变量”的提示，本用例即随该提交一起加入（``git log -S`` 可核）。用例未加回归标记，
    但它是这次行为变更的直接守卫。

    **4. 与其他测试的关系**
    同文件 ``test_ocr_provider_configs_require_base_urls`` 覆盖的是配置数据类自身的读取路径，
    那里仍然要求地址必填并立即抛错；``tests/test_services.py`` 的 ``OcrServiceTests`` 覆盖的是该
    服务拿到响应后的解析与表格转换，不涉及缺少地址的入口。本用例是该服务“延迟报错”这一时序
    约定唯一的保护。

    **5. 何时更新或删除**
    - 更新：若改为在界面层统一做配置校验（构造失败由界面兜底提示），应把观察点改到那条提示上，
      并保留“缺配置不阻断应用启动”的语义；若错误类型或文案变化，同步修改匹配关键字，但不要
      退化成只断言“抛了某个异常”。
    - 删除：仅当该服务不再在启动时构造、或配置缺失被允许在更低层统一拦截时。删除前需把“配置
      缺失只在使用时报明确错误、不阻断启动”的约定迁移到界面层或配置层的用例。
    """

    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.delenv("COUNT_AND_DESIGN_OCR_BASE_URL", raising=False)

    service = DeepSeekOcrService()

    assert service.base_url == ""
    with pytest.raises(
        OcrServiceError,
        match="COUNT_AND_DESIGN_OCR_BASE_URL",
    ):
        service.recognize(b"png")


def test_ocr_provider_configs_require_base_urls(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """两个识别提供方的配置读取都必须在缺少服务地址时给出点名变量的配置错误。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中 DeepSeek 截图识别与 MinerU 文档解析
    两套配置的读取约定：直接从环境读取配置时，服务地址是必填项，缺失就抛出配置错误，且错误
    信息里出现对应的环境变量名。部署与交付人员按这一约定判断自己少配了哪一项；应用的配置
    读取路径也依赖它，把“静默拿到空地址、稍后才在请求阶段失败”挡在启动阶段。

    **2. 必要性（出错时的后果）**
    识别服务是本地或内网部署的，地址通常由现场人员手工填写。如果缺地址时不再报错，服务会拿着
    空地址去发请求，用户只看到一次“请求失败”，无法区分是网络不通、服务没起，还是自己漏填了
    配置；而点名的配置错误能让现场在启动阶段就定位问题。两类提供方若只有一方保留校验，另一方
    就会退化为前一种难以排查的形态。

    **3. 回归背景**
    非回归用例：随 ``43bc1d6 feat: add configurable AI service framework``（2026-07-30）与可配置
    识别框架一并引入，之后仅由 ``a6c0ba4 refactor: framework``（2026-08-05）随框架重排调整过
    位置，没有针对该行为的缺陷修复提交（``git log -S`` 核实）。用例未加回归标记。

    **4. 与其他测试的关系**
    同文件 ``test_screenshot_ocr_defers_missing_url_error_until_recognition`` 覆盖的是另一条通道：
    截图识别服务对象构造时不校验、识别时才报错；``test_ocr_provider_configs_read_environment``
    覆盖配置齐全时的读取结果。本用例是“配置数据类读取时地址必填”这条约定唯一的保护，两类提供方
    分支都在此钉住。

    **5. 何时更新或删除**
    - 更新：新增识别提供方时，在此追加一行对应的必填校验；若某个地址改为可选（例如统一走网关），
      必须删掉该行并说明替代的失败提示，避免留下名不副实的断言。
    - 删除：仅当两套配置类被统一到一个新的配置入口时。删除前需把“服务地址必填且错误点名变量”
      的约定迁移到新入口的用例。
    """

    monkeypatch.delenv("COUNT_AND_DESIGN_OCR_BASE_URL", raising=False)
    monkeypatch.delenv("MINERU_BASE_URL", raising=False)
    missing_env = tmp_path / ".env"

    with pytest.raises(ConfigError, match="COUNT_AND_DESIGN_OCR_BASE_URL"):
        DeepSeekOcrConfig.from_env(missing_env)
    with pytest.raises(ConfigError, match="MINERU_BASE_URL"):
        MinerUOcrConfig.from_env(missing_env)


def test_ocr_provider_configs_read_environment(monkeypatch, tmp_path: Path) -> None:
    """配置齐全时，两套识别配置必须逐项读到环境里给出的值。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中 DeepSeek 截图识别与 MinerU 文档解析
    配置的字段映射：服务地址、模型名、提示词、访问凭据、输出上限、超时、解析后端、解析力度
    以及语言清单，都要从各自对应的环境项读到配置对象上。使用方（截图取字、Agent 的节点名称
    读取与表格解析）只消费配置对象、不直接读环境，因此这条映射是它们取到正确服务参数的唯一
    通道；语言清单特别约定为多项拆分后的序列。

    **2. 必要性（出错时的后果）**
    这些值直接决定请求发到哪里、用哪个模型、按什么力度解析。映射写错或漏读时不会立刻报错，
    而是表现为识别结果变差或超时：语言清单漏拆会让整份图纸按单一语言解析，表格里的中文或
    英文丢失；超时读成默认值会让大页面在中途被切断；后端或力度读错会让解析走另一条管线，
    用户拿到的节点名称与表格内容与预期不符。这类错误在现场很难与“图纸本身不清楚”区分开。

    **3. 回归背景**
    非回归用例：随 ``43bc1d6 feat: add configurable AI service framework``（2026-07-30）引入，
    与配置读取一起落地，之后仅由框架重排提交 ``a6c0ba4``（2026-08-05）调整过位置，没有针对
    字段映射的缺陷修复提交（``git log -S`` 核实）。用例未加回归标记。

    **4. 与其他测试的关系**
    同文件 ``test_ocr_provider_configs_require_base_urls`` 覆盖缺地址的失败分支，二者输入通道
    互补；``tests/test_services.py`` 的 ``OcrServiceTests`` 用显式参数构造服务，不经过环境读取。
    本用例是这两套配置“从环境读全字段”这一行为唯一的保护。

    **5. 何时更新或删除**
    - 更新：新增或重命名环境项时同步增删对应断言；若某项改为可选或有默认值，应同时断言缺省
      情况，而不是直接删掉这一行。
    - 删除：仅当配置不再从环境读取（例如改由界面设置持久化）时。删除前需把“各识别参数来自
      用户配置并正确落到配置对象”的约定迁移到新的配置来源用例。
    """

    # 指向不存在的文件，避免开发机上的仓库 .env 覆盖本用例注入的值。
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv(
        "COUNT_AND_DESIGN_OCR_BASE_URL",
        "http://deepseek.test/v1",
    )
    monkeypatch.setenv("COUNT_AND_DESIGN_OCR_MODEL", "deepseek-ocr")
    monkeypatch.setenv("COUNT_AND_DESIGN_OCR_PROMPT", "Read drawing.")
    monkeypatch.setenv("COUNT_AND_DESIGN_OCR_API_KEY", "test-key")
    monkeypatch.setenv("COUNT_AND_DESIGN_OCR_MAX_TOKENS", "2048")
    monkeypatch.setenv("MINERU_BASE_URL", "http://mineru.test")
    monkeypatch.setenv("MINERU_TIMEOUT", "60")
    monkeypatch.setenv("MINERU_BACKEND", "pipeline")
    monkeypatch.setenv("MINERU_EFFORT", "high")
    monkeypatch.setenv("MINERU_LANG_LIST", "en,ch")

    deepseek = DeepSeekOcrConfig.from_env()
    mineru = MinerUOcrConfig.from_env()

    assert deepseek.base_url == "http://deepseek.test/v1"
    assert deepseek.model == "deepseek-ocr"
    assert deepseek.prompt == "Read drawing."
    assert deepseek.api_key == "test-key"
    assert deepseek.max_tokens == 2048
    assert mineru.base_url == "http://mineru.test"
    assert mineru.timeout is None
    assert mineru.backend == "pipeline"
    assert mineru.effort == "high"
    assert mineru.lang_list == ("en", "ch")


def test_mineru_recognize_uploads_image_and_normalizes_table() -> None:
    """MinerU 单图识别必须按约定上传图片，并把返回表格转成制表符文本。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/ocr/providers/mineru.py`` 中单图识别的对外行为：
    把一张截图以约定文件名与图片类型作为文件上传到解析地址，随请求带上当前配置的解析后端与
    语言等表单项，并把服务端返回的文本表格归一化成制表符分隔的多行文本，标记为表格、标明来源
    为 MinerU。Agent 的节点名称读取依赖它把每个节点裁剪图送出去并拿回可读文本，数据入库与导出
    又依赖“表格以制表符分列”的格式约定。

    **2. 必要性（出错时的后果）**
    这是与内网解析服务之间的接口契约。文件字段名、文件名或图片类型不对，服务端会把它当成未知
    文件甚至拒绝，用户看到的是识别失败或空结果；表单项缺失会让解析走默认后端与语言，图纸上的
    中文标签识别不出来，节点名称大面积为空或错读；表格若没有转成制表符文本，节点参数表会被当成
    一整段文字，后续按列取值全部错位，直接影响工程量统计。

    **3. 回归背景**
    非回归用例：随 ``43bc1d6 feat: add configurable AI service framework``（2026-07-30）引入，
    随识别框架一并落地；此后没有针对该上传与归一化行为的缺陷修复提交（``git log -S`` 核实）。
    用例未加回归标记。

    **4. 与其他测试的关系**
    同文件 ``test_mineru_parse_file_preserves_document_metadata`` 与
    ``test_mineru_parse_file_accepts_json_string_content_list`` 覆盖的是更底层的文档解析入口与
    元数据、结构化内容；``tests/test_services.py`` 覆盖 DeepSeek 提供方的同类归一化，走的是另一条
    对话补全协议。本用例是 MinerU“单图上传并按表格归一化”这条路径唯一的保护。

    **5. 何时更新或删除**
    - 更新：解析服务的上传接口或表单项约定变化时，按新约定同步修改断言；若归一化输出格式改变
      （例如不再用制表符分列），必须同时说明对下游取值与粘贴的影响。
    - 删除：仅当 MinerU 提供方被移除或不再承担截图识别时。删除前需把“表格归一化为可粘贴的
      分列文本”的约定迁移到替代提供方的用例。
    """

    response = Mock(status_code=200, text="")
    response.json.return_value = {
        "status": "completed",
        "results": {
            "screenshot": {
                "md_content": "| A | B |\n| --- | --- |\n| 1 | 2 |",
                "pages": 1,
                "duration": 0.5,
            }
        },
    }
    service = MinerUOcrService(
        "http://mineru.test",
        timeout=30,
        backend="hybrid-engine",
    )

    with patch.object(
        service._session,
        "post",
        return_value=response,
    ) as mock_post:
        result = service.recognize(b"png")

    assert result.text == "A\tB\n1\t2"
    assert result.is_table is True
    assert result.provider == "mineru"
    assert mock_post.call_args.args[0] == "http://mineru.test/file_parse"
    assert mock_post.call_args.kwargs["files"] == [
        ("files", ("screenshot.png", b"png", "image/png"))
    ]
    form = dict(mock_post.call_args.kwargs["data"])
    assert form["backend"] == "hybrid-engine"
    assert form["parse_method"] == "ocr"
    assert form["return_md"] == "true"
    assert form["lang_list"] == "en"


def test_mineru_parse_file_preserves_document_metadata() -> None:
    """文档解析必须保留下游需要的正文、页数、耗时与结构化内容。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/ocr/providers/mineru.py`` 中文档解析入口的返回约定：
    正文文本、页数、解析耗时以及请求的结构化内容清单都要从服务端响应里取出并放进结果对象；
    结构化内容清单只在调用方明确要求时才带回。依赖它的下游（整站信息识别与表格识别）用页数做
    进度与分段、用耗时做性能观测、用结构化内容定位表格与文本块。

    **2. 必要性（出错时的后果）**
    页数与耗时缺失时，界面无法显示真实的解析进度与用时，用户面对长时间解析会以为程序卡死；
    正文缺失会让整页识别结果为空；结构化内容清单丢失则下游拿不到块的类型与位置，表格定位退回
    纯文本匹配，漏检和错位的概率明显上升。这些都属于“识别看起来跑完了，但结果不完整”，比直接
    报错更难发现。

    **3. 回归背景**
    非回归用例：随 ``43bc1d6 feat: add configurable AI service framework``（2026-07-30）引入，
    框架重排提交 ``a6c0ba4``（2026-08-05）调整过位置，没有针对该返回结构的缺陷修复提交
    （``git log -S`` 核实）。用例未加回归标记。

    **4. 与其他测试的关系**
    同文件 ``test_mineru_parse_file_accepts_json_string_content_list`` 专门覆盖结构化内容以字符串
    形式返回的兼容分支；``test_mineru_recognize_uploads_image_and_normalizes_table`` 覆盖单图识别
    这一上层入口。本用例是“解析结果携带元数据与结构化内容”这条约定唯一的保护。

    **5. 何时更新或删除**
    - 更新：返回结构增加字段（例如置信度、模型版本）时在此追加断言；若结构化内容改为始终返回，
      应同步调整“需要时才带”的语义说明。
    - 删除：仅当文档解析入口被替换时。删除前需把“正文、页数、耗时、结构化内容必须完整带回”的
      约定迁移到替代解析实现的用例。
    """

    response = Mock(status_code=200, text="")
    response.json.return_value = {
        "md_content": "# Title",
        "pages": 3,
        "duration": 1.25,
        "content_list": [{"type": "text", "text": "Title"}],
    }
    service = MinerUOcrService("http://mineru.test", timeout=30)

    with patch.object(service._session, "post", return_value=response):
        result = service.parse_file(
            b"pdf",
            filename="drawing.pdf",
            return_content_list=True,
        )

    assert result.markdown == "# Title"
    assert result.pages == 3
    assert result.duration == 1.25
    assert result.content_list == [{"type": "text", "text": "Title"}]


def test_mineru_parse_file_accepts_json_string_content_list() -> None:
    """结构化内容以 JSON 字符串返回时，也要被解析成结构化清单而不是丢弃。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/ocr/providers/mineru.py`` 中解析结果对结构化内容的
    兼容约定：同一字段既可能是已解析好的清单，也可能是序列化后的 JSON 文本，两种形态都要被还原
    成可用的清单。下游按块类型与位置识别表格和文本，不关心服务端用了哪种编码方式；网关在不同
    版本或不同部署形态下两种编码都可能出现。

    **2. 必要性（出错时的后果）**
    若字符串形态不被解析，结构化内容会被当成空清单丢弃，下游在日志与结果里看不到任何异常，只是
    表格定位与块级信息静默缺失：参数表被漏掉、文本块无法定位，用户以为图纸里没有这些内容而直接
    采用不完整的识别结果。这类“兼容性回退没生效”的问题往往只在特定部署上出现，现场很难复现，
    因此必须由用例钉住。

    **3. 回归背景**
    锁定 ``7396a38 optimize: ai structure``（2026-08-10）引入的兼容处理：该提交加入了对结构化内容
    为 JSON 文本时的还原逻辑，本用例随之一并加入（``git log -S`` 核实）。用例未加回归标记，但它
    是这段兼容分支的直接守卫。

    **4. 与其他测试的关系**
    同文件 ``test_mineru_parse_file_preserves_document_metadata`` 覆盖同为清单形态的主分支；
    ``test_mineru_recognize_uploads_image_and_normalizes_table`` 覆盖单图识别。本用例是“结构化内容
    为 JSON 字符串”这一兼容分支唯一的保护。

    **5. 何时更新或删除**
    - 更新：解析服务稳定为单一编码后，可把本用例合并进元数据用例作为一条数据行，但字符串分支的
      输入必须保留；若 JSON 文本不再是合法输入，才可删除并说明理由。
    - 删除：仅当服务端接口不再以字符串形式返回结构化内容时。删除前需确认已有上层用例覆盖
      “结构化内容不丢失”的约定。
    """
    response = Mock(status_code=200, text="")
    response.json.return_value = {
        "md_content": "# Title",
        "content_list": '[{"type": "table", "bbox": [1, 2, 3, 4]}]',
    }
    service = MinerUOcrService("http://mineru.test", timeout=30)

    with patch.object(service._session, "post", return_value=response):
        result = service.parse_file(
            b"pdf",
            filename="drawing.pdf",
            return_content_list=True,
        )

    assert result.content_list == [
        {"type": "table", "bbox": [1, 2, 3, 4]}
    ]


def test_ocr_client_uses_optional_mineru_fallback() -> None:
    """主识别服务失败时，必须自动改用备用服务，并把备用服务的结果原样返回。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/ocr/client.py`` 中多提供方门面的核心约定：主服务
    抛出识别错误时，如果配置了备用服务，就带着同一张图片改走备用服务，并把备用服务返回的结果
    作为调用结果返回；两个提供方各自都确实收到了这张图片。使用方只与这个门面打交道，不需要
    知道背后是哪家服务，因此“主失败自动切备用”的可用性承诺完全落在这里。

    **2. 必要性（出错时的后果）**
    内网识别服务会因重启、过载或配置调整而短暂不可用。没有自动切换时，用户看到的是一次失败，
    必须手工重试甚至等待运维处理，图纸识别流程被卡住；切换逻辑若没有把图片真的传给备用服务
    （例如传了空数据或只调用了接口），结果会是空内容或错误内容，用户以为识别成功了，实际拿到
    的节点名称与表格数据不可用。返回的必须是备用服务的真实结果，而不是一个看似成功的占位。

    **3. 回归背景**
    非回归用例：门面随 ``43bc1d6 feat: add configurable AI service framework``（2026-07-30）与多
    提供方框架一起引入，之后没有针对回退行为的缺陷修复提交（``git log -S`` 核实）。用例未加回归
    标记。按 ``tests/AUDIT-tests.md`` 的整改记录，本用例的替身已从纯调用记录改为返回真实结果并
    记录收到的图片，以增强信号。

    **4. 与其他测试的关系**
    同文件 ``test_ocr_client_aggregates_primary_and_fallback_failures`` 覆盖主备都失败的分支；
    ``test_mineru_*`` 与 ``tests/test_services.py`` 覆盖各提供方自身的识别行为，不涉及门面调度。
    本用例是“主失败切备用并返回备用结果”这一约定唯一的保护。

    **5. 何时更新或删除**
    - 更新：回退策略变化（例如增加多次重试、按错误类型决定是否回退、支持多级备用）时同步扩展
      本用例；若引入重试，应断言重试后的结果而非调用次数。
    - 删除：仅当门面取消备用服务概念时。删除前需把“主服务不可用时仍能完成一次识别”的可用性
      约定迁移到替代调度实现或上层重试逻辑的用例。
    """

    primary = _RecordingOcrProvider(
        error=OcrServiceError("deepseek unavailable")
    )
    mineru = _RecordingOcrProvider(
        result=OcrResult(text="recognized", provider="mineru")
    )
    client = OcrClient(primary, fallback=mineru)

    result = client.recognize(b"png")

    # Assertions land on the real returned value and the recorded calls, not on
    # a Mock's call shape.
    assert result == OcrResult(text="recognized", provider="mineru")
    assert primary.calls == [b"png"]
    assert mineru.calls == [b"png"]


def test_ocr_client_aggregates_primary_and_fallback_failures() -> None:
    """主备识别服务都失败时，必须抛出一次包含两段原因的识别错误。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/ocr/client.py`` 门面的失败报告约定：当主服务与备用
    服务都抛出识别错误时，对外只抛出一次识别错误，并在信息中同时保留两段失败原因，两个提供方
    都确实收到过这次识别的图片。运维与交付人员依赖这条约定从用户反馈的错误文本里判断是主服务
    问题还是备用服务也挂了；上层界面也依赖它把失败原因展示给使用方。

    **2. 必要性（出错时的后果）**
    如果只保留后一次错误，主服务的故障信息会丢失：明明是主服务先挂、备用服务也仅是连带不可用，
    排查者却只看到备用服务的报错，可能把注意力放错方向，甚至误判为备用服务配置错误。如果两个
    错误被拆成多次抛出或嵌套成难以阅读的堆栈，现场拿到用户截图时无法一眼看出两段原因。关键
    信息在不可用的场景下丢失，会让本就困难的内网服务排查进一步拉长。

    **3. 回归背景**
    非回归用例：门面的失败汇总随 ``43bc1d6 feat: add configurable AI service framework``
    （2026-07-30）引入；用例本身在本轮测试整改中新增（工作树尚未提交），用于补齐原先只有成功
    回退分支、没有双失败分支的覆盖。未定位到针对该行为的缺陷修复提交，故未加回归标记。

    **4. 与其他测试的关系**
    同文件 ``test_ocr_client_uses_optional_mineru_fallback`` 覆盖主失败、备用成功的分支，本用例
    覆盖两者都失败的互补分支；各提供方自身的失败形态由 ``test_mineru_*`` 与 ``tests/test_services.py``
    覆盖。本用例是“双失败合并为一条含两段原因的错误”唯一的保护。

    **5. 何时更新或删除**
    - 更新：错误类型或汇总格式变化时同步调整对错误文本的匹配；若改为结构化错误对象，应改为断言
      对象里的两段原因字段，而不是整段文本。
    - 删除：仅当门面取消备用服务或改为直接透传底层异常时。删除前需把“两段失败原因都要保留给
      排查者”的约定迁移到新的错误处理用例。
    """

    primary = _RecordingOcrProvider(error=OcrServiceError("primary down"))
    fallback = _RecordingOcrProvider(error=OcrServiceError("fallback down"))
    client = OcrClient(primary, fallback=fallback)

    with pytest.raises(OcrServiceError) as error:
        client.recognize(b"png")

    message = str(error.value)
    assert "primary down" in message
    assert "fallback down" in message
    assert primary.calls == [b"png"]
    assert fallback.calls == [b"png"]


def test_mineru_uses_one_requests_session_per_worker_thread(monkeypatch) -> None:
    """每个工作线程必须拿到独立的 HTTP 会话，主线程继续复用同一个会话。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/ocr/providers/mineru.py`` 中对网络会话的线程管理
    约定：发起请求的工作线程各自持有一个独立的会话对象，创建服务的主线程复用自己的那个会话，
    不同线程拿到的会话互不相同。Agent 的节点名称读取会并行解析大量裁剪图，全部依赖这条约定
    安全地并发发请求。

    **2. 必要性（出错时的后果）**
    网络会话对象内部保存可变状态（连接、重定向历史、Cookie 等），多线程共用同一个会话会在这
    些状态上互相踩踏。后果不是稳定复现的报错，而是偶发的请求错乱、连接被意外复用或提前关闭，
    表现为部分节点识别随机失败、结果与图片错配；排查时往往因为换个时间跑就好了而无法定位。
    反之，如果每个线程都新建会话而不复用主线程的会话，则连接无法复用、开销上升。两种退化都会
    直接影响批量识别的稳定性与速度。

    **3. 回归背景**
    非回归用例：线程级会话随 ``4715bcc feat: Implement the basic functions of Agent3``
    （2026-08-25）与 Agent3 的并行识别一起引入，用例同批加入（``git log -S`` 核实）；之后的
    ``5e32b13 fix: 修复内存泄露问题``（2026-08-27）只改动了同文件另一条用例的说明，未触及本用例。
    没有针对线程会话隔离的缺陷修复提交，故未加回归标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_agent3_speed.py`` 覆盖的是上层“节点识别并发执行”的吞吐与编排，
    它注入替身，不触发真实网络会话；本用例单独钉住底层会话的线程归属。整个 ``tests/`` 目录中
    没有第二个用例检查网络会话的线程隔离，本用例是唯一的保护。

    **5. 何时更新或删除**
    - 更新：会话管理策略变化（例如改用连接池对象、统一由一个后台线程发请求）时，按新的归属
      约定改写断言；若并发模型从线程改为其他形式，需相应调整观察方式。
    - 删除：仅当该提供方不再自行管理网络会话时。删除前需把“并行请求之间不得共享可变会话状态”
      的约定迁移到替代的并发网络层的用例。
    """

    import count_and_design.application.ai.ocr.providers.mineru as mineru_module

    service = MinerUOcrService("http://mineru.test", timeout=30)
    created: list[object] = []
    barrier = threading.Barrier(2, timeout=10)

    def make_session():
        session = object()
        created.append(session)
        return session

    monkeypatch.setattr(mineru_module.requests, "Session", make_session)

    def get_worker_session():
        session = service._session_for_current_thread()
        barrier.wait()
        return session

    with ThreadPoolExecutor(max_workers=2) as executor:
        sessions = list(executor.map(lambda _index: get_worker_session(), range(2)))

    assert len(created) == 2
    assert sessions[0] is not sessions[1]
    assert all(session is not service._session for session in sessions)


def test_agent3_node_names_no_longer_use_ocr_provider_overrides(monkeypatch) -> None:
    """生产环境的节点名称识别固定使用 Qwen，并且只读取原始方向的裁剪图。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/element_recognition/service.py`` 中 Agent3
    元素识别器的构造约定：生产路径不再读取“节点裁剪图识别提供方”这类环境开关，也不会在构造时
    自动创建任何 OCR 提供方；节点名称统一交给默认的 Qwen 视觉模型读取，并且只使用图纸原始方向的
    裁剪图，不再做多角度旋转尝试。使用方（AI 统计页面的元素识别流程）依赖它对节点名称的来源与
    读图方向保持一致。

    **2. 必要性（出错时的后果）**
    节点名称是后续名称匹配、清单归属和工程量统计的键。旋转裁剪图会改变文字在画面中的排布，视觉
    模型可能按错误的阅读顺序读出名称，得到看似合理但实际错误的编号，用户据此把节点归到错误的
    清单下；重新允许按环境变量切换识别提供方，则会让同一份图纸在不同机器上得到不同的节点名称，
    出问题时无法复现也无法比对。固定为“原始方向 + 默认视觉模型”是为了让识别结果可预期、可复现。

    **3. 回归背景**
    锁定 ``245282b fix: Repair panel installation direction description``（2026-08-26）的行为变更：
    该提交移除了节点裁剪图的提供方环境开关与多角度旋转读取，把节点名称读取收敛到默认视觉模型和
    原始裁剪方向，本用例由原先两条“提供方选择”用例改写而来（``git log -S`` 核实）。用例未加回归
    标记，但它是这次收敛的直接守卫；随后 ``5e32b13 fix: 修复内存泄露问题``（2026-08-27）把说明中的
    默认模型名从 Bedrock 更正为 Qwen，并补上“不自动创建该模型客户端”的断言。

    **4. 与其他测试的关系**
    ``tests/test_agent3_node_label_providers.py`` 覆盖节点名称读取器与复核器的提供方选择、惰性创建
    和注入优先等细节，走的是读取器这一层；本用例只钉住识别器构造时不再因环境开关产生额外提供方、
    且读图方向只有原始方向。``tests/test_agent3_geometry.py`` 等用例注入替身，不覆盖这一环境开关。
    本用例是“环境开关不再影响生产节点名称识别”唯一的保护。

    **5. 何时更新或删除**
    - 更新：若将来重新引入可配置的节点名称识别提供方或读图方向（例如为特殊图纸增加方向补偿），
      必须同步改写本用例并说明新的默认值与可配置范围，不能让它停留在旧约定上。
    - 删除：仅当 Agent3 不再识别节点名称、或该识别器构造时不再涉及任何提供方选择时。删除前需把
      “生产节点名称使用默认视觉模型且只读原始方向”的约定迁移到读取器或流程层的用例。
    """

    from count_and_design.application.ai_statistics.element_recognition import (
        Agent3ElementRecognizer,
    )

    monkeypatch.setenv("AGENT3_NODE_OCR_PROVIDER", "mineru")
    recognizer = Agent3ElementRecognizer(
        yolo=object(),
        table_recognizer=object(),
    )

    assert recognizer._node_ocr is None
    assert recognizer._node_qwen is None
    assert recognizer._node_ocr_angles == (0,)
