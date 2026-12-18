from __future__ import annotations

from count_and_design.application.config import YoloRuntimeConfig

from config_fixtures import config_fixture

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from count_and_design.application.ai import BoundingBox, DetectionResult, BOX_MODEL_FILENAME, BOX_MODEL_TYPE, TRACKER_MODEL_FILENAME, TRACKER_MODEL_TYPE, UltralyticsYoloDetector, OnnxRuntimeYoloDetector, YoloClient, YoloDetectorError, YoloDetectorRouter, YoloModelConfig, bundled_yolo_model_dir, create_yolo_router, default_yolo_configs, detect_yolo, detect_yolo_to_json

pytestmark = pytest.mark.integration


class _TensorLike:
    def __init__(self, value):
        self._value = value

    def cpu(self):
        return self

    def tolist(self):
        return self._value


class _FakeYOLO:
    calls: list[tuple[str, dict]] = []
    loaded_paths: list[str] = []
    loaded_options: list[dict] = []

    def __init__(self, model_path: str, **kwargs) -> None:
        self.model_path = model_path
        self.__class__.loaded_paths.append(model_path)
        self.__class__.loaded_options.append(kwargs)

    def predict(self, **kwargs):
        self.__class__.calls.append((self.model_path, kwargs))
        return [
            SimpleNamespace(
                names={0: "INV", 1: "Node"},
                boxes=SimpleNamespace(
                    xyxy=_TensorLike([[1, 2, 30, 40], [5, 6, 7, 8]]),
                    conf=_TensorLike([0.92, 0.12]),
                    cls=_TensorLike([0, 1]),
                ),
            )
        ]


@pytest.fixture(autouse=True)
def fake_ultralytics(monkeypatch):
    _FakeYOLO.calls = []
    _FakeYOLO.loaded_paths = []
    _FakeYOLO.loaded_options = []
    module = ModuleType("ultralytics")
    module.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)


@pytest.fixture
def fake_direct_onnx(monkeypatch):
    """Exercise direct routing/export without opening placeholder ONNX bytes."""
    import count_and_design.application.ai.yolo.router as router_module

    created = []

    class _Detector:
        def __init__(self, path, **kwargs) -> None:
            self.path = Path(path)
            self.kwargs = kwargs
            self.calls = []
            created.append(self)

        def configure_parallelism(self, workers, intra_op_threads) -> None:
            self.parallelism = (workers, intra_op_threads)

        def detect(self, image, **kwargs):
            self.calls.append((image, kwargs))
            return [
                DetectionResult(
                    label=self.kwargs.get("labels", {}).get(0, "INV"),
                    confidence=0.92,
                    class_id=0,
                    box=BoundingBox(1.0, 2.0, 30.0, 40.0),
                    source=self.kwargs.get("source", "onnxruntime"),
                )
            ]

    monkeypatch.setattr(router_module, "OnnxRuntimeYoloDetector", _Detector)
    return created


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    """A placeholder PT model consumed only by the fake Ultralytics runtime."""
    path = tmp_path / "model.pt"
    path.write_bytes(b"model")
    return path


@pytest.fixture
def page_image(tmp_path: Path) -> Path:
    """A written ``page.png`` placeholder used as detector input."""

    path = tmp_path / "page.png"
    path.write_bytes(b"image")
    return path


@pytest.mark.integration
def test_ultralytics_detector_normalizes_detections(
    model_file: Path,
    page_image: Path,
    monkeypatch,
    tmp_path: Path,
) -> None:
    """本地 Ultralytics 适配器必须把后端原始输出归一化为应用统一的检测结果。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/runtime.py`` 中 Ultralytics
    检测适配器的对外行为：跑一次本地检测后，把后端返回的张量转换成应用统一的
    检测结果（业务标签、类别号、置信度、原图像素坐标框），并把调用方给出的
    置信度、默认重叠阈值和设备原样透传给后端。Agent3 的元件识别服务通过
    ``YoloClient`` 依赖这条链路，``src/count_and_design/__main__.py`` 的打包
    自检也靠它确认两个内置模型可用。

    **2. 必要性（出错时的后果）**
    这类错误不会显式报错，只会让结果"看着正常但内容是错的"：标签或类别号映射
    错会让用户在统计与图例里看到错误元件名；坐标换算错会让框画偏、让表格或
    节点裁切到错误区域；阈值或设备参数没透传，则会把低分误检算进结果，或让
    推理行为偏离调用方要求。

    **3. 回归背景**
    非回归用例。该适配器与用例随 ``4715bcc feat: Implement the basic functions
    of Agent3``（2026-08-25）引入；此后 ``31f6d9a`` 与 ``ee0e30d`` 两次修复
    调整的是默认重叠阈值和抑制逻辑，未改动本条归一化约定，用例也没有
    ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件的 ``test_ultralytics_detector_applies_class_aware_nms`` 走同一检测
    入口但聚焦重叠框按类别去重；``test_yolo_router_selects_model_by_type_and_caches_detector``
    覆盖路由器按业务类型装配检测器；``tests/test_e2e_real_drawing.py`` 用真实
    模型覆盖端到端。本用例是"后端原始输出 → 统一检测结果"这一层最直接的保护。

    **5. 何时更新或删除**
    - 更新：后端调用协议或归一化字段变化时同步改观察方式；检测结果若新增面向
      用户的字段（如追踪标识），在本用例补充断言，不要另建重复用例。
    - 删除：仅当该适配器被整体移除、只保留 ONNX 路径时；届时"原始输出必须转成
      统一检测结果"的约定要迁移到新适配器用例上，不能随函数一起丢掉。
    """

    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.delenv("AGENT3_YOLO_MAX_DET", raising=False)
    detector = UltralyticsYoloDetector(model_file, confidence=0.2, device="cpu")

    detections = detector.detect(page_image)

    assert len(detections) == 1
    assert detections[0].label == "INV"
    assert detections[0].class_id == 0
    assert detections[0].confidence == pytest.approx(0.92)
    assert detections[0].box.to_tuple() == (1.0, 2.0, 30.0, 40.0)
    assert _FakeYOLO.calls[0][1]["source"] == str(page_image)
    assert _FakeYOLO.calls[0][1]["conf"] == 0.2
    assert _FakeYOLO.calls[0][1]["iou"] == 0.7
    assert _FakeYOLO.calls[0][1]["max_det"] == 1000
    assert _FakeYOLO.calls[0][1]["device"] == "cpu"


def test_ultralytics_detector_forwards_max_det(tmp_path: Path) -> None:
    model = tmp_path / "model.pt"
    image = tmp_path / "page.png"
    model.write_bytes(b"model")
    image.write_bytes(b"image")
    detector = UltralyticsYoloDetector(model, max_det=42)

    detector.detect(image)

    assert _FakeYOLO.calls[0][1]["max_det"] == 42


def test_ultralytics_detector_applies_class_aware_nms(
    model_file: Path,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """同一类别内重叠的检测框必须只保留最可信的一个，不同类别互不影响。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/runtime.py`` 的检测适配器在
    同一次推理内按类别做重叠去重：多个框指向同一元素时只保留置信度最高的那个，
    类别不同但位置重叠的框各自保留。Agent3 的元件识别与统计直接消费检测框数量，
    路由层与 ``YoloClient`` 都建立在这条结果之上。

    **2. 必要性（出错时的后果）**
    如果去重不分类别，一个元件框与另一个类别的框重叠时会被误删，用户会看到漏掉
    的元件、统计数量偏少；如果完全不去重，同一元素被计入两次，统计数量偏多。
    两种偏差都会让基于识别结果的选型与清单出错，而结果本身不会报错。

    **3. 回归背景**
    非回归用例。按类别去重由 ``4715bcc feat: Implement the basic functions of
    Agent3``（2026-08-25）引入；本用例随 ``31f6d9a fix: 将Box匹配到最近的无Box
    Node``（2026-09-09）补充，该提交同时把这条去重接到了归一化结果之后，但用例
    并未被标注为 ``regression``。

    **4. 与其他测试的关系**
    同文件的 ``test_ultralytics_detector_normalizes_detections`` 覆盖同一检测
    入口但不涉及重叠；``test_onnx_detector_builds_configured_session_pool`` 在
    ONNX 路径验证另一份等价的按类别去重。两者共同保护"重叠框按类别保留最优"的
    约定，只是走不同运行时。

    **5. 何时更新或删除**
    - 更新：去重规则或默认重叠阈值变化时同步调整期望；若去重从"按类别"改为其它
      业务规则（例如全局最优），必须重写本用例的期望并说明新规则。
    - 删除：仅当检测结果不再在应用侧去重、改由模型后端全权负责时；那时应把相同
      的重叠去重约定迁移到后端适配器或端到端用例上。
    """

    class _OverlappingYOLO:
        def __init__(self, _model_path: str, **_kwargs) -> None:
            pass

        def predict(self, **_kwargs):
            return [
                SimpleNamespace(
                    names={0: "Node", 1: "Tracker"},
                    boxes=SimpleNamespace(
                        xyxy=_TensorLike(
                            [
                                [0, 0, 10, 10],
                                [1, 0, 11, 10],
                                [1, 0, 11, 10],
                            ]
                        ),
                        conf=_TensorLike([0.8, 0.9, 0.7]),
                        cls=_TensorLike([0, 0, 1]),
                    ),
                )
            ]

    module = ModuleType("ultralytics")
    module.YOLO = _OverlappingYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)

    detections = UltralyticsYoloDetector(model_file, iou=0.5).detect(
        tmp_path / "page.png"
    )

    assert [(item.label, item.confidence) for item in detections] == [
        ("Node", pytest.approx(0.9)),
        ("Tracker", pytest.approx(0.7)),
    ]


@pytest.mark.integration
def test_detector_rejects_missing_model(tmp_path: Path) -> None:
    """模型文件不存在时必须在推理前给出明确的错误，而不是静默或崩溃。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/runtime.py`` 的检测器在加载
    模型前检查文件是否存在，并以可读信息报出缺失路径。安装包缺资源、用户指定了
    错误的模型目录、或模型被误删时都会走到这条路径；Agent3 元件识别服务与
    ``YoloClient`` 都依赖这个前置校验。

    **2. 必要性（出错时的后果）**
    如果这里不报错，用户会在长时间的处理流程中才遇到后端难以理解的异常；如果
    错误信息不指明缺失文件，用户无法区分"模型没打包"与"路径配错"，只能盲目
    重装或反复改配置。打包发布场景下，这直接决定故障能否被快速定位。

    **3. 回归背景**
    非回归用例。该前置校验随 ``43bc1d6 feat: add configurable AI service
    framework``（2026-07-30）引入，``4715bcc`` 与 ``a6c0ba4`` 只是随功能调整了
    模块结构，没有针对该错误信息的缺陷修复提交。

    **4. 与其他测试的关系**
    同文件的 ``test_yolo_router_defaults_to_bundled_onnx_models`` 保护"默认模型
    确实被打包且路径可解析"这条上游前提；本用例保护其下游的错误反馈。
    ``tests/README-tests.md`` 记录的已知问题与本条无关。除本用例外，没有其它
    用例断言缺失模型的报错文案。

    **5. 何时更新或删除**
    - 更新：错误类型或提示文案变化时同步调整匹配文本；若引入更细的错误分类
      （例如区分文件缺失与格式不支持），应按分类补充用例。
    - 删除：仅当模型可用性校验被整体移出检测器、改由上层统一预检时；那时需把
      "缺失模型必须明确报错"的约定迁移到新的校验点用例。
    """

    detector = UltralyticsYoloDetector(tmp_path / "missing.pt")

    with pytest.raises(YoloDetectorError, match="does not exist"):
        detector.detect(tmp_path / "page.png")


@pytest.mark.integration
def test_yolo_router_selects_model_by_type_and_caches_detector(tmp_path: Path) -> None:
    """路由器必须按业务模型类型选模型、套用各自配置，并复用已加载的检测器。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/router.py`` 中
    ``YoloDetectorRouter`` 的核心对外行为：按业务类型（追踪 / 元件框等）取到对应
    模型，用该类型自己的标签、置信度、重叠阈值与设备装配检测器；连续两次检测只
    加载一次模型；检测结果的来源标识能区分模型类型。Agent3 的元件识别服务通过
    ``YoloClient`` 使用它，从而在一次图纸处理中不重复付出加载成本。

    **2. 必要性（出错时的后果）**
    如果模型选择错误，会把节点追踪模型的结果当成元件框模型的结果，用户看到的框
    和统计完全错位；如果配置串用（例如把追踪模型的阈值用到元件框上），会系统性
    漏检或重复计数；如果每次检测都重新加载模型，图纸页数多时处理时间会成倍增长，
    用户在最需要批量处理的场景下等待过久。

    **3. 回归背景**
    非回归用例。路由器随 ``43bc1d6 feat: add configurable AI service framework``
    （2026-07-30）引入，``a6c0ba4 refactor: framework`` 与 ``ee0e30d fix:
    收紧Tracker检测模型的IoU阈值``（2026-09-09）调整了配置与默认阈值，但没有
    针对"按类型选择 + 缓存"本身的缺陷修复，且用例未标注 ``regression``。

    **4. 与其他测试的关系**
    同文件的 ``test_yolo_router_rejects_unknown_model_type`` 保护未配置类型的
    报错；``test_default_yolo_configs_use_explicit_model_dir`` 与
    ``test_default_configs_can_discover_renamed_onnx_models`` 保护默认配置生成；
    ``test_detect_yolo_direct_call_uses_selected_model`` 保护便捷入口的选型。本
    用例是路由器"选型 + 配置透传 + 缓存"整条行为最直接的保护。

    **5. 何时更新或删除**
    - 更新：新增业务模型类型、改变配置来源或缓存策略时同步扩展；若引入按类型懒
      加载之外的策略（例如预热所有模型），应在本用例补充相应观察点。
    - 删除：仅当路由器被替换为另一套选型机制时；替代用例必须覆盖"选对模型、用对
      配置、不重复加载"三项，缺一不可。
    """

    tracker_model = tmp_path / "tracker.onnx"
    box_model = tmp_path / "box.onnx"
    image = tmp_path / "page.png"
    tracker_model.write_bytes(b"tracker")
    box_model.write_bytes(b"box")
    image.write_bytes(b"image")
    router = YoloDetectorRouter(
        {
            TRACKER_MODEL_TYPE: YoloModelConfig.from_env(
                tracker_model,
                labels={0: "Tracker"},
                confidence=0.33,
                use_onnxruntime=False,
            ),
            BOX_MODEL_TYPE: YoloModelConfig.from_env(
                box_model,
                labels={0: "Box"},
                confidence=0.44,
                device="cpu",
                use_onnxruntime=False,
            ),
        }
    )

    detections = router.detect(BOX_MODEL_TYPE, image)
    router.detect(BOX_MODEL_TYPE, image)

    assert router.model_types == (BOX_MODEL_TYPE, TRACKER_MODEL_TYPE)
    assert detections[0].label == "Box"
    assert detections[0].source == "ultralytics:box"
    assert _FakeYOLO.loaded_paths == [str(box_model)]
    assert _FakeYOLO.loaded_options[0]["task"] == "detect"
    assert _FakeYOLO.calls[0][0] == str(box_model)
    assert _FakeYOLO.calls[0][1]["conf"] == 0.44
    assert _FakeYOLO.calls[0][1]["iou"] == 0.7
    assert _FakeYOLO.calls[0][1]["device"] == "cpu"


@pytest.mark.integration
def test_yolo_client_returns_structured_result_and_reuses_model(
    tmp_path: Path,
) -> None:
    """批量检测必须按顺序返回结构化结果、复用模型并回报进度。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/client.py`` 中批量检测的对外
    约定：对一组图片按顺序逐张检测，每张产出一条结构化结果（含业务模型类型、实际
    模型路径、图片来源描述与检测列表），整批只加载一次模型，并在每张完成后回调
    进度。Agent3 元件识别服务用它处理多页图纸，界面依赖进度回调展示处理进展。

    **2. 必要性（出错时的后果）**
    如果批量检测丢图或顺序错乱，用户会看到页数与结果数不一致、结果对错页面；
    如果结构化结果里缺少模型类型或路径，下游无法把结果归因到具体模型，排查和
    展示都会出错；如果每张图都重新加载模型，多页图纸的处理时间显著拉长；进度
    回调缺失或计数错误则会让界面长时间停在原地，使用户以为程序卡死。

    **3. 回归背景**
    非回归用例。客户端与批量接口随 ``43bc1d6 feat: add configurable AI service
    framework``（2026-07-30）引入，``a6c0ba4 refactor: framework`` 调整了模块
    结构；没有针对批量行为或进度回调的缺陷修复提交，用例未标注 ``regression``。

    **4. 何时更新或删除**
    - 更新：结果结构、进度回调语义或批量顺序语义变化时同步调整；若新增并发批量，
      需要新增或重写用例来锁定新的顺序与进度语义。
    - 删除：仅当批量接口被移除或由上层自行循环单张检测时；届时"模型只加载一次、
      进度可回报"的约定应迁移到新的调用点用例。
    """

    model = tmp_path / "box.onnx"
    first_image = tmp_path / "first.png"
    second_image = tmp_path / "second.png"
    model.write_bytes(b"model")
    first_image.write_bytes(b"first")
    second_image.write_bytes(b"second")
    client = YoloClient(
        YoloDetectorRouter(
            {
                BOX_MODEL_TYPE: YoloModelConfig.from_env(
                    model,
                    confidence=0.2,
                    use_onnxruntime=False,
                )
            }
        )
    )
    progress: list[tuple[int, int]] = []

    results = client.detect_images(
        [first_image, second_image],
        on_progress=lambda completed, total: progress.append(
            (completed, total)
        ),
    )

    assert len(results) == 2
    assert results[0].model_type == BOX_MODEL_TYPE
    assert results[0].model_path == str(model)
    assert results[0].image == str(first_image)
    assert results[0].to_dict()["detections"][0]["label"] == "INV"
    assert _FakeYOLO.loaded_paths == [str(model)]
    assert progress == [(1, 2), (2, 2)]


@pytest.mark.unit
def test_client_describes_each_source_type_through_detect(tmp_path: Path) -> None:
    """通过公开检测入口，各种输入来源都必须得到可读且稳定的来源描述。"""

    model = tmp_path / "box.onnx"
    model.write_bytes(b"model")
    client = YoloClient(
        YoloDetectorRouter(
            {BOX_MODEL_TYPE: YoloModelConfig.from_env(model, use_onnxruntime=False)}
        )
    )

    # The descriptions are asserted through the public facade, not the private
    # ``_image_description`` helper, so a behaviour-preserving refactor keeps
    # passing while a dropped source branch fails.
    assert client.detect(b"raw").image == "<bytes>"
    assert client.detect(Path("img.png")).image == str(Path("img.png"))
    assert client.detect(Image.new("RGB", (10, 20))).image == "<PIL Image 10x20>"
    assert client.detect(object()).image == "<object>"


@pytest.mark.integration
def test_yolo_router_rejects_unknown_model_type(tmp_path: Path) -> None:
    """请求未配置的业务模型类型时，路由器必须明确报错并列出可用类型。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/router.py`` 中路由器对未知
    业务类型的处理：无法匹配配置时抛出可读错误，并告知当前有哪些类型可用。上层
    服务在配置缺失或类型拼写错误时会走到这里。

    **2. 必要性（出错时的后果）**
    若这里静默返回空结果或退回到默认模型，用户会得到"图上没有元素"的假象，从而
    误判模型或图纸问题；错误信息若不含可用类型，排查配置错误的成本会明显上升。

    **3. 回归背景**
    非回归用例。该报错随 ``43bc1d6 feat: add configurable AI service framework``
    （2026-07-30）引入，后续重构只调整了模块位置，没有针对该报错行为的缺陷修复
    提交。

    **4. 与其他测试的关系**
    同文件的 ``test_yolo_router_selects_model_by_type_and_caches_detector`` 覆盖
    已配置类型能正常选型并缓存；本用例覆盖其反面。``tests/README-tests.md`` 中的
    已知问题与本条无关。除本用例外没有其它用例锁定未知类型的报错文案。

    **5. 何时更新或删除**
    - 更新：错误类型、可用类型列表的呈现方式变化时同步调整匹配文本。
    - 删除：仅当路由器被替换或改为不抛错的设计时；替换用例必须继续保护"未知类型
      不能被静默当成有效类型"这条约定。
    """

    model = tmp_path / "tracker.onnx"
    model.write_bytes(b"tracker")
    router = YoloDetectorRouter({TRACKER_MODEL_TYPE: YoloModelConfig.from_env(model)})

    with pytest.raises(YoloDetectorError, match="Unknown YOLO model type: box"):
        router.detect(BOX_MODEL_TYPE, tmp_path / "page.png")


@pytest.mark.unit
def test_default_yolo_configs_use_explicit_model_dir(tmp_path: Path) -> None:
    """默认配置必须在指定模型目录下解析两个内置模型，并保留各自的默认阈值。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/router.py`` 中默认配置生成与
    路由创建的约定：在显式给定的目录下分别解析节点追踪与元件框两个模型文件，套用
    调用方给出的置信度与设备，且两个模型各自沿用各自的默认重叠阈值；路由器给出的
    模型路径与配置一致。Agent3 与打包自检都通过显式目录指定部署位置。

    **2. 必要性（出错时的后果）**
    若两个模型解析到同一文件或路径错位，会用错模型出结果，用户看到的框与统计整体
    失真；若两个模型共用一个重叠阈值，追踪场景会把相邻实例当成重复而漏检，元件框
    场景又会留下重复框。这类错误只在结果里体现，不会自己报错。

    **3. 回归背景**
    非回归用例。默认配置生成随 ``43bc1d6 feat: add configurable AI service
    framework``（2026-07-30）引入；``ee0e30d fix: 收紧Tracker检测模型的IoU阈值``
    （2026-09-09）为追踪模型引入更低的默认阈值并在本用例补充了断言，但用例本身
    未被标注 ``regression``。

    **4. 何时更新或删除**
    - 更新：内置模型文件名、默认阈值或配置字段变化时同步调整；若新增第三个业务
      模型，应在本用例补充其路径与默认值。
    - 删除：仅当默认配置生成被移除或改由外部配置完全接管时；届时"两个模型路径与
      阈值必须正确对应"的约定需迁移到新的配置来源用例。
    """

    configs = default_yolo_configs(
        tmp_path,
        confidence=0.5,
        device="cpu",
    )
    router = create_yolo_router(tmp_path, confidence=0.5, device="cpu")

    assert configs[TRACKER_MODEL_TYPE].path == tmp_path / TRACKER_MODEL_FILENAME
    assert configs[BOX_MODEL_TYPE].path == tmp_path / BOX_MODEL_FILENAME
    assert configs[BOX_MODEL_TYPE].confidence == 0.5
    assert configs[TRACKER_MODEL_TYPE].iou == YoloRuntimeConfig.from_env().yolo_tracker_nms_iou
    assert configs[BOX_MODEL_TYPE].iou == 0.7
    assert configs[BOX_MODEL_TYPE].device == "cpu"
    assert router.model_path_for(TRACKER_MODEL_TYPE) == tmp_path / TRACKER_MODEL_FILENAME
    assert router.model_path_for(BOX_MODEL_TYPE) == tmp_path / BOX_MODEL_FILENAME


@pytest.mark.integration
def test_yolo_router_defaults_to_bundled_onnx_models() -> None:
    """不指定目录时，默认配置必须解析到随包发布的 ONNX 模型。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/runtime.py`` 中内置模型目录
    与 ``router.py`` 默认配置的配合：默认解析出的节点追踪与元件框模型都来自打包
    资源目录，且文件真实存在，路由器给出的路径与之一致。用户开箱即用（不配置模型
    路径）时走的就是这条路径，``src/count_and_design/__main__.py`` 的打包自检与
    ``tests/test_e2e_real_drawing.py`` 也依赖它。

    **2. 必要性（出错时的后果）**
    如果内置模型缺失或路径指向错误位置，用户在不做任何配置的情况下无法识别图纸，
    功能表现为"完全没有结果"；在打包发布中，这类问题只会在用户机器上出现，且难以
    与模型精度问题区分。若路径存在但解析到误放的模型，用户会得到错误的识别结果。

    **3. 回归背景**
    非回归用例。内置模型目录随 ``43bc1d6 feat: add configurable AI service
    framework``（2026-07-30）引入，后续 ``8965d5a`` 更换了块表模型、
    ``31f6d9a``/``ee0e30d`` 调整了阈值，但没有针对"默认即内置模型"的缺陷修复
    提交，用例未标注 ``regression``。

    **4. 与其他测试的关系**
    同文件的 ``test_block_schedule_uses_bundled_yolov26s_model`` 保护另一个内置
    模型及其打包清单；``test_default_configs_can_discover_renamed_onnx_models``
    保护文件名变化时的发现策略；``tests/test_e2e_real_drawing.py`` 用真实模型端到
    端验证。本用例是"默认路径指向真实内置模型"的直接保护。

    **5. 何时更新或删除**
    - 更新：内置模型文件名或资源目录结构变化时同步调整；新增内置模型时应在本用例
      补上其存在性与路径断言。
    - 删除：仅当默认配置改为必须由用户显式提供模型时；届时需另有用例保护安装包内
      的模型资源清单。
    """

    model_dir = bundled_yolo_model_dir()
    configs = default_yolo_configs()
    router = create_yolo_router()

    assert (model_dir / TRACKER_MODEL_FILENAME).exists()
    assert (model_dir / BOX_MODEL_FILENAME).exists()
    assert configs[TRACKER_MODEL_TYPE].path == model_dir / TRACKER_MODEL_FILENAME
    assert configs[BOX_MODEL_TYPE].path == model_dir / BOX_MODEL_FILENAME
    assert router.model_path_for(TRACKER_MODEL_TYPE) == model_dir / TRACKER_MODEL_FILENAME
    assert router.model_path_for(BOX_MODEL_TYPE) == model_dir / BOX_MODEL_FILENAME


@pytest.mark.integration
def test_block_schedule_uses_bundled_yolov26s_model(monkeypatch) -> None:
    """块表识别必须使用当前内置的块表调度模型，且打包清单要一直携带它。

    **1. 目的 / 保护的约定**
    保护三处协同：``src/count_and_design/application/ai/yolo/runtime.py`` 中块表
    调度模型的定义、``src/count_and_design/application/ai_statistics/element_recognition/block_diagram_table/recognizer.py``
    中块表识别器实际解析并加载的模型文件，以及 ``count_and_design.spec`` 中
    PyInstaller 的资源清单。业务上，块表识别在需要时才创建该模型，用户不需要配置
    任何路径。

    **2. 必要性（出错时的后果）**
    只要三者中任一处不同步，就会出现两种具体故障：源码运行时识别器加载不到模型而
    报错，或打包后的程序里缺少该模型，用户安装正式版后块表识别直接不可用——而开发
    机上一切正常，问题只暴露在交付版中。

    **3. 回归背景**
    非回归用例，但与 ``8965d5a feat: update YOLO model to v26s and implement
    bounding box expansion``（2026-09-20）同批引入：该提交把块表模型从旧版本换成
    新版本并同步更新了打包清单，本用例用于防止再次出现"文件换了但引用或清单没换"
    的漏改。代码中未见针对该协同的独立缺陷修复记录，故不标注 ``regression``。

    **4. 与其他测试的关系**
    同文件的 ``test_yolo_router_defaults_to_bundled_onnx_models`` 保护另外两个内置
    模型的存在性与路径；``tests/test_block_diagram_table.py`` 覆盖块表识别的框选与
    回退策略，但都用替身检测器，不校验真实模型文件。本用例是"块表模型文件 +
    识别器引用 + 打包清单"三者一致性的唯一保护。

    **5. 何时更新或删除**
    - 更新：再次更换块表模型文件、调整识别器的解析位置或修改打包清单时必须同步
      更新；模型文件名变化时断言也应跟着变。
    - 删除：仅当块表识别改为完全由外部注入模型、不再依赖随包资源时；删除前需确认
      打包清单中相应的资源条目也一并清理，并有新的用例保护注入路径。
    """

    from count_and_design.application.ai.yolo.runtime import (
        BLOCK_SCHEDULE_MODEL_FILENAME,
    )
    from count_and_design.application.ai_statistics.element_recognition.block_diagram_table import (
        recognizer as block_recognizer_module,
    )
    from count_and_design.application.config import BlockDiagramTableConfig

    model_path = bundled_yolo_model_dir() / BLOCK_SCHEDULE_MODEL_FILENAME

    assert BLOCK_SCHEDULE_MODEL_FILENAME == "block_schedule_yolov26n_11_20.onnx"
    assert model_path.exists()

    # The block-schedule recognizer must resolve the same packaged file...
    resolved: list[Path] = []

    class _RecordingDetector:
        def __init__(self, path, **_kwargs) -> None:
            resolved.append(Path(path))

        def configure_parallelism(self, workers, intra_op_threads) -> None:
            self.parallelism = (workers, intra_op_threads)

    monkeypatch.setattr(
        block_recognizer_module,
        "OnnxRuntimeYoloDetector",
        _RecordingDetector,
    )
    recognizer = block_recognizer_module.BlockDiagramTableRecognizer(
        config=config_fixture(BlockDiagramTableConfig),
        mineru=object(),
    )
    recognizer._schedule_detector()
    assert resolved == [model_path]

    # ...and the PyInstaller resource manifest must bundle runtime.py model names.
    spec = (
        Path(__file__).resolve().parents[1] / "count_and_design.spec"
    ).read_text(encoding="utf-8")
    assert "count_and_design.application.ai.yolo.runtime" in spec
    models_dir = (
        Path(__file__).resolve().parents[1]
        / "src/count_and_design/resources/models"
    )
    assert (models_dir / BLOCK_SCHEDULE_MODEL_FILENAME).is_file()


@pytest.mark.unit
def test_default_configs_can_discover_renamed_onnx_models(tmp_path: Path) -> None:
    """文件名与约定不一致时，默认配置仍应能发现目录中的同类模型。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/runtime.py`` 的模型路径解析
    策略：在指定目录下，若约定的文件名不存在，则按业务类型关键字在目录中查找候选
    模型，并在候选唯一或命名规则匹配时采用它。业务方手工替换或重命名模型文件后
    仍可正常使用。

    **2. 必要性（出错时的后果）**
    如果解析只认死文件名，用户换了模型版本（例如把导出文件改成含版本号的名字）后
    会直接报"模型不存在"，被迫改回文件名或改代码；反之若在多个候选间随意挑选，
    用户可能在不知情的情况下用错模型，得到错误的识别结果。

    **3. 回归背景**
    非回归用例。该发现策略随 ``43bc1d6 feat: add configurable AI service framework``
    （2026-07-30）引入，之后没有针对重命名发现的缺陷修复提交，用例未标注
    ``regression``。

    **4. 与其他测试的关系**
    同文件的 ``test_default_yolo_configs_use_explicit_model_dir`` 覆盖约定文件名
    存在时的正常解析；``test_yolo_router_defaults_to_bundled_onnx_models`` 覆盖
    默认目录。本用例是"文件名变更后的发现策略"这一分支的唯一保护；
    ``tests/test_agent2_overall_site.py`` 中用替身替换了整体站点的同类解析函数，
    并不覆盖本实现。

    **5. 何时更新或删除**
    - 更新：命名匹配规则变化（例如支持新的前缀、改变多候选时的选择策略）时同步
      调整；若将来对多候选直接报错，应补充对应用例。
    - 删除：仅当模型路径不再支持自动发现、要求调用方提供精确路径时；届时需确认
      部署文档与调用方都已同步。
    """

    tracker_model = tmp_path / "renamed_tracker_model.onnx"
    box_model = tmp_path / "renamed_box_model.onnx"
    tracker_model.write_bytes(b"tracker")
    box_model.write_bytes(b"box")

    configs = default_yolo_configs(tmp_path)

    assert configs[TRACKER_MODEL_TYPE].path == tracker_model
    assert configs[BOX_MODEL_TYPE].path == box_model


@pytest.mark.integration
def test_detect_yolo_direct_call_uses_selected_model(
    tmp_path: Path,
    page_image: Path,
    fake_direct_onnx,
) -> None:
    """按业务类型 + 模型目录的单次检测便捷入口必须选到对应模型并透传参数。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/router.py`` 中 ``detect_yolo``
    的对外约定：调用方只需给出业务模型类型与模型所在目录，就能做一次检测，置信度
    与设备被正确套用，且加载的是该类型对应的模型文件。诊断脚本与外部调用点依赖
    这个不需要自建路由器的入口。

    **2. 必要性（出错时的后果）**
    如果选型或目录解析出错，用户会拿到另一个模型的结果或直接报模型缺失，导致对
    某个模型的评估结论无效；参数未透传则会让"用指定阈值或设备跑一次"的排查失去
    意义。

    **3. 回归背景**
    非回归用例。该便捷入口随 ``43bc1d6 feat: add configurable AI service
    framework``（2026-07-30）引入，``a6c0ba4 refactor: framework`` 调整了模块
    结构；没有针对其选型或参数透传的缺陷修复提交，用例未标注 ``regression``。

    **4. 何时更新或删除**
    - 更新：入口签名、默认参数或目录解析策略变化时同步调整。
    - 删除：仅当该便捷入口被移除、调用方统一改用路由器或客户端时；删除前应确认
      仍有用例保护"指定目录下按类型选模型"的约定。
    """

    tracker_model = tmp_path / TRACKER_MODEL_FILENAME
    box_model = tmp_path / BOX_MODEL_FILENAME
    tracker_model.write_bytes(b"tracker")
    box_model.write_bytes(b"box")

    detections = detect_yolo(
        BOX_MODEL_TYPE,
        page_image,
        model_dir=tmp_path,
        confidence=0.44,
        device="cpu",
    )

    assert len(detections) == 1
    assert detections[0].label == "INV"
    assert _FakeYOLO.loaded_paths == []
    assert len(fake_direct_onnx) == 1
    detector = fake_direct_onnx[0]
    assert detector.path == box_model
    assert detector.kwargs["confidence"] == 0.44
    assert detector.kwargs["device"] == "cpu"
    assert detector.kwargs["source"] == "onnxruntime:box"
    assert detector.calls[0][0] == page_image


@pytest.mark.integration
def test_detect_yolo_to_json_writes_detection_payload(
    tmp_path: Path,
    page_image: Path,
    fake_direct_onnx,
) -> None:
    """单次检测的落盘入口必须写出结构稳定、可被下游复用的 JSON 结果。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/router.py`` 中
    ``detect_yolo_to_json`` 的对外约定：跑一次检测后把模型类型、模型路径、图片
    来源、置信度、设备与检测框列表写入指定文件，返回值与文件内容一致，缺少的父
    目录会被自动创建。导出格式是下游脚本、问题排查与人工核对依赖的接口，因此字段
    名与框结构属于对用户可见的约定。

    **2. 必要性（出错时的后果）**
    如果字段缺失或结构与返回值不一致，下游脚本解析会失败或读到过期内容；若坐标
    结构改变（例如从左上 / 右下改为中心点），已有的核对工具会把框画错；若不自动
    创建父目录，用户指定的输出目录不存在时会直接丢失这次结果。

    **3. 回归背景**
    非回归用例。该落盘入口随 ``43bc1d6 feat: add configurable AI service
    framework``（2026-07-30）引入；``ee0e30d fix: 收紧Tracker检测模型的IoU阈值``
    （2026-09-09）补充了对追踪模型默认阈值的断言，但未改变导出结构，用例也未标注
    ``regression``。

    **4. 与其他测试的关系**
    同文件的 ``test_detect_yolo_direct_call_uses_selected_model`` 覆盖同一路由的
    返回结构但不落盘；``tests/test_agent3_debug_export.py`` 覆盖 Agent3 的调试
    导出，属于另一套面向界面的结构。本用例是"检测结果 JSON 落盘格式"的唯一直接
    保护。

    **5. 何时更新或删除**
    - 更新：导出字段增删或坐标结构变化时必须同步更新，并核对依赖该文件的下游工具；
      这类变化属于对外格式变更，应同时在变更说明中体现。
    - 删除：仅当该入口被移除、导出统一走新的结果对象时；删除前应把导出格式约定
      迁移到新入口的用例，避免格式无测试保护。
    """

    tracker_model = tmp_path / TRACKER_MODEL_FILENAME
    box_model = tmp_path / BOX_MODEL_FILENAME
    output = tmp_path / "detections.json"
    tracker_model.write_bytes(b"tracker")
    box_model.write_bytes(b"box")

    payload = detect_yolo_to_json(
        TRACKER_MODEL_TYPE,
        page_image,
        output,
        model_dir=tmp_path,
        confidence=0.2,
        device="cpu",
    )
    written = json.loads(output.read_text(encoding="utf-8"))

    assert payload == written
    assert written["model_type"] == TRACKER_MODEL_TYPE
    assert written["model_path"] == str(tracker_model)
    assert written["image"] == str(page_image)
    assert written["confidence"] == 0.2
    assert written["device"] == "cpu"
    assert _FakeYOLO.loaded_paths == []
    assert len(fake_direct_onnx) == 1
    detector = fake_direct_onnx[0]
    assert detector.path == tracker_model
    assert detector.kwargs["device"] == "cpu"
    assert detector.kwargs["iou"] == YoloRuntimeConfig.from_env().yolo_tracker_nms_iou
    assert written["detections"][0]["label"] == "INV"
    assert written["detections"][0]["box"] == {
        "x1": 1.0,
        "y1": 2.0,
        "x2": 30.0,
        "y2": 40.0,
    }


@pytest.mark.unit
def test_yolo_parallelism_uses_cpu_budget(monkeypatch) -> None:
    """并行度配置必须按 CPU 预算给出有界的工作单元与线程数，并可被环境变量覆盖。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/router.py`` 中并行度配置的
    约定：页面数、机器逻辑 CPU 数与可选的环境变量共同决定工作单元数和每个工作
    单元的线程数，结果始终有界。Agent3 的元件识别服务在开始处理多页图纸前调用它，
    为 ONNX 推理池定容。

    **2. 必要性（出错时的后果）**
    如果工作单元数不设上限，页数多时会在用户机器上起过多推理会话，内存与线程被
    占满，程序变慢甚至崩溃；如果每个工作单元的线程数没有按预算分配，超线程机器上
    会出现线程争抢，多页处理反而比单页更慢。环境变量被忽略则让现场运维无法按机器
    能力调优。

    **3. 回归背景**
    非回归用例。并行度接口随 ``4715bcc feat: Implement the basic functions of
    Agent3``（2026-08-25）引入；没有针对其预算计算或环境变量覆盖的缺陷修复提交，
    用例未标注 ``regression``。

    **4. 与其他测试的关系**
    同文件的 ``test_onnx_detector_builds_configured_session_pool`` 验证配置结果
    如何被落实为会话池；``tests/test_ai_statistics_agent3_speed.py`` 从上层以替身
    检测器验证并行调用与耗时行为。本用例是"预算计算与环境变量覆盖"这一层最直接
    的保护。

    **5. 何时更新或删除**
    - 更新：预算公式、环境变量名或其生效优先级变化时同步调整；重命名环境变量属于
      对运维可见的变更，应在配置文档同步。
    - 删除：仅当并行度不再由该处统一计算时；届时需把"有界且可调"的约定迁移到新的
      配置入口用例。
    """

    import count_and_design.application.ai.yolo.router as router_module

    monkeypatch.delenv("AGENT3_YOLO_WORKERS", raising=False)
    monkeypatch.setattr(router_module.os, "cpu_count", lambda: 20)
    router = YoloDetectorRouter(
        {BOX_MODEL_TYPE: YoloModelConfig.from_env(Path("box.onnx"))}
    )

    assert router.configure_parallelism(19) == (5, 4)

    monkeypatch.setenv("AGENT3_YOLO_WORKERS", "99")
    assert router.configure_parallelism(19) == (19, 1)


@pytest.mark.integration
def test_onnx_detector_builds_configured_session_pool(tmp_path: Path, monkeypatch) -> None:
    """ONNX 检测器必须按配置建立有界的会话池，并正确解析模型输出与坐标。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/runtime.py`` 中 ONNX 检测器
    的核心对外行为：按配置的工作单元数创建同等数量的 CPU 推理会话，为每个会话设置
    线程预算与顺序执行模式；推理时把模型输出的中心点框转换回原图像素坐标、按阈值
    过滤并按类别去重，最终给出带标签与置信度的检测结果。Agent3 与整体站点识别在
    CPU 上运行时走这条路径。

    **2. 必要性（出错时的后果）**
    会话池大小不对会直接影响现场性能与稳定性：过小无法并行，过大占满内存；线程
    配置错误则让多页处理互相争抢。坐标与输出解析错误更加隐蔽：框会整体偏移或缩放
    错误，用户看到标注框与图纸元素不重合，据此核对会得出错误结论。

    **3. 回归背景**
    非回归用例。ONNX 检测器与用例随 ``4715bcc feat: Implement the basic functions
    of Agent3``（2026-08-25）引入；后续 ``31f6d9a``/``ee0e30d`` 调整了默认阈值，
    ``cfcb617`` 重构了预处理，但没有针对会话池创建的缺陷修复提交，用例未标注
    ``regression``。

    **4. 与其他测试的关系**
    同文件的 ``test_onnx_detector_maps_boxes_from_large_drawings`` 专门覆盖大图
    坐标映射；``test_yolo_parallelism_uses_cpu_budget`` 覆盖并行预算的上游计算；
    ``test_ultralytics_detector_normalizes_detections`` 覆盖另一运行时的归一化。
    本用例是"会话池配置 + 基本输出解析"的组合保护。

    **5. 何时更新或删除**
    - 更新：会话配置项、输出张量结构或坐标转换规则变化时同步调整；若引入 GPU 执行
      提供器，应新增对应用例而不是改写本用例。
    - 删除：仅当 ONNX 检测器被替换或会话池被上游统一管理时；届时需保留对"输出解析
      与坐标映射正确"的保护。
    """

    model = tmp_path / "model.onnx"
    model.write_bytes(b"fake-model")
    created = []

    class _Options:
        intra_op_num_threads = 0
        inter_op_num_threads = 0
        execution_mode = None

    class _Session:
        def __init__(self, _path, *, sess_options, providers):
            self.options = sess_options
            self.providers = providers
            created.append(self)

        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=[1, 3, 32, 32])]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={"names": "{0: 'Box'}"})

        def run(self, _outputs, _inputs):
            import numpy as np

            return [
                np.array(
                    [[[16.0], [16.0], [8.0], [8.0], [0.9]]],
                    dtype=np.float32,
                )
            ]

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = _Options
    fake_ort.InferenceSession = _Session
    fake_ort.ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL="sequential")
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    detector = OnnxRuntimeYoloDetector(model, device="cpu")
    detector.configure_parallelism(3, 4)
    detector.warmup()

    assert len(created) == 3
    assert all(item.options.intra_op_num_threads == 4 for item in created)
    assert all(item.options.inter_op_num_threads == 1 for item in created)
    assert all(item.providers == ["CPUExecutionProvider"] for item in created)

    detections = detector.detect(Image.new("RGB", (16, 8), "white"))
    assert len(detections) == 1
    assert detections[0].label == "Box"
    assert detections[0].confidence == pytest.approx(0.9)
    assert detections[0].box.to_tuple() == pytest.approx((6.0, 2.0, 10.0, 6.0))


@pytest.mark.integration
def test_onnx_detector_maps_boxes_from_large_drawings(tmp_path: Path, monkeypatch) -> None:
    """6000px 级的大页面在廉价降采样之后，仍必须返回原始页面坐标。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai/yolo/runtime.py`` 中 ONNX 检测器
    对大尺寸图纸的坐标还原约定：检测在缩小后的固定输入上完成，但结果必须按缩放
    比例与留白偏移换算回原始页面的像素坐标，并裁剪到页面范围内。Agent2/Agent3
    处理的图纸常达数千像素，识别结果直接用于在原始页面上框选与裁切。

    **2. 必要性（出错时的后果）**
    坐标没有正确还原时，框会聚集在页面一角或尺寸缩小若干倍，用户看到的标注与真实
    元件位置不符；下游据此裁切出的区域是错的，表格识别与节点匹配会拿到无关图像，
    最终产出错误的清单。由于检测本身"成功"了，问题只会以错误的识别结果呈现。

    **3. 回归背景**
    非回归用例，但与本用例同批引入的 ``cfcb617 refactor: update YOLO fallback
    confidence and enhance overall site recognition workflow``（2026-09-11）重构了
    大图预处理的降采样与映射逻辑，本用例用于锁定重构后的坐标语义不变。没有单独的
    缺陷修复提交，故不加 ``regression`` 标记。

    **4. 与其他测试的关系**
    同文件的 ``test_onnx_detector_builds_configured_session_pool`` 在常规尺寸下
    验证坐标换算；``tests/test_agent2_overall_site.py`` 中另有"大页面先缩小再送
    检测"的上层用例，但使用替身检测器。本用例是真实实现中"大图坐标还原"的唯一
    保护。

    **5. 何时更新或删除**
    - 更新：预处理策略（缩放方式、留白或输入尺寸）变化时同步调整期望；若新增多种
      输入尺寸，应补充覆盖不同比例的用例。
    - 删除：仅当检测不再需要缩放、或坐标换算被移到独立且已受保护的模块时；删除前
      必须确认大页面的坐标语义在别处仍有覆盖。
    """

    model = tmp_path / "model.onnx"
    model.write_bytes(b"fake-model")

    class _Options:
        intra_op_num_threads = 0
        inter_op_num_threads = 0
        execution_mode = None

    class _Session:
        def __init__(self, _path, *, sess_options, providers):
            del _path, sess_options, providers

        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=[1, 3, 32, 32])]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={"names": "{0: 'Box'}"})

        def run(self, _outputs, _inputs):
            import numpy as np

            return [
                np.array(
                    [[[16.0], [16.0], [8.0], [8.0], [0.9]]],
                    dtype=np.float32,
                )
            ]

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = _Options
    fake_ort.InferenceSession = _Session
    fake_ort.ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL="sequential")
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    detector = OnnxRuntimeYoloDetector(model, device="cpu")
    detections = detector.detect(Image.new("RGB", (3200, 1600), "white"))

    assert len(detections) == 1
    assert detections[0].box.to_tuple() == pytest.approx(
        (1200.0, 400.0, 2000.0, 1200.0)
    )


def test_one_to_many_rows_are_decoded_with_script_nms():
    """The CAB export keeps four regression rows and class scores; NMS is ours."""

    import numpy as np

    detector = OnnxRuntimeYoloDetector(
        Path("unused.onnx"), device="cpu", confidence=0.25, iou=0.45, max_det=1000,
    )
    detector._model_labels = {0: "CAB"}
    rows = np.array([
        [10.0, 10.0, 8.0, 8.0, 0.90],
        [12.0, 10.0, 8.0, 8.0, 0.80],
        [40.0, 40.0, 8.0, 8.0, 0.30],
        [200.0, 200.0, 8.0, 8.0, 0.10],
    ], dtype=np.float32)
    raw = rows.T[None]
    results = detector._postprocess(
        raw, source_size=(64, 64), scale=1.0, padding=(0, 0), threshold=0.25,
    )
    assert [round(item.confidence, 2) for item in results] == [0.9, 0.3]
    assert results[0].box.to_tuple() == pytest.approx((6.0, 6.0, 14.0, 14.0))
    detector._max_det = 1
    capped = detector._postprocess(
        raw, source_size=(64, 64), scale=1.0, padding=(0, 0), threshold=0.25,
    )
    assert len(capped) == 1


def test_cluster_2176_canvas_and_dense_head_preserve_original_page_coordinates(tmp_path):
    import numpy as np
    from count_and_design.application.ai.yolo.runtime import CLUSTER_MODEL_FILENAME

    detector = OnnxRuntimeYoloDetector(tmp_path / CLUSTER_MODEL_FILENAME, device="cpu", labels={0: "Cluster"})
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="images", shape=[1, 3, 2176, 2176])],
        get_modelmeta=lambda: SimpleNamespace(custom_metadata_map={"names": "{0: 'item'}", "imgsz": "[1088, 1088]"}),
    )
    detector._read_session_metadata(session)
    assert detector._input_size == (2176, 2176)  # Static graph wins over stale metadata.
    with Image.new("RGB", (4352, 2176), (255, 64, 32)) as image:
        tensor, size, scale, padding = detector._preprocess(image)
    assert tensor.shape == (1, 3, 2176, 2176) and tensor.dtype == np.float32
    assert tensor.flags.c_contiguous and scale == .5 and padding == (0, 544)
    np.testing.assert_allclose(tensor[0, :, 0, 0], np.array([114, 114, 114]) / 255)
    np.testing.assert_allclose(tensor[0, :, 1088, 1088], np.array([255, 64, 32]) / 255)
    raw = np.zeros((1, 5, 97104), dtype=np.float32)
    raw[0, :, 0] = [1088, 1088, 1088, 544, .9]
    detections = detector._postprocess(raw, source_size=size, scale=scale, padding=padding, threshold=.25)
    assert len(detections) == 1 and detections[0].label == "Cluster"
    assert detections[0].box.to_tuple() == pytest.approx((1088, 544, 3264, 1632))


def test_dynamic_batch_model_uses_training_canvas_and_batch_decode(
    tmp_path: Path, monkeypatch
) -> None:
    """A dynamic export keeps the trained 32 px canvas and decodes each image."""

    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import numpy as np

    model = tmp_path / "model.onnx"
    model.write_bytes(b"fake-model")

    class _Options:
        intra_op_num_threads = 0
        inter_op_num_threads = 0
        execution_mode = None

    class _Session:
        def __init__(self, _path, *, sess_options, providers):
            del _path, sess_options, providers

        def get_inputs(self):
            return [SimpleNamespace(
                name="images", shape=["batch", 3, "height", "width"],
            )]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={
                "names": "{0: 'CAB'}", "imgsz": "[32, 32]",
            })

        def run(self, _outputs, feed):
            tensor = feed["images"]
            assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
            np.testing.assert_array_equal(tensor[:, :, 16, 16], np.array(
                [[255, 123, 17], [42, 132, 233]], dtype=np.float32,
            ) / 255.0)
            np.testing.assert_array_equal(tensor[:, :, 0, 0], np.full((2, 3), 114, dtype=np.float32) / 255.0)
            batch = tensor.shape[0]
            raw = np.zeros((batch, 5, 1), dtype=np.float32)
            raw[:, 0, 0] = 16.0
            raw[:, 1, 0] = 16.0
            raw[:, 2, 0] = 8.0
            raw[:, 3, 0] = 8.0
            raw[:, 4, 0] = 0.9
            return [raw]

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = _Options
    fake_ort.InferenceSession = _Session
    fake_ort.ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL="sequential")
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    detector = OnnxRuntimeYoloDetector(model, device="cpu", confidence=0.25)
    detector.warmup()
    assert detector._input_size == (32, 32)
    assert detector.supports_batching is True

    images = [Image.new("RGB", (16, 8), color) for color in ((255, 123, 17), (42, 132, 233))]
    try:
        serial_results = detector.detect_batch(images)
        preprocess = detector._preprocess
        ready = Barrier(2)

        def concurrent_preprocess(image, *, output):
            ready.wait(5)
            return preprocess(image, output=output)

        monkeypatch.setattr(detector, "_preprocess", concurrent_preprocess)
        with ThreadPoolExecutor(2) as pool:
            results = detector.detect_batch(images, preprocess_executor=pool)
        assert results == serial_results
        assert images[0].getpixel((0, 0)) == (255, 123, 17)
    finally:
        for image in images:
            image.close()
    assert len(results) == 2
    assert all(len(items) == 1 for items in results)
    assert results[0][0].box.to_tuple() == pytest.approx((6.0, 2.0, 10.0, 6.0))
