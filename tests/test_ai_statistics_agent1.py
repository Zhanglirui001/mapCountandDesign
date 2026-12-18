from __future__ import annotations

from count_and_design.application.config import RenderConfig


from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtGui import QPainter, QPdfWriter
from PySide6.QtWidgets import QApplication

from count_and_design.application.ai.embedding import (
    EmbeddingClient,
    EmbeddingResult,
)
from count_and_design.application.ai_statistics import UNKNOWN_CATEGORY, Agent1Cancelled, Agent1NoReadablePagesError, Agent1ProviderError, CategoryVectors, DrawingPageType, EmbeddingPageClassificationProvider, LazyPageImages, PageClassification, PageClassificationResult, match_drawing_page, render_classification_page, score_categories, render_pdf_page_assets
from count_and_design.application.config import DrawingClassificationConfig
from count_and_design.application.ai_statistics.pdf_rendering import initialize_pdf_render_worker, render_high_resolution_page_worker


pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _library() -> dict[str, CategoryVectors]:
    """Three categories where only array_layout holds more than one image."""

    return {
        "array_layout": CategoryVectors(
            name="array_layout",
            average=np.array([1.0, 0.0, 0.0]),
            # The winning sample is off-prototype, so best_sample_score
            # beats score_to_average for this category.
            samples=np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]]),
        ),
        "overall_site_layout": CategoryVectors(
            name="overall_site_layout",
            average=np.array([0.0, 1.0, 0.0]),
            samples=np.array([[0.0, 1.0, 0.0]]),
        ),
        "trench_details": CategoryVectors(
            name="trench_details",
            average=np.array([0.0, 0.0, 1.0]),
            samples=np.array([[0.0, 0.0, 1.0]]),
        ),
    }


class VectorEmbeddingProvider:
    """Return a fixed page vector so classification is deterministic."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    def embed_text(self, text: str) -> EmbeddingResult:
        raise AssertionError("Agent1 must not embed text.")

    def embed_texts(self, texts) -> list[EmbeddingResult]:
        raise AssertionError("Agent1 must not embed text.")

    def embed_image(
        self,
        image,
        *,
        prompt=None,
        mime_type=None,
    ) -> EmbeddingResult:
        assert isinstance(image, bytes)
        assert image.startswith(b"\x89PNG")
        assert mime_type == "image/png"
        return EmbeddingResult(self._vector, model="image-test")


@pytest.fixture
def write_pdf(qapp: QApplication):
    """Write a small PDF; depends on ``qapp`` so a QApplication exists."""

    def _write(path: Path, page_count: int = 1) -> None:
        writer = QPdfWriter(str(path))
        painter = QPainter(writer)
        for index in range(page_count):
            if index:
                writer.newPage()
            painter.drawText(100, 100, f"Array layout {index}")
        painter.end()

    return _write


@pytest.fixture
def write_blank_pdf(qapp: QApplication):
    """Write a structurally valid PDF that carries no painted content."""

    def _write(path: Path, page_count: int = 1) -> None:
        writer = QPdfWriter(str(path))
        painter = QPainter(writer)
        for _index in range(1, page_count):
            writer.newPage()
        painter.end()

    return _write


def _test_provider(*args, **kwargs) -> EmbeddingPageClassificationProvider:
    kwargs.setdefault("render_processes", 1)
    kwargs.setdefault("classification_max_size", 160)
    return EmbeddingPageClassificationProvider(
        *args,
        render_width=600,
        render_height=900,
        **kwargs,
    )


def test_agent1_high_resolution_defaults_are_6000_by_9000() -> None:
    """Agent1 的默认高分辨率渲染边界必须是 6000×9000。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/pdf_rendering.py``
    中高分辨率渲染的默认边界（宽 6000、高 9000）：它是 Agent1 判定页面
    类型后、下游 Agent2/Agent3 按需取图时的统一分辨率约定，也是按比例缩放
    （长边贴到边界、短边保留原始宽高比）的基准。工作流用这一默认值组装
    懒加载页面图，元素识别在缩放后的坐标上定位 tracker 与 node。

    **2. 必要性（出错时的后果）**
    渲染分辨率是所有下游坐标的换算基准。一旦默认边界被改小或改大而无人
    同步，用户按当前比例标注、复核的框位置会整体偏移，Agent3 识别出的
    tracker 数量、node 位置与最终统计数量都会跟着错，而界面不会报错。
    对一张 A 幅图纸，6000 级长边是保证导线与字符串仍可辨认的下限，改小
    会让细小元素在识别时直接丢失。

    **3. 回归背景**
    非回归用例。这两个默认值随 ``716eb18 feat: Add high-resolution page
    images and update classification output structure``（2026-08-13）随
    "高分辨率页面图" 功能一并引入，此后没有针对该默认值的缺陷修复提交；
    用例本身也没有 ``regression`` 标记（文件仅有模块级 ``integration``）。

    **4. 与其他测试的关系**
    ``test_shared_render_worker_supports_agent3_6000_long_side`` 验证的是
    渲染进程真正按调用方给定尺寸出图（执行侧），本用例只钉住默认值本身；
    ``tests/test_e2e_real_drawing.py`` 在真实图纸上显式传入 6000×9000，
    不会因默认值漂移而失败。tests/ 中没有第二处断言这个默认边界，本用例
    是默认值的唯一保护。

    **5. 何时更新或删除**
    - 更新：产品决定调整图纸渲染精度时，同步改默认边界与本用例的期望值，
      并确认 Agent2/Agent3 的坐标缩放链路、内存预算与新值匹配。
    - 删除：仅当高分辨率渲染不再有统一默认边界（改为按图纸/按调用方计算）
      时。删除前应把"下游坐标依赖一个固定渲染边界"的约定迁移到新的尺寸
      来源测试中。
    """
    assert (RenderConfig.from_env().render_page_width, RenderConfig.from_env().render_page_height) == (6000, 9000)


def test_classification_uses_reference_canvas_in_direct_and_worker_render(tmp_path: Path, write_pdf) -> None:
    from count_and_design.application.ai_statistics.pdf_rendering import (
        render_classification_page_worker,
    )

    pdf_path = tmp_path / "portrait.pdf"
    write_pdf(pdf_path)
    assert (RenderConfig.from_env().render_classification_width, RenderConfig.from_env().render_classification_height) == (1080, 720)
    initialize_pdf_render_worker(str(pdf_path))
    for rendered in (render_classification_page(pdf_path, 0),
                     render_classification_page_worker(0)):
        assert (rendered.width, rendered.height) == (1080, 720)
        with Image.open(BytesIO(rendered.classification_png)) as image:
            assert image.size == (1080, 720)
            # A portrait page is centered with white side margins, without stretching.
            assert image.getpixel((0, 360)) == (255, 255, 255)
            assert image.getpixel((1079, 360)) == (255, 255, 255)
            assert np.asarray(image).min() < 255


def test_shared_render_worker_supports_agent3_6000_long_side(
    tmp_path: Path,
    write_pdf,
) -> None:
    """共享渲染进程应按调用方给定的 6000 方形边界为 Agent3 出图。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/pdf_rendering.py``
    中面向进程池的高分辨率渲染入口：它由 Agent1（先渲染后分类）与 Agent3
    （元素识别前准备图纸）共用同一套进程初始化，返回"页序号 + PNG 字节"，
    PNG 以调用方给定的边界按原始宽高比缩放（长边贴到 6000，另一条边随之
    小于 6000），不做任何画布补白。

    **2. 必要性（出错时的后果）**
    Agent3 在同一张 PNG 上缩放定位 tracker/node。若该入口忽略调用方尺寸、
    把图统一裁成正方形或写死某一种尺寸，元素坐标会整体错位：用户看到的
    识别框与真实导线、节点对不上，统计数量随之错误。返回页序号是为了让
    多进程乱序完成后仍能正确归位；丢失它会让页面张冠李戴。

    **3. 回归背景**
    非回归用例。该入口与用例随 ``4715bcc feat: Implement the basic
    functions of Agent3``（2026-08-25）为 Agent3 引入，属于新增能力而非
    缺陷修复；用例未带 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_agent1_high_resolution_defaults_are_6000_by_9000`` 只钉默认
    边界，不验证渲染行为；``tests/test_e2e_real_drawing.py`` 走的是本进程
    渲染的公开函数，不是进程池入口；``tests/test_agent2_overall_site.py``
    的 ``test_workflow_renders_uncached_overall_pages_outside_the_gui_process``
    关注"渲染不在 GUI 进程发生"，不关心出图尺寸。本用例是进程池渲染入口
    在非默认方形边界下行为的唯一保护。

    **5. 何时更新或删除**
    - 更新：Agent1/Agent3 之一改用新的渲染入口或新的尺寸约定时，同步调整
      对长边与宽高比不对称的断言；新增调用方（如导出）也应在此补一条。
    - 删除：仅当该进程池入口被移除、或两个 Agent 都不再共享它时。删除前
      需把"进程池出图必须按调用方边界且保留宽高比"的约定迁到替代入口的
      测试。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path)
    initialize_pdf_render_worker(str(pdf_path))

    page_index, png = render_high_resolution_page_worker(0, 6000, 6000)

    assert page_index == 0
    with Image.open(BytesIO(png)) as image:
        assert max(image.size) == 6000
        assert image.width != image.height


def test_agent1_concurrency_is_configurable(monkeypatch, tmp_path: Path) -> None:
    """Agent1 的并发参数必须能从环境变量读取，供现场按机器与图纸调优。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/config.py`` 中 Agent1 配置从
    环境/``.env`` 载入的约定：渲染进程数、嵌入并发、在途上限以及旧版
    ``AGENT1_MAX_WORKERS`` 兼容项都能被显式设置覆盖默认值。运维、实施
    人员不改代码，只改配置就能在"大图纸慢"与"内存吃紧"之间取舍。

    **2. 必要性（出错时的后果）**
    若某个环境键被忽略，用户设置了并发却仍按默认值运行：图纸多时会明显
    变慢，或在内存较小的机器上同时渲染过多页导致进程被系统杀掉；旧配置
    中的 ``AGENT1_MAX_WORKERS`` 一旦失效，升级后的现场会静默退回默认
    并发，表现为"升级后忽快忽慢"且难以排查。

    **3. 回归背景**
    非回归用例。配置项与用例随 ``a2aefcf Enhance PDF rendering and
    classification performance with lazy loading and multiprocessing``
    （2026-08-21）引入，是新增的可配置能力，没有对应的缺陷修复提交；
    用例无 ``regression`` 标记。

    **4. 何时更新或删除**
    - 更新：新增、重命名 Agent1 并发环境键，或调整旧键兼容策略时同步修改。
    - 删除：仅当 Agent1 不再通过环境变量配置并发时；删除前应确认并发参数
      有其它可见的配置入口并被测试，否则现场失去可调优手段的覆盖。
    """
    # 指向不存在的文件，避免开发机上的仓库 .env 覆盖本用例注入的值。
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("AGENT1_MAX_WORKERS", "14")
    monkeypatch.setenv("AGENT1_RENDER_PROCESSES", "4")
    monkeypatch.setenv("AGENT1_EMBEDDING_CONCURRENCY", "8")
    monkeypatch.setenv("AGENT1_MAX_IN_FLIGHT", "12")

    config = DrawingClassificationConfig.from_env()

    assert config.max_workers == 14
    assert config.render_processes == 4
    assert config.embedding_concurrency == 8
    assert config.max_in_flight == 12


def test_pdf_page_assets_have_no_legacy_fixed_canvas(
    tmp_path: Path,
    write_pdf,
) -> None:
    """高分辨率页面图必须去掉旧的固定画布补白。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/pdf_rendering.py``
    中兼容入口的行为：产出的页面原图严格按原始宽高比缩放，长边贴到请求的
    6000 而另一边自然小于 9000，绝不把页面放进一块固定尺寸的白底画布；
    同时仍按请求派生用于分类与缩略图的降采样图。

    **2. 必要性（出错时的后果）**
    固定画布会在图纸四周补白，使图上的像素坐标与真实图纸坐标不再线性对应。
    下游若据此换算包围盒，用户看到的识别框会整体偏移、比例失真，统计结果
    随之错误；补白还会显著抬高内存与传输体积。本用例让"识别用页面图不再
    有补白"成为可回归的约定。

    **3. 回归背景**
    锁定已移除的旧行为：``a2aefcf Enhance PDF rendering and classification
    performance with lazy loading and multiprocessing``（2026-08-21）删除了
    固定尺寸白底画布，并把原用例从"使用精确画布"改写为"没有遗留固定画布"。
    旧画布在图纸外补白、破坏坐标对应关系，正是该修复要消除的缺陷。用例
    本身未加 ``regression`` 标记（文件仅模块级 ``integration``）。

    **4. 与其他测试的关系**
    ``test_direct_classification_render_is_consistent_with_highres_downsample``
    比较"直接渲染"与"高分辨率再降采样"两条路径的像素一致性，
    ``tests/test_e2e_real_drawing.py`` 在真实图纸上验证渲染产物可被识别。
    只有本用例直接断言页面原图没有固定画布补白，且分类、缩略图尺寸按
    请求收敛。

    **5. 何时更新或删除**
    - 更新：渲染产物结构再次变化（例如新增不同用途的图）时同步调整对
      "原图无补白、派生图尺寸"的观察；若将来确实需要画布（如导出固定
      版式），应在这里区分"识别用图"与"导出用图"。
    - 删除：仅当该兼容入口被移除且没有调用方时；删除前把"识别用页面图
      不带人工补白"的约定迁到替代入口的测试。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path)

    rendered = render_pdf_page_assets(
        pdf_path,
        0,
        width=RenderConfig.from_env().render_page_width,
        height=RenderConfig.from_env().render_page_height,
        classification_max_size=160,
        thumbnail_width=32,
    )

    with Image.open(BytesIO(rendered.page_png)) as image:
        # One side reaches the requested limit while the other keeps the
        # page's native aspect ratio: a padded fixed canvas (legacy 600x900
        # or an exact 6000x9000 bitmap) cannot satisfy both.
        assert image.width == RenderConfig.from_env().render_page_width
        assert image.height < RenderConfig.from_env().render_page_height
    with Image.open(BytesIO(rendered.classification_png)) as image:
        assert image.size == (160, 107)
    with Image.open(BytesIO(rendered.thumbnail_png)) as image:
        assert max(image.size) == 32


def test_direct_classification_render_is_consistent_with_highres_downsample(
    tmp_path: Path,
    write_pdf,
) -> None:
    """直接按分类分辨率渲染的结果应与高分辨率再降采样基本一致。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/pdf_rendering.py``
    中"在本进程直接渲染到分类分辨率"的路径：它与旧路径（先渲染高分辨率、
    再缩放到分类尺寸）在尺寸与像素上足够接近，使 Agent1 喂给嵌入模型的图
    不发生可见变化。

    **2. 必要性（出错时的后果）**
    Agent1 使用的是随包发布的类别向量库，它建立在特定图像尺度与渲染质量
    之上。两条渲染路径若出现明显差异（缩放系数、抗锯齿或色彩处理不同），
    页面嵌入会整体漂移，相似度下降，页面被错误归入 Other 或错误版面；
    这类退化不会抛异常，只表现为"分类越来越不准"，很难定位。

    **3. 回归背景**
    非回归用例。该用例随直接渲染路径一起由 ``a2aefcf Enhance PDF
    rendering and classification performance with lazy loading and
    multiprocessing``（2026-08-21）引入，目的是在性能重构后仍钉住等价性，
    而非记录某次缺陷修复；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_real_agent1_uses_pdfium_png_and_category_vectors`` 端到端跑通
    真实渲染加替身嵌入，但不比较两条渲染路径；
    ``tests/test_e2e_real_drawing.py`` 只走一条路径。本用例是两条渲染
    路径等价性的唯一保护。

    **5. 何时更新或删除**
    - 更新：更换 PDF 渲染库、改变缩放与色彩处理，或调整分类图尺寸时，
      需重新评估容差；若等价性不再需要（例如嵌入模型随之重训），改为
      断言新的基准。
    - 删除：仅当旧的高分辨率再降采样路径被彻底移除时；删除前应确保新的
      唯一渲染路径有独立的尺寸与内容基准，避免分类输入无人看守。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path)
    baseline = render_pdf_page_assets(
        pdf_path,
        0,
        width=600,
        height=900,
        classification_max_size=160,
    )
    direct = render_classification_page(
        pdf_path,
        0,
        classification_max_size=160,
    )

    with Image.open(BytesIO(direct.classification_png)) as new_image:
        normalized_new = new_image.convert("RGB")
        new_pixels = np.asarray(normalized_new, dtype=np.int16)
    with Image.open(BytesIO(baseline.classification_png)) as old_image:
        assert abs(old_image.width - normalized_new.width) <= 1
        assert abs(old_image.height - normalized_new.height) <= 1
        normalized_old = old_image.convert("RGB").resize(normalized_new.size)
        old_pixels = np.asarray(normalized_old, dtype=np.int16)

    assert float(np.abs(old_pixels - new_pixels).mean()) < 3.0


def test_lazy_page_type_checks_do_not_render_and_load_only_matching_pages(
    monkeypatch,
) -> None:
    """按页面类型的可用性查询不得触发渲染，取图只渲染匹配的那一页。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/models.py`` 中
    页面分类结果的查询约定：判断"是否存在某类型页面""是否已有缓存图"等
    只读查询不触发任何高分辨率渲染；只有明确按类型取图时才渲染该类型的
    页面，且只渲染这些页面。

    **2. 必要性（出错时的后果）**
    GUI 与工作流在做状态判断时会频繁查询页面可用性。如果这类查询顺带
    渲染，用户一进入分类结果页就会卡住并占用大量内存，甚至误以为程序
    死机；反过来，若按类型取图时渲染了不匹配的页面，会浪费一次昂贵的
    渲染并在缓存中留下无用数据。

    **3. 回归背景**
    非回归用例。懒加载查询能力随 ``a2aefcf Enhance PDF rendering and
    classification performance with lazy loading and multiprocessing``
    （2026-08-21）引入，是新增的性能约定；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_agent3_speed.py`` 的
    ``test_lazy_page_images_membership_does_not_render`` 与
    ``test_lazy_page_images_get_renders_only_requested_page`` 覆盖同一懒
    加载映射的成员判断与单页取值通道（更上游）；
    ``tests/test_agent2_overall_site.py`` 的
    ``test_workflow_renders_uncached_overall_pages_outside_the_gui_process``
    覆盖工作流在 GUI 进程外渲染。本用例覆盖的是页面分类结果这一层的按
    类型查询与取图组合。

    **5. 何时更新或删除**
    - 更新：新增页面类型、或改变"哪些查询必须保持无渲染"的边界时，同步
      补上对应断言；若缓存策略改为中心化调度，迁移到对应模块的测试。
    - 删除：仅当懒加载映射被移除、页面图改为一次性全部载入时；删除前应
      确认内存与响应时间的退化已被接受，并把"只读查询不渲染"的约定记录
      到新设计。
    """
    rendered_indices = []

    def fake_highres(_path, page_index, **_kwargs):
        rendered_indices.append(page_index)
        return b"png"

    monkeypatch.setattr(
        "count_and_design.application.ai_statistics.pdf_rendering."
        "render_high_resolution_page",
        fake_highres,
    )
    lazy_images = LazyPageImages("unused.pdf", 2, width=600, height=900)
    result = PageClassificationResult(
        pages=(
            PageClassification(1, DrawingPageType.ARRAY_LAYOUT.value),
            PageClassification(2, DrawingPageType.OVERALL_LAYOUT.value),
        ),
        page_images=lazy_images,
    )

    assert result.has_page_type(DrawingPageType.OVERALL_LAYOUT.value)
    assert result.cached_images_for_type(
        DrawingPageType.OVERALL_LAYOUT.value
    ) == {}
    assert rendered_indices == []

    assert result.images_for_type(DrawingPageType.OVERALL_LAYOUT.value) == {
        2: b"png"
    }
    assert rendered_indices == [1]


def test_lazy_page_images_do_not_hold_lock_during_render(monkeypatch) -> None:
    """懒加载页面图在渲染期间不得持有锁，避免查询缓存的调用方被阻塞。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/models.py`` 中
    懒加载页面图的并发约定：已经开始渲染某一页时，其它线程查询"已渲染
    页面"不应被卡住；渲染完成后才把结果放入缓存。

    **2. 必要性（出错时的后果）**
    GUI 线程会周期性读取已渲染页面用于预览。如果渲染期间一直占着锁，
    界面会在一次高分辨率渲染的整段时间内无法刷新或响应查询，用户看到的
    是"点一下就卡住"；在极端调度下还可能形成互等。该约定保证后台渲染与
    前台查询互不阻塞。

    **3. 回归背景**
    锁定已修复的阻塞问题：``cfcb617 refactor: update YOLO fallback
    confidence and enhance overall site recognition workflow``
    （2026-09-11）把渲染移出临界区——在此之前渲染全程持锁，任何同时查询
    缓存的调用方都会阻塞到渲染结束。该提交同时补齐了"不阻塞 GUI"的缓存
    查询方法，本用例即随该修复引入。用例未加 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_lazy_page_type_checks_do_not_render_and_load_only_matching_pages``
    关注"查询不触发渲染、取图只渲染匹配页"（数量与范围），
    ``tests/test_ai_statistics_agent3_speed.py`` 的懒加载用例关注成员与
    取值通道不产生多余渲染。只有本用例观察"渲染进行中，别处查询仍可立即
    返回"，即锁的持有范围。

    **5. 何时更新或删除**
    - 更新：若缓存改为不可重入的集中调度，或改用其它同步原语，应重写为
      对新机制的等价观察（渲染进行中查询不被阻塞）。
    - 删除：仅当懒加载映射被移除时；删除前需把"渲染不阻塞前台查询"的
      约定迁到替代缓存实现的测试，否则这类卡顿回归将无人发现。
    """
    lazy_images = LazyPageImages("unused.pdf", 1, width=600, height=900)
    seen: dict[str, dict[int, bytes]] = {}

    def fake_highres(_path, page_index, **_kwargs):
        seen["during_render"] = lazy_images.cached_items({page_index + 1})
        return b"png"

    monkeypatch.setattr(
        "count_and_design.application.ai_statistics.pdf_rendering."
        "render_high_resolution_page",
        fake_highres,
    )

    assert lazy_images[1] == b"png"
    assert seen["during_render"] == {}
    assert lazy_images.cached_items({1}) == {1: b"png"}
    assert lazy_images.render_size == (600, 900)


def test_category_score_combines_average_and_best_sample() -> None:
    """类别得分取"与类别原型"和"与最佳单张样本"相似度的较大者。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/category_vectors.py``
    中类别打分的约定：每个类别同时给出与原型（该类别参考图的平均）的
    相似度、与最相似单张参考图的相似度，最终分数取两者较高值。这样即使
    某页像的是类别中一张不典型的参考图、而与平均原型不够接近，也不会被
    埋没。

    **2. 必要性（出错时的后果）**
    参考样本多、风格差异大的类别（如阵列布置含多张参考图），若只看平均
    原型，内部差异会被平均掉，真实匹配到某张样本的页面分数被拉低，可能
    跌破默认阈值而被判为 Other，导致下游缺页；若用最低分或固定权重，
    正常页也会被误判。该约定直接影响页面能否进入正确的识别流程。

    **3. 回归背景**
    非回归用例。打分逻辑随 ``6e06988 feat: Implement Agent1 page
    classification with category vectors and PDF rendering``（2026-08-07）
    引入，是功能首发，没有对应的缺陷修复提交；用例无 ``regression`` 标记。

    **4. 何时更新或删除**
    - 更新：打分公式或参考样本策略变化（例如改为多种相似度加权、引入多个
      原型）时，同步改写期望并保留"不典型样本不被平均淹没"这一意图。
    - 删除：仅当类别向量打分整体废弃、Agent1 换用别的分类器时；删除前应
      把"分类必须能识别不典型但真实的样本"的约定迁到新分类器的测试。
    """
    scores = {item.category: item for item in score_categories([0.6, 0.8, 0.0], _library())}

    array = scores["array_layout"]
    assert array.score_to_average == 0.6
    assert array.best_sample_score == 1.0
    assert array.score == 1.0

    overall = scores["overall_site_layout"]
    assert overall.score_to_average == overall.best_sample_score == 0.8


def test_scores_are_sorted_by_combined_score() -> None:
    """类别得分必须按最终分数从高到低排序。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/category_vectors.py``
    的排序约定：打分结果按最终分数降序返回，调用方据此直接取第一名作为
    页面归类结果。

    **2. 必要性（出错时的后果）**
    页面归类完全依赖"第一条就是最佳类别"。若排序失效（升序、按名字排序
    或不稳定），页面会被归到错误的类别与类型，Array Layout 与 Overall
    Layout 互换，Agent2/Agent3 会在错误的页面上工作，最终统计结果整体
    失真且没有报错。

    **3. 回归背景**
    非回归用例。排序随 ``6e06988 feat: Implement Agent1 page classification
    with category vectors and PDF rendering``（2026-08-07）随功能引入，
    无对应缺陷修复提交；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_category_score_combines_average_and_best_sample`` 验证分数如何
    合成，``test_match_maps_the_two_front_end_categories`` 等间接依赖排序
    正确。只有本用例显式断言"结果有序且首项最高分"，是排序契约的直接
    保护，同时为所有 ``match`` 用例提供前提。

    **5. 何时更新或删除**
    - 更新：返回结构变化（例如改为返回映射或带显式最佳项）时，改写为对
      新结构的排序与最佳项断言。
    - 删除：仅当排序不再由该函数承担（例如调用方自行取最大值）时；删除
      前应把"调用方可直接信任首项"的约定迁到新的取值处测试。
    """
    scores = score_categories([0.6, 0.8, 0.0], _library())

    assert scores[0].category == "array_layout"
    assert [item.score for item in scores] == sorted(
        (item.score for item in scores),
        reverse=True,
    )


def test_match_folds_unmapped_category_into_other() -> None:
    """高分但未映射到专用页面类型的类别，应保留类别名并归入 Other。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/category_vectors.py``
    的归类约定：只有阵列布置与整体布置两个类别有对应的专用页面类型，
    其它类别即使得分很高、并非"未知"，也统一表现为 Other。

    **2. 必要性（出错时的后果）**
    复核界面只给用户提供 Array Layout、Overall Layout、Other 三类可选。
    若这类"高分但非目标类型"的页面被塞进某个专用类型，Agent2/Agent3 会
    拿错页面做识别；若被误标为未知，用户又会以为分类失败，两处都属于
    误导。保留原始类别名则让复核时仍能看到"它其实像某个非目标版面"。

    **3. 回归背景**
    非回归用例。页面类型折叠规则随 ``6e06988 feat: Implement Agent1 page
    classification with category vectors and PDF rendering``（2026-08-07）
    引入，是首发功能，无对应缺陷修复提交；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_match_maps_the_two_front_end_categories`` 覆盖两个映射到专用
    类型的类别（另一半分支），
    ``test_match_below_threshold_is_unknown_and_lands_in_other`` 覆盖
    "低分→未知"这一不同来源的 Other。三条用例分别覆盖 Other 的两种成因
    与两个专用类型，互补且不可互相替代。

    **5. 何时更新或删除**
    - 更新：新增可选的页面类型（例如把 trench details 也做成独立类型）时，
      把本用例相应类别改为断言新类型，并保留"未映射类别仍归 Other"的
      样例。
    - 删除：仅当页面类型不再由类别映射决定时；删除前应把"仅两个类别有
      专用类型、其余归 Other"的约定迁移到新的类型判定测试。
    """
    match = match_drawing_page([0.0, 0.0, 1.0], _library(), min_score=0.5)

    assert match.category == "trench_details"
    assert match.page_type == DrawingPageType.OTHER.value
    assert not match.is_unknown


def test_match_maps_the_two_front_end_categories() -> None:
    """阵列布置与整体布置两个类别必须映射到各自的页面类型。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/category_vectors.py``
    中两个前端可见类别到页面类型的映射：阵列布置对应 Array Layout，整体
    布置对应 Overall Layout。这是分类结果驱动后续流程的路由开关。

    **2. 必要性（出错时的后果）**
    工作流按页面类型决定把页面交给哪个识别器：阵列布置给 Agent3、整体
    布置给 Agent2。映射一旦错位或丢失，两类页面会被送进错误的识别环节，
    用户拿到的是空结果或完全无关的数据，而界面只显示"识别完成"。

    **3. 回归背景**
    非回归用例。映射随 ``6e06988 feat: Implement Agent1 page classification
    with category vectors and PDF rendering``（2026-08-07）随功能引入，
    无缺陷修复提交；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_match_folds_unmapped_category_into_other`` 与
    ``test_match_below_threshold_is_unknown_and_lands_in_other`` 覆盖
    Other 的两种成因；``tests/test_ai_statistics_workflow.py`` 用替身
    Provider 覆盖工作流按类型路由。本用例是这两个专用类型映射本身唯一的
    保护。

    **5. 何时更新或删除**
    - 更新：类别名或页面类型的取值变化时同步改写；若新增专用类型，在保留
      这两条映射的基础上参数化扩展。
    - 删除：仅当页面类型不再从类别名派生时；删除前应把"这两个类别必须
      路由到各自识别器"的约定迁到路由层的测试。
    """
    array = match_drawing_page([1.0, 0.0, 0.0], _library(), min_score=0.5)
    overall = match_drawing_page([0.0, 1.0, 0.0], _library(), min_score=0.5)

    assert array.page_type == DrawingPageType.ARRAY_LAYOUT.value
    assert overall.page_type == DrawingPageType.OVERALL_LAYOUT.value


def test_match_below_threshold_is_unknown_and_lands_in_other() -> None:
    """低于阈值的页面必须记为未知并归入 Other，同时保留最高分。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/category_vectors.py``
    的兜底约定：当最佳类别的分数低于配置的最低相似度时，结果类别记为
    未知、页面类型为 Other，且仍带上该最高分供复核参考。

    **2. 必要性（出错时的后果）**
    阈值是防止"矮子里拔将军"的闸门。若低于阈值仍被强行归入某类型，错版
    页面会进入下游识别，产生看似正常实则错误的统计；若分数被清零或丢失，
    复核界面无法向用户解释"为什么判为未知"，用户只能盲猜。保留分数让低
    置信页面可被解释与追踪。

    **3. 回归背景**
    非回归用例。阈值兜底逻辑随 ``6e06988 feat: Implement Agent1 page
    classification with category vectors and PDF rendering``（2026-08-07）
    引入，无缺陷修复提交；用例无 ``regression`` 标记。

    **4. 何时更新或删除**
    - 更新：阈值判定的边界（大于还是大于等于）、未知的表示方式，或是否
      保留分数发生变化时同步修改；若引入第二阈值（如"高置信/需复核"），
      在此扩展。
    - 删除：仅当低置信页面不再折叠为未知时；删除前应把"低分不得冒充确定
      类型"的约定迁到新的置信度处理测试。
    """
    # Sits between array_layout and trench_details, matching neither well.
    match = match_drawing_page([1.0, 0.0, 1.0], _library(), min_score=0.8)

    assert match.is_unknown
    assert match.category == UNKNOWN_CATEGORY
    assert match.page_type == DrawingPageType.OTHER.value
    assert round(match.score, 6) == round(2.0**-0.5, 6)


def test_real_agent1_uses_pdfium_png_and_category_vectors(
    tmp_path: Path,
    write_pdf,
) -> None:
    """真实 Agent1 在真实 PDF 上完成渲染、图像嵌入、归类与元数据装配。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/page_classification.py``
    中真实页面分类 Provider 的对外行为：用 PDF 渲染库把页面渲染成 PNG
    （而不是文本）交给嵌入客户端，按类别向量归类，产出带页码、页面类型、
    用途、置信度、模型版本与匹配依据的逐页结果；缩略图随之产出，高分辨率
    页面图保持懒加载；进度逐页上报。

    **2. 必要性（出错时的后果）**
    这是界面里"开始分类"实际调用的实现。若用途、匹配类别、阈值等元数据
    缺失，复核界面无法展示分类依据，用户无法判断对错；若高分辨率图不再
    懒加载，打开结果页即触发全部页面的高分辨率渲染，内存与等待时间骤增；
    若进度回调丢失，进度条与取消按钮形同虚设。

    **3. 回归背景**
    非回归用例。该 Provider 与用例随 ``6e06988 feat: Implement Agent1 page
    classification with category vectors and PDF rendering``（2026-08-07）
    引入，后续提交只扩展结构、未修缺陷；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_real_agent1_records_unknown_below_threshold`` 覆盖低于阈值的
    分支，``test_concurrent_classify_keeps_page_order_and_thumbnails`` 与
    ``test_multiprocess_render_keeps_page_order`` 覆盖并发下的顺序，
    ``test_real_agent1_rejects_structurally_valid_blank_pdf`` 覆盖空白页
    拒绝；``tests/test_ai_statistics_workflow.py`` 用替身 Provider 覆盖
    工作流编排。本用例是真实渲染加嵌入链路与结果元数据最完整的保护。

    **5. 何时更新或删除**
    - 更新：结果结构、元数据字段、嵌入调用方式（如改为批量、更换提示词
      约定）变化时同步修改；若高分辨率图改为其它交付方式，改写懒加载
      相关断言。
    - 删除：仅当该 Provider 被替换为新的分类实现时；删除前应把"渲染→
      图像嵌入→按类别向量归类→带依据的逐页结果"整条约定迁到新实现的
      测试。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path)
    provider = _test_provider(
        EmbeddingClient(provider=VectorEmbeddingProvider([0.6, 0.8, 0.0])),
        library=_library(),
        min_score=0.5,
    )
    progress = []

    result = provider.classify(
        pdf_path,
        1,
        on_progress=lambda completed, total: progress.append(
            (completed, total)
        ),
    )

    assert progress == [(1, 1)]
    page = result.pages[0]
    assert page.page_type == DrawingPageType.ARRAY_LAYOUT.value
    assert page.purpose == "array_layout"
    assert page.source.model_version == "image-test"
    assert page.source.confidence == 1.0
    assert page.source.raw["matched_category"] == "array_layout"
    assert page.source.raw["min_score"] == 0.5
    assert len(page.source.raw["category_scores"]) == 3
    assert result.thumbnails[1].startswith(b"\x89PNG")
    assert isinstance(result.page_images, LazyPageImages)
    assert result.page_images.cached_page_count == 0
    assert result.page_images[1].startswith(b"\x89PNG")
    assert result.page_images.cached_page_count == 1
    with Image.open(BytesIO(result.page_images[1])) as image:
        assert image.size != (600, 900)
        assert image.width <= 600
        assert image.height <= 900
    assert result.images_for_type(DrawingPageType.ARRAY_LAYOUT.value) == {
        1: result.page_images[1]
    }


def test_real_agent1_rejects_structurally_valid_blank_pdf(
    tmp_path: Path,
    write_blank_pdf,
) -> None:
    """结构完整但整页空白的 PDF 必须被拒绝，而不是产出一堆空分类。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/page_classification.py``
    的空白页检测与整体拒绝约定：逐页判断渲染结果是否确实有可见内容；
    当所有页面都被判为空白时，抛出"没有可读页面"的错误，且此前进度仍
    按页上报。

    **2. 必要性（出错时的后果）**
    现场常遇到导出失败、图层被关闭或受保护而实际空白的图纸。若不检测，
    用户会得到一份"分类成功"的空结果，并据此继续跑 Agent2/Agent3，浪费
    大量时间后才在最后一步发现无从识别；进度已按页上报则保证失败前的
    界面状态与用户看到的一致，不会出现"明明没动却说已完成"。

    **3. 回归背景**
    非回归用例。该错误处理随 ``9e27218 feat: add error handling for blank
    and irrelevant PDFs in AI statistics workflow``（2026-09-04）作为新
    能力引入，并非修复既有缺陷；用例无 ``regression`` 标记。其兄弟错误
    （有内容但没有目标版面）由工作流层用例覆盖。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_workflow_rejects_pdf_without_layout_pages``
    覆盖"有内容但没有阵列、整体版面"的相似错误，但用的是替身 Provider；
    ``tests/test_ai_statistics_tab.py`` 中有界面层对空 PDF 的提示用例。
    只有本用例通过真实渲染验证"空白检测"本身。

    **5. 何时更新或删除**
    - 更新：空白判定标准或错误类型、文案变化时同步修改；若将来允许
      "部分空白"，需改成只拒绝全空并保留非空页。
    - 删除：仅当空白检测被移除、或改由上游文件校验承担时；删除前应把
      "空白图纸不得产生可用分类结果"的约定迁到新的校验点测试。
    """
    pdf_path = tmp_path / "blank.pdf"
    write_blank_pdf(pdf_path, page_count=2)
    provider = _test_provider(
        EmbeddingClient(provider=VectorEmbeddingProvider([0.6, 0.8, 0.0])),
        library=_library(),
        min_score=0.5,
    )
    progress = []

    with pytest.raises(
        Agent1NoReadablePagesError,
        match="No readable pages",
    ):
        provider.classify(
            pdf_path,
            2,
            on_progress=lambda completed, total: progress.append(
                (completed, total)
            ),
        )

    assert progress == [(1, 2), (2, 2)]


def test_concurrent_classify_keeps_page_order_and_thumbnails(
    tmp_path: Path,
    write_pdf,
) -> None:
    """并发分类必须保持页面顺序，并为每一页都产出缩略图与进度。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/page_classification.py``
    中线程化分类流水线的结果约定：多页并行渲染与嵌入、完成顺序不定，但
    最终结果严格按页码排列，缩略图覆盖每一页，进度按页上报。

    **2. 必要性（出错时的后果）**
    复核界面与下游都按页码索引页面。结果乱序会让预览图、页面类型与真实
    页面张冠李戴，用户按错误的页面确认分类，后续识别全部建立在错页上；
    缺少某页缩略图会让结果表格出现空白格，用户以为该页识别失败。

    **3. 回归背景**
    非回归用例。并发流水线随 ``522b8cb feat: Enhance Agent1 page
    classification with thumbnail support and improved rendering logic``
    （2026-08-07）引入，属于能力增强，无针对性缺陷修复提交；用例无
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_multiprocess_render_keeps_page_order`` 覆盖多渲染进程（而非
    线程）时同样的顺序约定，是本用例的并行形态补充；
    ``tests/test_ai_statistics_tab.py`` 覆盖界面进度与取消，
    ``tests/test_ai_statistics_agent3_speed.py`` 覆盖下游消费懒加载页图。
    本用例保护线程并发下的顺序与产物完整性。

    **5. 何时更新或删除**
    - 更新：调度方式（线程、进程、协程）或结果结构变化时同步调整；若顺序
      改由调用方保证，需明确迁移并在此删除顺序断言。
    - 删除：仅当分类不再并发、或结果不再要求按页返回时；删除前应把"用户
      看到的页面顺序必须与 PDF 一致"的约定迁到展示层测试。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path, page_count=5)
    provider = _test_provider(
        EmbeddingClient(provider=VectorEmbeddingProvider([0.6, 0.8, 0.0])),
        library=_library(),
        min_score=0.5,
        max_workers=4,
    )
    progress = []

    result = provider.classify(
        pdf_path,
        5,
        on_progress=lambda completed, total: progress.append(completed),
    )

    assert [page.page_number for page in result.pages] == [1, 2, 3, 4, 5]
    assert sorted(progress) == [1, 2, 3, 4, 5]
    assert sorted(result.thumbnails) == [1, 2, 3, 4, 5]
    assert sorted(result.page_images) == [1, 2, 3, 4, 5]
    for data in result.thumbnails.values():
        assert data.startswith(b"\x89PNG")


def test_multiprocess_render_keeps_page_order(
    tmp_path: Path,
    write_pdf,
) -> None:
    """多进程渲染下页面顺序与缩略图完整性同样必须保持。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/page_classification.py``
    在以多个渲染进程工作时的对外约定：进程池乱序完成，但汇总结果仍按
    页码排列，缩略图完整。

    **2. 必要性（出错时的后果）**
    默认配置就使用多个渲染进程以提速。若进程模式下的顺序或汇总与线程
    模式不一致，用户在大图纸（多页）上会遇到页码错位、预览与页面类型
    不匹配；这类问题只在多进程路径出现，单进程开发调试时完全看不到。

    **3. 回归背景**
    非回归用例。多进程渲染随 ``a2aefcf Enhance PDF rendering and
    classification performance with lazy loading and multiprocessing``
    （2026-08-21）引入，是新增的性能能力，无对应缺陷修复提交；用例无
    ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_concurrent_classify_keeps_page_order_and_thumbnails`` 覆盖线程
    渲染路径的顺序与缩略图，本用例是多进程路径的对应保护，两者共同覆盖
    两种调度实现；``tests/test_agent2_overall_site.py`` 关注下游在 GUI
    进程外渲染，不涉及这里的顺序。

    **5. 何时更新或删除**
    - 更新：渲染进程池的初始化方式、任务粒度或结果汇总方式变化时同步修改。
    - 删除：仅当不再支持多进程渲染时；删除前应确认顺序约定仍有单进程路径
      之外的覆盖，否则多进程特有回归将无人看守。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path, page_count=3)
    provider = _test_provider(
        EmbeddingClient(provider=VectorEmbeddingProvider([0.6, 0.8, 0.0])),
        library=_library(),
        min_score=0.5,
        render_processes=2,
        embedding_concurrency=2,
        max_in_flight=4,
    )

    result = provider.classify(pdf_path, 3)

    assert [page.page_number for page in result.pages] == [1, 2, 3]
    assert sorted(result.thumbnails) == [1, 2, 3]


def test_concurrent_classify_propagates_cancellation(
    tmp_path: Path,
    write_pdf,
) -> None:
    """取消信号必须在并发分类过程中被及时响应并向上抛出。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/page_classification.py``
    的协作式取消约定：调用方给出的"是否已取消"检查在流水线中被周期查询，
    一旦为真立即以取消异常终止，而不是把所有页面跑完。

    **2. 必要性（出错时的后果）**
    用户在长图纸分类中途点取消，是为了省时间与释放资源。若取消只在全部
    页面完成后才生效，界面会长时间无响应、进度条继续走，用户以为取消
    无效而反复点击或强杀进程；渲染与嵌入资源也会被白白占用。

    **3. 回归背景**
    非回归用例。取消能力随 ``522b8cb feat: Enhance Agent1 page
    classification with thumbnail support and improved rendering logic``
    （2026-08-07）引入，无对应缺陷修复提交；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``tests/test_ai_statistics_workflow.py::test_workflow_resets_running_state_after_cancellation``
    覆盖工作流在收到取消后恢复可用状态，
    ``tests/test_ai_statistics_tab.py::test_agent1_background_task_exposes_progress_and_cancel``
    覆盖界面按钮与后台任务。本用例保护 Provider 层"取消信号确实中断并发
    流水线"这一环。

    **5. 何时更新或删除**
    - 更新：取消检查的粒度、位置或异常类型变化时同步修改；若新增取消后
      清理要求（如释放进程池），在此补充断言。
    - 删除：仅当分类不再支持中途取消时；删除前应把"用户取消必须尽快
      生效"的约定迁到新的任务调度测试。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path, page_count=4)
    provider = _test_provider(
        EmbeddingClient(provider=VectorEmbeddingProvider([0.6, 0.8, 0.0])),
        library=_library(),
        min_score=0.5,
        max_workers=2,
    )

    with pytest.raises(Agent1Cancelled):
        provider.classify(pdf_path, 4, is_cancelled=lambda: True)


def test_classify_rejects_a_page_count_that_no_longer_matches(
    tmp_path: Path,
    write_pdf,
) -> None:
    """调用方给出的页数与 PDF 实际页数不一致时必须拒绝分类。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/page_classification.py``
    的输入校验约定：分类开始前重新读取 PDF 实际页数，与调用方传入的页数
    不符则报错，不继续渲染与归类。

    **2. 必要性（出错时的后果）**
    上传与分类之间图纸可能被替换或改动。若仍按旧页数处理，会让结果与
    文件对不上：多出的页面被丢弃、缺少的页面产生越界或空结果。此时界面
    上却显示分类成功，用户按错误页码复核，错误会一路带到统计结果。

    **3. 回归背景**
    非回归用例。该校验随 ``522b8cb feat: Enhance Agent1 page classification
    with thumbnail support and improved rendering logic``（2026-08-07）引入，
    属于输入保护能力，无针对性缺陷修复提交；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    tests/ 中没有第二处验证"上传页数与文件实际页数"的一致性；工作流层
    用例（``tests/test_ai_statistics_workflow.py``）只覆盖 Provider 抛出
    的其它错误类型。本用例是该校验的唯一保护。

    **5. 何时更新或删除**
    - 更新：页数在流程中的来源变化（例如上传时即锁定版本并校验）时，改为
      断言新的校验位置与错误处理。
    - 删除：仅当页数一致性由更上游的文件校验完全保证、此处不再校验时；
      删除前应确认上游校验有测试覆盖，否则该保护会整体消失。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path, page_count=2)
    provider = _test_provider(
        EmbeddingClient(provider=VectorEmbeddingProvider([0.6, 0.8, 0.0])),
        library=_library(),
        min_score=0.5,
    )

    with pytest.raises(Agent1ProviderError, match="page count changed"):
        provider.classify(pdf_path, 7)


def test_real_agent1_records_unknown_below_threshold(
    tmp_path: Path,
    write_pdf,
) -> None:
    """低于阈值的页面在真实分类结果中必须记为未知并归入 Other。

    **1. 目的 / 保护的约定**
    保护 ``src/count_and_design/application/ai_statistics/page_classification.py``
    把纯函数判定落到结果元数据的约定：当页面最佳分数低于阈值时，页面
    类型为 Other，匹配依据中记录为未知。

    **2. 必要性（出错时的后果）**
    复核界面依据这些字段展示"为什么判成 Other"。若 Provider 层把未知
    写成某个具体类别，界面会显示一个并不匹配的类别名，用户被误导而直接
    确认；反之若丢了"未知"标记，用户无法区分"确实识别为 Other 的图纸"
    与"没把握的页面"。

    **3. 回归背景**
    非回归用例。该传播行为随 ``6e06988 feat: Implement Agent1 page
    classification with category vectors and PDF rendering``（2026-08-07）
    随功能引入，无缺陷修复提交；用例无 ``regression`` 标记。

    **4. 与其他测试的关系**
    ``test_match_below_threshold_is_unknown_and_lands_in_other`` 保护纯
    函数的阈值判定，``test_real_agent1_uses_pdfium_png_and_category_vectors``
    保护高于阈值时的元数据装配。本用例补上"低于阈值时真实 Provider 的
    落库表现"，三者构成阈值两侧的完整覆盖。

    **5. 何时更新或删除**
    - 更新：未知的表示方式、结果字段或阈值来源变化时同步修改。
    - 删除：仅当低置信页面不再折叠为未知时；删除前应把"低置信必须对
      用户可见且可追踪"的约定迁到新的置信度展示测试。
    """
    pdf_path = tmp_path / "drawing.pdf"
    write_pdf(pdf_path)
    provider = _test_provider(
        EmbeddingClient(provider=VectorEmbeddingProvider([1.0, 0.0, 1.0])),
        library=_library(),
        min_score=0.8,
    )

    page = provider.classify(pdf_path, 1).pages[0]

    assert page.page_type == DrawingPageType.OTHER.value
    assert page.source.raw["matched_category"] == UNKNOWN_CATEGORY
