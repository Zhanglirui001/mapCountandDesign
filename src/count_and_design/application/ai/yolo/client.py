"""Simple, reusable facade for local YOLO detection."""

from __future__ import annotations

from count_and_design.application.config import YoloRuntimeConfig

from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image

from .result import YoloResult
from .router import YoloDetectorRouter, create_yolo_router
from .runtime import BOX_MODEL_TYPE, ImageSource, YoloModelType


YoloProgressCallback = Callable[[int, int], None]


class YoloClient:
    """Detect with bundled YOLO models while caching loaded runtimes."""

    def __init__(self, router: YoloDetectorRouter | None = None) -> None:
        self._router = router or create_yolo_router()

    @classmethod
    def from_defaults(
        cls,
        *,
        model_dir: str | Path | None = None,
        confidence: float | None = None,
        iou: float | None = None,
        max_det: int | None = None,
        device: str | None = None,
    ) -> "YoloClient":
        confidence = YoloRuntimeConfig.from_env().yolo_confidence if confidence is None else confidence
        return cls(
            create_yolo_router(
                model_dir,
                confidence=confidence,
                iou=iou,
                max_det=max_det,
                device=device,
            )
        )

    @property
    def model_types(self) -> tuple[str, ...]:
        return self._router.model_types

    def warmup(self) -> None:
        """Preload every routed model so the first detect skips cold-start."""

        self._router.warmup()

    def configure_parallelism(self, page_count: int, *, cpu_threads: int | None = None) -> tuple[int, int]:
        """Configure CPU concurrency; GPU detectors retain one session per model."""

        return self._router.configure_parallelism(page_count, cpu_threads=cpu_threads) if cpu_threads is not None else self._router.configure_parallelism(page_count)

    def detect(
        self,
        image: ImageSource,
        *,
        model_type: YoloModelType = BOX_MODEL_TYPE,
        confidence: float | None = None,
        opencv_letterbox: bool = False,
    ) -> YoloResult:
        options = {"opencv_letterbox": True} if opencv_letterbox else {}
        return YoloResult(
            model_type=str(model_type),
            model_path=str(self._router.model_path_for(model_type)),
            image=_image_description(image),
            detections=self._router.detect(
                model_type,
                image,
                confidence=confidence,
                **options,
            ),
        )

    def detect_images(
        self,
        images: Sequence[ImageSource],
        *,
        model_type: YoloModelType = BOX_MODEL_TYPE,
        confidence: float | None = None,
        on_progress: YoloProgressCallback | None = None,
    ) -> list[YoloResult]:
        """Detect images in order while reusing the loaded model."""

        results: list[YoloResult] = []
        total = len(images)
        for completed, image in enumerate(images, start=1):
            results.append(
                self.detect(
                    image,
                    model_type=model_type,
                    confidence=confidence,
                )
            )
            if on_progress is not None:
                on_progress(completed, total)
        return results


def _image_description(image: ImageSource) -> str:
    if isinstance(image, bytes):
        return "<bytes>"
    if isinstance(image, Image.Image):
        return f"<PIL Image {image.width}x{image.height}>"
    if isinstance(image, (str, Path)):
        return str(Path(image).expanduser())
    # Pre-decoded sources such as numpy arrays: describe without crashing.
    return f"<{type(image).__name__}>"
