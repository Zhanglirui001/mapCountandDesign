import numpy as np
import pytest

from count_and_design.application.ai.yolo.runtime import OnnxRuntimeYoloDetector
from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
    TiledCabDetector,
)

pytestmark = pytest.mark.unit


def test_end_to_end_cab_export_preserves_xyxy_confidence_and_class(tmp_path):
    detector = OnnxRuntimeYoloDetector(
        tmp_path / "unused.onnx", labels={0: "CAB", 1: "Box"}
    )
    raw = np.array(
        [
            [
                [20, 120, 60, 160, 0.9, 0],
                [20, 120, 60, 160, 0.8, 1],
                [0, 0, 10, 10, 0.1, 0],
                [0, 0, 0, 0, 0.9, 0],
                [0, 0, 10, 10, 900, 0],
                [0, 0, 10, 10, 0.9, float("nan")],
            ]
        ],
        dtype=np.float32,
    )
    results = detector._postprocess(
        raw, source_size=(100, 100), scale=2.0, padding=(0, 100), threshold=0.25
    )
    assert len(results) == 2
    assert results[0].label == "CAB"
    assert results[1].label == "Box"
    assert results[0].confidence == pytest.approx(0.9)
    assert results[0].box.to_tuple() == pytest.approx((10, 10, 30, 30))


def test_legacy_yolov8_xywh_export_remains_supported(tmp_path):
    detector = OnnxRuntimeYoloDetector(tmp_path / "unused.onnx", labels={0: "CAB"})
    raw = np.array(
        [[[40, 80], [40, 80], [20, 10], [20, 10], [0.9, 0.1]]], dtype=np.float32
    )
    results = detector._postprocess(
        raw, source_size=(100, 100), scale=1.0, padding=(0, 0), threshold=0.25
    )
    assert len(results) == 1
    assert results[0].box.to_tuple() == pytest.approx((30, 30, 50, 50))
    assert results[0].confidence == pytest.approx(0.9)


def test_cab_one_to_many_rows_are_capped_at_configured_max_det(tmp_path):
    detector = TiledCabDetector(
        tmp_path / "CAB.onnx", max_det=1000, confidence=0.25, iou=0.45,
    ).detector
    rows = np.array([
        [float(2 + (index % 40) * 2), float(2 + (index // 40) * 2),
         1.0, 1.0, 0.9]
        for index in range(1120)
    ], dtype=np.float32)
    results = detector._postprocess(
        rows.T[None],
        source_size=(100, 100),
        scale=1,
        padding=(0, 0),
        threshold=detector._confidence,
    )
    assert len(results) == 1000
    assert all(r.confidence == pytest.approx(0.9) for r in results)
