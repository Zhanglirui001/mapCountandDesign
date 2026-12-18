from __future__ import annotations

from contextlib import contextmanager
import math

import numpy as np
from PIL import Image
import pypdfium2 as pdfium
import pytest

from count_and_design.application.ai_statistics.element_recognition import cab_rendering
from count_and_design.application.ai_statistics.pdf_rendering import _RENDER_LOCK

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _pdf_bytes(*, rotation=0, cropbox=None):
    """A real vector PDF with fractional page size, thin diagonals and text."""
    commands = ["0.91 0.95 0.98 rg 0 0 317.25 233.125 re f", "0 0 0 RG 0.37 w"]
    for value in range(0, 340, 13):
        commands.append(f"{value + .17} 0 m {value + 37.83} 233.125 l S")
    for value in range(0, 240, 11):
        commands.append(f"0 {value + .31} m 317.25 {value + 19.79} l S")
    commands.extend([
        "0.2 0.1 0.8 rg 7.23 14.37 152.63 108.11 re f",
        "q /GS1 gs 0.9 0.2 0.1 rg 71.11 31.29 191.37 159.43 re f Q",
        "0 0 0 rg BT /F1 11.7 Tf 3.37 4.91 Td (CAB vector 0123) Tj ET",
        "q 0.94 0.17 -0.17 0.94 81.3 91.7 cm BT /F1 17.3 Tf 0 0 Td (Overlapping tiles) Tj ET Q",
    ])
    stream = "\n".join(commands).encode("ascii")
    crop = "" if cropbox is None else "/CropBox [" + " ".join(map(str, cropbox)) + "]"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 317.25 233.125] {crop} /Rotate {rotation} "
         "/Resources << /Font << /F1 5 0 R >> /ExtGState << /GS1 6 0 R >> >> /Contents 4 0 R >>").encode(),
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /ExtGState /ca 0.45 /CA 0.45 >>",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(data)
    data.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        data.extend(f"{offset:010} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF".encode())
    return bytes(data)


@contextmanager
def _real_page(*, rotation=0, cropbox=None):
    with _RENDER_LOCK:
        document = pdfium.PdfDocument(_pdf_bytes(rotation=rotation, cropbox=cropbox))
        page = document[0]
    try:
        yield page
    finally:
        with _RENDER_LOCK:
            page.close()
            document.close()


def _kwargs(page, *, overlap=64, columns=7, rows=9):
    scale = 600 / 72
    with _RENDER_LOCK:
        width, height = math.ceil(page.get_width() * scale), math.ceil(page.get_height() * scale)
    return dict(width=width, height=height, output_width=6000, output_height=4000,
                columns=columns, rows=rows, scale=scale, overlap=overlap)


def _legacy_tile(page, row, column, args):
    width, height, columns, rows = (args[k] for k in ("width", "height", "columns", "rows"))
    overlap, scale = args["overlap"], args["scale"]
    left = max(0, round(column * width / columns) - overlap)
    right = min(width, round((column + 1) * width / columns) + overlap)
    top = max(0, round(row * height / rows) - overlap)
    bottom = min(height, round((row + 1) * height / rows) + overlap)
    points = lambda value: (value - .5) / scale if value > 0 else 0.0
    with _RENDER_LOCK:
        bitmap = page.render(scale=scale, crop=(points(left), points(height-bottom),
                                                points(width-right), points(top)))
        try:
            image = bitmap.to_pil().copy()
        finally:
            bitmap.close()
    bounds = (left * args["output_width"] / width, top * args["output_height"] / height,
              right * args["output_width"] / width, bottom * args["output_height"] / height)
    return bounds, image


@pytest.mark.parametrize("workers", [0, 2])
def test_process_renderer_preserves_legacy_pixels_and_coordinates(tmp_path, workers):
    path = tmp_path / "drawing.pdf"
    path.write_bytes(_pdf_bytes())
    with _real_page() as page:
        args = _kwargs(page, columns=3, rows=2)
        stats = {}
        with cab_rendering.CabPdfTileRenderer(workers=workers) as renderer:
            tiles = renderer.iter_tiles(path, 1, pdf_page=page, stats=stats, **args)
            try:
                count = 0
                for (row, column, bounds), image in tiles:
                    expected_bounds, expected = _legacy_tile(page, row, column, args)
                    try:
                        assert bounds == expected_bounds
                        assert image.size == expected.size
                        np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
                    finally:
                        image.close()
                        expected.close()
                    count += 1
                assert count == 6
                assert stats["render_calls"] == stats["native_tile_count"] == 6
                assert stats["process_workers"] == workers
            finally:
                tiles.close()


def test_renderer_is_lazy_and_close_is_idempotent():
    renderer = cab_rendering.CabPdfTileRenderer(workers=2)
    assert renderer._pool is None
    renderer.close()
    renderer.close()
    assert renderer._pool is None
    with pytest.raises(RuntimeError, match="closed"):
        renderer._check_open()
