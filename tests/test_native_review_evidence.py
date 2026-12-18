"""Native detail retains PDF coordinates and the existing evidence guards."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
import base64

import numpy as np
from PIL import Image
import pypdfium2 as pdfium
import pytest

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.workspace.review.evidence_images import native_pdf_crop
from test_repair_plans import prepared, merge

pytestmark = pytest.mark.integration


def vector_pdf(rotation=0):
    stream = b"q 1 0 0 rg 100 50 40 20 re f Q\n"
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Rotate {rotation} /Resources << >> /Contents 4 0 R >>".encode(),
               b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"endstream"]
    data, offsets = b"%PDF-1.4\n", [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(data)
    data += b"xref\n0 5\n0000000000 65535 f \n"
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:])
    return data + f"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_native_crop_adds_pixels_and_tracks_rotated_page_frame(tmp_path, rotation):
    path = tmp_path / "vector.pdf"
    path.write_bytes(vector_pdf(rotation))
    with pdfium.PdfDocument(path) as doc:
        page = doc[0]
        bitmap = page.render(scale=1)
        try:
            image = bitmap.to_pil().convert("RGB")
            pixels = np.asarray(image)
            ys, xs = np.where((pixels[:, :, 0] > 200) & (pixels[:, :, 1] < 30))
            frame = SimpleNamespace(image_width=image.width, image_height=image.height)
            bounds = BoundingBox(float(xs.min()+2), float(ys.min()+2), float(xs.max()-1), float(ys.max()-1))
        finally:
            bitmap.close()
            page.close()
    detailed, actual = native_pdf_crop(path, 1, frame, bounds, 1024)
    try:
        assert max(detailed.size) >= 1023 and min(detailed.size) > 100
        assert detailed.getpixel((detailed.width//2, detailed.height//2)) == (255, 0, 0)
        assert actual.to_tuple() == pytest.approx(bounds.to_tuple(), abs=1)
    finally:
        detailed.close()


def test_native_crop_rejects_below_pdfium_coordinate_precision(tmp_path):
    path = tmp_path / "vector.pdf"
    path.write_bytes(vector_pdf())
    with pytest.raises(ValueError, match="coordinate precision"):
        native_pdf_crop(path, 1, SimpleNamespace(image_width=400, image_height=200),
                        BoundingBox(1, 1, 1.0000000001, 1.0000000001), 1024)


def test_native_evidence_cache_and_proof_are_separate_from_raster(prepared, monkeypatch):
    from count_and_design.application.workspace.review import service, evidence_images
    p = prepared
    stream = BytesIO()
    Image.new("RGB", (320, 100), "white").save(stream, "PNG")
    monkeypatch.setattr(service, "render_high_resolution_page", lambda *a, **kw: stream.getvalue())
    render = Mock(side_effect=lambda *a: (Image.new("RGB", (1000, 312), "white"), BoundingBox(32, 20, 64, 30)))
    monkeypatch.setattr(evidence_images, "native_pdf_crop", render)
    standard = p.review.evidence(1, [.1, .2, .2, .3], 1000)
    response = p.gateway.execute_envelope({"api_version": 1, "op": "get_review_evidence", "args": {
        "page_number": 1, "bbox": [.1, .2, .2, .3], "max_size": 1000, "native": True}})
    assert response.ok, response.error
    native = response.value
    assert native["metadata"]["evidence_id"] != standard["metadata"]["evidence_id"]
    assert native["metadata"]["image_frame"]["source"] == "pdf_native_crop"
    assert native["metadata"]["bbox"] == [.1, .2, .2, .3]
    with Image.open(BytesIO(base64.b64decode(native["images"][0]["data"]))) as image:
        assert image.size == (1000, 312)
    again = p.review.evidence(1, [.1, .2, .2, .3], 1000, native=True)
    assert again["metadata"]["evidence_id"] == native["metadata"]["evidence_id"]
    assert again["metadata"]["cache_hit"] and render.call_count == 1
    p.review.check_preview_evidence(p.review.project_id, p.review.revision, [merge(1)], [native["metadata"]["evidence_id"]])
    with pytest.raises(ValueError, match="require bbox"):
        p.review.evidence(1, native=True)
