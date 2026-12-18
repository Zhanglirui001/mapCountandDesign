"""JSON export helpers for inspecting Agent3 intermediate results."""

from __future__ import annotations

import base64
import hashlib
import math
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from io import BytesIO
from pathlib import Path, PureWindowsPath
from typing import Any

from PIL import Image

from ...ai.types import BoundingBox, DetectionResult
from .block_diagram_table import BlockDiagramTableResult, TableLocation
from .contracts import ElementRecognitionRequest, ElementRecognitionResult


DEBUG_EXPORT_VERSION = "agent3-debug-v3"


def build_agent3_debug_payload(
    request: ElementRecognitionRequest | None,
    result: ElementRecognitionResult,
) -> dict[str, Any]:
    """Build JSON diagnostics referencing the source PDF by filename and page.

    Page numbers are one-based PDF page numbers. Captured input dimensions and
    hashes remain available, but export never reads a lazy page-image mapping
    or embeds page PNGs.
    """

    debug_pages = result.raw.get("debug_pages", ())
    pages_by_number = {
        int(page.get("page_number", 0)): page
        for page in debug_pages
        if isinstance(page, Mapping)
    }
    page_numbers = _page_numbers(request, result, pages_by_number)
    request_pages = {page.page_number: page for page in request.pages} if request else {}
    result_pages = {page.page_number: page for page in result.pages}
    inputs = []
    for page_number in page_numbers:
        fallback = pages_by_number.get(page_number, {}).get("input", {})
        page_input = request_pages.get(page_number)
        inputs.append(
            _input_page_dict(
                page_number,
                page_input.png_bytes if page_input else b"",
                fallback=fallback if isinstance(fallback, Mapping) else {},
                page_result=result_pages.get(page_number),
            )
        )

    payload = {
        "schema_version": DEBUG_EXPORT_VERSION,
        "execution_timeline": result.raw.get("execution_timeline", []),
        "timing_clock": {"timestamps": "UTC ISO-8601", "durations": "monotonic milliseconds"},
        "workflow_timeline": [{key: value for key, value in row.items() if not key.startswith("_")}
                              for row in (request.workflow_timeline if request else result.raw.get("workflow_timeline", []))],
        "preparation_timings": [{"page_number": page.get("page_number"),
                                 "timings": page.get("preparation_timings", [])}
                                for page in _ordered_debug_pages(debug_pages)],
        "input_data": {
            **_request_metadata(request),
            "file_name": source_file_name(request, result.raw),
            "pages": inputs,
        },
        "table_recognition_results": [
            _category_entry(page, "table_recognition")
            for page in _ordered_debug_pages(debug_pages)
        ],
        "yolo_tracker_detection_results": [
            _category_entry(page, "yolo_tracker_detection")
            for page in _ordered_debug_pages(debug_pages)
        ],
        "yolo_box_detection_results": [
            _category_entry(page, "yolo_box_detection")
            for page in _ordered_debug_pages(debug_pages)
        ],
        "ocr_node_name_results": [
            _category_entry(page, "ocr_node_names")
            for page in _ordered_debug_pages(debug_pages)
        ],
        "lynx_results": _lynx_entries(result, pages_by_number),
    }
    return json_safe(payload)


def input_image_debug_dict(page_number: int, image_bytes: bytes) -> dict[str, Any]:
    """Return compact metadata for one exact Agent3 page input."""

    width = height = 0
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            width, height = image.size
    except Exception:  # noqa: BLE001 - diagnostic metadata must not break Agent3
        pass
    return {
        "page_number": page_number,
        "media_type": "image/png",
        "byte_length": len(image_bytes),
        "sha256": hashlib.sha256(image_bytes).hexdigest(),
        "width": width,
        "height": height,
    }


def table_result_debug_dict(
    result: BlockDiagramTableResult | None,
    error: str | None = None,
    *,
    raw_llm: Mapping[str, Any] | None = None,
    location: TableLocation | None = None,
) -> dict[str, Any]:
    """Serialize one table-recognition entry for the debug payload.

    ``raw_llm`` carries the verbatim LLM response when recognition failed
    while parsing or validating it; on success the response is preserved
    inside ``result.raw_output`` next to the parsed ``raw_llm`` payload.
    ``location`` carries the located region when recognition failed after
    the locate phase, so the export still shows where the table was found.
    """
    if result is None:
        return {
            "result": None,
            "error": error,
            "raw_llm": json_safe(raw_llm) if raw_llm else None,
            "location": (
                {
                    "table_bbox": bbox_debug_dict(location.bbox),
                    "source": location.source,
                    "regions": [
                        {
                            "bbox": bbox_debug_dict(region.bbox),
                            "kind": region.kind,
                            "block_index": region.block_index,
                        }
                        for region in location.regions
                    ],
                    "raw_output": json_safe(dict(location.raw)),
                }
                if location is not None
                else None
            ),
        }
    return {
        "result": {
            "project_type": result.project_type,
            "equipment_family": result.equipment_family,
            "strategy": result.strategy,
            "string_info": [row.to_dict() for row in result.string_info],
            "table_bbox": bbox_debug_dict(result.table_bbox),
            "cropped_image_path": (
                str(result.cropped_image_path)
                if result.cropped_image_path is not None
                else None
            ),
            "markdown": result.markdown,
            "raw_llm": json_safe(result.raw_llm),
            "raw_output": json_safe(result.raw_output),
        },
        "error": error,
    }


def detection_result_debug_dict(item: DetectionResult) -> dict[str, Any]:
    return {
        "label": item.label,
        "confidence": item.confidence,
        "class_id": item.class_id,
        "bbox": bbox_debug_dict(item.box),
        "source": item.source,
        "raw": json_safe(item.raw),
    }


def bbox_debug_dict(box: BoundingBox | None) -> dict[str, float] | None:
    if box is None:
        return None
    return {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2}


def json_safe(value: Any) -> Any:
    """Recursively normalize provider payloads to values accepted by JSON."""

    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return json_safe(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    if is_dataclass(value):
        return json_safe(asdict(value))
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return json_safe(tolist())
        except Exception:  # noqa: BLE001 - diagnostic fallback
            pass
    return repr(value)


def _lynx_entries(result, debug_pages):
    from .lynx_debug import lynx_result_debug_dict

    tree = getattr(result, "reviewed_tree", None)
    invs = getattr(tree, "invs", ())
    scales = {scale.page_number: scale for scale in getattr(tree, "page_scales", ())}
    is_lynx = (
        getattr(tree, "project_type", "") in {"LYNX", "LYNX Plus Cluster"}
        or getattr(result, "equipment_family", "") == "LBD"
    )
    entries = []
    for page in result.pages:
        captured = debug_pages.get(page.page_number, {}).get("lynx")
        page_invs = [inv for inv in invs if inv.page == page.page_number]
        if not (is_lynx or captured or any(inv.clusters for inv in page_invs)):
            continue
        entries.append({
            "page_number": page.page_number,
            "data": lynx_result_debug_dict(page, page_invs, scales.get(page.page_number), captured),
        })
    return entries


def _ordered_debug_pages(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    pages = [item for item in value if isinstance(item, Mapping)]
    return sorted(pages, key=lambda item: int(item.get("page_number", 0)))


def _category_entry(page: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = page.get(key)
    if key == "ocr_node_names" and value is None:
        value = []
    return {"page_number": int(page.get("page_number", 0)), "data": value}


def _page_numbers(
    request: ElementRecognitionRequest | None,
    result: ElementRecognitionResult,
    debug_pages: Mapping[int, Mapping[str, Any]],
) -> list[int]:
    numbers = {page.page_number for page in result.pages}
    numbers.update(debug_pages)
    if request is not None:
        numbers.update(page.page_number for page in request.pages)
    return sorted(numbers)


def source_file_name(request, raw=None) -> str:
    """Resolve Windows and POSIX source paths without accessing the PDF."""
    if request is not None:
        if request.pdf_path:
            return PureWindowsPath(request.pdf_path).name
        for page in request.pages:
            if page.pdf_path:
                return PureWindowsPath(page.pdf_path).name
    return PureWindowsPath(str((raw or {}).get("file_name") or "")).name


def _input_page_dict(
    page_number: int,
    image_bytes: bytes,
    *,
    fallback: Mapping[str, Any],
    page_result=None,
) -> dict[str, Any]:
    # Use recognition-time metadata, which describes the actual model input
    # rather than the GUI's color preview. Whitelisting
    # also prevents older snapshots from carrying embedded images forward.
    item = {
        key: fallback[key]
        for key in ("media_type", "byte_length", "sha256", "width", "height")
        if key in fallback
    }
    if not item and image_bytes:
        item.update(input_image_debug_dict(page_number, image_bytes))
    if page_result is not None:
        item.setdefault("width", page_result.image_width)
        item.setdefault("height", page_result.image_height)
    item["page_number"] = page_number
    return item


def _request_metadata(request: ElementRecognitionRequest | None) -> dict[str, Any]:
    if request is None:
        return {
            "project_name": "",
            "tracker_definitions": [],
            "expected_inv_names": [],
            "expected_inv_string_counts": [],
            "default_panel_orientation": "unknown",
            "inv_settings": [],
            "default_offset_snap_step_strings": 1.0,
            "project_type": "",
            "eor": "",
        }
    return {
        "project_name": request.project_name,
        "tracker_definitions": [
            {
                "code": item.code,
                "strings_per_tracker": item.strings_per_tracker,
                "total_count": item.total_count,
                "panel_label": item.panel_label,
            }
            for item in request.tracker_definitions
        ],
        "expected_inv_names": list(request.expected_inv_names),
        "expected_inv_string_counts": [
            {
                "inv_name": item.inv_name,
                "total": item.total if item.total is not None else {},
                "columns": [
                    {
                        "label": column.label,
                        "count": (
                            column.count if column.count is not None else {}
                        ),
                        "column_index": column.column_index,
                    }
                    for column in item.columns
                ],
            }
            for item in request.expected_inv_string_counts
        ],
        "default_panel_orientation": request.default_panel_orientation.value,
        "inv_settings": [
            {
                "inv_name": item.inv_name,
                "panel_orientation": (
                    item.panel_orientation.value
                    if item.panel_orientation is not None
                    else None
                ),
                "offset_snap_step_strings": item.offset_snap_step_strings,
            }
            for item in request.inv_settings
        ],
        "default_offset_snap_step_strings": (
            request.default_offset_snap_step_strings
        ),
        "project_type": request.project_type,
        "eor": request.eor,
    }
