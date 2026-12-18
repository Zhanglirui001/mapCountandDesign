"""Small drawing crops read through the shared OpenRouter model chain."""

from __future__ import annotations

from count_and_design.application.config import RecognitionTimeouts
from count_and_design.application.ai.llm.deadline import recognition_deadline

import json
import math
import re
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from PIL import Image

from ...ai.llm.providers.openrouter import OpenRouterLlmProvider
from ...config import OpenRouterLlmConfig


def json_object(content: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
    try:
        payload = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise ValueError("Drawing OCR did not return valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Drawing OCR must return an object.")  # noqa: TRY004 - content validation triggers model fallback
    return payload


def png_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def completion_debug_dict(answer):
    """Retain response evidence without copying images, prompts or credentials."""
    return {
        "model": answer.model,
        "content": answer.content,
        "finish_reason": answer.finish_reason,
        "usage": answer.usage,
        "model_fallback": answer.raw.get("model_fallback"),
    }


def parse_label_texts(content: str, count: int) -> tuple[str, ...]:
    rows = json_object(content).get("labels")
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("Label OCR must return every requested image ID once.")
    texts = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("id")) is not int:
            raise ValueError("Label OCR returned an invalid image ID.")
        index, text = row["id"], row.get("text")
        if index not in range(count) or index in texts or not isinstance(text, str):
            raise ValueError("Label OCR returned invalid or duplicate labels.")
        text = " ".join(text.split())
        texts[index] = (
            "" if text.casefold() in {"no match", "null", "none", "unknown"} else text
        )
    return tuple(texts[index] for index in range(count))


def parse_scale_labels(content: str, width: int) -> tuple[tuple[float, float], ...]:
    payload = json_object(content)
    if payload.get("status") == "unreadable":
        return ()
    if str(payload.get("unit", "")).strip().casefold() not in {
        "ft",
        "feet",
        "foot",
        "'",
        "′",
    }:
        raise ValueError("Scale OCR must identify an explicit feet unit.")
    rows = payload.get("labels")
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError("Scale OCR requires at least three visible numbers.")
    labels = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid scale OCR label.")  # noqa: TRY004 - invalid model content
        x, value = row.get("x"), row.get("value")
        if any(
            type(item) not in {int, float} or not math.isfinite(item)
            for item in (x, value)
        ):
            raise ValueError("Scale OCR coordinates and values must be finite numbers.")
        if not 0 <= x < width or value < 0:
            raise ValueError("Scale OCR label is outside the crop or negative.")
        labels.append((float(x), float(value)))
    return tuple(sorted(labels))


class DrawingOcr:
    """Reuse OPENROUTER_MODEL/FALLBACK_MODEL without task-specific overrides."""

    def __init__(self, provider=None):
        self._timeouts = RecognitionTimeouts.from_env()
        self._provider = provider
        self._lock = Lock()

    @property
    def provider(self):
        with self._lock:
            if self._provider is None:
                self._provider = OpenRouterLlmProvider(OpenRouterLlmConfig.from_env())
            return self._provider

    def read_labels(self, images: tuple[Image.Image, ...], *, debug=None) -> tuple[str, ...]:
        return self.read_label_bytes(tuple(png_bytes(image) for image in images), debug=debug)

    def read_label_bytes(self, images: tuple[bytes, ...], *, debug=None) -> tuple[str, ...]:
        if not images:
            return ()
        def read_batch(start):
            with recognition_deadline(self._timeouts.agent3_label_ocr):
                batch = images[start : start + 12]
                prompt = (
                    "Read quickly and output JSON immediately. "
                    "Read the complete electrical equipment label in each ordered image. "
                    "Copy the visible spelling, punctuation and digits; never infer a name. "
                    "Images have IDs 0 through " + str(len(batch) - 1) + ". "
                    'Return JSON only: {"labels":[{"id":0,"text":"visible name"}]}. '
                    "Include every ID exactly once. Use an empty text for unreadable labels."
                )
                count = len(batch)
                validator = lambda content, count=count: parse_label_texts(
                    content, count
                )
                answer = self.provider.complete_with_images(
                    prompt,
                    tuple((image, "image/png") for image in batch),
                    validate_content=validator,
                )
                return parse_label_texts(answer.content, len(batch)), {
                    "first_image_index": start, "image_count": len(batch), **completion_debug_dict(answer)}
        from ...ai.llm.providers.openrouter_runtime import openrouter_concurrency
        starts = list(range(0, len(images), 12))
        result = []
        with ThreadPoolExecutor(max_workers=min(len(starts), openrouter_concurrency()),
                                thread_name_prefix="drawing-labels") as pool:
            for texts, evidence in pool.map(read_batch, starts):
                result.extend(texts)
                if debug is not None:
                    debug.append(evidence)
        return tuple(result)

    def read_scale(self, image: Image.Image, *, validate=None, debug=None):
        with recognition_deadline(self._timeouts.agent3_scale_ocr):
            prompt = (
                "Output the required JSON promptly. "
                f"Read the numeric annotations of this graphic scale ({image.width} by {image.height} pixels). "
                "Return each visibly printed number with the horizontal center x of its text in these image pixels. "
                "Read the explicit length unit (ft, feet or a prime/apostrophe for feet). "
                "Do not invent missing zero or endpoint numbers, measure the bar, or calculate a scale. "
                'Return JSON only: {"unit":"ft","labels":[{"x":20.0,"value":0},'
                '{"x":100.0,"value":40},{"x":180.0,"value":80}]}. '
                'Include at least three printed numbers. If the unit or numbers cannot be read, immediately return {"status":"unreadable","unit":"","labels":[]}. Never guess.'
            )

            def validator(content):
                labels = parse_scale_labels(content, image.width)
                if labels and validate is not None:
                    validate(labels)

            answer = self.provider.complete_with_image(
                prompt,
                png_bytes(image),
                validate_content=validator,
            )
            if debug is not None:
                debug.update(completion_debug_dict(answer))
            return parse_scale_labels(answer.content, image.width)
