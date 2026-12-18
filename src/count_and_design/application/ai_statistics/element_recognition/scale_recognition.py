"""Measure graphic-scale ticks and validate printed numbers before conversion."""

from __future__ import annotations

from count_and_design.application.config import (
    Agent3RuntimeConfig,
)


import math
from dataclasses import dataclass, replace
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

from ...formatting import SCALE_DECIMALS, quantize_measurement
from ....models.drawing_scale import DrawingScale
from .page_regions import YoloPageRegionProvider, render_page_crop


@dataclass(frozen=True)
class ScaleBar:
    ticks: tuple[float, ...]
    top: float
    bottom: float


@dataclass(frozen=True)
class ScaleFit:
    feet_per_pixel: float
    references: tuple[tuple[float, float], ...]
    zero_inferred: bool


def _merge_positions(values, tolerance):
    groups = []
    for value in sorted(values):
        if groups and value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return tuple(float(np.mean(group)) for group in groups)


def detect_scale_bars(image: Image.Image) -> tuple[ScaleBar, ...]:
    """Find outlined alternating bars, scan at 1/4 and 3/4, retain agreement."""
    rgb = np.asarray(image.convert("RGB"))
    green = (rgb[:, :, 1].astype(int) > rgb[:, :, 0].astype(int) + 35) & (
        rgb[:, :, 1].astype(int) > rgb[:, :, 2].astype(int) + 25
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = ((gray < 160) & ~green).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    bars = []
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if width < max(30, image.width * 0.2) or height < 4 or width < height * 4:
            continue
        if height > image.height * 0.65 or area < width:
            continue
        # A filled end has no narrow run in the horizontal scan. Measure the
        # outline on vertical scans through the white cells instead.
        strokes = []
        for column in np.linspace(x + 1, x + width - 2, 21).astype(int):
            vertical = mask[y : y + height, column]
            edges = np.flatnonzero(np.diff(np.r_[0, vertical, 0].astype(int)))
            strokes.extend((edges[1::2] - edges[::2]).tolist())
        stroke = max(1.0, min(float(min(strokes, default=1)), height / 4))
        scans = []
        for fraction in (0.25, 0.75):
            row = mask[y + round((height - 1) * fraction), x : x + width]
            changes = np.flatnonzero(row[1:] != row[:-1]) + 0.5 + x
            ticks = _merge_positions(
                [x + (stroke - 1) / 2, *changes, x + width - 1 - (stroke - 1) / 2],
                stroke * 2 + 1,
            )
            if len(ticks) >= 3:
                scans.append(ticks)
        if len(scans) != 2 or len(scans[0]) != len(scans[1]):
            continue
        tolerance = max(2.0, width * 0.005)
        if max(abs(a - b) for a, b in zip(*scans)) > tolerance:
            continue
        ticks = tuple((a + b) / 2 for a, b in zip(*scans))
        if min(np.diff(ticks)) < max(3, width * 0.02):
            continue
        bars.append(ScaleBar(ticks, y, y + height))
    if not bars:
        raise ValueError("No graphic scale with consistent tick scans was found.")
    return tuple(
        sorted(bars, key=lambda bar: bar.ticks[-1] - bar.ticks[0], reverse=True)
    )


def fit_scale(
    ticks: tuple[float, ...], labels: tuple[tuple[float, float], ...]
) -> ScaleFit:
    if len(ticks) < 3 or len(labels) < 3:
        raise ValueError("Scale requires at least three ticks and visible numbers.")
    positions = np.asarray(ticks, dtype=float)
    if not np.isfinite(positions).all() or np.any(np.diff(positions) <= 0):
        raise ValueError("Scale tick positions must be finite and increasing.")
    span = positions[-1] - positions[0]
    matched = {}
    for x, value in sorted(labels):
        if not math.isfinite(x) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid scale number.")
        index = int(np.argmin(np.abs(positions - x)))
        # Text centers may drift slightly from the tick, but never across it.
        gaps = [
            abs(ticks[index] - ticks[other])
            for other in (index - 1, index + 1)
            if 0 <= other < len(ticks)
        ]
        tolerance = min(span * 0.08, min(gaps) * 0.4)
        if abs(ticks[index] - x) > max(3, tolerance) or index in matched:
            raise ValueError("Scale numbers cannot be matched uniquely to ticks.")
        matched[index] = value
    indices = sorted(matched)
    values = np.array([matched[index] for index in indices], dtype=float)
    if len(indices) < 3 or np.any(np.diff(values) <= 0):
        raise ValueError("Printed scale numbers must increase strictly left to right.")
    if indices[-1] != len(ticks) - 1:
        raise ValueError("The last scale tick must have a visibly read number.")
    xs = positions[indices]
    slope, intercept = np.linalg.lstsq(
        np.column_stack((xs, np.ones(len(xs)))), values, rcond=None
    )[0]
    if slope <= 0 or not math.isfinite(slope):
        raise ValueError("Scale must have a positive finite slope.")
    if np.max(np.abs((slope * xs + intercept - values) / slope)) > max(2, span * 0.01):
        raise ValueError("Scale numbers and tick distances are inconsistent.")
    zero_inferred = 0 not in matched
    references = [(ticks[index], matched[index]) for index in indices]
    if zero_inferred:
        if abs((slope * ticks[0] + intercept) / slope) > max(2, span * 0.01):
            raise ValueError(
                "The missing initial zero cannot be verified from printed numbers."
            )
        references.insert(0, (ticks[0], 0.0))
    elif abs(matched[0]) > 1e-6:
        raise ValueError("Graphic scale must start at zero.")
    return ScaleFit(float(slope), tuple(references), zero_inferred)


def resolve_scale_bar(bars, labels) -> ScaleFit:
    fits = []
    for bar in bars:
        try:
            fits.append(fit_scale(bar.ticks, labels))
        except ValueError:
            continue
    if not fits:
        raise ValueError("OCR numbers do not agree with any measured scale bar.")
    if any(
        not math.isclose(fit.feet_per_pixel, fits[0].feet_per_pixel, rel_tol=0.02)
        for fit in fits[1:]
    ):
        raise ValueError("More than one conflicting scale bar was recognized.")
    return fits[0]


class GraphicScaleProvider:
    def __init__(self, regions, ocr, *, dpi=None):
        dpi = Agent3RuntimeConfig.from_env().agent3_lynx_crop_dpi if dpi is None else dpi
        self.regions, self.ocr, self.dpi = regions, ocr, dpi

    def recognize(self, page, *, debug=None) -> DrawingScale | None:
        scale, _region = self.recognize_with_region(page, debug=debug)
        return scale

    def recognize_with_region(self, page, *, debug=None):
        """Measure the scale and return the detected region it came from.

        The review canvas draws that region so a reviewer can confirm the
        measured scale bar is the one the drawing actually shows.
        """

        if debug is not None:
            debug.update(coordinates="crop_pixels", runs=[])
        if debug is not None and isinstance(self.regions, YoloPageRegionProvider):
            debug["region_detection"] = region_debug = {}
            regions = self.regions.recognize(page, debug=region_debug)
        else:
            regions = self.regions.recognize(page)
        if not regions:
            raise ValueError("No scale region was detected.")
        fits, fit_regions, errors = [], [], []
        with Image.open(BytesIO(page.png_bytes)) as preview:
            page_width, page_height = preview.size
        def read_region(region):
            fits, errors = [], []
            crop = None
            from ..timing import utc_now
            from time import perf_counter
            started = perf_counter()
            run = {"started_at": utc_now(), "region_bounds": [region.x1, region.y1, region.x2, region.y2],
                   "bounds_coordinates": "original_page_pixels"}
            try:
                crop = render_page_crop(page, region, dpi=self.dpi, padding=0.06)
                run.update(crop_bounds=[crop.bounds.x1, crop.bounds.y1, crop.bounds.x2, crop.bounds.y2],
                           crop_size=[crop.image.width, crop.image.height],
                           crop_source="native_pdf" if page.pdf_path else "page_png",
                           crop_dpi=self.dpi if page.pdf_path else None)
                bars = detect_scale_bars(crop.image)
                run["measured_tick_candidates"] = [list(bar.ticks) for bar in bars]
                ocr_options = {"validate": lambda rows, bars=bars: resolve_scale_bar(bars, rows)}
                from .drawing_ocr import DrawingOcr

                if isinstance(self.ocr, DrawingOcr) and debug is not None:
                    run["ocr"] = ocr_options["debug"] = {}
                labels = self.ocr.read_scale(
                    crop.image,
                    **ocr_options,
                )
                run["ocr_labels"] = labels
                fit = resolve_scale_bar(bars, labels)
                ratio = crop.image.width / (crop.bounds.x2 - crop.bounds.x1)
                run["crop_pixels_per_page_pixel"] = ratio
                # Return feet per ORIGINAL page pixel, independent of crop DPI.
                fits.append(
                    DrawingScale(
                        page_number=page.page_number,
                        feet_per_pixel=fit.feet_per_pixel * ratio,
                        image_width=page_width,
                        image_height=page_height,
                        pixels_per_inch=self._page_dpi(page, page_width),
                        source="auto:scale-bar:openrouter",
                        reference_ticks=tuple(
                            (crop.bounds.x1 + x / ratio, value)
                            for x, value in fit.references
                        ),
                        zero_inferred=fit.zero_inferred,
                    )
                )
                run.update(status="completed", feet_per_original_page_pixel=fits[-1].feet_per_pixel)
            except Exception as exc:  # noqa: BLE001 - retain diagnostics for each independent region
                run.update(status="failed", error=str(exc))
                errors.append(str(exc))
            finally:
                run.update(ended_at=utc_now(), duration_ms=round((perf_counter() - started) * 1000, 3))
                if crop is not None:
                    crop.image.close()
            return fits, errors, run

        with ThreadPoolExecutor(max_workers=min(len(regions), Agent3RuntimeConfig.from_env().agent3_scale_workers),
                                thread_name_prefix="scale-region") as pool:
            for region, (found, notes, run) in zip(regions, pool.map(read_region, regions)):
                fits.extend(found)
                fit_regions.extend([region] * len(found))
                errors.extend(notes)
                if debug is not None:
                    debug["runs"].append(run)
        if not fits:
            raise ValueError("Scale recognition failed: " + "; ".join(errors))
        if any(
            not math.isclose(scale.feet_per_pixel, fits[0].feet_per_pixel, rel_tol=0.02)
            for scale in fits[1:]
        ):
            raise ValueError("Detected scale regions disagree on feet per page pixel.")
        scale = fits[0]
        feet_per_inch = quantize_measurement(scale.scale_ratio_denominator(), SCALE_DECIMALS)
        # Keep the measured pixel ratio when a positive physical scale cannot
        # be represented at this precision, including PNGs without a page PPI.
        if scale.pixels_per_inch is not None and feet_per_inch:
            scale = replace(
                scale,
                feet_per_pixel=feet_per_inch / scale.pixels_per_inch,
                feet_per_inch=feet_per_inch,
            )
        return scale, fit_regions[0]

    @staticmethod
    def _page_dpi(page, width):
        if not page.pdf_path:
            return None
        from ..pdf_rendering import page_pixels_per_inch

        return page_pixels_per_inch(page.pdf_path, page.page_number - 1, width)
