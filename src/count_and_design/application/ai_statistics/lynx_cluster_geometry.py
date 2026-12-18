"""Label–box links from co-detected Label, LeaderLine, Arrowhead, and Box masks.

Chain: leader endpoint on a label → other endpoint on an arrowhead → arrow tip on a box.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from pycocotools import mask as mask_utils

from ..ai.roboflow import RoboflowServiceError


@dataclass
class LabelBoxRelation:
    label_index: int
    box_index: int | None
    status: str
    cost: float
    strategy: str
    geometry: dict[str, Any] = field(default_factory=dict)


def decode_rle(rle: dict) -> np.ndarray:
    """Decode compressed or uncompressed COCO masks in column-major order."""
    size = rle.get("size")
    counts = rle.get("counts")
    if (
        not isinstance(size, (list, tuple)) or len(size) != 2
        or any(not isinstance(value, int) or value <= 0 for value in size)
        or not isinstance(counts, (str, bytes, list))
    ):
        raise RoboflowServiceError("Invalid LYNX cluster RLE mask size/counts.")
    try:
        if isinstance(counts, list):
            if any(not isinstance(value, int) or value < 0 for value in counts):
                raise ValueError("Invalid run length")
            if sum(counts) != size[0] * size[1]:
                raise ValueError("Run lengths do not cover the mask")
            encoded = mask_utils.frPyObjects({"size": list(size), "counts": counts}, *size)
        else:
            encoded = {"size": list(size), "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
        decoded = mask_utils.decode(encoded)
    except (ValueError, TypeError, OverflowError) as exc:
        raise RoboflowServiceError("Could not decode LYNX cluster RLE mask.") from exc
    return np.asarray(decoded, dtype=np.uint8)

CLASS_BOX = "Box"
CLASS_LABEL = "Label"
CLASS_ARROW = "Arrowhead"
CLASS_LEADER = "LeaderLine"

_CLASS_ALIASES = {
    "box": CLASS_BOX,
    "label": CLASS_LABEL,
    "arrowhead": CLASS_ARROW,
    "arrow": CLASS_ARROW,
    "leaderline": CLASS_LEADER,
    "leader": CLASS_LEADER,
    "leader_line": CLASS_LEADER,
}

STRATEGY = "annotation_parts"


def associate_lynx_cluster_parts(model: dict[str, Any]) -> dict[str, Any]:
    """Associate one model export without modifying predictions or coordinates.

    IDs are zero-based positions within each retained class. prediction_index
    maps them back to model.predictions. Unknown classes and parts without
    non-empty RLE masks are excluded and reported, as they cannot form the
    mask-based geometric chain.
    """

    dimensions = model.get("image")
    if not isinstance(dimensions, dict):
        raise RoboflowServiceError("LYNX cluster model is missing image dimensions.")
    width, height = dimensions.get("width"), dimensions.get("height")
    if any(type(value) is not int or value <= 0 for value in (width, height)):
        raise RoboflowServiceError("LYNX cluster image width/height must be positive integers.")
    predictions = model.get("predictions")
    if not isinstance(predictions, list):
        raise RoboflowServiceError("LYNX cluster predictions must be a list.")
    shape = (height, width)
    parts = parts_from_export(model, shape)
    relations, summary = match_annotation_parts(parts, shape)
    retained = {part.pred_index for group in parts.values() for part in group}
    return {
        "id_convention": "zero_based_retained_prediction_order_per_class",
        "detections": {
            name: [
                {
                    "id": part.index,
                    "prediction_index": part.pred_index,
                    "xyxy": part.xyxy.tolist(),
                    "confidence": part.confidence,
                }
                for part in parts[class_name]
            ]
            for name, class_name in (
                ("labels", CLASS_LABEL), ("boxes", CLASS_BOX),
                ("arrowheads", CLASS_ARROW), ("leader_lines", CLASS_LEADER),
            )
        },
        "relations": [
            {
                "label_id": relation.label_index,
                "box_id": relation.box_index,
                "leader_id": relation.geometry.get("leader_id"),
                "arrowhead_id": relation.geometry.get("arrowhead_id"),
                "status": relation.status,
                "cost": relation.cost,
                "strategy": relation.strategy,
                "geometry": relation.geometry,
            }
            for relation in relations
        ],
        "summary": summary,
        "skipped_prediction_indices": [
            index for index in range(len(predictions)) if index not in retained
        ],
    }


@dataclass
class PartInstance:
    class_name: str
    index: int
    pred_index: int
    xyxy: np.ndarray
    confidence: float
    mask: np.ndarray

    @property
    def center(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=float)


def canonical_class(name: str) -> str | None:
    token = str(name or "").split(":", 1)[0].strip().lower().replace(" ", "").replace("-", "_")
    return _CLASS_ALIASES.get(token)


def _xyxy(pred: dict) -> np.ndarray:
    x = float(pred["x"])
    y = float(pred["y"])
    w = float(pred["width"])
    h = float(pred["height"])
    return np.array([x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0], dtype=float)


def _decode_mask(pred: dict, h: int, w: int) -> np.ndarray | None:
    rle = pred.get("rle_mask")
    if not isinstance(rle, dict):
        return None
    mask = decode_rle(rle)
    if mask.shape[0] != h or mask.shape[1] != w:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0).astype(np.uint8)
    if not np.any(mask):
        return None
    return mask


def parts_from_export(
    export: dict, image_shape: tuple[int, ...]
) -> dict[str, list[PartInstance]]:
    """Group full-image predictions by Box / Label / Arrowhead / LeaderLine."""
    h, w = int(image_shape[0]), int(image_shape[1])
    grouped: dict[str, list[PartInstance]] = {
        CLASS_BOX: [],
        CLASS_LABEL: [],
        CLASS_ARROW: [],
        CLASS_LEADER: [],
    }
    preds = export.get("predictions")
    if not isinstance(preds, list):
        return grouped
    for pred_index, pred in enumerate(preds):
        if not isinstance(pred, dict):
            continue
        class_name = canonical_class(str(pred.get("class") or ""))
        if class_name is None:
            continue
        try:
            mask = _decode_mask(pred, h, w)
            xyxy = _xyxy(pred)
            confidence = float(pred.get("confidence") or 0.0)
        except (KeyError, TypeError, ValueError, OverflowError, cv2.error) as exc:
            raise RoboflowServiceError(
                f"Invalid LYNX cluster prediction at index {pred_index}."
            ) from exc
        if mask is None:
            continue
        grouped[class_name].append(
            PartInstance(
                class_name=class_name,
                index=len(grouped[class_name]),
                pred_index=pred_index,
                xyxy=xyxy,
                confidence=confidence,
                mask=mask,
            )
        )
    return grouped


def _scaled(image_shape: tuple[int, ...], px_at_3072: float, floor: float) -> float:
    side = float(max(image_shape[:2]))
    return max(floor, side / 3072.0 * px_at_3072)


def _gap_to_rect(x: float, y: float, xyxy: np.ndarray) -> float:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    if x1 <= x <= x2 and y1 <= y <= y2:
        return 0.0
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return float(math.hypot(dx, dy))


def _mask_endpoints(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 2:
        return None
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    center = pts.mean(axis=0)
    centered = pts - center
    cov = centered.T @ centered / max(len(pts) - 1, 1)
    _vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, int(np.argmax(_vals))]
    proj = centered @ axis
    return pts[int(np.argmin(proj))], pts[int(np.argmax(proj))]


def _gap_to_mask(x: float, y: float, dist: np.ndarray) -> float:
    h, w = dist.shape[:2]
    xi = int(np.clip(round(x), 0, w - 1))
    yi = int(np.clip(round(y), 0, h - 1))
    return float(dist[yi, xi])


def _distance_map(mask: np.ndarray) -> np.ndarray:
    inv = np.where(mask > 0, 0, 1).astype(np.uint8)
    return cv2.distanceTransform(inv, cv2.DIST_L2, 3)


def _assign(cost: np.ndarray, reject: float) -> dict[int, tuple[int, float]]:
    n, m = cost.shape
    if n == 0 or m == 0:
        return {}
    rows, cols = linear_sum_assignment(cost)
    chosen: dict[int, tuple[int, float]] = {}
    for row, col in zip(rows, cols):
        value = float(cost[row, col])
        if value <= reject:
            chosen[int(row)] = (int(col), value)
    return chosen


def _boundary_anchor(xyxy: np.ndarray, toward: np.ndarray) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    dx, dy = float(toward[0]) - cx, float(toward[1]) - cy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return [cx, cy]
    candidates: list[tuple[float, float]] = []
    if abs(dx) > 1e-6:
        for x_edge in (x1, x2):
            t = (x_edge - cx) / dx
            if t > 0:
                y = cy + t * dy
                if y1 - 1 <= y <= y2 + 1:
                    candidates.append((x_edge, y))
    if abs(dy) > 1e-6:
        for y_edge in (y1, y2):
            t = (y_edge - cy) / dy
            if t > 0:
                x = cx + t * dx
                if x1 - 1 <= x <= x2 + 1:
                    candidates.append((x, y_edge))
    if not candidates:
        return [
            float(np.clip(toward[0], x1, x2)),
            float(np.clip(toward[1], y1, y2)),
        ]
    best = min(candidates, key=lambda p: (p[0] - toward[0]) ** 2 + (p[1] - toward[1]) ** 2)
    return [float(best[0]), float(best[1])]


def _compact_path(points: list[list[float]]) -> list[list[float]]:
    compact: list[list[float]] = []
    for pt in points:
        if compact and math.hypot(pt[0] - compact[-1][0], pt[1] - compact[-1][1]) < 1.5:
            compact[-1] = pt
        else:
            compact.append(pt)
    return compact


def _tip_along(mask: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return np.array([float(xs.mean()), float(ys.mean())], dtype=float)
    ux, uy = float(direction[0]) / norm, float(direction[1]) / norm
    proj = (xs.astype(np.float64) - float(origin[0])) * ux + (
        ys.astype(np.float64) - float(origin[1])
    ) * uy
    cutoff = float(np.percentile(proj, 92.0))
    far = proj >= cutoff
    if not np.any(far):
        far = proj >= float(np.max(proj)) - 1.0
    return np.array([float(xs[far].mean()), float(ys[far].mean())], dtype=float)


def match_annotation_parts(
    parts: dict[str, list[PartInstance]],
    image_shape: tuple[int, ...],
) -> tuple[list[LabelBoxRelation], dict[str, float | int]]:
    """
    One relation per label.

    A leader claims the label nearest one endpoint and the arrowhead nearest the
    other. That arrowhead's tip, continuing the leader direction, claims the box.
    """
    labels = parts.get(CLASS_LABEL, [])
    boxes = parts.get(CLASS_BOX, [])
    arrows = parts.get(CLASS_ARROW, [])
    leaders = parts.get(CLASS_LEADER, [])
    summary: dict[str, float | int] = {
        "labels": len(labels),
        "boxes": len(boxes),
        "arrowheads": len(arrows),
        "leader_lines": len(leaders),
        "matched": 0,
        "unmatched": len(labels),
    }
    if not labels:
        return [], summary

    label_reject = _scaled(image_shape, 90.0, 54.0)
    arrow_reject = _scaled(image_shape, 80.0, 48.0)
    box_reject = _scaled(image_shape, 70.0, 40.0)

    ends: list[tuple[np.ndarray, np.ndarray] | None] = [
        _mask_endpoints(leader.mask) for leader in leaders
    ]
    label_cost = np.full((len(leaders), len(labels)), 1e6, dtype=np.float64)
    arrow_cost = np.full((len(leaders), len(arrows)), 1e6, dtype=np.float64)
    label_end_of: list[np.ndarray | None] = [None] * len(leaders)
    arrow_end_of: list[np.ndarray | None] = [None] * len(leaders)
    arrow_dist = [_distance_map(arrow.mask) for arrow in arrows]

    for li, leader_ends in enumerate(ends):
        if leader_ends is None or not labels:
            continue
        end_a, end_b = leader_ends
        gap_a = min(_gap_to_rect(float(end_a[0]), float(end_a[1]), lab.xyxy) for lab in labels)
        gap_b = min(_gap_to_rect(float(end_b[0]), float(end_b[1]), lab.xyxy) for lab in labels)
        if gap_a <= gap_b:
            label_end, arrow_end = end_a, end_b
        else:
            label_end, arrow_end = end_b, end_a
        label_end_of[li] = label_end
        arrow_end_of[li] = arrow_end
        for lab_i, lab in enumerate(labels):
            label_cost[li, lab_i] = _gap_to_rect(
                float(label_end[0]), float(label_end[1]), lab.xyxy
            )
        for ar_i, _arrow in enumerate(arrows):
            arrow_cost[li, ar_i] = _gap_to_mask(
                float(arrow_end[0]), float(arrow_end[1]), arrow_dist[ar_i]
            )

    leader_to_label = _assign(label_cost, label_reject)
    leader_to_arrow = _assign(arrow_cost, arrow_reject)

    label_to_leader: dict[int, tuple[int, float]] = {}
    for leader_i, (label_i, gap) in leader_to_label.items():
        label_to_leader[label_i] = (leader_i, gap)

    arrow_to_leader: dict[int, int] = {}
    for leader_i, (arrow_i, _gap) in leader_to_arrow.items():
        arrow_to_leader[arrow_i] = leader_i

    tips: dict[int, np.ndarray] = {}
    linked_arrows: list[int] = []
    for arrow_i, leader_i in arrow_to_leader.items():
        label_end = label_end_of[leader_i]
        arrow_end = arrow_end_of[leader_i]
        if label_end is None or arrow_end is None:
            continue
        tip = _tip_along(arrows[arrow_i].mask, arrow_end, arrow_end - label_end)
        if tip is None:
            continue
        tips[arrow_i] = tip
        linked_arrows.append(arrow_i)

    box_cost = np.full((len(linked_arrows), len(boxes)), 1e6, dtype=np.float64)
    for row, arrow_i in enumerate(linked_arrows):
        tip = tips[arrow_i]
        for box_i, box in enumerate(boxes):
            box_cost[row, box_i] = _gap_to_rect(float(tip[0]), float(tip[1]), box.xyxy)
    arrow_row_to_box = _assign(box_cost, box_reject)
    arrow_to_box: dict[int, tuple[int, float]] = {}
    for row, (box_i, gap) in arrow_row_to_box.items():
        arrow_to_box[linked_arrows[row]] = (box_i, gap)

    relations: list[LabelBoxRelation] = []
    matched = 0
    for label_i, label in enumerate(labels):
        leader_hit = label_to_leader.get(label_i)
        if leader_hit is None:
            relations.append(
                LabelBoxRelation(
                    label_i,
                    None,
                    "unmatched",
                    1e6,
                    STRATEGY,
                    {"reason": "no_leader"},
                )
            )
            continue
        leader_i, label_gap = leader_hit
        arrow_hit = leader_to_arrow.get(leader_i)
        if arrow_hit is None:
            relations.append(
                LabelBoxRelation(
                    label_i,
                    None,
                    "unmatched",
                    float(label_gap),
                    STRATEGY,
                    {"reason": "no_arrowhead", "leader_id": leader_i, "label_gap_px": label_gap},
                )
            )
            continue
        arrow_i, arrow_gap = arrow_hit
        box_hit = arrow_to_box.get(arrow_i)
        if box_hit is None:
            relations.append(
                LabelBoxRelation(
                    label_i,
                    None,
                    "unmatched",
                    float(label_gap + arrow_gap),
                    STRATEGY,
                    {
                        "reason": "no_box",
                        "leader_id": leader_i,
                        "arrowhead_id": arrow_i,
                        "label_gap_px": label_gap,
                        "arrow_gap_px": arrow_gap,
                    },
                )
            )
            continue
        box_i, box_gap = box_hit
        label_end = label_end_of[leader_i]
        arrow_end = arrow_end_of[leader_i]
        tip = tips[arrow_i]
        assert label_end is not None and arrow_end is not None
        box = boxes[box_i]
        start = _boundary_anchor(label.xyxy, label_end)
        end = _boundary_anchor(box.xyxy, tip)
        path = _compact_path(
            [
                start,
                [float(label_end[0]), float(label_end[1])],
                [float(arrow_end[0]), float(arrow_end[1])],
                [float(tip[0]), float(tip[1])],
                end,
            ]
        )
        cost = float(label_gap + arrow_gap + box_gap)
        matched += 1
        relations.append(
            LabelBoxRelation(
                label_i,
                box_i,
                "matched",
                cost,
                STRATEGY,
                {
                    "path": path,
                    "leader_id": int(leaders[leader_i].index),
                    "arrowhead_id": int(arrows[arrow_i].index),
                    "leader_pred_index": int(leaders[leader_i].pred_index),
                    "arrowhead_pred_index": int(arrows[arrow_i].pred_index),
                    "label_gap_px": float(label_gap),
                    "arrow_gap_px": float(arrow_gap),
                    "box_gap_px": float(box_gap),
                    "extension_px": float(box_gap),
                    "arrow_tip_xy": [float(tip[0]), float(tip[1])],
                    "reason": "leader_to_arrowhead_to_box",
                },
            )
        )

    summary["matched"] = matched
    summary["unmatched"] = len(labels) - matched
    return relations, summary

