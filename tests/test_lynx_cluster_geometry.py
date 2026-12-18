import unittest

import cv2
import numpy as np
import pytest
from copy import deepcopy
import json
from pycocotools import mask as mask_utils

from count_and_design.application.ai.roboflow import RoboflowServiceError
from count_and_design.application.ai_statistics.lynx_cluster_recognition import (
    export_lynx_cluster_json,
    format_lynx_cluster_export,
)

from count_and_design.application.ai_statistics.lynx_cluster_geometry import (
    CLASS_ARROW,
    CLASS_BOX,
    CLASS_LABEL,
    CLASS_LEADER,
    PartInstance,
    match_annotation_parts,
    associate_lynx_cluster_parts,
    decode_rle,
)

pytestmark = pytest.mark.unit


def _part(name: str, index: int, xyxy, mask) -> PartInstance:
    return PartInstance(name, index, index, np.array(xyxy, dtype=float), 1.0, mask)


class PartsMatchTest(unittest.TestCase):
    def test_two_labels_follow_their_own_leaders(self):
        h, w = 400, 400
        label_masks = []
        box_masks = []
        arrow_masks = []
        leader_masks = []
        labels_xy = [(260, 30, 390, 70), (260, 240, 390, 280)]
        boxes_xy = [(20, 160, 45, 190), (20, 310, 45, 340)]
        arrows_xy = [(55, 165, 95, 195), (55, 305, 95, 335)]
        leaders = [((260, 50), (75, 180)), ((260, 260), (75, 320))]

        for xyxy in labels_xy:
            mask = np.zeros((h, w), np.uint8)
            x1, y1, x2, y2 = xyxy
            mask[y1:y2, x1:x2] = 1
            label_masks.append(mask)
        for xyxy in boxes_xy:
            mask = np.zeros((h, w), np.uint8)
            x1, y1, x2, y2 = xyxy
            mask[y1:y2, x1:x2] = 1
            box_masks.append(mask)
        for xyxy in arrows_xy:
            mask = np.zeros((h, w), np.uint8)
            x1, y1, x2, y2 = xyxy
            mask[y1:y2, x1:x2] = 1
            arrow_masks.append(mask)
        for start, end in leaders:
            mask = np.zeros((h, w), np.uint8)
            cv2.line(mask, start, end, 1, 3)
            leader_masks.append(mask)

        parts = {
            CLASS_LABEL: [_part(CLASS_LABEL, i, xy, label_masks[i]) for i, xy in enumerate(labels_xy)],
            CLASS_BOX: [_part(CLASS_BOX, i, xy, box_masks[i]) for i, xy in enumerate(boxes_xy)],
            CLASS_ARROW: [_part(CLASS_ARROW, i, xy, arrow_masks[i]) for i, xy in enumerate(arrows_xy)],
            CLASS_LEADER: [
                _part(CLASS_LEADER, i, [0, 0, 1, 1], leader_masks[i]) for i in range(2)
            ],
        }
        relations, summary = match_annotation_parts(parts, (h, w))
        self.assertEqual(summary["matched"], 2)
        self.assertEqual([(r.label_index, r.box_index) for r in relations], [(0, 0), (1, 1)])
        self.assertTrue(all(r.status == "matched" for r in relations))
        self.assertEqual(relations[0].geometry["arrowhead_id"], 0)
        self.assertEqual(relations[1].geometry["arrowhead_id"], 1)


def _prediction(name, mask):
    ys, xs = np.nonzero(mask)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    rle = mask_utils.encode(np.asfortranarray(mask))
    rle["counts"] = rle["counts"].decode("ascii")
    return {
        "class": name, "x": (x1 + x2) / 2, "y": (y1 + y2) / 2,
        "width": x2 - x1, "height": y2 - y1, "confidence": 0.9,
        "rle_mask": rle,
    }


def _model():
    # A single rightward annotation, with zero-distance joins between all parts.
    masks = [np.zeros((100, 400), dtype=np.uint8) for _ in range(4)]
    masks[0][40:60, 10:40] = 1
    masks[1][49:52, 40:201] = 1
    cv2.fillPoly(masks[2], [np.array([[195, 44], [210, 50], [195, 56]])], 1)
    masks[3][40:60, 210:230] = 1
    return {
        "image": {"width": 400, "height": 100},
        "predictions": [
            _prediction(name, mask) for name, mask in zip(
                ["Label: description", "LeaderLine", "Arrowhead", "Box"], masks,
            )
        ],
    }


def test_recognizer_associates_rle_masks_without_mutating_raw_output():
    """Association exposes relations while retaining the source predictions."""
    model = _model()
    original = deepcopy(model)
    output = associate_lynx_cluster_parts(model)
    assert model == original
    assert output["summary"]["matched"] == 1
    relation = output["relations"][0]
    assert (relation["label_id"], relation["box_id"], relation["leader_id"], relation["arrowhead_id"]) == (0, 0, 0, 0)
    assert relation["status"] == "matched"
    assert relation["geometry"]["leader_pred_index"] == 1
    assert relation["geometry"]["arrowhead_pred_index"] == 2
    assert len(relation["geometry"]["path"]) >= 2
    assert relation["geometry"]["arrow_tip_xy"][0] > 200
    assert output["detections"]["boxes"][0]["prediction_index"] == 3
    assert output["skipped_prediction_indices"] == []


@pytest.mark.parametrize("missing,reason", [
    ("LeaderLine", "no_leader"), ("Arrowhead", "no_arrowhead"), ("Box", "no_box"),
])
def test_missing_chain_parts_keep_label_as_unmatched(missing, reason):
    """Incomplete chains remain explicit instead of guessing a nearby connection."""
    model = _model()
    model["predictions"] = [pred for pred in model["predictions"] if pred["class"] != missing]
    output = associate_lynx_cluster_parts(model)
    assert output["summary"]["unmatched"] == 1
    assert output["summary"]["matched"] == 0
    assert output["relations"][0]["box_id"] is None
    assert output["relations"][0]["geometry"]["reason"] == reason


def test_distant_box_is_rejected():
    """A box beyond the original threshold cannot be linked just because it is the only one."""
    model = _model()
    mask = np.zeros((100, 400), dtype=np.uint8)
    mask[40:60, 350:370] = 1
    model["predictions"][-1] = _prediction("Box", mask)
    assert associate_lynx_cluster_parts(model)["relations"][0]["geometry"]["reason"] == "no_box"


def test_box_assignment_is_unique():
    """Two complete label chains cannot both claim the same box."""
    model = _model()
    extra = deepcopy(model["predictions"][:3])
    for prediction in extra:
        prediction["y"] += 25
        mask = decode_rle(prediction["rle_mask"])
        prediction["rle_mask"] = _prediction("unused", np.roll(mask, 25, axis=0))["rle_mask"]
    model["predictions"].extend(extra)
    output = associate_lynx_cluster_parts(model)
    assert output["summary"]["matched"] == 1
    assert output["summary"]["unmatched"] == 1
    assert sum(relation["box_id"] == 0 for relation in output["relations"]) == 1


def test_unsupported_and_maskless_predictions_are_reported_with_stable_indices():
    """Skipped detections must remain traceable and cannot shift original prediction indices."""
    model = _model()
    model["predictions"].insert(0, {"class": "Other"})
    maskless = deepcopy(model["predictions"][1])
    del maskless["rle_mask"]
    model["predictions"].append(maskless)
    output = associate_lynx_cluster_parts(model)
    assert output["skipped_prediction_indices"] == [0, 5]
    assert output["detections"]["labels"][0]["prediction_index"] == 1
    assert output["summary"]["matched"] == 1


def test_uncompressed_rle_uses_coco_column_order():
    """COCO run lengths alternate background/foreground in Fortran order."""
    result = decode_rle({"size": [2, 3], "counts": [1, 2, 2, 1]})
    np.testing.assert_array_equal(result, [[0, 1, 0], [1, 0, 1]])


def test_low_resolution_masks_are_resized_in_model_coordinate_space():
    """A smaller mask remains aligned with bounding boxes in model.image space."""
    model = _model()
    for prediction in model["predictions"]:
        mask = decode_rle(prediction["rle_mask"])
        small = cv2.resize(mask, (200, 50), interpolation=cv2.INTER_NEAREST)
        prediction["rle_mask"] = _prediction("unused", small)["rle_mask"]
    output = associate_lynx_cluster_parts(model)
    assert output["summary"]["matched"] == 1
    assert output["relations"][0]["geometry"]["arrow_tip_xy"][0] > 200


def test_single_pixel_leader_is_unmatched_without_crashing():
    model = _model()
    mask = np.zeros((100, 400), dtype=np.uint8)
    mask[50, 40] = 1
    model["predictions"][1] = _prediction("LeaderLine", mask)
    output = associate_lynx_cluster_parts(model)
    assert output["relations"][0]["geometry"]["reason"] == "no_leader"


@pytest.mark.parametrize("rle", [
    {"size": [2, 3], "counts": [1, 1]},
    {"size": [0, 3], "counts": [0]},
    {"size": [2, 3], "counts": [-1, 7]},
    {"size": [2, 3], "counts": None},
])
def test_invalid_rle_fails_as_service_error(rle):
    with pytest.raises(RoboflowServiceError):
        decode_rle(rle)


@pytest.mark.parametrize("dimensions", [
    {"width": 0, "height": 100}, {"width": 100}, {"width": "400", "height": 100},
])
def test_invalid_coordinate_dimensions_fail_explicitly(dimensions):
    with pytest.raises(RoboflowServiceError, match="positive integers"):
        associate_lynx_cluster_parts({"image": dimensions, "predictions": []})


def test_json_export_matches_public_schema_and_preserves_geometry(tmp_path):
    """Export real associations with exact public fields and no internal data."""
    result = associate_lynx_cluster_parts(_model())
    original = deepcopy(result)
    result["model"] = {"private_debug_data": "excluded"}
    result["relations"][0]["cost"] = 29.85393258426967
    result["relations"][0]["geometry"]["reason"] = "关联成功"
    path = export_lynx_cluster_json(result, tmp_path / "nested" / "cluster.json")
    exported = json.loads(path.read_text(encoding="utf-8"))
    assert set(exported) == {"detections", "relations"}
    assert set(exported["detections"]) == {"labels", "boxes"}
    for name in ("labels", "boxes"):
        assert exported["detections"][name] == [
            {"id": item["id"], "xyxy": item["xyxy"], "conf": item["confidence"]}
            for item in original["detections"][name]
        ]
    assert set(exported["relations"][0]) == {
        "label_id", "box_id", "leader_id", "arrowhead_id", "status", "cost", "strategy", "geometry",
    }
    assert exported["relations"] == result["relations"]
    assert exported["relations"][0]["cost"] == 29.85393258426967
    assert "关联成功" in path.read_text(encoding="utf-8")
    exported["relations"][0]["geometry"]["path"][0][0] = -1
    assert result["relations"][0]["geometry"]["path"][0][0] >= 0
    assert result["detections"] == original["detections"]


def test_export_keeps_unmatched_relation_and_null_ids():
    model = _model()
    model["predictions"] = model["predictions"][:1]
    result = associate_lynx_cluster_parts(model)
    exported = format_lynx_cluster_export(result)
    relation = exported["relations"][0]
    assert relation["status"] == "unmatched"
    assert relation["box_id"] is None
    assert relation["leader_id"] is None
    assert relation["arrowhead_id"] is None
    assert relation["geometry"]["reason"] == "no_leader"
    assert exported["detections"]["boxes"] == []
    relation["geometry"]["reason"] = "changed"
    assert result["relations"][0]["geometry"]["reason"] == "no_leader"


def test_empty_export_has_all_required_arrays():
    result = associate_lynx_cluster_parts({
        "image": {"width": 100, "height": 100}, "predictions": [],
    })
    assert format_lynx_cluster_export(result) == {
        "detections": {"labels": [], "boxes": []}, "relations": [],
    }
