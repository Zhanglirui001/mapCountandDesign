import math
from dataclasses import replace
from io import BytesIO

from PIL import Image
import pytest

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    ReviewedTree,
    RowDraft,
    SourceReference,
    TrackerQuantity,
)
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import (
    CabSegment,
    LynxPageEvidence,
    MatchedBox,
)
from count_and_design.application.ai_statistics.element_recognition.cab_network import (
    CabNetwork,
    box_center,
    cluster_boxes,
    deduplicate_boxes,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput,
    ElementPageResult,
    ElementDetection,
    ElementRecognitionRequest,
    ElementRecognitionResult,
    NodeStringTableRow,
    PanelOrientation,
    TrackerDefinition,
)
from count_and_design.application.ai_statistics.element_recognition.lynx_service import (
    prepare_lynx_page,
    remeasure_lynx_inv,
)
from count_and_design.application.ai_statistics.element_recognition.service import (
    recalculate_agent2_geometry,
    replace_table_rows_and_recalculate,
)
from count_and_design.models.drawing_scale import DrawingScale

pytestmark = pytest.mark.unit


def test_path_counts_every_segment_including_opposite_directions():
    segments = (
        CabSegment((0, 0), (100, 0)),
        CabSegment((100, 0), (100, 80)),
        CabSegment((100, 80), (60, 80)),
    )
    graph = CabNetwork(segments, [(0, 0), (60, 80)], tolerance=0.01)
    path = graph.path((0, 0), (60, 80))
    assert path.length == pytest.approx(220)
    assert path.horizontal == pytest.approx(140)
    assert path.vertical == pytest.approx(80)


def test_crossing_and_overlapping_samples_form_one_network_without_double_length():
    graph = CabNetwork(
        (
            CabSegment((0, 0), (100, 0)),
            CabSegment((50, 0), (150, 0)),
            CabSegment((75, -20), (75, 20)),
        ),
        [(0, 0), (75, 20)],
        tolerance=0.01,
    )
    assert graph.path((0, 0), (75, 20)).length == pytest.approx(95)


def test_disconnected_paths_do_not_use_straight_line_distance():
    graph = CabNetwork(
        (CabSegment((0, 0), (20, 0)), CabSegment((21, 5), (40, 5))),
        [(0, 0), (40, 5)],
        tolerance=0.01,
    )
    assert graph.path((0, 0), (40, 5)) is None


def test_cluster_split_keeps_distant_single_box_and_deduplicates_overlapping_regions():
    boxes = (
        MatchedBox("a", BoundingBox(9, -1, 11, 1)),
        MatchedBox("b", BoundingBox(19, -1, 21, 1)),
        MatchedBox("far", BoundingBox(899, -1, 901, 1)),
    )
    duplicate = replace(boxes[0], box_id="a-copy", confidence=0.5)
    boxes = deduplicate_boxes((*boxes, duplicate))
    assert len(boxes) == 3
    graph = CabNetwork(
        (CabSegment((0, 0), (1000, 0)),),
        [box_center(box.bbox) for box in boxes],
        tolerance=0.01,
    )
    groups = cluster_boxes(
        boxes, (BoundingBox(0, -10, 1000, 10), BoundingBox(0, -10, 50, 10)), graph
    )
    assert [len(group) for group in groups] == [2, 1]


def test_nearby_but_disconnected_boxes_remain_separate_clusters():
    boxes = (
        MatchedBox("a", BoundingBox(9, -1, 11, 1)),
        MatchedBox("b", BoundingBox(9, 4, 11, 6)),
    )
    graph = CabNetwork(
        (CabSegment((0, 0), (20, 0)), CabSegment((0, 5), (20, 5))),
        [box_center(box.bbox) for box in boxes],
        tolerance=0.01,
    )
    assert len(cluster_boxes(boxes, (), graph)) == 2


def _page_and_node(tracker_x=(10, 30, 50, 70)):
    bbox = BoundingBox(0, 0, 80, 100)
    node = NodeDraft(
        "INV1-LBD1",
        recognition_id="p1:node:1",
        source=SourceReference(page_number=1, bbox=bbox),
        panel_orientation="P-N",
        ocr_string_count=4,
        has_ocr_string_count=True,
        rows=tuple(
            RowDraft(f"Row{i + 1}", recognition_id=f"row:{i + 1}") for i in range(4)
        ),
    )
    trackers = tuple(
        ElementDetection(
            f"t:{i}",
            "Tracker",
            1.0,
            BoundingBox(x - 4, 10, x + 4, 40),
            1,
            parent_id=node.recognition_id,
        )
        for i, x in enumerate(tracker_x)
    )
    page = ElementPageResult(1, "INV1", 300, 200, detections=trackers)
    return page, InvDraft("INV1", page=1, nodes=(node,))


def _measure(page, inv, segments, scale):
    evidence = LynxPageEvidence(
        1,
        300,
        200,
        boxes=(MatchedBox("one", BoundingBox(196, -4, 204, 4), label="INV1 LBD1"),),
        cluster_regions=(BoundingBox(190, -10, 210, 10),),
        cab_segments=segments,
        scale=scale,
    )
    return prepare_lynx_page(page, inv, evidence, (TrackerDefinition("1-STR", 1),))


def test_cab_stops_at_projection_and_inv_rtr_uses_median_pitch():
    page, inv = _page_and_node()
    original_node = inv.nodes[0]
    additional_nodes = []
    additional_trackers = []
    # One more 20 px sample, one bad 6 px sample and one single-Row LBD.
    for index, columns in enumerate(((10, 30, 50), (10, 16, 22), (10,)), start=2):
        node_id = f"p1:node:{index}"
        top = index * 35
        additional_nodes.append(NodeDraft(
            f"INV1-LBD{index}", recognition_id=node_id,
            source=SourceReference(page_number=1, bbox=BoundingBox(0, top, 80, top + 34)),
        ))
        additional_trackers.extend(
            ElementDetection(
                f"{node_id}:tracker:{x}", "Tracker", 1.0,
                BoundingBox(x - 4, top + 2, x + 4, top + 32), 1, parent_id=node_id,
            )
            for x in columns
        )
    page = replace(page, detections=(*page.detections, *additional_trackers))
    inv = replace(inv, nodes=(original_node, *additional_nodes))
    definitions = (TrackerDefinition("1-STR", 1),)
    evidence = LynxPageEvidence(
        1, 300, 200,
        boxes=(MatchedBox("one", BoundingBox(196, 51, 204, 59), label=original_node.name),),
        cab_segments=(CabSegment((0, 50), (200, 50)),),
        scale=DrawingScale(1, 0.5, 300, 200),
    )

    debug = {}
    page, measured, scale = prepare_lynx_page(page, inv, evidence, definitions, debug=debug)
    assert debug["processing"]["measurement_end"] == "box_cab_projection"
    first = measured.nodes[0]
    # A previously reviewed route still measures to its endpoint on the CAB.
    manual = replace(measured, nodes=(replace(first, manual_fields=("cab_path",)), *measured.nodes[1:]))
    for result in (
        measured,
        remeasure_lynx_inv(measured, page, scale, definitions),
        remeasure_lynx_inv(manual, page, scale, definitions),
    ):
        node = result.nodes[0]
        assert node.cab_path[-1] == (200, 50)
        assert result.clusters[0].boxes[0].cab_match == (200, 50)
        assert node.total_horizontal_cab_length == "65ft"
        assert node.total_vertical_cab_length == "0ft"
        assert node.total_cab_length == "65ft"
        assert result.rtr_distance_ft == 10
        assert node.rows_crossed == 6.5


@pytest.mark.regression
def test_agent2_tracker_recalculation_reuses_lynx_cab_evidence():
    page, inv = _page_and_node()
    node = replace(inv.nodes[0], ocr_string_count=8)
    inv = replace(inv, nodes=(node,))
    page = replace(page, detections=(
        ElementDetection(node.recognition_id, "Node", 1.0, node.source.bbox, 1),
        *page.detections,
    ))
    evidence = LynxPageEvidence(
        1, 300, 200,
        boxes=(MatchedBox("one", BoundingBox(196, -4, 204, 4), label="INV1 LBD1"),),
        cab_segments=(CabSegment((0, 50), (200, 50)), CabSegment((200, 50), (200, 0))),
        scale=DrawingScale(1, 0.5, 300, 200),
    )
    page, inv, scale = prepare_lynx_page(page, inv, evidence, (TrackerDefinition("2-STR", 2),))
    result = ElementRecognitionResult(
        ReviewedTree(project_type="LYNX", invs=(inv,), page_scales=(scale,)), pages=(page,)
    )

    updated = recalculate_agent2_geometry(
        result, (TrackerDefinition("1-STR", 1), TrackerDefinition("3-STR", 3)),
        PanelOrientation.POSITIVE_SOUTH, rebuild_trackers=True,
    )

    before, after = inv.nodes[0], updated.reviewed_tree.invs[0].nodes[0]
    assert sorted(entry.rackings for row in before.rows for entry in row.racking_entries) == ["2 N"] * 4
    assert sorted(entry.rackings for row in after.rows for entry in row.racking_entries) == ["1 P"] * 2 + ["3 P"] * 2
    assert after.tracker_counts == (TrackerQuantity("1-STR", 2), TrackerQuantity("3-STR", 2))
    assert after.cab_path == before.cab_path
    assert after.associated_box_id == before.associated_box_id
    assert updated.pages[0].cab_segments == page.cab_segments


@pytest.mark.parametrize("has_cab_route", [True, False])
def test_lynx_table_apply_checks_balance_after_cab_remeasurement(has_cab_route):
    page, inv = _page_and_node()
    node = replace(inv.nodes[0], tracker_counts=(TrackerQuantity("1-STR", 4),))
    table_row = NodeStringTableRow(node.name, 4)
    page = replace(
        page,
        detections=(
            ElementDetection(node.recognition_id, "Node", 1.0, node.source.bbox, 1),
            *page.detections,
        ),
        table_rows=(table_row,),
    )
    segments = (CabSegment((0, 0), (200, 0)),) if has_cab_route else ()
    page, inv, scale = _measure(
        page, replace(inv, nodes=(node,)), segments, DrawingScale(1, 0.5, 300, 200)
    )
    request = ElementRecognitionRequest(
        pages=(ArrayLayoutPageInput(1, b""),),
        tracker_definitions=(TrackerDefinition("1-STR", 1),),
        project_type="LYNX Plus Cluster",
    )
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(project_type="LYNX", invs=(inv,), page_scales=(scale,)),
        pages=(page,),
    )
    balance_code = "tracker_string_balance_failed"

    updated = replace_table_rows_and_recalculate(result, request, 1, (table_row,))
    rebuilt = updated.reviewed_tree.invs[0].nodes[0]
    assert rebuilt.ocr_string_count == 4
    assert rebuilt.tracker_counts == node.tracker_counts
    assert len(rebuilt.rows) == 4
    assert all(bool(row.racking_entries) == has_cab_route for row in rebuilt.rows)
    assert not any(issue.code == balance_code for issue in updated.all_issues)
    assert balance_code not in rebuilt.issues
    assert any(issue.code == "cab_path_unreachable" for issue in updated.all_issues) == (
        not has_cab_route
    )

    invalid = replace_table_rows_and_recalculate(
        updated, request, 1, (replace(table_row, string_number=3),)
    )
    assert any(issue.code == balance_code for issue in invalid.all_issues)

    repaired = replace_table_rows_and_recalculate(invalid, request, 1, (table_row,))
    assert not any(issue.code == balance_code for issue in repaired.all_issues)


def test_special_row_counts_from_the_internal_transition_even_if_box_is_on_the_other_side():
    page, inv = _page_and_node()
    segments = (
        CabSegment((3, 50), (30, 50)),
        CabSegment((30, 50), (30, -20)),
        CabSegment((30, -20), (3, -20)),
    )
    evidence = LynxPageEvidence(
        1, 300, 200,
        boxes=(MatchedBox("one", BoundingBox(0, -24, 8, -16), label="INV1 LBD1"),),
        cluster_regions=(BoundingBox(0, -30, 20, 0),),
        cab_segments=segments,
        scale=DrawingScale(1, 0.5, 300, 200),
    )
    page, inv, _ = prepare_lynx_page(page, inv, evidence, (TrackerDefinition("1-STR", 1),))
    node = inv.nodes[0]
    assert node.cab_internal_path == ((10, 50), (30, 50))
    assert node.cab_path[0] == (30, 50)
    assert node.special_row == 3
    assert node.total_cab_length == "48ft"
    assert node.total_horizontal_cab_length == "13ft"
    assert node.total_vertical_cab_length == "35ft"
    assert node.associated_box == "Cluster1/Box1"
    assert not any(issue.code == "cab_special_row_unaligned" for issue in page.issues)


def test_cluster_frame_uses_the_expanded_detection_region():
    page, inv = _page_and_node()
    segments = (
        CabSegment((0, 50), (20, 50)),
        CabSegment((20, 50), (20, 0)),
        CabSegment((20, 0), (200, 0)),
    )
    page, inv, _ = _measure(page, inv, segments, DrawingScale(1, 0.5, 300, 200))
    cluster = inv.clusters[0]
    assert cluster.source.bbox == BoundingBox(190, -10, 210, 10)
    cluster_detection = next(d for d in page.detections if d.kind == "Cluster")
    assert cluster_detection.bbox == cluster.source.bbox


def test_cluster_frame_falls_back_to_visible_boxes_without_regions():
    page, inv = _page_and_node()
    segments = (
        CabSegment((0, 50), (20, 50)),
        CabSegment((20, 50), (20, 0)),
        CabSegment((20, 0), (200, 0)),
    )
    evidence = LynxPageEvidence(
        1,
        300,
        200,
        boxes=(MatchedBox("one", BoundingBox(196, -4, 204, 4), label="INV1 LBD1"),),
        cab_segments=segments,
        scale=DrawingScale(1, 0.5, 300, 200),
    )
    page, inv, _ = prepare_lynx_page(
        page, inv, evidence, (TrackerDefinition("1-STR", 1),)
    )
    assert inv.clusters[0].source.bbox == BoundingBox(196, -4, 204, 4)
    cluster_detection = next(d for d in page.detections if d.kind == "Cluster")
    assert cluster_detection.bbox == inv.clusters[0].source.bbox


def test_scale_without_page_size_reports_ppi_issue_and_keeps_lengths():
    """没有 PDF 页面尺寸时：报 page_ppi_missing，但仍按尺条测长度。"""

    page, inv = _page_and_node()
    segments = (
        CabSegment((0, 50), (20, 50)),
        CabSegment((20, 50), (20, 0)),
        CabSegment((20, 0), (200, 0)),
    )
    page, inv, scale = _measure(
        page,
        inv,
        segments,
        DrawingScale(1, 0.5, 300, 200),
    )

    assert scale is not None
    assert scale.pixels_per_inch is None
    codes = {issue.code for issue in page.issues}
    assert "page_ppi_missing" in codes
    assert "page_scale_missing" not in codes
    assert inv.nodes[0].total_cab_length == "65ft"
    assert inv.nodes[0].cab_status == "auto"


def test_measured_lengths_and_rows_crossed_keep_two_decimals():
    """测量长度与 Rows Crossed 必须按 2 位小数进入共享树，而不是原始浮点。

    **1. 目的 / 保护的约定**
    保护 ``application/ai_statistics/element_recognition/lynx_service.py`` 的测量输出口径：
    CAB 三项长度以英尺长度表达式、``rows_crossed`` 以数值写入 Node，
    统一按 2 位小数（四舍五入）取值。

    **2. 必要性（出错时的后果）**
    这些值直接进入 CAB 复核面板与统计明细。若保留 ``str(float)`` 的全精度，界面会出现
    ``56.66666666666667ft``、``17.142857142857142`` 这类读数，用户无法核对，人工回填时还会
    把噪声当作真实精度；长度表达式也更长，容易在导出表格里被截断。

    **3. 回归背景**
    回归用例，锁定本次“取整到 2 位小数”的修复：此前 ``_feet`` 只把 12 位有效数字去掉科学
    计数法，``rows_crossed`` 则是裸除法结果，二者都没有小数位上限。

    **4. 与其他测试的关系**
    ``tests/test_agent3_lynx_ui.py`` 覆盖面板显示与保存时的取整比较；
    ``tests/test_measurement_precision.py`` 覆盖取整函数本身与统计明细列。本用例在服务层
    确认测量结果已经取整，是下游显示的上游保护。

    **5. 何时更新或删除**
    - 更新：显示精度（``MEASUREMENT_DECIMALS``）调整时同步修改期望字符串。
    - 删除：仅当测量值改由导出阶段取整、共享树保留全精度时；删除前要确认界面仍有小数位上限。
    """
    from count_and_design.application.ai_statistics.element_recognition.lynx_service import (
        remeasure_lynx_inv,
    )

    page, inv = _page_and_node(tracker_x=(10, 17, 24, 31))
    # 169 px from the last Row toward the Box, then 50 px up, at 1/3 ft per pixel.
    segments = (
        CabSegment((0, 50), (200, 50)),
        CabSegment((200, 50), (200, 0)),
    )
    page, inv, scale = _measure(page, inv, segments, DrawingScale(1, 1 / 3, 300, 200))

    node = inv.nodes[0]
    assert node.total_cab_length == "73ft"
    assert node.total_horizontal_cab_length == "56.33ft"
    assert node.total_vertical_cab_length == "16.67ft"
    # 169 px of travel across a 7 px row pitch.
    assert node.rows_crossed == 24.14
    assert inv.rtr_distance_ft == pytest.approx(7 / 3)

    measured = remeasure_lynx_inv(inv, page, scale, (TrackerDefinition("1-STR", 1),))
    assert measured.nodes[0].total_cab_length == "73ft"
    assert measured.nodes[0].rows_crossed == 24.14
    assert measured.rtr_distance_ft == inv.rtr_distance_ft


def test_total_cab_length_is_the_sum_of_the_rounded_directions():
    """总长必须等于取整后的横向与纵向之和，而不是各自取整后相差 0.01ft。

    **1. 目的 / 保护的约定**
    保护 ``lynx_service._cab_length_expressions``：横向、纵向各自先按显示精度取整，
    ``total_cab_length`` 再由这两个取整值相加得到，三个字符串在字面值上严格相等。

    **2. 必要性（出错时的后果）**
    三个量分别对原始浮点取整时，界面上会出现 ``total 17.01ft`` 而横向加纵向显示
    ``12ft + 5ft = 17ft`` 的情况；用户无法判断哪个值可信，Agent4 也会收到自相矛盾
    的长度。靠保存时容差放行只会把误差留在数据里。

    **3. 回归背景**
    回归用例：此前 ``total`` 由 ``path.length`` 独立取整，横向/纵向各自独立取整；
    本次改为在取值时先取整分项、再由分项求和。

    **4. 与其他测试的关系**
    ``tests/test_agent3_lynx_ui.py::test_cab_editor_requires_lengths_to_sum_without_rounding_slack``
    在界面侧确认不一致输入仍被拒绝；``test_measured_lengths_and_rows_crossed_keep_two_decimals``
    覆盖常规两位小数。本用例只覆盖“独立取整会差一个显示单位”的几何。

    **5. 何时更新或删除**
    - 更新：显示精度或长度求和口径变化时同步修改期望字符串。
    - 删除：仅当 CAB 总长不再由横向/纵向推导时。
    """
    from count_and_design.application.ai_statistics.element_recognition.lynx_service import (
        remeasure_lynx_inv,
    )

    page, inv = _page_and_node()
    segments = (
        CabSegment((0, 50), (200, 50)),
        CabSegment((200, 50), (200, 0)),
    )
    page, inv, scale = _measure(
        page, inv, segments, DrawingScale(1, 0.10003, 300, 200)
    )

    node = inv.nodes[0]
    # 130 px * 0.10003 = 13.0039 ft and 50 px * 0.10003 = 5.0015 ft.
    # The two displayed directions sum to 18 ft, while raw total rounds to 18.01 ft.
    assert node.total_horizontal_cab_length == "13ft"
    assert node.total_vertical_cab_length == "5ft"
    assert node.total_cab_length == "18ft"

    measured = remeasure_lynx_inv(inv, page, scale, (TrackerDefinition("1-STR", 1),))
    assert measured.nodes[0].total_cab_length == "18ft"


def test_lynx_special_row_outside_legacy_alignment_tolerance_requires_review():
    page, inv = _page_and_node()
    segments = (
        CabSegment((5, 50), (40, 50)),
        CabSegment((40, 50), (40, -20)),
        CabSegment((40, -20), (200, -20)),
        CabSegment((200, -20), (200, 0)),
    )
    page, inv, _ = _measure(page, inv, segments, DrawingScale(1, 0.5, 300, 200))

    assert inv.nodes[0].cab_path[0] == (30, 50)
    assert any(issue.code == "cab_special_row_unaligned" for issue in page.issues)


def test_missing_scale_retains_path_but_never_invents_zero_length():
    page, inv = _page_and_node()
    evidence = LynxPageEvidence(
        1,
        300,
        200,
        boxes=(MatchedBox("one", BoundingBox(196, 46, 204, 54), label="INV1-LBD1"),),
        cab_segments=(CabSegment((-10, 50), (200, 50)),),
    )
    page, inv, _ = prepare_lynx_page(
        page, inv, evidence, (TrackerDefinition("1-STR", 1),)
    )
    assert inv.nodes[0].cab_path
    assert inv.nodes[0].total_cab_length == ""
    assert "page_scale_missing" in {issue.code for issue in page.issues}


@pytest.mark.parametrize("gap, status", [(1.5, "auto"), (6, "unreachable")])
def test_initial_and_remeasured_paths_share_page_pixel_tolerance(gap, status):
    from count_and_design.application.ai_statistics.element_recognition.lynx_service import remeasure_lynx_inv

    page, inv = _page_and_node()
    evidence = LynxPageEvidence(
        1, 300, 200,
        boxes=(MatchedBox("one", BoundingBox(116 + gap, 96, 124 + gap, 104), label="INV1-LBD1"),),
        cluster_regions=(BoundingBox(110, 90, 135, 110),),
        cab_segments=(CabSegment((-10, 50), (120, 50)),
                      CabSegment((120 + gap, 50), (120 + gap, 100))),
        scale=DrawingScale(1, .5, 300, 200),
    )
    definitions = (TrackerDefinition("1-STR", 1),)
    page, inv, scale = prepare_lynx_page(page, inv, evidence, definitions)
    assert inv.nodes[0].cab_status == status
    measured = remeasure_lynx_inv(inv, page, scale, definitions)
    assert measured.nodes[0].cab_status == status
    assert measured.nodes[0].total_cab_length == inv.nodes[0].total_cab_length


def test_manual_length_is_not_overwritten_by_remeasurement():
    page, inv = _page_and_node()
    inv = replace(
        inv,
        nodes=(
            replace(
                inv.nodes[0],
                total_cab_length="321ft",
                manual_fields=("total_cab_length",),
            ),
        ),
    )
    evidence = LynxPageEvidence(
        1,
        300,
        200,
        boxes=(MatchedBox("one", BoundingBox(196, 46, 204, 54), label="INV1-LBD1"),),
        cab_segments=(CabSegment((-10, 50), (200, 50)),),
        scale=DrawingScale(1, 0.5),
    )
    _, inv, _ = prepare_lynx_page(page, inv, evidence, (TrackerDefinition("1-STR", 1),))
    assert inv.nodes[0].total_cab_length == "321ft"


def test_wrong_page_coordinate_scale_is_not_used():
    page, inv = _page_and_node()
    evidence = LynxPageEvidence(1, 300, 200, scale=DrawingScale(1, 0.5, 600, 400))
    page, inv, scale = prepare_lynx_page(
        page, inv, evidence, (TrackerDefinition("1-STR", 1),)
    )
    assert scale is None
    assert "page_scale_coordinates_mismatch" in {issue.code for issue in page.issues}


def test_tiled_detector_restores_tile_coordinates_without_remote_calls():
    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai_statistics.element_recognition.contracts import ArrayLayoutPageInput
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        CompositeLynxPageProvider,
        TiledCabDetector,
    )

    class Detector:
        def detect(self, image):
            return [
                DetectionResult(
                    label="CAB", confidence=1.0, box=BoundingBox(1, 5, 20, 7)
                )
            ]

    stream = BytesIO()
    Image.new("RGB", (200, 100), "white").save(stream, format="PNG")
    # Gap completion, seed retention and network grouping are disabled here:
    # this test only checks that tile coordinates are restored.
    detector = TiledCabDetector(
        "unused.onnx", columns=2, rows=1, detector=Detector(),
        gap_bodies=0.0,
    )
    provider = CompositeLynxPageProvider(cab=detector)
    updates = []
    provider.on_step = updates.append
    try:
        segments = provider.recognize(ArrayLayoutPageInput(1, stream.getvalue())).cab_segments
    finally:
        provider.close()
    assert len(segments) == 2
    assert segments[0].start == (1, 6)
    assert segments[1].start[0] > 90
    cab_updates = [update for update in updates if update.step == "cab_detection"]
    assert [update.status for update in cab_updates] == ["running", "progress", "progress", "completed"]
    assert [update.fraction for update in cab_updates[1:-1]] == [1 / 3, 2 / 3]


def test_complete_provider_is_called_once_and_request_scale_reaches_pipeline(
    monkeypatch,
):
    from types import SimpleNamespace
    from count_and_design.application.ai_statistics.element_recognition.service import (
        Agent3ElementRecognizer,
    )
    from count_and_design.application.ai_statistics.element_recognition.contracts import (
        ArrayLayoutPageInput,
        ElementRecognitionRequest,
    )

    page, inv = _page_and_node()

    class Provider:
        calls = 0

        def recognize(self, source):
            self.calls += 1
            return LynxPageEvidence(
                1,
                300,
                200,
                boxes=(
                    MatchedBox("one", BoundingBox(196, 46, 204, 54), label="INV1-LBD1"),
                ),
                cluster_regions=(BoundingBox(190, 40, 210, 60),),
                cab_segments=(CabSegment((-10, 50), (200, 50)),),
            )

    provider = Provider()
    recognizer = Agent3ElementRecognizer(
        yolo=SimpleNamespace(),
        table_recognizer=SimpleNamespace(recognize=lambda _image: None),
        lynx_provider=provider,
        page_workers=1,
    )
    monkeypatch.setattr(
        recognizer, "_recognize_page", lambda *args, **kwargs: (page, inv, "LBD", {})
    )
    stream = BytesIO()
    Image.new("RGB", (300, 200), "white").save(stream, format="PNG")
    request = ElementRecognitionRequest(
        (ArrayLayoutPageInput(1, stream.getvalue()),),
        (TrackerDefinition("1-STR", 1),),
        project_type="LYNX Plus Cluster",
        page_scales=(DrawingScale(1, 0.5),),
    )
    result = recognizer.recognize(request)
    assert provider.calls == 1

    assert result.reviewed_tree.invs[0].nodes[0].total_cab_length == "65ft"
    assert result.reviewed_tree.page_scales == (DrawingScale(1, 0.5),)
    ibex = recognizer.recognize(replace(request, project_type="Harness or IBEX", eor="EVS"))
    assert ibex.reviewed_tree.project_type == "IBEX"
    assert provider.calls == 1
    bad_scale = DrawingScale(1, 0.5, 600, 400)
    invalid = recognizer.recognize(replace(request, page_scales=(bad_scale,)))
    assert invalid.reviewed_tree.page_scales == ()
    assert invalid.reviewed_tree.invs[0].nodes[0].total_cab_length == ""


def test_agent3_lynx_strings_round_trip_to_agent4_layout_rows() -> None:
    """Agent3 ``60ft`` CAB strings must serialize through Agent4 and layout validation."""

    from count_and_design.application.ai_statistics.validation import (
        Agent4ValidationService,
        element_review_to_validation_payload,
        reviewed_tree_to_validation_payload,
    )
    from count_and_design.application.ai_statistics.validation.lynx_plus_layout_mock import (
        lynx_plus_layout_rows_from_tree,
    )
    from count_and_design.application.ai_statistics.element_recognition.contracts import (
        ElementRecognitionResult,
    )
    from count_and_design.application.ai_statistics.models import ReviewedTree

    tree = ReviewedTree(
        project_type="LYNX",
        invs=(
            InvDraft(
                name="INV1",
                page=1,
                nodes=(
                    NodeDraft(
                        name="INV1-LBD1",
                        associated_box="Cluster 1/Box 01",
                        total_cab_length="60ft",
                        total_horizontal_cab_length="40ft",
                        total_vertical_cab_length="20ft",
                        rows_crossed=21,
                        cab_status="auto",
                    ),
                ),
            ),
        ),
    )
    payload = reviewed_tree_to_validation_payload(tree)
    report = Agent4ValidationService().validate({"tracker_totals": [], "grand_total": 0}, payload)
    row = lynx_plus_layout_rows_from_tree(report.reviewed_tree)[0]
    assert row.box_position_text == "60ft"
    assert row.horizontal_cab_text == "40ft"
    assert row.vertical_cab_text == "20ft"
    assert row.total_cab_length_ft == pytest.approx(60)
    assert row.total_horizontal_cab_length_ft == pytest.approx(40)
    assert row.total_vertical_cab_length_ft == pytest.approx(20)
    assert row.passed is True
    assert row.total_cab_auto is True

    manual_horizontal = replace(
        tree.invs[0].nodes[0],
        manual_fields=("total_horizontal_cab_length",),
        cab_status="auto",
    )
    manual_tree = replace(
        tree,
        invs=(replace(tree.invs[0], nodes=(manual_horizontal,)),),
    )
    manual_row = lynx_plus_layout_rows_from_tree(manual_tree)[0]
    assert manual_row.total_cab_auto is True
    assert manual_row.horizontal_cab_auto is False
    assert manual_row.vertical_cab_auto is True

    element = ElementRecognitionResult(reviewed_tree=tree, pages=())
    agent4_payload = element_review_to_validation_payload(element)
    assert agent4_payload["invs"][0]["nodes"][0]["total_cab_length"] == "60ft"


def test_native_pdf_tiles_restore_original_page_coordinates(tmp_path):
    import pypdfium2 as pdfium
    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        TiledCabDetector,
    )
    from count_and_design.application.ai_statistics.element_recognition.contracts import (
        ArrayLayoutPageInput,
    )

    path = tmp_path / "drawing.pdf"
    document = pdfium.PdfDocument.new()
    page = document.new_page(72, 72)
    document.save(str(path))
    page.close()
    document.close()

    class Detector:
        sizes = []

        def detect(self, image):
            self.sizes.append(image.size)
            return [
                DetectionResult(
                    label="CAB", confidence=1.0, box=BoundingBox(5, 10, 20, 12)
                )
            ]

    detector = Detector()
    stream = BytesIO()
    Image.new("RGB", (100, 100), "white").save(stream, format="PNG")
    segments = TiledCabDetector(
        "unused.onnx", columns=2, rows=1, dpi=144, overlap=0, detector=detector,
        gap_bodies=0.0,
    ).detect_page(ArrayLayoutPageInput(1, stream.getvalue(), pdf_path=str(path)))
    assert detector.sizes == [(72, 144), (72, 144)]
    assert segments[0].start[0] == pytest.approx(5 * 100 / 144)
    assert segments[1].start[0] == pytest.approx((72 + 5) * 100 / 144)


@pytest.mark.parametrize("labelled", [False, True])
def test_node_box_matching_uses_name_then_spatial_order_not_nearest_path(labelled):
    nodes = tuple(
        NodeDraft(
            name,
            recognition_id=f"n:{index}",
            source=SourceReference(page_number=1, bbox=BoundingBox(x, 0, x + 40, 100)),
            rows=(RowDraft("Row1"),),
            ocr_string_count=1,
        )
        for index, (name, x) in enumerate([("A", 0), ("B", 100)])
    )
    detections = tuple(
        ElementDetection(
            f"t:{index}",
            "Tracker",
            1.0,
            BoundingBox(x + 10, 10, x + 15, 40),
            1,
            parent_id=f"n:{index}",
        )
        for index, x in enumerate([0, 100])
    )
    page = ElementPageResult(1, "INV1", 300, 200, detections=detections)
    boxes = (
        MatchedBox(
            "first", BoundingBox(196, 46, 204, 54), label="B" if labelled else ""
        ),
        MatchedBox("second", BoundingBox(236, 46, 244, 54)),
    )
    evidence = LynxPageEvidence(
        1,
        300,
        200,
        boxes=boxes,
        cluster_regions=(BoundingBox(190, 40, 250, 60),),
        cab_segments=(CabSegment((-10, 50), (260, 50)),),
        scale=DrawingScale(1, 1.0),
    )
    _, inv, _ = prepare_lynx_page(
        page,
        InvDraft("INV1", page=1, nodes=nodes),
        evidence,
        (TrackerDefinition("1-STR", 1),),
    )
    assert inv.nodes[1 if labelled else 0].associated_box_id.endswith(":first")
    assert inv.nodes[0 if labelled else 1].associated_box_id.endswith(":second")


@pytest.mark.parametrize("gap, bridged", [(4.0, True), (60.0, False)])
def test_collinear_samples_bridge_only_within_two_box_lengths(gap, bridged):
    """补接只看几何：同一直线上、缺口不超过两倍框长的采样才连起来。

    **1. 目的 / 保护的约定**
    保护 ``cab_network.bridge_collinear_gaps``：补接判据是“同一条直线 + 缺口
    不超过两倍检测框长”，不再读取页面像素。

    **2. 必要性（出错时的后果）**
    CAB 是鱼骨线，并且可能压在填充背景上。旧实现用轴对齐条带取暗像素判断
    缺口处有没有墨迹：鱼骨刺和背景填充会让判据同时漏连和误连，错在哪里无法
    预测。改成纯几何判据后，误连的距离被限制在两倍框长以内。

    **3. 回归背景**
    回归用例，锁定本次“去掉像素佐证”的改动；被替换的旧用例
    ``test_cab_sample_gaps_require_a_visible_line`` 依赖图像内容。

    **4. 与其他测试的关系**
    ``test_perpendicular_samples_are_not_bridged`` 覆盖垂直交叉不补接；
    本用例只覆盖同向缺口的上限。

    **5. 何时更新或删除**
    - 更新：``AGENT3_CAB_GAP_BODIES`` 默认值改变时同步这里的缺口长度。
    - 删除：仅当补接改由其它证据（例如 PDF 矢量几何）判断时。
    """
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_collinear_gaps,
        merge_cab_segments,
    )

    samples = [
        CabSegment((10, 50), (40, 50)),
        CabSegment((40 + gap, 50), (90 + gap, 50)),
    ]
    completed = merge_cab_segments(bridge_collinear_gaps(samples, 1.0, 40.0), 1.0)
    assert len(completed) == (1 if bridged else 2)


def test_native_pdf_completes_sample_gaps_in_original_page_pixels(tmp_path):
    import pypdfium2 as pdfium
    from PIL import ImageDraw
    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import TiledCabDetector
    from count_and_design.application.ai_statistics.element_recognition.contracts import ArrayLayoutPageInput

    path = tmp_path / "drawing.pdf"
    document = pdfium.PdfDocument.new()
    pdf_page = document.new_page(72, 72)
    document.save(path)
    pdf_page.close()
    document.close()
    # The detector stub represents two samples on the preview's same CAB line.
    detector = type("Detector", (), {"detect": lambda self, image: [
        DetectionResult("CAB", 1, BoundingBox(10, 25, 20, 27)),
        DetectionResult("CAB", 1, BoundingBox(24, 25, 34, 27)),
    ]})()
    image = Image.new("RGB", (144, 144), "white")
    ImageDraw.Draw(image).line((20, 52, 68, 52), fill="black")
    output = BytesIO()
    image.save(output, format="PNG")
    segments = TiledCabDetector(
        "unused.onnx", columns=1, rows=1, dpi=72, overlap=0, detector=detector,
    ).detect_page(ArrayLayoutPageInput(1, output.getvalue(), str(path)))
    assert len(segments) == 1
    assert segments[0].start == pytest.approx((20, 52))
    assert segments[0].end == pytest.approx((68, 52))


def test_collinear_bridge_leaves_perpendicular_samples_for_corner_repair():
    """Straight-gap repair and plain graph construction leave a broken elbow open."""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_collinear_gaps,
    )

    samples = [CabSegment((10, 50), (65, 50)), CabSegment((80, 60), (80, 90))]
    assert bridge_collinear_gaps(samples, 1.0, 40.0) == tuple(samples)
    network = CabNetwork(samples, [(10, 50), (80, 90)], tolerance=1)
    assert network.path((10, 50), (80, 90)) is None


def test_samples_that_already_touch_are_not_bridged_twice():
    """已经相接的采样不重复补接，避免生成零长度或重叠线段。"""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_collinear_gaps,
    )

    samples = [CabSegment((10.3, 50.1), (100.2, 50.1)),
               CabSegment((100.2, 50.1), (150.0, 50.1))]
    assert bridge_collinear_gaps(samples, 1.0, 40.0) == tuple(samples)


def test_junction_hole_between_crossing_runs_is_closed_and_nothing_else_moves():
    """A T junction keeps only the missing piece; the through run is untouched."""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    trunk = CabSegment((0, 50), (200, 50))
    spur = CabSegment((100, 59.8), (100, 150))
    joined = bridge_junction_gaps((trunk, spur), 17.0, tolerance=2.0)
    assert trunk in joined and spur in joined
    connectors = [segment for segment in joined if segment not in (trunk, spur)]
    assert len(connectors) == 1
    assert connectors[0].start == (100, 59.8)
    assert connectors[0].end == pytest.approx((100, 50))
    assert connectors[0].length == pytest.approx(9.8)


def test_junction_bridge_respects_its_gap_limit():
    """A hole wider than the limit stays open instead of being guessed."""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    trunk = CabSegment((0, 50), (200, 50))
    spur = CabSegment((100, 70), (100, 150))
    assert bridge_junction_gaps((trunk, spur), 17.0, tolerance=2.0) == (trunk, spur)


def test_junction_bridge_never_joins_a_corner():
    """Two runs meeting end to end are a corner; only a T is completed."""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    horizontal = CabSegment((0, 50), (100, 50))
    vertical = CabSegment((105, 56), (105, 120))
    assert bridge_junction_gaps((horizontal, vertical), 20.0, tolerance=1.0) == (
        horizontal,
        vertical,
    )


def test_junction_bridge_leaves_collinear_holes_to_the_collinear_rule():
    """Same-line holes stay with bridge_collinear_gaps, so the result is unchanged."""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    first = CabSegment((0, 50), (80, 50))
    second = CabSegment((95, 50), (200, 50))
    assert bridge_junction_gaps((first, second), 30.0, tolerance=2.0) == (first, second)


def test_junction_bridge_can_land_on_a_short_fragment():
    """A fragment too short for the end margin still takes the junction."""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    fragment = CabSegment((100, 49), (108, 49))
    spur = CabSegment((104, 58.3), (104, 150))
    joined = bridge_junction_gaps((fragment, spur), 17.0, tolerance=2.0, end_margin=7.0)
    assert len(joined) == 3


def test_junction_bridge_scales_with_its_limit():
    """The same T is closed by a generous limit and refused by a tight one."""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    trunk = CabSegment((0, 50), (300, 50))
    spur = CabSegment((150, 80), (150, 250))
    rejected = []
    assert bridge_junction_gaps((trunk, spur), 21.0, tolerance=2.0) == (trunk, spur)
    assert bridge_junction_gaps((trunk, spur), 21.0, tolerance=2.0, rejected=rejected) == (
        trunk,
        spur,
    )
    assert rejected == [30.0]
    assert len(bridge_junction_gaps((trunk, spur), 42.0, tolerance=2.0)) == 3


def test_junction_bridge_reports_only_t_shaped_holes():
    """A refused corner or a far away run is not reported as a rejected T."""
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    corner = (CabSegment((0, 50), (100, 50)), CabSegment((103, 52), (103, 150)))
    near = (CabSegment((0, 50), (300, 50)), CabSegment((150, 90), (150, 250)))
    far = (CabSegment((0, 50), (300, 50)), CabSegment((150, 120), (150, 250)))
    rejected = []
    assert bridge_junction_gaps(corner, 42.0, tolerance=2.0, rejected=rejected) == corner
    assert rejected == []
    bridge_junction_gaps(near, 21.0, tolerance=2.0, rejected=rejected)
    assert rejected == [40.0]  # a refused T inside the 3x reporting window
    rejected.clear()
    bridge_junction_gaps(far, 21.0, tolerance=2.0, rejected=rejected)
    assert rejected == []  # 70px is outside 3 x 21


def test_junction_bridge_follows_the_arm_to_the_nearest_through_run():
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    near = CabSegment((0, 0), (100, 0))
    far = CabSegment((0, -8), (100, -8))
    arm = CabSegment((55, 7), (70, 37))
    segments = (near, far, arm)
    joined = bridge_junction_gaps(segments, 20.0)

    assert joined == (*segments, CabSegment(arm.start, (51.5, 0)))
    anchors = (arm.end, near.start, far.start)
    network = CabNetwork(joined, anchors)
    assert network.path(arm.end, near.start) is not None
    assert network.path(arm.end, far.start) is None


def test_junction_bridge_restores_two_adjacent_crossings_from_debug_geometry():
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_collinear_gaps,
        bridge_junction_gaps,
    )

    # Rounded page-50 segments from agent3-debug.json. The horizontal holes
    # span about 19 px each, against a median detection length of 2.89 px.
    horizontal = (
        CabSegment((843.16, 1095.19), (1428.92, 1095.08)),
        CabSegment((1448.00, 1094.75), (1477.41, 1094.89)),
        CabSegment((1496.29, 1094.80), (2222.38, 1095.67)),
    )
    vertical = (
        CabSegment((1434.15, 1079.94), (1435.97, 1097.29)),
        CabSegment((1483.50, 1081.43), (1484.64, 1097.28)),
        CabSegment((1434.83, 1102.34), (1435.16, 1712.51)),
        CabSegment((1483.35, 1102.38), (1482.06, 1709.29)),
    )
    segments = (*horizontal, *vertical)
    assert bridge_collinear_gaps(segments, 4.0, 4 * 2.89) == segments
    options = dict(gap=5 * 2.89, end_margin=4.0, collinear_tolerance=4.0)
    assert bridge_junction_gaps(horizontal, **options) == horizontal

    anchors = (horizontal[0].start, horizontal[-1].end, *(arm.end for arm in vertical[2:]))
    assert CabNetwork(segments, anchors).path(anchors[0], anchors[1]) is None
    network = CabNetwork(bridge_junction_gaps(segments, **options), anchors)
    for anchor in anchors[1:]:
        assert network.path(anchors[0], anchor) is not None
    assert network.path(anchors[0], anchors[1]).length == pytest.approx(1379.22, abs=0.01)


def test_a_parallel_fragment_cannot_confirm_a_crossing():
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_junction_gaps,
    )

    segments = (
        CabSegment((0, 0), (40, 0)),
        CabSegment((52, 4), (100, 4)),
        CabSegment((38, 2), (55, 2)),
    )
    assert bridge_junction_gaps(segments, 10.0, tolerance=1.0, collinear_tolerance=4.0) == segments


def test_corner_bridge_handles_a_slight_overshoot_from_debug_geometry():
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_corner_gaps,
        bridge_junction_gaps,
    )

    # Rounded page-16 detections. The vertical extends 2.2 px past the elbow
    # and the horizontal stops 7.3 px short of it.
    vertical = CabSegment((1782.79, 893.15), (1783.47, 1879.99))
    horizontal = CabSegment((2303.34, 895.17), (1790.06, 895.30))
    segments = (vertical, horizontal)
    assert bridge_junction_gaps(segments, 16.46, end_margin=4.54) == segments

    joined = bridge_corner_gaps(
        segments, 16.46, tolerance=2.0, end_margin=4.54, angle_tolerance_deg=3.0,
    )
    assert joined[:2] == segments
    assert len(joined) == 3
    assert joined[-1].start == horizontal.end
    assert joined[-1].end == pytest.approx((1782.79, 895.30), abs=0.01)
    anchors = (vertical.end, horizontal.start)
    assert CabNetwork(joined, anchors).path(*anchors) is not None


def test_corner_bridge_restores_route_past_nearby_fragments_from_debug_geometry():
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_corner_gaps,
    )

    # Page 30 has a diagonal fragment and a previous junction connector at the
    # elbow. Their endpoints are close, but graph snapping leaves the arms apart.
    horizontal = CabSegment((303.52, 1236.15), (1286.78, 1235.63))
    vertical = CabSegment((1295.44, 1240.25), (1295.61, 1697.31))
    segments = (
        CabSegment((1286.37, 1235.50), (1297.10, 1238.14)),
        horizontal,
        vertical,
        CabSegment((1297.35, 1238.83), (1290.87, 1236.61)),
    )
    anchors = (horizontal.start, vertical.end)
    assert CabNetwork(segments, anchors).path(*anchors) is None
    joined = bridge_corner_gaps(
        segments, 16.9, tolerance=2.0, end_margin=4.7, angle_tolerance_deg=3.0,
    )
    assert len(joined) == len(segments) + 2
    assert joined[-2].end == joined[-1].end
    assert CabNetwork(joined, anchors).path(*anchors) is not None


@pytest.mark.parametrize("other", [
    CabSegment((120, 8), (120, 70)),  # too far out along the horizontal
    CabSegment((100, 8), (112, 70)),  # not nearly perpendicular
    CabSegment((80, 8), (80, 70)),    # intersection is in the horizontal's interior
])
def test_corner_bridge_requires_a_near_right_angle_at_both_ends(other):
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_corner_gaps,
    )

    segments = (CabSegment((0, 0), (95, 0)), other)
    assert bridge_corner_gaps(
        segments, 16.0, tolerance=2.0, end_margin=4.0, angle_tolerance_deg=3.0,
    ) == segments


def test_corner_bridge_only_uses_the_closest_compatible_end():
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        bridge_corner_gaps,
    )

    horizontal = CabSegment((0, 0), (95, 0))
    near = CabSegment((100, 8), (100, 70))
    far = CabSegment((107, 8), (107, 70))
    joined = bridge_corner_gaps(
        (horizontal, far, near), 16.0, tolerance=2.0,
        end_margin=4.0, angle_tolerance_deg=3.0,
    )
    network = CabNetwork(joined, (horizontal.start, near.end, far.end))
    assert network.path(horizontal.start, near.end) is not None
    assert network.path(horizontal.start, far.end) is None


def test_tiled_cab_extends_both_ends_to_the_same_elbow():
    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        TiledCabDetector,
    )

    boxes = [
        DetectionResult("CAB", 1.0, BoundingBox(x - 8, 48, x + 8, 52))
        for x in range(18, 83, 16)
    ] + [
        DetectionResult("CAB", 1.0, BoundingBox(98, y - 8, 102, y + 8))
        for y in range(66, 131, 16)
    ]
    detector = type("Detector", (), {"detect": lambda self, image: boxes})()
    output = BytesIO()
    Image.new("RGB", (200, 160), "white").save(output, format="PNG")
    cab = TiledCabDetector(
        "unused.onnx", columns=1, rows=1, dpi=72, overlap=0, detector=detector,
        junction_bodies=1.0,
    )
    debug = {}
    segments = cab.detect(output.getvalue(), debug=debug)
    assert debug["junction_segment_count"] == 0
    assert debug["corner_segment_count"] == 2

    anchors = ((20, 50), (100, 120))
    assert CabNetwork(segments[:-2], anchors).path(*anchors) is None
    path = CabNetwork(segments, anchors).path(*anchors)
    assert path is not None
    assert (100, 50) in path.points
    assert path.horizontal == pytest.approx(80.0)
    assert path.vertical == pytest.approx(70.0)


def test_tiled_cab_closes_the_junction_hole_between_crossing_runs():
    """The detector stage closes the hole; the page-pixel graph then has a path."""
    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        TiledCabDetector,
    )

    def samples():
        boxes = []
        x = 10.0
        while x <= 190.0:
            boxes.append(DetectionResult("CAB", 1, BoundingBox(x - 8, 50, x + 8, 54)))
            x += 16.0
        y = 68.0  # the spur stops one sample short of the trunk centre line
        while y <= 112.0:
            boxes.append(DetectionResult("CAB", 1, BoundingBox(98, y - 8, 102, y + 8)))
            y += 16.0
        return boxes

    detector = type("Detector", (), {"detect": lambda self, image: samples()})()
    output = BytesIO()
    Image.new("RGB", (200, 130), "white").save(output, format="PNG")

    def detected(junction_bodies):
        return TiledCabDetector(
            "unused.onnx", columns=1, rows=1, dpi=72, overlap=0,
            detector=detector,
            junction_bodies=junction_bodies,
        ).detect(output.getvalue())

    anchors = [(20, 52), (100, 110)]
    assert CabNetwork(detected(0.0), anchors, tolerance=2.0).path(*anchors) is None
    path = CabNetwork(detected(1.0), anchors, tolerance=2.0).path(*anchors)
    assert path is not None
    assert path.horizontal == pytest.approx(80.0)
    assert path.points[1] == pytest.approx((100.0, 52.0))


def test_tiled_cab_merges_stroke_duplicates_but_keeps_distinct_parallel_lines():
    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import TiledCabDetector

    detector = type("Detector", (), {"detect": lambda self, image: [
        DetectionResult("CAB", 1, BoundingBox(39.5, 10, 40.5, 90)),
        DetectionResult("CAB", 1, BoundingBox(41, 10, 42, 90)),
        DetectionResult("CAB", 1, BoundingBox(45.5, 10, 46.5, 90)),
    ]})()
    output = BytesIO()
    Image.new("RGB", (200, 100), "white").save(output, format="PNG")
    segments = TiledCabDetector(
        "unused.onnx", columns=1, rows=1, detector=detector,
    ).detect(output.getvalue())
    assert len(segments) == 2
    network = CabNetwork(segments, [(40, 10), (41.5, 90), (46, 50)], tolerance=1, max_snap=2)
    assert network.path((40, 10), (41.5, 90)).length == pytest.approx(80)
    assert network.path((40, 10), (46, 50)) is None


def test_dense_line_boxes_are_merged_before_graph_construction():
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        merge_cab_segments,
    )

    dense = tuple(
        CabSegment((float(i), 10.0), (float(i + 20), 10.2)) for i in range(1000)
    )
    merged = merge_cab_segments(dense, tolerance=1.0)
    assert len(merged) == 1
    assert merged[0].start[0] == 0.0
    assert merged[0].end[0] == 1019.0


def test_diagonal_samples_merge_into_one_line_with_its_joint():
    """斜向采样必须合并成一条线，接点不能消失。

    **1. 目的 / 保护的约定**
    保护 ``cab_network.merge_cab_segments``：合并按“方向 + 直线偏移”判断，
    不再按横/竖分桶。

    **2. 必要性（出错时的后果）**
    旧实现把每段的垂直坐标改写成桶内中位数。一条 45 度折线的前后两段因此落进
    不同的桶、接点被抹掉，整条 CAB 断开，复核面板显示 ``cab_path_unreachable``。

    **3. 回归背景**
    回归用例，锁定本次“按真实方向合并”的改动。

    **4. 与其他测试的关系**
    ``test_dense_line_boxes_are_merged_before_graph_construction`` 保护正轴
    输入的合并结果；本用例保护斜向输入。

    **5. 何时更新或删除**
    - 更新：角度容差默认值改变时同步这里的夹角。
    - 删除：仅当合并改由模型直接输出角度时。
    """
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        merge_cab_segments,
    )

    chain = [CabSegment((100, 100), (300, 300)), CabSegment((300, 300), (500, 500))]
    merged = merge_cab_segments(chain, tolerance=2.0)
    assert len(merged) == 1
    assert merged[0].length == pytest.approx(math.hypot(400, 400))
    assert merged[0].start == pytest.approx((100, 100))
    assert merged[0].end == pytest.approx((500, 500))


def test_diagonal_direction_comes_from_detection_arrangement_not_pixels():
    """斜向 CAB 的方向由检测框的排布决定，页面内容不参与计算。

    **1. 目的 / 保护的约定**
    保护 ``lynx_providers._orient_segments``：方向来自相邻检测框中心的连线，
    不来自框内像素。

    **2. 必要性（出错时的后果）**
    CAB 是鱼骨线且可能压在填充背景上，按暗像素做主成分分析会被鱼骨刺和背景
    带偏；旧实现还会把斜线压成水平中心线，整条线因此断开。

    **3. 回归背景**
    回归用例，锁定本次“方向与页面内容解耦”的改动。输入图像是一张纯白页，框内
    没有任何墨迹，仍应恢复出 45 度方向。

    **4. 与其他测试的关系**
    ``test_diagonal_samples_merge_into_one_line_with_its_joint`` 覆盖合并；
    本用例覆盖检测框到线段的定向。

    **5. 何时更新或删除**
    - 更新：采样间距或去重半径参数改变时同步坐标。
    - 删除：仅当模型直接输出角度（OBB）时。
    """
    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        TiledCabDetector,
    )

    boxes = []
    for step in range(12):
        along = step * 50.0
        center_x = 100.0 + along * math.cos(math.radians(45))
        center_y = 100.0 + along * math.sin(math.radians(45))
        boxes.append(DetectionResult("CAB", 1.0, BoundingBox(
            center_x - 18, center_y - 18, center_x + 18, center_y + 18)))
    detector = type("Detector", (), {"detect": lambda self, image: boxes})()
    stream = BytesIO()
    Image.new("RGB", (800, 800), "white").save(stream, format="PNG")
    segments = TiledCabDetector(
        "unused.onnx", columns=1, rows=1, detector=detector
    ).detect(stream.getvalue())
    assert len(segments) == 1
    angle = math.degrees(math.atan2(
        segments[0].end[1] - segments[0].start[1],
        segments[0].end[0] - segments[0].start[0],
    )) % 180
    assert angle == pytest.approx(45.0, abs=1.0)
    assert segments[0].length == pytest.approx(601.0, rel=0.03)


def test_tiled_cab_keeps_parallel_samples_and_isolated_networks(monkeypatch):
    """Model accuracy replaced the off-line and network filters with nothing."""

    from types import SimpleNamespace

    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai_statistics.element_recognition import (
        lynx_providers,
    )
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        TiledCabDetector,
    )

    detector = TiledCabDetector(
        "unused.onnx", columns=1, rows=1, gap_bodies=0.0,
        detector=SimpleNamespace(detect=lambda image: []),
    )

    def tiles(_tiles, on_tile=None, page_number=None, debug=None):
        yield ((0, 0, (0, 0, 800, 800)), (800, 800),
               [DetectionResult("CAB", 1.0, BoundingBox(0, 0, 1, 1))], [])

    monkeypatch.setattr(detector, "_detect_tiles", tiles)
    samples = (
        CabSegment((0, 100), (400, 100)),
        CabSegment((50, 108), (250, 108)),
        CabSegment((10, 600), (40, 600)),
    )
    monkeypatch.setattr(
        lynx_providers, "_orient_segments", lambda boxes, tolerance: samples,
    )
    assert detector._finish_tiles((iter(()),), 800, 800, None) == samples


@pytest.mark.parametrize(
    ("free_after_first_batch", "expected_batches"),
    [(8000, [2, 3]), (1500, [2, 1, 1, 1]), (None, [2, 1, 1, 1])],
)
def test_tiled_cab_replans_batches_from_current_memory(
    monkeypatch, free_after_first_batch, expected_batches,
):
    """Dynamic inference shrinks the next batch when available memory drops."""

    from count_and_design.application.ai.types import DetectionResult
    from count_and_design.application.ai.yolo.memory import MemorySnapshot
    from count_and_design.application.ai_statistics.element_recognition import (
        lynx_providers,
    )
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        TiledCabDetector,
    )

    class Detector:
        device = "webgpu"
        supports_batching = True

        def __init__(self):
            self.batches = []

        def warmup(self):
            return None

        def detect(self, image):
            raise AssertionError("batched tiles must not run one at a time")

        def detect_batch(self, images):
            self.batches.append(len(images))
            return [
                [DetectionResult("CAB", 1.0, BoundingBox(1, 5, 20, 7))]
                for _image in images
            ]

    detector_impl = Detector()
    monkeypatch.setenv("AGENT3_CAB_BATCH_MIN_BYTES_PER_TILE", "1000")
    monkeypatch.setattr(
        lynx_providers.memory_probe, "sample_memory",
        lambda: MemorySnapshot(
            8000, free_after_first_batch if detector_impl.batches else 8000, None,
        ),
    )
    detector = TiledCabDetector(
        "unused.onnx", columns=5, rows=1, max_batch=3, gap_bodies=0.0,
        batch_memory_ratio=0.5, detector=detector_impl,
    )
    stream = BytesIO()
    Image.new("RGB", (300, 100), "white").save(stream, format="PNG")
    debug = {}
    detector.detect(stream.getvalue(), debug=debug)
    assert detector_impl.batches == expected_batches
    assert debug["batching"]["batch_size"] == expected_batches[-1]
    assert debug["batching"]["max_batch"] == 3


@pytest.mark.parametrize("fail", [False, True])
def test_cab_renders_next_tile_during_gpu_inference(monkeypatch, fail):
    from threading import Event

    from count_and_design.application.ai.yolo.memory import MemorySnapshot
    from count_and_design.application.ai_statistics.element_recognition import lynx_providers

    monkeypatch.setenv("AGENT3_CAB_BATCH_MIN_BYTES_PER_TILE", "1000")
    monkeypatch.setattr(lynx_providers.memory_probe, "sample_memory",
                        lambda: MemorySnapshot(8000, 8000, None))
    next_tile_ready = Event()
    images = []

    def tiles():
        for column in range(3):
            image = Image.new("RGB", (10, 10))
            images.append(image)
            if column == 2:
                next_tile_ready.set()
            yield (0, column, (0, 0, 10, 10)), image

    class Detector:
        device = "webgpu"
        supports_batching = True

        def detect_batch(self, batch):
            assert next_tile_ready.wait(5)
            if fail:
                raise RuntimeError("inference failed")
            return [[] for _ in batch]

    cab = lynx_providers.TiledCabDetector("unused.onnx", detector=Detector(), max_batch=2)
    try:
        outputs = cab._detect_tiles(tiles())
        if fail:
            with pytest.raises(RuntimeError, match="inference failed"):
                list(outputs)
        else:
            completed = list(outputs)
            assert [tile[0][1] for tile in completed] == [0, 1, 2]
            assert all([span["step"] for span in tile[3]]
                       == ["cab_tile_render", "cab_tile_inference"] for tile in completed)
        assert len(images) == 3
        for image in images:
            with pytest.raises(ValueError, match="closed image"):
                image.getpixel((0, 0))
    finally:
        cab.close()


def test_batch_capacity_uses_floor_and_retains_higher_costs(monkeypatch):
    """Warm or missing samples cannot erase the budget for the next batch."""

    from types import SimpleNamespace

    from count_and_design.application.ai.yolo.memory import MemorySnapshot
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        TiledCabDetector,
    )

    monkeypatch.setenv("AGENT3_CAB_BATCH_MIN_BYTES_PER_TILE", "1000")
    detector = TiledCabDetector(
        "unused.onnx", max_batch=8, batch_memory_ratio=0.5,
        detector=SimpleNamespace(detect=lambda image: []),
    )
    before = MemorySnapshot(10000, 5000, 1000)
    warm = MemorySnapshot(10000, 4998, 1000)
    detector._record_memory_probe(before, warm, 2)
    assert detector._plan_batch_size(warm, maximum=8) == 2

    allocated = MemorySnapshot(10000, 1000, 3000)
    detector._record_memory_probe(before, allocated, 2)
    detector._record_memory_probe(before, before, 2)
    assert detector._plan_batch_size(before, maximum=8) == 1
    assert detector._per_image_vram == 2000
    assert detector._plan_batch_size(MemorySnapshot(30000, None, None), maximum=8) == 1
    assert detector._plan_batch_size(MemorySnapshot(None, 30000, None), maximum=8) == 1


def test_short_fragments_and_burrs_reach_measurement_after_model_improves():
    """The service no longer drops fragment networks or short burrs."""

    page, inv = _page_and_node()
    burr = CabSegment((197, 50), (203, 56))
    fragment = CabSegment((10, 120), (40, 120))
    evidence = LynxPageEvidence(
        1, 300, 200,
        boxes=(MatchedBox("one", BoundingBox(196, 46, 204, 54), label="INV1 LBD1"),),
        cluster_regions=(BoundingBox(190, 40, 250, 60),),
        cab_segments=(CabSegment((0, 50), (200, 50)), burr, fragment),
        scale=DrawingScale(1, 0.5, 300, 200),
    )
    page, inv, _scale = prepare_lynx_page(
        page, inv, evidence, (TrackerDefinition("1-STR", 1),)
    )
    assert burr in page.cab_segments
    assert fragment in page.cab_segments
def test_box_prefers_the_largest_cab_run_it_can_reach():
    """Box 在可达范围内优先挂到最大的 CAB 网络，而不是最近的短线段。

    **1. 目的 / 保护的约定**
    保护 ``CabNetwork`` 的首选锚点规则：Box 中心在 network_radius 内能碰到多个网络
    时，选总长度最大的那个；其他锚点（Node 边界点）仍按最近线段吸附。

    **2. 必要性（出错后的后果）**
    密集区域里模型会在 Box 旁边留下一段很短的误检线。按“最近线段”吸附，Box 会挂到
    这条假线上，随后 Node 到 Box 的路径要么绕远、要么直接不可达
    （实测 INV1102 有 7 个 Node 因此无长度）。

    **3. 回归背景**
    回归用例，对应“Box 优先最大网络”的改动。

    **4. 与其他测试的关系**
    ``test_networks_must_reach_a_long_run_to_survive`` 保护 CAB 网络本身的保留规则；
    本用例只覆盖 Box 与网络之间的归属。

    **5. 何时更新或删除**
    - 更新：可达半径改为按检测框尺寸计算时同步这里的 network_radius。
    - 删除：仅当 Box 改为按文件名/坐标直接关联 CAB 时。
    """
    from count_and_design.application.ai_statistics.element_recognition.cab_network import (
        CabNetwork,
        box_center,
        segment_network_lengths,
    )

    segments = (
        CabSegment((0, 0), (1000, 0)),      # the real run, 30px away
        CabSegment((100, 30), (160, 30)),   # a short spurious run, touching the Box
    )
    center = box_center(BoundingBox(100, 24, 112, 36))
    lengths = segment_network_lengths(segments, tolerance=2.0)
    plain = CabNetwork(segments, (center,), tolerance=2.0, max_snap=20.0)
    assert plain.anchor_matches[center]["segment_index"] == 1

    preferred = CabNetwork(
        segments,
        (center,),
        tolerance=2.0,
        max_snap=20.0,
        network_lengths=lengths,
        preferred_anchors=(center,),
        network_radius=60.0,
    )
    match = preferred.anchor_matches[center]
    assert match["segment_index"] == 0
    assert match["preferred"] is True
    assert match["accepted"] is True
