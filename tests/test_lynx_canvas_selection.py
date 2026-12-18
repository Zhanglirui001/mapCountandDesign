from dataclasses import replace

import pytest
from conftest import png_bytes
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection,
    ElementPageResult,
    ElementRecognitionResult,
)
from count_and_design.application.ai_statistics.models import (
    BoxDraft,
    ClusterDraft,
    InvDraft,
    NodeDraft,
    ReviewedTree,
    SourceReference,
)
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    ElementRecognitionPage,
)

pytestmark = pytest.mark.integration


def review(qapp):
    nodes = tuple(
        NodeDraft(
            f"INV1-LBD{i}",
            recognition_id=f"n{i}",
            source=SourceReference(
                page_number=1,
                bbox=BoundingBox(40 + 220 * (i - 1), 40, 240 + 220 * (i - 1), 360),
            ),
            associated_box_id=f"b{i}",
            associated_box=f"Cluster1/Box{i}",
            cab_path=(
                (240 + 220 * (i - 1), 65 + 60 * (i - 1)),
                (525, 65 + 60 * (i - 1)),
            ),
        )
        for i in (1, 2)
    )
    boxes = tuple(
        BoxDraft(
            f"Box{i}",
            f"b{i}",
            SourceReference(
                page_number=1,
                bbox=BoundingBox(520, 60 + 60 * (i - 1), 530, 70 + 60 * (i - 1)),
            ),
        )
        for i in (1, 2)
    )
    cluster = ClusterDraft(
        "Cluster1",
        "c1",
        boxes,
        SourceReference(page_number=1, bbox=BoundingBox(50, 35, 595, 160)),
    )
    detections = tuple(
        ElementDetection(n.recognition_id, "Node", 1, n.source.bbox, 1) for n in nodes
    ) + (
        ElementDetection(
            "t1", "Tracker", 1, BoundingBox(120, 220, 130, 300), 1, parent_id="n1"
        ),
        ElementDetection("c1", "Cluster", 1, cluster.source.bbox, 1),
        *(
            ElementDetection(
                b.recognition_id, "Box", 1, b.source.bbox, 1, parent_id="c1"
            )
            for b in boxes
        ),
        # This Label is inside the Node; selected parent frames must not steal clicks.
        ElementDetection(
            "label1", "Label", 1, BoundingBox(80, 80, 160, 95), 1, parent_id="b1"
        ),
        ElementDetection(
            "label2", "Label", 1, BoundingBox(540, 120, 590, 135), 1, parent_id="b2"
        ),
    )
    page = ElementRecognitionPage()
    result = ElementRecognitionResult(
        ReviewedTree(
            project_type="LYNX",
            invs=(InvDraft("INV1", page=1, nodes=nodes, clusters=(cluster,)),),
        ),
        pages=(ElementPageResult(1, "INV1", 600, 400, detections=detections),),
    )
    page.set_result(result, {1: png_bytes(600, 400)})
    page.resize(1500, 900)
    page.show()
    qapp.processEvents()
    return page


def selected(page):
    return {item.data(0) for item in page.canvas.scene().selectedItems()}


def click(page, qapp, point):
    canvas = page.canvas
    canvas.resetTransform()
    canvas.scale(3, 3)
    canvas.centerOn(point)
    qapp.processEvents()
    before = (
        canvas.transform(),
        canvas.horizontalScrollBar().value(),
        canvas.verticalScrollBar().value(),
    )
    QTest.mouseClick(
        canvas.viewport(), Qt.MouseButton.LeftButton, pos=canvas.mapFromScene(point)
    )
    qapp.processEvents()
    after = (
        canvas.transform(),
        canvas.horizontalScrollBar().value(),
        canvas.verticalScrollBar().value(),
    )
    assert after == before


@pytest.mark.parametrize("entity_id", ["label1", "b1"])
def test_label_and_box_clicks_highlight_their_full_relation_without_moving_view(
    qapp, entity_id
):
    page = review(qapp)
    # A tree-selected Node is already above its nested Label in the scene.
    page._render_tree(select_path=(0, 0))
    click(page, qapp, page.canvas._rects[entity_id].rect().center())
    assert selected(page) == {"n1", "b1", "label1"}
    assert page._selected_path() == (0, 0)
    click(page, qapp, page.canvas._rects["label2"].rect().center())
    assert selected(page) == {"n2", "b2", "label2"}
    assert page._selected_path() == (0, 1)
    page.close()


@pytest.mark.parametrize(
    "point", [QPointF(200, 200), QPointF(125, 260), QPointF(585, 40)]
)
def test_other_detection_clicks_also_keep_canvas_zoom_and_pan(qapp, point):
    page = review(qapp)
    click(page, qapp, point)
    page.close()


def test_label_and_cluster_use_different_colors(qapp):
    page = review(qapp)
    assert (
        page.canvas._rects["label1"].pen().color()
        != page.canvas._rects["c1"].pen().color()
    )
    page.close()


def test_unmatched_box_highlights_only_its_label_and_box(qapp):
    page = review(qapp)
    inv = page._tree.invs[0]
    page._tree = replace(
        page._tree,
        invs=(
            replace(
                inv, nodes=(replace(inv.nodes[0], associated_box_id=""), inv.nodes[1])
            ),
        ),
    )
    page._render_tree(select_path=(0, 1))
    click(page, qapp, page.canvas._rects["label1"].rect().center())
    assert selected(page) == {"b1", "label1"}
    assert page._selected_path() is None
    page.close()
