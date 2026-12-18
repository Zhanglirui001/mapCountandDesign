"""Real geometry and immutable snapshots for semantic MCP corrections."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import TypeAdapter

from count_and_design.application.ai.types import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
from count_and_design.application.ai_statistics.workflow import AIStatisticsWorkflowError
from count_and_design.application.ai_statistics.models import InvDraft, ReviewedTree
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput, ElementDetection, ElementPageResult, ElementRecognitionResult,
    ElementRecognitionRequest, NodeStringTableRow, PanelOrientation, TrackerDefinition,
)
from count_and_design.application.ai_statistics.models import PageClassification, PageClassificationResult
from count_and_design.application.ai_statistics.element_recognition.matchline import node_geometry
from count_and_design.application.ai_statistics.element_recognition.service import _build_node
from count_and_design.application.workspace.review.correction_schema import CorrectionOperation
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.continuation_edits import affected_evidence_pages
from count_and_design.application.workspace.review.service import ReviewService
from support_workspace import make_review
from count_and_design.application.workspace.review.verification import result_checks
from test_mcp_scale_edits import sample

pytestmark = pytest.mark.unit


def op(name, **values):
    return {"op":name,"page_number":1,"reason":"Verified original drawing geometry",**values}


def source_geometry(result):
    return [(p.page_number,p.image_width,p.image_height,p.cab_segments,p.table_rows,
        [(d.entity_id,d.kind,d.bbox,d.page_number,d.parent_id,d.label) for d in p.detections]) for p in result.pages]


def with_scale():
    result,request = sample()
    return correct_result(result,request,[op("set_page_scale",feet_per_pixel=.5)]),request


def test_lynx_detection_correction_validates_remeasured_rows():
    result, request = with_scale()
    page = result.pages[0]
    node = result.reviewed_tree.invs[0].nodes[0]
    detection = ElementDetection(node.recognition_id, "Node", 1., node.source.bbox, 1)
    page = replace(page, detections=(detection, *page.detections),
                   table_rows=(NodeStringTableRow(node.name, 8),))
    result = replace(result, pages=(page, *result.pages[1:]))

    fixed = correct_result(result, request, [op(
        "update_detection", entity_id=node.recognition_id, bbox=[0., 0., 81/300, .5],
    )])
    revised = fixed.reviewed_tree.invs[0].nodes[0]
    assert revised.rows == node.rows
    assert revised.tracker_counts == node.tracker_counts
    assert not any(i.code == "tracker_string_balance_failed" for i in fixed.all_issues)


def test_cab_disconnect_reconnect_and_explicit_route_remeasurement():
    result,request = with_scale()
    broken = correct_result(result,request,[op("delete_cab_segment",segment_index=0)])
    assert broken.reviewed_tree.invs[0].nodes[0].cab_status == "unreachable"
    connected = correct_result(broken,request,[op("add_cab_segment",start=[0.,.25],end=[2/3,.25])])
    assert connected.reviewed_tree.invs[0].nodes[0].total_cab_length == "65ft"
    fixed = correct_result(connected,request,[op("set_node_cab_path",entity_id="n1",points=[[80/300,.25],[2/3,.25]])])
    node = fixed.reviewed_tree.invs[0].nodes[0]
    assert "cab_path" in node.manual_fields
    assert node.total_cab_length == "60ft"
    doubled = correct_result(fixed,request,[op("set_page_scale",feet_per_pixel=1.)])
    assert doubled.reviewed_tree.invs[0].nodes[0].total_cab_length == "120ft"
    assert doubled.reviewed_tree.invs[0].nodes[0].cab_path == node.cab_path
    assert doubled.reviewed_tree.invs[1] == result.reviewed_tree.invs[1]
    with pytest.raises(ValueError,match="existing CAB segments"):
        correct_result(fixed,request,[op("delete_cab_segment",segment_index=0)])
    automatic = correct_result(fixed,request,[op("clear_node_cab_path",entity_id="n1")])
    assert "cab_path" not in automatic.reviewed_tree.invs[0].nodes[0].manual_fields


@pytest.mark.parametrize("points", [
    [[80/300,.25],[.5,.4],[2/3,.25]], [[.5,.25],[2/3,.25]],
    [[80/300,.25],[80/300,.25],[2/3,.25]],
    [[80/300,.25],[.5,.25],[80/300,.25],[2/3,.25]],
])
def test_arbitrary_cab_polyline_is_not_a_repair(points):
    result,request = with_scale()
    with pytest.raises(ValueError):
        correct_result(result,request,[op("set_node_cab_path",entity_id="n1",points=points)])


def cluster(box_id="reviewed-box"):
    return {"entity_id":"reviewed-cluster","name":"Cluster 1","bbox":[.6,.1,.8,.4],
            "boxes":[{"entity_id":box_id,"name":"Reviewed Box","label":"INV1-LBD1",
                      "bbox":[196/300,46/200,204/300,54/200],"label_bbox":[.6,.1,.7,.15]}]}


def test_semantic_cluster_replacement_references_are_atomic_and_not_detection_parents():
    result,request = with_scale()
    with pytest.raises(ValueError,match="still referenced"):
        correct_result(result,request,[op("replace_lynx_clusters",clusters=[cluster()])])
    fixed = correct_result(result,request,[op("replace_lynx_clusters",clusters=[cluster()]),
        op("set_node_box",entity_id="n1",associated_box_id="reviewed-box")])
    node = fixed.reviewed_tree.invs[0].nodes[0]
    assert (node.associated_box_id,node.associated_box)==("reviewed-box","Reviewed Box")
    assert node.cab_status == "auto" and node.total_cab_length == "65ft"
    assert [[(d.entity_id,d.bbox) for d in p.detections if d.kind in {"Node","Tracker"}] for p in fixed.pages] == [
        [(d.entity_id,d.bbox) for d in p.detections if d.kind in {"Node","Tracker"}] for p in result.pages]
    assert fixed.pages[0].cab_segments == result.pages[0].cab_segments
    assert fixed.reviewed_tree.invs[1] == result.reviewed_tree.invs[1]
    with pytest.raises(ValueError,match="semantic Label-Box"):
        correct_result(fixed,request,[op("set_node_box",entity_id="n1",associated_box_id="detection-only")])
    cleared = correct_result(fixed,request,[op("set_node_box",entity_id="n1",associated_box_id=""),
        op("replace_lynx_clusters",clusters=[])])
    assert cleared.reviewed_tree.invs[0].nodes[0].associated_box_id == ""
    assert cleared.reviewed_tree.invs[0].nodes[0].total_cab_length == ""


def test_reviewed_cab_can_start_at_a_row_and_end_at_the_projection():
    result, request = with_scale()
    updated = correct_result(result, request, [
        op("replace_lynx_clusters", clusters=[{
            **cluster(),
            "boxes": [{**cluster()["boxes"][0], "bbox": [196/300, 36/200, 204/300, 44/200]}],
        }]),
        op("set_node_box", entity_id="n1", associated_box_id="reviewed-box"),
        op("set_node_cab_path", entity_id="n1", points=[[70/300,.25],[2/3,.25]]),
    ])
    node = updated.reviewed_tree.invs[0].nodes[0]
    assert node.cab_path[0] == (70, 50)
    assert node.cab_path[-1] == (200, 50)
    assert node.total_cab_length == "65ft"
    assert node.total_horizontal_cab_length == "65ft"
    assert node.total_vertical_cab_length == "0ft"
    assert updated.reviewed_tree.invs[0].clusters[0].boxes[0].cab_match == (200, 50)


@pytest.mark.parametrize(("operation", "field"), [
    (op("set_node_box", entity_id="n1", associated_box_id="unknown"), "associated_box_id"),
    (op("set_node_cab_path", entity_id="n1", points=[[.5, .25], [2/3, .25]]), "cab_path"),
])
def test_rejected_box_or_cab_preview_reports_field_without_creating_candidate(tmp_path, operation, field):
    from count_and_design.application.workspace.contracts import CommandContext, Principal
    from count_and_design.integration.bridge.protocol import cli_response
    from support_workspace import make_workspace

    result, request = with_scale()
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path / "drawing.pdf", 2)
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Array Layout"), PageClassification(2, "Other"),
    )))
    workflow.configure_element_recognition(request.tracker_definitions,
                                           default_panel_orientation=PanelOrientation.POSITIVE_NORTH)
    workflow._snapshot = replace(workflow.snapshot, element_recognition_result=result, reviewed_tree=result.reviewed_tree)
    _, review, workspace, gateway = make_workspace(workflow, tmp_path / "review")
    review.sync()
    revision = review.revision
    review.store.add_evidence("e1", revision, 1)
    ctx = CommandContext(principal=Principal(kind="agent", id="CLI"))
    failed = gateway.execute_envelope({
        "api_version": 1, "op": "preview_corrections", "args": {
            "project_id": review.project_id, "expected_review_revision": revision,
            "operations": [operation], "evidence_ids": ["e1"],
        }},
        ctx,
    )
    response = cli_response(failed, "preview_corrections", workspace_id=workspace.workspace_id, window_id="one", full=False)
    assert not response["ok"]
    assert response["error"]["code"] == "correction_validation_failed"
    details = response["error"]["details"]
    assert {key: details[key] for key in ("page_number", "entity_id", "field", "preview_created", "changes_applied")} == {
        "page_number": 1, "entity_id": "n1", "field": field,
        "preview_created": False, "changes_applied": False}
    if field == "associated_box_id":
        assert details["repair_diagnostics"][0]["box_candidates"]
        assert details["repair_diagnostics"][0]["requested_box_id"] == operation["associated_box_id"]
        assert details["repair_diagnostics"][0]["association_failure_reasons"] == ["box_not_found_in_inv"]
    assert review.revision == revision and not review.store.previews
    assert workflow.snapshot.element_recognition_result is result


def test_cluster_ids_and_containment_are_validated():
    result,request = with_scale()
    bad = cluster()
    bad["boxes"][0]["entity_id"]="n1"
    with pytest.raises(ValueError,match="unique"):
        correct_result(result,request,[op("replace_lynx_clusters",clusters=[bad])])
    bad = cluster()
    bad["boxes"][0]["bbox"]=[0.,0.,.1,.1]
    with pytest.raises(ValueError,match="inside its Cluster"):
        correct_result(result,request,[op("replace_lynx_clusters",clusters=[bad])])


def continuation_sample(*, fragments=False):
    from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
    definitions=(TrackerDefinition("one",1),)
    node_bounds=BoundingBox(10,10,80,90)
    tracker=ElementDetection("t1","Tracker",1.,BoundingBox(20,20,60,25),1,parent_id="n1")
    node,_=_build_node(ArrayLayoutPageInput(1,b""),"n1","Node1","",DetectionResult("Node",1.,node_bounds),
        [tracker],[],1,definitions,("s",),PanelOrientation.POSITIVE_NORTH,1.)
    detection=ElementDetection("n1","Node",1.,node_bounds,1,label="Node1")
    foreign=ElementDetection("foreign","Tracker",1.,BoundingBox(0,20,40,25) if fragments else BoundingBox(20,40,60,45),2)
    page=ElementPageResult(1,"INV1",100,100,detections=(detection,tracker),
        table_rows=(NodeStringTableRow("Node1",1 if fragments else 2),))
    source=ElementPageResult(2,"INV2",100,100,detections=(foreign,),issues=(create_issue(
        IssueCode.UNASSIGNED_TRACKER,page_number=2,entity_id=foreign.entity_id,bbox=foreign.bbox),))
    result=ElementRecognitionResult(ReviewedTree(project_type="IBEX",invs=(InvDraft("INV1",page=1,nodes=(node,)),
        InvDraft("INV2",page=2))),pages=(page,source))
    request=ElementRecognitionRequest((),definitions,default_panel_orientation=PanelOrientation.POSITIVE_NORTH)
    part={"page_number":2,"source_label":"MATCHLINE A","reference_label":"MATCHLINE B",
        "source_line":[0.,0.,1.,0.],"reference_line":[0.,.5,1.,.5],"source_region":[0.,0.,1.,1.],"tracker_ids":["foreign"]}
    operation=op("set_continuation_layout",entity_id="n1",alignment_confirmed=True,parts=[part])
    if fragments:
        part.update(source_line=[0.,0.,0.,1.],reference_line=[.6,0.,.6,1.])
        operation["tracker_pairs"]=[["t1","foreign"]]
    return result,request,operation


def test_cross_page_projection_does_not_move_sources_or_double_count():
    result,request,operation=continuation_sample()
    fixed=correct_result(result,request,[operation])
    assert source_geometry(fixed) == source_geometry(result)
    geometry=node_geometry(fixed,fixed.reviewed_tree.invs[0].nodes[0])
    assert next(t for t in geometry.trackers if t.entity_id=="foreign").bbox == BoundingBox(20,90,60,95)
    assert sum(q.tracker_count for q in fixed.reviewed_tree.invs[0].nodes[0].tracker_counts)==2
    checks=result_checks(fixed,SimpleNamespace(passed=True),request)
    assert checks["unassigned_trackers"]==0 and checks["logical_detected_trackers"]==2
    assert not checks["node_count_mismatches"]
    assert not any(i.code=="unassigned_tracker" and i.entity_id=="foreign" for i in fixed.all_issues)
    cleared=correct_result(fixed,request,[op("clear_continuation_layout",entity_id="n1")])
    assert source_geometry(cleared) == source_geometry(result)
    assert "n1" not in cleared.raw["matchline_layouts"]
    assert result_checks(cleared,SimpleNamespace(passed=True),request)["unassigned_trackers"]==1
    assert any(i.code=="unassigned_tracker" and i.entity_id=="foreign" for i in cleared.all_issues)


def test_continuation_detection_correction_validates_projected_trackers():
    result, request, operation = continuation_sample()
    stitched = correct_result(result, request, [operation])
    node = stitched.reviewed_tree.invs[0].nodes[0]

    fixed = correct_result(stitched, request, [op(
        "update_detection", entity_id="n1", bbox=[.1, .1, .81, .9],
    )])
    revised = fixed.reviewed_tree.invs[0].nodes[0]
    assert revised.rows == node.rows
    assert revised.tracker_counts == node.tracker_counts
    assert not any(i.code == "tracker_string_balance_failed" for i in fixed.all_issues)


def test_unbalanced_tracker_from_continuation_is_not_reported_as_missing():
    result, request, operation = continuation_sample()
    fixed = correct_result(result, request, [
        op("delete_detection", entity_id="t1"), operation,
    ])
    assert len(node_geometry(fixed, fixed.reviewed_tree.invs[0].nodes[0]).trackers) == 1
    codes = {i.code for i in fixed.all_issues if i.entity_id == "n1"}
    assert "tracker_string_balance_failed" in codes
    assert "node_has_no_trackers" not in codes


def test_explicit_tracker_fragments_are_one_physical_tracker():
    result,request,operation=continuation_sample(fragments=True)
    fixed=correct_result(result,request,[operation])
    geometry=node_geometry(fixed,fixed.reviewed_tree.invs[0].nodes[0])
    assert len(geometry.trackers)==1
    assert geometry.source_ids=={"t1":("t1","foreign")}
    checks=result_checks(fixed,SimpleNamespace(passed=True),request)
    assert checks["detected_trackers"]==2 and checks["logical_detected_trackers"]==1


@pytest.mark.parametrize("reference_line,expected", [
    ([.5,0.,.5,1.],BoundingBox(5,20,10,60)),
    ([0.,.5,.5,.5],BoundingBox(10,70,30,72.5)),
])
def test_rotation_and_different_scale_are_explicit_similarity_maps(reference_line,expected):
    result,request,operation=continuation_sample()
    operation["parts"][0]["reference_line"]=reference_line
    fixed=correct_result(result,request,[operation])
    geometry=node_geometry(fixed,fixed.reviewed_tree.invs[0].nodes[0])
    assert next(d for d in geometry.trackers if d.entity_id=="foreign").bbox==expected
    assert source_geometry(fixed)==source_geometry(result)


def test_continuation_cannot_steal_equipment_and_requires_all_page_evidence():
    result,request,operation=continuation_sample()
    source=replace(result.pages[1],detections=(replace(result.pages[1].detections[0],parent_id="another-node"),))
    with pytest.raises(ValueError,match="owned by another Node"):
        correct_result(replace(result,pages=(result.pages[0],source)),request,[operation])
    assert affected_evidence_pages([operation],{})=={1,2}
    fixed=correct_result(result,request,[operation])
    assert affected_evidence_pages([op("clear_continuation_layout",entity_id="n1")],fixed.raw["matchline_layouts"])=={1,2}
    session=SimpleNamespace(_check=Mock(),workflow=SimpleNamespace(require_panel_orientation=Mock(),
        snapshot=SimpleNamespace(element_recognition_result=result)),revision=8,_evidence={"e1":(8,1),"e2":(8,2)})
    session.recognition=SimpleNamespace(workflow=session.workflow)
    session.store=SimpleNamespace(evidence_entry=session._evidence.get)
    operations = [op("update_node_properties", entity_id="n1", box_position=0.0), operation]
    with pytest.raises(ValueError, match="Every edited page") as missing:
        ReviewService.check_preview_evidence(session, "p1", 8, operations, ["e1"])
    details = missing.value.details
    assert details["required_pages"] == [1, 2] and details["missing_pages"] == [2]
    assert details["affected_operations"] == [{
        "operation_index": 1, "op": "set_continuation_layout", "page_number": 1, "entity_id": "n1", "missing_pages": [2],
    }]
    assert details["recovery"] == {"kind": "read_evidence", "op": "get_review_evidence"}
    with pytest.raises(ValueError, match="Evidence missing or stale") as stale:
        ReviewService.check_preview_evidence(session, "p1", 8, operations, ["old", "e1", "e2"])
    assert stale.value.details["invalid_evidence_ids"] == ["old"]
    assert stale.value.details["missing_pages"] == []
    assert stale.value.details["recovery"] == {"kind": "remove_invalid_evidence", "op": "preview_corrections"}
    ReviewService.check_preview_evidence(session,"p1",8,[operation],["e1","e2"])


def test_lynx_continuation_uses_virtual_cab_without_changing_either_source_page():
    from count_and_design.application.ai_statistics.models import BoxDraft, ClusterDraft, SourceReference
    from count_and_design.application.ai_statistics.element_recognition.cab_contracts import CabSegment
    from count_and_design.models.drawing_scale import DrawingScale
    result,request,operation=continuation_sample()
    box=BoxDraft("Box1","semantic-box",SourceReference(page_number=1,bbox=BoundingBox(96,48,100,52)))
    branch=result.reviewed_tree.invs[0]
    branch=replace(branch,nodes=(replace(branch.nodes[0],associated_box_id=box.recognition_id,associated_box=box.name),),
        clusters=(ClusterDraft("Cluster1","cluster",(box,),SourceReference(page_number=1,bbox=BoundingBox(90,45,100,55))),))
    page=replace(result.pages[0],detections=tuple(replace(d,bbox=BoundingBox(20,20,25,60)) if d.kind=="Tracker" else d
        for d in result.pages[0].detections))
    source=replace(result.pages[1],cab_segments=(CabSegment((0.,50.),(50.,50.)),),
        detections=(replace(result.pages[1].detections[0],bbox=BoundingBox(40,20,45,60)),))
    result=replace(result,reviewed_tree=replace(result.reviewed_tree,project_type="LYNX",
        invs=(branch,result.reviewed_tree.invs[1]),page_scales=(DrawingScale(1,.5,100,100),DrawingScale(2,.5,100,100))),
        pages=(page,source))
    operation["parts"][0].update(source_line=[0.,0.,0.,1.],reference_line=[.5,0.,.5,1.])
    operation["parts"][0]["cab_segment_indices"]=[0]
    fixed=correct_result(result,request,[operation])
    node=fixed.reviewed_tree.invs[0].nodes[0]
    assert node.cab_status=="auto" and node.cab_path
    assert node.total_cab_length=="2.75ft"
    assert fixed.pages[0].cab_segments==() and fixed.pages[1].cab_segments==source.cab_segments
    assert node.source==branch.nodes[0].source
    operation["parts"][0]["tracker_ids"]=[]
    cab_only=correct_result(result,request,[operation])
    cab_only_node = cab_only.reviewed_tree.invs[0].nodes[0]
    assert cab_only_node.cab_status == "unreachable"
    assert cab_only_node.total_cab_length == ""
    assert result_checks(cab_only,SimpleNamespace(passed=True),request)["unassigned_trackers"]==1
    operation["parts"][0]["tracker_ids"]=["foreign"]
    operation["parts"][0]["reference_line"]=[.5,0.,.5,.5]
    with pytest.raises(ValueError,match="physical page scales"):
        correct_result(result,request,[operation])


def test_new_operations_have_strict_public_schemas():
    result,request,operation=continuation_sample()
    assert TypeAdapter(CorrectionOperation).validate_python(operation).op=="set_continuation_layout"
    with pytest.raises(ValueError):
        TypeAdapter(CorrectionOperation).validate_python({**operation,"unexpected":True})


def test_project_context_preview_apply_preserves_results_and_is_idempotent(tmp_path):
    workflow=AIStatisticsWorkflow(FakePageClassificationProvider())
    pdf=tmp_path/"drawing.pdf"
    pdf.write_bytes(b"fixture")
    workflow.load_pdf(pdf,2)
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1,"Array Layout"),PageClassification(2,"Other"))))
    result,_,_=continuation_sample()
    workflow._snapshot=replace(workflow.snapshot,element_recognition_result=result,reviewed_tree=result.reviewed_tree)
    vm=SimpleNamespace(workflow=workflow,is_ai_running=False,save_history=Mock())
    vm.update_drawing_context=lambda **kw:workflow.update_drawing_context(**kw)
    session=make_review(workflow,tmp_path/"review")
    session.save_history=vm.save_history
    revision=session.status()["revision"]
    session._stage_reviews={"0":{},"1":{},"2":{}}
    preview=session.preview_project_context(session.project_id,revision,"LYNX Plus Cluster","Revamp","User confirmed project metadata")
    assert workflow.snapshot.drawing_context.project_type==""
    receipt=session.apply(session.project_id,revision,preview["preview_id"],"context-1")
    assert receipt["preview_matches_published"] and receipt["preserved_results"]
    assert workflow.snapshot.element_recognition_result is result
    assert workflow.snapshot.pdf_path==pdf and workflow.snapshot.page_count==2
    assert workflow.snapshot.drawing_context.project_type=="LYNX Plus Cluster"
    assert receipt["revision"]>revision and session._stage_reviews=={}
    assert workflow.snapshot.drawing_context_requires_review
    saved=workflow.history_payload()
    restored=AIStatisticsWorkflow(FakePageClassificationProvider())
    restored.restore_history(saved,pdf)
    assert restored.snapshot.drawing_context_requires_review
    assert session.apply(session.project_id,revision,preview["preview_id"],"context-1")==receipt
    audit=json.loads(Path(receipt["audit_path"]).read_text(encoding='utf-8'))
    assert audit["context_before"]["project_type"]=="" and audit["status"]=="applied"
    vm.save_history.assert_called_once()
    workflow.set_current_stage(0)
    workflow.confirm_current_stage()
    assert workflow.snapshot.element_recognition_result.reviewed_tree == result.reviewed_tree
    assert workflow.snapshot.element_recognition_result.pages == result.pages
    assert workflow.snapshot.drawing_context_requires_review


def test_context_wrong_family_cannot_certify_old_agent3_results(tmp_path):
    from count_and_design.application.ai_statistics.models import AIStatisticsStageStatus, AIStatisticsStage
    workflow=AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(tmp_path/"drawing.pdf",2)
    result,_,_=continuation_sample()
    workflow._snapshot=replace(workflow.snapshot,element_recognition_result=result,reviewed_tree=result.reviewed_tree,
        stage_statuses=(AIStatisticsStageStatus.CONFIRMED,)*3+(AIStatisticsStageStatus.WAITING,))
    workflow.update_drawing_context(project_type="LYNX Plus Cluster",eor="EVS")
    workflow._snapshot=replace(workflow.snapshot,stage_statuses=(AIStatisticsStageStatus.CONFIRMED,
        AIStatisticsStageStatus.CONFIRMED,AIStatisticsStageStatus.NEEDS_CONFIRM,AIStatisticsStageStatus.WAITING),
        furthest_stage=AIStatisticsStage.ELEMENT_RECOGNITION)
    workflow.set_current_stage(2)
    with pytest.raises(AIStatisticsWorkflowError,match="corrected Project Type"):
        workflow.confirm_current_stage()
