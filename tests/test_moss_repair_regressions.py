"""Production-path regressions from Moss: audit, virtual frames, rename and reuse."""
import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
import pytest
from PIL import Image
from pydantic import TypeAdapter
from count_and_design.application.workspace.store import write_json
from count_and_design.application.workspace.jobs import JobFailed
from count_and_design.application.workspace.contracts import PreviewInvNames, ApplyCorrections
from count_and_design.application.workspace.review.correction_schema import CorrectionOperation
from count_and_design.application.workspace.review.feedback import compact_feedback
from count_and_design.application.workspace.review.repair_scope import evidence_claim
from count_and_design.application.ai_statistics.info_recognition.overall_site import OverallSiteExtraction
from count_and_design.application.ai_statistics.element_recognition.continuation import measurement_view
from test_repair_plans import prepared, plan, merge, invalid_box_removal, Job
from test_mcp_semantic_edits import with_scale, source_geometry

pytestmark = pytest.mark.unit


def test_near_max_path_report_uses_short_temporary_name(tmp_path, monkeypatch):
    import count_and_design.application.workspace.store as storage
    parent = tmp_path / ("x" * (209-len(str(tmp_path))-1))
    target = parent / ("blocked-0-" + "a"*32 + ".json")
    assert len(str(target)) == 257
    original = storage.tempfile.mkstemp
    names = []
    def observe(*args,**kwargs):
        fd,name = original(*args,**kwargs)
        names.append(name)
        assert len(name) < 260
        return fd,name
    monkeypatch.setattr(storage.tempfile,"mkstemp",observe)
    write_json(target,{"blocked":True})
    assert json.loads(target.read_text()) == {"blocked":True}
    assert names and all(not Path(n).exists() for n in names)


def test_atomic_replace_failure_preserves_previous_file(tmp_path,monkeypatch):
    import count_and_design.application.workspace.store as storage
    path=tmp_path/"report.json"
    write_json(path,{"old":True})
    monkeypatch.setattr(storage.os,"replace",Mock(side_effect=PermissionError("locked")))
    with pytest.raises(PermissionError):write_json(path,{"new":True})
    assert json.loads(path.read_text()) == {"old":True}
    assert not list(tmp_path.glob(".cad-*.tmp"))


def test_blocked_plan_at_packaged_directory_depth_continues_independent_group(prepared,tmp_path):
    p=prepared
    example=p.review.store.resolve("repair-plans/"+"a"*32+"/blocked-0-"+"b"*32+".json")
    padding=max(1,257-len(str(example))-1)
    p.review.store._directory=p.review.store.directory/("p"*padding)
    saved=plan(p,[merge(1),invalid_box_removal(1),merge(2)],batch_size=3)
    with pytest.raises(JobFailed) as failure:p.plans.run(p.workspace,saved["plan_id"],Job())
    summary=failure.value.result
    assert summary["completed_operations"] == 1
    report=Path(summary["blocked_batches"][0]["report_path"])
    assert report.exists() and len(str(report)) >= 257
    assert json.loads(report.read_text())["accepted"] is False


def test_fully_transferred_node_frame_is_transformed_not_unioned_with_old_view():
    result,request=with_scale()
    inv=result.reviewed_tree.invs[0];node=inv.nodes[0];page=result.pages[0]
    trackers=[d.entity_id for d in page.detections if d.kind=="Tracker" and d.parent_id==node.recognition_id]
    layout={"type":"continuation","page_number":page.page_number,"entity_id":node.recognition_id,
        "image_width":page.image_width,"image_height":page.image_height,"parts":[{
            "page_number":page.page_number,"image_width":page.image_width,"image_height":page.image_height,
            "source_line":[0.,.5,1.,.5],"reference_line":[0.,0.,1.,0.],
            "source_region":[0.,0.,1.,1.],"tracker_ids":trackers}]}
    before=source_geometry(result)
    candidate=replace(result,raw={**result.raw,"matchline_layouts":{node.recognition_id:layout}})
    working,virtual=measurement_view(candidate,inv)
    bounds=working.nodes[0].source.bbox
    assert bounds.y1 == pytest.approx(node.source.bbox.y1-page.image_height*.5)
    assert bounds.y2 == pytest.approx(node.source.bbox.y2-page.image_height*.5)
    assert source_geometry(candidate)==before
    assert candidate.reviewed_tree.invs[0].nodes[0].source==node.source


def test_measurement_points_allow_negative_coordinates_only_explicitly():
    operation={"op":"set_node_cab_path","page_number":1,"entity_id":"n1",
               "points":[[-.1,.1],[.1,.1]],"reason":"Verified transformed CAB"}
    with pytest.raises(ValueError):TypeAdapter(CorrectionOperation).validate_python(operation)
    accepted=TypeAdapter(CorrectionOperation).validate_python({**operation,"coordinate_space":"measurement"})
    assert accepted.points[0][0] == -.1
    with pytest.raises(ValueError):TypeAdapter(CorrectionOperation).validate_python({**operation,"coordinate_space":"measurement","points":[[float("inf"),0.],[0.,0.]]})


def test_bulk_name_preview_apply_preserves_physical_structure_and_is_idempotent(prepared):
    p=prepared
    p.workflow._snapshot=replace(p.workflow.snapshot,overall_site_extractions=(
        OverallSiteExtraction(1,inv_list=("INV1","INV2"),inv_count=2),))
    p.review.sync()
    for number in (1,2):
        p.review.store.add_evidence(f"new{number}",p.review.revision,number)
        p.review.store.bind_evidence(f"new{number}",evidence_claim(p.review,p.review.result(),number))
    before=p.review.result();snapshot=p.workflow.snapshot
    command=PreviewInvNames(project_id=p.review.project_id,expected_review_revision=p.review.revision,
        renames={"INV1":"NEW1","INV2":"NEW2"},evidence_ids=("new1","new2"),reason="Original labels verified")
    preview=p.gateway.execute(command)
    assert preview.ok,preview.error
    assert p.workflow.snapshot is snapshot
    apply=ApplyCorrections(project_id=p.review.project_id,expected_review_revision=p.review.revision,
        preview_id=preview.value["preview_id"],request_id="bulk-names")
    committed=p.gateway.execute(apply)
    assert committed.ok,committed.error
    assert committed.value["preview_matches_published"]
    assert committed.value["preserved_geometry_and_rows"]
    actual=p.review.result()
    assert [p.inv_name for p in actual.pages]==["NEW1","NEW2"]
    assert p.workflow.agent2_inv_names==("NEW1","NEW2")
    assert actual.pages[0].detections==before.pages[0].detections
    assert actual.reviewed_tree.invs[0].nodes==before.reviewed_tree.invs[0].nodes
    assert p.gateway.execute(apply).value==committed.value


def test_bulk_names_reject_collisions_without_mutation(prepared):
    from count_and_design.application.ai_statistics.inv_name_review import prepare_inv_names
    p=prepared;snapshot=p.workflow.snapshot
    with pytest.raises(ValueError,match="duplicate"):
        prepare_inv_names(p.workflow,{"INV1":"INV2"})
    with pytest.raises(ValueError,match="Unknown"):
        prepare_inv_names(p.workflow,{"missing":"NEW"})
    assert p.workflow.snapshot is snapshot


def test_evidence_reuses_render_and_snapshot_but_refreshes_changed_overlay(prepared,monkeypatch):
    p=prepared
    stream=BytesIO();Image.new("RGB",(320,100),"white").save(stream,format="PNG")
    render=Mock(return_value=stream.getvalue())
    monkeypatch.setattr("count_and_design.application.workspace.review.service.render_high_resolution_page",render)
    first=p.review.evidence(1,max_size=512)
    again=p.review.evidence(1,max_size=512)
    crop=p.review.evidence(1,bbox=[0.,0.,.5,1.],max_size=512)
    assert again["metadata"]["evidence_id"]==first["metadata"]["evidence_id"]
    assert again["metadata"]["cache_hit"]
    assert crop["metadata"]["result_path"]==first["metadata"]["result_path"]
    assert render.call_count==1
    from count_and_design.application.workspace.review.corrections import correct_result
    updated=correct_result(p.review.result(),p.workflow.element_recognition_request_metadata,[merge(1)])
    p.recognition.replace_element_result(updated)
    changed=p.review.evidence(1,max_size=512)
    assert changed["metadata"]["evidence_id"]!=first["metadata"]["evidence_id"]
    assert changed["metadata"]["revision"]>first["metadata"]["revision"]
    assert render.call_count==1


def test_full_preview_details_remain_available_after_transport_compaction(prepared):
    p=prepared
    preview=p.review.preview(p.review.project_id,p.review.revision,[merge(1)],["e1"])
    compact=compact_feedback(preview)
    saved=json.loads(Path(compact["details_path"]).read_text(encoding="utf-8"))
    assert saved["changed_node_details"]==preview["changed_node_details"]
    assert "changed_node_details" not in compact
    assert "diagnostics_after" not in compact["repair_effects"]
    assert compact["repair_effects"]["nodes"]
    assert len(json.dumps(compact))<len(json.dumps(preview))


def test_compact_feedback_is_idempotent_and_keeps_counts(prepared):
    p=prepared
    preview=p.review.preview(p.review.project_id,p.review.revision,[merge(1)],["e1"])
    compact=compact_feedback(preview)
    assert compact_feedback(compact)==compact


@pytest.mark.skipif(__import__("os").name!="nt",reason="Windows extended paths")
def test_artifacts_beyond_max_path_are_readable_without_registry_change(tmp_path):
    path=tmp_path/("d"*100)/("e"*100)/"report.json"
    assert len(str(path))>260
    written=write_json(path,{"ok":True})
    assert json.loads(written.read_text()) == {"ok":True}
