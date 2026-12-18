"""Application-owned repair plans: atomicity, scoped evidence and crash recovery."""

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from threading import Event
from unittest.mock import Mock

from PIL import Image
import pytest

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection, ElementPageResult, ElementRecognitionResult, NodeStringTableRow,
    PanelOrientation, TrackerDefinition,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft, NodeDraft, PageClassification, PageClassificationResult, ReviewedTree, SourceReference,
)
from count_and_design.application.workspace.contracts import StartRepairPlan, GetRepairPlan, CancelRecognition
from count_and_design.application.workspace.jobs import JobCancelled, JobFailed
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.repair_plans import RepairPlans, delta
from count_and_design.application.workspace.review.repair_scope import (
    batch_operations, evidence_claim, operation_scope, parameter_binding, scope_fingerprint,
)
from support_workspace import make_workspace

pytestmark = pytest.mark.unit


def merge(page):
    return {"op": "merge_trackers", "page_number": page, "entity_id": f"a{page}",
            "other_entity_id": f"b{page}", "fragments_confirmed": True,
            "reason": "Original confirms both halves of one physical table"}


class Job:
    def __init__(self, cancel_after=None):
        self.completed = 0
        self.cancel_after = cancel_after

    def raise_if_cancelled(self):
        if self.cancel_after is not None and self.completed >= self.cancel_after:
            raise JobCancelled("Requested interruption")

    def progress(self, completed, total, detail):
        self.completed = completed


@pytest.fixture
def prepared(tmp_path):
    path = tmp_path / "drawing.pdf"
    path.write_bytes(b"fixed drawing bytes; rendering is stubbed in image tests")
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(path, 2)
    workflow.complete_page_classification(PageClassificationResult(pages=tuple(
        PageClassification(n, "Array Layout") for n in (1, 2))))
    workflow.configure_element_recognition((TrackerDefinition("2-string", 2, total_count=2),),
        default_panel_orientation=PanelOrientation.POSITIVE_EAST, expected_inv_names=("INV1", "INV2"))
    pages, invs = [], []
    for number in (1, 2):
        name = f"INV{number}-CBX1"
        box = BoundingBox(0, 0, 200, 100)
        node = NodeDraft(name, recognition_id=f"n{number}", panel_orientation="P-E",
                         source=SourceReference(page_number=number, bbox=box),
                         ocr_string_count=2, has_ocr_string_count=True)
        detections = (
            ElementDetection(f"n{number}", "Node", 1., box, number, label=name),
            ElementDetection(f"a{number}", "Tracker", 1., BoundingBox(10, 10, 60, 30), number, parent_id=f"n{number}"),
            ElementDetection(f"b{number}", "Tracker", 1., BoundingBox(60, 10, 110, 30), number, parent_id=f"n{number}"),
            ElementDetection(f"box{number}", "Box", 1., BoundingBox(150, 10, 160, 20), number, parent_id=f"n{number}"))
        pages.append(ElementPageResult(number, f"INV{number}", 320, 100, detections=detections,
                                        table_rows=(NodeStringTableRow(name, 2),)))
        invs.append(InvDraft(f"INV{number}", page=number, nodes=(node,)))
    workflow.complete_element_recognition(ElementRecognitionResult(ReviewedTree(invs=tuple(invs)), pages=tuple(pages)))
    recognition, review, workspace, gateway = make_workspace(workflow, tmp_path / "review")
    review.sync()
    for number in (1, 2):
        review.store.add_evidence(f"e{number}", review.revision, number)
        review.store.bind_evidence(f"e{number}", evidence_claim(review, review.result(), number))
    yield SimpleNamespace(workflow=workflow, recognition=recognition, review=review, workspace=workspace,
                          gateway=gateway, plans=RepairPlans(review), source=path)
    workspace.shutdown()


def plan(prepared, operations=None, batch_size=1):
    review = prepared.review
    return prepared.plans.create(review.project_id, review.revision, operations or [merge(1), merge(2)],
                                 ["e1", "e2"], batch_size)


def test_parameter_binding_does_not_copy_or_render_lazy_page_images(prepared, monkeypatch):
    from count_and_design.application.ai_statistics import pdf_rendering
    from count_and_design.application.ai_statistics.models import LazyPageImages

    p = prepared
    baseline = parameter_binding(p.review)
    render = Mock(side_effect=AssertionError("Parameter hashing must not render PDF pages"))
    monkeypatch.setattr(pdf_rendering, "render_high_resolution_page", render)
    lazy = LazyPageImages(p.source, 2, width=320, height=100)
    classification = replace(p.workflow.snapshot.page_classification,
                             page_images=lazy, thumbnails={1: b"thumbnail"})
    p.workflow._snapshot = replace(p.workflow.snapshot, page_classification=classification)
    assert parameter_binding(p.review) == baseline
    assert evidence_claim(p.review, p.review.result(), 1)["context"]
    lazy._cache[1] = b"rendered later"
    assert parameter_binding(p.review) == baseline
    render.assert_not_called()
    changed = replace(classification.pages[0], page_type="Other")
    p.workflow._snapshot = replace(p.workflow.snapshot, page_classification=replace(
        classification, pages=(changed, *classification.pages[1:])))
    assert parameter_binding(p.review) != baseline


def test_complete_plan_is_one_background_submission(prepared):
    p = prepared
    command = StartRepairPlan(project_id=p.review.project_id,
        expected_review_revision=p.review.revision, operations=(merge(1), merge(2)),
        evidence_ids=("e1", "e2"), batch_size=1, request_id="whole-plan")
    result = p.gateway.execute(command)
    assert result.ok, result.error
    status = p.workspace.jobs.wait(result.operation_id, 10)
    assert status is not None and status.status == "succeeded", p.workspace.jobs.result(result.operation_id)
    saved = p.plans.load(result.value["plan_id"])
    assert saved["next_batch"] == 2 and saved["completed_operations"] == 2
    assert saved["status"] == "completed"
    assert all(r["preview_matches_published"] for r in saved["receipts"])
    assert all(len([d for d in page.detections if d.kind == "Tracker"]) == 1 for page in p.review.result().pages)
    # Same request returns the original job rather than executing the plan again.
    again = p.gateway.execute(command)
    assert again.ok and again.operation_id == result.operation_id
    state = p.gateway.query(GetRepairPlan(project_id=p.review.project_id, plan_id=saved["plan_id"]))
    assert state.ok and state.value["can_resume"] is False


def test_cancel_and_resume_does_not_replay_published_batches(prepared):
    p = prepared
    saved = plan(p)
    with pytest.raises(JobCancelled):
        p.plans.run(p.workspace, saved["plan_id"], Job(cancel_after=1))
    stopped = p.plans.load(saved["plan_id"])
    assert stopped["next_batch"] == 1 and stopped["status"] == "cancelled"
    first = p.review.result().pages[0]
    finished = p.plans.run(p.workspace, saved["plan_id"], Job())
    assert finished["status"] == "completed" and finished["completed_operations"] == 2
    assert p.review.result().pages[0] == first
    assert len(p.plans.load(saved["plan_id"])["receipts"]) == 2


def test_changed_pending_target_blocks_then_accepts_only_fresh_target_evidence(prepared):
    p = prepared
    saved = plan(p)
    with pytest.raises(JobCancelled):
        p.plans.run(p.workspace, saved["plan_id"], Job(cancel_after=1))
    changed = correct_result(p.review.result(), p.workflow.element_recognition_request_metadata, [{
        "op": "update_detection", "page_number": 2, "entity_id": "a2", "bbox": [.03, .1, .19, .3],
        "reason": "Manually corrected source boundary"}])
    p.recognition.replace_element_result(changed)
    with pytest.raises(ValueError, match="Reviewed target changed"):
        p.plans.run(p.workspace, saved["plan_id"], Job())
    assert p.plans.load(saved["plan_id"])["next_batch"] == 1
    p.review.sync()
    p.review.store.add_evidence("fresh2", p.review.revision, 2)
    p.review.store.bind_evidence("fresh2", evidence_claim(p.review, p.review.result(), 2))
    manifest = p.plans.load(saved["plan_id"])
    p.plans.refresh(manifest, ["fresh2"])
    assert p.plans.run(p.workspace, manifest["plan_id"], Job())["status"] == "completed"


def test_lost_publication_response_is_reconciled_before_retry(prepared, monkeypatch):
    p = prepared
    saved = plan(p)
    original = p.recognition.publish_prepared_repair
    calls = []

    def lose_response(candidate):
        calls.append(candidate)
        original(candidate)
        raise RuntimeError("Lost response after commit")

    monkeypatch.setattr(p.recognition, "publish_prepared_repair", lose_response)
    with pytest.raises(RuntimeError, match="Lost response"):
        p.plans.run(p.workspace, saved["plan_id"], Job())
    pending = p.plans.load(saved["plan_id"])
    assert pending["pending"] and pending["next_batch"] == 0
    monkeypatch.setattr(p.recognition, "publish_prepared_repair", original)
    assert p.plans.run(p.workspace, saved["plan_id"], Job())["status"] == "completed"
    assert len(calls) == 1
    assert p.plans.load(saved["plan_id"])["receipts"][0]["recovered"] is True


def test_precommit_failure_can_retry_without_losing_plan(prepared, monkeypatch):
    p = prepared
    saved = plan(p)
    original = p.recognition.publish_prepared_repair
    monkeypatch.setattr(p.recognition, "publish_prepared_repair", Mock(side_effect=RuntimeError("Before commit")))
    with pytest.raises(RuntimeError, match="Before commit"):
        p.plans.run(p.workspace, saved["plan_id"], Job())
    monkeypatch.setattr(p.recognition, "publish_prepared_repair", original)
    assert p.plans.run(p.workspace, saved["plan_id"], Job())["completed_operations"] == 2
    assert len(list((p.plans.path(saved["plan_id"]).parent / "batch-0").glob("p*.json"))) == 2


def test_new_errors_block_whole_node_group_without_partial_publication(prepared):
    p = prepared
    operations = [merge(1), {"op": "delete_detection", "page_number": 1,
                             "entity_id": "box1", "reason": "Test an invalid combined repair"}]
    saved = plan(p, operations, batch_size=2)
    before = p.review.result()
    with pytest.raises(JobFailed, match="dependency groups blocked") as failure:
        p.plans.run(p.workspace, saved["plan_id"], Job())
    assert p.review.result() == before
    current = p.plans.load(saved["plan_id"])
    assert current["next_batch"] == 0
    assert current["status"] == "blocked"
    blocked = failure.value.result["blocked_batch"]
    assert blocked["published"] is False
    assert blocked["page_numbers"] == [1]
    assert blocked["introduced_records"]
    assert Path(blocked["report_path"]).is_file()
    assert p.plans.summary(current)["blocked_batch"] == blocked


def test_node_groups_are_atomic_and_cross_node_reparent_links_both(prepared):
    result = prepared.review.result()
    first = {"op": "rename_node", "page_number": 1, "entity_id": "n1", "name": "x", "reason": "Verified"}
    operations = [first, merge(2), merge(1)]
    batches = batch_operations(result, operations, batch_size=2)
    assert batches == [[first, merge(1)], [merge(2)]]
    with pytest.raises(ValueError, match="cannot be split atomically"):
        batch_operations(result, [first, merge(1)], batch_size=1)
    reparent = {"op": "update_detection", "page_number": 1, "entity_id": "a1", "parent_id": "n1"}
    assert operation_scope(result, reparent) == {"node:1:n1"}


def test_page_wide_changes_join_all_local_groups(prepared):
    operation = {"op": "rename_inv", "page_number": 1, "name": "INV1", "reason": "Verified"}
    with pytest.raises(ValueError, match="cannot be split atomically"):
        batch_operations(prepared.review.result(), [merge(1), operation], batch_size=1)


def test_evidence_reuse_avoids_rendering_and_rejects_changed_scope(prepared, monkeypatch):
    p = prepared
    stream = BytesIO()
    Image.new("RGB", (320, 100), "white").save(stream, format="PNG")
    render = Mock(return_value=stream.getvalue())
    monkeypatch.setattr("count_and_design.application.workspace.review.service.render_high_resolution_page", render)
    evidence = p.review.evidence(2, max_size=256)["metadata"]["evidence_id"]
    saved = plan(p)
    with pytest.raises(JobCancelled):
        p.plans.run(p.workspace, saved["plan_id"], Job(cancel_after=1))
    assert p.review.store.evidence_entry(evidence) is None  # overlay revision expired
    p.review.check_preview_evidence(p.review.project_id, p.review.revision, [merge(2)], [evidence])
    assert render.call_count == 1
    with pytest.raises(ValueError, match="stale"):
        p.review.check_preview_evidence(p.review.project_id, p.review.revision, [merge(1)], ["e1"])


@pytest.mark.parametrize("change", ["source", "parameters"])
def test_source_and_parameter_changes_block_resume(prepared, change):
    p = prepared
    saved = plan(p)
    if change == "source":
        p.source.write_bytes(b"different drawing")
    else:
        p.workflow.configure_element_recognition((TrackerDefinition("one", 1),),
            default_panel_orientation=PanelOrientation.POSITIVE_WEST)
    with pytest.raises(ValueError):
        p.plans.run(p.workspace, saved["plan_id"], Job())


def test_geometry_configuration_change_requires_a_new_plan(prepared, monkeypatch):
    from count_and_design.application.config import GeometryConfig
    saved = plan(prepared)
    config = GeometryConfig.from_env()
    changed = replace(config, agent3_overlap_issue_iou=config.agent3_overlap_issue_iou / 2)
    monkeypatch.setattr(GeometryConfig, "from_env", classmethod(lambda cls: changed))
    with pytest.raises(ValueError, match="parameters"):
        prepared.plans.run(prepared.workspace, saved["plan_id"], Job())


def test_plan_can_move_to_a_reopened_review_store_without_reimporting_state(prepared, tmp_path):
    from count_and_design.application.workspace.review.service import ReviewService
    p = prepared
    saved = plan(p)
    with pytest.raises(JobCancelled):
        p.plans.run(p.workspace, saved["plan_id"], Job(cancel_after=1))
    reopened = ReviewService(p.recognition, directory=tmp_path / "new-session")
    reopened.sync()
    plans = RepairPlans(reopened)
    restored = plans.adopt(saved["plan_path"])
    assert restored["project_id"] != saved["project_id"]
    assert plans.run(SimpleNamespace(write_lock=p.workspace.write_lock), restored["plan_id"], Job())["status"] == "completed"
    assert plans.adopt(saved["plan_path"])["status"] == "completed"  # old copy cannot reset the newer cursor


def test_incremental_validation_and_delta_audit(prepared, monkeypatch):
    p = prepared
    saved = plan(p)
    calls = []
    original = p.workflow.validate_element_result
    original_plan_bytes = p.plans.path(saved["plan_id"]).read_bytes()

    def capture(result):
        calls.append(len(result.pages))
        return original(result)

    monkeypatch.setattr(p.workflow, "validate_element_result", capture)
    p.plans.run(p.workspace, saved["plan_id"], Job())
    assert calls == [1, 1, 1, 1, 2]  # before/after scopes, one final full check
    prepared_record = json.loads(Path(p.plans.load(saved["plan_id"])["receipts"][0]["audit_path"]).read_text())
    assert "before" not in prepared_record and "after" not in prepared_record
    assert prepared_record["schema_version"] == "repair-delta-v1"
    assert not any(change["path"] == ["pages", 2] for change in prepared_record["changes"])
    assert prepared_record["baseline_path"] == saved["baseline_path"]
    assert p.plans.path(saved["plan_id"]).read_bytes() == original_plan_bytes
    events = [json.loads(path.read_text()) for path in (p.plans.path(saved["plan_id"]).parent / "events").glob("*.json")]
    assert events and all("batches" not in event["changes"] for event in events)


def test_modified_plan_operations_are_rejected(prepared):
    saved = plan(prepared)
    saved["batches"][0][0]["other_entity_id"] = "box1"
    prepared.plans.save(saved)
    with pytest.raises(ValueError, match="approved operations changed"):
        prepared.plans.load(saved["plan_id"])


def test_corrupt_progress_journal_is_not_silently_replayed(prepared):
    saved = plan(prepared)
    with pytest.raises(JobCancelled):
        prepared.plans.run(prepared.workspace, saved["plan_id"], Job(cancel_after=1))
    event_path = next((prepared.plans.path(saved["plan_id"]).parent / "events").glob("*.json"))
    event = json.loads(event_path.read_text())
    event["changes"]["next_batch"] = 99
    event_path.write_text(json.dumps(event), encoding="utf-8")
    with pytest.raises(ValueError, match="journal is inconsistent"):
        prepared.plans.load(saved["plan_id"])


def test_complete_plan_can_exceed_one_batch_limit(prepared):
    p = prepared
    operations = [{"op": "rename_node", "page_number": number, "entity_id": f"n{number}",
                   "name": f"INV{number}-CBX1", "reason": "Verified label"}
                  for number in (1, 2) for _ in range(200)]
    saved = plan(p, operations, batch_size=300)
    assert saved["operation_count"] == 400
    assert [len(batch) for batch in saved["batches"]] == [200, 200]


def test_geometry_is_rebuilt_once_for_combined_node_operations(prepared, monkeypatch):
    from count_and_design.application.workspace.review import corrections
    build = Mock(wraps=corrections._build_node)
    monkeypatch.setattr(corrections, "_build_node", build)
    operations = [merge(1), {"op": "delete_detection", "page_number": 1, "entity_id": "box1", "reason": "Verified replacement"},
                  {"op": "add_detection", "page_number": 1, "kind": "Box", "parent_id": "n1",
                   "bbox": [150/320, .1, .5, .2], "reason": "Verified symbol"}]
    saved = plan(prepared, operations, batch_size=3)
    result = prepared.plans.run(prepared.workspace, saved["plan_id"], Job())
    assert result["next_batch"] == 1
    assert build.call_count == 1
    assert build.call_args.args[1] == "n1"
    assert result["status"] == "completed_needs_review"  # second page still needs its own repair


def test_stale_evidence_remains_valid_for_unchanged_sibling_on_same_page(prepared):
    p = prepared
    result = p.review.result()
    first, second = result.pages
    def shifted(box):
        return BoundingBox(box.x1 + 200, box.y1, box.x2 + 200, box.y2)
    moved_node = replace(result.reviewed_tree.invs[1].nodes[0],
                         source=SourceReference(page_number=1, bbox=shifted(result.reviewed_tree.invs[1].nodes[0].source.bbox)))
    tree = replace(result.reviewed_tree, invs=(replace(result.reviewed_tree.invs[0],
        nodes=(*result.reviewed_tree.invs[0].nodes, moved_node)),))
    first = replace(first, image_width=640,
                    detections=(*first.detections, *(replace(d, page_number=1, bbox=shifted(d.bbox)) for d in second.detections)),
                    table_rows=(*first.table_rows, *second.table_rows))
    p.recognition.replace_element_result(replace(result, reviewed_tree=tree, pages=(first,)))
    p.review.sync()
    p.review.store.add_evidence("sibling", p.review.revision, 1)
    p.review.store.bind_evidence("sibling", evidence_claim(p.review, p.review.result(), 1))
    sibling_before = p.review.result().reviewed_tree.invs[0].nodes[1]
    result = correct_result(p.review.result(), p.workflow.element_recognition_request_metadata, [{
        "op": "rename_node", "page_number": 1, "entity_id": "n1", "name": "INV1-CBX99", "reason": "Verified rename"}])
    p.recognition.replace_element_result(result)
    p.review.sync()
    assert p.review.result().reviewed_tree.invs[0].nodes[1] == sibling_before
    p.review.check_preview_evidence(p.review.project_id, p.review.revision, [dict(merge(2), page_number=1)], ["sibling"])


def test_uncertain_commit_with_external_change_is_not_replayed(prepared, monkeypatch):
    p = prepared
    saved = plan(p)
    original = p.recognition.publish_prepared_repair

    def uncertain(candidate):
        original(candidate)
        raise RuntimeError("Response lost")

    monkeypatch.setattr(p.recognition, "publish_prepared_repair", uncertain)
    with pytest.raises(RuntimeError):
        p.plans.run(p.workspace, saved["plan_id"], Job())
    monkeypatch.setattr(p.recognition, "publish_prepared_repair", original)
    current = p.review.result()
    changed = replace(current, pages=(replace(current.pages[0], detections=tuple(
        replace(d, bbox=BoundingBox(11, 10, 110, 30)) if d.entity_id == "a1" else d
        for d in current.pages[0].detections)), current.pages[1]))
    p.recognition.replace_element_result(changed)
    with pytest.raises(ValueError, match="differs from both prepared states"):
        p.plans.run(p.workspace, saved["plan_id"], Job())


def test_cancellation_is_accepted_while_a_batch_is_committing(prepared, monkeypatch):
    p = prepared
    entered, release = Event(), Event()
    original = p.recognition.publish_prepared_repair

    def hold(candidate):
        entered.set()
        if not release.wait(10):
            raise RuntimeError("Test did not release batch")
        original(candidate)

    monkeypatch.setattr(p.recognition, "publish_prepared_repair", hold)
    started = p.gateway.execute(StartRepairPlan(project_id=p.review.project_id,
        expected_review_revision=p.review.revision, operations=(merge(1), merge(2)),
        evidence_ids=("e1", "e2"), batch_size=1))
    assert started.ok, started.error
    try:
        assert entered.wait(10)
        cancelled = p.gateway.execute(CancelRecognition(job_id=started.operation_id))
        assert cancelled.ok
    finally:
        release.set()
    status = p.workspace.jobs.wait(started.operation_id, 10)
    assert status.status == "cancelled"
    assert p.plans.load(started.value["plan_id"])["next_batch"] == 1


def test_project_switch_does_not_write_old_plan_into_new_project(prepared, tmp_path):
    p = prepared
    saved = plan(p)
    old_path = p.plans.path(saved["plan_id"])
    replacement = tmp_path / "other.pdf"
    replacement.write_bytes(b"different project")

    class SwitchProject(Job):
        def progress(self, completed, total, detail):
            super().progress(completed, total, detail)
            p.recognition.load_pdf(replacement, 1)
            p.review.sync()

    with pytest.raises(ValueError, match="No element recognition result"):
        p.plans.run(p.workspace, saved["plan_id"], SwitchProject())
    assert p.review.project_id != saved["project_id"]
    assert p.plans.read_path(old_path)[0]["status"] == "blocked"
    assert not p.review.store.resolve(f"repair-plans/{saved['plan_id']}/plan.json").exists()


def test_blocked_job_retains_report_and_prior_successful_batch(prepared):
    p = prepared
    before = p.review.result()
    operations = (merge(2), merge(1), {
        "op": "delete_detection", "page_number": 1, "entity_id": "box1",
        "reason": "Test rejection after an independent successful batch"})
    started = p.gateway.execute(StartRepairPlan(
        project_id=p.review.project_id, expected_review_revision=p.review.revision,
        operations=operations, evidence_ids=("e1", "e2"), batch_size=2,
        request_id="block-with-diagnostics"))
    assert started.ok, started.error
    job_id = started.operation_id
    status = p.workspace.jobs.wait(job_id, 10)
    assert status.status == "failed"
    result = p.workspace.jobs.result(job_id)
    assert result["status"] == "blocked"
    assert result["completed_operations"] == 1
    assert result["next_batch"] == 1
    assert result["blocked_batch"]["batch_index"] == 1
    assert result["blocked_batch"]["published"] is False
    assert p.review.result().pages[0] == before.pages[0]
    saved = p.plans.load(result["plan_id"])
    assert len(saved["receipts"]) == 1
    assert saved["receipts"][0]["preview_matches_published"]


def invalid_box_removal(number):
    return {"op": "delete_detection", "page_number": number,
            "entity_id": f"box{number}", "reason": "Exercise an unsafe atomic group"}


def test_ready_groups_use_one_packed_publication(prepared):
    p = prepared
    saved = plan(p, [merge(1), merge(2)], batch_size=300)
    summary = p.plans.run(p.workspace, saved["plan_id"], Job())
    assert summary["status"] == "completed"
    assert summary["completed_operations"] == 2
    assert summary["receipt_summary"]["published_batches"] == 1
    assert summary["execution_metrics"]["candidate_checks"] == 1
    assert summary["blocked_batches"] == []
    assert summary["execution_metrics"]["execution_seconds"] >= 0


def test_blocked_packed_group_does_not_hold_independent_successor(prepared, monkeypatch):
    p = prepared
    saved = plan(p, [merge(1), invalid_box_removal(1), merge(2)], batch_size=3)
    before = p.review.result()
    publish = Mock(wraps=p.recognition.publish_prepared_repair)
    monkeypatch.setattr(p.recognition, "publish_prepared_repair", publish)
    with pytest.raises(JobFailed) as failure:
        p.plans.run(p.workspace, saved["plan_id"], Job())
    summary = failure.value.result
    assert summary["completed_operations"] == 1
    assert summary["deferred_operation_count"] == 2
    assert summary["pending_operation_count"] == 0
    assert summary["execution_metrics"]["candidate_checks"] == 3
    assert summary["execution_metrics"]["split_batches"] == 1
    assert len(summary["blocked_batches"]) == 1
    assert summary["blocked_batches"][0]["page_numbers"] == [1]
    assert p.review.result().pages[0] == before.pages[0]
    assert len(p.review.result().pages[1].detections) == len(before.pages[1].detections) - 1
    assert publish.call_count == 1
    assert summary["receipt_summary"]["preview_matches_published"]
    # Explicit retry evaluates only deferred work and never republishes page 2.
    with pytest.raises(JobFailed):
        p.plans.run(p.workspace, saved["plan_id"], Job())
    assert publish.call_count == 1
    current = p.plans.load(saved["plan_id"])
    assert current["completed_operations"] == 1
    assert current["operation_count"] == 3
    assert len(current["receipts"]) == 1


def test_multiple_blocked_atomic_groups_keep_separate_reports(prepared):
    p = prepared
    saved = plan(p, [merge(1), invalid_box_removal(1), merge(2), invalid_box_removal(2)], batch_size=4)
    before = p.review.result()
    with pytest.raises(JobFailed) as failure:
        p.plans.run(p.workspace, saved["plan_id"], Job())
    blocked = failure.value.result["blocked_batches"]
    assert [b["page_numbers"] for b in blocked] == [[1], [2]]
    assert len({b["report_path"] for b in blocked}) == 2
    assert all(Path(b["report_path"]).is_file() and not b["published"] for b in blocked)
    assert p.review.result() == before
    current = p.plans.load(saved["plan_id"])
    assert current["completed_operations"] == 0 and len(current["deferred_groups"]) == 2
    current["deferred_groups"][0]["operations"][0]["reason"] = "Unapproved modification"
    p.plans.save(current)
    with pytest.raises(ValueError, match="approved scopes or guards changed"):
        p.plans.load(saved["plan_id"])


def test_lost_commit_after_deferred_group_is_recovered_once(prepared, monkeypatch):
    p = prepared
    saved = plan(p, [merge(1), invalid_box_removal(1), merge(2)], batch_size=3)
    original = p.recognition.publish_prepared_repair
    calls = []
    def lose(candidate):
        calls.append(candidate)
        original(candidate)
        raise RuntimeError("Lost independent commit response")
    monkeypatch.setattr(p.recognition, "publish_prepared_repair", lose)
    with pytest.raises(RuntimeError, match="Lost independent"):
        p.plans.run(p.workspace, saved["plan_id"], Job())
    monkeypatch.setattr(p.recognition, "publish_prepared_repair", original)
    with pytest.raises(JobFailed):
        p.plans.run(p.workspace, saved["plan_id"], Job())
    current = p.plans.load(saved["plan_id"])
    assert len(calls) == 1
    assert current["completed_operations"] == 1
    assert current["receipts"][0]["recovered"]
    assert len(current["deferred_groups"]) == 1


def test_operational_failure_stops_instead_of_deferring(prepared, monkeypatch):
    p = prepared
    saved = plan(p, [merge(1), merge(2)], batch_size=1)
    before = p.review.result()
    publish = Mock(side_effect=RuntimeError("Storage unavailable"))
    monkeypatch.setattr(p.recognition, "publish_prepared_repair", publish)
    with pytest.raises(RuntimeError, match="Storage unavailable"):
        p.plans.run(p.workspace, saved["plan_id"], Job())
    current = p.plans.load(saved["plan_id"])
    assert publish.call_count == 1
    assert p.review.result() == before
    assert current["next_batch"] == 0
    assert not current.get("deferred_groups")
