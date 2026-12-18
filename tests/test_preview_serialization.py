"""Regression: nested recognition enums must survive the preview JSON boundary."""
import json

import pytest

from test_codex_integration import addition, app as app, drawing as drawing, prepared as prepared


pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_preview_nested_node_details_are_json_safe_and_preserve_live_state(prepared):
    workflow, _, session = prepared
    workflow.update_overall_site_orientation("P-N")
    evidence = session.evidence(1)["metadata"]
    before = session.result()
    preview = session.preview(session.project_id, session.revision,
                              [addition()], [evidence["evidence_id"]])
    wire = json.loads(json.dumps({"result": preview}))
    detail = wire["result"]["changed_node_details"][0]
    assert detail["recognition_id"] == "n1"
    assert isinstance(detail["state"], str)
    assert detail["rows"]
    assert all(isinstance(row["state"], str) for row in detail["rows"])
    assert detail["rows"][0]["recognition_id"]
    assert detail["tracker_counts"][0]["tracker_count"] == 2
    assert session.result() is before
    receipt = session.apply(session.project_id, session.revision,
                            preview["preview_id"], "json-preview-regression")
    assert receipt["preview_matches_published"]
    assert receipt["repair_checks"]["derived_trackers"] == 2
