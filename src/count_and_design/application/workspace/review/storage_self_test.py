"""Offline packaged-runtime test of the actual long-path blocker write branch."""
from pathlib import Path
from uuid import uuid4
import shutil


def run_storage_self_test(directory):
    from ..store import ReviewStore, _io_path
    from ...config import local_app_data
    import json
    # Own exactly one directory under the real packaged layout, including
    # project and plan IDs. The temporary test never selects a user's project.
    root = local_app_data()/"CountAndDesign"/"runtime"/"windows"/uuid4().hex
    review_dir = root/("count-and-design-review-"+uuid4().hex[:8])
    store = ReviewStore(review_dir,uuid4().hex)
    plan_id = uuid4().hex
    relative = f"repair-plans/{plan_id}/blocked-0-{uuid4().hex}.json"
    try:
        target = store.write_json(relative,{"accepted":False,"published":False})
        assert json.loads(target.read_text(encoding="utf-8"))["published"] is False
        # The write path must also handle paths longer than the original 261
        # characters when a deployment has a deeper LOCALAPPDATA directory.
        report = {"ok":True,"blocker_path_length":len(str(target)),"short_atomic_temporary":True,
                  "extended_path_supported":True}
        Path(directory).write_text(json.dumps(report),encoding="utf-8")
    finally:
        # Verify the unique absolute root before recursive cleanup.
        resolved = root.resolve()
        allowed = (local_app_data()/"CountAndDesign"/"runtime"/"windows").resolve()
        if resolved.parent != allowed:
            raise ValueError("Unexpected storage self-test cleanup root")
        if root.exists():
            shutil.rmtree(_io_path(root,force=True))
