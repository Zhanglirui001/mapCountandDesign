"""Shared test fixtures and sample builders for the Count and Design suite.

Everything that used to be copy-pasted between test modules lives here: the
single ``QApplication``, the PNG factory, small model builders and the shared
project/report helpers.  Test modules should import these instead of
re-declaring private copies.
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from typing import Any

# Qt must be told to run headless before any test module imports PySide6.
# pytest loads conftest.py before collecting the test modules, so this is the
# single place where the platform is configured.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

import pytest

from count_and_design.application.ai_statistics import (
    NumStrDetail,
    OverallSiteExtraction,
    TrackerFieldValue,
    TrackerOcrFields,
    build_agent4_validation_input,
    reviewed_tree_to_validation_payload,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    OcrField,
    RackingEntryDraft,
    ReviewedTree,
    RowDraft,
    TrackerQuantity,
)


def _sample_row() -> RowDraft:
    return RowDraft(
        name="Row1",
        racking_entries=(
            RackingEntryDraft(rackings="3N", length_str="12str"),
            RackingEntryDraft(rackings="3S", length_str="1str_a"),
        ),
    )


def _sample_node(
    name: str,
    *,
    ocr_string_count: int,
    tracker_counts: tuple[tuple[str, int], ...],
    has_ocr_string_count: bool = True,
) -> NodeDraft:
    return NodeDraft(
        name=name,
        ocr_string_count=ocr_string_count,
        has_ocr_string_count=has_ocr_string_count,
        tracker_counts=tuple(
            TrackerQuantity(tracker_type=tracker_type, tracker_count=count)
            for tracker_type, count in tracker_counts
        ),
        rows=(_sample_row(),),
    )


def sample_agent3_reviewed_tree() -> ReviewedTree:
    return ReviewedTree(
        project_type="LYNX",
        length_identifiers=(
            OcrField(name="str", value="Fs6a"),
            OcrField(name="str_a", value="BYD"),
        ),
        invs=(
            InvDraft(
                name="INV1",
                page=12,
                nodes=(
                    _sample_node(
                        "Node1",
                        ocr_string_count=74,
                        tracker_counts=(("9-string", 5), ("13-string", 2)),
                    ),
                    _sample_node(
                        "Node2",
                        ocr_string_count=54,
                        tracker_counts=(("9-string", 6), ("13-string", 0)),
                    ),
                ),
            ),
            InvDraft(
                name="INV2",
                page=13,
                nodes=(
                    _sample_node(
                        "Node1",
                        ocr_string_count=72,
                        tracker_counts=(("9-string", 8), ("13-string", 0)),
                    ),
                    _sample_node(
                        "Node2",
                        ocr_string_count=247,
                        tracker_counts=(("9-string", 0), ("13-string", 19)),
                    ),
                ),
            ),
        ),
    )


def sample_agent2_extraction() -> OverallSiteExtraction:
    def field(label: str, value: str) -> TrackerFieldValue:
        return TrackerFieldValue(label=label, meaning="", value=value)

    return OverallSiteExtraction(
        page_number=1,
        tracker_ocr_fields=(
            TrackerOcrFields(
                module_model=field("MODULE MODEL", "Panel"),
                module_stc_dc_rating_w=field("POWER", "605W"),
                string_count=field("STRING COUNT", "0"),
                num_str=field("Num-STR", "9-STR, 13-STR"),
                num_str_details=(
                    NumStrDetail("9-STR", "19"),
                    NumStrDetail("13-STR", "21"),
                ),
            ),
        ),
    )


def sample_agent2_validation_payload() -> dict[str, object]:
    return build_agent4_validation_input((sample_agent2_extraction(),))


def sample_agent3_validation_payload() -> dict[str, object]:
    return reviewed_tree_to_validation_payload(sample_agent3_reviewed_tree())


# ---------------------------------------------------------------------------
# Shared fixtures and factories
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def offline_configuration(tmp_path_factory):
    keys = tuple(
        line.split("=", 1)[0].strip()
        for line in (_PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    )
    deployment = tmp_path_factory.mktemp("configuration") / "offline.env"
    deployment.touch()
    return keys, deployment


@pytest.fixture(autouse=True)
def isolated_configuration(monkeypatch, tmp_path, request, offline_configuration):
    """Offline tests must not inherit a developer's deployment or credentials.

    Discovery tests explicitly remove ENV_FILE and build their own filesystem.
    Live end-to-end tests can opt in with the live_configuration marker.
    """
    if request.node.get_closest_marker("live_configuration"):
        from count_and_design.application.config import load_configuration
        load_configuration()
        return
    from count_and_design.application import env

    keys, deployment = offline_configuration
    # The shipped defaults include live deployment endpoints. Keep offline
    # clients unconfigured until a test supplies its own endpoint.
    offline_defaults = env._defaults().copy()
    for key in (
        "EMBEDDING_BASE_URL", "MINERU_BASE_URL", "ROBOFLOW_API_URL", "LLM_BASE_URL",
        "COUNT_AND_DESIGN_OCR_BASE_URL", "UPDATER_GITLAB_API_BASE", "UPDATER_GITLAB_PROJECT_PATH",
    ):
        offline_defaults[key] = ""
    monkeypatch.setattr(env, "_defaults", lambda: offline_defaults)
    for key in keys:
        # Record even absent keys: a loader may add them without monkeypatch.
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)
    # Make discovery deterministic even for clients that explicitly bootstrap.
    monkeypatch.setenv("ENV_FILE", str(deployment))
    # GUI construction opens the history store even without importing a PDF.
    # Keep parallel tests (and schema migrations) away from the user's archive.
    monkeypatch.setenv("COUNT_DESIGN_HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setenv("MINERU_BASE_URL", "https://mineru.invalid")
    monkeypatch.setattr(env, "_last_report", env.env_load_report())


@pytest.fixture(scope="session")
def qapp() -> Any:
    """The single ``QApplication`` every GUI test shares."""

    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="session", autouse=True)
def _ensure_qapp(qapp: Any) -> Any:
    """Guarantee a ``QApplication`` exists before any test touches a widget."""

    return qapp


# ---------------------------------------------------------------------------
# Qt object lifetime
#
# A QObject may only be destroyed in the thread that owns it.  Qt enforces
# this for timers: QObjectPrivate::~QObjectPrivate refuses to unregister them
# from another thread (it warns "Timers cannot be stopped from another
# thread"), leaving a timer registered in the GUI thread's dispatcher that
# later fires at freed memory.  The window owns its view models until close,
# so production never hits that, but tests construct AppViewModel graphs and
# drop them.  Those graphs are reference cycles (bound callbacks, signal
# connections and the workspace session), so only the cyclic collector frees
# them - and the cyclic collector runs in whichever thread crosses the
# allocation threshold.  Recognition tests start dozens of worker threads, so
# a gen-2 collection routinely landed in a worker thread, finalized an
# AppViewModel (and its running 50 ms AI-statistics poll QTimer) there, and the
# next processEvents() in the GUI thread dispatched a timer event to the freed
# QTimer: an access violation that killed the xdist worker.
#
# Keep the automatic collector off for the session and collect explicitly from
# the main thread at the end of each module.  Worker threads then never
# finalize a Qt object, and a module's cycles are freed on the GUI thread
# before the next module (or worker thread) starts.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _cyclic_gc_owned_by_main_thread() -> Any:
    """Disable the automatic cyclic collector; teardown collects explicitly."""

    import gc

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()


@pytest.fixture(scope="module", autouse=True)
def _collect_cycles_after_module() -> Any:
    """Free the module's reference cycles on the main thread, deterministically.

    Only generation 0 is swept here: with the automatic collector off, a
    module's objects are still in generation 0 when the module ends, so the
    cheap sweep frees them without walking the whole (large) heap.  Anything
    that survived an earlier module stays alive until the session-end full
    collection, which is also the main thread.
    """

    import gc

    yield
    gc.collect(0)


def png_bytes(width: int = 400, height: int = 300, color: str = "white") -> bytes:
    """Build an in-memory PNG without touching the filesystem."""

    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def tr_fallback(_key: str, fallback: str) -> str:
    """Minimal translator for services that accept a ``tr`` callable."""

    return fallback


def wire_cu(size: str = "12AWG") -> Any:
    """A copper wire of ``size`` — the most repeated model literal in the suite."""

    from count_and_design.models import Wire

    return Wire(size, "Cu")


def models_response(model_ids: list[str], *, status_code: int = 200) -> Any:
    """A fake ``requests`` response listing available model ids."""

    from unittest.mock import Mock

    response = Mock(
        status_code=status_code,
        text="server error" if status_code >= 400 else "",
    )
    response.json.return_value = {
        "object": "list",
        "data": [{"id": model_id} for model_id in model_ids],
    }
    return response

# ---------------------------------------------------------------------------
# Test tier policy
#
# The suite has ~50 s of process-level tests (real Qt windows, spawned
# interpreters, multiprocessing). Running them on every edit is wasted work,
# so a bare ``pytest`` keeps to the fast tier and the slow tiers stay
# reachable through any explicit signal:
#
#     pytest                     # fast tier (deselects slow)
#     pytest -m slow             # heavy tier only (~20 s)
#     pytest --run-heavy         # everything
#     pytest tests/test_x.py     # exactly what was named

# The selection is a deselect, not a skip: nothing is silently reported as
# passing, and the deselected count is printed by pytest.
# ---------------------------------------------------------------------------

# "integration" only says "needs real Qt/processes" - many such tests are
# cheap.  "slow" is the cost switch: it is the ~20 s process-level tier.
# "e2e" is deliberately NOT deselected: those tests either drive a full UI flow
# in-process (~1 s) or self-skip when COUNT_AND_DESIGN_E2E_PDF is unset.
_HEAVY_MARKERS = frozenset({"slow"})


def pytest_addoption(parser):
    parser.addoption(
        "--run-heavy",
        action="store_true",
        default=False,
        help="Run every tier from a bare invocation (same as -m \"\").",
    )


def pytest_collection_modifyitems(config, items):
    """Keep a bare ``pytest`` on the fast tier."""

    option = config.option
    if option.run_heavy or option.markexpr or option.keyword:
        return
    if getattr(option, "lf", False):
        return
    if any(".py" in str(arg) for arg in config.args):
        return

    keep, dropped = [], []
    for item in items:
        (dropped if _HEAVY_MARKERS & set(item.keywords) else keep).append(item)
    if not dropped:
        return

    config.hook.pytest_deselected(items=dropped)
    items[:] = keep
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            "deselected %d slow tests; run with -m slow, "
            "--run-heavy, or name the file explicitly." % len(dropped),
            bold=True,
        )
