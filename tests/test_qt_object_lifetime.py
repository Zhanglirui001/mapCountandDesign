"""Qt objects must be finalized on the thread that owns them.

A QObject belongs to the thread that created it.  Qt enforces that for timers:
``QObjectPrivate::~QObjectPrivate`` refuses to unregister them from another
thread (it warns "Timers cannot be stopped from another thread") and leaves
the registration behind, so the owning thread later dispatches a timer event to
freed memory.  The production window keeps its view models alive until close,
but tests build ``AppViewModel`` graphs and drop them, and those graphs are
reference cycles that only the cyclic collector frees.  Recognition tests start
dozens of worker threads, so a collection used to land in a worker thread and
finalize an ``AppViewModel`` (and its running AI-statistics poll ``QTimer``)
there: the next ``processEvents()`` in the GUI thread then died with an access
violation and took the xdist worker with it.

``tests/conftest.py`` therefore keeps the automatic collector off for the
session and sweeps from the main thread.  This module pins that invariant so a
regression fails here instead of as an intermittent native crash.
"""

from __future__ import annotations

import gc
import threading
import weakref

import pytest
from PySide6.QtCore import QObject, QTimer

pytestmark = pytest.mark.integration


def test_worker_threads_do_not_collect_qt_objects() -> None:
    """A worker thread must never run the cyclic collector over test objects."""

    destroyed_on: list[str] = []

    holder = QObject()
    timer = QTimer()
    timer.setInterval(3_600_000)  # registered with the dispatcher, never fires
    timer.start()
    timer.destroyed.connect(
        lambda *_: destroyed_on.append(threading.current_thread().name)
    )
    holder.timer = timer  # reference cycle through the timer wrapper...
    holder.self_ref = holder  # ...and straight back to the holder
    reference = weakref.ref(holder)
    del holder, timer  # only the cycle keeps the graph alive now

    allocated = threading.Event()

    def allocate() -> None:
        # Crossing the generational allocation thresholds is what starts a
        # collection.  With an automatic collector this thread sweeps the
        # unreachable cycle above and finalizes its QTimer here.
        for _ in range(200_000):
            {"padding": [0]}
        allocated.set()

    worker = threading.Thread(target=allocate, name="gc-probe", daemon=True)
    worker.start()
    assert allocated.wait(30), "the gc probe thread did not finish"

    # With an automatic collector the probe above either freed the cycle on
    # its own thread or promoted it past generation 0; both cases fail here.
    assert reference() is not None, "a worker thread collected the Qt cycle"
    assert destroyed_on == [], (
        "the QTimer was finalized on another thread: %r" % (destroyed_on,)
    )

    gc.collect(0)

    assert reference() is None, "the main-thread sweep did not free the cycle"
    assert destroyed_on == [threading.main_thread().name]