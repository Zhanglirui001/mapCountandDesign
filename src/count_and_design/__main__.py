"""Entry point for the GUI, packaged Agent3 runtime smoke test, and frozen executable."""

from __future__ import annotations

import sys


def _run_agent3_dependency_self_test() -> None:
    """Exercise recognition imports and SciPy in a frozen, offline runtime."""
    import json
    from pathlib import Path
    import traceback

    report_path = Path(sys.argv[sys.argv.index("--agent3-dependency-self-test") + 1])
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy._external.array_api_compat.numpy import fft, linalg
        from count_and_design.application.ai_statistics import lynx_cluster_recognition

        rows, columns = linear_sum_assignment([[4, 1], [2, 3]])
        if rows.tolist() != [0, 1] or columns.tolist() != [1, 0]:
            raise RuntimeError("SciPy assignment returned an unexpected result")
        if not np.allclose(fft.fft(np.array([1., 0.])), [1., 1.]):
            raise RuntimeError("SciPy compatibility FFT returned an unexpected result")
        if not np.isclose(linalg.norm(np.array([3., 4.])), 5.):
            raise RuntimeError("SciPy compatibility linalg returned an unexpected result")
        from count_and_design.application.workspace.review.storage_self_test import run_storage_self_test
        storage_report = report_path.with_name("review-storage-self-test.json")
        run_storage_self_test(storage_report)
        report = {"ok": True, "recognition_module": lynx_cluster_recognition.__name__,
                  "review_storage": json.loads(storage_report.read_text(encoding="utf-8"))}
    except Exception:
        report_path.write_text(json.dumps({"ok": False, "error": traceback.format_exc()}), encoding="utf-8")
        raise SystemExit(1)
    report_path.write_text(json.dumps(report), encoding="utf-8")


def _run_agent3_model_self_test() -> None:
    """Load and execute both bundled models inside the active runtime."""

    from count_and_design.application.config import load_configuration
    load_configuration()

    from io import BytesIO

    from PIL import Image

    from count_and_design.application.ai import (
        BOX_MODEL_TYPE,
        TRACKER_MODEL_TYPE,
        YoloClient,
    )

    output = BytesIO()
    Image.new("RGB", (640, 640), "white").save(output, format="PNG")
    client = YoloClient.from_defaults()
    for model_type in (TRACKER_MODEL_TYPE, BOX_MODEL_TYPE):
        client.detect(output.getvalue(), model_type=model_type)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--agent3-dependency-self-test"]:
        _run_agent3_dependency_self_test()
    elif sys.argv[1:2] == ["--agent3-model-self-test"]:
        _run_agent3_model_self_test()
    else:
        import multiprocessing

        # PyInstaller must divert spawned ProcessPool workers before importing
        # PySide6 and constructing any GUI objects.
        multiprocessing.freeze_support()

        if sys.argv[1:2] == ["--cli"]:
            from count_and_design.integration.runtime import prepare_stdio
            prepare_stdio("--cli")
            from count_and_design.workspace.cli import main
            sys.exit(main(sys.argv[2:]))
        if "--mcp" in sys.argv:
            from count_and_design.integration.runtime import prepare_stdio
            prepare_stdio()
            from count_and_design.integration.mcp_server import main
        else:
            # Windowed builds have no console; libraries may still print logs.
            import os
            for name in ("stdin", "stdout", "stderr"):
                if getattr(sys, name) is None:
                    setattr(sys, name, open(os.devnull, "r" if name == "stdin" else "w"))
            from count_and_design.main import main

        sys.exit(main())
