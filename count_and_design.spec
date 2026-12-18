# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Count and Design."""

import argparse
import importlib
import platform
import re
import ssl
import sys
from pathlib import Path
from PyInstaller.building.datastruct import TOC
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules, copy_metadata

# Local MCP deployments can avoid re-extracting all recognition libraries and
# models on every launch. Keep the single-file default for the existing release
# updater; select the directory bundle explicitly with ``-- --onedir``.
_parser = argparse.ArgumentParser()
_parser.add_argument("--onedir", action="store_true", help="Keep dependencies beside the executable for fast startup")
_build_options = _parser.parse_args()

# Build guards live in scripts/ so they can be tested; the spec is executed by
# PyInstaller rather than imported, so the directory is added explicitly.
_spec_dir = Path(SPECPATH)
sys.path.insert(0, str(_spec_dir / "scripts"))
from build_support import (  # noqa: E402 - spec files are executed, not imported
    python_openssl_dlls,
    python_openssl_replacements,
    require_pinned_python,
)

# A source run and the packaged EXE must use one interpreter build: version,
# TLS stack and binary wheels all come from it. The pin is .python-version,
# which is also what uv sync/run read, so a drifted environment fails here
# instead of producing an EXE that behaves differently from the source.
_python_version = require_pinned_python(_spec_dir)
print(
    f"[INFO] Building with Python {_python_version} "
    f"(pinned in .python-version), {ssl.OPENSSL_VERSION}"
)

# 从 __init__.py 中读取版本号
_init_path = Path("src/count_and_design/__init__.py")
_version_match = re.search(
    r'__version__\s*=\s*["\']([^"\']+)["\']',
    _init_path.read_text(encoding="utf-8"),
)
_version = _version_match.group(1) if _version_match else "0.0.0"

# 翻译文件
_i18n_src = Path("src/count_and_design/i18n/translations")
_i18n_dest = "count_and_design/i18n/translations"
_i18n_files = [
    (str(f), _i18n_dest)
    for f in _i18n_src.glob("*.json")
]

# Changelog files (placed beside the exe so _find_project_root() can find them)
_changelog_files = [
    ("CHANGELOG.md", "."),
    ("RELEASE_NOTES.md", "."),
]

_src = (_spec_dir / "src").resolve()
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

# Public settings come exclusively from the versioned defaults at build time.
# Do not treat this as secure storage; packaged values can still be recovered.
_env_path = Path(".env")
_embedded_env = Path("embedded.env")
if _env_path.is_file():
    from count_and_design.application.env import write_embedded_env
    write_embedded_env(_env_path, _embedded_env)
    _env_files = [(str(_embedded_env), ".")]
    print("[INFO] Bundling deployment credentials as embedded.env.")
else:
    _env_files = []
    print("[WARN] Local .env not found; building without embedded environment configuration.")

# Key list used at startup to report settings that fell back to the process
# environment. Only key names are read, so bundling the example file is safe.
_env_schema_path = Path(".env.example")
if _env_schema_path.is_file():
    _env_schema_files = [(str(_env_schema_path), ".")]
else:
    _env_schema_files = []
    print("[WARN] .env.example not found; startup fallback report will be empty.")

_voltage_drop_data = [
    (
        "src/count_and_design/application/voltage_drop/data/resistance.json",
        "count_and_design/application/voltage_drop/data",
    ),
]

# Agent1 drawing category vectors.
_category_vector_data = [
    (
        "src/count_and_design/resources/embeddings/category_index.sqlite",
        "count_and_design/resources/embeddings",
    ),
]

# Agent2/Agent3 local detection models. Filenames follow runtime.py; paths align
# with bundled_yolo_model_dir() for both one-file and source executions.
_yolo_runtime = importlib.import_module("count_and_design.application.ai.yolo.runtime")
_yolo_model_names = (
    _yolo_runtime.TRACKER_MODEL_FILENAME,
    _yolo_runtime.CLUSTER_MODEL_FILENAME,
    _yolo_runtime.SCALE_MODEL_FILENAME,
    _yolo_runtime.CAB_MODEL_FILENAME,
    _yolo_runtime.BOX_MODEL_FILENAME,
    _yolo_runtime.MATCHLINE_MODEL_FILENAME,
    _yolo_runtime.BLOCK_SCHEDULE_MODEL_FILENAME,
    _yolo_runtime.OVERALL_SCHEDULE_MODEL_FILENAME,
)
_models_dir = Path("src/count_and_design/resources/models")
_missing_yolo_models = [
    name for name in _yolo_model_names if not (_models_dir / name).is_file()
]
if _missing_yolo_models:
    raise SystemExit(
        "Missing bundled YOLO models for PyInstaller "
        f"(see runtime.py): {', '.join(_missing_yolo_models)}"
    )
_local_yolo_model_data = [
    (str(_models_dir / name), "count_and_design/resources/models")
    for name in _yolo_model_names
]

_lynx_plus_template_data = [
    (
        "src/count_and_design/resources/templates/lynx_plus_statistics.xlsm",
        "count_and_design/resources/templates",
    ),
]

# PySide6 需要的隐藏导入
_pyside_hidden = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtSvg",
]

# Packaged Agent2/Agent3 inference uses direct ONNX Runtime sessions. Ultralytics and
# its PyTorch dependency chain are development-only fallbacks. OpenCV is still
# required for LYNX region and scale recognition helpers.
_onnx_binaries = collect_dynamic_libs("onnxruntime")
_opencv_binaries = collect_dynamic_libs("cv2")
_yolo_hidden = ["onnxruntime", "cv2"]

# Match the wheel-supported platforms in pyproject.toml. Intel macOS remains
# CPU-only; do not collect an installed but unsupported WebGPU plugin there.
_machine = platform.machine().lower()
_webgpu_supported = sys.maxsize > 2**32 and (
    (sys.platform == "win32" and _machine in {"amd64", "arm64"})
    or (sys.platform == "linux" and _machine in {"x86_64", "aarch64"})
    or (sys.platform == "darwin" and _machine == "arm64")
)
_webgpu_binaries = []
if _webgpu_supported:
    # Import and validate explicitly: collect_dynamic_libs alone only warns for
    # missing packages, which could silently produce a broken GPU release.
    import onnxruntime_ep_webgpu as _webgpu_plugin

    _webgpu_dir = Path(_webgpu_plugin.__file__).resolve().parent
    _webgpu_required = {
        # 0.5.0 Windows wheels ship DXC but no standalone dxil.dll. All package DLLs
        # (including dxil.dll when shipped on an architecture) are collected.
        "win32": ("onnxruntime_providers_webgpu.dll", "dxcompiler.dll"),
        "linux": ("libonnxruntime_providers_webgpu.so",),
        "darwin": ("libonnxruntime_providers_webgpu.dylib",),
    }[sys.platform]
    for _name in _webgpu_required:
        if not (_webgpu_dir / _name).is_file():
            raise RuntimeError(f"Required WebGPU build library missing: {_webgpu_dir / _name}")
    _webgpu_binaries = collect_dynamic_libs(
        "onnxruntime_ep_webgpu",
        search_patterns=["*.dll", "*.so", "*.so.*", "*.dylib"],
    )
    # Keep native libraries beside __init__.py: get_library_path() resolves
    # relative to that module, including in a PyInstaller one-file extraction.
    _webgpu_collected = {Path(source).resolve() for source, _dest in _webgpu_binaries}
    for _name in _webgpu_required:
        if (_webgpu_dir / _name).resolve() not in _webgpu_collected:
            raise RuntimeError(f"PyInstaller did not collect required WebGPU library: {_name}")
    _yolo_hidden.append("onnxruntime_ep_webgpu")

# HTTPX selects AnyIO's async backend through import_module at runtime.
_openrouter_hidden = ["anyio._backends._asyncio"]

# SciPy's vendored NumPy compatibility layer loads fft/linalg with computed
# __import__ names. Static analysis cannot see these imports. Collect only the
# NumPy backend; optional Torch/CuPy/Dask backends are not runtime dependencies.
_scipy_hidden = collect_submodules("scipy._external.array_api_compat.numpy")

# Data fill only needs CP-SAT from OR-Tools. Avoid collect_all(), which pulls
# every solver backend and duplicates native libraries in the archive.
_ortools_binaries = collect_dynamic_libs("ortools")
_ortools_hidden = [
    "ortools",
    "ortools.sat",
    "ortools.sat.python",
    "ortools.sat.python.cp_model",
    "ortools.sat.python.cp_model_helper",
]

a = Analysis(
    ["src/count_and_design/__main__.py"],
    pathex=["src"],
    binaries=(
        _ortools_binaries
        + _onnx_binaries
        + _webgpu_binaries
        + _opencv_binaries
    ),
    datas=(
        _i18n_files
        + _changelog_files
        + [("src/count_and_design/resources/defaults.env", "count_and_design/resources")]
        + [(str(_spec_dir / "integrations/codex/skills/count-design-review"),
            "count_and_design/resources/codex/skills/count-design-review")]
        + _env_files
        + _env_schema_files
        + _voltage_drop_data
        + _category_vector_data
        + _local_yolo_model_data
        + _lynx_plus_template_data
        + copy_metadata("mcp")
    ),
    hiddenimports=(
        _pyside_hidden
        + _ortools_hidden
        + _yolo_hidden
        + _openrouter_hidden
        + _scipy_hidden
    ),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "IPython",
        "jupyter",
        # Agent3 packaged builds route ONNX models through onnxruntime only.
        "ultralytics",
        "torch",
        "torchvision",
        "polars",
        "pandas",
        "matplotlib",
        "sympy",
        "onnx",
        "pytest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

# Qt 6 on Windows uses the system ICU compatibility DLL. Some developer
# environments put an unrelated Poppler ICU build on PATH; PyInstaller can
# mistakenly collect that unversioned DLL and it then shadows System32's copy,
# causing ``ImportError: DLL load failed while importing QtCore`` at startup.
_incompatible_icu_names = {"icuuc.dll", "icudt78.dll"}
a.binaries = TOC(
    entry
    for entry in a.binaries
    if Path(entry[0]).name.lower() not in _incompatible_icu_names
)

# PATH may contain Conda OpenSSL DLLs with the same names but older exports.
# _ssl.pyd must use the libraries shipped with this build's Python runtime.
# The helper searches every layout the interpreter may use and refuses to build
# when a collected OpenSSL DLL has no interpreter copy, which used to be a
# silent fallback to PATH's library.
if sys.platform == "win32":
    _python_ssl = python_openssl_dlls(Path(sys.base_prefix))
    _ssl_replacements = python_openssl_replacements(
        (name for name, _source, _kind in a.binaries),
        _python_ssl,
        base_prefix=Path(sys.base_prefix),
    )
    a.binaries = TOC(
        (name, _ssl_replacements.get(name, source), kind)
        for name, source, kind in a.binaries
    )
    print(
        "[INFO] OpenSSL DLLs from",
        sys.base_prefix,
        "->",
        ", ".join(sorted(set(_ssl_replacements.values()))),
    )

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

_is_darwin = sys.platform == "darwin"
_app_name = f"Count and Design v{_version}"
_exe_name = "CountAndDesign" if _is_darwin else _app_name

exe = EXE(
    pyz,
    a.scripts,
    [] if _build_options.onedir else a.binaries,
    [] if _build_options.onedir else a.zipfiles,
    [] if _build_options.onedir else a.datas,
    [],
    exclude_binaries=_build_options.onedir,
    name=_exe_name,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=not _is_darwin,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

if _build_options.onedir:
    collection = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=not _is_darwin,
        name=_app_name,
    )

if _is_darwin:
    app = BUNDLE(
        collection if _build_options.onedir else exe,
        name=f"{_app_name}.app",
        icon=None,
        bundle_identifier="com.countanddesign.app",
        info_plist={
            "CFBundleDisplayName": _app_name,
            "CFBundleName": _app_name,
            "CFBundleShortVersionString": _version,
            "CFBundleVersion": _version,
            "NSHighResolutionCapable": True,
        },
    )
