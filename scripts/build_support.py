"""Build-time guards shared with ``count_and_design.spec``.

The spec is the only point where a source run and a packaged build can silently
diverge: PyInstaller runs on whichever interpreter ``uv sync`` prepared, and it
bundles whichever OpenSSL DLLs it finds on PATH. Both decisions are made here
instead of by the machine, and both fail the build loudly when their guarantee
cannot be met. A wrong OpenSSL used to produce an EXE that intermittently lost
TLS handshakes while the same source ran fine, with nothing in the build log to
show which library had been packaged.
"""

from __future__ import annotations

import fnmatch
import platform
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

# The interpreter pin read by ``uv sync`` and ``uv run``.
PIN_FILE = ".python-version"
OPENSSL_DLL_PATTERNS = ("libssl*.dll", "libcrypto*.dll")
OPENSSL_FAMILIES = ("libssl", "libcrypto")


def pinned_python_version(spec_dir: str | Path) -> str:
    """Return the interpreter version this repository builds with."""

    path = Path(spec_dir) / PIN_FILE
    if not path.is_file():
        raise RuntimeError(
            f"{PIN_FILE} is missing. The build must use the interpreter the "
            "repository pins, or the EXE and a source run disagree about the "
            "standard library, the TLS stack and every binary wheel."
        )
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#"):
            return value
    raise RuntimeError(f"{PIN_FILE} does not name a Python version.")


def require_pinned_python(spec_dir: str | Path) -> str:
    """Fail the build unless PyInstaller runs on the pinned interpreter."""

    expected = pinned_python_version(spec_dir)
    actual = platform.python_version()
    if actual != expected:
        raise RuntimeError(
            f"Building with Python {actual}, but {PIN_FILE} pins {expected}. "
            "Run `uv sync` (it creates the virtual environment from the pin) "
            "and build with `uv run pyinstaller ...` so a source run and the "
            "EXE share one interpreter and one OpenSSL."
        )
    return actual


def interpreter_dll_dirs(base_prefix: str | Path) -> list[Path]:
    """Directories a Windows CPython distribution keeps its DLLs in.

    ``DLLs`` is where python.org and the uv-managed standalone builds put
    ``_ssl.pyd`` and OpenSSL; some embeddable or standalone builds place the
    SSL DLLs at the interpreter root, and conda uses ``Library/bin``.
    """

    root = Path(base_prefix)
    return [root / "DLLs", root, root / "Library" / "bin"]


def python_openssl_dlls(base_prefix: str | Path) -> dict[str, Path]:
    """OpenSSL DLLs shipped with this interpreter, keyed by lower-case name.

    Only directories inside the interpreter are searched, and the first
    directory that provides a name wins, so a same-named DLL from PATH (a
    Conda install is the usual source) can never be selected.
    """

    found: dict[str, Path] = {}
    for directory in interpreter_dll_dirs(base_prefix):
        if not directory.is_dir():
            continue
        for pattern in OPENSSL_DLL_PATTERNS:
            for path in sorted(directory.glob(pattern)):
                found.setdefault(path.name.lower(), path)
    return found


def is_openssl_dll(name: str) -> bool:
    """Whether one bundled file name is an OpenSSL DLL."""

    lowered = Path(name).name.lower()
    return any(
        fnmatch.fnmatch(lowered, pattern)
        for pattern in OPENSSL_DLL_PATTERNS
    )


def python_openssl_replacements(
    bundled_names: Iterable[str],
    dlls: Mapping[str, Path],
    *,
    platform_name: str | None = None,
    base_prefix: str | Path | None = None,
) -> dict[str, str]:
    """Map PyInstaller's bundled OpenSSL DLLs to this interpreter's copies.

    ``bundled_names`` are the destination names in ``a.binaries`` and
    ``dlls`` is :func:`python_openssl_dlls`. Every OpenSSL DLL PyInstaller
    collected must have a counterpart in the interpreter; a missing one used to
    be ignored, leaving the DLL PyInstaller had found on PATH in the EXE while
    the source run used the interpreter's copy. Raises instead, so a rebuild
    cannot silently ship a different OpenSSL than the one under test.
    """

    if platform_name is None:
        platform_name = sys.platform
    if platform_name != "win32":
        return {}

    bundled = {
        name: Path(name).name.lower()
        for name in bundled_names
        if is_openssl_dll(name)
    }
    if not bundled:
        raise RuntimeError(
            "PyInstaller collected no OpenSSL DLL. The executable could not "
            "open an HTTPS connection; check that the build interpreter has a "
            "working ssl module."
        )

    families = {family: False for family in OPENSSL_FAMILIES}
    for lowered in bundled.values():
        for family in OPENSSL_FAMILIES:
            if lowered.startswith(family):
                families[family] = True
    incomplete = [family for family, present in families.items() if not present]
    if incomplete:
        raise RuntimeError(
            "PyInstaller collected an incomplete OpenSSL pair (missing "
            f"{', '.join(incomplete)}); the executable would fail every TLS "
            "connection."
        )

    missing = sorted(
        {lowered for lowered in bundled.values() if lowered not in dlls}
    )
    if missing:
        root = Path(sys.base_prefix if base_prefix is None else base_prefix)
        searched = ", ".join(str(path) for path in interpreter_dll_dirs(root))
        raise RuntimeError(
            f"OpenSSL DLLs {', '.join(missing)} are bundled but not shipped "
            f"with the build interpreter (searched: {searched}). Refusing to "
            "package PATH's OpenSSL; use a complete interpreter build."
        )

    parents = {dlls[lowered].parent for lowered in bundled.values()}
    if len(parents) > 1:
        raise RuntimeError(
            "OpenSSL DLLs come from different directories ("
            + ", ".join(sorted(str(path) for path in parents))
            + "); mixing two OpenSSL builds breaks TLS."
        )

    return {name: str(dlls[lowered]) for name, lowered in bundled.items()}
