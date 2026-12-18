"""Paths and process arguments shared by the desktop and MCP entry points."""

from count_and_design.application.config import PathConfig

import os
from pathlib import Path
import sys
from hashlib import sha256
from uuid import uuid4


def project_root() -> Path:
    from ..application.config import configured_project_root
    return configured_project_root()


def bridge_file() -> Path:
    configured = PathConfig.from_env().count_design_bridge_file
    if configured:
        return Path(configured).resolve()
    if getattr(sys, "frozen", False):
        from ..application.config import local_app_data
        base = local_app_data()
        return base / "CountAndDesign" / "runtime" / "bridge.json"
    return project_root() / ".codex-runtime" / "bridge.json"


def gui_command(discovery_file: Path) -> list[str]:
    prefix = [sys.executable]
    if not getattr(sys, "frozen", False):
        prefix += ["-m", "count_and_design"]
    return prefix + ["--codex-bridge", str(discovery_file)]


def cli_command() -> list[str]:
    """The same installed runtime, without relying on PATH or shell quoting."""
    prefix = [sys.executable]
    if not getattr(sys, "frozen", False):
        prefix += ["-m", "count_and_design"]
    return prefix + ["--cli"]


def new_bridge_file() -> Path:
    return bridge_file().parent / "windows" / uuid4().hex / "bridge.json"


def window_id(discovery_file: Path) -> str:
    return sha256(str(discovery_file.resolve()).encode("utf-8")).hexdigest()[:16]


def bridge_candidates() -> list[Path]:
    default = bridge_file()
    return [default, *sorted((default.parent / "windows").glob("*/bridge.json"))]


def process_is_alive(pid: object) -> bool | None:
    """Read process liveness; unknown/legacy discovery remains probeable.

    Never use os.kill(pid, 0) on Windows: signals other than console control
    events can terminate the target there. Access errors are inconclusive,
    rather than evidence that a user's busy window has exited.
    """
    if type(pid) is not int or pid <= 0:
        return None
    if os.name == "nt":
        if pid > 0xFFFFFFFF:
            return None
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel.OpenProcess
        open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        open_process.restype = wintypes.HANDLE
        get_exit_code = kernel.GetExitCodeProcess
        get_exit_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_exit_code.restype = wintypes.BOOL
        close_handle = kernel.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL
        # PROCESS_QUERY_LIMITED_INFORMATION; ERROR_INVALID_PARAMETER means the
        # PID no longer exists. Other errors (notably access denied) are unknown.
        handle = open_process(0x1000, False, pid)
        if not handle:
            return False if ctypes.get_last_error() == 87 else None
        try:
            exit_code = wintypes.DWORD()
            if not get_exit_code(handle, ctypes.byref(exit_code)):
                return None
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            close_handle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return None
    except (OSError, OverflowError):
        return None
    return True


def prepare_stdio(entry: str = "--mcp") -> None:
    """Recover inherited pipes in a Windows PyInstaller windowed executable."""
    for name, handle_id, mode in (("stdin", -10, "r"), ("stdout", -11, "w"), ("stderr", -12, "w")):
        if getattr(sys, name) is not None:
            continue
        stream = None
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            import msvcrt

            get_handle = ctypes.windll.kernel32.GetStdHandle
            get_handle.argtypes = [wintypes.DWORD]
            get_handle.restype = wintypes.HANDLE
            handle = get_handle(handle_id & 0xFFFFFFFF)
            if handle and handle != ctypes.c_void_p(-1).value:
                flags = os.O_RDONLY if mode == "r" else os.O_WRONLY
                fd = msvcrt.open_osfhandle(handle, flags | os.O_BINARY)
                stream = os.fdopen(fd, mode, encoding="utf-8", buffering=1)
        if stream is None:
            if name == "stdout" or (name == "stdin" and entry == "--mcp"):
                raise RuntimeError(f"{entry} requires inherited stdin/stdout streams")
            stream = open(os.devnull, mode, encoding="utf-8")
        setattr(sys, name, stream)
