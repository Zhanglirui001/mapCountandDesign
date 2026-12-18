"""Best-effort host and GPU memory sampling for bounded inference batches.

These values only size an inference batch. Recognition must keep working when
a platform cannot report one of them, so every probe is optional and cheap.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MemorySnapshot:
    """Free host memory, free accelerator memory and the process working set."""

    available_ram: int | None
    available_vram: int | None
    process_rss: int | None


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def sample_memory() -> MemorySnapshot:
    """Take one snapshot; each field is independent and may be unavailable."""

    return MemorySnapshot(available_ram(), available_vram(), process_rss())


def plan_batch_size(
    *, maximum: int, ratio: float, available: int | None, per_item: int | None
) -> int:
    """Return how many samples fit in the given fraction of free memory."""

    maximum = max(1, int(maximum))
    if available is None or per_item is None or per_item <= 0:
        return maximum
    budget = max(0, int(available)) * max(0.0, min(1.0, float(ratio)))
    return max(1, min(maximum, int(budget // per_item)))


def available_ram() -> int | None:
    """Free physical memory in bytes, or None when the platform cannot say."""

    if sys.platform == "win32":
        try:
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            read = ctypes.windll.kernel32.GlobalMemoryStatusEx
            read.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
            read.restype = ctypes.c_int
            if read(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except (AttributeError, OSError, ValueError):
            return None
        return None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def process_rss() -> int | None:
    """Current process working set in bytes."""

    if sys.platform == "win32":
        try:
            counters = _ProcessMemoryCountersEx()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            process = kernel32.GetCurrentProcess()
            psapi = ctypes.WinDLL("psapi.dll")
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCountersEx),
                ctypes.c_uint32,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            if psapi.GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            ):
                return int(counters.WorkingSetSize)
        except (AttributeError, OSError, ValueError):
            return None
        return None
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
        return pages * int(os.sysconf("SC_PAGE_SIZE"))
    except (IndexError, OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def _nvml() -> tuple[Any, Any] | None:
    """Load NVML once and return (library, device handle)."""

    try:
        if sys.platform == "win32":
            kernel32 = ctypes.windll.kernel32
            buffer = ctypes.create_unicode_buffer(260)
            kernel32.GetSystemDirectoryW.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_uint,
            ]
            kernel32.GetSystemDirectoryW.restype = ctypes.c_uint
            length = kernel32.GetSystemDirectoryW(buffer, len(buffer))
            if length <= 0 or length >= len(buffer):
                return None
            library = ctypes.WinDLL(str(Path(buffer.value) / "nvml.dll"))
        else:
            library = ctypes.CDLL("libnvidia-ml.so.1")
        library.nvmlInit_v2.argtypes = []
        library.nvmlInit_v2.restype = ctypes.c_int
        if library.nvmlInit_v2() != 0:
            return None
        index = 0
        try:
            from ...config import YoloRuntimeConfig

            adapter = YoloRuntimeConfig.from_env().yolo_webgpu_adapter
            index = max(0, int(adapter or 0))
        except (ImportError, TypeError, ValueError):
            index = 0
        handle = ctypes.c_void_p()
        library.nvmlDeviceGetHandleByIndex_v2.argtypes = [
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        if library.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
            return None
        library.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_NvmlMemory),
        ]
        library.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        return library, handle
    except (AttributeError, OSError, ValueError):
        return None


def available_vram() -> int | None:
    """Free memory on the selected NVIDIA adapter, or None when unknown.

    WebGPU/D3D12 selects its adapter with YOLO_WEBGPU_ADAPTER and NVML uses
    the same index. Non-NVIDIA adapters are not reported; batching then falls
    back to the host-memory limit.
    """

    loaded = _nvml()
    if loaded is None:
        return None
    library, handle = loaded
    memory = _NvmlMemory()
    if library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0:
        return None
    return int(memory.free)
