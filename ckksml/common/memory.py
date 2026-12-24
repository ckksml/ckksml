"""Physical memory of the machine, to refuse key generation that would not fit in it.

Evaluation keys of deep models are large (hundreds of MB each at N = 2^16 or 2^17); generating more of them than the
memory holds makes the machine swap for a long time before the process fails. ``check_key_memory`` raises a
``MemoryError`` with the estimate instead. ``CKKSML_SKIP_MEMORY_CHECK=1`` turns the check off.
"""

from __future__ import annotations

import ctypes
import os
import sys

#: fraction of the physical memory the evaluation keys may take
KEY_MEMORY_FRACTION = 0.75


def physical_memory_bytes() -> int | None:
    """Total physical memory, or None when it cannot be read."""
    try:
        if sys.platform == "win32":
            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
            return None
        if sys.platform == "darwin":
            import subprocess

            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip()) if out.returncode == 0 else None
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (OSError, ValueError, AttributeError):
        return None


def _gib(n: int) -> str:
    return f"{n / (1 << 30):.1f} GiB"


def check_key_memory(estimate: int | None, what: str) -> None:
    """Raise MemoryError when ``estimate`` bytes of keys exceed the share of physical memory keys may take."""
    if estimate is None or os.environ.get("CKKSML_SKIP_MEMORY_CHECK") == "1":
        return
    total = physical_memory_bytes()
    if total is None or estimate <= KEY_MEMORY_FRACTION * total:
        return
    raise MemoryError(f"{what} would take about {_gib(estimate)}, more than {KEY_MEMORY_FRACTION:.0%} of the "
                      f"{_gib(total)} of memory of this machine. Use a machine with more memory, a shallower model, "
                      "or set CKKSML_SKIP_MEMORY_CHECK=1 to try anyway.")
