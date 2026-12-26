"""``ckksml.show_versions()`` and ``python -m ckksml``: the system, the Python packages and the CKKS backends, in the
format of ``sklearn.show_versions()``, for bug reports and for checking an installation."""

from __future__ import annotations

import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

_PACKAGES = ("ckksml", "numpy", "scikit-learn", "scipy", "xgboost", "torch", "skorch")


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        if name == "ckksml":  # a source tree on sys.path, not installed
            from .version import __version__

            return f"{__version__} (not installed: imported from {os.path.dirname(os.path.dirname(__file__))})"
        return None


def _system() -> dict[str, str]:
    from .common.memory import physical_memory_bytes

    memory = physical_memory_bytes()
    return {
        "python": sys.version.replace("\n", " "),
        "executable": sys.executable,
        "machine": platform.platform(),
        "cpus": str(os.cpu_count()),
        "memory": f"{memory / 2**30:.1f} GiB" if memory else "unknown",
    }


def _backends() -> dict[str, str]:
    """For each backend: its version and threads, 'not installed', or why it does not load."""
    from .ckks.libraries import PREFERENCE, available_backends, get_library

    installed, out = set(available_backends()), {}
    for name in dict.fromkeys((*PREFERENCE, *available_backends())):       # ckksml-engine only when it is installed
        if name not in installed:
            out[name] = "not installed"
            continue
        try:
            lib = get_library(name)
            out[name] = f"{lib.version()} ({lib.current_threads()} thread{'s' if lib.current_threads() != 1 else ''})"
        except Exception as exc:  # noqa: BLE001 - reported, not raised: the report must always print
            out[name] = f"installed but does not load: {type(exc).__name__}: {str(exc).split('. ')[0]}"
    return out


def _default_backend() -> str:
    from .ckks.libraries import default_backend

    try:
        return default_backend()
    except ImportError:
        return "none: models compile for fhe='simulate' only (https://github.com/enkando/ckksml#platforms)"
    except ValueError as exc:                            # CKKSML_BACKEND names no backend
        return f"none ({exc})"


def _print_section(title: str, rows: dict[str, str | None]) -> None:
    print(f"\n{title}:")
    width = max(len(k) for k in rows)
    for key, value in rows.items():
        print(f"{key.rjust(width)}: {value}")


def show_versions() -> None:
    """Print the system, the versions of ckksml and its dependencies, and the CKKS backends that are installed.

    The output is what a bug report needs; it also shows which backend ckksml uses by default and whether each
    library loads. ``python -m ckksml`` prints the same.
    """
    _print_section("System", _system())
    _print_section("Python dependencies", {name: _package_version(name) for name in _PACKAGES})
    _print_section("CKKS backends", {**_backends(), "default": _default_backend()})
