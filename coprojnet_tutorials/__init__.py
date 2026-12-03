"""Portable CoProjNet tutorial library."""
from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["setup", "load_pfc", "prediction"]


def __getattr__(name: str):
    if name in __all__:
        from . import benchmark

        return getattr(benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
