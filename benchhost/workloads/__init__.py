"""Workload adapters: what a session measures. See `base` for the interface.

Adding a workload: put a module in this package that defines a `Workload` subclass with
its own `kind` and decorate it with `@register`; every module here is imported when the
package is, so plans can name the new kind at once and no other module needs editing.
Something that needs no Python of its own uses the `command` workload instead (any program
that prints its result as JSON).
"""
from __future__ import annotations

import importlib
import pkgutil

from .base import (
    REGISTRY,
    Workload,
    WorkloadError,
    kinds,
    make,
    register,
    workload_class,
)

for _m in sorted(m.name for m in pkgutil.iter_modules(__path__)):
    if _m != "base":
        importlib.import_module(f"{__name__}.{_m}")

from .command import Command  # noqa: E402
from .dry import DryCpu, DrySleep  # noqa: E402
from .llama import LlamaServer  # noqa: E402

__all__ = ["REGISTRY", "Command", "DryCpu", "DrySleep", "LlamaServer", "Workload",
           "WorkloadError", "kinds", "make", "register", "workload_class"]
