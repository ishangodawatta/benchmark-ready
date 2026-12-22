"""Workload adapters: what a session measures. See `base` for the interface.

Adding a workload: put a module in this package that defines a `Workload` subclass with
its own `kind`, decorated with `@register`, and add the module to the import list below.
Modules are listed, not discovered, so a stray or half-written file here cannot break
anything. Something that needs no Python of its own uses the `command` workload instead
(any program that prints its result as JSON).
"""
from __future__ import annotations

from .base import (
    REGISTRY,
    Workload,
    WorkloadError,
    kinds,
    make,
    register,
    workload_class,
)
# The workload modules, each registering its kinds on import:
from .command import Command
from .dry import DryCpu, DrySleep
from .llama import LlamaServer

__all__ = ["REGISTRY", "Command", "DryCpu", "DrySleep", "LlamaServer", "Workload",
           "WorkloadError", "kinds", "make", "register", "workload_class"]
