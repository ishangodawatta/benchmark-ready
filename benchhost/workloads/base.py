"""The workload interface and its registry.

A workload owns starting its subject, the uncounted warm-up and the measurement; it never
touches machine state or gates (quiet, gate and thermal do). The driver calls, per
configuration and session:

- `check_params(params)` (class method) when the plan is loaded: raise WorkloadError for
  parameters that can never work, so a bad plan fails before bench mode;
- `prepare()` once per configuration: settings frozen for the whole session (kept as
  `frozen-<config>.json`, also on resume);
- `prehash()` at every start and resume, before the first cool-down: hash whatever
  `identity()` needs, as hashing inside a slot would disturb the measurement;

and per iteration `identity()`, `start(iter_dir)`, `warmup(n)`, `measure()` and `stop()`.
`measure()` returns {"metrics": {name: [values]}, ...}; the aggregator takes each metric's
median within the launch, then summarises across launches. `pid()` names the measured
process for the sampler (major faults), if there is one.

`ctx` carries: `log`; `frozen` (the prepared settings); `slot`; `sdir` (the session
directory); `unit_base` and `driver_unit` (name any transient unit `<unit_base>-srv-<slot>`
and bind it to `driver_unit`, so the gate and contamination checks recognise it as the
session's own and it stops with the driver).

For the summaries, a workload class may override `fingerprint` (what must stay the same
across a configuration's launches), `public_identity` (the allow-listed identity in the
public summary; never a path or an environment) and `publish_blockers` (why an identity
cannot back a published figure).
"""
from __future__ import annotations

import json

from ..hostio import Host


class WorkloadError(RuntimeError):
    pass


class Workload:
    kind = ""

    def __init__(self, host: Host, prof: dict, cfg: dict, ctx: dict):
        self.host, self.prof, self.cfg, self.ctx = host, prof, cfg, ctx
        self.p = cfg.get("params", {})
        self.log = ctx.get("log", lambda m: None)

    # Plan ---------------------------------------------------------------------------------
    @classmethod
    def check_params(cls, params: dict) -> None:
        """Raise WorkloadError if `params` can never work."""

    # Session ------------------------------------------------------------------------------
    def prepare(self) -> dict:
        return {}

    def prehash(self) -> None:
        """Hash whatever the identity needs, before the session's first cool-down (the
        driver calls it at every start and resume); identity() inside a slot never
        hashes."""

    def identity(self) -> dict:
        return {"workload": self.kind}

    def start(self, iter_dir: str) -> dict:
        return {}

    def warmup(self, n: int) -> None:
        pass

    def measure(self) -> dict:
        raise NotImplementedError

    def stop(self) -> None:
        pass

    def pid(self) -> int | None:
        return None

    # Summaries ----------------------------------------------------------------------------
    @classmethod
    def fingerprint(cls, ident: dict | None) -> str:
        """What must stay the same across a configuration's launches."""
        return json.dumps(ident, sort_keys=True)

    @classmethod
    def public_identity(cls, ident: dict) -> dict:
        return {"workload": ident.get("workload")}

    @classmethod
    def publish_blockers(cls, ident: dict | None) -> list[str]:
        return []


REGISTRY: dict[str, type[Workload]] = {}


def register(cls: type[Workload]) -> type[Workload]:
    """Class decorator: make a workload available to plans under its `kind`."""
    if not cls.kind:
        raise ValueError(f"{cls.__name__} has no kind")
    if REGISTRY.get(cls.kind, cls) is not cls:
        raise ValueError(f"workload kind {cls.kind!r} is registered twice")
    REGISTRY[cls.kind] = cls
    return cls


def kinds() -> list[str]:
    return sorted(REGISTRY)


def workload_class(kind: str | None) -> type[Workload]:
    """The class for `kind`; the base class for an unknown kind (an old session's
    results), which has no workload-specific rules."""
    return REGISTRY.get(kind or "", Workload)


def make(host: Host, prof: dict, cfg: dict, ctx: dict) -> Workload:
    return REGISTRY[cfg["workload"]](host, prof, cfg, ctx)
