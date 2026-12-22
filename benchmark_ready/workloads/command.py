"""`command`: any external measurement. The way for a project to benchmark something
without adding Python here: its program prints the result as JSON."""
from __future__ import annotations

import json
import os

from .base import Workload, WorkloadError, register


@register
class Command(Workload):
    """Any external measurement: runs `argv`, whose last stdout line is JSON with a
    "metrics" object. `warmup_argv` (optional) runs uncounted first."""
    kind = "command"

    def _run(self, argv: list[str]) -> dict:
        r = self.host.run(argv, timeout=float(self.p.get("timeout_s", 3600)))
        if not r.ok:
            raise WorkloadError(f"command failed ({r.rc}): {r.err.strip()[-300:]}")
        try:
            return json.loads(r.out.strip().splitlines()[-1])
        except (ValueError, IndexError) as e:
            raise WorkloadError("command printed no JSON result") from e

    def identity(self) -> dict:
        return {"workload": self.kind, "command": os.path.basename(self.p["argv"][0]),
                "identity": self.p.get("identity", {})}

    @classmethod
    def public_identity(cls, ident: dict) -> dict:
        return {"workload": ident.get("workload"), "command": ident.get("command"),
                "identity": ident.get("identity")}

    def warmup(self, n: int) -> None:
        if self.p.get("warmup_argv"):
            for _ in range(n):
                self._run(self.p["warmup_argv"])

    def measure(self) -> dict:
        return self._run(self.p["argv"])
