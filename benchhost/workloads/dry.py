"""Workloads without a model, to exercise the whole loop: `dry-sleep` and `dry-cpu`."""
from __future__ import annotations

import hashlib
import time

from .base import Workload, register


@register
class DrySleep(Workload):
    """No model: sleeps. Exercises the whole loop without load."""
    kind = "dry-sleep"

    def measure(self) -> dict:
        t = time.monotonic()
        self.host.sleep(float(self.p.get("seconds", 1)))
        return {"metrics": {"wall_s": [time.monotonic() - t]}}


@register
class DryCpu(Workload):
    """No model: hashes a small buffer for a fixed amount of work."""
    kind = "dry-cpu"

    def _work(self) -> float:
        buf = b"\0" * (1 << 20)
        t = time.monotonic()
        h = hashlib.sha256()
        for _ in range(int(self.p.get("mib", 64))):
            h.update(buf)
        return time.monotonic() - t

    def warmup(self, n: int) -> None:
        for _ in range(n):
            self._work()

    def measure(self) -> dict:
        reps = int(self.p.get("reps", 3))
        walls = [self._work() for _ in range(reps)]
        mib = int(self.p.get("mib", 64))
        return {"metrics": {"wall_s": walls, "mib_per_s": [mib / w for w in walls]}}
