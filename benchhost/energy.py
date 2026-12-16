"""energy: CPU (RAPL) and GPU energy over the measured window, read at its start and end
only (never at 1 Hz, so reading adds almost no load).

CPU: the RAPL counters are root-only on this kernel, so they come from the root helper's
read-only `cpu-energy` verb. Each zone is a microjoule counter that wraps at
`max_energy_range_uj`. GPU: NVML's total energy since the driver loaded (millijoules),
where nvidia-smi exposes it; some drivers do not, so the 1 Hz power samples also give an
estimate (`gpu_j_sampled`). A reading that cannot be had is null, not an error.
"""
from __future__ import annotations

import re

from . import probe
from .hostio import Host
from .quiet import Quiet, QuietError

ZONE = re.compile(r"intel-rapl(:[0-9]+){1,2}")
NAME = re.compile(r"[A-Za-z0-9_-]{1,32}")


def parse_rapl(text: str) -> dict:
    """zone -> {name, uj, max_uj} from the helper's output; malformed lines are dropped."""
    out = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) == 4 and ZONE.fullmatch(p[0]) and NAME.fullmatch(p[1]) and \
                p[2].isdigit() and p[3].isdigit():
            out[p[0]] = {"name": p[1], "uj": int(p[2]), "max_uj": int(p[3])}
    return out


def read_cpu(q: Quiet) -> dict | None:
    try:
        r = q._helper("cpu-energy", timeout=10)
    except QuietError:
        return None
    z = parse_rapl(r.out) if r.ok else {}
    return z or None


def read_gpu_mj(host: Host) -> float | None:
    # Queried on its own: an unknown field makes nvidia-smi fail the whole query.
    return probe.gpu(host, ["total_energy_consumption"]).get("total_energy_consumption")


def reading(host: Host, q: Quiet) -> dict:
    return {"cpu": read_cpu(q), "gpu_mj": read_gpu_mj(host), "t": host.monotonic()}


def delta_uj(before: int, after: int, max_uj: int) -> int | None:
    """Counter difference allowing for one wrap at max_uj (a window is far shorter than
    the time the counter takes to wrap twice)."""
    d = after - before
    if d < 0:
        if max_uj <= 0:
            return None
        d += max_uj
    return d


def window(before: dict, after: dict) -> dict:
    secs = max(after["t"] - before["t"], 1e-9)
    out: dict = {"seconds": round(after["t"] - before["t"], 3), "cpu_zones": {},
                 "cpu_package_j": None, "cpu_package_w": None,
                 "gpu_j": None, "gpu_w": None}
    b, a = before.get("cpu") or {}, after.get("cpu") or {}
    pkg = None
    for zone in sorted(set(b) & set(a)):
        if b[zone]["name"] != a[zone]["name"]:
            continue
        d = delta_uj(b[zone]["uj"], a[zone]["uj"], a[zone]["max_uj"])
        if d is None:
            continue
        j = d / 1e6
        out["cpu_zones"][zone] = {"name": a[zone]["name"], "joules": round(j, 6)}
        if zone.count(":") == 1 and a[zone]["name"].startswith("package-"):
            pkg = (pkg or 0.0) + j
    if pkg is not None:
        out["cpu_package_j"] = round(pkg, 6)
        out["cpu_package_w"] = round(pkg / secs, 3)
    gb, ga = before.get("gpu_mj"), after.get("gpu_mj")
    if gb is not None and ga is not None and ga >= gb:
        out["gpu_j"] = round((ga - gb) / 1e3, 6)
        out["gpu_w"] = round(out["gpu_j"] / secs, 3)
    return out


def sampled_gpu_j(samples: list[dict]) -> float | None:
    """GPU energy estimated from the 1 Hz power samples: each reading held until the next
    sample (a missing reading adds nothing)."""
    pts = [(s["t"], (s.get("gpu") or {}).get("power_draw")) for s in samples if "t" in s]
    if len(pts) < 2:
        return None
    j = 0.0
    for (t0, w), (t1, _) in zip(pts, pts[1:]):
        if w is not None:
            j += w * (t1 - t0)
    return round(j, 3)
