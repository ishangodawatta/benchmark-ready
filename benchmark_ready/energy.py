"""energy: CPU (RAPL) and GPU energy over the measured window, read at its start and end
only (never at 1 Hz, so reading adds almost no load).

CPU: the RAPL counters are root-only on this kernel, so they come from the root helper's
read-only `cpu-energy` verb. Each zone is a microjoule counter that wraps at
`max_energy_range_uj`. GPU: NVML's total energy since the driver loaded (millijoules),
where nvidia-smi exposes it; some drivers do not, so the 1 Hz power samples also give an
estimate (`gpu_j_sampled`), which can be split between each request's prompt processing
and generation. The readings and the samples share the monotonic clock. A reading that
cannot be had is null, not an error.
"""
from __future__ import annotations

import bisect
import re

from . import probe
from .hostio import Host
from .profile import has_gpu
from .quiet import Quiet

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
    r = q.helper.cpu_energy()
    z = parse_rapl(r.out) if r is not None and r.ok else {}
    return z or None


def read_gpu_mj(host: Host) -> float | None:
    # Queried on its own: an unknown field makes nvidia-smi fail the whole query.
    return probe.gpu(host, ["total_energy_consumption"]).get("total_energy_consumption")


def reading(host: Host, q: Quiet) -> dict:
    """CPU and GPU energy counters now; the GPU's is null (not read) on a machine whose
    profile has no GPU."""
    gpu_mj = read_gpu_mj(host) if has_gpu(q.prof) else None
    return {"cpu": read_cpu(q), "gpu_mj": gpu_mj, "t": host.monotonic()}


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
    out: dict = {"seconds": round(after["t"] - before["t"], 3),
                 "t_start": before["t"], "t_end": after["t"], "cpu_zones": {},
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
    # Subzones are parts of their package: a sum above it means a counter is suspect.
    over = [z for z, v in out["cpu_zones"].items() if z.count(":") == 1 and
            sum(s["joules"] for k, s in out["cpu_zones"].items()
                if k.startswith(z + ":")) > v["joules"] + 0.002]
    if over:
        out["cpu_warning"] = "subzones exceed their package in " + ", ".join(over)
    if pkg is not None:
        out["cpu_package_j"] = round(pkg, 6)
        out["cpu_package_w"] = round(pkg / secs, 3)
    gb, ga = before.get("gpu_mj"), after.get("gpu_mj")
    if gb is not None and ga is not None and ga >= gb:
        out["gpu_j"] = round((ga - gb) / 1e3, 6)
        out["gpu_w"] = round(out["gpu_j"] / secs, 3)
    return out


def power_points(samples: list[dict]) -> list[tuple[float, float]]:
    """(monotonic time, GPU watts) from the sampler's records, timed when the GPU reading
    was taken (`gpu_mono`; older records only have the write time `mono`). A reading
    repeated in several records counts once. Samples without a monotonic time or a power
    reading are left out (the wall-clock `t` is never used)."""
    pts = {}
    for s in samples:
        t = s.get("gpu_mono") if s.get("gpu_mono") is not None else s.get("mono")
        w = (s.get("gpu") or {}).get("power_draw")
        if isinstance(t, (int, float)) and isinstance(w, (int, float)):
            pts.setdefault(float(t), float(w))
    return sorted(pts.items())


def integrate(pts: list[tuple[float, float]], start: float, end: float) -> float | None:
    """Joules over exactly [start, end]: power is linear between samples, interpolated at
    both edges, and held at the first or last reading beyond them."""
    if not pts or end < start:
        return None
    ts = [t for t, _ in pts]

    def watts(t: float) -> float:
        i = bisect.bisect_left(ts, t)
        if i == 0:
            return pts[0][1]
        if i == len(pts):
            return pts[-1][1]
        (t0, w0), (t1, w1) = pts[i - 1], pts[i]
        return w1 if t1 == t0 else w0 + (w1 - w0) * (t - t0) / (t1 - t0)

    knots = [start] + [t for t in ts if start < t < end] + [end]
    return sum((watts(a) + watts(b)) / 2 * (b - a) for a, b in zip(knots, knots[1:]))


def sampled_gpu_j(samples: list[dict], start: float, end: float) -> float | None:
    """GPU energy over the measured window estimated from the 1 Hz power samples."""
    j = integrate(power_points(samples), start, end)
    return None if j is None else round(j, 3)


def sampled_gpu_phases(samples: list[dict], requests: list[dict]) -> dict | None:
    """Sampled GPU energy of the requests' prompt processing and generation. Each request's
    generation ends at its `t_end` and lasts `predicted_ms`; prompt processing lasts
    `prompt_ms` just before it (the server's own timings). Null unless every request has
    them. With 1 Hz samples a phase of a second or two is an estimate, not a measurement."""
    pts = power_points(samples)
    if not pts or not requests:
        return None
    prompt = gen = 0.0
    for r in requests:
        t_end, p_ms, g_ms = r.get("t_end"), r.get("prompt_ms"), r.get("predicted_ms")
        if not all(isinstance(x, (int, float)) for x in (t_end, p_ms, g_ms)):
            return None
        g0 = t_end - g_ms / 1e3
        prompt += integrate(pts, g0 - p_ms / 1e3, g0) or 0.0
        gen += integrate(pts, g0, t_end) or 0.0
    return {"prompt_j": round(prompt, 3), "generated_j": round(gen, 3)}
