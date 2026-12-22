"""thermal: the only definition of "cool".

- `baseline`: at least 600 s of idle samples in bench mode, accepted only when the last two
  thirds are flat and no sample is missing. Flat means the Theil-Sen slope (the median of
  the slopes between every pair of samples) of the CPU package and of the GPU is within a
  limit: the package sensor jumps several degrees between samples, which tips a
  least-squares fit over a short tail, whereas the median slope follows the trend. The
  first third is left out so the machine may still settle after bench mode starts. As the
  median slope cannot see a rise confined to the last minute or two, the last sixth's
  trimmed mean must also be within `baseline_step_max_c` (or three standard errors, for a
  noisy sensor) of the rest of the tail. The
  reference value is the median of the last third. Stored with a full snapshot. Never
  reused across boots, beyond its age or by another session.
- `cooldown`: fail closed. A missing value is never "cool". Passes need the rolling median
  of the CPU package within margin of the baseline, the GPU within margin and not still
  falling fast, the fans within margin, K consecutive times, and the minimum gap since the
  last iteration ended. A timeout is reported, never treated as cool.
"""
from __future__ import annotations

import os
import statistics

from . import probe
from .hostio import Host
from .store import read_json, utcnow, write_json_atomic


def slope_per_min(ts: list[float], vs: list[float]) -> float | None:
    """Least-squares slope in units per minute; None with fewer than 3 points."""
    if len(ts) < 3 or len(ts) != len(vs):
        return None
    mt, mv = statistics.fmean(ts), statistics.fmean(vs)
    den = sum((t - mt) ** 2 for t in ts)
    if den == 0:
        return None
    return 60.0 * sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / den


def robust_slope_per_min(ts: list[float], vs: list[float]) -> float | None:
    """Theil-Sen slope in units per minute: the median of the pairwise slopes, so spikes
    and sensor jitter do not tip it. None with fewer than 3 points."""
    if len(ts) < 3 or len(ts) != len(vs):
        return None
    slopes = [(vs[j] - vs[i]) / (ts[j] - ts[i])
              for i in range(len(ts)) for j in range(i + 1, len(ts)) if ts[j] != ts[i]]
    return 60.0 * statistics.median(slopes) if slopes else None


def _trimmed_mean(v: list[float], cut: float = 0.1) -> float:
    v = sorted(v)
    k = int(len(v) * cut)
    return statistics.fmean(v[k:len(v) - k] if k else v)


def late_step(vs: list[float], last_n: int) -> tuple[float, float] | None:
    """Pure: (step, standard error) for the last `last_n` values against the ones before
    them. The step is the difference of their 10%-trimmed means; the standard error is
    that of the difference, the noise estimated robustly from successive differences
    (median absolute deviation). The caller allows the larger of a floor and three
    standard errors. None if too few values."""
    if last_n < 3 or len(vs) - last_n < 3:
        return None
    last, early = vs[-last_n:], vs[:-last_n]
    step = _trimmed_mean(last) - _trimmed_mean(early)
    d = [b - a for a, b in zip(vs, vs[1:])]
    md = statistics.median(d)
    sigma = 1.4826 * statistics.median(abs(x - md) for x in d) / 2 ** 0.5
    se = sigma * (1 / len(last) + 1 / len(early)) ** 0.5
    return step, se


def sample(host: Host, prof: dict) -> dict:
    g = probe.gpu(host, ["temperature.gpu"])
    return {"t": host.monotonic(), "cpu": probe.cpu_package_c(host, prof),
            "gpu": g.get("temperature_gpu"), "fan": probe.fan_max(host, prof)}


def evaluate_baseline(samples: list[dict], prof: dict, fans: bool = True) -> dict:
    """Pure: judge a baseline series. Returns the record, with `valid` and `reasons`."""
    th = prof["thermal"]
    reasons = []
    keys = ["cpu", "gpu"] + (["fan"] if fans else [])
    if not samples:
        return {"valid": False, "reasons": ["no samples"]}
    span = samples[-1]["t"] - samples[0]["t"]
    if span < th["baseline_min_s"] - th["interval_s"]:
        reasons.append(f"only {span:.0f}s of samples (need {th['baseline_min_s']})")
    for k in keys:
        missing = sum(1 for s in samples if s[k] is None)
        if missing:
            reasons.append(f"{missing} missing {k} samples")
    last = samples[len(samples) * 2 // 3:]  # the reference value
    tail = samples[len(samples) // 3:]  # judged for flatness
    rec: dict = {"samples": len(samples), "span_s": round(span, 1)}
    for k in keys:
        vals = [s[k] for s in last if s[k] is not None]
        rec[k] = statistics.median(vals) if vals else None
        rec[f"{k}_range"] = [min(vals), max(vals)] if vals else None
        if k == "fan":
            continue
        pts = [(s["t"], s[k]) for s in tail if s[k] is not None]
        sl = robust_slope_per_min([t for t, _ in pts], [v for _, v in pts])
        rec[f"{k}_slope_per_min"] = None if sl is None else round(sl, 3)
        if sl is None:
            reasons.append(f"no {k} slope")
        elif abs(sl) > th["baseline_slope_max"]:
            reasons.append(f"{k} not flat in the last two thirds ({sl:+.2f} C/min, "
                           f"limit {th['baseline_slope_max']})")
        # The median slope is blind to a rise confined to the last minute or two (most
        # pairs lie before it): the last sixth must also sit where the rest of the tail is.
        ls = late_step([v for _, v in pts], max(3, len(samples) // 6))
        if ls is not None:
            step, se = ls
            allowed = max(th["baseline_step_max_c"], 3 * se)
            rec[f"{k}_late_step_c"] = round(step, 2)
            if abs(step) > allowed:
                reasons.append(f"{k} {'rose' if step > 0 else 'fell'} at the end ("
                               f"{step:+.2f} C in the last sixth, allowed {allowed:.2f})")
    rec["valid"] = not reasons
    rec["reasons"] = reasons
    return rec


def baseline(host: Host, prof: dict, path: str, seconds: int | None = None,
             log=lambda m: None, session: str | None = None) -> dict:
    """Measure, judge and store a baseline. `session` names the session that measured it
    (None: by hand); a session only ever uses its own."""
    th = prof["thermal"]
    secs = max(int(seconds or th["baseline_min_s"]), th["baseline_min_s"])
    snap_before = probe.snapshot(host, prof)
    samples = []
    start = host.monotonic()
    log(f"measuring the idle baseline for {secs}s")
    while host.monotonic() - start <= secs:
        samples.append(sample(host, prof))
        host.sleep(th["interval_s"])
    rec = evaluate_baseline(samples, prof, fans=bool(prof["sensors"]["fan_hwmon"]))
    rec.update(at=utcnow(), at_epoch=host.now(), boot_id=probe.boot_id(host), session=session,
               snapshot_before=snap_before, snapshot_after=probe.snapshot(host, prof),
               series=[{**s, "t": round(s["t"] - start, 1)} for s in samples])
    write_json_atomic(path, rec)
    log(f"baseline {'valid' if rec['valid'] else 'INVALID'}: CPU {rec.get('cpu')} C, "
        f"GPU {rec.get('gpu')} C, fan {rec.get('fan')} rpm; {rec['reasons']}")
    return rec


def usable_baseline(host: Host, prof: dict, path: str,
                    session: str | None = None) -> tuple[dict | None, str]:
    """The stored baseline if still valid; with `session`, only one that session measured
    (an earlier session's baseline, up to its maximum age old, is never adopted)."""
    b = read_json(path)
    if not b:
        return None, "no baseline"
    if not b.get("valid"):
        return None, f"baseline invalid: {b.get('reasons')}"
    if session is not None and b.get("session") != session:
        return None, f"stored baseline belongs to another session ({b.get('session')})"
    if b.get("boot_id") != probe.boot_id(host):
        return None, "baseline is from another boot"
    age = host.now() - b.get("at_epoch", 0)
    if age > prof["thermal"]["baseline_max_age_s"]:
        return None, f"baseline is {age:.0f}s old"
    return b, "ok"


class Cooldown:
    """Pure state machine fed one sample at a time (tests drive it directly)."""

    def __init__(self, base: dict, prof: dict, fans: bool = True):
        self.base, self.th, self.fans = base, prof["thermal"], fans
        self.window: list[dict] = []
        self.passes = 0
        self.missing_since: float | None = None
        self.last_reason = ""

    def feed(self, s: dict) -> str:
        """Returns 'cool', 'warm' or 'sensor-missing' (fail closed)."""
        th = self.th
        need = ["cpu", "gpu"] + (["fan"] if self.fans else [])
        if any(s.get(k) is None for k in need):
            self.passes = 0
            if self.missing_since is None:
                self.missing_since = s["t"]
            self.last_reason = "missing " + ",".join(k for k in need if s.get(k) is None)
            if s["t"] - self.missing_since >= th["missing_max_s"]:
                return "sensor-missing"
            return "warm"
        self.missing_since = None
        self.window.append(s)
        self.window = [x for x in self.window if s["t"] - x["t"] <= th["window_s"]]
        cpu_med = statistics.median(x["cpu"] for x in self.window)
        gpu_slope = slope_per_min([x["t"] for x in self.window], [x["gpu"] for x in self.window])
        reasons = []
        if self.window[-1]["t"] - self.window[0]["t"] < th["window_s"] * 0.5:
            reasons.append("window not filled")
        if cpu_med > self.base["cpu"] + th["margin_c"]:
            reasons.append(f"CPU median {cpu_med:.1f} > {self.base['cpu'] + th['margin_c']:.1f}")
        if s["gpu"] > self.base["gpu"] + th["margin_c"]:
            reasons.append(f"GPU {s['gpu']:.0f} > {self.base['gpu'] + th['margin_c']:.1f}")
        if gpu_slope is None or gpu_slope < th["gpu_slope_min"]:
            reasons.append(f"GPU still falling ({gpu_slope})")
        if self.fans and s["fan"] > self.base["fan"] + th["fan_margin_rpm"]:
            reasons.append(f"fan {s['fan']:.0f} > {self.base['fan'] + th['fan_margin_rpm']:.0f}")
        self.last_reason = "; ".join(reasons)
        if reasons:
            self.passes = 0
            return "warm"
        self.passes += 1
        return "cool" if self.passes >= th["consecutive"] else "warm"


def cooldown(host: Host, prof: dict, base: dict, last_end: float | None,
             log=lambda m: None) -> dict:
    """Wait until cool. Returns {'result': 'cool'|'timeout'|'sensor-missing', ...}."""
    th = prof["thermal"]
    cd = Cooldown(base, prof, fans=bool(prof["sensors"]["fan_hwmon"]))
    start = host.monotonic()
    start_wall = host.now()
    status = "warm"
    while True:
        s = sample(host, prof)
        status = cd.feed(s)
        gap_ok = last_end is None or host.now() - last_end >= th["min_gap_s"]
        if status == "cool" and gap_ok:
            break
        if status == "sensor-missing":
            break
        if host.monotonic() - start >= th["timeout_s"]:
            status = "timeout"
            break
        host.sleep(th["interval_s"])
    out = {"result": status, "waited_s": round(host.monotonic() - start, 1),
           "started": start_wall, "last": s, "reason": cd.last_reason}
    log(f"cool-down: {status} after {out['waited_s']}s ({cd.last_reason or 'within margins'})")
    return out


def warmer(prof: dict, old: dict | None, new: dict) -> str | None:
    """Why `new` is warmer than the first baseline `old` by more than the margin (the
    machine or the room did not get back to its idle), else None."""
    if old is None:
        return None
    m = prof["thermal"]["margin_c"]
    for k in ("cpu", "gpu"):
        if old.get(k) is not None and new.get(k) is not None and new[k] > old[k] + m:
            return f"{k.upper()} {new[k]} C is warmer than the session's first baseline " \
                f"{old[k]} C by more than {m} C"
    return None


def baseline_path(prof: dict) -> str:
    return os.path.join(prof["paths"]["state_dir"], "baseline.json")
