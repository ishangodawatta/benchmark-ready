"""thermal: the only definition of "cool".

- `baseline`, mode "fixed" (the default): at least 600 s of idle samples in bench mode,
  accepted only when the last two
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
- `baseline`, mode "settle": sample until the Theil-Sen slopes of the CPU package and the
  GPU over the last `settle_window_s` are within `baseline_slope_max` for
  `settle_consecutive` checks in a row (no sample missing; at most `settle_max_s`), then
  take a `reference_s` reference whose median is the baseline. The reference is invalid
  if a sample is missing or its level sits off the settle window's (the same step test as
  above). A foreign process busier than `settle_proc_cpu_pct_max` of one core between two
  samples (the gate's busy test) starts settling again; the busiest foreign processes
  (comm and pid only) are recorded.
- `cooldown`: fail closed. A missing value is never "cool". Passes need the rolling median
  of the CPU package within margin of the baseline, the GPU within margin and not still
  falling fast, the fans within margin, K consecutive times, and the minimum gap since the
  last iteration ended. A timeout is reported, never treated as cool.

On a machine whose profile has no GPU (`sensors.gpu = "none"`) every rule uses the CPU
package (and the fans) only; the GPU temperature is not read and is null in every record.
"""
from __future__ import annotations

import os
import statistics

from . import cgroups, probe
from .hostio import Host
from .profile import has_gpu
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


def temps(prof: dict) -> list[str]:
    """The temperatures the rules judge: the CPU package, and the GPU if there is one."""
    return ["cpu", "gpu"] if has_gpu(prof) else ["cpu"]


def sample(host: Host, prof: dict) -> dict:
    gpu = probe.gpu(host, ["temperature.gpu"]).get("temperature_gpu") \
        if has_gpu(prof) else None
    return {"t": host.monotonic(), "cpu": probe.cpu_package_c(host, prof),
            "gpu": gpu, "fan": probe.fan_max(host, prof)}


def evaluate_baseline(samples: list[dict], prof: dict, fans: bool = True) -> dict:
    """Pure: judge a baseline series. Returns the record, with `valid` and `reasons`."""
    th = prof["thermal"]
    reasons = []
    keys = temps(prof) + (["fan"] if fans else [])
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
    rec: dict = {"samples": len(samples), "span_s": round(span, 1), "gpu": None}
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


class Settle:
    """Pure state machine for the settle phase of a "settle" baseline, fed one sample at a
    time with the busy foreign processes seen since the previous one (tests drive it
    directly). Settled when the Theil-Sen slopes of the CPU package and the GPU over the
    last `settle_window_s` are both within `baseline_slope_max`, `settle_consecutive`
    checks in a row, with no sample missing in the window. A busy foreign process starts
    settling again from scratch; a sensor missing for `missing_max_s` fails closed."""

    def __init__(self, prof: dict, fans: bool = True):
        self.th, self.fans = prof["thermal"], fans
        self.temps = temps(prof)
        self.keys = self.temps + (["fan"] if fans else [])
        self.window: list[dict] = []
        self.passes = 0
        self.missing_since: float | None = None
        self.restarts: list[dict] = []
        self.last_reason = "window not filled"
        self.slopes: dict = {}

    def restart(self, t: float, reason: str) -> None:
        self.window, self.passes, self.slopes = [], 0, {}
        self.restarts.append({"t": t, "reason": reason})
        self.last_reason = reason

    def feed(self, s: dict, busy: list[str] | None = None) -> str:
        """`busy`: busy foreign processes since the previous sample ([] none, None: the
        process table could not be read). Returns 'settled', 'settling', 'restart' or
        'sensor-missing'."""
        th = self.th
        if busy:
            self.restart(s["t"], "busy processes: " + ", ".join(busy[:5]))
            self.window = [s]
            return "restart"
        missing = [k for k in self.keys if s.get(k) is None]
        if missing:
            if self.missing_since is None:
                self.missing_since = s["t"]
            if s["t"] - self.missing_since >= th["missing_max_s"]:
                self.last_reason = "missing " + ",".join(missing)
                return "sensor-missing"
        else:
            self.missing_since = None
        self.window.append(s)
        # Keep the newest sample at least settle_window_s old, so the window fills on a
        # real loop, whose period is always a little over interval_s.
        while len(self.window) > 1 and s["t"] - self.window[1]["t"] >= th["settle_window_s"]:
            self.window.pop(0)
        reasons = []
        if busy is None:
            reasons.append("cannot read the process table")
        if self.window[-1]["t"] - self.window[0]["t"] < th["settle_window_s"]:
            reasons.append("window not filled")
        gaps = sorted({k for x in self.window for k in self.keys if x.get(k) is None})
        if gaps:
            reasons.append("missing " + ",".join(gaps) + " in the window")
        if not reasons:
            ts = [x["t"] for x in self.window]
            for k in self.temps:
                sl = robust_slope_per_min(ts, [x[k] for x in self.window])
                self.slopes[k] = None if sl is None else round(sl, 3)
                if sl is None:
                    reasons.append(f"no {k} slope")
                elif abs(sl) > th["baseline_slope_max"]:
                    reasons.append(f"{k} not flat ({sl:+.2f} C/min, limit "
                                   f"{th['baseline_slope_max']})")
        self.last_reason = "; ".join(reasons)
        if reasons:
            self.passes = 0
            return "settling"
        self.passes += 1
        return "settled" if self.passes >= th["settle_consecutive"] else "settling"


def evaluate_reference(window: list[dict], ref: list[dict], prof: dict,
                       fans: bool = True) -> dict:
    """Pure: judge the reference taken after settling against the settle window it
    followed. The level is the median of the reference; it is invalid if a sample is
    missing or if its trimmed mean sits further than `baseline_step_max_c` (or three
    standard errors, for a noisy sensor) from the settle window's (a late rise or fall).
    The reference alone is too short for a slope test."""
    th = prof["thermal"]
    keys = temps(prof) + (["fan"] if fans else [])
    reasons = []
    if not ref:
        return {"valid": False, "reasons": ["no reference samples"]}
    rec: dict = {"gpu": None}
    for k in keys:
        missing = sum(1 for s in ref if s.get(k) is None)
        if missing:
            reasons.append(f"{missing} missing {k} samples in the reference")
        vals = [s[k] for s in ref if s.get(k) is not None]
        rec[k] = statistics.median(vals) if vals else None
        rec[f"{k}_range"] = [min(vals), max(vals)] if vals else None
        if k == "fan" or missing:
            continue
        ls = late_step([s[k] for s in window if s.get(k) is not None] + vals, len(vals))
        if ls is None:
            reasons.append(f"too few {k} samples to compare the reference")
            continue
        step, se = ls
        allowed = max(th["baseline_step_max_c"], 3 * se)
        rec[f"{k}_late_step_c"] = round(step, 2)
        if abs(step) > allowed:
            reasons.append(f"{k} {'rose' if step > 0 else 'fell'} during the reference ("
                           f"{step:+.2f} C from the settle window, allowed {allowed:.2f})")
    rec["valid"] = not reasons
    rec["reasons"] = reasons
    return rec


TOP_FOREIGN = 5


class ForeignWatch:
    """CPU use of the processes that are not the benchmark's own between successive
    checks, classified as everywhere else (`cgroups.cpu_activity`: own units and labelled
    containers, live services, kernel threads, the rest foreign). Busy is the gate's
    test: one process above a share of one core. Only comm and pid are kept."""

    def __init__(self, host: Host, prof: dict, session: str | None):
        self.host = host
        self.limit = prof["thermal"]["settle_proc_cpu_pct_max"]
        self.marker = cgroups.own_marker(prof, session) if session else None
        self.own_paths = cgroups.labelled_cgroups(host, prof, session)
        self.live_paths = {v for v in cgroups.live_cgroups(host, prof).values() if v}
        self.hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        self.totals: dict[tuple[str, int], dict] = {}
        self.p0: dict | None = None
        self.t0 = host.monotonic()
        self.started = False

    def check(self) -> list[str] | None:
        """The busy processes since the last check; None if the process table could not
        be read. The first check only takes the starting reading: a span of a fraction
        of a second would make a few clock ticks look busy."""
        p1, t1 = probe.proc_table(self.host), self.host.monotonic()
        first, self.started = not self.started, True
        p0, dt = self.p0, max(t1 - self.t0, 1e-3)
        self.p0, self.t0 = p1, t1
        if not p1:
            return None
        if first:
            return []
        if not p0:
            return None
        act = cgroups.cpu_activity(p0, p1, self.hz, dt, self.marker, self.live_paths,
                                   count_new=False, own_paths=self.own_paths)
        seen = [dict(x, kind="foreign") for x in act["foreign"]]
        seen += [{"comm": c, "pid": pid, "cpu_s": round(cs, 3),
                  "pct": round(100.0 * cs / dt, 1), "kind": "kernel"}
                 for c, pid, cs in act.get("kernel", [])]
        for x in seen:
            tot = self.totals.setdefault((x["comm"], x["pid"]), {
                "comm": x["comm"], "pid": x["pid"], "kind": x["kind"], "cpu_s": 0.0,
                "max_pct": 0.0})
            tot["cpu_s"] = round(tot["cpu_s"] + x["cpu_s"], 3)
            tot["max_pct"] = max(tot["max_pct"], x["pct"])
        return [f"{x['comm']}({x['pid']}) {x['pct']:.0f}%" for x in
                sorted(seen, key=lambda x: -x["pct"]) if x["pct"] > self.limit]

    def top(self, n: int = TOP_FOREIGN) -> list[dict]:
        return sorted(self.totals.values(), key=lambda x: -x["cpu_s"])[:n]


def baseline_budget_s(prof: dict, seconds: int | None = None) -> float:
    """The longest one baseline measurement can take (for heartbeats)."""
    th = prof["thermal"]
    if th["baseline_mode"] == "settle":
        return th["settle_max_s"] + max(int(seconds or 0), th["reference_s"])
    return max(int(seconds or th["baseline_min_s"]), th["baseline_min_s"])


def _settle_baseline(host: Host, prof: dict, seconds: int | None, log,
                     session: str | None) -> tuple[dict, list[dict], float]:
    """Settle, then take the reference. Returns (record, samples, start)."""
    th = prof["thermal"]
    fans = bool(prof["sensors"]["fan_hwmon"])
    ref_s = max(int(seconds or 0), th["reference_s"])
    st = Settle(prof, fans)
    watch = ForeignWatch(host, prof, session)
    samples: list[dict] = []
    start = host.monotonic()
    what = "CPU and GPU are" if has_gpu(prof) else "the CPU is"
    log(f"settling: waiting until {what} flat over {th['settle_window_s']}s "
        f"(at most {th['settle_max_s']}s), then a {ref_s}s reference")
    settled_at = None
    ref: list[dict] = []
    window: list[dict] = []
    rec: dict | None = None
    unreadable = 0  # reference checks without a process table
    while True:
        s = sample(host, prof)
        busy = watch.check()
        if settled_at is None:
            samples.append({**s, "phase": "settle"})
            status = st.feed(s, busy)
            if status == "restart":
                log(f"settling again: {st.last_reason}")
            elif status == "sensor-missing":
                rec = {"valid": False, "reasons": [f"sensor missing for "
                                                   f"{th['missing_max_s']}s while settling "
                                                   f"({st.last_reason})"]}
                break
            elif status == "settled":
                settled_at = host.monotonic()
                window = list(st.window)
                log(f"settled after {settled_at - start:.0f}s; taking the {ref_s}s "
                    f"reference")
        else:
            samples.append({**s, "phase": "reference"})
            if busy:
                reason = "busy processes during the reference: " + ", ".join(busy[:5])
                st.restart(s["t"], reason)
                st.window = [s]
                settled_at, ref, unreadable = None, [], 0
                log(f"settling again: {reason}")
            else:
                ref.append(s)
                unreadable += busy is None
                if s["t"] - ref[0]["t"] >= ref_s:
                    rec = evaluate_reference(window, ref, prof, fans)
                    if unreadable:
                        rec["valid"] = False
                        rec["reasons"].append(f"cannot read the process table "
                                              f"({unreadable} reference samples)")
                    break
        if settled_at is None and host.monotonic() - start >= th["settle_max_s"]:
            rec = {"valid": False, "reasons": [
                f"not settled within {th['settle_max_s']}s ({st.last_reason})"]}
            break
        host.sleep(th["interval_s"])
    def rel(t: float) -> float:
        return round(t - start, 1)
    for k in ["cpu", "gpu"] + (["fan"] if fans else []):
        rec.setdefault(k, None)
    rec.update(mode="settle", samples=len(samples),
               span_s=round(samples[-1]["t"] - samples[0]["t"], 1),
               settle_s=None if settled_at is None else round(settled_at - start, 1),
               restarts=[{"t": rel(r["t"]), "reason": r["reason"]} for r in st.restarts],
               reference={"start_s": rel(ref[0]["t"]), "end_s": rel(ref[-1]["t"]),
                          "span_s": round(ref[-1]["t"] - ref[0]["t"], 1),
                          "samples": len(ref)} if ref else None,
               foreign_top=watch.top())
    for k in ("cpu", "gpu"):
        rec[f"{k}_slope_per_min"] = st.slopes.get(k) if settled_at is not None else None
    return rec, samples, start


def baseline(host: Host, prof: dict, path: str, seconds: int | None = None,
             log=lambda m: None, session: str | None = None) -> dict:
    """Measure, judge and store a baseline. `session` names the session that measured it
    (None: by hand); a session only ever uses its own. With `thermal.baseline_mode =
    "settle"`, `seconds` lengthens the reference (never below `thermal.reference_s`);
    otherwise it lengthens the fixed measurement (never below `thermal.baseline_min_s`)."""
    th = prof["thermal"]
    snap_before = probe.snapshot(host, prof)
    if th["baseline_mode"] == "settle":
        rec, samples, start = _settle_baseline(host, prof, seconds, log, session)
    else:
        secs = max(int(seconds or th["baseline_min_s"]), th["baseline_min_s"])
        samples = []
        start = host.monotonic()
        log(f"measuring the idle baseline for {secs}s")
        while host.monotonic() - start <= secs:
            samples.append(sample(host, prof))
            host.sleep(th["interval_s"])
        rec = evaluate_baseline(samples, prof, fans=bool(prof["sensors"]["fan_hwmon"]))
        rec["mode"] = "fixed"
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
    if has_gpu(prof) and b.get("gpu") is None:  # measured whilst the profile had no GPU
        return None, "baseline has no GPU reading"
    age = host.now() - b.get("at_epoch", 0)
    if age > prof["thermal"]["baseline_max_age_s"]:
        return None, f"baseline is {age:.0f}s old"
    return b, "ok"


class Cooldown:
    """Pure state machine fed one sample at a time (tests drive it directly)."""

    def __init__(self, base: dict, prof: dict, fans: bool = True):
        self.base, self.th, self.fans = base, prof["thermal"], fans
        self.gpu = has_gpu(prof)
        self.window: list[dict] = []
        self.passes = 0
        self.missing_since: float | None = None
        self.last_reason = ""

    def feed(self, s: dict) -> str:
        """Returns 'cool', 'warm' or 'sensor-missing' (fail closed)."""
        th = self.th
        need = ["cpu"] + (["gpu"] if self.gpu else []) + (["fan"] if self.fans else [])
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
        reasons = []
        if self.window[-1]["t"] - self.window[0]["t"] < th["window_s"] * 0.5:
            reasons.append("window not filled")
        if cpu_med > self.base["cpu"] + th["margin_c"]:
            reasons.append(f"CPU median {cpu_med:.1f} > {self.base['cpu'] + th['margin_c']:.1f}")
        if self.gpu:
            gpu_slope = slope_per_min([x["t"] for x in self.window],
                                      [x["gpu"] for x in self.window])
            if s["gpu"] > self.base["gpu"] + th["margin_c"]:
                reasons.append(f"GPU {s['gpu']:.0f} > "
                               f"{self.base['gpu'] + th['margin_c']:.1f}")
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
