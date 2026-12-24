"""Contamination: what happened on the machine during a measured window, and whether the
iteration is clean.

`Window` reads the counters at the start and end of the window (cgroup CPU, process
ticks, swap pages, disk bytes, the session's own I/O and the dead-man's CPU); `gpu_window`
reads the 1 Hz samples for foreign GPU processes and throttle reasons; `judge` turns the
lot into the reasons an iteration is not clean (none: clean).
"""
from __future__ import annotations

import os

from . import cgroups, probe
from .hostio import Host
from .supervise import deadman_cpu_s


def judge(prof: dict, live_before: dict, live_after: dict, drift: list[str],
          timers_before: list | None, timers_after: list | None,
          ollama_after: list | None, foreign_gpu: list[str],
          window: dict | None = None, ollama_allowed=None,
          ollama_before: list | None = None) -> list[str]:
    """Pure: why a measured iteration is not clean (empty list = clean).

    `window` describes the measured window: `activity` (cgroups.cpu_activity with new
    processes counted), `swap_pages`, `disk_bytes` and `throttle` (NVML reasons seen).
    With `ollama_allowed` (a lease whose subject is Ollama: its declared models), those
    models may be loaded; any other one loaded at the window's open (`ollama_before`) or
    close (`ollama_after`), or an Ollama that cannot be asked, contaminates it."""
    c = prof["contamination"]
    ollama_unit = prof["live"]["ollama_unit"]
    reasons = []
    w = window if window is not None else {}
    secs = max(float(w.get("seconds") or 0), 1.0)
    act = w.get("activity") or {"foreign": []}
    for x in act["foreign"]:
        if x["pct"] > c["foreign_proc_cpu_pct_max"]:
            reasons.append(f"foreign process {x['comm']}({x['pid']}) used {x['cpu_s']} "
                           f"CPU-s ({x['pct']}% of a core)")
    fc = w.get("foreign_cpu_s")
    if fc is None:
        reasons.append("foreign CPU unreadable")
    else:
        rate = round(fc / secs, 3)
        if rate > c["foreign_cpu_rate_max"]:
            top = ", ".join(f"{x['comm']}({x['pid']})" for x in act["foreign"][:5])
            reasons.append(f"foreign CPU {fc} CPU-s in {secs:.0f} s ({rate} CPU-s/s, limit "
                           f"{c['foreign_cpu_rate_max']})"
                           + (f"; busiest processes: {top}" if top else
                              "; no running process to name (it exited)"))
    sw = w.get("swap_pages")
    if sw is None:
        reasons.append("swap activity unreadable")
    elif sw > c["max_swap_pages"]:
        reasons.append(f"swap: {sw} pages in or out during the run")
    db = w.get("disk_bytes")
    if db is None:
        reasons.append("disk I/O unreadable")
    else:
        db = max(0, db - (w.get("own_disk_bytes") or 0))
        if db > c["disk_mib_max"] * 2 ** 20:
            reasons.append(f"disk I/O: {db / 2 ** 20:.0f} MiB beyond the session's own during "
                           f"the run (limit {c['disk_mib_max']})")
    for name in w.get("throttle") or []:
        reasons.append(f"GPU throttled ({name}) during the run")
    for k, a in live_after.items():
        b = live_before.get(k)
        if a is None or b is None:
            reasons.append(f"live service {k}: CPU unreadable")
            continue
        limit = c["ollama_cpu_s_max"] if k == ollama_unit else c["live_cpu_s_max"]
        if a < b:  # the cgroup counter went back: the service restarted mid-run
            reasons.append(f"live service {k} restarted during the run")
        elif a - b > limit:
            reasons.append(f"live service {k} used {a - b:.2f} CPU-s (limit {limit})")
    if ollama_allowed is None:
        if ollama_after:
            reasons.append(f"Ollama loaded a model during the run: {ollama_after}")
    else:
        allowed = {probe.ollama_model(n) for n in ollama_allowed}
        for when, seen in (("open", ollama_before), ("close", ollama_after)):
            if seen is None:
                reasons.append(f"Ollama could not be asked what is loaded at window {when}")
                continue
            extra = sorted(n for n in seen if probe.ollama_model(n) not in allowed)
            if extra:
                reasons.append(f"undeclared Ollama model loaded at window {when}: {extra}")
    reasons += [f"quiet state drifted: {d}" for d in drift]
    if timers_before is None or timers_after is None:
        reasons.append("timers unreadable")
    else:
        last = {(t["unit"], t["user"]): t["last"] for t in timers_before}
        own_prefix = f"{prof['units']['prefix']}-"
        for t in timers_after:
            if (t["unit"] or "").startswith(own_prefix):
                continue  # the session's own dead-man timer
            if t["last"] and t["last"] != last.get((t["unit"], t["user"])):
                reasons.append(f"timer fired: {t['unit']}")
    reasons += [f"foreign GPU process: {g}" for g in foreign_gpu]
    return reasons


def clock_ticks() -> int:
    return os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


class Window:
    """The counters of one measured window: `open` just before the measurement, `close`
    just after it. Totals come from cgroup usage: per-process ticks and /proc/stat disagree
    on NO_HZ_FULL kernels, and exited processes are only in their cgroup. Ticks only name
    the culprits."""

    def __init__(self, host: Host, prof: dict, session: str, driver_unit: str, sdir: str,
                 live: dict[str, str | None], own_paths=()):
        self.host, self.prof, self.sdir, self.live = host, prof, sdir, live
        self.driver_unit = driver_unit
        self.own = cgroups.own_marker(prof, session)
        self.live_paths = {v for v in live.values() if v}
        # Own cgroups outside the unit marker (a lease's labelled containers, its subject's
        # unit); none for a session.
        self.own_paths = set(own_paths)

    def is_own(self, cg: str) -> bool:
        return cgroups.is_own_cgroup(self.own, cg) or cgroups.in_cgroups(cg, self.own_paths)

    def open(self) -> Window:
        h = self.host
        self.p0, self.sw0, self.d0 = probe.proc_table(h), probe.swap_pages(h), \
            probe.disk_bytes(h)
        own_cg0 = cgroups.own_cgroups(self.own, self.p0) | self.own_paths
        dcg = probe.unit_cgroup(h, self.driver_unit, user=True)
        if dcg:
            own_cg0.add(dcg)
        self.own_cg0 = own_cg0
        self.tot0 = probe.cgroup_total_s(h)
        self.dm0 = deadman_cpu_s(self.sdir)
        self.own0 = {cg: probe.cgroup_usage_s(h, cg) for cg in own_cg0}
        self.live0 = cgroups.cgroup_cpu(h, self.live)
        self.io0 = {pid: probe.proc_io(h, pid) for pid, p in self.p0.items()
                    if self.is_own(p["cgroup"])}
        return self

    def close(self) -> None:
        """Read the closing counters. Only files are read here: own cgroups named later
        (`adopt`, a lease's labelled containers, listed through Docker after this) use
        the usage and I/O of every container scope, read now."""
        h = self.host
        self.p1, self.sw1, self.d1 = probe.proc_table(h), probe.swap_pages(h), \
            probe.disk_bytes(h)
        self.tot1 = probe.cgroup_total_s(h)
        self.dm_d = round(max(0.0, deadman_cpu_s(self.sdir) - self.dm0), 3)
        self.live1 = cgroups.cgroup_cpu(h, self.live)
        scopes = {cg for cg in (cgroups.container_scope(p["cgroup"])
                                for p in self.p1.values()) if cg}
        read = self.own_cg0 | cgroups.own_cgroups(self.own, self.p1) | self.own_paths | scopes
        self.usage1 = {cg: probe.cgroup_usage_s(h, cg) for cg in read}
        self.io1 = {pid: probe.proc_io(h, pid) for pid, p in self.p1.items()
                    if self.is_own(p["cgroup"]) or cgroups.container_scope(p["cgroup"])}
        self.adopt()

    def adopt(self, own_paths=()) -> None:
        """Count `own_paths` (own cgroups that appeared within the window, such as a
        labelled container the benchmark started) as own, from the closing counters."""
        self.own_paths |= set(own_paths)
        self.own_cg = self.own_cg0 | cgroups.own_cgroups(self.own, self.p1) | self.own_paths
        self.own_d = sum(max(0.0, (self.usage1.get(cg) or 0.0)
                             - (self.own0.get(cg) or 0.0)) for cg in self.own_cg)
        live1 = self.live1
        live_d = sum(max(0.0, live1[k] - self.live0[k]) for k in self.live
                     if self.live0.get(k) is not None and live1.get(k) is not None)
        self.foreign_cpu = None if self.tot0 is None or self.tot1 is None else \
            round(max(0.0, (self.tot1 - self.tot0) - self.own_d - live_d - self.dm_d), 3)
        # Own I/O per process (/proc/PID/io): the io controller is not delegated to user
        # units, so the units' io.stat does not exist. Own processes that exit within the
        # window are missed, which errs towards contamination.
        self.own_r = self.own_w = 0
        for pid, p in self.p1.items():
            if not self.is_own(p["cgroup"]):
                continue
            now, then = self.io1.get(pid), self.io0.get(pid) or (0, 0)
            if now:
                self.own_r += max(0, now[0] - then[0])
                self.own_w += max(0, now[1] - then[1])

    def judged(self, seconds: float) -> dict:
        """What `judge` reads about the window (`throttle` is added from the samples)."""
        self.activity = cgroups.cpu_activity(self.p0, self.p1, clock_ticks(),
                                             max(seconds, 1e-3), self.own, self.live_paths,
                                             count_new=True, own_paths=self.own_paths)
        return {"seconds": seconds, "activity": self.activity,
                "foreign_cpu_s": self.foreign_cpu,
                "swap_pages": None if self.sw0 is None or self.sw1 is None
                else self.sw1 - self.sw0,
                "disk_bytes": None if self.d0 is None or self.d1 is None
                else self.d1 - self.d0,
                "own_disk_bytes": self.own_r + self.own_w}

    def record(self, judged: dict, gpu: dict, swap_at_launch: int | None) -> dict:
        """The window as kept in the iteration's result."""
        act, hz = self.activity, clock_ticks()
        return {"foreign_cpu_s": self.foreign_cpu,
                "own_cpu_s_cgroup": round(self.own_d, 3),
                "deadman_cpu_s": self.dm_d,
                "own_cgroups": sorted(self.own_cg),
                "process_foreign_cpu_s": act["foreign_cpu_s"],
                "foreign": act["foreign"][:20],
                "kernel_cpu_s": round(act["kernel_ticks"] / hz, 3),
                "own_cpu_s": round(act["own_ticks"] / hz, 3),
                "swap_pages": judged["swap_pages"],
                # from just before the launch: a load's swap-out, outside the window and not
                # judged, but on record
                "swap_pages_since_launch": None if swap_at_launch is None or
                self.sw1 is None else self.sw1 - swap_at_launch,
                "disk_bytes": judged["disk_bytes"],
                "own_read_bytes": self.own_r, "own_write_bytes": self.own_w,
                "gpu_clock_event_bits": hex(gpu["bits"]),
                "sw_power_cap_fraction": round(gpu["cap_samples"] / gpu["samples"], 3)
                if gpu["samples"] else None,
                # Every throttle reason's share of the readings, judged or not.
                "throttle_fractions": {
                    n: round(c / gpu["samples"], 3)
                    for n, c in (gpu.get("throttle_samples") or {}).items()}
                if gpu["samples"] else None}


def gpu_window(samples: list[dict], procs: dict, own: str, live_paths: set[str],
               own_paths=()) -> dict:
    """Pure: from the window's 1 Hz samples, the GPU processes that were neither the
    session's (its units, or `own_paths`) nor a live service's (`foreign`), every
    clock-event reason seen (`bits`), how many readings there were, how many were at the
    SW power cap and how many showed each throttle reason (`throttle_samples`)."""
    foreign, bits_seen, cap, n = [], 0, 0, 0
    by_reason = {name: 0 for name in probe.THROTTLE_BITS.values()}
    for line in samples:
        for a in line.get("gpu_apps") or []:
            cg = procs.get(a["pid"], {}).get("cgroup", "")
            if not cgroups.is_own_cgroup(own, cg) and not cgroups.in_cgroups(cg, live_paths) \
                    and not cgroups.in_cgroups(cg, own_paths):
                foreign.append(f"{a['name']}({a['pid']})")
        bits = probe.clock_event_bits(
            (line.get("gpu") or {}).get("clocks_event_reasons_active"))
        if bits is not None:
            n += 1
            bits_seen |= bits
            cap += probe.has_sw_power_cap(bits)
            for b, name in probe.THROTTLE_BITS.items():
                by_reason[name] += bool(bits & b)
    return {"foreign": foreign, "bits": bits_seen, "cap_samples": cap, "samples": n,
            "throttle_samples": by_reason}
