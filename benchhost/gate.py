"""gate: is the machine quiet *and in the expected state*? Thermal readiness is not judged
here (thermal owns that); temperatures are only recorded.

Verdicts: `pass`, `wait` (transient: try again later) and `abort` (the session cannot
produce clean numbers until someone fixes something). A value that cannot be read is
never a pass.

Processes are matched on their exact `comm` or their cgroup, never a substring of a
command line. The benchmark's own processes are recognised by cgroup (the session's
transient units), and they are the only busy exemptions. Live services may exist but
must be idle.
"""
from __future__ import annotations

import os

from . import probe
from .hostio import Host
from .quiet import Quiet, is_own_cgroup  # noqa: F401 - re-exported

PASS, WAIT, ABORT = "pass", "wait", "abort"
EXIT = {PASS: 0, WAIT: 75, ABORT: 2}


def live_cgroups(host: Host, prof: dict) -> dict[str, str | None]:
    """Name -> cgroup path of every live service (user units, system units, containers)."""
    out: dict[str, str | None] = {}
    for u in prof["live"]["user_units"]:
        out[u] = probe.unit_cgroup(host, u, user=True)
    for u in prof["live"]["system_units"]:
        out[u] = probe.unit_cgroup(host, u, user=False)
    if prof["live"]["projects"]:
        for c in probe.containers(host) or []:
            if c["project"] in prof["live"]["projects"] and c["running"]:
                out[f"container:{c['name']}"] = f"/system.slice/docker-{c['id']}.scope"
    return out


def cgroup_cpu(host: Host, cgs: dict[str, str | None]) -> dict[str, float | None]:
    return {k: probe.cgroup_usage_s(host, v) for k, v in cgs.items()}


def own_marker(prof: dict, session: str) -> str:
    return f"{prof['units']['prefix']}-{session}"


def own_cgroups(marker: str | None, procs: dict) -> set[str]:
    """The session's own unit cgroups, cut at the unit segment, from the processes seen."""
    out = set()
    for p in procs.values():
        segs = p["cgroup"].split("/")
        for i in range(len(segs)):
            if is_own_cgroup(marker, "/".join(segs[i:i + 1])):
                out.add("/".join(segs[:i + 1]))
                break
    return out


def is_kernel_thread(pid: int, p: dict) -> bool:
    return pid == 2 or p.get("ppid") == 2


def cpu_activity(p0: dict, p1: dict, hz: float, dt: float, marker: str | None,
                 live_paths: set[str], count_new: bool) -> dict:
    """Pure: CPU use between two process tables, split into own, live, kernel and foreign.
    With count_new, a process absent from p0 counts with all its ticks (it started within
    the window)."""
    out = {"own_ticks": 0, "live_ticks": 0, "kernel_ticks": 0, "foreign_ticks": 0,
           "foreign": []}
    for pid, p in p1.items():
        before = p0.get(pid)
        if before is not None and before["comm"] != p["comm"]:
            before = None  # pid reused
        if before is None and not count_new:
            continue
        d = p["ticks"] - (before["ticks"] if before else 0)
        if d <= 0:
            continue
        cg = p["cgroup"]
        if is_own_cgroup(marker, cg):
            out["own_ticks"] += d
        elif any(cg == lp or cg.startswith(lp + "/") for lp in live_paths):
            out["live_ticks"] += d
        elif is_kernel_thread(pid, p):
            out["kernel_ticks"] += d
            out["kernel"] = out.get("kernel", []) + [(p["comm"], pid, d / hz)]
        else:
            out["foreign_ticks"] += d
            out["foreign"].append({"comm": p["comm"], "pid": pid, "cpu_s": round(d / hz, 3),
                                   "pct": round(100.0 * d / hz / dt, 1)})
    out["foreign"].sort(key=lambda x: -x["cpu_s"])
    out["foreign_cpu_s"] = round(out["foreign_ticks"] / hz, 3)
    return out


def check(host: Host, prof: dict, quiet: Quiet, token: str | None, session: str | None,
          duration_s: float, vram_ref_mib: float | None = None) -> dict:
    g = prof["gate"]
    reasons: list[tuple[str, str]] = []
    wait_until = None

    def add(sev: str, msg: str) -> None:
        reasons.append((sev, msg))

    # Lease and the recorded quiet state.
    st = quiet.state()
    if st is None or st.get("phase") != "on":
        add(ABORT, "bench mode is not on")
    elif token is not None and st["owner"].get("token") != token:
        add(ABORT, "bench mode is held by another session")
    else:
        for d in quiet.check(st):
            add(WAIT, d)

    # Units that the owner masked permanently must still be masked.
    for u in prof["units"]["expect_masked"]:
        s = probe.unit_state(host, u)
        if s["LoadState"] != "masked":
            add(ABORT, f"{u} is expected to be masked but is {s['LoadState']}")
        if s["ActiveState"] in ("active", "activating"):
            add(ABORT, f"{u} is running")

    # Power.
    plat = probe.platform(host)
    if g["require_ac"] and plat["ac_online"] is not True:
        add(ABORT, f"not on mains power ({plat['ac_online']})")
    if g["power_profile"] and plat["power_profile"] != g["power_profile"]:
        add(ABORT, f"power profile is {plat['power_profile']}, want {g['power_profile']}")

    # Timers due within the iteration.
    tm = probe.timers(host)
    if tm is None:
        add(WAIT, "cannot list timers")
    else:
        now = host.now()
        horizon = now + duration_s + g["timer_margin_s"]
        own_prefix = f"{prof['units']['prefix']}-"
        for t in tm:
            if (t["unit"] or "").startswith(own_prefix):
                continue  # the session's own dead-man timer
            if t["next"] is not None and now - 5 <= t["next"] <= horizon:
                add(WAIT, f"timer {t['unit']} due in {t['next'] - now:.0f}s")
                wait_until = max(wait_until or 0, t["next"] + g["timer_margin_s"])

    # Process and cgroup CPU over the sample window.
    marker = own_marker(prof, session) if session else None
    live = live_cgroups(host, prof)
    live_paths = {v for v in live.values() if v}
    hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    p0, c0, s0, l0 = (probe.proc_table(host), probe.cpu_times(host),
                      probe.swap_pages(host), cgroup_cpu(host, live))
    t0 = host.monotonic()
    host.sleep(g["sample_s"])
    p1, c1, s1, l1 = (probe.proc_table(host), probe.cpu_times(host),
                      probe.swap_pages(host), cgroup_cpu(host, live))
    dt = max(host.monotonic() - t0, 1e-3)

    def is_own(cg: str) -> bool:
        return is_own_cgroup(marker, cg)

    def is_live(cg: str) -> bool:
        return any(cg == lp or cg.startswith(lp + "/") for lp in live_paths)

    act = cpu_activity(p0, p1, hz, dt, marker, live_paths, count_new=False)
    own_ticks = act["own_ticks"]
    # The gate judges kernel threads too: before a measurement nothing should make them busy.
    busy = [f"{x['comm']}({x['pid']}) {x['pct']:.0f}%" for x in act["foreign"]
            if x["pct"] > g["max_proc_cpu_pct"]]
    for comm, pid, cpu_s in act.get("kernel", []):
        if 100.0 * cpu_s / dt > g["max_proc_cpu_pct"]:
            busy.append(f"{comm}({pid}) {100.0 * cpu_s / dt:.0f}%")
    if busy:
        add(WAIT, "busy processes: " + ", ".join(busy[:10]))
    forbidden = sorted({p["comm"] for p in p1.values() if p["comm"] in g["forbidden_comm"]})
    if forbidden:
        add(WAIT, "forbidden processes present: " + ", ".join(forbidden))

    idle_pct = None
    if c0 and c1 and c1[0] > c0[0]:
        idle_pct = 100.0 * ((c1[1] - c0[1]) + own_ticks) / (c1[0] - c0[0])
        if idle_pct < g["min_idle_pct"]:
            add(WAIT, f"CPU {idle_pct:.1f}% idle (need {g['min_idle_pct']})")
    else:
        add(WAIT, "cannot read CPU idle")

    live_pct = {}
    for k in live:
        if l0.get(k) is None or l1.get(k) is None:
            live_pct[k] = None
            if live[k] is not None:
                add(WAIT, f"cannot read CPU of live service {k}")
            continue
        live_pct[k] = round(100.0 * (l1[k] - l0[k]) / dt, 2)
        if live_pct[k] < 0:
            add(WAIT, f"live service {k} restarted during the sample")
        elif live_pct[k] > prof["live"]["idle_cpu_pct"]:
            add(WAIT, f"live service {k} busy ({live_pct[k]}% of a core)")

    swap = None if s0 is None or s1 is None else s1 - s0
    if swap is None:
        add(WAIT, "cannot read swap activity")
    elif swap > g["max_swap_pages"]:
        add(WAIT, f"swapping ({swap} pages in {dt:.0f}s)")

    # GPU: only live or own compute processes, idle, the expected free memory.
    gp = probe.gpu(host)
    apps = probe.gpu_apps(host)
    if apps is None:
        add(WAIT, "cannot list GPU processes")
    else:
        for a in apps:
            cg = p1.get(a["pid"], {}).get("cgroup", "")
            if not (is_own(cg) or is_live(cg)):
                add(WAIT, f"other GPU process {a['name']}({a['pid']})")
    if gp.get("utilization_gpu") is None:
        add(WAIT, "cannot read GPU utilisation")
    elif gp["utilization_gpu"] > 5 and not any(
            is_own(p1.get(a["pid"], {}).get("cgroup", "")) for a in apps or []):
        add(WAIT, f"GPU {gp['utilization_gpu']:.0f}% busy")
    free = gp.get("memory_free")
    if vram_ref_mib is not None:
        if free is None:
            add(WAIT, "cannot read free VRAM")
        elif abs(free - vram_ref_mib) > g["vram_tolerance_mib"]:
            add(WAIT, f"free VRAM {free:.0f} MiB, reference {vram_ref_mib:.0f} "
                      f"(tolerance {g['vram_tolerance_mib']})")

    # Live Ollama must have nothing loaded.
    if prof["live"]["ollama_url"]:
        loaded = probe.ollama_loaded(host, prof["live"]["ollama_url"])
        if loaded is None:
            add(WAIT, "cannot ask Ollama what is loaded")
        elif loaded:
            add(WAIT, f"Ollama has models loaded: {loaded}")

    # Temperatures are recorded, and must be readable.
    cpu_c = probe.cpu_package_c(host, prof)
    if cpu_c is None:
        add(ABORT, "CPU package temperature unreadable")
    if gp.get("temperature_gpu") is None:
        add(ABORT, "GPU temperature unreadable")

    verdict = ABORT if any(s == ABORT for s, _ in reasons) else WAIT if reasons else PASS
    return {
        "verdict": verdict, "reasons": [f"{s}: {m}" for s, m in reasons],
        "wait_until": wait_until, "at": host.now(), "sample_s": round(dt, 2),
        "cpu_idle_pct": None if idle_pct is None else round(idle_pct, 1),
        "live_cpu_pct": live_pct, "swap_pages": swap, "gpu": gp, "gpu_apps": apps,
        "cpu_package_c": cpu_c, "fans_rpm": probe.fans_rpm(host, prof),
        "ac_online": plat["ac_online"], "power_profile": plat["power_profile"],
    }


def wait_for(host: Host, prof: dict, quiet: Quiet, token, session, duration_s,
             vram_ref_mib=None, max_s=None, log=lambda m: None) -> dict:
    """Retry until pass or abort, or until max_s; the last record is returned."""
    max_s = prof["gate"]["wait_max_s"] if max_s is None else max_s
    start = host.monotonic()
    while True:
        r = check(host, prof, quiet, token, session, duration_s, vram_ref_mib)
        if r["verdict"] != WAIT or host.monotonic() - start >= max_s:
            r["waited_s"] = round(host.monotonic() - start, 1)
            return r
        log("gate: wait (" + "; ".join(r["reasons"][:4]) + ")")
        pause = prof["gate"]["poll_s"]
        if r["wait_until"]:
            pause = max(pause, min(r["wait_until"] - host.now(), max_s))
        host.sleep(pause)
