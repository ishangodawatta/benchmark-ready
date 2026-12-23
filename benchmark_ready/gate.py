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
from .cgroups import (
    cgroup_cpu,
    cpu_activity,
    cgroup_of_unit,
    in_cgroups,
    is_own_cgroup,
    labelled_cgroups,
    live_cgroups,
    own_marker,
)
from .quiet import Quiet

PASS, WAIT, ABORT = "pass", "wait", "abort"
EXIT = {PASS: 0, WAIT: 75, ABORT: 2}


def check(host: Host, prof: dict, quiet: Quiet, token: str | None, session: str | None,
          duration_s: float, vram_ref_mib: float | None = None,
          ollama_allowed=None) -> dict:
    """`ollama_allowed`: inside a lease whose subject is Ollama, the declared models, which
    may be loaded (the lease's first gate passes None: nothing may be loaded)."""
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
    # Dynamic Boost changes the GPU's power limit: a run compares only with runs in the same
    # state. Recorded always; judged unless the profile says "any".
    powerd = probe.nvidia_powerd(host)
    want = g["nvidia_powerd"]
    if want != "any":
        now = powerd["active_state"]
        if now is None:
            add(WAIT, "cannot read the state of nvidia-powerd")
        elif now not in ("active", "inactive"):
            # Failed, changing or anything else: not a known state (not installed reads as
            # inactive).
            add(WAIT, f"nvidia-powerd is {now} ({powerd['load_state']}), want {want}")
        elif now != want:
            add(ABORT, f"nvidia-powerd is {now} ({powerd['load_state']}), want {want}")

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
    # Containers labelled with the session of the lease that holds bench mode are its own.
    lease_session = Quiet.lease_part(st).get("session")
    own_paths = labelled_cgroups(host, session) if session and session == lease_session \
        else set()
    if own_paths:
        quiet.note_labelled_seen(st, session)
    live = live_cgroups(host, prof)
    ounit = prof["live"]["ollama_unit"]
    if ollama_allowed is not None and ounit and ounit not in live:
        # The subject must still be idle here, and its GPU processes are not foreign.
        live[ounit] = cgroup_of_unit(host, prof, ounit)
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
        return is_own_cgroup(marker, cg) or in_cgroups(cg, own_paths)

    def is_live(cg: str) -> bool:
        return in_cgroups(cg, live_paths)

    act = cpu_activity(p0, p1, hz, dt, marker, live_paths, count_new=False,
                       own_paths=own_paths)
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

    # Live Ollama must have nothing loaded (a lease's subject: only its declared models).
    if prof["live"]["ollama_url"]:
        loaded = probe.ollama_loaded(host, prof["live"]["ollama_url"])
        if loaded is None:
            add(WAIT, "cannot ask Ollama what is loaded")
        elif ollama_allowed is not None:
            allowed = {probe.ollama_model(n) for n in ollama_allowed}
            extra = [n for n in loaded if probe.ollama_model(n) not in allowed]
            if extra:
                add(WAIT, f"Ollama has undeclared models loaded: {extra}")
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
        "nvidia_powerd": powerd,
    }


def wait_for(host: Host, prof: dict, quiet: Quiet, token, session, duration_s,
             vram_ref_mib=None, max_s=None, log=lambda m: None, ollama_allowed=None) -> dict:
    """Retry until pass or abort, or until max_s; the last record is returned."""
    max_s = prof["gate"]["wait_max_s"] if max_s is None else max_s
    start = host.monotonic()
    while True:
        r = check(host, prof, quiet, token, session, duration_s, vram_ref_mib,
                  ollama_allowed)
        if r["verdict"] != WAIT or host.monotonic() - start >= max_s:
            r["waited_s"] = round(host.monotonic() - start, 1)
            return r
        log("gate: wait (" + "; ".join(r["reasons"][:4]) + ")")
        pause = prof["gate"]["poll_s"]
        if r["wait_until"]:
            pause = max(pause, min(r["wait_until"] - host.now(), max_s))
        host.sleep(pause)
