"""Whose processes are whose: the session's own units, the live services and kernel
threads, told apart by cgroup (never by a substring of a command line), and CPU use split
between them and everything else (foreign)."""
from __future__ import annotations

import re

from . import probe
from .hostio import Host
from .profile import has_docker


def is_own_cgroup(marker: str | None, cg: str) -> bool:
    """True if the cgroup belongs to one of the session's own units: the driver or the
    lease (`<marker>.service`) and every unit named under the marker
    (`<marker>-*.service` or `.scope`: servers, exec units, window samplers, the dead-man).
    Matched on whole path segments, so session s1 never exempts session s10, and anything
    outside the marker (an agent's own shell, for example) stays foreign."""
    if not marker:
        return False
    pat = re.compile(re.escape(marker) + r"(\.service|-[^/]+\.(service|scope))")
    return any(pat.fullmatch(seg) for seg in cg.split("/"))


def self_is_own(host, marker: str | None) -> bool:
    """Whether this process runs in one of the session's own units (its cgroup v2 line,
    `0::`, also on a hybrid system); False when the cgroup cannot be read."""
    lines = (host.read("/proc/self/cgroup") or "").splitlines()
    cg = next((x[3:] for x in lines if x.startswith("0::")), "")
    return bool(cg) and is_own_cgroup(marker, cg)


def in_cgroups(cg: str, paths) -> bool:
    """True if `cg` is one of `paths` or below one of them."""
    return any(cg == p or cg.startswith(p + "/") for p in paths)


def live_cgroups(host: Host, prof: dict) -> dict[str, str | None]:
    """Name -> cgroup path of every live service (user units, system units, containers)."""
    out: dict[str, str | None] = {}
    for u in prof["live"]["user_units"]:
        out[u] = probe.unit_cgroup(host, u, user=True)
    for u in prof["live"]["system_units"]:
        out[u] = probe.unit_cgroup(host, u, user=False)
    if has_docker(prof) and prof["live"]["projects"]:
        for c in probe.containers(host) or []:
            if c["project"] in prof["live"]["projects"] and c["running"]:
                out[f"container:{c['name']}"] = f"/system.slice/docker-{c['id']}.scope"
    return out


def cgroup_of_unit(host: Host, prof: dict, unit: str) -> str | None:
    """A unit's cgroup: as a system unit unless the profile lists it under
    live.user_units; the other kind if that finds none."""
    user = unit in prof["live"]["user_units"]
    return probe.unit_cgroup(host, unit, user=user) or \
        probe.unit_cgroup(host, unit, user=not user)


SCOPE = re.compile(r"docker-[0-9a-f]{64}\.scope")


def container_scope(cg: str) -> str | None:
    """The container scope (systemd cgroup driver: `docker-<id>.scope`) a cgroup is in."""
    segs = cg.split("/")
    for i, seg in enumerate(segs):
        if SCOPE.fullmatch(seg):
            return "/".join(segs[:i + 1])
    return None


def scope_container_id(cg: str) -> str | None:
    """The container id of a `docker-<id>.scope` cgroup."""
    scope = container_scope(cg)
    return scope.rsplit("/docker-", 1)[1][:-len(".scope")] if scope else None


def labelled_cgroups(host: Host, prof: dict, session: str | None) -> set[str]:
    """The cgroups (systemd's `docker-<id>.scope`) of the running containers labelled with
    the lease's session: the benchmark's own. Empty, without running docker, on a machine
    whose profile has no Docker."""
    if not session or not has_docker(prof):
        return set()
    return {f"/system.slice/docker-{c['id']}.scope" for c in probe.containers(host) or []
            if c["running"] and c.get("bench_session") == session}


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
                 live_paths: set[str], count_new: bool, own_paths=()) -> dict:
    """Pure: CPU use between two process tables, split into own, live, kernel and foreign.
    With count_new, a process absent from p0 counts with all its ticks (it started within
    the window). `own_paths` are further own cgroups (a lease's labelled containers, its
    subject's unit)."""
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
        if is_own_cgroup(marker, cg) or in_cgroups(cg, own_paths):
            out["own_ticks"] += d
        elif in_cgroups(cg, live_paths):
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
