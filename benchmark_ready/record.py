"""The machine-state record: what the machine was set to for a lease, written when the
lease is prepared and again when it is restored, and on demand (`bench record`).

`public` holds only what may be published beside a result (no path, no container or unit
name, no environment); `private` keeps the rest. The comparability key is a sha256 over a
fixed list of public fields (`KEY_FIELDS`): two runs whose keys match ran on the same
hardware, firmware, driver, kernel and power settings. Fields that move on their own
(temperatures, the enforced power limit under Dynamic Boost, clock-event reasons) are
recorded but not in the key. A value that cannot be read is null, and null is hashed as
null.

Used by the restore path (`quiet off` in a lease's ExecStopPost), so it imports no
session or workload code.
"""
from __future__ import annotations

import hashlib
import json
import os

from . import identity, probe
from .errors import LeakError
from .profile import has_gpu
from .store import write_json_atomic

SCHEMA_VERSION = 1

# The comparability key's fields, in order. Append only: a change makes old keys differ.
KEY_FIELDS = (
    "gpu.name", "gpu.vbios", "gpu.driver", "gpu.cuda",
    "gpu.power_default_limit", "gpu.power_min_limit", "gpu.power_max_limit",
    "gpu.nvidia_powerd", "gpu.persistence", "gpu.clock_lock",
    "cpu.model", "cpu.microcode", "cpu.governor", "cpu.epp", "cpu.pstate", "cpu.no_turbo",
    "cpu.min_freq_khz", "cpu.max_freq_khz", "cpu.scaling_min_khz", "cpu.scaling_max_khz",
    "platform.product", "platform.bios", "platform.platform_profile",
    "platform.power_profile", "platform.ac_online", "platform.charge_limit",
    "kernel.release", "kernel.cmdline_sha256", "kernel.thp", "kernel.swappiness",
)

CPUFREQ = "/sys/devices/system/cpu/cpu0/cpufreq"
GPU_RECORD_FIELDS = ["name", "vbios_version", "driver_version", "persistence_mode",
                     "clocks_event_reasons.active"]


def _int(host, path: str) -> int | None:
    v = probe.first_line(host, path)
    return int(v) if v is not None and v.isdigit() else None


def field(public: dict, name: str):
    """The value of a dotted field name in the public part (None if absent)."""
    cur = public
    for part in name.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def key(public: dict) -> str:
    vals = [[f, field(public, f)] for f in KEY_FIELDS]
    return hashlib.sha256(json.dumps(vals, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


def _sha256_file(path: str | None) -> str | None:
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def build(host, prof: dict, kind: str, state: dict | None = None, lease: dict | None = None,
          baseline: dict | None = None, profile_path: str | None = None,
          repo: str | None = None, restore: dict | None = None) -> dict:
    """The record now. `state` is the quiet state (toggles, stopped items), `lease` the
    lease file, `baseline` the lease's baseline in use, `restore` what the restore removed
    for the lease (`lease_restore` in the quiet state)."""
    # A machine whose profile has no GPU reads nothing about one: every gpu field is null.
    gpu = has_gpu(prof)
    g = probe.gpu(host, GPU_RECORD_FIELDS) if gpu else {}
    power = identity.gpu_power(host, prof)
    plat = probe.platform(host)
    st = state or {}
    toggles = [{k: t.get(k) for k in ("kind", "value", "original", "state")}
               for t in st.get("toggles", []) if t.get("state") != "undone"]
    lock = next((t["value"] for t in toggles
                 if t["kind"] == "gpu_clock_lock" and t["state"] == "applied"), None)
    cmdline = probe.first_line(host, "/proc/cmdline")
    units = st.get("units", [])
    # `--harness DIR`: the caller's repository, as at lease start (public) and now.
    caller_dir = (lease or {}).get("harness_dir")
    caller_start = (lease or {}).get("harness_start") or {}
    caller = None if not caller_dir else {"commit": caller_start.get("commit"),
                                          "dirty": caller_start.get("dirty")}
    caller_now = identity.git_revision(host, caller_dir, whole=True) if caller_dir else None
    removed = [c.get("name") or c.get("id")
               for c in (restore or {}).get("containers_removed") or [] if c.get("removed")]
    unloaded = [x.get("model") for x in (restore or {}).get("ollama_unloaded") or []
                if x.get("unloaded")]
    subject = (lease or {}).get("subject")
    public = {
        "gpu": {
            "name": g.get("name"), "vbios": g.get("vbios_version"),
            "driver": g.get("driver_version"),
            "cuda": identity.cuda_version(host) if gpu else None,
            "power_limit": power.get("power_limit"),
            "enforced_power_limit": power.get("enforced_power_limit"),
            "power_default_limit": power.get("power_default_limit"),
            "power_min_limit": power.get("power_min_limit"),
            "power_max_limit": power.get("power_max_limit"),
            "nvidia_powerd": power.get("nvidia_powerd"),
            "persistence": g.get("persistence_mode"),
            "clock_lock": lock,
            "clock_event_reasons": g.get("clocks_event_reasons_active"),
        },
        "cpu": {
            "model": plat["cpu_model"], "microcode": plat["microcode"],
            "governor": plat["governor"], "epp": plat["epp"],
            "pstate": probe.first_line(host, "/sys/devices/system/cpu/intel_pstate/status"),
            "no_turbo": plat["no_turbo"],
            "min_freq_khz": _int(host, f"{CPUFREQ}/cpuinfo_min_freq"),
            "max_freq_khz": _int(host, f"{CPUFREQ}/cpuinfo_max_freq"),
            "scaling_min_khz": _int(host, f"{CPUFREQ}/scaling_min_freq"),
            "scaling_max_khz": _int(host, f"{CPUFREQ}/scaling_max_freq"),
        },
        "platform": {
            "product": plat["product"], "bios": plat["bios_version"],
            "platform_profile": plat["platform_profile"],
            "power_profile": plat["power_profile"], "ac_online": plat["ac_online"],
            "charge_limit": plat["battery_charge_limit"],
        },
        "kernel": {
            "release": probe.first_line(host, "/proc/sys/kernel/osrelease"),
            "cmdline_sha256": hashlib.sha256(cmdline.encode()).hexdigest()
            if cmdline else None,
            "thp": plat["thp"],
            "thp_defrag": probe.first_line(host, "/sys/kernel/mm/transparent_hugepage/defrag"),
            "swappiness": plat["swappiness"],
        },
        "bench_mode": {
            "toggles": toggles,
            "containers_stopped": sum(1 for c in st.get("containers", []) if c.get("stopped")),
            "units_masked": sum(1 for u in units if u.get("masked")),
            "units_stopped_only": sum(1 for u in units
                                      if not u.get("masked") and u.get("stopped_only")),
            # `--keep-project`: how many compose projects this lease kept running on top of
            # the profile (their names are private).
            "kept_projects_extra": len((lease or {}).get("keep_projects") or []),
            # Containers labelled with the lease's session, removed by its restore.
            "labelled_containers_removed": len(removed),
            # `--subject`: what the lease measured; model names and the unit are private.
            "subject": None if not subject else {
                "kind": subject.get("kind"), "models": len(subject.get("models") or []),
                "unloaded": len(unloaded)},
        },
        "baseline": None if not baseline else {
            k: baseline.get(k) for k in ("cpu", "gpu", "fan", "at", "session", "mode")},
        "lease": None if not lease else {
            **{k: lease.get(k) for k in ("session", "mode", "max_s", "idle_s", "created_at",
                                         "deadline_at", "running_at", "ended_at")},
            "end_category": end_category(lease.get("end_reason"))},
        "harness": {**(identity.git_revision(host, repo) or {"commit": None, "dirty": None}
                       if repo else {"commit": None, "dirty": None}),
                    "profile_sha256": _sha256_file(profile_path),
                    "caller": caller},
    }
    private = {
        "kernel_cmdline": cmdline,
        "profile_path": profile_path,
        "containers_stopped": [c.get("name") for c in st.get("containers", [])
                               if c.get("stopped")],
        "units": [u.get("unit") for u in units],
        "lease_dir": (lease or {}).get("dir"),
        "command": (lease or {}).get("command"),
        "end_reason": (lease or {}).get("end_reason"),
        "owner_approved": (lease or {}).get("owner_approved"),
        "kept_projects_extra": list((lease or {}).get("keep_projects") or []),
        "harness_dir": caller_dir,
        "labelled_containers_removed": removed,
        "subject": None if not subject else {k: subject.get(k)
                                             for k in ("kind", "models", "unit")},
        "ollama_unloaded": unloaded,
    }
    why = publish_blockers(public["harness"], caller, caller_now,
                           (lease or {}).get("bench_harness_start"))
    return {"schema_version": SCHEMA_VERSION, "kind": kind, "at": host.now(),
            "comparability_key": key(public), "comparability_fields": list(KEY_FIELDS),
            "publishable": not why, "not_publishable_because": why,
            "public": public, "private": private}


def publish_blockers(harness: dict, caller: dict | None, caller_now: dict | None,
                     bench_start: dict | None = None) -> list[str]:
    """Why a lease's figures may not be published: this repository (bench.py's) must be
    committed, the rule sessions follow, at lease start (`bench_start`, when the lease
    recorded it) and now; and with `--harness`, the caller's repository must have been
    clean at lease start, still be clean now and still be at the same commit."""
    why = []
    if bench_start is not None and bench_start.get("dirty") is not False:
        why.append("harness had uncommitted changes at lease start"
                   if bench_start.get("dirty") else "harness revision unknown at lease start")
    if harness.get("dirty") is not False:
        why.append("harness had uncommitted changes" if harness.get("dirty")
                   else "harness revision unknown")
    if caller is not None:
        if caller.get("dirty") is not False:
            why.append("caller's harness had uncommitted changes at lease start"
                       if caller.get("dirty") else
                       "caller's harness state unknown at lease start")
        if caller_now is None or caller_now.get("dirty") is not False:
            why.append("caller's harness has uncommitted changes at record"
                       if (caller_now or {}).get("dirty") else
                       "caller's harness state unknown at record")
        if caller_now is not None and caller_now.get("commit") != caller.get("commit"):
            why.append("caller's harness commit changed since lease start")
    return why


# Why a lease ended, as published: a fixed category, never the free text (which may name
# paths, units or errors). The text stays in the private part.
END_CATEGORIES = ("command-ok", "command-failed", "max-duration", "idle", "owner-gone",
                  "restore-requested", "unit-ended", "prepare-failed", "stopped",
                  "boot-recovery", "other")


def end_category(reason: str | None) -> str | None:
    if reason is None:
        return None
    r = reason.lower()
    if r.startswith("prepare failed"):
        return "prepare-failed"
    if r == "command exited with 0":
        return "command-ok"
    if r.startswith(("command exited", "command could not start")):
        return "command-failed"
    rules = (("maximum duration", "max-duration"), ("--idle", "idle"),
             ("owner process gone", "owner-gone"), ("restore requested", "restore-requested"),
             ("lease unit", "unit-ended"), ("boot recovery", "boot-recovery"))
    for needle, cat in rules:
        if needle in r:
            return cat
    if r.startswith("stopped ("):
        return "stopped"
    return "other"


def public_view(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k != "private"}


def check_public(rec: dict) -> None:
    """Raise LeakError if the public part names the home directory or the user."""
    text = json.dumps(public_view(rec), sort_keys=True)
    home = os.path.expanduser("~")
    for needle in {home, os.path.basename(home)} - {"", "/"}:
        if needle in text:
            raise LeakError(f"public record contains {needle!r}")


def write(path: str, rec: dict) -> None:
    write_json_atomic(path, rec)
