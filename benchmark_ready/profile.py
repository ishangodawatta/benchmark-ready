"""Host profile: everything machine-specific (containers, units, sensors, thresholds).

The tools contain no names of a particular machine; a profile supplies them. Unknown keys
are an error, so a typo cannot silently disable a check.
"""
from __future__ import annotations

import copy
import os
import re
import tomllib

DEFAULTS: dict = {
    "paths": {
        "state_dir": "~/.local/state/benchmark-ready",
        "results_dir": "~/bench-results",
        # Shared with any other GPU benchmark tooling on the machine: held for a whole session.
        "gpu_lock": "~/.local/state/benchmark-ready/gpu-bench.lock",
        # Files whose presence means another tool has the machine in bench mode.
        "foreign_state": [],
    },
    "units": {
        # Prefix for transient systemd --user units (driver, dead-man timer, servers).
        "prefix": "bench",
        # Runtime-masked (blocks D-Bus activation; disappears at reboot), restarted after.
        "mask_runtime": [],
        # Must already be masked permanently; the gate flags them if not.
        "expect_masked": [],
    },
    "containers": {
        # Whether the machine runs Docker. false: no docker command is ever run (bench mode,
        # restore and boot recovery included), and every project list (these three and
        # live.projects) must be empty.
        "docker": True,
        "stop_projects": [],
        "ci_projects": [],
        "keep_projects": [],
        # What to do with a running container in none of the lists: "refuse" or "stop".
        "unknown": "refuse",
        "ci_listener": "Runner.Listener",
        "ci_worker": "Runner.Worker",
        "ci_wait_max_s": 1800,
        "ci_poll_s": 15,
        "stop_timeout_s": 30,
        "health_wait_s": 240,
    },
    "live": {
        # Never stopped; may exist, must be idle. User units, system units, compose projects.
        "user_units": [],
        "system_units": [],
        "projects": [],
        "idle_cpu_pct": 2.0,
        # Live Ollama: must have no model loaded; any activity during a run contaminates it.
        "ollama_url": "",
        "ollama_unit": "",
    },
    "display": {
        "backlight": "",
        "brightness": 0,
        "volume": 0.0,
    },
    "other_bench": {
        # Exact process names (comm) of benchmark programs not started by this session.
        "comm": [],
        # Only "refuse": bench mode is not entered whilst one runs (the driver retries for
        # gate.wait_max_s). Another session's processes are never killed.
        "action": "refuse",
    },
    "gate": {
        "sample_s": 10,
        "min_idle_pct": 90.0,
        "max_proc_cpu_pct": 5.0,
        "vram_tolerance_mib": 64,
        "require_ac": True,
        "power_profile": "performance",
        # Expected state of nvidia-powerd (NVIDIA Dynamic Boost, which moves power between
        # CPU and GPU and so changes the GPU's power limit): "active", "inactive" (not
        # running, installed or not) or "any" (not checked; the state is still recorded).
        "nvidia_powerd": "any",
        # Processes that must not exist during a measurement (downloads, package managers).
        "forbidden_comm": [],
        "timer_margin_s": 60,
        # Swap pages in plus out allowed during the gate's sample (0: none).
        "max_swap_pages": 0,
        "wait_max_s": 1800,
        "poll_s": 30,
    },
    "sensors": {
        "cpu_hwmon": "coretemp",
        "cpu_label": "Package id 0",
        "fan_hwmon": "",
        # "nvidia" (read through nvidia-smi) or "none": no GPU value is read, GPU fields
        # are null, the thermal rules use the CPU (and fans) only and the GPU checks are
        # skipped; gate.nvidia_powerd must then be "any".
        "gpu": "nvidia",
        # Seconds between fan reads whilst measuring (SMM reads stall the CPU); 0: never.
        "fan_sample_s": 10,
    },
    "thermal": {
        "interval_s": 5,
        # How the idle baseline is measured: "fixed" (baseline_min_s of samples, judged
        # flat over the last two thirds) or "settle" (wait until flat, then a short
        # reference; baseline_min_s is not used).
        "baseline_mode": "fixed",
        "baseline_min_s": 600,
        # "settle": flat means the CPU and GPU slopes over the last settle_window_s are
        # within baseline_slope_max, settle_consecutive checks in a row; give up after
        # settle_max_s; then take reference_s of samples as the baseline. A foreign
        # process (or kernel thread) above settle_proc_cpu_pct_max of one core between
        # two samples starts settling again (the gate's busy test, gate.max_proc_cpu_pct).
        "settle_window_s": 120,
        "settle_consecutive": 3,
        "settle_max_s": 1800,
        "reference_s": 60,
        "settle_proc_cpu_pct_max": 5.0,
        "baseline_slope_max": 0.3,
        # How far the last sixth of a baseline may sit from the rest of its last two thirds
        # (C; widened to three standard errors on a noisy sensor): catches a late rise.
        "baseline_step_max_c": 0.75,
        "baseline_max_age_s": 4 * 3600,
        # Measure a fresh baseline at the start of every round, not only when it ages.
        "rebaseline_each_round": False,
        # A new baseline warmer than the session's first by more than margin_c is not
        # adopted: wait warmer_retry_s and measure again, for up to warmer_max_s, then end
        # the session.
        "warmer_retry_s": 3600,
        "warmer_max_s": 4 * 3600,
        "margin_c": 3.0,
        "fan_margin_rpm": 300,
        "window_s": 60,
        "consecutive": 3,
        "gpu_slope_min": -0.2,
        "min_gap_s": 120,
        "timeout_s": 1800,
        "missing_max_s": 60,
    },
    "contamination": {
        # CPU seconds a live service may use during one measured iteration.
        "live_cpu_s_max": 1.0,
        "ollama_cpu_s_max": 0.5,
        # Over the measured window: foreign CPU-s per second of window, from cgroup v2
        # usage (system.slice + user.slice + init.scope, minus the session's own unit
        # cgroups and the live services; exited processes included, kernel threads not);
        # any one foreign process as % of one core (names the culprit); swap pages in
        # plus out; MiB read or written on physical disks beyond the session's own
        # processes' I/O. Rates use a window of at least 1 s.
        "foreign_cpu_rate_max": 0.05,
        "foreign_proc_cpu_pct_max": 5.0,
        "max_swap_pages": 0,
        "disk_mib_max": 64,
        "retry_cap": 2,
        # GPU throttle reasons that are this GPU's normal state under load (names from
        # probe.THROTTLE_BITS, such as "sw-thermal-slowdown"): their share of samples is
        # recorded, but they do not contaminate a window. Empty: every reason contaminates.
        "throttle_recorded": [],
    },
    "recover": {
        # Boot recovery: how long to wait for docker, then for a graphical session to put
        # brightness and volume back (they stay pending in the state directory after that).
        "docker_wait_s": 900,
        "display_wait_s": 1800,
        "poll_s": 15,
    },
    "root": {
        # Narrow root helper (installed by the owner). Empty: root toggles unavailable.
        "helper": "",
    },
    "lease": {
        # Names of further environment variables a lease's command and exec units get from
        # the caller of `bench with` or `prepare` (API keys, for example). Their values go
        # to a 0600 file in the lease folder, never into a unit's properties.
        "pass_env": [],
    },
}


POWERD_STATES = ("active", "inactive", "any")
GPU_KINDS = ("nvidia", "none")
BASELINE_MODES = ("fixed", "settle")


class ProfileError(ValueError):
    pass


def _merge(base: dict, over: dict, where: str) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in base:
            raise ProfileError(f"unknown profile key {where}{k}")
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise ProfileError(f"{where}{k} must be a table")
            out[k] = _merge(base[k], v, f"{where}{k}.")
        else:
            out[k] = v
    return out


def has_gpu(prof: dict) -> bool:
    """Whether the profile says the machine has a GPU to read (`sensors.gpu`)."""
    return prof["sensors"]["gpu"] != "none"


def has_docker(prof: dict) -> bool:
    """Whether the profile says the machine runs Docker (`containers.docker`)."""
    return bool(prof["containers"]["docker"])


def expand(p: str) -> str:
    return os.path.expandvars(os.path.expanduser(p)) if p else p


def load(path: str | None) -> dict:
    data: dict = {}
    if path:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    prof = _merge(DEFAULTS, data, "")
    for k in ("state_dir", "results_dir", "gpu_lock"):
        prof["paths"][k] = expand(prof["paths"][k])
    prof["paths"]["foreign_state"] = [expand(p) for p in prof["paths"]["foreign_state"]]
    prof["root"]["helper"] = expand(prof["root"]["helper"])
    if prof["containers"]["unknown"] not in ("refuse", "stop"):
        raise ProfileError("containers.unknown must be refuse or stop")
    if prof["gate"]["nvidia_powerd"] not in POWERD_STATES:
        raise ProfileError("gate.nvidia_powerd must be one of "
                           + ", ".join(f'"{s}"' for s in POWERD_STATES))
    from .probe import THROTTLE_BITS  # here, not at the top: probe imports profile
    rec = prof["contamination"]["throttle_recorded"]
    if not isinstance(rec, list) or not all(isinstance(n, str) for n in rec):
        raise ProfileError("contamination.throttle_recorded must be a list of reason names")
    bad = set(rec) - set(THROTTLE_BITS.values())
    if bad:
        raise ProfileError(f"contamination.throttle_recorded: unknown reasons {sorted(bad)}; "
                           f"known: {sorted(THROTTLE_BITS.values())}")
    if prof["sensors"]["gpu"] not in GPU_KINDS:
        raise ProfileError("sensors.gpu must be one of "
                           + ", ".join(f'"{s}"' for s in GPU_KINDS))
    if not has_gpu(prof) and prof["gate"]["nvidia_powerd"] != "any":
        raise ProfileError('gate.nvidia_powerd must be "any" when sensors.gpu is "none"')
    if not isinstance(prof["containers"]["docker"], bool):
        raise ProfileError("containers.docker must be true or false")
    if not has_docker(prof):
        listed = [k for k, v in (
            ("containers.stop_projects", prof["containers"]["stop_projects"]),
            ("containers.ci_projects", prof["containers"]["ci_projects"]),
            ("containers.keep_projects", prof["containers"]["keep_projects"]),
            ("live.projects", prof["live"]["projects"])) if v]
        if listed:
            raise ProfileError("containers.docker is false, so no compose project can be "
                               "listed: empty " + ", ".join(listed))
    if prof["other_bench"]["action"] != "refuse":
        raise ProfileError("other_bench.action must be refuse: another session's "
                           "processes are never killed")
    overlap = set(prof["containers"]["keep_projects"]) & (
        set(prof["containers"]["stop_projects"]) | set(prof["containers"]["ci_projects"]))
    overlap |= set(prof["live"]["projects"]) & (
        set(prof["containers"]["stop_projects"]) | set(prof["containers"]["ci_projects"]))
    if overlap:
        raise ProfileError(f"projects both kept and stopped: {sorted(overlap)}")
    live_units = set(prof["live"]["user_units"])
    if live_units & set(prof["units"]["mask_runtime"]):
        raise ProfileError("a live unit is in units.mask_runtime")
    bad = [n for n in prof["lease"]["pass_env"]
           if not isinstance(n, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n)]
    if bad:
        raise ProfileError(f"lease.pass_env: not variable names: {bad}")
    th = prof["thermal"]
    if th["baseline_mode"] not in BASELINE_MODES:
        raise ProfileError("thermal.baseline_mode must be one of "
                           + ", ".join(f'"{m}"' for m in BASELINE_MODES))
    if th["baseline_mode"] == "fixed" and th["baseline_min_s"] < 600:
        raise ProfileError("thermal.baseline_min_s must be at least 600")
    if th["baseline_mode"] == "settle":
        # Three samples at least for a slope and for the reference's level test.
        for k in ("settle_window_s", "reference_s"):
            if th[k] < 3 * th["interval_s"]:
                raise ProfileError(f"thermal.{k} must be at least three intervals "
                                   f"({3 * th['interval_s']} s)")
        if th["settle_consecutive"] < 1:
            raise ProfileError("thermal.settle_consecutive must be at least 1")
        if th["settle_max_s"] < th["settle_window_s"]:
            raise ProfileError("thermal.settle_max_s must be at least settle_window_s")
        if th["settle_proc_cpu_pct_max"] <= 0:
            raise ProfileError("thermal.settle_proc_cpu_pct_max must be above 0")
    return prof
