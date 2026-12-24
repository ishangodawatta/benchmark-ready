"""Every read of the machine's state: sensors, GPU, CPU, memory, processes, cgroups,
containers, units, timers, power and display. Each returns None (or an empty value) on
failure, never raises and never invents a zero. Snapshot, gate, sampler and thermal all use
this module; what code ran is in `identity`, model and binary files in `modelfiles`.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re

from .hostio import Host
from .profile import has_docker, has_gpu

GPU_FIELDS = [
    "name", "driver_version", "temperature.gpu", "power.draw", "power.limit",
    "enforced.power.limit",
    "power.default_limit", "power.max_limit", "clocks.sm", "clocks.mem", "clocks.max.sm",
    "utilization.gpu", "memory.used", "memory.total", "memory.free", "pstate",
    "persistence_mode", "vbios_version", "clocks_event_reasons.active",
]
GPU_SAMPLE_FIELDS = [
    "temperature.gpu", "power.draw", "clocks.sm", "utilization.gpu", "memory.used",
    "clocks_event_reasons.active",
    # The cap that applied at each reading: nvidia-powerd moves it during a run.
    "enforced.power.limit",
]


def num(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(str(x).strip().split()[0])
    except (ValueError, IndexError):
        return None
    return None if math.isnan(v) else v  # NaN is missing


def _text(x: str | None) -> str | None:
    if x is None:
        return None
    x = x.strip()
    return None if x == "" or x.startswith("[") else x


# Machine identity -------------------------------------------------------------------------
def boot_id(host: Host) -> str | None:
    return _text(host.read("/proc/sys/kernel/random/boot_id"))


def proc_starttime(host: Host, pid: int) -> int | None:
    s = host.read(f"/proc/{pid}/stat")
    if not s:
        return None
    try:
        return int(s.rsplit(")", 1)[1].split()[19])
    except (IndexError, ValueError):
        return None


# Temperatures and fans --------------------------------------------------------------------
def _hwmon_dirs(host: Host, name: str) -> list[str]:
    return [os.path.dirname(n) for n in host.glob("/sys/class/hwmon/hwmon*/name")
            if (host.read(n) or "").strip() == name]


def cpu_package_c(host: Host, prof: dict) -> float | None:
    want = prof["sensors"]["cpu_label"]
    for d in _hwmon_dirs(host, prof["sensors"]["cpu_hwmon"]):
        for label in host.glob(f"{d}/temp*_label"):
            if (host.read(label) or "").strip() == want:
                v = num(host.read(label.replace("_label", "_input")))
                return None if v is None else v / 1000.0
    return None


def fans_rpm(host: Host, prof: dict) -> list[float] | None:
    name = prof["sensors"]["fan_hwmon"]
    if not name:
        return None
    vals = []
    for d in _hwmon_dirs(host, name):
        for f in host.glob(f"{d}/fan*_input"):
            v = num(host.read(f))
            if v is not None:
                vals.append(v)
    return vals or None


def fan_max(host: Host, prof: dict) -> float | None:
    f = fans_rpm(host, prof)
    return max(f) if f else None


# GPU --------------------------------------------------------------------------------------
def parse_gpu_csv(line: str, fields: list[str]) -> dict:
    parts = [p.strip() for p in line.split(",")]
    out = {}
    for i, f in enumerate(fields):
        raw = parts[i] if i < len(parts) else None
        key = f.replace(".", "_")
        if f in ("name", "driver_version", "pstate", "persistence_mode", "vbios_version",
                 "clocks_event_reasons.active"):
            out[key] = _text(raw)
        else:
            out[key] = num(raw) if raw is not None and not raw.startswith("[") else None
    return out


def gpu(host: Host, fields: list[str] = GPU_FIELDS) -> dict:
    r = host.run(["nvidia-smi", f"--query-gpu={','.join(fields)}",
                  "--format=csv,noheader,nounits"], timeout=15)
    line = r.out.strip().splitlines()[0] if r.ok and r.out.strip() else ""
    return parse_gpu_csv(line, fields)


def gpu_apps(host: Host) -> list[dict] | None:
    r = host.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                  "--format=csv,noheader,nounits"], timeout=15)
    if not r.ok:
        return None
    apps = []
    for line in r.out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[0].isdigit():
            apps.append({"pid": int(p[0]), "name": os.path.basename(p[1]), "used_mib": num(p[2])})
    return apps


# CPU, processes, memory -------------------------------------------------------------------
def cpu_times(host: Host) -> tuple[int, int] | None:
    """(total, idle) jiffies from /proc/stat."""
    s = host.read("/proc/stat")
    if not s or not s.startswith("cpu "):
        return None
    v = [int(x) for x in s.splitlines()[0].split()[1:]]
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    return sum(v[:8]), idle


TOP_CGROUPS = ("/system.slice", "/user.slice", "/init.scope")


def cgroup_total_s(host: Host) -> float | None:
    """CPU seconds used by every process the service manager knows (system, user and init
    cgroups; kernel threads stay in the root and are not counted). A cgroup's usage holds
    its exited processes' time too."""
    vals = [cgroup_usage_s(host, cg) for cg in TOP_CGROUPS]
    return None if any(v is None for v in vals) else sum(vals)


def proc_io(host: Host, pid: int) -> tuple[int, int] | None:
    """(read_bytes, write_bytes) a process caused at the storage layer, page-ins included."""
    v = {}
    for line in (host.read(f"/proc/{pid}/io") or "").splitlines():
        k, _, n = line.partition(":")
        if k in ("read_bytes", "write_bytes"):
            v[k] = int(n)
    return (v["read_bytes"], v["write_bytes"]) if len(v) == 2 else None


def proc_table(host: Host) -> dict[int, dict]:
    """pid -> {comm, ticks, cgroup, ppid}, read from /proc (locale independent)."""
    out = {}
    for d in host.glob("/proc/[0-9]*/stat"):
        pid = int(d.split("/")[2])
        s = host.read(d)
        if not s:
            continue
        try:
            head, tail = s.rsplit(")", 1)
            comm = head.split("(", 1)[1]
            f = tail.split()
            # utime + stime only: totals come from cgroup usage, which also holds the time
            # of processes that have exited; ticks name the culprits.
            ticks = int(f[11]) + int(f[12])
            ppid = int(f[1])
        except (IndexError, ValueError):
            continue
        cg = (host.read(f"/proc/{pid}/cgroup") or "").strip().split("::")[-1]
        out[pid] = {"comm": comm, "ticks": ticks, "cgroup": cg, "ppid": ppid}
    return out


def meminfo(host: Host) -> dict:
    out = {}
    for line in (host.read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        n = num(v)
        if n is not None:
            out[k] = n / 1024.0  # MiB
    return {"mem_available_mib": out.get("MemAvailable"),
            "swap_total_mib": out.get("SwapTotal"),
            "swap_used_mib": (out["SwapTotal"] - out["SwapFree"])
            if "SwapTotal" in out and "SwapFree" in out else None}


def swap_pages(host: Host) -> int | None:
    v = {}
    for line in (host.read("/proc/vmstat") or "").splitlines():
        k, _, n = line.partition(" ")
        if k in ("pswpin", "pswpout"):
            v[k] = int(n)
    return v["pswpin"] + v["pswpout"] if len(v) == 2 else None


def disk_bytes(host: Host) -> int | None:
    """Bytes read plus written on whole physical disks since boot (/sys/block/*/stat).
    Device-mapper, md, loop, RAM and zram devices are skipped: they would count the same
    I/O twice or are not disks."""
    total, seen = 0, False
    for st in host.glob("/sys/block/*/stat"):
        dev = st.split("/")[-2]
        if dev.startswith(("loop", "ram", "zram", "dm-", "md", "sr")):
            continue
        v = (host.read(st) or "").split()
        if len(v) < 7:
            continue
        total += (int(v[2]) + int(v[6])) * 512
        seen = True
    return total if seen else None


# NVML clock-event reasons (nvml.h nvmlClocksEventReason*; nvidia-smi -q -d PERFORMANCE
# "Clocks Event Reasons"): 0x1 idle, 0x2 applications clocks setting, 0x4 SW power cap,
# 0x8 HW slowdown, 0x10 sync boost, 0x20 SW thermal slowdown, 0x40 HW thermal slowdown,
# 0x80 HW power brake slowdown, 0x100 display clock setting. Heat or a hardware power limit
# holding the GPU back contaminates a measurement. The SW power cap is the normal steady
# state of a laptop GPU at full load, so it is recorded (and its share of samples
# published) but not judged; the others are never judged. A host profile may list reasons
# in `contamination.throttle_recorded` that are this GPU's normal state under load (a
# laptop GPU held at its software thermal target, say): those are recorded, not judged.
# Every reason's share of samples is recorded either way.
THROTTLE_BITS = {0x8: "hw-slowdown", 0x20: "sw-thermal-slowdown",
                 0x40: "hw-thermal-slowdown", 0x80: "hw-power-brake-slowdown"}
SW_POWER_CAP = 0x4


def throttle_judged(bits: int | None, recorded=()) -> list[str]:
    """The throttle reasons in `bits` that contaminate, leaving out those `recorded`."""
    return [] if bits is None else [n for b, n in THROTTLE_BITS.items()
                                    if bits & b and n not in recorded]


def has_sw_power_cap(bits: int | None) -> bool:
    return bits is not None and bool(bits & SW_POWER_CAP)


def clock_event_bits(raw: str | None) -> int | None:
    try:
        return int(raw, 16) if raw else None
    except ValueError:
        return None


def loadavg(host: Host) -> list[float] | None:
    s = host.read("/proc/loadavg")
    return [float(x) for x in s.split()[:3]] if s else None


def core_freqs_mhz(host: Host) -> dict | None:
    vals = [num(host.read(f)) for f in
            host.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")]
    vals = [v / 1000.0 for v in vals if v is not None]
    if not vals:
        return None
    return {"min": min(vals), "mean": round(sum(vals) / len(vals), 1), "max": max(vals)}


# cgroups ----------------------------------------------------------------------------------
def unit_cgroup(host: Host, unit: str, user: bool) -> str | None:
    argv = ["systemctl"] + (["--user"] if user else []) + ["show", "-p", "ControlGroup",
                                                           "--value", unit]
    r = host.run(argv, timeout=10)
    cg = r.out.strip() if r.ok else ""
    return cg or None


def cgroup_usage_s(host: Host, cgroup: str | None) -> float | None:
    if not cgroup:
        return None
    for line in (host.read(f"/sys/fs/cgroup{cgroup}/cpu.stat") or "").splitlines():
        if line.startswith("usage_usec "):
            return int(line.split()[1]) / 1e6
    return None


# Containers -------------------------------------------------------------------------------
# A container with this label, naming the session of the lease that holds bench mode, is
# that lease's own (`docker run --label benchmark-ready.session=$BENCH_SESSION ...`).
SESSION_LABEL = "benchmark-ready.session"


def containers(host: Host, all_: bool = False) -> list[dict] | None:
    r = host.run(["docker", "ps", "-q", "--no-trunc"] + (["-a"] if all_ else []), timeout=30)
    if not r.ok:
        return None
    ids = r.out.split()
    if not ids:
        return []
    r = host.run(["docker", "inspect"] + ids, timeout=60)
    if not r.ok:
        # A container vanished between ps and inspect: retry one by one.
        data = []
        for i in ids:
            ri = host.run(["docker", "inspect", i], timeout=30)
            if ri.ok:
                data += json.loads(ri.out)
    else:
        data = json.loads(r.out)
    return [container_record(d) for d in data]


def container_record(d: dict) -> dict:
    labels = (d.get("Config") or {}).get("Labels") or {}
    state = d.get("State") or {}
    deps = labels.get("com.docker.compose.depends_on") or ""
    return {
        "id": d.get("Id"),
        "name": (d.get("Name") or "").lstrip("/"),
        "project": labels.get("com.docker.compose.project"),
        "service": labels.get("com.docker.compose.service"),
        "depends_on": [x.split(":")[0] for x in deps.split(",") if x],
        "running": bool(state.get("Running")),
        "health": (state.get("Health") or {}).get("Status"),
        "restart": ((d.get("HostConfig") or {}).get("RestartPolicy") or {}).get("Name"),
        "bench_session": labels.get(SESSION_LABEL),
    }


def rfc3339_epoch(text: str | None) -> float | None:
    """Epoch seconds of an RFC 3339 time as Docker prints it (nanoseconds, `Z` or an
    offset); None if it is not one."""
    m = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-]\d\d:\d\d)",
                     (text or "").strip())
    if not m:
        return None
    zone = "+00:00" if m.group(3) == "Z" else m.group(3)
    try:
        base = datetime.datetime.fromisoformat(m.group(1) + zone).timestamp()
    except ValueError:
        return None
    return base + (float("0" + m.group(2)) if m.group(2) else 0.0)


def container_started_at(host: Host, cid: str) -> float | None:
    """When a container last started (epoch seconds), from `docker inspect`; None if
    unknown."""
    r = host.run(["docker", "inspect", cid], timeout=30)
    if not r.ok:
        return None
    try:
        d = json.loads(r.out)[0]
    except (ValueError, IndexError):
        return None
    return rfc3339_epoch((d.get("State") or {}).get("StartedAt"))


def container_pids(host: Host, cid: str) -> list[tuple[int, str]] | None:
    """Host pids and command lines of a container's processes; None if unknown."""
    r = host.run(["docker", "top", cid, "-o", "pid,args"], timeout=30)
    if not r.ok:
        return None
    out = []
    for line in r.out.splitlines()[1:]:
        p = line.strip().split(None, 1)
        if p and p[0].isdigit():
            out.append((int(p[0]), p[1] if len(p) > 1 else ""))
    return out


def children(host: Host, pid: int) -> list[int]:
    kids = []
    for t in host.glob(f"/proc/{pid}/task/*/children"):
        kids += [int(x) for x in (host.read(t) or "").split()]
    return kids


# Units and timers -------------------------------------------------------------------------
def unit_state(host: Host, unit: str, user: bool = True) -> dict:
    argv = ["systemctl"] + (["--user"] if user else []) + [
        "show", "-p", "ActiveState", "-p", "UnitFileState", "-p", "LoadState", unit]
    r = host.run(argv, timeout=10)
    out = {"ActiveState": None, "UnitFileState": None, "LoadState": None}
    for line in r.out.splitlines() if r.ok else []:
        k, _, v = line.partition("=")
        if k in out:
            out[k] = v or None
    return out


def timers(host: Host) -> list[dict] | None:
    """Every system and user timer with its next elapse (epoch seconds)."""
    out = []
    for user in (False, True):
        argv = ["systemctl"] + (["--user"] if user else []) + [
            "list-timers", "--all", "--output=json"]
        r = host.run(argv, timeout=15)
        if not r.ok:
            return None
        try:
            for t in json.loads(r.out or "[]"):
                nxt = t.get("next")
                out.append({"unit": t.get("unit"), "user": user,
                            "next": nxt / 1e6 if nxt else None,
                            "last": t["last"] / 1e6 if t.get("last") else None})
        except ValueError:
            return None
    return out


# Ollama -----------------------------------------------------------------------------------
def ollama_model(name: str) -> str:
    """A model name as Ollama reports it: the tag defaults to `latest` (`m1` is
    `m1:latest`; a registry port is not a tag)."""
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def ollama_unload(host: Host, url: str, name: str) -> None:
    """Ask Ollama to unload one model now (`keep_alive: 0`); raises on failure."""
    host.http_json(url.rstrip("/") + "/api/generate", timeout=60,
                   body={"model": name, "keep_alive": 0})


def ollama_loaded(host: Host, url: str) -> list[str] | None:
    """Names of models resident in Ollama; None if it cannot be asked."""
    if not url:
        return None
    try:
        d = host.http_json(url.rstrip("/") + "/api/ps", timeout=5)
    except Exception:  # noqa: BLE001 - any failure means unknown
        return None
    return [m.get("name") for m in d.get("models") or []]


# Power and platform -----------------------------------------------------------------------
def first_line(host: Host, path: str) -> str | None:
    s = host.read(path)
    return s.splitlines()[0].strip() or None if s and s.strip() else None


def ac_online(host: Host) -> bool | None:
    for p in host.glob("/sys/class/power_supply/*/type"):
        if (host.read(p) or "").strip() == "Mains":
            v = first_line(host, p.replace("/type", "/online"))
            return None if v is None else v == "1"
    return None


def power_profile(host: Host) -> str | None:
    r = host.run(["powerprofilesctl", "get"], timeout=10)
    return r.out.strip() or None if r.ok else None


def _unit_active(host: Host, unit: str) -> str | None:
    r = host.run(["systemctl", "show", "-p", "ActiveState", "--value", unit], timeout=10)
    return r.out.strip() or None if r.ok else None


NVIDIA_POWERD = "nvidia-powerd.service"


def nvidia_powerd(host: Host) -> dict:
    """State of NVIDIA's Dynamic Boost daemon (a system unit): `active_state` (active,
    inactive, failed...) and `load_state` (loaded, or not-found when it is not installed);
    both null when systemd cannot be asked."""
    s = unit_state(host, NVIDIA_POWERD, user=False)
    return {"active_state": s["ActiveState"], "load_state": s["LoadState"]}


def platform(host: Host) -> dict:
    cpuinfo = host.read("/proc/cpuinfo") or ""
    model = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
    micro = re.search(r"^microcode\s*:\s*(\S+)$", cpuinfo, re.MULTILINE)
    bat = [first_line(host, p) for p in
           host.glob("/sys/class/power_supply/BAT*/charge_control_end_threshold")]
    return {
        "cpu_model": model.group(1).strip() if model else None,
        "microcode": micro.group(1) if micro else None,
        "bios_version": first_line(host, "/sys/class/dmi/id/bios_version"),
        "product": first_line(host, "/sys/class/dmi/id/product_name"),
        "platform_profile": first_line(host, "/sys/firmware/acpi/platform_profile"),
        "epp": first_line(host, "/sys/devices/system/cpu/cpu0/cpufreq/"
                                "energy_performance_preference"),
        "governor": first_line(host, "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "no_turbo": first_line(host, "/sys/devices/system/cpu/intel_pstate/no_turbo"),
        "power_profile": power_profile(host),
        "ac_online": ac_online(host),
        "battery_charge_limit": bat[0] if bat else None,
        "thp": first_line(host, "/sys/kernel/mm/transparent_hugepage/enabled"),
        "nvidia_powerd": _unit_active(host, "nvidia-powerd.service"),
        "swappiness": first_line(host, "/proc/sys/vm/swappiness"),
    }


# Display and sound ------------------------------------------------------------------------
def graphical_session(host: Host) -> str | None:
    r = host.run(["loginctl", "list-sessions", "--no-legend", "--json=short"], timeout=10)
    if not r.ok:
        return None
    try:
        sessions = json.loads(r.out or "[]")
    except ValueError:
        return None
    uid = host.uid()
    for s in sessions:
        if s.get("uid") != uid:
            continue
        sid = str(s.get("session"))
        t = host.run(["loginctl", "show-session", sid, "-p", "Type", "-p", "Active",
                      "--value"], timeout=10)
        vals = t.out.split() if t.ok else []
        if len(vals) >= 2 and vals[0] in ("wayland", "x11") and vals[1] == "yes":
            return sid
    return None


def brightness(host: Host, prof: dict) -> int | None:
    dev = prof["display"]["backlight"]
    v = num(host.read(f"/sys/class/backlight/{dev}/brightness")) if dev else None
    return None if v is None else int(v)


def volume(host: Host) -> dict | None:
    r = host.run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], timeout=10)
    if not r.ok:
        return None
    m = re.search(r"Volume:\s*([0-9.]+)", r.out)
    if not m:
        return None
    return {"volume": float(m.group(1)), "muted": "MUTED" in r.out}


# Snapshot ---------------------------------------------------------------------------------
def snapshot(host: Host, prof: dict) -> dict:
    """The machine state at one moment. Missing values are null; so is everything about a
    GPU or Docker that the profile says the machine does not have."""
    gpu_ = has_gpu(prof)
    g = gpu(host) if gpu_ else None
    cs = containers(host) if has_docker(prof) else None
    return {
        "at": host.now(),
        "boot_id": boot_id(host),
        "cpu_package_c": cpu_package_c(host, prof),
        "fans_rpm": fans_rpm(host, prof),
        "gpu": g,
        "gpu_apps": gpu_apps(host) if gpu_ else None,
        "core_mhz": core_freqs_mhz(host),
        "loadavg": loadavg(host),
        **meminfo(host),
        "platform": platform(host),
        "brightness": brightness(host, prof),
        "volume": volume(host),
        "containers_running": None if cs is None else sorted(
            c["name"] for c in cs if c["running"]),
        "ollama_loaded": ollama_loaded(host, prof["live"]["ollama_url"]),
        "nvidia_powerd": nvidia_powerd(host),
    }
