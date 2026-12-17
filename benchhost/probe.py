"""Every sensor and identity read. Each returns None (or an empty value) on failure, never
raises and never invents a zero. Snapshot, gate, sampler and thermal all use this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re

from .hostio import Host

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


def cuda_version(host: Host) -> str | None:
    r = host.run(["nvidia-smi"], timeout=15)
    m = re.search(r"CUDA Version:\s*([0-9.]+)", r.out) if r.ok else None
    return m.group(1) if m else None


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
# published) but not judged; the others are never judged.
THROTTLE_BITS = {0x8: "hw-slowdown", 0x20: "sw-thermal-slowdown",
                 0x40: "hw-thermal-slowdown", 0x80: "hw-power-brake-slowdown"}
SW_POWER_CAP = 0x4


def throttle_judged(bits: int | None) -> list[str]:
    return [] if bits is None else [n for b, n in THROTTLE_BITS.items() if bits & b]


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
    }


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
def ollama_loaded(host: Host, url: str) -> list[str] | None:
    """Names of models resident in Ollama; None if it cannot be asked."""
    if not url:
        return None
    try:
        d = host.http_json(url.rstrip("/") + "/api/ps", timeout=5)
    except Exception:  # noqa: BLE001 - any failure means unknown
        return None
    return [m.get("name") for m in d.get("models") or []]


def ollama_version(host: Host, url: str) -> str | None:
    if not url:
        return None
    try:
        return host.http_json(url.rstrip("/") + "/api/version", timeout=5).get("version")
    except Exception:  # noqa: BLE001
        return None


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


def software(host: Host, prof: dict, repo_dir: str | None = None) -> dict:
    osr = host.read("/etc/os-release") or ""
    pretty = re.search(r'^PRETTY_NAME="?([^"\n]+)"?$', osr, re.MULTILINE)
    out = {
        "kernel": first_line(host, "/proc/sys/kernel/osrelease"),
        "os": pretty.group(1) if pretty else None,
        "nvidia_driver": gpu(host, ["driver_version"]).get("driver_version"),
        "cuda_supported": cuda_version(host),
        "ollama_version": ollama_version(host, prof["live"]["ollama_url"]),
        "harness": git_revision(host, repo_dir) if repo_dir else None,
    }
    return out


def live_identity(host: Host, prof: dict) -> dict:
    """What code each live service ran: unit file, executable path (not its arguments or
    environment, which may hold secrets), git revision of its working directory and when
    it started; live containers by image id."""
    out: dict = {}
    for units, user in ((prof["live"]["user_units"], True),
                        (prof["live"]["system_units"], False)):
        for u in units:
            argv = ["systemctl"] + (["--user"] if user else []) + [
                "show", "-p", "FragmentPath", "-p", "ExecStart", "-p", "WorkingDirectory",
                "-p", "ActiveEnterTimestamp", u]
            r = host.run(argv, timeout=10)
            v = {}
            for line in r.out.splitlines() if r.ok else []:
                k, _, val = line.partition("=")
                v[k] = val
            m = re.search(r"path=([^ ;]+)", v.get("ExecStart", ""))
            wd = v.get("WorkingDirectory") or None
            out[u] = {"fragment": v.get("FragmentPath") or None,
                      "exec": m.group(1) if m else None,
                      "workdir": wd,
                      "git": git_revision(host, wd) if wd and wd.startswith("/") else None,
                      "active_since": v.get("ActiveEnterTimestamp") or None}
    for c in containers(host) or []:
        if c["project"] in prof["live"]["projects"]:
            r = host.run(["docker", "inspect", "-f", "{{.Image}} {{.Config.Image}}", c["id"]],
                         timeout=20)
            img = r.out.split() if r.ok else []
            out[f"container:{c['name']}"] = {"image_id": img[0] if img else None,
                                             "image": img[1] if len(img) > 1 else None}
    return out


def git_revision(host: Host, d: str) -> dict | None:
    r = host.run(["git", "-C", d, "rev-parse", "HEAD"], timeout=10)
    if not r.ok:
        return None
    dirty = host.run(["git", "-C", d, "status", "--porcelain", "--", "."], timeout=10)
    return {"commit": r.out.strip(), "dirty": bool(dirty.out.strip()) if dirty.ok else None}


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


# Model files ------------------------------------------------------------------------------
def file_sha256(path: str, chunk: int = 1 << 20) -> str | None:
    """sha256 of a file, read in chunks (never whole into memory); None if unreadable."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def cached_sha256(path: str, hashes: dict | None = None,
                  allow_hash: bool = True) -> tuple[str | None, str | None]:
    """(sha256, note) of a file through `hashes`, a record kept by the caller (a session
    persists it): resolved path -> size, mtime_ns, inode, ctime_ns and sha256. A file
    whose size, mtime, inode or ctime differs from its record is hashed again, or with
    `allow_hash` False (inside a measured slot) left unknown with a note saying why. The
    inode and ctime catch new bytes given the old mtime (`cp -p`, `rsync -a`,
    `touch -r`): a copy into place changes the inode, and setting the mtime changes the
    ctime (to the kernel's coarse clock, so a change within one tick of the hash, a few
    milliseconds, could still go unseen)."""
    real = os.path.realpath(path)
    try:
        st = os.stat(real)
    except OSError:
        return None, "unreadable"
    rec = (hashes or {}).get(real)
    key = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "ino": st.st_ino,
           "ctime_ns": st.st_ctime_ns}
    if rec and all(rec.get(k) == v for k, v in key.items()):
        return rec["sha256"], None
    if not allow_hash:
        return None, ("changed since it was hashed before the slots" if rec
                      else "not hashed before the slots")
    digest = file_sha256(real)
    if digest is None:
        return None, "unreadable"
    if hashes is not None:
        hashes[real] = {**key, "sha256": digest}
    return digest, None


def hf_identity(path: str, hashes: dict | None = None, allow_hash: bool = True) -> dict:
    """Identity of a model file. In a Hugging Face cache the snapshot directory is the repo
    commit and the snapshot entry links to `models--*/blobs/<sha256>`; that link is read
    one step only, because current caches make the blob itself a link into a shared store
    whose file name is not this file's hash. Anything else (not a link, a target outside
    the repo's blobs, a name that is not 64 hex digits) is hashed instead, through
    `hashes` (see cached_sha256; never inside a slot). `sha256_method` says which:
    "hf-cache-link", "hashed" or None (unknown, with a `note`)."""
    real = os.path.realpath(path)
    parts = path.split(os.sep)
    out = {"file": os.path.basename(path), "sha256": None, "sha256_method": None,
           "repo": None, "commit": None, "relative": None, "size": None}
    try:
        st = os.stat(real)
        out["size"] = st.st_size
    except OSError:
        return out
    repo_dir = None
    for i, p in enumerate(parts):
        if p.startswith("models--") and i + 2 < len(parts) and parts[i + 1] == "snapshots":
            out["repo"] = p[len("models--"):].replace("--", "/")
            out["commit"] = parts[i + 2]
            out["relative"] = "/".join(parts[i + 3:])
            repo_dir = os.sep.join(parts[:i + 1])
    if repo_dir is not None:
        try:
            target = os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(path)))
        except OSError:
            target = None
        if target is not None and \
                os.path.dirname(target) == os.path.normpath(os.path.join(repo_dir, "blobs")) \
                and re.fullmatch(r"[0-9a-f]{64}", os.path.basename(target)):
            out["sha256"], out["sha256_method"] = os.path.basename(target), "hf-cache-link"
            return out
    digest, note = cached_sha256(path, hashes, allow_hash)
    if digest is None:
        out["note"] = note
        return out
    out["sha256"], out["sha256_method"] = digest, "hashed"
    return out


def model_shards(path: str) -> list[str]:
    """All shards of a split GGUF (name-00001-of-0000N.gguf), else the file itself."""
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(3))
    return [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, n + 1)]


def page_cache_residency(host: Host, paths: list[str]) -> float | None:
    """Fraction of the files' bytes resident in the page cache (fincore)."""
    total = res = 0
    for p in paths:
        r = host.run(["fincore", "--bytes", "--noheadings", "--output", "RES,SIZE",
                      os.path.realpath(p)], timeout=60)
        v = r.out.split() if r.ok else []
        if len(v) < 2:
            return None
        res += int(v[0])
        total += int(v[1])
    return res / total if total else None


# Snapshot ---------------------------------------------------------------------------------
def snapshot(host: Host, prof: dict) -> dict:
    """The machine state at one moment. Missing values are null."""
    g = gpu(host)
    cs = containers(host)
    return {
        "at": host.now(),
        "boot_id": boot_id(host),
        "cpu_package_c": cpu_package_c(host, prof),
        "fans_rpm": fans_rpm(host, prof),
        "gpu": g,
        "gpu_apps": gpu_apps(host),
        "core_mhz": core_freqs_mhz(host),
        "loadavg": loadavg(host),
        **meminfo(host),
        "platform": platform(host),
        "brightness": brightness(host, prof),
        "volume": volume(host),
        "containers_running": None if cs is None else sorted(
            c["name"] for c in cs if c["running"]),
        "ollama_loaded": ollama_loaded(host, prof["live"]["ollama_url"]),
    }
