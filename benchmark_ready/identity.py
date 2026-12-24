"""Software and service identity: what code ran. Read-only; a value that cannot be read
is null, never a guess."""
from __future__ import annotations

import re

from . import probe
from .hostio import Host
from .profile import has_docker, has_gpu


def cuda_version(host: Host) -> str | None:
    r = host.run(["nvidia-smi"], timeout=15)
    m = re.search(r"CUDA Version:\s*([0-9.]+)", r.out) if r.ok else None
    return m.group(1) if m else None


def ollama_version(host: Host, url: str) -> str | None:
    if not url:
        return None
    try:
        return host.http_json(url.rstrip("/") + "/api/version", timeout=5).get("version")
    except Exception:  # noqa: BLE001
        return None


def software(host: Host, prof: dict, repo_dir: str | None = None) -> dict:
    osr = host.read("/etc/os-release") or ""
    pretty = re.search(r'^PRETTY_NAME="?([^"\n]+)"?$', osr, re.MULTILINE)
    gpu = has_gpu(prof)
    out = {
        "kernel": probe.first_line(host, "/proc/sys/kernel/osrelease"),
        "os": pretty.group(1) if pretty else None,
        "nvidia_driver": probe.gpu(host, ["driver_version"]).get("driver_version")
        if gpu else None,
        "cuda_supported": cuda_version(host) if gpu else None,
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
    for c in (probe.containers(host) or []) if has_docker(prof) else []:
        if c["project"] in prof["live"]["projects"]:
            r = host.run(["docker", "inspect", "-f", "{{.Image}} {{.Config.Image}}", c["id"]],
                         timeout=20)
            img = r.out.split() if r.ok else []
            out[f"container:{c['name']}"] = {"image_id": img[0] if img else None,
                                             "image": img[1] if len(img) > 1 else None}
    return out


def git_revision(host: Host, d: str, whole: bool = False) -> dict | None:
    """HEAD of the repository at `d` and whether it is dirty: below `d` only, or with
    `whole` anywhere in the repository (matching HEAD, which is the whole repository's)."""
    r = host.run(["git", "-C", d, "rev-parse", "HEAD"], timeout=10)
    if not r.ok:
        return None
    dirty = host.run(["git", "-C", d, "status", "--porcelain"]
                     + ([] if whole else ["--", "."]), timeout=10)
    return {"commit": r.out.strip(), "dirty": bool(dirty.out.strip()) if dirty.ok else None}


GPU_POWER_FIELDS = ["power.limit", "enforced.power.limit", "power.default_limit",
                    "power.min_limit", "power.max_limit"]


def gpu_power(host: Host, prof: dict | None = None) -> dict:
    """The GPU's power limits (W) and the state of nvidia-powerd, which moves power between
    CPU and GPU (Dynamic Boost): figures compare only between runs with the same limits.
    `enforced_power_limit` is the cap that applies; `power_limit` is N/A on some laptops.
    Queried on their own, so a field an old driver lacks nulls only these. All null,
    without asking anything, when the profile `prof` has no GPU."""
    if prof is not None and not has_gpu(prof):
        return {**{f.replace(".", "_"): None for f in GPU_POWER_FIELDS},
                "nvidia_powerd": None}
    out = probe.gpu(host, GPU_POWER_FIELDS)
    out["nvidia_powerd"] = probe.nvidia_powerd(host)
    return out
