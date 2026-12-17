"""aggregate: per-launch summaries, then mean, SD, min-max and every value across launches.

The unit of replication is one iteration (one fresh launch). Each metric is first reduced
to its median within the launch, then summarised across launches. Only clean iterations
enter a figure; every exclusion is counted by reason.

Two outputs, both written to a new directory (nothing is overwritten):
- private: everything, for the owner;
- public: built from an allow-list of fields, with counts instead of names and no paths,
  then scanned for the home directory and user name as a last check.
"""
from __future__ import annotations

import getpass
import json
import os
import statistics
import time

from .driver import swap_left_off
from .journal import CLEAN
from .store import ensure_private_dir, read_json, read_jsonl

LAUNCH_FIGURES = ("reload_first_token_s", "health_s", "page_cache_residency")


def summarise(values: list[float]) -> dict:
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": statistics.fmean(v),
            "sd": statistics.stdev(v) if len(v) > 1 else None,
            "min": min(v), "max": max(v), "values": v}


def per_launch(result: dict) -> dict[str, float]:
    out = {}
    for k, vals in (result.get("metrics") or {}).items():
        v = [x for x in vals if x is not None]
        if v:
            out[k] = statistics.median(v)
    for k in LAUNCH_FIGURES:
        x = (result.get("launch") or {}).get(k)
        if x is not None:
            out[k] = x
    # Context for the figures: prompt tokens per request, and the foreign CPU (CPU-s per
    # second of the measured window) the launch was judged clean at.
    pn = (result.get("launch") or {}).get("prompt_n")
    if isinstance(pn, (int, float)):
        out["prompt_n"] = pn
    fc, secs = (result.get("window") or {}).get("foreign_cpu_s"), result.get("measure_s")
    if isinstance(fc, (int, float)) and isinstance(secs, (int, float)):
        out["foreign_cpu_rate"] = round(fc / max(secs, 1.0), 4)
    # Share of GPU samples held at the software power cap (recorded, not judged).
    win = result.get("window") or {}
    if win.get("sw_power_cap_fraction") is not None:
        out["sw_power_cap_fraction"] = win["sw_power_cap_fraction"]
    if win.get("own_read_bytes") is not None:  # the session's own page-in whilst measuring
        out["own_read_mib"] = round(win["own_read_bytes"] / 2 ** 20, 1)
    # Energy over the measured window and per request, with the tokens a request covers.
    # The window is dominated by prompt processing, so it is never divided by generated
    # tokens alone. Only the sampled GPU power can be split by phase (RAPL gives one CPU
    # total per window), so only it gets per prompt token and per generated token figures.
    en = result.get("energy") or {}
    reqs = result.get("requests") or []
    if reqs:
        for key, label in (("prompt_n", "prompt"), ("predicted_n", "generated")):
            n = [r.get(key) for r in reqs]
            if all(isinstance(x, (int, float)) for x in n):
                out[f"{label}_tokens_per_request"] = statistics.fmean(n)
    for key, label in (("cpu_package_j", "cpu"), ("gpu_j", "gpu"),
                       ("gpu_j_sampled", "gpu_sampled")):
        j = en.get(key)
        if j is None:
            continue
        out[key] = j
        if reqs:
            out[f"{label}_j_per_request"] = j / len(reqs)
    ph = en.get("gpu_sampled_phase_j") or {}
    for key, nkey, label in (("prompt_j", "prompt_n", "prompt"),
                             ("generated_j", "predicted_n", "generated")):
        tokens = sum(r.get(nkey) or 0 for r in reqs)
        if ph.get(key) is not None and tokens:
            out[f"gpu_sampled_j_per_{label}_token"] = ph[key] / tokens
    for key in ("cpu_package_w", "gpu_w"):
        if en.get(key) is not None:
            out[key] = en[key]
    return out


def collect(sdir: str) -> dict:
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    session = next((r for r in recs if r["kind"] == "session"), None)
    manifests = [r for r in recs if r["kind"] == "manifest"]
    ends = [r for r in recs if r["kind"] == "end"]
    starts = {r["slot"]: r for r in recs if r["kind"] == "start"}
    configs: dict[str, dict] = {}
    slot_cfg = {s["slot"]: s["config"] for s in (session or {}).get("order", [])}
    for r in recs:
        if r["kind"] == "requeue":
            slot_cfg[r["new"]["slot"]] = r["new"]["config"]
    for e in ends:
        cid = slot_cfg.get(e["slot"]) or starts.get(e["slot"], {}).get("config")
        c = configs.setdefault(cid, {"launches": [], "excluded": {}, "identity": None,
                                     "workload": None, "toggles": None, "params": None})
        if e["status"] != CLEAN:
            c["excluded"][e["status"]] = c["excluded"].get(e["status"], 0) + 1
            continue
        res = read_json(os.path.join(sdir, "iterations", e.get("dir", ""), "result.json"))
        if not res or res.get("status") != CLEAN:
            c["excluded"]["missing-result"] = c["excluded"].get("missing-result", 0) + 1
            continue
        c["launches"].append({"slot": e["slot"], "round": res["slot"]["round"],
                              "values": per_launch(res)})
        c["identity"] = c["identity"] or res.get("identity")
        c.setdefault("identity_fingerprints", set()).add(_fingerprint(res.get("identity")))
        c["workload"], c["toggles"], c["params"] = res["workload"], res["toggles"], \
            res.get("params")
    for c in configs.values():
        c["identity_changed"] = len(c.pop("identity_fingerprints", set())) > 1
        keys = sorted({k for launch in c["launches"] for k in launch["values"]})
        c["figures"] = {k: summarise([launch["values"].get(k) for launch in c["launches"]])
                        for k in keys}
    planned: dict[str, int] = {}
    for o in (session or {}).get("order", []):
        planned[o["config"]] = planned.get(o["config"], 0) + 1
    for cid, n in planned.items():
        configs.setdefault(cid, {"launches": [], "excluded": {}, "identity": None,
                                 "workload": None, "toggles": None, "params": None,
                                 "figures": {}})["planned"] = n
    return {"session": os.path.basename(sdir.rstrip("/")),
            "seed": (session or {}).get("seed"), "design": (session or {}).get("design"),
            # Every adopted baseline with its provenance (who measured it, when).
            "baselines": [{k: r.get(k) for k in ("session", "at", "cpu", "gpu", "fan", "why")}
                          for r in recs if r["kind"] == "baseline" and r.get("cpu") is not None],
            "order": [(s["round"], s["config"]) for s in (session or {}).get("order", [])],
            "manifest": manifests[-1] if manifests else None,
            "manifests": len(manifests),
            "complete": any(r["kind"] == "session-end" for r in recs),
            "swap": swap_counts(recs, manifests),
            "configs": configs}


def swap_counts(recs: list[dict], manifests: list[dict]) -> dict:
    """Swap checks and resets of the session: the reset at each start (in its manifest),
    between rounds and before slots. A failed reset was not ok or left swap off (records
    from before swap totals were kept count only by `ok`)."""
    resets = [m["swap_reset"] for m in manifests if m.get("swap_reset")] + \
        [r for r in recs if r["kind"] == "swap-reset"]
    return {"checks": sum(r["kind"] == "swap-check" for r in recs), "resets": len(resets),
            "failed_resets": sum(not r.get("ok") or ("after_swap_total_mib" in r
                                                         and swap_left_off(r))
                                 for r in resets)}


def _fingerprint(ident: dict | None) -> str:
    """What must stay the same across a configuration's launches: binary, libraries, model
    and flags."""
    ident = ident or {}
    return json.dumps([ident.get("binary_sha256"), ident.get("cuda_libs"),
                       [m.get("sha256") for m in ident.get("model") or []],
                       ident.get("flags"), ident.get("log_verbosity"),
                       (ident.get("identity") or None)], sort_keys=True)


# Public allow-list ---------------------------------------------------------------------------
PUB_SOFTWARE = ("kernel", "os", "nvidia_driver", "cuda_supported", "ollama_version")
PUB_PLATFORM = ("cpu_model", "microcode", "bios_version", "platform_profile", "epp",
                "governor", "no_turbo", "power_profile", "ac_online", "battery_charge_limit",
                "thp", "swappiness", "nvidia_powerd")
# power.limit is N/A on some laptops; enforced.power.limit is the cap that applied.
PUB_GPU = ("name", "driver_version", "power_limit", "enforced_power_limit",
           "power_default_limit", "power_max_limit", "persistence_mode", "vbios_version")
PUB_MODEL = ("repo", "commit", "relative", "sha256", "sha256_method", "size")
# Build options that tell two builds apart; values holding a path are never published.
PUB_BUILD = ("CMAKE_CUDA_COMPILER_VERSION", "CMAKE_CUDA_ARCHITECTURES")
SHA256_METHODS = ("hf-cache-link", "hashed")


def _public_build(opts: dict | None) -> dict | None:
    if opts is None:
        return None
    return {k: v for k, v in opts.items()
            if (k in PUB_BUILD or k.startswith("GGML_")) and "/" not in str(v)}


def _public_identity(ident: dict | None) -> dict | None:
    if not ident:
        return None
    out = {"workload": ident.get("workload")}
    if "model" in ident:
        out["model"] = [{k: m.get(k) for k in PUB_MODEL} for m in ident["model"]]
        out["flags"] = ident.get("flags")
        out["log_verbosity"] = ident.get("log_verbosity")
        out["sampling"] = ident.get("sampling")
        # Basenames of the resolved files (their names carry the full versions), never paths.
        out["cuda_libs"] = {k: os.path.basename(str(v))
                            for k, v in (ident.get("cuda_libs") or {}).items()}
        out["cuda_build"] = ident.get("cuda_build")
        out["binary_sha256"] = ident.get("binary_sha256")
        out["build_options"] = _public_build(ident.get("build_options"))
        sv = ident.get("server_version") or ""
        out["server_version"] = " ".join(line for line in sv.splitlines()
                                         if line.startswith("version"))
    if "command" in ident:
        out["command"] = ident["command"]
        out["identity"] = ident.get("identity")
    return out


def public(agg: dict, purpose: str | None) -> dict:
    m = agg["manifest"] or {}
    sw = m.get("software") or {}
    harness = sw.get("harness") or {}
    why = publish_blockers(agg, purpose, harness)
    return {
        "session": agg["session"], "purpose": purpose, "complete": agg["complete"],
        "swap": agg.get("swap"),
        # Repeated figures (mean and spread) or a labelled one-off such as a cold start,
        # every planned repeat clean, from a committed harness.
        "publishable": not why, "not_publishable_because": why,
        "seed": agg["seed"], "design": agg["design"], "order": agg["order"],
        "plan_sha256": m.get("plan_sha256"),
        "baselines": [{"at": b["at"], "cpu": b["cpu"], "gpu": b["gpu"],
                       "own_session": b["session"] == agg["session"]}
                      for b in agg.get("baselines", [])],
        "harness_commit": harness.get("commit"), "harness_dirty": harness.get("dirty"),
        "software": {k: sw.get(k) for k in PUB_SOFTWARE},
        "platform": {k: (m.get("platform") or {}).get(k) for k in PUB_PLATFORM},
        "gpu": {k: (m.get("gpu") or {}).get(k) for k in PUB_GPU},
        "quiet": {"background_containers_stopped": (m.get("quiet") or {}).get(
                      "containers_stopped"),
                  "background_units_masked": (m.get("quiet") or {}).get("units_masked"),
                  "background_units_stopped_only": (m.get("quiet") or {}).get(
                      "units_stopped_only"),
                  "live_services_running": len(m.get("live_services") or [])},
        "configs": {cid: {"workload": c["workload"], "toggles": c["toggles"],
                          "params": {k: v for k, v in (c["params"] or {}).items()
                                     if isinstance(v, (int, float, bool))},
                          "identity": _public_identity(c["identity"]),
                          "figures": c["figures"], "excluded": c["excluded"]}
                    for cid, c in agg["configs"].items()},
    }


def publish_blockers(agg: dict, purpose: str | None, harness: dict) -> list[str]:
    why = []
    if purpose not in ("measure", "one-off"):
        why.append(f"purpose is {purpose}")
    if not agg["complete"]:
        why.append("session not complete")
    if harness.get("dirty") is not False:
        why.append("harness had uncommitted changes" if harness.get("dirty")
                   else "harness revision unknown")
    bases = agg.get("baselines", [])
    if not bases:
        why.append("no baseline recorded")
    elif any(b["session"] != agg["session"] for b in bases):
        why.append("a baseline was not measured by this session")
    for cid, c in agg["configs"].items():
        n, want = len(c["launches"]), c.get("planned")
        if want is None or n != want:
            why.append(f"{cid}: {n} clean of {want} planned")
        if c.get("workload") == "llama-server" and c["launches"]:
            why += [f"{cid}: {w}" for w in identity_blockers(c["identity"])]
            if c.get("identity_changed"):
                why.append(f"{cid}: identity changed between launches")
    return why


def identity_blockers(ident: dict | None) -> list[str]:
    """Why a llama-server identity cannot back a published figure: every model file's
    sha256 with a known method (read from the cache link, which is not checked against the
    bytes, or hashed), the server binary's sha256, and for a CUDA build
    every CUDA library resolved."""
    if not ident:
        return ["no identity recorded"]
    why = []
    models = ident.get("model") or []
    if not models:
        why.append("no model identity")
    for m in models:
        if not m.get("sha256") or m.get("sha256_method") not in SHA256_METHODS:
            why.append(f"model {m.get('file')} sha256 missing or of unknown method")
    if not ident.get("binary_sha256"):
        why.append("server binary sha256 missing")
    if ident.get("cuda_build") is None:
        why.append("CUDA build unknown")
    elif ident["cuda_build"] and not ident.get("cuda_libs"):
        why.append("CUDA libraries not resolved")
    return why


class LeakError(ValueError):
    pass


def leak_check(text: str, extra: list[str] | None = None) -> None:
    home = os.path.expanduser("~")
    for needle in [home, f"/{getpass.getuser()}/", *(extra or [])]:
        if needle and needle in text:
            raise LeakError(f"public output contains {needle!r}")


def markdown(agg_or_pub: dict) -> str:
    lines = [f"# Bench session {agg_or_pub['session']}", "",
             (f"Seed {agg_or_pub['seed']}, design {agg_or_pub['design']}, "
              f"complete: {agg_or_pub['complete']}."), ""]
    sw = agg_or_pub.get("swap")
    if sw:
        lines += [(f"Swap: {sw['checks']} checks, {sw['resets']} resets, "
                   f"{sw['failed_resets']} failed."), ""]
    for cid, c in agg_or_pub["configs"].items():
        ident = c.get("identity") or {}
        lines.append(f"## {cid} ({c['workload']})")
        for m in ident.get("model") or []:
            lines.append(f"- model: {m.get('repo')} @ {m.get('commit')} "
                         f"{m.get('relative')} sha256 {m.get('sha256')} "
                         f"({m.get('sha256_method')})")
        if ident.get("binary_sha256") or ident.get("cuda_libs"):
            libs = ", ".join(f"{v}" for v in (ident.get("cuda_libs") or {}).values())
            lines.append(f"- server: binary sha256 {ident.get('binary_sha256')}; "
                         f"CUDA libraries: {libs or 'none'}")
        if ident.get("flags"):
            lines.append(f"- flags: {' '.join(ident['flags'])}")
        if c.get("toggles"):
            lines.append(f"- toggles: {c['toggles']}")
        excl = ", ".join(f"{k} {v}" for k, v in c["excluded"].items()) or "none"
        lines.append(f"- excluded iterations: {excl}")
        lines.append("")
        lines.append("| figure | n | mean | sd | min | max | values |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for k, f in c["figures"].items():
            if not f["n"]:
                continue
            sd = "-" if f["sd"] is None else f"{f['sd']:.4g}"
            lines.append(f"| {k} | {f['n']} | {f['mean']:.4g} | {sd} | {f['min']:.4g} | "
                         f"{f['max']:.4g} | {', '.join(f'{v:.4g}' for v in f['values'])} |")
        lines.append("")
    return "\n".join(lines)


def write(sdir: str) -> str:
    agg = collect(sdir)
    purpose = (agg["manifest"] or {}).get("purpose")
    out = os.path.join(sdir, "aggregates", time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    ensure_private_dir(os.path.dirname(out))
    n = 0
    base = out
    while True:
        try:
            os.mkdir(out, 0o700)
            break
        except FileExistsError:
            n += 1
            out = f"{base}.{n}"
    pub = public(agg, purpose)
    pub_json = json.dumps(pub, indent=1, sort_keys=True)
    pub_md = markdown(pub)
    leak_check(pub_json + pub_md)
    for name, text in (("private.json", json.dumps(agg, indent=1, sort_keys=True)),
                       ("private.md", markdown(agg)), ("public.json", pub_json),
                       ("public.md", pub_md)):
        fd = os.open(os.path.join(out, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(text + "\n")
    return out
