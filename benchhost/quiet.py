"""quiet: puts the machine into a known, quiet state and restores it exactly.

Owns machine state only. Record first, then act: every item is written to the state file
(fsync) before it is changed, so `off` can always undo whatever happened next, whichever
process runs it (the driver, systemd's ExecStopPost, the dead-man timer, boot recovery).

`off` is per item and best effort: one failure never stops the rest, the display is always
restored, and the state is cleared only when every item is back or explicitly waived.
"""
from __future__ import annotations

import os
import re

from . import lease, probe
from .hostio import Host
from .store import ensure_private_dir, read_json, utcnow, write_json_atomic, write_json_new


HEALTH_RANK = {"unhealthy": 0, "starting": 1, "healthy": 2}


def health_ok(recorded: str | None, now: str | None) -> bool:
    """At least as healthy as recorded (healthy > starting > unhealthy). Only a container
    that was healthy has a health to regain; anything else passes."""
    if recorded != "healthy":
        return True
    return HEALTH_RANK.get(now or "", -1) >= HEALTH_RANK["healthy"]


def is_own_cgroup(marker: str | None, cg: str) -> bool:
    """True if the cgroup belongs to one of the session's own units: the driver
    (`<marker>.service`), its servers (`<marker>-srv-N.service`) or its dead-man. Matched
    on whole path segments, so session s1 never exempts session s10."""
    if not marker:
        return False
    pat = re.compile(re.escape(marker) + r"(-srv-\d+|-deadman)?\.service")
    return any(pat.fullmatch(seg) for seg in cg.split("/"))


class QuietError(RuntimeError):
    pass


class Quiet:
    def __init__(self, host: Host, prof: dict, log=None):
        self.host = host
        self.prof = prof
        self.dir = prof["paths"]["state_dir"]
        self.state_path = os.path.join(self.dir, "state.json")
        self.history = os.path.join(self.dir, "history")
        # Brightness and volume that could not be put back yet (no graphical session, e.g.
        # after a reboot before login). Kept apart from the state so the lease is released.
        self.pending_path = os.path.join(self.dir, "display-pending.json")
        self.log = log or (lambda m: None)

    # State ---------------------------------------------------------------------------------
    def state(self) -> dict | None:
        return read_json(self.state_path)

    def _save(self, st: dict) -> None:
        write_json_atomic(self.state_path, st)

    def _lock(self) -> lease.StateLock:
        ensure_private_dir(self.dir)
        return lease.StateLock(os.path.join(self.dir, "state.lock"), self.host)

    def _event(self, st: dict, kind: str, **kw) -> None:
        st.setdefault("events", []).append({"at": utcnow(), "kind": kind, **kw})

    # Classification ------------------------------------------------------------------------
    def classify(self, cs: list[dict]) -> dict[str, list[dict]]:
        c = self.prof["containers"]
        keep = set(c["keep_projects"]) | set(self.prof["live"]["projects"])
        out: dict[str, list[dict]] = {"keep": [], "ci": [], "stop": [], "unknown": []}
        for x in cs:
            if not x["running"]:
                continue
            p = x["project"]
            if p in keep:
                out["keep"].append(x)
            elif p in c["ci_projects"]:
                out["ci"].append(x)
            elif p in c["stop_projects"]:
                out["stop"].append(x)
            else:
                out["unknown"].append(x)
        return out

    def ci_busy(self, cid: str) -> bool | None:
        """True when a runner container is running a job, None when it cannot be told.
        Busy: a worker process exists, or the listener has a child (the short window
        between accepting a job and the worker appearing)."""
        procs = probe.container_pids(self.host, cid)
        if procs is None:
            return None
        c = self.prof["containers"]
        for pid, args in procs:
            if c["ci_worker"] in args:
                return True
            if c["ci_listener"] in args and probe.children(self.host, pid):
                return True
        return False

    def is_runner(self, cid: str) -> bool:
        procs = probe.container_pids(self.host, cid) or []
        return any(self.prof["containers"]["ci_listener"] in a for _, a in procs)

    def other_bench(self, own: str | None = None) -> list[dict]:
        names = set(self.prof["other_bench"]["comm"])
        if not names:
            return []
        me = os.getpid()
        # Live services are never "other benchmarks", whatever their process names.
        live = [cg for cg in
                [probe.unit_cgroup(self.host, u, True) for u in self.prof["live"]["user_units"]]
                + [probe.unit_cgroup(self.host, u, False)
                   for u in self.prof["live"]["system_units"]] if cg]
        return [{"pid": pid, "comm": p["comm"]}
                for pid, p in probe.proc_table(self.host).items()
                if p["comm"] in names and pid != me and not is_own_cgroup(own, p["cgroup"])
                and not any(p["cgroup"] == cg or p["cgroup"].startswith(cg + "/")
                            for cg in live)]

    # Docker helpers ------------------------------------------------------------------------
    def _docker_stop(self, cid: str) -> bool:
        t = str(self.prof["containers"]["stop_timeout_s"])
        return self.host.run(["docker", "stop", "-t", t, cid], timeout=120).ok

    @staticmethod
    def stop_order(items: list[dict]) -> list[dict]:
        """Dependents before their dependencies (reverse of start order)."""
        return list(reversed(Quiet.start_order(items)))

    @staticmethod
    def start_order(items: list[dict]) -> list[dict]:
        """Dependencies first, within each compose project; stable otherwise."""
        by_key = {(i.get("project"), i.get("service")): i for i in items}
        done: list[dict] = []
        seen: set[int] = set()

        def visit(i: dict, stack: tuple = ()) -> None:
            if id(i) in seen or id(i) in stack:
                return
            for d in i.get("depends_on") or []:
                dep = by_key.get((i.get("project"), d))
                if dep is not None:
                    visit(dep, stack + (id(i),))
            seen.add(id(i))
            done.append(i)

        for i in items:
            visit(i)
        return done

    # on --------------------------------------------------------------------------------------
    def on(self, owner: dict) -> dict:
        with self._lock():
            for f in self.prof["paths"]["foreign_state"]:
                if os.path.exists(f):
                    raise QuietError(f"another bench tool holds the machine ({f} exists)")
            st = self.state()
            if st is not None:
                if st["owner"].get("token") == owner.get("token"):
                    self.log("already on for this session; reconciling")
                    self._reconcile_locked(st)
                    return st
                ok, why = lease.authorise(self.host, st, None, False)
                if not ok:
                    raise lease.LeaseError(why)
                raise QuietError("a previous bench session ended without restoring "
                                 "(owner dead); run `quiet off` first")
            return self._enter(owner)

    def _enter(self, owner: dict) -> dict:
        own = f"{self.prof['units']['prefix']}-{owner['session']}"
        others = self.other_bench(own)
        if others:  # never another session's processes to kill: wait for them instead
            raise QuietError(f"other benchmark processes running: {others}")
        cs = probe.containers(self.host)
        if cs is None:
            raise QuietError("cannot list containers (docker unavailable)")
        cls = self.classify(cs)
        if cls["unknown"] and self.prof["containers"]["unknown"] == "refuse":
            raise QuietError("running containers in no profile list: "
                             + ", ".join(sorted(x["name"] for x in cls["unknown"])))
        pending = None
        if not self.apply_pending_display():
            pending = self.display_pending()  # the real originals: the panel is still quiet
        vol = probe.volume(self.host)
        st = {
            "version": 1, "owner": owner, "boot_id": probe.boot_id(self.host),
            "entered_at": utcnow(), "phase": "entering",
            "containers": [], "units": [], "toggles": [],
            "display": {"brightness": probe.brightness(self.host, self.prof),
                        "volume": vol["volume"] if vol else None,
                        "muted": vol["muted"] if vol else None,
                        "session": probe.graphical_session(self.host)},
            "events": [],
        }
        if pending:
            for k in ("brightness", "volume", "muted"):
                if pending.get(k) is not None:
                    st["display"][k] = pending[k]
        write_json_new(self.state_path, st)  # O_EXCL: two sessions cannot both enter
        if pending:
            os.unlink(self.pending_path)  # the new state carries the originals now
        try:
            self._stop_ci(st, cls["ci"])
            self._stop_containers(st, cls["stop"] + (
                cls["unknown"] if self.prof["containers"]["unknown"] == "stop" else []))
            self._mask_units(st)
            self._display_quiet(st)
            st["phase"] = "on"
            self._event(st, "on")
            self._save(st)
        except BaseException as e:
            self.log(f"entering bench mode failed ({e!r}); restoring")
            self._event(st, "enter-failed", error=repr(e))
            self._save(st)
            self._restore_locked(st, reason="enter failed")
            raise
        n = self.unit_counts(st)
        self.log(f"on: {sum(c['stopped'] for c in st['containers'])} containers stopped, "
                 f"{n['units_masked']} units masked, {n['units_stopped_only']} stopped only")
        return st

    @staticmethod
    def unit_counts(st: dict) -> dict[str, int]:
        """Units quietened, the one count for the log, status and manifest: runtime-masked,
        and stopped only (a unit file in the user's config directory outranks the mask)."""
        return {"units_masked": sum(1 for u in st["units"] if u["masked"]),
                "units_stopped_only": sum(1 for u in st["units"]
                                          if not u["masked"] and u.get("stopped_only"))}

    def _record_container(self, st: dict, x: dict, role: str) -> dict:
        rec = {k: x[k] for k in ("id", "name", "project", "service", "depends_on", "health",
                                 "restart")}
        rec.update(role=role, stopped=False, recorded_at=utcnow())
        st["containers"].append(rec)
        self._save(st)
        return rec

    def _stop_ci(self, st: dict, ci: list[dict]) -> None:
        """Each runner is re-checked immediately before it is stopped and stopped the moment
        it is idle; never mid-job. Support containers (databases, proxies) of the CI
        project are stopped after every runner is down."""
        c = self.prof["containers"]
        runners = [x for x in ci if self.is_runner(x["id"])]
        support = [x for x in ci if x not in runners]
        waited = 0.0
        pending = list(runners)
        while pending:
            for x in list(pending):
                busy = self.ci_busy(x["id"])
                if busy is False:
                    rec = self._record_container(st, x, "ci-runner")
                    if self._docker_stop(x["id"]):
                        rec["stopped"] = True
                    else:
                        raise QuietError(f"docker stop failed for {x['name']}")
                    self._save(st)
                    pending.remove(x)
            if not pending:
                break
            if waited >= c["ci_wait_max_s"]:
                raise QuietError("CI runners still busy after "
                                 f"{c['ci_wait_max_s']}s: {[x['name'] for x in pending]}")
            if waited == 0:
                self.log(f"waiting for CI jobs: {[x['name'] for x in pending]}")
            self.host.sleep(c["ci_poll_s"])
            waited += c["ci_poll_s"]
        for x in self.stop_order(support):
            rec = self._record_container(st, x, "ci-support")
            if not self._docker_stop(x["id"]):
                raise QuietError(f"docker stop failed for {x['name']}")
            rec["stopped"] = True
            self._save(st)

    def _stop_containers(self, st: dict, xs: list[dict]) -> None:
        for x in self.stop_order(xs):
            rec = self._record_container(st, x, "background")
            if not self._docker_stop(x["id"]):
                raise QuietError(f"docker stop failed for {x['name']}")
            rec["stopped"] = True
            self._save(st)

    def _mask_units(self, st: dict) -> None:
        for u in self.prof["units"]["mask_runtime"]:
            s = probe.unit_state(self.host, u)
            rec = {"unit": u, "was_active": s["ActiveState"] in ("active", "activating"),
                   "masked": False}
            st["units"].append(rec)
            self._save(st)
            r = self.host.run(["systemctl", "--user", "mask", "--runtime", "--now", u])
            if not r.ok:
                raise QuietError(f"cannot mask {u}: {r.err.strip()}")
            # A unit file in the user's config directory outranks the runtime mask, which
            # then has no effect: record that and rely on the stop (checked by the gate).
            after = probe.unit_state(self.host, u)
            rec["masked"] = after["LoadState"] == "masked"
            if not rec["masked"]:
                self.host.run(["systemctl", "--user", "unmask", "--runtime", u])
                self.host.run(["systemctl", "--user", "stop", u], timeout=90)
                rec["stopped_only"] = True
                self._event(st, "mask-ineffective", unit=u)
            self._save(st)

    def _set_brightness(self, value: int, session: str | None) -> bool:
        dev = self.prof["display"]["backlight"]
        if not dev:
            return True
        path = "/org/freedesktop/login1/session/auto"
        if session:
            r = self.host.run(["busctl", "call", "org.freedesktop.login1",
                               "/org/freedesktop/login1", "org.freedesktop.login1.Manager",
                               "GetSession", "s", session])
            if r.ok and '"' in r.out:
                path = r.out.split('"')[1]
        for _ in range(5):
            r = self.host.run(["busctl", "call", "org.freedesktop.login1", path,
                               "org.freedesktop.login1.Session", "SetBrightness", "ssu",
                               "backlight", dev, str(int(value))])
            if not r.ok:
                return False
            if probe.brightness(self.host, self.prof) == int(value):
                return True
            self.host.sleep(0.5)
        return False

    def _set_volume(self, vol: float | None, muted: bool | None) -> bool:
        """Set and read back: wpctl sometimes exits 0 without applying an absolute volume,
        so retry a few times and report failure if it never takes."""
        for _ in range(5):
            if vol is not None:
                self.host.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{vol:.2f}"])
            if muted is not None:
                self.host.run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@",
                               "1" if muted else "0"])
            now = probe.volume(self.host)
            if now and (vol is None or abs(now["volume"] - vol) < 0.006) and \
                    (muted is None or now["muted"] == muted):
                return True
            self.host.sleep(0.5)
        return False

    def _display_quiet(self, st: dict) -> None:
        d = st["display"]
        if d["brightness"] is None:
            self._event(st, "display", note="no backlight reading; panel left alone")
        elif not d["session"]:
            self._event(st, "display", note="no graphical session; panel left alone")
        elif not self._set_brightness(self.prof["display"]["brightness"], d["session"]):
            self._event(st, "display", note="SetBrightness refused")
        if d["volume"] is None:
            self._event(st, "display", note="no audio sink; volume left alone")
        elif not self._set_volume(float(self.prof["display"]["volume"]), True):
            self._event(st, "display", note="wpctl refused")

    # Root toggles ----------------------------------------------------------------------------
    def has_helper(self) -> bool:
        helper = self.prof["root"]["helper"]
        return bool(helper) and os.path.exists(helper)

    def _helper(self, *args: str, timeout: float = 30):
        helper = self.prof["root"]["helper"]
        if not self.has_helper():
            raise QuietError("root helper not installed (root.helper in the profile)")
        return self.host.run(["sudo", "-n", helper, *args], timeout=timeout)

    def swap_reset(self) -> dict:
        """Empty swap through the root helper (swapoff -a, then always swapon -a), so pages
        swapped out earlier do not swap back in whilst measuring. Raises QuietError when
        the helper is not installed; `ok` is False when sudo or the helper refused or
        failed."""
        # A model loaded in the live Ollama would be forced back into RAM or fight swapoff
        # for it, so it must be empty; unknown counts as loaded. Without a live Ollama in
        # the profile there is nothing to ask.
        url = self.prof["live"]["ollama_url"]
        loaded = probe.ollama_loaded(self.host, url) if url else []
        if loaded is None:
            raise QuietError("swap reset refused: cannot tell whether Ollama has a model "
                             "loaded")
        if loaded:
            raise QuietError(f"swap reset refused: Ollama has a model loaded ({loaded})")
        m0 = probe.meminfo(self.host)
        r = self._helper("swap-reset", timeout=660)  # the helper allows swapoff 600 s
        m1 = probe.meminfo(self.host)
        before, after = m0["swap_used_mib"], m1["swap_used_mib"]
        rec = {"ok": r.ok, "rc": r.rc, "output": (r.out + r.err).strip()[-500:],
               "before_swap_used_mib": before, "after_swap_used_mib": after,
               "before_swap_total_mib": m0["swap_total_mib"],
               "after_swap_total_mib": m1["swap_total_mib"], "at": utcnow()}
        self.log(f"swap reset: {'ok' if r.ok else 'FAILED'}; swap in use {before} -> "
                 f"{after} MiB ({rec['output']})")
        return rec

    SWAPPINESS = "/proc/sys/vm/swappiness"
    # Toggles that hold for the whole session, not per configuration.
    SESSION_TOGGLES = ("swappiness",)

    def set_swappiness(self, token: str, value: int) -> None:
        """Set vm.swappiness for the session through the root helper. Recorded (with the
        value to put back) before the helper runs, like every root toggle, so `quiet off`,
        the driver's ExecStopPost, the dead-man and boot recovery all restore it; `quiet
        status` lists it with the toggles."""
        with self._lock():
            st = self.state()
            if not st or st["owner"].get("token") != token:
                raise lease.LeaseError("set_swappiness needs the session's lease")
            cur = next((t for t in st["toggles"] if t["kind"] == "swappiness"
                        and t["state"] != "undone"), None)
            if cur is not None and cur["value"] == value and cur["state"] == "applied":
                return
            if cur is not None and not self._undo_toggle(st, cur):
                raise QuietError("cannot reset swappiness")
            orig = probe.first_line(self.host, self.SWAPPINESS)
            if orig is None or not orig.isdigit():
                raise QuietError(f"swappiness unreadable ({orig!r}); nothing to restore to")
            rec = {"kind": "swappiness", "value": value, "state": "pending",
                   "original": orig, "at": utcnow()}
            st["toggles"].append(rec)
            self._save(st)
            try:
                r = self._helper("swappiness", str(int(value)))
            except QuietError:
                st["toggles"].remove(rec)  # nothing ran
                self._save(st)
                raise
            if not r.ok:
                self._undo_toggle(st, rec)
                raise QuietError(f"root helper failed for swappiness: {r.err.strip()}")
            rec["state"] = "applied"
            self._save(st)
            self.log(f"swappiness {orig} -> {value} for the session")

    def set_toggles(self, token: str, want: dict) -> None:
        """Apply the configuration's root toggles (gpu_clock_lock=[min,max], cpu_turbo=bool),
        recording each before it is applied, and undo toggles the configuration lacks.
        Session-wide toggles (swappiness) are left alone."""
        with self._lock():
            st = self.state()
            if not st or st["owner"].get("token") != token:
                raise lease.LeaseError("set_toggles needs the session's lease")
            active = {t["kind"]: t for t in st["toggles"] if t["state"] != "undone"
                      and t["kind"] not in self.SESSION_TOGGLES}
            for kind, t in list(active.items()):
                if want.get(kind) != t["value"] or t["state"] != "applied":
                    if not self._undo_toggle(st, t):
                        raise QuietError(f"cannot reset {kind}")
                    active.pop(kind)
            for kind, value in want.items():
                if value is None or kind in active:
                    continue
                if kind not in ("gpu_clock_lock", "cpu_turbo"):
                    raise QuietError(f"unknown toggle {kind}")
                orig = probe.first_line(self.host, "/sys/devices/system/cpu/intel_pstate/no_turbo") \
                    if kind == "cpu_turbo" else None
                # On record before the helper runs: if anything dies from here on, restore
                # resets it (the reset is idempotent).
                rec = {"kind": kind, "value": value, "state": "pending", "original": orig,
                       "at": utcnow()}
                st["toggles"].append(rec)
                self._save(st)
                if kind == "gpu_clock_lock":
                    r = self._helper("gpu-lock-clocks", str(int(value[0])), str(int(value[1])))
                else:
                    r = self._helper("cpu-turbo", "on" if value else "off")
                if not r.ok:
                    self._undo_toggle(st, rec)
                    raise QuietError(f"root helper failed for {kind}: {r.err.strip()}")
                rec["state"] = "applied"
                self._save(st)

    def _undo_toggle(self, st: dict, t: dict) -> bool:
        try:
            if t["kind"] == "gpu_clock_lock":
                ok = self._helper("gpu-reset-clocks").ok
            elif t["kind"] == "cpu_turbo":
                ok = self._helper("cpu-turbo", "off" if t.get("original") == "1" else "on").ok
            elif t["kind"] == "swappiness" and str(t.get("original", "")).isdigit():
                ok = self._helper("swappiness", str(t["original"])).ok
            else:
                ok = False
        except QuietError:
            ok = False
        if ok:
            t["state"] = "undone"
            t["undone_at"] = utcnow()
        self._save(st)
        return ok

    # reconcile -------------------------------------------------------------------------------
    def reconcile(self, token: str) -> list[str]:
        """Bring the quiet state back if anything drifted. Returns the deviations found,
        which make an iteration in progress contaminated."""
        with self._lock():
            st = self.state()
            if not st or st["owner"].get("token") != token:
                raise lease.LeaseError("reconcile needs the session's lease")
            return self._reconcile_locked(st)

    def check(self, st: dict | None = None) -> list[str]:
        """Read-only: deviations from the recorded quiet state."""
        st = st or self.state()
        if not st:
            return ["bench mode is off"]
        dev = []
        cs = probe.containers(self.host)
        if cs is None:
            return ["cannot list containers"]
        running_ids = {c["id"] for c in cs if c["running"]}
        for c in st["containers"]:
            if c["stopped"] and c["id"] in running_ids:
                dev.append(f"container restarted: {c['name']}")
        for x in self.classify(cs)["unknown"] + self.classify(cs)["stop"] + \
                self.classify(cs)["ci"]:
            if x["id"] not in {c["id"] for c in st["containers"]}:
                dev.append(f"new container running: {x['name']}")
        for u in st["units"]:
            s = probe.unit_state(self.host, u["unit"])
            if s["ActiveState"] in ("active", "activating", "reloading") or (
                    u["masked"] and s["LoadState"] not in ("masked", None)):
                dev.append(f"unit not quiet: {u['unit']} ({s['ActiveState']}, "
                           f"{s['LoadState']})")
        own = f"{self.prof['units']['prefix']}-{st['owner'].get('session')}"
        for p in self.other_bench(own):
            dev.append(f"other benchmark process: {p['comm']} ({p['pid']})")
        return dev

    def _reconcile_locked(self, st: dict) -> list[str]:
        dev = self.check(st)
        if not dev:
            return []
        self._event(st, "drift", found=dev)
        cs = probe.containers(self.host) or []
        running_ids = {c["id"] for c in cs if c["running"]}
        for c in st["containers"]:
            if c["stopped"] and c["id"] in running_ids:
                if c["role"] == "ci-runner" and self.ci_busy(c["id"]) is not False:
                    self._event(st, "drift-left", item=c["name"], why="CI job running")
                    continue
                self._docker_stop(c["id"])
        cls = self.classify(cs)
        known = {c["id"] for c in st["containers"]}
        new = [x for x in cls["stop"] if x["id"] not in known]
        if new:
            self._stop_containers(st, new)
        new_ci = [x for x in cls["ci"] if x["id"] not in known]
        for x in new_ci:
            if self.ci_busy(x["id"]) is False:
                rec = self._record_container(st, x, "ci-runner" if self.is_runner(x["id"])
                                             else "ci-support")
                rec["stopped"] = self._docker_stop(x["id"])
        for u in st["units"]:
            if u.get("stopped_only"):
                self.host.run(["systemctl", "--user", "stop", u["unit"]], timeout=90)
            else:
                self.host.run(["systemctl", "--user", "mask", "--runtime", "--now", u["unit"]])
                u["masked"] = True
        self._save(st)
        return dev

    # off -------------------------------------------------------------------------------------
    def off(self, token: str | None = None, force: bool = False,
            waive: list[str] | None = None, reason: str = "off") -> bool:
        with self._lock():
            st = self.state()
            if st is None:
                if self.display_pending() and not self.apply_pending_display():
                    self.log("bench mode is off; display still pending (no graphical "
                             "session)")
                else:
                    self.log("bench mode is off; nothing to restore")
                return True
            ok, why = lease.authorise(self.host, st, token, force)
            if not ok:
                raise lease.LeaseError(why)
            self.log(f"restoring ({reason}; {why})")
            return self._restore_locked(st, reason=reason, waive=set(waive or []))

    def _restore_locked(self, st: dict, reason: str, waive: set[str] | None = None) -> bool:
        waive = waive or set()
        st["phase"] = "restoring"
        self._event(st, "restore", reason=reason)
        self._save(st)
        rebooted = st.get("boot_id") not in (None, probe.boot_id(self.host))
        results: dict[str, str] = {}

        for t in st["toggles"]:
            if t["state"] != "undone":  # pending or applied: reset either way
                results[f"toggle:{t['kind']}"] = "ok" if self._undo_toggle(st, t) else "failed"

        for u in st["units"]:
            key = f"unit:{u['unit']}"
            try:
                r = self.host.run(["systemctl", "--user", "unmask", "--runtime", u["unit"]])
                if not r.ok:
                    results[key] = f"unmask failed: {r.err.strip()[:200]}"
                    continue
                u["masked"] = False
                if u["was_active"] and rebooted:
                    results[key] = "ok (after reboot: left to its session or D-Bus activation)"
                elif u["was_active"]:
                    self.host.run(["systemctl", "--user", "start", u["unit"]], timeout=90)
                    s = probe.unit_state(self.host, u["unit"])
                    results[key] = "ok" if s["ActiveState"] == "active" else \
                        f"not active ({s['ActiveState']})"
                else:
                    results[key] = "ok"
            except Exception as e:  # noqa: BLE001 - one item never stops the rest
                results[key] = f"error: {e!r}"
            self._save(st)

        try:
            results.update(self._restore_containers(st))
        except Exception as e:  # noqa: BLE001
            results["containers"] = f"error: {e!r}"

        results.update(self._restore_display(st["display"]))

        st["restore_results"] = results
        failed = {k: v for k, v in results.items()
                  if not v.startswith("ok") and not k.startswith("display")
                  and k.split(":", 1)[-1] not in waive}
        st["restored_at"] = utcnow()
        if failed:
            st["phase"] = "restore-incomplete"
            self._save(st)
            self.log("restore incomplete: " + "; ".join(f"{k}: {v}" for k, v in failed.items()))
            return False
        d = st["display"]
        if any(k.startswith("display") and not v.startswith("ok") for k, v in results.items()):
            write_json_atomic(self.pending_path,
                              {"brightness": d.get("brightness"), "volume": d.get("volume"),
                               "muted": d.get("muted"), "session": st["owner"].get("session"),
                               "since": utcnow(), "since_epoch": self.host.now()})
            self.log("display left pending until a graphical session exists")
        ensure_private_dir(self.history)
        st["phase"] = "restored"
        stamp = utcnow().replace(":", "").replace("+0000", "Z")
        hist = os.path.join(self.history, f"{stamp}-{st['owner'].get('session')}.json")
        n = 1
        while os.path.exists(hist):
            hist = hist.replace(".json", f".{n}.json")
            n += 1
        write_json_new(hist, st)
        os.unlink(self.state_path)
        self.log("off: restored " + ", ".join(sorted(results)) if results else "off: restored")
        return True

    def _restore_display(self, d: dict) -> dict[str, str]:
        """Brightness and volume as recorded, through the current graphical session (the
        recorded one may be gone after a reboot). Without one: pending."""
        results: dict[str, str] = {}
        try:
            sess = probe.graphical_session(self.host)
            if d.get("brightness") is not None:
                if sess is None:
                    results["display:brightness"] = "pending (no graphical session)"
                elif self._set_brightness(d["brightness"], sess):
                    results["display:brightness"] = "ok"
                else:
                    results["display:brightness"] = "SetBrightness refused"
            if d.get("volume") is not None:
                if self._set_volume(d["volume"], d.get("muted")):
                    results["display:volume"] = "ok"
                elif sess is None:
                    results["display:volume"] = "pending (no graphical session)"
                else:
                    results["display:volume"] = "not applied (read back differs)"
        except Exception as e:  # noqa: BLE001
            results["display"] = f"error: {e!r}"
        return results

    PENDING_DISPLAY_MAX_S = 24 * 3600

    def display_pending(self) -> dict | None:
        """Brightness and volume still to put back. After a day they are dropped (kept as a
        note in the history): by then the owner has set the panel and sound themselves."""
        d = read_json(self.pending_path, None)
        if d is None:
            return None
        if self.host.now() - float(d.get("since_epoch") or 0) > self.PENDING_DISPLAY_MAX_S:
            ensure_private_dir(self.history)
            stamp = utcnow().replace(":", "").replace("+0000", "Z")
            note = os.path.join(self.history, f"{stamp}-display-expired.json")
            if not os.path.exists(note):
                write_json_new(note, {**d, "dropped_at": utcnow(),
                                      "note": "pending display older than 24 h; not applied"})
            os.unlink(self.pending_path)
            self.log("pending display older than 24 h dropped; see the history")
            return None
        return d

    def apply_pending_display(self) -> bool:
        """True when nothing is pending (any more)."""
        d = self.display_pending()
        if d is None:
            return True
        res = self._restore_display(d)
        if all(v.startswith("ok") for v in res.values()):
            os.unlink(self.pending_path)
            self.log("pending display restored")
            return True
        return False

    def _restore_containers(self, st: dict) -> dict[str, str]:
        results: dict[str, str] = {}
        if not st["containers"]:
            return results
        cs = probe.containers(self.host, all_=True)
        if cs is None:
            return {f"container:{c['name']}": "docker unavailable" for c in st["containers"]}
        by_id = {c["id"]: c for c in cs}
        by_svc = {(c["project"], c["service"]): c for c in cs if c["project"]}
        started: list[tuple[dict, str]] = []
        for c in self.start_order(st["containers"]):
            key = f"container:{c['name']}"
            cur = by_id.get(c["id"])
            cid = c["id"]
            note = ""
            if cur is None:
                alt = by_svc.get((c["project"], c["service"]))
                if alt is None:
                    results[key] = "missing (id gone, no container for its compose service)"
                    continue
                cid, cur, note = alt["id"], alt, f" (replaced by {alt['id'][:12]})"
            if not cur["running"]:
                r = self.host.run(["docker", "start", cid], timeout=120)
                if not r.ok:
                    results[key] = f"start failed: {r.err.strip()[:200]}"
                    continue
            started.append((c, cid))
            results[key] = "ok" + note
        # Wait for each to be at least as healthy as when it was stopped.
        deadline = self.host.monotonic() + self.prof["containers"]["health_wait_s"]
        for c, cid in started:
            key = f"container:{c['name']}"
            while True:
                cur = next((x for x in (probe.containers(self.host, all_=True) or [])
                            if x["id"] == cid), None)
                if cur is None or not cur["running"]:
                    results[key] = "not running after start"
                    break
                if health_ok(c["health"], cur["health"]):
                    break
                if self.host.monotonic() >= deadline:
                    # Not restored until it is as healthy as it was: the state stays
                    # pending and a later `quiet off` checks again.
                    results[key] = f"health {cur['health']}, was {c['health']}" + \
                        results[key][2:]
                    break
                self.host.sleep(3)
        return results

    # status ------------------------------------------------------------------------------------
    def status(self) -> dict:
        st = self.state()
        if st is None:
            pend = self.display_pending()
            return {"bench_mode": "off", **({"display_pending": pend} if pend else {})}
        alive = lease.owner_alive(self.host, st["owner"], st.get("boot_id"))
        return {"bench_mode": st["phase"], "owner": {k: v for k, v in st["owner"].items()
                                                      if k != "token"},
                "owner_alive": alive, "entered_at": st["entered_at"],
                "containers_stopped": [c["name"] for c in st["containers"] if c["stopped"]],
                "units_masked": [u["unit"] for u in st["units"] if u["masked"]],
                "units_stopped_only": [u["unit"] for u in st["units"]
                                       if not u["masked"] and u.get("stopped_only")],
                "toggles": [t for t in st["toggles"] if t["state"] != "undone"],
                "deviations": self.check(st),
                "restore_results": st.get("restore_results")}
