"""quiet: puts the machine into a known, quiet state and restores it exactly.

Owns machine state only. Record first, then act: every item is written to the state file
(fsync) before it is changed, so `off` can always undo whatever happened next, whichever
process runs it (the driver, systemd's ExecStopPost, the dead-man timer, boot recovery).

`off` is per item and best effort: one failure never stops the rest, the display is always
restored, and the state is cleared only when every item is back or explicitly waived.

The items themselves live beside this module: containers (`containers`), panel and sound
(`display`) and root toggles (`roothelper`); user units are masked here.
"""
from __future__ import annotations

import contextlib
import os

from . import lease, probe
from .cgroups import in_cgroups, is_own_cgroup, labelled_cgroups
from .containers import Containers, classify
from .display import Display
from .errors import QuietError
from .hostio import Host
from .profile import has_docker, has_gpu
from .roothelper import SESSION_TOGGLES, TOGGLES, RootHelper
from .store import ensure_private_dir, read_json, utcnow, write_json_atomic, write_json_new

__all__ = ["Quiet", "QuietError"]


class Quiet:
    def __init__(self, host: Host, prof: dict, log=None):
        self.host = host
        self.prof = prof
        self.dir = prof["paths"]["state_dir"]
        self.state_path = os.path.join(self.dir, "state.json")
        self.history = os.path.join(self.dir, "history")
        self.log = log or (lambda m: None)
        self.containers = Containers(host, prof, self._save, self.log)
        self.display = Display(host, prof, self.dir, self.log)
        self.helper = RootHelper(host, prof, self.log)
        self.last_restore: dict | None = None  # what the last restore here removed
        self._locked = False  # this object holds the state lock (inside on, off, ...)

    # State ---------------------------------------------------------------------------------
    def state(self) -> dict | None:
        return read_json(self.state_path)

    def _save(self, st: dict) -> None:
        write_json_atomic(self.state_path, st)

    @contextlib.contextmanager
    def _lock(self):
        ensure_private_dir(self.dir)
        with lease.StateLock(os.path.join(self.dir, "state.lock"), self.host):
            self._locked = True
            try:
                yield
            finally:
                self._locked = False

    def note_labelled_seen(self, st: dict | None, session: str | None) -> None:
        """A listing found a running container labelled with the session of the lease
        holding bench mode: keep `labelled_seen` in its lease part, saved at once, so a
        restore that later cannot list containers knows one may still run."""
        part = self.lease_part(st)
        if not session or part.get("session") != session or part.get("labelled_seen"):
            return
        if self._locked:  # `st` is the locked state itself
            part["labelled_seen"] = True
            self._save(st)
            return
        with self._lock():
            cur = self.state()
            cp = self.lease_part(cur)
            if cp.get("session") == session and not cp.get("labelled_seen"):
                cp["labelled_seen"] = True
                self._save(cur)
        part["labelled_seen"] = True

    def _event(self, st: dict, kind: str, **kw) -> None:
        st.setdefault("events", []).append({"at": utcnow(), "kind": kind, **kw})

    def other_bench(self, own: str | None = None, lease_session: str | None = None
                    ) -> list[dict]:
        """Benchmark processes (profile `other_bench.comm`) that are not this session's:
        neither in its units (`own`, the unit marker) nor in the containers labelled with
        the session of the lease holding bench mode (`lease_session`)."""
        names = set(self.prof["other_bench"]["comm"])
        if not names:
            return []
        me = os.getpid()
        own_paths = labelled_cgroups(self.host, self.prof, lease_session)
        # Live services are never "other benchmarks", whatever their process names.
        live = [cg for cg in
                [probe.unit_cgroup(self.host, u, True) for u in self.prof["live"]["user_units"]]
                + [probe.unit_cgroup(self.host, u, False)
                   for u in self.prof["live"]["system_units"]] if cg]
        return [{"pid": pid, "comm": p["comm"]}
                for pid, p in probe.proc_table(self.host).items()
                if p["comm"] in names and pid != me and not is_own_cgroup(own, p["cgroup"])
                and not in_cgroups(p["cgroup"], live) and not in_cgroups(p["cgroup"], own_paths)]

    def _containers(self) -> list[dict] | None:
        """The containers now (None: Docker cannot list them); none, without running
        docker, on a machine whose profile has no Docker (`containers.docker = false`)."""
        return probe.containers(self.host) if has_docker(self.prof) else []

    @staticmethod
    def lease_part(st: dict | None) -> dict:
        """What a lease added to bench mode (`lease` in the state; empty otherwise): its
        session (containers labelled with it are its own), `keep_projects_extra`
        (`--keep-project`) and `subject` (`--subject ollama`: unit, url, models)."""
        return (st or {}).get("lease") or {}

    def _classify(self, st: dict | None, cs: list[dict]) -> dict[str, list[dict]]:
        """`classify` with what this bench mode's lease keeps on top of the profile, so
        quiet on, check, reconcile, the gate and every restore path see the same set."""
        part = self.lease_part(st)
        return classify(self.prof, cs, keep_extra=part.get("keep_projects_extra") or (),
                        own_session=part.get("session"))

    # on --------------------------------------------------------------------------------------
    def on(self, owner: dict, lease_part: dict | None = None) -> dict:
        """Enter bench mode for `owner`. A lease passes `lease_part`, which is
        kept in the state for every later check and restore."""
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
            return self._enter(owner, lease_part)

    def _enter(self, owner: dict, lease_part: dict | None = None) -> dict:
        own = f"{self.prof['units']['prefix']}-{owner['session']}"
        others = self.other_bench(own, (lease_part or {}).get("session"))
        if others:  # never another session's processes to kill: wait for them instead
            raise QuietError(f"other benchmark processes running: {others}")
        cs = self._containers()
        if cs is None:
            raise QuietError("cannot list containers (docker unavailable)")
        cls = self._classify({"lease": lease_part}, cs)
        if cls["other_labelled"]:  # whatever containers.unknown says: never stopped
            left = sorted(cls["other_labelled"], key=lambda x: x["name"])
            raise QuietError(
                "running containers labelled for another benchmark session: "
                + ", ".join(f"{x['name']} ({x['id'][:12]}, session {x['bench_session']})"
                            for x in left)
                + "; once that session has ended, clear each with `docker rm -f "
                + " ".join(x["id"][:12] for x in left) + "`")
        if cls["unknown"] and self.prof["containers"]["unknown"] == "refuse":
            raise QuietError("running containers in no profile list: "
                             + ", ".join(sorted(x["name"] for x in cls["unknown"])))
        pending = None
        if not self.display.apply_pending():
            pending = self.display.pending()  # the real originals: the panel is still quiet
        st = {
            "version": 1, "owner": owner, "boot_id": probe.boot_id(self.host),
            "entered_at": utcnow(), "phase": "entering",
            "containers": [], "units": [], "toggles": [],
            "display": self.display.record(),
            "events": [],
        }
        if lease_part:
            st["lease"] = lease_part
        if pending:
            for k in ("brightness", "volume", "muted"):
                if pending.get(k) is not None:
                    st["display"][k] = pending[k]
        write_json_new(self.state_path, st)  # O_EXCL: two sessions cannot both enter
        if pending:
            self.display.drop_pending()  # the new state carries the originals now
        try:
            self.containers.stop_ci(st, cls["ci"])
            self.containers.stop_all(st, cls["stop"] + (
                cls["unknown"] if self.prof["containers"]["unknown"] == "stop" else []))
            self._mask_units(st)
            self.display.quiet(st["display"], lambda kind, **kw: self._event(st, kind, **kw))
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

    # Root toggles ----------------------------------------------------------------------------
    def has_helper(self) -> bool:
        return self.helper.installed()

    def swap_reset(self) -> dict:
        """Empty swap through the root helper; see RootHelper.swap_reset."""
        return self.helper.swap_reset()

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
            orig = self.helper.original("swappiness")
            if orig is None or not orig.isdigit():
                raise QuietError(f"swappiness unreadable ({orig!r}); nothing to restore to")
            rec = {"kind": "swappiness", "value": value, "state": "pending",
                   "original": orig, "at": utcnow()}
            st["toggles"].append(rec)
            self._save(st)
            try:
                r = self.helper.apply("swappiness", value)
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
                      and t["kind"] not in SESSION_TOGGLES}
            for kind, t in list(active.items()):
                if want.get(kind) != t["value"] or t["state"] != "applied":
                    if not self._undo_toggle(st, t):
                        raise QuietError(f"cannot reset {kind}")
                    active.pop(kind)
            for kind, value in want.items():
                if value is None or kind in active:
                    continue
                if kind not in TOGGLES:
                    raise QuietError(f"unknown toggle {kind}")
                if kind == "gpu_clock_lock" and not has_gpu(self.prof):
                    raise QuietError('gpu_clock_lock needs a GPU (sensors.gpu is "none")')
                # On record before the helper runs: if anything dies from here on, restore
                # resets it (the reset is idempotent).
                rec = {"kind": kind, "value": value, "state": "pending",
                       "original": self.helper.original(kind), "at": utcnow()}
                st["toggles"].append(rec)
                self._save(st)
                r = self.helper.apply(kind, value)
                if not r.ok:
                    self._undo_toggle(st, rec)
                    raise QuietError(f"root helper failed for {kind}: {r.err.strip()}")
                rec["state"] = "applied"
                self._save(st)

    def _undo_toggle(self, st: dict, t: dict) -> bool:
        ok = self.helper.undo(t)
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
        cs = self._containers()
        if cs is None:
            return ["cannot list containers"]
        running_ids = {c["id"] for c in cs if c["running"]}
        for c in st["containers"]:
            if c["stopped"] and c["id"] in running_ids:
                dev.append(f"container restarted: {c['name']}")
        cls = self._classify(st, cs)
        if cls["own"]:
            self.note_labelled_seen(st, self.lease_part(st).get("session"))
        for x in cls["unknown"] + cls["stop"] + cls["ci"] + cls["other_labelled"]:
            if x["id"] not in {c["id"] for c in st["containers"]}:
                dev.append(f"new container running: {x['name']}")
        for u in st["units"]:
            s = probe.unit_state(self.host, u["unit"])
            if s["ActiveState"] in ("active", "activating", "reloading") or (
                    u["masked"] and s["LoadState"] not in ("masked", None)):
                dev.append(f"unit not quiet: {u['unit']} ({s['ActiveState']}, "
                           f"{s['LoadState']})")
        own = f"{self.prof['units']['prefix']}-{st['owner'].get('session')}"
        for p in self.other_bench(own, self.lease_part(st).get("session")):
            dev.append(f"other benchmark process: {p['comm']} ({p['pid']})")
        return dev

    def _reconcile_locked(self, st: dict) -> list[str]:
        dev = self.check(st)
        if not dev:
            return []
        self._event(st, "drift", found=dev)
        cs = self._containers() or []
        running_ids = {c["id"] for c in cs if c["running"]}
        ctl = self.containers
        for c in st["containers"]:
            if c["stopped"] and c["id"] in running_ids:
                if c["role"] == "ci-runner" and ctl.ci_busy(c["id"]) is not False:
                    self._event(st, "drift-left", item=c["name"], why="CI job running")
                    continue
                ctl.stop(c["id"])
        cls = self._classify(st, cs)
        known = {c["id"] for c in st["containers"]}
        new = [x for x in cls["stop"] if x["id"] not in known]
        if new:
            ctl.stop_all(st, new)
        new_ci = [x for x in cls["ci"] if x["id"] not in known]
        for x in new_ci:
            if ctl.ci_busy(x["id"]) is False:
                rec = ctl.record(st, x, "ci-runner" if ctl.is_runner(x["id"])
                                 else "ci-support")
                rec["stopped"] = ctl.stop(x["id"])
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
                if self.display.pending() and not self.display.apply_pending():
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

    def _restore_units(self, st: dict, rebooted: bool) -> dict[str, str]:
        """Unmask every unit first, then start those that were active: systemd refuses to
        start a timer whose service is still masked, whatever order the profile lists."""
        results: dict[str, str] = {}
        for u in st["units"]:
            key = f"unit:{u['unit']}"
            try:
                r = self.host.run(["systemctl", "--user", "unmask", "--runtime", u["unit"]])
                if not r.ok:
                    results[key] = f"unmask failed: {r.err.strip()[:200]}"
                    continue
                u["masked"] = False
            except Exception as e:  # noqa: BLE001 - one item never stops the rest
                results[key] = f"error: {e!r}"
            self._save(st)
        for u in st["units"]:
            key = f"unit:{u['unit']}"
            if key in results:
                continue
            try:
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
        return results

    def _restore_locked(self, st: dict, reason: str, waive: set[str] | None = None) -> bool:
        waive = waive or set()
        st["phase"] = "restoring"
        self._event(st, "restore", reason=reason)
        self._save(st)
        rebooted = st.get("boot_id") not in (None, probe.boot_id(self.host))
        results: dict[str, str] = {}

        # The lease's own leftovers go first: its labelled containers.
        part = self.lease_part(st)
        if part.get("session"):
            try:
                results.update(self.containers.remove_labelled(
                    st, part["session"], seen=bool(part.get("labelled_seen"))))
            except Exception as e:  # noqa: BLE001 - one item never stops the rest
                results["labelled-containers"] = f"error: {e!r}"
        sub = part.get("subject") or {}
        if sub.get("kind") == "ollama":
            # After a reboot no loaded model can be the lease's: leave Ollama alone.
            results.update({"subject:ollama": "after reboot: not the lease's"} if rebooted
                           else self._unload_ollama(st, sub))
        if part:
            self.last_restore = st.get("lease_restore") or {}

        for t in st["toggles"]:
            if t["state"] != "undone":  # pending or applied: reset either way
                results[f"toggle:{t['kind']}"] = "ok" if self._undo_toggle(st, t) else "failed"

        results.update(self._restore_units(st, rebooted))

        try:
            results.update(self.containers.restore(st))
        except Exception as e:  # noqa: BLE001
            results["containers"] = f"error: {e!r}"

        results.update(self.display.restore(st["display"]))

        st["restore_results"] = results
        # A display left pending, or a subject's model left loaded, does not hold bench mode
        # (both are recorded; the next lease's gate waits for a loaded model).
        failed = {k: v for k, v in results.items()
                  if not v.startswith("ok") and not k.startswith(("display", "subject"))
                  and k.split(":", 1)[-1] not in waive}
        st["restored_at"] = utcnow()
        if failed:
            st["phase"] = "restore-incomplete"
            self._save(st)
            self.log("restore incomplete: " + "; ".join(f"{k}: {v}" for k, v in failed.items()))
            return False
        if any(k.startswith("display") and not v.startswith("ok") for k, v in results.items()):
            self.display.leave_pending(st["display"], st["owner"].get("session"))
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

    def _unload_ollama(self, st: dict, sub: dict) -> dict[str, str]:
        """Unload the lease's declared Ollama models that are loaded now, and only those:
        never an undeclared model, never a restart of the service or a change to its
        environment. Each is recorded before Ollama is asked."""
        url = sub.get("url") or self.prof["live"]["ollama_url"]
        loaded = probe.ollama_loaded(self.host, url)
        if loaded is None:
            return {"subject:ollama": "not asked: Ollama cannot be reached"}
        declared = {probe.ollama_model(n) for n in sub.get("models") or []}
        done = st.setdefault("lease_restore", {}).setdefault("ollama_unloaded", [])
        results: dict[str, str] = {}
        for name in loaded:
            if probe.ollama_model(name) not in declared:
                continue
            item = {"model": name, "unloaded": False, "at": utcnow()}
            done.append(item)
            self._save(st)
            try:
                probe.ollama_unload(self.host, url, name)
                item["unloaded"] = True
                results[f"subject:ollama:{name}"] = "ok (unloaded)"
            except Exception as e:  # noqa: BLE001 - recorded; one item never stops the rest
                item["error"] = repr(e)[:200]
                results[f"subject:ollama:{name}"] = f"unload failed: {e!r}"[:200]
            self._save(st)
        return results

    def lease_restore(self, session: str) -> dict | None:
        """What restore removed for the lease `session`: from this object's last restore,
        else from the newest history entry of that session (another process restored)."""
        if self.last_restore is not None:
            return self.last_restore
        st = self.state()
        if st is not None and st["owner"].get("session") == session:
            return st.get("lease_restore")
        if not os.path.isdir(self.history):
            return None
        names = sorted(n for n in os.listdir(self.history)
                       if n.endswith(".json") and f"-{session}." in n)
        for n in reversed(names):
            h = read_json(os.path.join(self.history, n)) or {}
            if h.get("owner", {}).get("session") == session:
                return h.get("lease_restore") or {}
        return None

    # Display left pending ---------------------------------------------------------------------
    def display_pending(self) -> dict | None:
        return self.display.pending()

    def apply_pending_display(self) -> bool:
        """True when nothing is pending (any more)."""
        return self.display.apply_pending()

    # status ------------------------------------------------------------------------------------
    def status(self) -> dict:
        st = self.state()
        if st is None:
            pend = self.display.pending()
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
                **({"lease": self.lease_part(st)} if self.lease_part(st) else {}),
                "deviations": self.check(st),
                "restore_results": st.get("restore_results")}
