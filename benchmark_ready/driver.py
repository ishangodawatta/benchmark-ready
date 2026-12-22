"""driver: one session from its plan: ordering, journal, resume, retries, the thermal and
gate checks before each slot, the measurement, the contamination rule and the manifest.

It runs inside the transient unit that `supervise.launch` starts, so restore after any
exit is systemd's job (ExecStopPost) and the dead-man's, not this process's alone.
Workloads (`workloads`) start and measure the subject; `contamination` judges the window.
"""
from __future__ import annotations

import os
import signal
import sys
import time

from . import cgroups, energy, gate, identity, lease, probe, thermal
from . import plan as plan_mod
from .contamination import Window, gpu_window, judge
from .errors import SessionAbort
from .hostio import Host
from .journal import CLEAN, Journal, Schedule, initial_order
from .quiet import Quiet, QuietError
from .sampler import Sampler
from .store import (
    exclusive_dir,
    read_json,
    read_jsonl,
    utcnow,
    write_json_atomic,
    write_json_new,
)
from .supervise import arm_deadman, disarm_deadman, heartbeat, unit_names
from .swap import SwapResets
from .workloads import WorkloadError, make

__all__ = ["Driver", "SessionAbort", "Stopped"]


class Stopped(BaseException):
    """Raised from a signal handler so cleanup runs."""


# The driver --------------------------------------------------------------------------------
class Driver:
    def __init__(self, host: Host, prof: dict, profile_path: str | None, sdir: str,
                 token: str, unit: str):
        self.host, self.prof, self.profile_path = host, prof, profile_path
        self.sdir, self.token, self.unit = sdir, token, unit
        self.session = os.path.basename(sdir.rstrip("/"))
        self.names = unit_names(prof, self.session)
        self.logf = open(os.path.join(sdir, "driver.log"), "a", encoding="utf-8")
        self.q = Quiet(host, prof, self.log)
        self.journal = Journal(os.path.join(sdir, "journal.jsonl"))
        self.plan = plan_mod.load(os.path.join(sdir, "plan.toml"))
        self.cfgs = {c["id"]: c for c in self.plan["config"]}
        self.frozen: dict[str, dict] = {}
        self.vram_ref: float | None = None
        self.last_end: float | None = None
        self.baseline: dict | None = None
        self.baseline_round: int | None = None
        self.swap = SwapResets(self.q, self.journal, self.plan["session"],
                               lambda secs, what: heartbeat(self.sdir, secs, what), self.log)
        self.prev_slot: dict | None = None  # the last launched slot; see slot_swap_trigger
        self.launched: set[str] = set()  # configurations started in this driver run
        self.gpu_lock = lease.GpuLock(prof["paths"]["gpu_lock"])

    def log(self, m: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, file=sys.stderr, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def _signals(self) -> None:
        def stop(sig, _):
            raise Stopped(signal.Signals(sig).name)
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(s, stop)

    def run(self) -> int:
        self._signals()
        s = self.plan["session"]
        retry_cap = s["retry_cap"] if s["retry_cap"] is not None else \
            self.prof["contamination"]["retry_cap"]
        try:
            arm_deadman(self.host, self.prof, self.profile_path, self.sdir, self.token,
                        self.session)
            if s["swap_reset_slot_mib"] is not None and not self.q.has_helper():
                raise SessionAbort("swap_reset_slot_mib needs the root helper (root.helper "
                                   "in the profile)")
            heartbeat(self.sdir, self.prof["gate"]["wait_max_s"] + 600, "lock and quiet")
            self.log("waiting for the GPU benchmark lock")
            if not self.gpu_lock.acquire(self.host, timeout=self.prof["gate"]["wait_max_s"],
                                         poll=5):
                raise SessionAbort("GPU benchmark lock held by another tool")
            heartbeat(self.sdir, self.prof["containers"]["ci_wait_max_s"] + 900, "quiet on")
            self._enter()
            self._swappiness()
            sched = self._schedule()
            self.swap.at_start()
            if self.plan["session"]["require_cpu_energy"] and \
                    energy.read_cpu(self.q) is None:
                raise SessionAbort("CPU energy required (require_cpu_energy) but the root "
                                   "helper's cpu-energy reading is unavailable")
            self._manifest()
            first = sched.pending()
            self._ensure_baseline(round_=first[0]["round"] if first else None)
            round_ = first[0]["round"] if first else None
            while True:
                pending = sched.pending()
                if not pending:
                    break
                slot = pending[0]
                if slot["round"] != round_:
                    round_ = slot["round"]
                    self.swap.before_round(round_)
                # Before any re-baseline and the slot's cool-down and gate, so the reset's
                # I/O and CPU stay outside every measured or idle reference window.
                self.swap.before_slot(slot, self.prev_slot)
                self._maybe_rebaseline(slot)
                status = self._slot(slot)
                rec = self.journal.append("end", slot=slot["slot"], **status)
                sched.apply(rec)
                if status["status"] != CLEAN:
                    rep = sched.replacement(slot, retry_cap)
                    if rep:
                        sched.apply(self.journal.append("requeue", slot=slot["slot"],
                                                        new=rep))
                        self.log(f"slot {slot['slot']} re-queued as {rep['slot']}")
                    else:
                        sched.apply(self.journal.append("dropped", slot=slot["slot"]))
                        self.log(f"slot {slot['slot']} dropped at the retry cap")
            self.journal.append("session-end")
            self.log("session complete")
            return 0
        except Stopped as e:
            self.log(f"stopped by {e}")
            self.journal.append("stopped", signal=str(e))
            return 130
        except Exception as e:  # noqa: BLE001 - any failure ends the session and restores
            self.log(f"session aborted: {e!r}")
            self.journal.append("aborted", error=repr(e))
            return 1
        finally:
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)  # ExecStopPost covers SIGKILL
            heartbeat(self.sdir, 900, "restore")
            try:
                restored = self.q.off(token=self.token, reason="driver end")
                self.log(f"restore {'complete' if restored else 'INCOMPLETE'}")
                if restored:
                    disarm_deadman(self.host, self.prof, self.session)
            except Exception as e:  # noqa: BLE001 - ExecStopPost and the dead-man retry
                self.log(f"restore error {e!r}; ExecStopPost and the dead-man will retry")
            self.gpu_lock.release()

    def _enter(self) -> None:
        """quiet on, retried whilst it is refused for a transient reason (for example another
        session's short-lived container); nothing has been changed when it refuses."""
        waited = 0.0
        while True:
            try:
                self.q.on(lease.owner_for_unit(self.unit, self.token, self.session))
                return
            except QuietError as e:
                if waited >= self.prof["gate"]["wait_max_s"]:
                    raise SessionAbort(f"cannot enter bench mode: {e}") from e
                self.log(f"bench mode refused ({e}); retrying")
                self.host.sleep(self.prof["gate"]["poll_s"])
                waited += self.prof["gate"]["poll_s"]

    def _swappiness(self) -> None:
        """With session.swappiness, lower vm.swappiness for the session (swap regrows at the
        default 60 and contaminates later rounds). Restored with bench mode. Fails closed."""
        v = self.plan["session"]["swappiness"]
        if v is None:
            return
        try:
            self.q.set_swappiness(self.token, int(v))
        except QuietError as e:
            raise SessionAbort(f"swappiness unavailable: {e}") from e

    def _manifest(self) -> None:
        st = self.q.state() or {}
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        g = probe.gpu(self.host)
        self.vram_ref = g.get("memory_free")
        rec = {
            "at": utcnow(), "session": self.session, "plan_sha256": self.plan["_sha256"],
            "seed": self.plan["session"]["seed"], "design": self.plan["session"]["design"],
            "purpose": self.plan["session"]["purpose"],
            "software": identity.software(self.host, self.prof, repo),
            "platform": probe.platform(self.host), "gpu": g,
            # The power limits and Dynamic Boost state the session ran with.
            "gpu_power": identity.gpu_power(self.host),
            "vram_free_reference_mib": self.vram_ref,
            "quiet": {"containers_stopped": len([c for c in st.get("containers", [])
                                                 if c["stopped"]]),
                      **Quiet.unit_counts({"units": st.get("units", [])}),
                      "containers": [c["name"] for c in st.get("containers", [])],
                      "units": [u["unit"] for u in st.get("units", [])]},
            "live_services": sorted(cgroups.live_cgroups(self.host, self.prof)),
            "live_identity": identity.live_identity(self.host, self.prof),
            "memory": probe.meminfo(self.host),
            "swap_reset": self.swap.start_rec,
            # Environment each configuration's workload runs with (paths such as
            # LD_LIBRARY_PATH; private, never published).
            "workload_env": {cid: dict(c["params"]["env"]) for cid, c in self.cfgs.items()
                             if isinstance(c["params"].get("env"), dict)},
        }
        # A resumed session appends a new manifest record rather than replacing one.
        self.journal.append("manifest", **rec)

    def _maybe_rebaseline(self, slot: dict) -> None:
        """Before a slot: replace a baseline that has aged past its limit (or left this
        boot) mid-session, and start each round with a fresh one if the profile asks."""
        if self.baseline is None:
            return
        new_round = self.prof["thermal"]["rebaseline_each_round"] and \
            self.baseline_round is not None and slot["round"] != self.baseline_round
        if new_round:
            self._ensure_baseline(force="new round", round_=slot["round"])
            return
        _, why = thermal.usable_baseline(self.host, self.prof, thermal.baseline_path(self.prof),
                                         session=self.session)
        if why != "ok":
            self._ensure_baseline(force=why, round_=slot["round"])

    def _first_baseline(self) -> dict | None:
        """The session's first adopted baseline, from the journal (so a resume compares
        against it too). Only one this session measured counts."""
        return next((r for r in self.journal.records()
                     if r["kind"] == "baseline" and r.get("cpu") is not None
                     and r.get("session") == self.session), None)

    def _ensure_baseline(self, force: str | None = None, round_: int | None = None,
                         cooled: bool = False) -> None:
        """The one path to a baseline: at the start, on resume, when it ages, per round and
        after a cool-down timeout. Unless `cooled`, a re-baseline first cools down against
        the current baseline. Nothing warmer than the session's first baseline by more than
        the margin is adopted; that is retried after a wait, then ends the session."""
        self.baseline_round = round_ if round_ is not None else self.baseline_round
        if not self.plan["session"]["thermal"]:
            self.baseline = None
            self.journal.append("baseline", skipped="test session: thermal = false")
            self.log("thermal control skipped (test session)")
            return
        th = self.prof["thermal"]
        path = thermal.baseline_path(self.prof)
        first = self._first_baseline()
        if force:
            b, why = None, force
            self.log(f"re-baselining mid-session ({force})")
        else:
            b, why = thermal.usable_baseline(self.host, self.prof, path, session=self.session)
            warm = self._warmer(first, b) if b else None
            if warm:
                b, why = None, f"stored baseline: {warm}"
        reason = why
        if b is None and self.baseline is not None and not cooled:
            # Idle means idle: cool down against the current baseline (and keep the
            # minimum gap after the last measurement) before measuring a new one.
            heartbeat(self.sdir, th["timeout_s"] + 600, "cool-down")
            cool = thermal.cooldown(self.host, self.prof, self.baseline, self.last_end,
                                    log=self.log)
            if cool["result"] == "sensor-missing":
                raise SessionAbort(f"sensors missing before re-baselining: {cool['reason']}")
        give_up = self.host.monotonic() + th["warmer_max_s"]
        while b is None:
            rec = None
            for attempt in range(3 if force else 2):
                self.log(f"baseline needed ({why})")
                heartbeat(self.sdir, th["baseline_min_s"] * 2 + 600, "baseline")
                rec = thermal.baseline(self.host, self.prof, path, log=self.log,
                                       session=self.session)
                if rec["valid"]:
                    break
                why = rec["reasons"]
            if not rec or not rec["valid"]:
                raise SessionAbort(f"no valid idle baseline: {why}")
            warm = self._warmer(first, rec)
            if not warm:
                b = rec
                break
            # Never leave it on disk as valid: a later session would pick it up.
            rec.update(valid=False, reasons=list(rec.get("reasons") or []) + [warm])
            write_json_atomic(path, rec)
            self.journal.append("baseline-rejected", cpu=rec.get("cpu"), gpu=rec.get("gpu"),
                                why=warm)
            if self.host.monotonic() + th["warmer_retry_s"] > give_up:
                raise SessionAbort(f"new baseline {warm}; it did not come back within the "
                                   f"margin in {th['warmer_max_s']} s")
            self.log(f"baseline rejected ({warm}); measuring again in "
                     f"{th['warmer_retry_s']} s")
            heartbeat(self.sdir, th["warmer_retry_s"] + th["baseline_min_s"] * 2 + 600,
                      "waiting for the room to cool")
            self.host.sleep(th["warmer_retry_s"])
            why = "retry after a warmer baseline"
        self.baseline = b
        # Provenance: which session measured it and when (only this session's are used).
        self.journal.append("baseline", cpu=b["cpu"], gpu=b["gpu"], fan=b.get("fan"),
                            at=b["at"], at_epoch=b.get("at_epoch"), session=b.get("session"),
                            boot_id=b.get("boot_id"),
                            why=reason if reason != "ok" else None,
                            slopes=[b.get("cpu_slope_per_min"), b.get("gpu_slope_per_min")])

    def _warmer(self, old: dict | None, new: dict) -> str | None:
        """Why a baseline is warmer than the session's first baseline by more than the
        margin (the machine or the room did not get back to its idle), else None."""
        if old is None:
            return None
        m = self.prof["thermal"]["margin_c"]
        for k in ("cpu", "gpu"):
            if old.get(k) is not None and new.get(k) is not None and new[k] > old[k] + m:
                return f"{k.upper()} {new[k]} C is warmer than the session's first baseline " \
                    f"{old[k]} C by more than {m} C"
        return None

    def _schedule(self) -> Schedule:
        recs = self.journal.records()
        sched = Schedule(recs)
        if sched.session is None:
            s = self.plan["session"]
            order = plan_mod.order(list(self.cfgs), int(s["rounds"]), int(s["seed"]),
                                   s["design"])
            sched.apply(self.journal.append("session", order=initial_order(order),
                                            seed=s["seed"], design=s["design"]))
        else:
            self.plan["session"]["seed"] = sched.session["seed"]  # a resume keeps its order
        for o in sched.interrupted():
            self.log(f"slot {o['slot']} was interrupted; closing it")
            sched.apply(self.journal.append("end", slot=o["slot"], status="interrupted",
                                            reasons=["driver ended mid-iteration"]))
            slot = next(s for s in sched.slots if s["slot"] == o["slot"])
            cap = self.plan["session"]["retry_cap"]
            rep = sched.replacement(slot, cap if cap is not None
                                    else self.prof["contamination"]["retry_cap"])
            if rep:
                sched.apply(self.journal.append("requeue", slot=o["slot"], new=rep))
        for cid, cfg in self.cfgs.items():
            fpath = os.path.join(self.sdir, f"frozen-{cid}.json")
            frozen = read_json(fpath)
            if frozen is None:
                frozen = make(self.host, self.prof, cfg, {"log": self.log}).prepare()
                write_json_new(fpath, frozen)
            self.frozen[cid] = frozen
        # Hash models and binaries now, before the first cool-down, never inside a slot
        # (kept in the session, so a resume hashes only what changed).
        heartbeat(self.sdir, 3600, "hashing")
        for cfg in self.cfgs.values():
            make(self.host, self.prof, cfg, {"log": self.log, "sdir": self.sdir}).prehash()
        return sched

    def _slot(self, slot: dict) -> dict:
        cfg = self.cfgs[slot["config"]]
        s = self.plan["session"]
        heartbeat(self.sdir, self.prof["thermal"]["timeout_s"] + self.prof["gate"]["wait_max_s"]
                  + s["iteration_budget_s"] + 600, f"slot {slot['slot']}")
        self.log(f"slot {slot['slot']}: round {slot['round']} {cfg['id']} (try {slot['try']})")
        drift = self.q.reconcile(self.token)
        if drift:
            self.log(f"reconciled before the iteration: {drift}")
        self.q.set_toggles(self.token, {k: v for k, v in cfg["toggles"].items()})

        if self.baseline is None:
            cool = {"result": "skipped", "reason": "test session"}
        else:
            cool = thermal.cooldown(self.host, self.prof, self.baseline, self.last_end,
                                    log=self.log)
        if cool["result"] == "sensor-missing":
            raise SessionAbort(f"sensors missing during cool-down: {cool['reason']}")
        if cool["result"] == "timeout":
            self.log("cool-down timed out; re-baselining")
            self.last_end = self.host.now()
            # The timed-out cool-down was the idle wait; the same guarded path follows.
            self._ensure_baseline(force="cool-down timed out", cooled=True)
            return {"status": "cool-timeout", "reasons": [cool["reason"]], "cool": cool}

        g = gate.wait_for(self.host, self.prof, self.q, self.token, self.session,
                          s["gate_duration_s"], self.vram_ref, log=self.log)
        if g["verdict"] == gate.ABORT:
            raise SessionAbort("gate: " + "; ".join(g["reasons"]))
        if g["verdict"] == gate.WAIT:
            return {"status": "gate-timeout", "reasons": g["reasons"]}

        idir = exclusive_dir(os.path.join(self.sdir, "iterations"), f"slot{slot['slot']:03d}")
        self.journal.append("start", slot=slot["slot"], dir=os.path.basename(idir),
                            config=cfg["id"], round=slot["round"], attempt=slot["try"])
        heartbeat(self.sdir, s["iteration_budget_s"], f"slot {slot['slot']} measuring")
        w = make(self.host, self.prof, cfg, {
            "log": self.log, "frozen": self.frozen[cfg["id"]], "slot": slot["slot"],
            "sdir": self.sdir,
            "unit_base": self.names["base"], "driver_unit": self.unit})
        result: dict = {"slot": slot, "config": cfg["id"], "workload": cfg["workload"],
                        "params": cfg["params"], "toggles": cfg["toggles"],
                        "frozen": self.frozen[cfg["id"]], "cool": cool, "gate": g,
                        "swap_check": self.swap.slot_rec,
                        "baseline": None if self.baseline is None else {
                            k: self.baseline.get(k)
                            for k in ("session", "at", "at_epoch", "cpu", "gpu", "fan")}}
        sampler = None
        try:
            result["identity"] = w.identity()
            # Set only once the slot launches: a gate or cool-down timeout keeps the facts
            # of the slot before.
            self.prev_slot = {"swap_pages": None, "first_launch": cfg["id"] not in self.launched}
            self.launched.add(cfg["id"])
            sw_launch = probe.swap_pages(self.host)
            result["launch"] = w.start(idir)
            w.warmup(int(s["warmup"]))
            live = cgroups.live_cgroups(self.host, self.prof)
            result["snapshot_before"] = probe.snapshot(self.host, self.prof)
            tb, lb = probe.timers(self.host), cgroups.cgroup_cpu(self.host, live)
            win = Window(self.host, self.prof, self.session, self.unit, self.sdir, live).open()
            samples_path = os.path.join(idir, "samples.jsonl")
            sampler = Sampler(self.host, self.prof, samples_path, pid_fn=w.pid).start()
            e0 = energy.reading(self.host, self.q)
            t0 = self.host.monotonic()
            m = w.measure()
            result["measure_s"] = self.host.monotonic() - t0
            e1 = energy.reading(self.host, self.q)
            win.close()
            sampler.stop()
            la, ta = cgroups.cgroup_cpu(self.host, live), probe.timers(self.host)
            result["snapshot_after"] = probe.snapshot(self.host, self.prof)
            result.update(m)
            result["energy"] = energy.window(e0, e1)
            smp = read_jsonl(samples_path)
            result["energy"]["gpu_j_sampled"] = energy.sampled_gpu_j(smp, e0["t"], e1["t"])
            result["energy"]["gpu_sampled_phase_j"] = energy.sampled_gpu_phases(
                smp, m.get("requests") or [])
            if s["require_cpu_energy"] and result["energy"]["cpu_package_j"] is None:
                raise WorkloadError("CPU energy required but unavailable for this iteration")
            window = win.judged(result["measure_s"])
            self.prev_slot["swap_pages"] = window["swap_pages"]
            gpu = gpu_window(smp, win.p1, win.own, win.live_paths)
            window["throttle"] = probe.throttle_judged(gpu["bits"])
            result["window"] = win.record(window, gpu, sw_launch)
            reasons = judge(self.prof, lb, la, self.q.check(), tb, ta,
                            probe.ollama_loaded(self.host, self.prof["live"]["ollama_url"]),
                            sorted(set(gpu["foreign"])), window)
            result["live_cpu_s"] = {k: (None if la.get(k) is None or lb.get(k) is None
                                        else round(la[k] - lb[k], 3)) for k in la}
            result["samples"] = sampler.count
            status = CLEAN if not reasons else "contaminated"
        except (WorkloadError, OSError, ValueError, KeyError, TypeError) as e:
            reasons, status = [f"workload error: {e!r}"], "failed"
        finally:
            if sampler:
                sampler.stop()
            w.stop()
            self.last_end = self.host.now()
        result.update(status=status, reasons=reasons, ended=utcnow())
        write_json_new(os.path.join(idir, "result.json"), result)
        self.log(f"slot {slot['slot']}: {status} {reasons if reasons else ''}")
        return {"status": status, "reasons": reasons, "dir": os.path.basename(idir)}
