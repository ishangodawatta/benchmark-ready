"""driver: the plan, ordering, journal, retries, contamination rule and manifest.

`launch` starts the driver as a transient systemd --user service whose ExecStopPost runs
`quiet off` with the session's token, so restore happens after any exit of the driver:
normal end, exception, SIGINT, SIGHUP, SIGTERM or SIGKILL. The driver also arms a dead-man
timer (a separate transient unit) that restores if the driver stops renewing its
per-iteration deadline or disappears, and a boot-time user unit covers reboots.
"""
from __future__ import annotations

import os
import re
import resource
import shlex
import shutil
import signal
import sys
import time

from . import cgroups, energy, gate, identity, lease, probe, thermal
from . import plan as plan_mod
from .hostio import Host
from .journal import CLEAN, Journal, Schedule, initial_order
from .quiet import Quiet, QuietError
from .sampler import Sampler
from .store import (
    ensure_private_dir,
    exclusive_dir,
    read_json,
    read_jsonl,
    utcnow,
    write_json_atomic,
    write_json_new,
)
from .workloads import WorkloadError, make

BENCH_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "bench.py")


class SessionAbort(RuntimeError):
    pass


class Stopped(BaseException):
    """Raised from a signal handler so cleanup runs."""


def _py(profile_path: str | None) -> list[str]:
    argv = [sys.executable, "-I", BENCH_PY]
    return argv + (["--profile", os.path.abspath(profile_path)] if profile_path else [])


def unit_names(prof: dict, session: str) -> dict:
    base = f"{prof['units']['prefix']}-{session}"
    return {"base": base, "driver": f"{base}.service", "deadman": f"{base}-deadman"}


# Launch ---------------------------------------------------------------------------------------
def launch(host: Host, prof: dict, profile_path: str | None, plan_path: str,
           resume: str | None = None, log=print) -> dict:
    st = Quiet(host, prof).state()
    if st is not None:
        ok, why = lease.authorise(host, st, None, False)
        raise SystemExit(f"bench mode is already on ({why if not ok else 'stale: run quiet off'})")
    if resume:
        sdir = os.path.join(prof["paths"]["results_dir"], resume)
        if not os.path.isdir(sdir):
            raise SystemExit(f"no session {resume}")
        session = resume
    else:
        p = plan_mod.load(plan_path)
        name = re.sub(r"[^A-Za-z0-9_.-]", "-", p["session"]["name"])[:40]
        session = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{name}"
        ensure_private_dir(prof["paths"]["results_dir"])
        sdir = os.path.join(prof["paths"]["results_dir"], session)
        os.mkdir(sdir, 0o700)
        shutil.copyfile(plan_path, os.path.join(sdir, "plan.toml"))
        os.chmod(os.path.join(sdir, "plan.toml"), 0o600)
    token = lease.new_token()
    names = unit_names(prof, session)
    py = _py(profile_path)
    stop_post = shlex.join(py + ["quiet", "off", "--token", token, "--reason", "stop-post"])
    budget = int(plan_mod.load(os.path.join(sdir, "plan.toml"))["session"].get("max_s", 86400))
    argv = ["systemd-run", "--user", f"--unit={names['driver']}", "--collect", "--quiet",
            "-p", f"ExecStopPost={stop_post}", "-p", f"RuntimeMaxSec={budget}",
            # The restore in ExecStopPost waits for container health, so allow for it plus
            # stopping the driver and starting the containers.
            "-p", f"TimeoutStopSec={int(prof['containers']['health_wait_s']) + 600}",
            "-p", "KillMode=mixed",
            *py, "drive", "--session-dir", sdir, "--token", token, "--unit",
            names["driver"]]
    r = host.run(argv, timeout=60)
    if not r.ok:
        raise SystemExit(f"systemd-run failed: {r.err.strip()}")
    log(f"session {session} started as {names['driver']}; results in {sdir}")
    return {"session": session, "dir": sdir, "unit": names["driver"]}


def follow(host: Host, unit: str, log=print) -> int:
    """Show the driver's log; Ctrl-C or a closed terminal stops the run (and restores)."""
    def stop(*_):
        log(f"stopping {unit}; restore runs in its ExecStopPost")
        host.run(["systemctl", "--user", "stop", unit], timeout=300)
        raise SystemExit(130)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, stop)
    signal.signal(signal.SIGTERM, stop)
    p = host.popen(["journalctl", "--user", "-f", "-o", "cat", "-u", unit])
    while True:
        line = p.stdout.readline()
        if line:
            sys.stdout.write(line)
            sys.stdout.flush()
        st = probe.unit_state(host, unit)["ActiveState"]
        if not line and st not in ("active", "activating", "deactivating"):
            p.terminate()
            return 0


# Dead-man ----------------------------------------------------------------------------------
def heartbeat(sdir: str, deadline_s: float, what: str) -> None:
    write_json_atomic(os.path.join(sdir, "heartbeat.json"),
                      {"deadline": time.time() + deadline_s, "what": what, "pid": os.getpid(),
                       "at": utcnow()})


def arm_deadman(host: Host, prof: dict, profile_path, sdir: str, token: str,
                session: str) -> None:
    n = unit_names(prof, session)
    if probe.unit_state(host, f"{n['deadman']}.timer")["ActiveState"] == "active":
        return
    argv = ["systemd-run", "--user", f"--unit={n['deadman']}", "--quiet",
            "--on-active=60", "--on-unit-active=60", "--timer-property=AccuracySec=5s",
            *_py(profile_path), "deadman", "--session-dir", sdir, "--token", token,
            "--unit", n["driver"]]
    r = host.run(argv, timeout=60)
    if not r.ok:
        raise SessionAbort(f"cannot arm the dead-man timer: {r.err.strip()}")


def arm_manual_deadman(host: Host, prof: dict, profile_path, token: str, session: str,
                       deadline: float) -> None:
    """Manual bench mode: every minute, restore if the owner process has gone or the
    maximum duration has passed."""
    n = unit_names(prof, session)
    argv = ["systemd-run", "--user", f"--unit={n['deadman']}", "--quiet",
            "--on-active=60", "--on-unit-active=60", "--timer-property=AccuracySec=5s",
            *_py(profile_path), "deadman-manual", "--token", token, "--session", session,
            "--deadline", str(int(deadline))]
    r = host.run(argv, timeout=60)
    if not r.ok:
        raise SessionAbort(f"cannot arm the dead-man timer: {r.err.strip()}")


def manual_deadman(host: Host, prof: dict, token: str, session: str, deadline: float,
                   log=print) -> int:
    q = Quiet(host, prof, log)
    st = q.state()
    if st is None or st["owner"].get("token") != token:
        log("dead-man: manual bench mode is over; disarming")
        disarm_deadman(host, prof, session)
        return 0
    if lease.owner_alive(host, st["owner"], st.get("boot_id")) and host.now() < deadline:
        return 0
    why = "maximum duration passed" if host.now() >= deadline else "owner process gone"
    log(f"dead-man: {why}; restoring manual bench mode")
    if q.off(token=token, reason=f"dead-man: {why}"):
        disarm_deadman(host, prof, session)
        return 0
    return 1


def disarm_deadman(host: Host, prof: dict, session: str) -> None:
    host.run(["systemctl", "--user", "stop", f"{unit_names(prof, session)['deadman']}.timer"])


DEADMAN_CPU = "deadman-cpu.json"


def account_deadman_cpu(sdir: str) -> None:
    """Add this process's CPU time (and its waited-for children's, such as systemctl) to
    the session's dead-man total. Each run exits within seconds and its cgroup goes with
    it, so a run that ends inside a measured window cannot be read from its cgroup at the
    end; the driver subtracts the growth of this total from the foreign CPU instead. A run
    still alive at either end of the window is its own cgroup, as before, and records
    itself only when it exits; the error is at most part of one run, towards leniency."""
    ru = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    cpu = sum(r.ru_utime + r.ru_stime for r in ru)
    path = os.path.join(sdir, DEADMAN_CPU)
    rec = read_json(path, {"cpu_s": 0.0, "runs": 0})
    write_json_atomic(path, {"cpu_s": round(float(rec.get("cpu_s", 0.0)) + cpu, 6),
                             "runs": int(rec.get("runs", 0)) + 1})


def deadman_cpu_s(sdir: str) -> float:
    return float(read_json(os.path.join(sdir, DEADMAN_CPU), {"cpu_s": 0.0}).get("cpu_s", 0.0))


def deadman(host: Host, prof: dict, sdir: str, token: str, unit: str, log=print) -> int:
    try:
        return _deadman(host, prof, sdir, token, unit, log)
    finally:
        try:
            account_deadman_cpu(sdir)
        except OSError as e:
            log(f"dead-man: cannot record its CPU time: {e}")


def _deadman(host: Host, prof: dict, sdir: str, token: str, unit: str, log=print) -> int:
    q = Quiet(host, prof, log)
    st = q.state()
    session = os.path.basename(sdir.rstrip("/"))
    active = probe.unit_state(host, unit)["ActiveState"] in ("active", "activating",
                                                              "deactivating")
    if st is None or st["owner"].get("token") != token:
        if not active:
            log("dead-man: session over and restored; disarming")
            disarm_deadman(host, prof, session)
        return 0
    hb = read_json(os.path.join(sdir, "heartbeat.json"), {})
    if active and hb.get("deadline") and time.time() > hb["deadline"]:
        log(f"dead-man: deadline passed during {hb.get('what')}; stopping {unit}")
        host.run(["systemctl", "--user", "stop", unit], timeout=300)
        active = False
    if not active:
        tries_path = os.path.join(sdir, "deadman-tries.json")
        tries = read_json(tries_path, {"n": 0})["n"] + 1
        write_json_atomic(tries_path, {"n": tries})
        log(f"dead-man: driver gone and bench mode still on; restoring (attempt {tries})")
        if q.off(token=token, reason="dead-man"):
            disarm_deadman(host, prof, session)
        elif tries >= 60:
            log("dead-man: giving up after 60 attempts; see `quiet status`")
            disarm_deadman(host, prof, session)
            return 1
    return 0


def recover(host: Host, prof: dict, log=print) -> int:
    """Boot-time recovery: restore a bench mode whose owner is gone."""
    q = Quiet(host, prof, log)
    rc = 0
    rp = prof["recover"]
    if q.state() is None:
        log("recover: bench mode is off")
    else:
        deadline = host.monotonic() + rp["docker_wait_s"]
        while not host.run(["docker", "info"], timeout=20).ok:
            if host.monotonic() >= deadline:
                log("recover: docker still unavailable; restoring what can be")
                break
            host.sleep(3)
        try:
            rc = 0 if q.off(reason="boot recovery") else 1
        except lease.LeaseError as e:
            log(f"recover: {e}; left alone")
            return 0
    # Brightness and volume need a graphical session: wait for the owner to log in.
    deadline = host.monotonic() + rp["display_wait_s"]
    while not q.apply_pending_display():
        if host.monotonic() >= deadline:
            log("recover: no graphical session yet; display stays pending "
                "(applied by the next quiet off or quiet on)")
            break
        host.sleep(rp["poll_s"])
    return rc


# Contamination -----------------------------------------------------------------------------
def contamination(prof: dict, live_before: dict, live_after: dict, drift: list[str],
                  timers_before: list | None, timers_after: list | None,
                  ollama_after: list | None, foreign_gpu: list[str],
                  window: dict | None = None) -> list[str]:
    """Pure: why a measured iteration is not clean (empty list = clean).

    `window` describes the measured window: `activity` (cgroups.cpu_activity with new
    processes counted), `swap_pages`, `disk_bytes` and `throttle` (NVML reasons seen)."""
    c = prof["contamination"]
    ollama_unit = prof["live"]["ollama_unit"]
    reasons = []
    w = window if window is not None else {}
    secs = max(float(w.get("seconds") or 0), 1.0)
    act = w.get("activity") or {"foreign": []}
    for x in act["foreign"]:
        if x["pct"] > c["foreign_proc_cpu_pct_max"]:
            reasons.append(f"foreign process {x['comm']}({x['pid']}) used {x['cpu_s']} "
                           f"CPU-s ({x['pct']}% of a core)")
    fc = w.get("foreign_cpu_s")
    if fc is None:
        reasons.append("foreign CPU unreadable")
    else:
        rate = round(fc / secs, 3)
        if rate > c["foreign_cpu_rate_max"]:
            top = ", ".join(f"{x['comm']}({x['pid']})" for x in act["foreign"][:5])
            reasons.append(f"foreign CPU {fc} CPU-s in {secs:.0f} s ({rate} CPU-s/s, limit "
                           f"{c['foreign_cpu_rate_max']})"
                           + (f"; busiest processes: {top}" if top else
                              "; no running process to name (it exited)"))
    sw = w.get("swap_pages")
    if sw is None:
        reasons.append("swap activity unreadable")
    elif sw > c["max_swap_pages"]:
        reasons.append(f"swap: {sw} pages in or out during the run")
    db = w.get("disk_bytes")
    if db is None:
        reasons.append("disk I/O unreadable")
    else:
        db = max(0, db - (w.get("own_disk_bytes") or 0))
        if db > c["disk_mib_max"] * 2 ** 20:
            reasons.append(f"disk I/O: {db / 2 ** 20:.0f} MiB beyond the session's own during "
                           f"the run (limit {c['disk_mib_max']})")
    for name in w.get("throttle") or []:
        reasons.append(f"GPU throttled ({name}) during the run")
    for k, a in live_after.items():
        b = live_before.get(k)
        if a is None or b is None:
            reasons.append(f"live service {k}: CPU unreadable")
            continue
        limit = c["ollama_cpu_s_max"] if k == ollama_unit else c["live_cpu_s_max"]
        if a < b:  # the cgroup counter went back: the service restarted mid-run
            reasons.append(f"live service {k} restarted during the run")
        elif a - b > limit:
            reasons.append(f"live service {k} used {a - b:.2f} CPU-s (limit {limit})")
    if ollama_after:
        reasons.append(f"Ollama loaded a model during the run: {ollama_after}")
    reasons += [f"quiet state drifted: {d}" for d in drift]
    if timers_before is None or timers_after is None:
        reasons.append("timers unreadable")
    else:
        last = {(t["unit"], t["user"]): t["last"] for t in timers_before}
        own_prefix = f"{prof['units']['prefix']}-"
        for t in timers_after:
            if (t["unit"] or "").startswith(own_prefix):
                continue  # the session's own dead-man timer
            if t["last"] and t["last"] != last.get((t["unit"], t["user"])):
                reasons.append(f"timer fired: {t['unit']}")
    reasons += [f"foreign GPU process: {g}" for g in foreign_gpu]
    return reasons


def slot_swap_trigger(slot: dict, prev: dict | None, first: bool) -> str:
    """Pure: the label recorded with the swap check before `slot`. Swap is checked before
    every slot (a reset pulls pages back into RAM, so any later launch can push them out
    again); the label says why the slot was most at risk, for the audit.

    `first`: no slot has been checked yet in this driver run. `prev` describes the last slot
    this run launched (None: none yet): `swap_pages` moved in its measured window (None:
    unknown, as when the workload failed mid-window) and `first_launch` (it started its
    configuration for the first time in this run; a large model's first load pushes other
    processes' pages out, and they trickle back in during later windows)."""
    if first:
        return "first-slot"
    if slot.get("try", 0) > 0:
        return "retry"
    if prev is not None and (prev.get("swap_pages") is None or prev["swap_pages"] > 0):
        return "swap-moved"
    if prev is not None and prev.get("first_launch"):
        return "after-first-launch"
    return "every-slot"


def swap_reset_refused(rec: dict) -> bool:
    """Pure: whether a failed swap reset was refused before swap was touched, so the session
    may carry on: the driver's own refusal (Ollama holds a model or cannot be asked) or the
    root helper's memory check (`die`, exit 2, "swap-reset refused"). Anything else (sudo
    refusing, swapoff or swapon failing, a usage error) is not a clean refusal."""
    if rec.get("ok"):
        return False
    if rec.get("refused"):
        return True
    return rec.get("rc") == 2 and "swap-reset refused" in (rec.get("output") or "")


def swap_left_off(rec: dict) -> bool:
    """Pure: whether swap that was on before a reset is not on (or unknown) after it."""
    before, after = rec.get("before_swap_total_mib"), rec.get("after_swap_total_mib")
    return (before is None or before > 0) and not after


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
        self.swap_rec: dict | None = None
        self.slot_swap_rec: dict | None = None  # the check just before the current slot
        self.slot_checked = False  # a slot's swap check has run in this driver run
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
            self._swap_reset()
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
                    self._round_swap_reset(round_)
                # Before any re-baseline and the slot's cool-down and gate, so the reset's
                # I/O and CPU stay outside every measured or idle reference window.
                self._slot_swap_reset(slot)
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

    def _swap_reset(self) -> None:
        """With session.swap_reset, empty swap after the machine is quiet (most memory
        free) and before the baseline. Fails closed: no helper, no sudo, or a failed or
        refused reset ends the session."""
        self.swap_rec = None
        if not self.plan["session"]["swap_reset"]:
            return
        heartbeat(self.sdir, 900, "swap reset")
        try:
            rec = self.q.swap_reset()
        except QuietError as e:
            raise SessionAbort(f"swap reset unavailable: {e}") from e
        self.swap_rec = rec
        if not rec["ok"]:
            raise SessionAbort(f"swap reset failed: {rec['output']}")
        if swap_left_off(rec):
            raise SessionAbort(f"swap reset left swap off: {rec['output']}")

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

    def _round_swap_reset(self, round_: int) -> None:
        """With session.swap_reset_round_mib, empty swap again before a new round once more
        than that is in use. Same checks and failure as the reset at the start (Ollama must
        be empty, helper and sudo needed); any failure ends the session."""
        limit = self.plan["session"]["swap_reset_round_mib"]
        if limit is None:
            return
        used = probe.meminfo(self.host)["swap_used_mib"]
        if used is not None and used <= limit:
            self.journal.append("swap-check", round=round_, swap_used_mib=round(used, 1),
                                limit_mib=limit)
            return
        self.log(f"round {round_}: swap in use {used} MiB (limit {limit}); resetting")
        heartbeat(self.sdir, 900, "swap reset")
        try:
            rec = self.q.swap_reset()
        except QuietError as e:
            raise SessionAbort(f"swap reset before round {round_} unavailable: {e}") from e
        self.journal.append("swap-reset", round=round_, limit_mib=limit, **rec)
        if not rec["ok"]:
            raise SessionAbort(f"swap reset before round {round_} failed: {rec['output']}")
        if swap_left_off(rec):
            raise SessionAbort(f"swap reset before round {round_} left swap off: "
                               f"{rec['output']}")

    def _slot_swap_reset(self, slot: dict) -> None:
        """With session.swap_reset_slot_mib, check swap before every slot and empty it once
        more than that is in use. Each check is journalled (`swap-check` or `swap-reset`,
        with the slot, trigger label and floor) and kept for the slot's result. A reset
        refused before swap was touched (swap_reset_refused) is recorded and the session
        carries on, the contamination rule judging the slot; any other failure, or swap
        left off, ends the session through the normal restore path."""
        self.slot_swap_rec = None
        floor = self.plan["session"]["swap_reset_slot_mib"]
        if floor is None:
            return
        trigger = slot_swap_trigger(slot, self.prev_slot, not self.slot_checked)
        self.slot_checked = True
        used = probe.meminfo(self.host)["swap_used_mib"]
        ctx = {"slot": slot["slot"], "round": slot["round"], "trigger": trigger,
               "floor_mib": floor}
        if used is not None and used <= floor:
            rec = {**ctx, "swap_used_mib": round(used, 1)}
            self.journal.append("swap-check", **rec)
            self.slot_swap_rec = {"action": "check", **rec}
            return
        self.log(f"slot {slot['slot']} ({trigger}): swap in use {used} MiB (floor {floor}); "
                 "resetting")
        heartbeat(self.sdir, 900, "swap reset")
        try:
            rec = self.q.swap_reset()
        except QuietError as e:
            rec = {"ok": False, "rc": None, "output": str(e),
                   "refused": str(e).startswith("swap reset refused"),
                   "before_swap_used_mib": used, "after_swap_used_mib": None, "at": utcnow()}
        rec = {**ctx, **rec, "refused": swap_reset_refused(rec)}
        self.journal.append("swap-reset", **rec)
        self.slot_swap_rec = {"action": "reset", **rec}
        if rec["ok"] and not swap_left_off(rec):
            return
        if rec["refused"]:
            self.log(f"swap reset before slot {slot['slot']} refused; carrying on (the "
                     "contamination rule judges the slot)")
            return
        what = "left swap off" if rec["ok"] else "failed"
        raise SessionAbort(f"swap reset before slot {slot['slot']} {what}: {rec['output']}")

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
            "vram_free_reference_mib": self.vram_ref,
            "quiet": {"containers_stopped": len([c for c in st.get("containers", [])
                                                 if c["stopped"]]),
                      **Quiet.unit_counts({"units": st.get("units", [])}),
                      "containers": [c["name"] for c in st.get("containers", [])],
                      "units": [u["unit"] for u in st.get("units", [])]},
            "live_services": sorted(cgroups.live_cgroups(self.host, self.prof)),
            "live_identity": identity.live_identity(self.host, self.prof),
            "memory": probe.meminfo(self.host),
            "swap_reset": self.swap_rec,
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
                        "swap_check": self.slot_swap_rec,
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
            p0, sw0, d0 = (probe.proc_table(self.host), probe.swap_pages(self.host),
                           probe.disk_bytes(self.host))
            own = cgroups.own_marker(self.prof, self.session)
            # Totals from cgroup usage: per-process ticks and /proc/stat disagree on
            # NO_HZ_FULL kernels, and exited processes are only in their cgroup.
            own_cg0 = cgroups.own_cgroups(own, p0)
            dcg = probe.unit_cgroup(self.host, self.unit, user=True)
            if dcg:
                own_cg0.add(dcg)
            tot0 = probe.cgroup_total_s(self.host)
            dm0 = deadman_cpu_s(self.sdir)
            own0 = {cg: probe.cgroup_usage_s(self.host, cg) for cg in own_cg0}
            live0 = cgroups.cgroup_cpu(self.host, live)
            io0 = {pid: probe.proc_io(self.host, pid) for pid, p in p0.items()
                   if cgroups.is_own_cgroup(own, p["cgroup"])}
            sampler = Sampler(self.host, self.prof, os.path.join(idir, "samples.jsonl"),
                              pid_fn=w.pid).start()
            e0 = energy.reading(self.host, self.q)
            t0 = self.host.monotonic()
            m = w.measure()
            result["measure_s"] = self.host.monotonic() - t0
            e1 = energy.reading(self.host, self.q)
            p1, sw1, d1 = (probe.proc_table(self.host), probe.swap_pages(self.host),
                           probe.disk_bytes(self.host))
            tot1 = probe.cgroup_total_s(self.host)
            dm_d = round(max(0.0, deadman_cpu_s(self.sdir) - dm0), 3)
            live1 = cgroups.cgroup_cpu(self.host, live)
            own_cg = own_cg0 | cgroups.own_cgroups(own, p1)
            own_d = sum(max(0.0, (probe.cgroup_usage_s(self.host, cg) or 0.0)
                            - (own0.get(cg) or 0.0)) for cg in own_cg)
            live_d = sum(max(0.0, live1[k] - live0[k]) for k in live
                         if live0.get(k) is not None and live1.get(k) is not None)
            foreign_cpu = None if tot0 is None or tot1 is None else \
                round(max(0.0, (tot1 - tot0) - own_d - live_d - dm_d), 3)
            # Own I/O per process (/proc/PID/io): the io controller is not delegated to user
            # units, so the units' io.stat does not exist. Own processes that exit within
            # the window are missed, which errs towards contamination.
            own_r = own_w = 0
            for pid, p in p1.items():
                if not cgroups.is_own_cgroup(own, p["cgroup"]):
                    continue
                now, then = probe.proc_io(self.host, pid), io0.get(pid) or (0, 0)
                if now:
                    own_r += max(0, now[0] - then[0])
                    own_w += max(0, now[1] - then[1])
            sampler.stop()
            la, ta = cgroups.cgroup_cpu(self.host, live), probe.timers(self.host)
            result["snapshot_after"] = probe.snapshot(self.host, self.prof)
            result.update(m)
            result["energy"] = energy.window(e0, e1)
            smp = read_jsonl(os.path.join(idir, "samples.jsonl"))
            result["energy"]["gpu_j_sampled"] = energy.sampled_gpu_j(smp, e0["t"], e1["t"])
            result["energy"]["gpu_sampled_phase_j"] = energy.sampled_gpu_phases(
                smp, m.get("requests") or [])
            if s["require_cpu_energy"] and result["energy"]["cpu_package_j"] is None:
                raise WorkloadError("CPU energy required but unavailable for this iteration")
            live_paths = {v for v in live.values() if v}
            hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
            act = cgroups.cpu_activity(p0, p1, hz, max(result["measure_s"], 1e-3), own,
                                    live_paths, count_new=True)
            window = {"seconds": result["measure_s"], "activity": act,
                      "foreign_cpu_s": foreign_cpu,
                      "swap_pages": None if sw0 is None or sw1 is None else sw1 - sw0,
                      "disk_bytes": None if d0 is None or d1 is None else d1 - d0,
                      "own_disk_bytes": own_r + own_w}
            self.prev_slot["swap_pages"] = window["swap_pages"]
            foreign, seen_bits, cap_samples, gpu_samples = [], 0, 0, 0
            for line in read_jsonl(os.path.join(idir, "samples.jsonl")):
                for a in line.get("gpu_apps") or []:
                    cg = p1.get(a["pid"], {}).get("cgroup", "")
                    if not cgroups.is_own_cgroup(own, cg) and \
                            not cgroups.in_cgroups(cg, live_paths):
                        foreign.append(f"{a['name']}({a['pid']})")
                bits = probe.clock_event_bits(
                    (line.get("gpu") or {}).get("clocks_event_reasons_active"))
                if bits is not None:
                    gpu_samples += 1
                    seen_bits |= bits
                    cap_samples += probe.has_sw_power_cap(bits)
            window["throttle"] = probe.throttle_judged(seen_bits)
            result["window"] = {"foreign_cpu_s": foreign_cpu,
                                "own_cpu_s_cgroup": round(own_d, 3),
                                "deadman_cpu_s": dm_d,
                                "own_cgroups": sorted(own_cg),
                                "process_foreign_cpu_s": act["foreign_cpu_s"],
                                "foreign": act["foreign"][:20],
                                "kernel_cpu_s": round(act["kernel_ticks"] / hz, 3),
                                "own_cpu_s": round(act["own_ticks"] / hz, 3),
                                "swap_pages": window["swap_pages"],
                                # from just before the launch: a load's swap-out, outside
                                # the window and not judged, but on record
                                "swap_pages_since_launch": None if sw_launch is None or
                                sw1 is None else sw1 - sw_launch,
                                "disk_bytes": window["disk_bytes"],
                                "own_read_bytes": own_r, "own_write_bytes": own_w,
                                "gpu_clock_event_bits": hex(seen_bits),
                                "sw_power_cap_fraction": round(cap_samples / gpu_samples, 3)
                                if gpu_samples else None}
            reasons = contamination(self.prof, lb, la, self.q.check(), tb, ta,
                                    probe.ollama_loaded(self.host,
                                                        self.prof["live"]["ollama_url"]),
                                    sorted(set(foreign)), window)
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
