"""Supervision of a session from outside the driver's process tree, so the machine is
restored whatever happens to the driver.

`launch` starts the driver as a transient systemd --user service whose ExecStopPost runs
`quiet off` with the session's token, so restore happens after any exit of the driver:
normal end, exception, SIGINT, SIGHUP, SIGTERM or SIGKILL. The driver also arms a dead-man
timer (a separate transient unit) that restores if the driver stops renewing its
per-iteration deadline or disappears; manual bench mode (`quiet on --max`) arms one that
restores after the maximum duration or once the owner process has gone. `recover` covers a
reboot (run by a boot-time user unit).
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

from . import lease, probe
from .errors import SessionAbort
from .hostio import Host
from .quiet import Quiet
from .store import ensure_private_dir, read_json, utcnow, write_json_atomic


BENCH_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "bench.py")


def _py(profile_path: str | None) -> list[str]:
    argv = [sys.executable, "-I", BENCH_PY]
    return argv + (["--profile", os.path.abspath(profile_path)] if profile_path else [])


def unit_names(prof: dict, session: str) -> dict:
    base = f"{prof['units']['prefix']}-{session}"
    return {"base": base, "driver": f"{base}.service", "deadman": f"{base}-deadman"}


# Launch ---------------------------------------------------------------------------------------
def launch(host: Host, prof: dict, profile_path: str | None, plan_path: str,
           resume: str | None = None, log=print) -> dict:
    # Imported here: the restore paths in this module (deadman, recover) must not load
    # plan or workload code.
    from . import plan as plan_mod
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
