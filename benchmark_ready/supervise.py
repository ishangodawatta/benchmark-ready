"""Supervision of a session from outside the driver's process tree, so the machine is
restored whatever happens to the driver.

`launch` starts the driver as a transient systemd --user service whose ExecStopPost runs
`quiet off` with the session's token, so restore happens after any exit of the driver:
normal end, exception, SIGINT, SIGHUP, SIGTERM or SIGKILL of the driver. A SIGKILL of the
whole unit (`systemctl kill`, default `--kill-whom=all`) kills ExecStopPost too; the
dead-man restores then. The driver also arms a dead-man
timer (a separate transient unit) that restores if the driver stops renewing its
per-iteration deadline or disappears; manual bench mode (`quiet on --max`) arms one that
restores after the maximum duration or once the owner process has gone. `recover` covers a
reboot (run by a boot-time user unit).

A lease (`bench with`, `bench prepare`) runs as its own transient unit, launched here with
the same ExecStopPost and a RuntimeMaxSec of its maximum duration; it arms the same
manual dead-man timer, which knows about leases (`manual_deadman`). `finish_lease` is the
one way a lease ends: stop its units, restore, write the restore record, mark it ended.
"""
from __future__ import annotations

import fcntl
import os
import re
import resource
import shlex
import shutil
import signal
import sys
import time

from . import lease, leasefile, probe, record
from .errors import SessionAbort
from .hostio import Host
from .profile import has_docker
from .quiet import Quiet
from .store import ensure_private_dir, read_json, utcnow, write_json_atomic


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_PY = os.path.join(REPO, "bench.py")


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
                       deadline: float, token_on_argv: bool = True) -> None:
    """Manual bench mode: every minute, restore if the owner process has gone or the
    maximum duration has passed. A lease's timer names only its session
    (token_on_argv=False); the dead-man reads the token from the lease folder."""
    n = unit_names(prof, session)
    argv = ["systemd-run", "--user", f"--unit={n['deadman']}", "--quiet",
            "--on-active=60", "--on-unit-active=60", "--timer-property=AccuracySec=5s",
            *_py(profile_path), "deadman-manual",
            *(["--token", token] if token_on_argv else []), "--session", session,
            "--deadline", str(int(deadline))]
    r = host.run(argv, timeout=60)
    if not r.ok:
        raise SessionAbort(f"cannot arm the dead-man timer: {r.err.strip()}")


def manual_deadman(host: Host, prof: dict, token: str, session: str, deadline: float,
                   log=print) -> int:
    rec = leasefile.load(prof, session)
    if rec is not None and rec.get("token") == token:
        try:
            return _lease_deadman(host, prof, rec, deadline, log)
        finally:
            try:
                account_deadman_cpu(rec["dir"])
            except OSError as e:
                log(f"dead-man: cannot record its CPU time: {e}")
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


def _lease_deadman(host: Host, prof: dict, rec: dict, deadline: float, log) -> int:
    """The lease's second line of defence, every minute: end it once the maximum duration
    has passed, its unit has gone, no token call came within `--idle`, or the owner
    process of a manual lease has gone. Ending stops the lease unit (its ExecStopPost
    restores) and then restores here if anything is left."""
    token, session = rec["token"], rec["session"]
    st = Quiet(host, prof, log).state()
    held = st is not None and st["owner"].get("token") == token
    if rec.get("ended_at") and not held:
        log("dead-man: lease over and restored; disarming")
        disarm_deadman(host, prof, session)
        return 0
    why = lease_end_reason(host, rec, deadline)
    if why is None:
        return 0
    log(f"dead-man: {why}; ending lease {session}")
    if leasefile.unit_active(host, rec["unit"]):
        host.run(["systemctl", "--user", "stop", rec["unit"]],
                 timeout=int(prof["containers"]["health_wait_s"]) + 900)
    rec = leasefile.load(prof, session) or rec
    if rec.get("ended_at") and rec.get("restored") and Quiet(host, prof).state() is None:
        disarm_deadman(host, prof, session)
        return 0
    return 0 if finish_lease(host, prof, rec, f"dead-man: {why}", log=log) else 1


def lease_end_reason(host: Host, rec: dict, deadline: float | None = None,
                     check_unit: bool = True) -> str | None:
    """Why a lease must end now, or None. The lease unit itself passes check_unit=False."""
    deadline = float(rec["deadline"]) if deadline is None else deadline
    if host.now() >= deadline:
        return "maximum duration passed"
    if check_unit and not leasefile.unit_active(host, rec["unit"]):
        return "lease unit gone"
    # --idle counts only once the lease is held: preparation (baseline, cool-down, gate)
    # can outlast it, and nothing is expected of the owner until then.
    if rec.get("idle_s") and rec.get("running_epoch") is not None and \
            leasefile.idle_for(host, rec) > float(rec["idle_s"]):
        return f"no token call for {rec['idle_s']} s (--idle)"
    if rec.get("owner_pid") and probe.proc_starttime(host, int(rec["owner_pid"])) != \
            rec.get("owner_starttime"):
        return "owner process gone"
    return None


# Leases --------------------------------------------------------------------------------------
# The only variables passed to a lease's units by name (`--setenv=NAME`): none is secret.
# Anything else a project needs is listed in the profile's `lease.pass_env` and goes, with
# the token, to the lease's 0600 env file, which `lease-run` and `lease-exec` read at start.
ENV_ALLOW = ("PATH", "HOME", "LANG", "TZ", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
ENV_FILE = "env.json"


def env_names(env: dict[str, str]) -> list[str]:
    """The allowlisted names present in the caller's environment."""
    return [n for n in ENV_ALLOW if n in env]


def write_env_file(prof: dict, rec: dict, env: dict[str, str]) -> None:
    """The token and the profile's `lease.pass_env` variables, mode 0600."""
    data = {n: env[n] for n in prof["lease"]["pass_env"] if n in env}
    data.update(BENCH_TOKEN=rec["token"], BENCH_SESSION=rec["session"],
                BENCH_LEASE_DIR=rec["dir"])
    write_json_atomic(os.path.join(rec["dir"], ENV_FILE), data)


def read_env_file(rec: dict) -> dict[str, str]:
    return {str(k): str(v) for k, v in
            (read_json(os.path.join(rec["dir"], ENV_FILE), {}) or {}).items()}


def launch_lease(host: Host, prof: dict, profile_path: str | None, rec: dict,
                 names: list[str]) -> None:
    """Start the lease's own unit: `lease-run` prepares, then runs the command (`with`) or
    keeps the lease (`prepare`). ExecStopPost restores after any end, a SIGKILL of the
    main process included; after a SIGKILL of the whole unit (which kills ExecStopPost
    too) the dead-man restores. RuntimeMaxSec is the hard cap."""
    py = _py(profile_path)
    stop_post = shlex.join(py + ["quiet", "off", "--session", rec["session"], "--reason",
                                 "stop-post"])
    argv = ["systemd-run", "--user", f"--unit={rec['unit']}", "--collect", "--quiet",
            "-p", f"ExecStopPost={stop_post}", "-p", f"RuntimeMaxSec={int(rec['max_s'])}",
            "-p", f"TimeoutStopSec={int(prof['containers']['health_wait_s']) + 600}",
            *([f"--working-directory={rec['cwd']}"] if rec.get("cwd") else []),
            *[f"--setenv={n}" for n in names],
            *py, "lease-run", "--session", rec["session"]]
    r = host.run(argv, timeout=60)
    if not r.ok:
        raise SessionAbort(f"systemd-run failed: {r.err.strip()}")


def launch_child(host: Host, prof: dict, rec: dict, unit: str, kind: str, argv: list[str],
                 cwd: str | None = None, names: list[str] = (), env: dict | None = None):
    """Start a unit under the lease (exec, window sampler, baseline): bound to the lease
    unit, so it stops when the lease ends, and named under the lease's marker, so its
    processes are the benchmark's own. Recorded before it starts."""
    leasefile.add_unit(rec, unit, kind)
    cmd = ["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet",
           "-p", f"BindsTo={rec['unit']}", "-p", f"After={rec['unit']}",
           *([f"--working-directory={cwd}"] if cwd else []),
           *[f"--setenv={n}" for n in names], "--", *argv]
    return host.run(cmd, timeout=60, env=env)


def lease_python(profile_path: str | None) -> list[str]:
    return _py(profile_path)


def finish_lease(host: Host, prof: dict, rec: dict, reason: str,
                 result: dict | None = None, log=print) -> bool:
    """End a lease: stop the units started under it, restore the machine (needs only the
    lease's token), write the restore record and mark the lease ended. Safe to repeat;
    the first end reason is kept. True when the machine is restored."""
    rec = leasefile.load(prof, rec["session"]) or rec
    q = Quiet(host, prof, log)
    st = q.state()
    held = st is not None and st["owner"].get("token") == rec["token"]
    if rec.get("ended_at") and rec.get("restored") and not held:
        # Already finished (the lease unit itself, before its ExecStopPost): keep its record.
        leasefile.release_claim(prof, rec["session"])
        disarm_deadman(host, prof, rec["session"])
        return True
    for u in reversed(leasefile.units(rec)):
        host.run(["systemctl", "--user", "stop", u["unit"]], timeout=120)
    before = st if held else None
    try:
        # Only this lease's bench mode: another session's state is never touched here.
        restored = True if st is not None and before is None else \
            q.off(token=rec["token"], reason=reason)
    except Exception as e:  # noqa: BLE001 - recorded; ExecStopPost and the dead-man retry
        log(f"lease {rec['session']}: restore error {e!r}")
        restored = False
    if not rec.get("ended_at"):
        rec.update(ended_at=utcnow(), ended_epoch=host.now(), end_reason=reason,
                   phase="ended")
        if result is not None:
            rec["result"] = result
    rec["restored"] = restored
    leasefile.save(rec)
    leasefile.release_claim(prof, rec["session"])
    try:
        r = record.build(host, prof, "restore", state=before, lease=rec,
                         baseline=read_json(os.path.join(rec["dir"], "baseline.json")),
                         profile_path=rec.get("profile_path"), repo=REPO,
                         restore=q.lease_restore(rec["session"]))
        record.write(os.path.join(rec["dir"], "record-restore.json"), r)
    except Exception as e:  # noqa: BLE001 - a record never stops a restore
        log(f"lease {rec['session']}: cannot write the restore record: {e!r}")
    if restored:
        disarm_deadman(host, prof, rec["session"])
    log(f"lease {rec['session']} ended ({reason}); restore "
        f"{'complete' if restored else 'INCOMPLETE'}")
    return restored


def disarm_deadman(host: Host, prof: dict, session: str) -> None:
    host.run(["systemctl", "--user", "stop", f"{unit_names(prof, session)['deadman']}.timer"])


DEADMAN_CPU = "deadman-cpu.json"


def own_cpu_s() -> float:
    """CPU time of this process and its waited-for children (systemctl, sudo, nvidia-smi)."""
    ru = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(r.ru_utime + r.ru_stime for r in ru)


def account_deadman_cpu(sdir: str, cpu_s: float | None = None) -> None:
    """Add this process's CPU time (and its waited-for children's, such as systemctl) to
    the session's dead-man total. Each run exits within seconds and its cgroup goes with
    it, so a run that ends inside a measured window cannot be read from its cgroup at the
    end; the driver subtracts the growth of this total from the foreign CPU instead. A run
    still alive at either end of the window is its own cgroup, as before, and records
    itself only when it exits; the error is at most part of one run, towards leniency."""
    cpu = own_cpu_s() if cpu_s is None else max(0.0, cpu_s)
    path = os.path.join(sdir, DEADMAN_CPU)
    # The dead-man and the window commands may add at the same moment: lock the update.
    fd = os.open(path + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        rec = read_json(path, {"cpu_s": 0.0, "runs": 0})
        write_json_atomic(path, {"cpu_s": round(float(rec.get("cpu_s", 0.0)) + cpu, 6),
                                 "runs": int(rec.get("runs", 0)) + 1})
    finally:
        os.close(fd)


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
        while has_docker(prof) and not host.run(["docker", "info"], timeout=20).ok:
            if host.monotonic() >= deadline:
                log("recover: docker still unavailable; restoring what can be")
                break
            host.sleep(3)
        try:
            rc = 0 if q.off(reason="boot recovery") else 1
        except lease.LeaseError as e:
            log(f"recover: {e}; left alone")
            return 0
    for rec in leasefile.all_leases(prof):
        if not rec.get("ended_at") and not leasefile.unit_active(host, rec.get("unit")):
            if not finish_lease(host, prof, rec, "boot recovery", log=log):
                rc = 1
    # Brightness and volume need a graphical session: wait for the owner to log in.
    deadline = host.monotonic() + rp["display_wait_s"]
    while not q.apply_pending_display():
        if host.monotonic() >= deadline:
            log("recover: no graphical session yet; display stays pending "
                "(applied by the next quiet off or quiet on)")
            break
        host.sleep(rp["poll_s"])
    return rc
