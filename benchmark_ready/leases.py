"""Leases: one project's benchmark holds the machine, from preparation to restore.

`bench with ... -- CMD` (and `bench prepare` for manual use) starts the lease's own
transient unit (`supervise.launch_lease`), whose ExecStopPost restores and whose
RuntimeMaxSec is the hard cap. Inside it, `run` arms the dead-man timer, takes the GPU
lock, turns bench mode on, applies the toggles, writes the prepare record, measures the
lease's own idle baseline, cools down and gates; then it runs the command with
BENCH_TOKEN exported (or, for `prepare`, keeps the lease until its owner process goes or no
token call comes within `--idle`). However the unit ends, `supervise.finish_lease` stops the
lease's units, restores and writes the restore record.

Between iterations the benchmark calls the token commands: `ready` (cool-down and gate,
the baseline's life-cycle, optional swap reset), `window open` and `window close` (the
measured window, judged by the driver's own `Window`, sampler, energy reading and `judge`),
`exec` (an extra own process, bound to the lease) and `record`. Each fails with exit 5 once
the lease is lost. Front ends never block for more than a few minutes unless asked to
(`--follow`, `--wait`); `bench status` shows progress.

Exit codes of the commands here: 0 ok, 1 not clean or incomplete, 2 usage or profile,
3 refused, 4 needs a person, 5 lease lost, 75 not yet.
"""
from __future__ import annotations

import os
import re
import secrets
import signal
import threading
import time

from . import (
    cgroups,
    energy,
    gate,
    identity,
    lease,
    leasefile,
    probe,
    record,
    supervise,
    thermal,
)
from .contamination import Window, gpu_window, judge
from .errors import QuietError, SessionAbort
from .hostio import Host
from .profile import has_docker, has_gpu
from .quiet import Quiet
from .sampler import Sampler
from .store import (
    exclusive_dir,
    read_json,
    read_jsonl,
    utcnow,
    write_json_atomic,
    write_json_new,
)
from .swap import swap_left_off, swap_reset_refused

OK, NOT_CLEAN, USAGE, REFUSED, PERSON, LOST, NOT_YET = 0, 1, 2, 3, 4, 5, 75
EXIT = {"ok": OK, "not_clean": NOT_CLEAN, "usage": USAGE, "refused": REFUSED,
        "needs_person": PERSON, "lease_lost": LOST, "not_yet": NOT_YET}

# The owner's rule: an agent may start a lease of up to two hours without asking; a longer
# one needs the owner's approval (`--owner-approved "<who and when>"`). Policy, not a machine
# specific, so it is fixed here rather than in the profile.
MAX_UNATTENDED_S = 2 * 3600
START_WAIT_S = 60  # `with` and `prepare` return after this unless the lease is ready sooner
READY_BUDGET_S = 180  # `ready` without --wait
POLL_S = 5
ENDED_WAIT_S = 600  # how long `with` waits for an ended lease's unit to finish restoring
GATE_DURATION_S = 600  # the first gate's look-ahead (its timers are left to ready)
# What the first gate leaves to `bench ready`, which the benchmark calls before every window
# and which judges them with the real duration (and can reset swap). The first gate still
# waits for drift, unreadable values and Ollama with nothing loaded, and aborts as before.
FIRST_GATE_DEFER = gate.DEFERRABLE
WINDOW_ID = re.compile(r"w-\d{4,}")


class LeaseLost(Exception):
    """The token names no live lease (ended, expired, its unit gone, bench mode lost)."""


class NotYet(Exception):
    """The lease exists but is still being prepared."""


class LeaseFailure(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


class Stopped(Exception):
    pass


def _stderr(m: str) -> None:
    import sys
    print(f"{time.strftime('%H:%M:%S')} bench: {m}", file=sys.stderr, flush=True)


# Toggles ------------------------------------------------------------------------------------
def parse_toggles(items: list[str] | None) -> dict:
    """`--toggle K=V`: gpu_clock_lock=MIN,MAX (MHz; one value locks both), cpu_turbo=on|off,
    swappiness=N (0 to 100). ValueError on anything else."""
    out: dict = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        k, v = k.strip().replace("-", "_"), v.strip()
        if not sep or not v:
            raise ValueError(f"--toggle needs KEY=VALUE, not {it!r}")
        if k in out:
            raise ValueError(f"toggle {k} given twice")
        if k == "gpu_clock_lock":
            parts = [p.strip() for p in v.split(",")]
            parts = parts * 2 if len(parts) == 1 else parts
            if len(parts) != 2 or not all(p.isdigit() for p in parts) or \
                    int(parts[0]) > int(parts[1]) or int(parts[0]) == 0:
                raise ValueError(f"gpu_clock_lock needs MIN,MAX in MHz, not {v!r}")
            out[k] = [int(parts[0]), int(parts[1])]
        elif k == "cpu_turbo":
            if v.lower() not in ("on", "off", "true", "false", "1", "0"):
                raise ValueError(f"cpu_turbo needs on or off, not {v!r}")
            out[k] = v.lower() in ("on", "true", "1")
        elif k == "swappiness":
            if not v.isdigit() or int(v) > 100 or (len(v) > 1 and v[0] == "0"):
                raise ValueError(f"swappiness needs a whole number from 0 to 100, not {v!r}")
            out[k] = int(v)
        else:
            raise ValueError(f"unknown toggle {k} (gpu_clock_lock, cpu_turbo, swappiness)")
    return out


# Front end: with, prepare ---------------------------------------------------------------------
def check_keep_projects(host: Host, prof: dict, names: list[str] | None,
                        log=_stderr) -> tuple[list[str], int, str | None]:
    """`--keep-project NAME`: each must be a compose project with a running container now
    (else a usage error). One the profile stops (stop_projects, ci_projects) is allowed for
    this lease and logged. Returns (the sorted names, exit code, why not)."""
    names = sorted(set(names or []))
    if not names:
        return [], OK, None
    if not has_docker(prof):
        return [], USAGE, ("--keep-project: the profile has no Docker "
                           "(containers.docker = false)")
    cs = probe.containers(host)
    if cs is None:
        return [], REFUSED, "--keep-project: cannot list containers (docker unavailable)"
    up = {c["project"] for c in cs if c["running"] and c["project"]}
    missing = [n for n in names if n not in up]
    if missing:
        return [], USAGE, ("--keep-project: not a running compose project: "
                           + ", ".join(repr(n) for n in missing))
    c = prof["containers"]
    for n in names:
        for key in ("stop_projects", "ci_projects"):
            if n in c[key]:
                log(f"--keep-project {n}: in containers.{key}; kept running for this lease")
    return names, OK, None


def check_harness(host: Host,
                  harness: str | None) -> tuple[str | None, dict | None, str | None]:
    """`--harness DIR`: the caller's git repository. Returns (absolute path, its commit and
    dirty state now, None) or (None, None, why not)."""
    if harness is None:
        return None, None, None
    d = os.path.abspath(harness)
    rev = identity.git_revision(host, d, whole=True)
    if rev is None:
        return None, None, f"--harness {d}: not a git repository with a commit"
    return d, rev, None


SUBJECTS = ("ollama",)


def check_subject(prof: dict, subject: str | None,
                  models: list[str] | None) -> tuple[dict | None, str | None]:
    """`--subject ollama` with `--ollama-model NAME`...: the profile's live Ollama
    (live.ollama_unit, live.ollama_url) becomes what the lease measures, with these models.
    Returns (the subject, None) or (None, why not)."""
    models = sorted(set(models or []))
    if subject is None:
        if models:
            return None, "--ollama-model is only valid with --subject ollama"
        return None, None
    if subject not in SUBJECTS:
        return None, f"--subject: unknown subject {subject!r} ({', '.join(SUBJECTS)})"
    live = prof["live"]
    for key in ("ollama_url", "ollama_unit"):
        if not live[key]:
            return None, f"--subject ollama: the host profile sets no live.{key}"
    if not models:
        return None, "--subject ollama needs the models it serves: --ollama-model NAME"
    return {"kind": "ollama", "models": models, "unit": live["ollama_unit"],
            "url": live["ollama_url"]}, None


def quiet_lease(rec: dict) -> dict:
    """What the lease adds to bench mode, kept in the quiet state so that every check and
    restore path (ExecStopPost, the dead-man, recover) sees the same set: its session (its
    labelled containers), the extra kept projects and its subject (whose declared models
    restore unloads)."""
    return {"session": rec["session"],
            "keep_projects_extra": list(rec.get("keep_projects") or []),
            "subject": rec.get("subject")}


def _ollama_allowed(rec: dict) -> list[str] | None:
    sub = rec.get("subject") or {}
    return list(sub["models"]) if sub.get("kind") == "ollama" else None


def _busy(host: Host, prof: dict, q: Quiet) -> tuple[str | None, bool]:
    """Why the machine cannot take a new lease now, and whether waiting can help."""
    st = q.state()
    if st is not None:
        ok, why = lease.authorise(host, st, None, False)
        if not ok:
            return why, True
        return ("a previous bench session ended without restoring (owner dead); run "
                "`quiet off` or `recover` first"), False
    for rec in leasefile.all_leases(prof):
        if not rec.get("ended_at") and leasefile.unit_active(host, rec.get("unit")):
            return f"lease {rec['session']} is {rec.get('phase')}", True
    lk = lease.GpuLock(prof["paths"]["gpu_lock"])
    if not lk.acquire(host, timeout=0):
        return "the GPU benchmark lock is held by another tool", True
    lk.release()
    return None, False


def start(host: Host, prof: dict, profile_path: str | None, *, mode: str, max_s: int,
          idle_s: int | None = None, owner_pid: int | None = None,
          toggles: dict | None = None, command: list[str] | None = None,
          wait_lease_s: float = 0, follow: bool = False, cwd: str | None = None,
          env: dict | None = None, owner_approved: str | None = None,
          keep_projects: list[str] | None = None, harness: str | None = None,
          subject: str | None = None, ollama_models: list[str] | None = None,
          log=_stderr) -> tuple[int, dict]:
    owner_approved = (owner_approved or "").strip() or None
    if max_s > MAX_UNATTENDED_S and owner_approved is None:
        return REFUSED, {"error": (
            f"refused: --max {max_s} s is above {MAX_UNATTENDED_S // 3600} h; a longer "
            "lease needs the owner's approval. Ask the owner, then pass --owner-approved "
            "\"<who and when>\"")}
    if (toggles or {}).get("gpu_clock_lock") is not None and not has_gpu(prof):
        return USAGE, {"error": "--toggle gpu_clock_lock: the profile has no GPU "
                                "(sensors.gpu = \"none\")"}
    keep_projects, code, why = check_keep_projects(host, prof, keep_projects, log)
    if why is not None:
        return code, {"error": why}
    harness_dir, harness_start, why = check_harness(host, harness)
    if why is not None:
        return USAGE, {"error": why}
    subj, why = check_subject(prof, subject, ollama_models)
    if why is not None:
        return USAGE, {"error": why}
    q = Quiet(host, prof, log)
    now = host.now()
    session = f"lease-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(now))}-" \
              f"{secrets.token_hex(2)}"
    waited = 0.0
    while True:
        why, can_wait = _busy(host, prof, q)
        if why is None:
            leasefile.drop_stale_claim(host, prof)
            if leasefile.claim(host, prof, session):
                break
            h = leasefile.claim_holder(prof) or {}
            why, can_wait = f"lease {h.get('session')} is starting", True
        if not can_wait or waited >= wait_lease_s:
            return REFUSED, {"error": f"refused: {why}"}
        log(f"waiting for the machine ({why})")
        step = min(15.0, wait_lease_s - waited)
        host.sleep(step)
        waited += step
    owner_start = None
    if owner_pid is not None:
        owner_start = probe.proc_starttime(host, owner_pid)
        if owner_start is None:
            leasefile.release_claim(prof, session)
            return USAGE, {"error": f"--owner-pid {owner_pid}: no such process"}
    now = host.now()
    rec = leasefile.create(prof, {
        "session": session, "token": lease.new_token(), "mode": mode,
        "unit": f"{leasefile.marker(prof, session)}.service",
        "max_s": int(max_s), "idle_s": idle_s, "owner_pid": owner_pid,
        "owner_starttime": owner_start, "toggles": toggles or {},
        "command": list(command) if command else None, "cwd": cwd,
        "owner_approved": owner_approved, "keep_projects": keep_projects,
        "harness_dir": harness_dir, "harness_start": harness_start, "subject": subj,
        # This repository (bench.py's) as the lease starts: publishing needs it committed.
        "bench_harness_start": identity.git_revision(host, supervise.REPO),
        "profile_path": os.path.abspath(profile_path) if profile_path else None,
        "created_at": utcnow(), "created_epoch": now, "deadline": now + max_s,
        "deadline_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + max_s)),
        "phase": "starting", "phase_at": utcnow(),
        "progress": "starting the lease unit"})
    leasefile.beat(host, rec)
    caller_env = dict(os.environ if env is None else env)
    supervise.write_env_file(prof, rec, caller_env)
    try:
        supervise.launch_lease(host, prof, profile_path, rec,
                               supervise.env_names(caller_env))
    except SessionAbort as e:
        rec.update(phase="ended", ended_at=utcnow(), ended_epoch=host.now(),
                   end_reason=str(e), result={"exit": REFUSED, "reason": str(e)},
                   restored=True)
        leasefile.save(rec)
        leasefile.release_claim(prof, session)
        return REFUSED, {"session": session, "error": str(e)}
    log(f"lease {session} started as {rec['unit']}")
    return _await(host, prof, rec, follow, log)


def _front(rec: dict, with_token: bool) -> dict:
    out = {k: rec.get(k) for k in ("session", "unit", "mode", "phase", "progress",
                                   "deadline_at", "dir")}
    out["lease_dir"] = out.pop("dir")
    if with_token:
        out["token"] = rec["token"]
    if rec.get("ended_at"):
        out.update({k: rec.get(k) for k in ("ended_at", "end_reason", "result", "cmd_rc",
                                            "restored")})
    else:
        out["note"] = ("poll `bench status`; end early with `bench restore --token TOKEN`")
    return out


def _ended_rc(rec: dict) -> int:
    if not rec.get("restored"):
        return NOT_CLEAN
    res = rec.get("result") or {}
    if rec.get("mode") == "with" and rec.get("cmd_rc") is not None:
        return OK if rec["cmd_rc"] == 0 else NOT_CLEAN
    return int(res.get("exit", NOT_CLEAN))


def _await(host: Host, prof: dict, rec: dict, follow: bool, log) -> tuple[int, dict]:
    """Until the lease is held (or ended), for at most START_WAIT_S; with `follow`, until
    it ends, and Ctrl-C or a closed terminal ends the lease."""
    if follow:
        def stop(*_):
            log(f"stopping {rec['unit']}; restore runs as it ends")
            host.run(["systemctl", "--user", "stop", rec["unit"]],
                     timeout=int(prof["containers"]["health_wait_s"]) + 900)
            raise SystemExit(130)
        for s in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(s, stop)
    t0, last, ended_t = host.monotonic(), None, None
    while True:
        cur = leasefile.load(prof, rec["session"]) or rec
        shown = (cur.get("phase"), cur.get("progress"))
        if shown != last:
            log(f"lease {rec['session']}: {shown[0]} ({shown[1]})")
            last = shown
        if cur.get("ended_at"):
            # The unit's ExecStopPost may still be restoring: report once the unit has
            # finished (or the wait passes its limit), so `restored` is the final word.
            ended_t = host.monotonic() if ended_t is None else ended_t
            if cur.get("restored") or not leasefile.unit_active(host, cur.get("unit")) \
                    or host.monotonic() - ended_t >= ENDED_WAIT_S:
                return _ended_rc(cur), _front(cur, with_token=True)
            host.sleep(2)  # ended: never reported as started, with or without --follow
            continue
        if not follow and (cur.get("phase") in leasefile.HELD
                           or host.monotonic() - t0 >= START_WAIT_S):
            return OK, _front(cur, with_token=True)
        host.sleep(2)


# The lease unit -------------------------------------------------------------------------------
def _phase(host: Host, rec: dict, phase: str, progress: str | None = None, log=None) -> None:
    rec.update(phase=phase, progress=progress, phase_at=utcnow())
    leasefile.save(rec)
    if log:
        log(f"lease {rec['session']}: {phase}" + (f" ({progress})" if progress else ""))


def _left(host: Host, rec: dict, cap: float) -> float:
    return max(0.0, min(cap, float(rec["deadline"]) - host.now()))


def _enter(host: Host, prof: dict, q: Quiet, rec: dict, log) -> None:
    """quiet on, retried whilst it is refused for a transient reason."""
    waited = 0.0
    while True:
        try:
            q.on(lease.owner_for_unit(rec["unit"], rec["token"], rec["session"]),
                 lease_part=quiet_lease(rec))
            return
        except lease.LeaseError as e:
            raise LeaseFailure(REFUSED, str(e)) from e
        except QuietError as e:
            if waited >= _left(host, rec, prof["gate"]["wait_max_s"]):
                raise LeaseFailure(REFUSED, f"cannot enter bench mode: {e}") from e
            log(f"bench mode refused ({e}); retrying")
            host.sleep(prof["gate"]["poll_s"])
            waited += prof["gate"]["poll_s"]


def _apply_toggles(q: Quiet, token: str, toggles: dict) -> None:
    try:
        if toggles.get("swappiness") is not None:
            q.set_swappiness(token, int(toggles["swappiness"]))
        rest = {k: v for k, v in toggles.items() if k != "swappiness"}
        if rest:
            q.set_toggles(token, rest)
    except QuietError as e:
        code = REFUSED if "not installed" in str(e) else PERSON
        raise LeaseFailure(code, f"toggles: {e}") from e


def _write_record(host: Host, prof: dict, rec: dict, kind: str) -> None:
    st = Quiet(host, prof).state()
    r = record.build(host, prof, kind, state=st, lease=rec,
                     baseline=read_json(os.path.join(rec["dir"], "baseline.json")),
                     profile_path=rec.get("profile_path"), repo=supervise.REPO)
    record.write(os.path.join(rec["dir"], f"record-{kind}.json"), r)


def _baseline_state_path(rec: dict) -> str:
    return os.path.join(rec["dir"], "baseline-state.json")


def ensure_baseline(host: Host, prof: dict, rec: dict, log,
                    force: str | None = None) -> tuple[dict | None, str, int]:
    """The lease's baseline life-cycle: only a baseline this lease measured, replaced at
    its maximum age, and never one warmer than the lease's first by more than the margin
    (that is measured again after `thermal.warmer_retry_s`, for up to
    `thermal.warmer_max_s`). Returns (baseline or None, why, exit code)."""
    th = prof["thermal"]
    path = os.path.join(rec["dir"], "baseline.json")
    first_path = os.path.join(rec["dir"], "baseline-first.json")
    if not force:
        b, why = thermal.usable_baseline(host, prof, path, session=rec["session"])
        if b is not None:
            return b, "ok", OK
    else:
        why = force
    new = None
    for _ in range(3 if force else 2):
        log(f"baseline needed ({why})")
        new = thermal.baseline(host, prof, path, log=log, session=rec["session"])
        if new["valid"]:
            break
        why = new["reasons"]
    if new is None or not new["valid"]:
        return None, f"no valid idle baseline: {why}", PERSON
    bs = read_json(_baseline_state_path(rec), {}) or {}
    warm = thermal.warmer(prof, read_json(first_path), new)
    if warm:
        new.update(valid=False, reasons=list(new.get("reasons") or []) + [warm])
        write_json_atomic(path, new)
        since = bs.get("warmer_since") or host.now()
        bs.update(warmer_since=since, retry_at=host.now() + th["warmer_retry_s"])
        write_json_atomic(_baseline_state_path(rec), bs)
        if host.now() + th["warmer_retry_s"] - since > th["warmer_max_s"]:
            return None, (f"new baseline {warm}; it did not come back within the margin in "
                          f"{th['warmer_max_s']} s"), PERSON
        return None, f"new baseline {warm}; measuring again after {th['warmer_retry_s']} s", \
            NOT_YET
    if read_json(first_path) is None:
        write_json_atomic(first_path, {k: new.get(k) for k in
                                       ("cpu", "gpu", "fan", "at", "at_epoch", "session")})
    bs.pop("warmer_since", None)
    bs.pop("retry_at", None)
    write_json_atomic(_baseline_state_path(rec), bs)
    return new, "ok", OK


def run(host: Host, prof: dict, profile_path: str | None, session: str,
        log=_stderr) -> int:
    """The lease unit's main program (hidden subcommand `lease-run`). It takes only the
    session; the token is read from the mode-700 lease folder."""
    rec = leasefile.load(prof, session)
    if rec is None or not rec.get("token"):
        log(f"lease-run: no lease {session}")
        return USAGE
    token = rec["token"]
    q = Quiet(host, prof, log)
    gpu_lock = lease.GpuLock(prof["paths"]["gpu_lock"])
    child: dict = {}

    def stop(sig, _):
        raise Stopped(signal.Signals(sig).name)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, stop)
    result = {"exit": NOT_CLEAN, "reason": "lease ended"}
    reason = "lease ended"
    try:
        # Supervision first: ExecStopPost and RuntimeMaxSec came with the unit; the dead-man
        # timer is the second line, armed before any waiting.
        supervise.arm_manual_deadman(host, prof, profile_path, token, session,
                                     float(rec["deadline"]), token_on_argv=False)
        st = q.state()
        if st is not None and st["owner"].get("token") != token:
            ok, why = lease.authorise(host, st, None, False)
            raise LeaseFailure(REFUSED, why if not ok else
                               "a previous bench session ended without restoring")
        _phase(host, rec, "lock", "waiting for the GPU benchmark lock", log)
        if not gpu_lock.acquire(host, timeout=_left(host, rec, prof["gate"]["wait_max_s"]),
                                poll=5):
            raise LeaseFailure(REFUSED, "GPU benchmark lock held by another tool")
        _phase(host, rec, "quiet-on", "turning bench mode on", log)
        _enter(host, prof, q, rec, log)
        if rec.get("toggles"):
            _phase(host, rec, "toggles", ", ".join(sorted(rec["toggles"])), log)
            _apply_toggles(q, token, rec["toggles"])
        _write_record(host, prof, rec, "prepare")
        # The same gate before the baseline: a condition it aborts or waits for (drift, a
        # value that cannot be read, a model loaded in Ollama) is found now, not after the
        # baseline and cool-down have taken their minutes.
        _phase(host, rec, "gate", "before the baseline", log)
        _first_gate(host, prof, q, rec, token, session, "baseline_gate", log)
        _phase(host, rec, "baseline", "measuring the lease's idle baseline", log)
        b, why, code = ensure_baseline(host, prof, rec, log)
        if b is None:
            raise LeaseFailure(code, why)
        _phase(host, rec, "cool-down", None, log)
        cool = thermal.cooldown(host, prof, b, None, log)
        if cool["result"] == "sensor-missing":
            raise LeaseFailure(PERSON, f"sensors missing during cool-down: {cool['reason']}")
        if cool["result"] == "timeout":
            raise LeaseFailure(NOT_YET, f"cool-down timed out: {cool['reason']}")
        _phase(host, rec, "gate", None, log)
        _first_gate(host, prof, q, rec, token, session, "first_gate", log)
        rec.update(running_at=utcnow(), running_epoch=host.now())
        leasefile.beat(host, rec)  # --idle counts from here, not through preparation
        if rec.get("command"):
            _phase(host, rec, "running", "command running", log)
            rc, why = _run_command(host, rec, child, log)
            rec["cmd_rc"] = rc
            result = {"exit": OK if rc == 0 else NOT_CLEAN, "reason": why}
            reason = why
        else:
            _phase(host, rec, "held", "held for its owner", log)
            reason = _keep(host, rec)
            result = {"exit": OK, "reason": reason}
    except LeaseFailure as e:
        result, reason = {"exit": e.code, "reason": e.reason}, f"prepare failed: {e.reason}"
    except Stopped as e:
        reason = "maximum duration reached" if host.now() >= float(rec["deadline"]) - 1 \
            else f"stopped ({e})"
        result = {"exit": OK if rec.get("phase") == "held" else NOT_CLEAN, "reason": reason}
    except SessionAbort as e:
        result, reason = {"exit": REFUSED, "reason": str(e)}, str(e)
    except Exception as e:  # noqa: BLE001 - any failure ends the lease and restores
        result, reason = {"exit": NOT_CLEAN, "reason": repr(e)}, f"lease error: {e!r}"
    finally:
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)  # ExecStopPost covers SIGKILL
        # The command and everything it started (its process group) stop before the
        # machine is put back.
        p = child.get("p")
        if p is not None and not child.get("stopped"):
            host.stop_group(p)
        cur = leasefile.load(prof, session) or {}
        if cur.get("ended_at"):  # ended by someone else (restore, dead-man): keep their end
            rec.update({k: cur[k] for k in ("ended_at", "ended_epoch", "end_reason",
                                            "result", "restored", "phase") if k in cur})
        leasefile.save(rec)
        supervise.finish_lease(host, prof, rec, reason, result, log=log)
        gpu_lock.release()
    if rec.get("cmd_rc") is not None:
        return int(rec["cmd_rc"])
    return int(result["exit"])


def _first_gate(host: Host, prof: dict, q: Quiet, rec: dict, token: str, session: str,
                key: str, log) -> None:
    """The lease's own gate (transient kinds deferred to `ready`), recorded under `key`;
    raises LeaseFailure on abort or a wait that outlasts its limit."""
    # Leave room for the last check's own sample, so the wait ends before the deadline.
    gate_max = max(0.0, _left(host, rec, prof["gate"]["wait_max_s"])
                   - prof["gate"]["sample_s"])
    gate_start = host.monotonic()
    try:
        g = gate.wait_for(host, prof, q, token, session, GATE_DURATION_S, None,
                          max_s=gate_max, defer=FIRST_GATE_DEFER, log=log)
    except BaseException:  # stopped or failed mid-wait: record that it did not finish
        rec[key] = {"verdict": None, "reasons": [], "deferred": [],
                    "waited_s": round(host.monotonic() - gate_start, 1),
                    "at": utcnow(), "interrupted": True}
        leasefile.save(rec)
        raise
    rec[key] = {"verdict": g["verdict"], "reasons": g["reasons"],
                "deferred": g["deferred"], "waited_s": g["waited_s"], "at": utcnow()}
    leasefile.save(rec)
    if g["deferred"]:
        log(f"{key.replace('_', ' ')}: left to ready: " + "; ".join(g["deferred"][:4]))
    if g["verdict"] == gate.ABORT:
        raise LeaseFailure(PERSON, "gate: " + "; ".join(g["reasons"]))
    if g["verdict"] == gate.WAIT:
        raise LeaseFailure(NOT_YET, "gate still waiting: " + "; ".join(g["reasons"]))


def _run_command(host: Host, rec: dict, child: dict, log) -> tuple[int | None, str]:
    env = {**os.environ, **supervise.read_env_file(rec)}
    try:
        p = host.spawn(rec["command"], env, rec.get("cwd"),
                       os.path.join(rec["dir"], "command.log"))
    except OSError as e:
        return 127, f"command could not start: {e}"
    child["p"] = p
    while True:
        rc = p.poll()
        if rc is not None:
            return rc, f"command exited with {rc}"
        why = _ended_on_disk(rec) or supervise.lease_end_reason(host, rec, check_unit=False)
        if why:
            log(f"ending the command: {why}")
            host.stop_group(p)
            child["stopped"] = True
            return None, why
        host.sleep(POLL_S)


def _keep(host: Host, rec: dict) -> str:
    """A manual lease: held until its owner process goes, no token call comes within
    `--idle`, or the maximum duration passes."""
    while True:
        why = _ended_on_disk(rec) or supervise.lease_end_reason(host, rec, check_unit=False)
        if why:
            return why
        host.sleep(POLL_S)


def _ended_on_disk(rec: dict) -> str | None:
    """Someone else ended the lease (`bench restore`, the dead-man)."""
    cur = read_json(os.path.join(rec["dir"], "lease.json")) or {}
    return cur.get("end_reason") if cur.get("ended_at") else None


# Token commands -------------------------------------------------------------------------------
def check(host: Host, prof: dict, token: str | None, held: bool = True) -> dict:
    """The live lease for `token`; LeaseLost or (whilst preparing, if `held`) NotYet."""
    rec = leasefile.find(prof, token)
    if rec is None:
        raise LeaseLost("no lease with this token")
    if rec.get("ended_at"):
        raise LeaseLost(f"lease ended: {rec.get('end_reason')}")
    why = supervise.lease_end_reason(host, rec)
    if why:
        raise LeaseLost(why)
    if rec.get("phase") not in leasefile.HELD:
        if held:
            raise NotYet(f"lease is still preparing ({rec.get('phase')}: "
                         f"{rec.get('progress')})")
        return rec
    st = Quiet(host, prof).state()
    if st is None or st["owner"].get("token") != token or st.get("phase") != "on":
        raise LeaseLost("bench mode is no longer held by this lease")
    return rec


def restore(host: Host, prof: dict, token: str, log=_stderr) -> tuple[int, dict]:
    """End a lease now (manual use): stop its unit, whose ExecStopPost restores, and
    restore here whatever is left."""
    rec = leasefile.find(prof, token)
    if rec is None:
        raise LeaseLost("no lease with this token")
    if rec.get("ended_at") and rec.get("restored"):
        raise LeaseLost(f"lease ended: {rec.get('end_reason')}")
    if leasefile.unit_active(host, rec["unit"]):
        host.run(["systemctl", "--user", "stop", rec["unit"]],
                 timeout=int(prof["containers"]["health_wait_s"]) + 900)
    rec = leasefile.load(prof, rec["session"]) or rec
    if not rec.get("ended_at") or not rec.get("restored"):
        supervise.finish_lease(host, prof, rec, "restore requested",
                               {"exit": OK, "reason": "restore requested"}, log=log)
        rec = leasefile.load(prof, rec["session"]) or rec
    return (OK if rec.get("restored") else NOT_CLEAN), _front(rec, with_token=False)


def status(host: Host, prof: dict) -> dict:
    """`quiet status` plus the current lease (or the last one), without its token."""
    q = Quiet(host, prof)
    out = q.status()
    st = q.state()
    cur = leasefile.load(prof, st["owner"].get("session")) if st else None
    leases = leasefile.all_leases(prof)
    if cur is None:  # a lease still preparing: not ended, and its unit runs
        cur = next((x for x in reversed(leases) if not x.get("ended_at")
                    and leasefile.unit_active(host, x.get("unit"))), None)
    out["lease"] = leasefile.summary(host, cur) if cur else None
    if cur is None and leases:
        out["last_lease"] = leasefile.summary(host, leases[-1])
    return out


def _baseline_unit(prof: dict, rec: dict) -> str:
    return f"{leasefile.marker(prof, rec['session'])}-baseline.service"


def _start_baseline_job(host: Host, prof: dict, rec: dict, why: str, cooled: bool) -> None:
    bs = read_json(_baseline_state_path(rec), {}) or {}
    bs.pop("last_job", None)
    write_json_atomic(_baseline_state_path(rec), bs)
    argv = supervise.lease_python(rec.get("profile_path")) + [
        "lease-baseline", "--session", rec["session"], "--reason", why] + (["--cooled"] if cooled else [])
    r = supervise.launch_child(host, prof, rec, _baseline_unit(prof, rec), "baseline", argv)
    if not r.ok:
        raise LeaseFailure(REFUSED, f"cannot start the baseline unit: {r.err.strip()}")


def baseline_job(host: Host, prof: dict, session: str, why: str,
                 cooled: bool = False, log=_stderr) -> int:
    """A re-baseline under the lease (hidden subcommand `lease-baseline`): cool down
    against the current baseline first (idle means idle), unless that just timed out, then
    measure under the life-cycle rules. Its result is kept for the next `ready`."""
    rec = leasefile.load(prof, session)
    if rec is None or rec.get("ended_at"):
        return USAGE
    cur = read_json(os.path.join(rec["dir"], "baseline.json"))
    code, reason = OK, "ok"
    if cur and cur.get("valid") and not cooled:
        cool = thermal.cooldown(host, prof, cur, leasefile.ready_state(rec).get("last_end"),
                                log)
        if cool["result"] == "sensor-missing":
            code, reason = PERSON, f"sensors missing before re-baselining: {cool['reason']}"
    if code == OK:
        _, reason, code = ensure_baseline(host, prof, rec, log, force=why)
    bs = read_json(_baseline_state_path(rec), {}) or {}
    bs["last_job"] = {"exit": code, "reason": reason, "at": host.now()}
    write_json_atomic(_baseline_state_path(rec), bs)
    return code


def ready(host: Host, prof: dict, token: str, duration_s: float, wait_s: float | None = None,
          swap_above_mib: float | None = None, log=_stderr) -> tuple[int, dict]:
    """Between iterations: optional swap reset, the baseline's life-cycle, cool-down and
    the gate. Returns within `wait_s` (default READY_BUDGET_S) with 75 if not ready yet."""
    rec = check(host, prof, token)
    leasefile.beat(host, rec)
    q = Quiet(host, prof, log)
    end = host.monotonic() + (READY_BUDGET_S if wait_s is None else wait_s)

    def left() -> float:
        return max(0.0, end - host.monotonic())
    rs = leasefile.ready_state(rec)
    out: dict = {"session": rec["session"]}

    def done(code: int, phase: str, reasons: list[str]) -> tuple[int, dict]:
        out.update(ready=code == OK, phase=phase, reasons=reasons)
        rs["progress"] = {"phase": phase, "ready": code == OK, "at": utcnow(),
                          "reasons": reasons[:5]}
        leasefile.save_ready_state(rec, rs)
        return code, out

    def progress(phase: str) -> None:
        rs["progress"] = {"phase": phase, "at": utcnow()}
        leasefile.save_ready_state(rec, rs)
        log(f"ready: {phase}")

    # Swap, through the root helper, before anything is measured.
    if swap_above_mib is not None:
        used = probe.meminfo(host)["swap_used_mib"]
        out["swap_used_mib"] = used
        if used is None or used > swap_above_mib:
            progress("swap-reset")
            try:
                srec = q.swap_reset()
            except QuietError as e:
                if str(e).startswith("swap reset refused"):
                    return done(NOT_YET, "swap-reset", [str(e)])
                return done(REFUSED, "swap-reset", [str(e)])
            out["swap_reset"] = srec
            if not srec["ok"]:
                return done(NOT_YET if swap_reset_refused(srec) else PERSON, "swap-reset",
                            [f"swap reset failed: {srec['output']}"])
            if swap_left_off(srec):
                return done(PERSON, "swap-reset", [f"swap reset left swap off: "
                                                   f"{srec['output']}"])

    # The baseline: this lease's own, renewed at its maximum age, never a warmer one.
    path = os.path.join(rec["dir"], "baseline.json")
    started = False
    while True:
        if leasefile.unit_active(host, _baseline_unit(prof, rec)):
            progress("baseline")
            if left() <= 0:
                return done(NOT_YET, "baseline", ["measuring a new idle baseline"])
            host.sleep(min(15.0, left()))
            continue
        bs = read_json(_baseline_state_path(rec), {}) or {}
        job = bs.get("last_job") or {}
        if job.get("exit") == PERSON:
            bs.pop("last_job")
            write_json_atomic(_baseline_state_path(rec), bs)
            return done(PERSON, "baseline", [job.get("reason") or "baseline failed"])
        b, why = thermal.usable_baseline(host, prof, path, session=rec["session"])
        if b is not None:
            break
        if bs.get("retry_at") and host.now() < bs["retry_at"]:
            return done(NOT_YET, "warmer-wait", [
                f"{job.get('reason') or why}; next baseline in "
                f"{bs['retry_at'] - host.now():.0f} s"])
        if started:
            return done(NOT_YET, "baseline", [job.get("reason") or why])
        try:
            _start_baseline_job(host, prof, rec, why, cooled=False)
        except LeaseFailure as e:
            return done(e.code, "baseline", [e.reason])
        started = True
    out["baseline"] = {k: b.get(k) for k in ("cpu", "gpu", "fan", "at")}

    # Cool-down, bounded by what is left of this call; a cool-down that has run for
    # thermal.timeout_s over several calls re-baselines, as in a session.
    progress("cool-down")
    th = prof["thermal"]
    bounded = {**prof, "thermal": {**th, "timeout_s": max(1.0, left())}}
    cool = thermal.cooldown(host, bounded, b, rs.get("last_end"), log)
    out["cool"] = {k: cool.get(k) for k in ("result", "waited_s", "reason")}
    if cool["result"] == "sensor-missing":
        return done(PERSON, "cool-down", [f"sensors missing: {cool['reason']}"])
    if cool["result"] == "timeout":
        rs.setdefault("cool_since", cool["started"])
        if host.now() - rs["cool_since"] >= th["timeout_s"]:
            rs.pop("cool_since")
            try:
                _start_baseline_job(host, prof, rec, "cool-down timed out", cooled=True)
            except LeaseFailure as e:
                return done(e.code, "baseline", [e.reason])
            return done(NOT_YET, "baseline", ["cool-down timed out; measuring a new "
                                              "idle baseline"])
        return done(NOT_YET, "cool-down", [cool["reason"] or "not cool yet"])
    rs.pop("cool_since", None)

    progress("gate")
    g = gate.wait_for(host, prof, q, token, rec["session"], duration_s, None,
                      max_s=left(), log=log, ollama_allowed=_ollama_allowed(rec))
    out["gate"] = {k: g.get(k) for k in ("verdict", "reasons", "waited_s", "cpu_idle_pct",
                                         "cpu_package_c")}
    code = {gate.PASS: OK, gate.WAIT: NOT_YET, gate.ABORT: PERSON}[g["verdict"]]
    return done(code, "ready" if code == OK else "gate", g["reasons"])


# Measured windows ------------------------------------------------------------------------------
def _dump_window(win: Window) -> dict:
    return {"p0": {str(k): v for k, v in win.p0.items()}, "sw0": win.sw0, "d0": win.d0,
            "own_cg0": sorted(win.own_cg0), "tot0": win.tot0, "dm0": win.dm0,
            "own0": win.own0, "live0": win.live0,
            "io0": {str(k): list(v) if v else None for k, v in win.io0.items()},
            "own_paths": sorted(win.own_paths)}


def _load_window(host: Host, prof: dict, rec: dict, live: dict, d: dict) -> Window:
    """The Window as `open` left it, in this process: the same class, the same counters."""
    win = Window(host, prof, rec["session"], rec["unit"], rec["dir"], live,
                 own_paths=d.get("own_paths") or ())
    win.p0 = {int(k): v for k, v in d["p0"].items()}
    win.sw0, win.d0, win.tot0, win.dm0 = d["sw0"], d["d0"], d["tot0"], d["dm0"]
    win.own_cg0 = set(d["own_cg0"])
    win.own0, win.live0 = d["own0"], d["live0"]
    win.io0 = {int(k): tuple(v) if v else None for k, v in d["io0"].items()}
    return win


def _self_is_own(host: Host, prof: dict, rec: dict) -> bool:
    """Whether this process runs in one of the lease's own units."""
    return cgroups.self_is_own(host, leasefile.marker(prof, rec["session"]))


def window_open(host: Host, prof: dict, token: str, duration_s: float = 0.0,
                log=_stderr) -> tuple[int, dict]:
    """Re-run the instant checks, then read the window's opening counters in the driver's
    order (timers, live-service CPU, Window, sampler, energy) and keep them on disk."""
    rec = check(host, prof, token)
    leasefile.beat(host, rec)
    q = Quiet(host, prof, log)
    reasons = [f"quiet state drifted: {d}" for d in q.check(q.state())]
    tm = probe.timers(host)
    if tm is None:
        reasons.append("cannot list timers")
    else:
        now, own_prefix = host.now(), f"{prof['units']['prefix']}-"
        horizon = now + duration_s + prof["gate"]["timer_margin_s"]
        for t in tm:
            if not (t["unit"] or "").startswith(own_prefix) and t["next"] is not None \
                    and now - 5 <= t["next"] <= horizon:
                reasons.append(f"timer {t['unit']} due in {t['next'] - now:.0f}s")
    if reasons:
        return NOT_YET, {"window": None, "ready": False, "reasons": reasons}
    wdir = exclusive_dir(os.path.join(rec["dir"], "windows"), "w")
    wid = os.path.basename(wdir)
    live = cgroups.live_cgroups(host, prof)
    # The lease's labelled containers are its own, like its units; so is its subject's unit
    # (Ollama), which is then not a live service whose CPU is judged.
    own_paths = cgroups.labelled_cgroups(host, prof, rec["session"])
    if own_paths:
        q.note_labelled_seen(q.state(), rec["session"])
    allowed = _ollama_allowed(rec)
    ollama_open = None
    if allowed is not None:
        unit = rec["subject"]["unit"]
        cg = live.pop(unit, None) or cgroups.cgroup_of_unit(host, prof, unit)
        if cg:
            own_paths.add(cg)
        ollama_open = probe.ollama_loaded(host, rec["subject"]["url"])
    snap = probe.snapshot(host, prof)
    tb, lb = probe.timers(host), cgroups.cgroup_cpu(host, live)
    win = Window(host, prof, rec["session"], rec["unit"], rec["dir"], live,
                 own_paths=own_paths).open()
    opened_epoch = host.now()  # just after the opening counters
    cpu0 = supervise.own_cpu_s()
    unit = f"{leasefile.marker(prof, rec['session'])}-win-{wid}.service"
    r = supervise.launch_child(host, prof, rec, unit, "sampler",
                               supervise.lease_python(rec.get("profile_path")) + [
                                   "lease-sample", "--session", rec["session"],
                                   "--window", wid])
    if not r.ok:
        log(f"window sampler did not start: {r.err.strip()}")
    e0 = energy.reading(host, q)
    t0 = host.monotonic()
    write_json_new(os.path.join(wdir, "open.json"), {
        "window": wid, "opened_at": utcnow(), "opened_epoch": opened_epoch, "t0": t0,
        "e0": e0, "live": live,
        "tb": tb, "lb": lb, "snapshot_before": snap, "sampler": unit if r.ok else None,
        "counters": _dump_window(win),
        **({"ollama_open": ollama_open} if allowed is not None else {})})
    # Outside the lease, this process's CPU after the opening counters falls inside the
    # window as foreign: it is taken off the same way as the dead-man's runs. Inside the
    # lease (called from its command) it is already own.
    if not _self_is_own(host, prof, rec):
        supervise.account_deadman_cpu(rec["dir"], supervise.own_cpu_s() - cpu0)
    return OK, {"window": wid, "session": rec["session"]}


def window_close(host: Host, prof: dict, token: str, wid: str,
                 log=_stderr) -> tuple[int, dict]:
    """Read the closing counters in the driver's order (energy, Window, sampler stop,
    live-service CPU, timers) and judge the window with the driver's rule."""
    rec = check(host, prof, token)
    leasefile.beat(host, rec)
    if not WINDOW_ID.fullmatch(wid or ""):
        return USAGE, {"error": f"not a window id: {wid!r}"}
    wdir = os.path.join(rec["dir"], "windows", wid)
    o = read_json(os.path.join(wdir, "open.json"))
    if o is None:
        return USAGE, {"error": f"no window {wid} in this lease"}
    if os.path.exists(os.path.join(wdir, "result.json")):
        return USAGE, {"error": f"window {wid} is already closed"}
    q = Quiet(host, prof, log)
    e1 = energy.reading(host, q)
    measure_s = host.monotonic() - o["t0"]
    if not _self_is_own(host, prof, rec):
        supervise.account_deadman_cpu(rec["dir"])  # this process, all inside the window
    win = _load_window(host, prof, rec, o["live"], o["counters"])
    win.close()
    # Listed after the closing counters, so no Docker call falls inside the window.
    labelled = cgroups.labelled_cgroups(host, prof, rec["session"])
    if labelled:
        q.note_labelled_seen(q.state(), rec["session"])
    # A container with no opening reading is own only if it started within the window;
    # one already running at the open, missed by its listing, would bring its whole
    # lifetime's CPU. Its start time is read here, after the closing counters too.
    unmeasured = set()
    for cg in labelled - set(win.own0):
        cid = cgroups.scope_container_id(cg)
        started = probe.container_started_at(host, cid) if cid else None
        if started is None or o.get("opened_epoch") is None or \
                started <= float(o["opened_epoch"]):
            unmeasured.add(cg)
    win.adopt(labelled - unmeasured)
    if o.get("sampler"):
        host.run(["systemctl", "--user", "stop", o["sampler"]], timeout=60)
    la, ta = cgroups.cgroup_cpu(host, o["live"]), probe.timers(host)
    snap = probe.snapshot(host, prof)
    en = energy.window(o["e0"], e1)
    smp = read_jsonl(os.path.join(wdir, "samples.jsonl"))
    en["gpu_j_sampled"] = energy.sampled_gpu_j(smp, o["e0"]["t"], e1["t"])
    win.p1.pop(os.getpid(), None)  # this process: its CPU is accounted above
    judged = win.judged(measure_s)
    gpu = gpu_window(smp, win.p1, win.own, win.live_paths, win.own_paths)
    judged["throttle"] = probe.throttle_judged(
        gpu["bits"], prof["contamination"]["throttle_recorded"])
    counters = win.record(judged, gpu, None)
    allowed = _ollama_allowed(rec)
    ollama_close = probe.ollama_loaded(
        host, rec["subject"]["url"] if allowed is not None else prof["live"]["ollama_url"])
    reasons = judge(prof, o["lb"], la, q.check(), o["tb"], ta, ollama_close,
                    sorted(set(gpu["foreign"])), judged, ollama_allowed=allowed,
                    ollama_before=o.get("ollama_open"))
    if not o.get("sampler") and has_gpu(prof):
        reasons.append("window sampler did not start (no GPU samples)")
    if unmeasured:
        reasons.append("own labelled container not measured at window open")
    clean = not reasons
    out = {"window": wid, "session": rec["session"],
           "verdict": "clean" if clean else "contaminated", "clean": clean,
           "reasons": reasons, "measure_s": round(measure_s, 3), "energy": en,
           "counters": counters, "samples": len(smp),
           "live_cpu_s": {k: (None if la.get(k) is None or o["lb"].get(k) is None
                              else round(la[k] - o["lb"][k], 3)) for k in la},
           "opened_at": o["opened_at"], "closed_at": utcnow()}
    if allowed is not None:  # what /api/ps showed at each end of the window
        out["ollama"] = {"open": o.get("ollama_open"), "close": ollama_close}
    write_json_new(os.path.join(wdir, "result.json"),
                   {**out, "snapshot_before": o["snapshot_before"], "snapshot_after": snap})
    rs = leasefile.ready_state(rec)
    rs["last_end"] = host.now()
    leasefile.save_ready_state(rec, rs)
    return (OK if clean else NOT_CLEAN), out


def sample_window(host: Host, prof: dict, session: str, wid: str) -> int:
    """The window's 1 Hz sampler (hidden subcommand `lease-sample`), in its own unit under
    the lease, until stopped by `window close` or the lease's end."""
    rec = leasefile.load(prof, session)
    if rec is None or not WINDOW_ID.fullmatch(wid or ""):
        return USAGE
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda *_: stop.set())
    smp = Sampler(host, prof, os.path.join(rec["dir"], "windows", wid, "samples.jsonl"))
    smp.start()
    while not stop.wait(1.0):
        if host.now() >= float(rec["deadline"]):
            break
    smp.stop()
    return OK


# exec, record ----------------------------------------------------------------------------------
def exec_unit(host: Host, prof: dict, token: str, command: list[str], name: str | None = None,
              cwd: str | None = None, env: dict | None = None,
              log=_stderr) -> tuple[int, dict]:
    """Run an extra own process (a model server, say) as a transient unit under the lease,
    bound to it: it stops when the lease ends."""
    if not command:
        return USAGE, {"error": "exec needs a command after --"}
    rec = check(host, prof, token)
    leasefile.beat(host, rec)
    label = re.sub(r"[^A-Za-z0-9_.-]", "-", name or os.path.basename(command[0]))[:32]
    unit = f"{leasefile.marker(prof, rec['session'])}-exec-{label or 'cmd'}.service"
    if leasefile.unit_active(host, unit):
        return REFUSED, {"error": f"{unit} is already running"}
    # The unit runs `lease-exec`, which reads the lease's env file (token included) and
    # then becomes the command: no value is ever on a command line or a unit property.
    argv = supervise.lease_python(rec.get("profile_path")) + [
        "lease-exec", "--session", rec["session"], "--", *command]
    r = supervise.launch_child(host, prof, rec, unit, "exec", argv, cwd=cwd,
                               names=supervise.env_names(os.environ if env is None else env))
    if not r.ok:
        return NOT_CLEAN, {"error": f"systemd-run failed: {r.err.strip()}", "unit": unit}
    log(f"started {unit}")
    return OK, {"unit": unit, "session": rec["session"]}


def _execvpe(argv: list[str], env: dict) -> None:
    os.execvpe(argv[0], argv, env)


def exec_with_env(host: Host, prof: dict, session: str, argv: list[str]) -> int:
    """An exec unit's start (hidden subcommand `lease-exec`): add the lease's env file to
    the environment and become the command."""
    rec = leasefile.load(prof, session)
    if rec is None or not argv:
        return USAGE
    try:
        _execvpe(list(argv), {**os.environ, **supervise.read_env_file(rec)})
    except OSError as e:
        _stderr(f"lease-exec: {argv[0]}: {e}")
        return 127
    return OK


def make_record(host: Host, prof: dict, token: str, public: bool = False,
                out_path: str | None = None) -> tuple[int, dict]:
    rec = check(host, prof, token, held=False)
    leasefile.beat(host, rec)
    st = Quiet(host, prof).state()
    st = st if st is not None and st["owner"].get("token") == token else None
    r = record.build(host, prof, "now", state=st, lease=rec,
                     baseline=read_json(os.path.join(rec["dir"], "baseline.json")),
                     profile_path=rec.get("profile_path"), repo=supervise.REPO)
    if public:
        record.check_public(r)
    view = record.public_view(r) if public else r
    if out_path:
        write_json_new(out_path, view)
    return OK, view
