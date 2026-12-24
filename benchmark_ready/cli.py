"""Command line. Run `bench.py --help` (or the host's wrapper) for the commands.

Main entry point: `bench with --max DUR -- CMD` (prepare, run CMD under a lease, restore).
Between iterations: `ready`, `window open`, `window close`, `exec`, `record` with the
lease's token. `run`, `resume`, `stop`, `aggregate` and `sessions` (plans and workloads) are
deprecated but keep working."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

# Restore paths (quiet, deadman, deadman-manual, recover) must not depend on the session or
# workload code: driver and aggregate are imported only by the commands that need them.
from . import cgroups, gate, identity, lease, leasefile, probe, profile, supervise, thermal
from .errors import LeakError, SessionAbort
from .hostio import Host
from .quiet import Quiet, QuietError


def _log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} bench: {m}", file=sys.stderr, flush=True)


MAX_MANUAL_S = 24 * 3600


def parse_duration(text: str) -> int:
    """'90m', '2h', '1h30m', '45s' or plain seconds; between 1 s and 24 h."""
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?", text.strip())
    if not text.strip() or not m:
        raise ValueError(f"not a duration: {text!r}")
    h, mi, s = (int(x) if x else 0 for x in m.groups())
    secs = h * 3600 + mi * 60 + s
    if not 0 < secs <= MAX_MANUAL_S:
        raise ValueError(f"duration must be between 1 s and 24 h, not {text!r}")
    return secs


def build() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bench", description=__doc__)
    ap.add_argument("--profile", default=os.environ.get("BENCH_HOST_PROFILE"),
                    help="host profile (TOML); default $BENCH_HOST_PROFILE")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe", help="print a snapshot of the machine (read-only)")
    sub.add_parser("identity", help="print software and platform identity (read-only)")

    q = sub.add_parser("quiet", help="bench mode: on, off, status, check, reconcile")
    q.add_argument("action", choices=["on", "off", "status", "check", "reconcile"])
    q.add_argument("--token", help="the session's lease token")
    q.add_argument("--session", help="off: a lease's session (its token is read from the "
                   "lease folder); accepted only from inside that lease's own units")
    q.add_argument("--owner-pid", type=int,
                   help="manual on: the process that owns bench mode (default: parent)")
    q.add_argument("--force", action="store_true", help="off: end another owner's bench mode")
    q.add_argument("--waive", nargs="*", default=[],
                   help="off: items (container or unit names) that may stay unrestored")
    q.add_argument("--reason", default="manual")
    q.add_argument("--max", help="manual on (required): restore after this long, e.g. 2h; "
                   "a dead-man timer also restores if the owner process goes away")

    g = sub.add_parser("gate", help="is the machine quiet? exit 0 pass, 75 wait, 2 abort")
    g.add_argument("--token")
    g.add_argument("--session")
    g.add_argument("--duration", type=float, default=600)
    g.add_argument("--vram-ref", type=float)
    g.add_argument("--wait", type=float, default=0, help="retry for up to this many seconds")

    b = sub.add_parser("baseline", help="measure and validate the idle baseline (>= 600 s)")
    b.add_argument("--seconds", type=int)
    sub.add_parser("cooldown", help="wait until cool against the baseline (fail closed)")

    r = sub.add_parser("run", help="deprecated (use `with`): start a session from a plan")
    r.add_argument("plan")
    r.add_argument("--follow", action="store_true",
                   help="show the log; Ctrl-C or closing the terminal stops and restores")
    rs = sub.add_parser("resume", help="deprecated: resume a session from its journal")
    rs.add_argument("session")
    rs.add_argument("--follow", action="store_true")
    st = sub.add_parser("stop", help="deprecated: stop a running session (restore follows)")
    st.add_argument("session")
    a = sub.add_parser("aggregate", help="deprecated: summarise a session")
    a.add_argument("session")
    sub.add_parser("sessions", help="deprecated: list sessions")
    sub.add_parser("recover", help="boot-time recovery: restore if the owner is gone")
    sub.add_parser("swap-reset", help="empty swap through the root helper (sudo -n); "
                   "exit 0 done, 1 failed or refused, 3 no helper")

    # Leases: the main interface. One JSON object on stdout; exit 0 ok, 1 not clean or
    # incomplete, 2 usage, 3 refused, 4 needs a person, 5 lease lost, 75 not yet.
    w = sub.add_parser("with", help="prepare the machine, run CMD under a lease as its own "
                       "supervised unit, restore when it ends (the main entry point)")
    _lease_opts(w)
    w.add_argument("--follow", action="store_true",
                   help="wait until the lease ends; Ctrl-C or a closed terminal ends it")
    w.add_argument("command", nargs=argparse.REMAINDER, help="-- CMD...")
    pr = sub.add_parser("prepare", help="manual use: hold a lease without a command "
                        "(needs --owner-pid or --idle)")
    _lease_opts(pr)
    pr.add_argument("--owner-pid", type=int,
                    help="the lease ends once this process has gone")
    rt = sub.add_parser("restore", help="end a lease now and restore the machine")
    rt.add_argument("--token", required=True)
    rd = sub.add_parser("ready", help="between iterations: cool-down and gate; exit 0 "
                        "ready, 75 not yet, 4 needs a person, 5 lease lost")
    rd.add_argument("--token", required=True)
    rd.add_argument("--duration", type=float, required=True,
                    help="seconds the next iteration will take (timers due within it wait)")
    rd.add_argument("--wait", help="keep trying for up to this long (default 3m)")
    rd.add_argument("--swap-reset-above", type=float, metavar="MIB",
                    help="empty swap first (root helper) when more than this is in use")
    wi = sub.add_parser("window", help="a measured window: open, then close for the verdict")
    wi.add_argument("action", choices=["open", "close"])
    wi.add_argument("--token", required=True)
    wi.add_argument("--window", help="close: the id that open returned")
    wi.add_argument("--duration", type=float, default=0.0,
                    help="open: seconds the window will last (timers due within it wait)")
    ex = sub.add_parser("exec", help="run an extra own process as a unit bound to the lease")
    ex.add_argument("--token", required=True)
    ex.add_argument("--name", help="unit label (default: the command's name)")
    ex.add_argument("command", nargs=argparse.REMAINDER, help="-- CMD...")
    rc = sub.add_parser("record", help="the machine-state record now")
    rc.add_argument("--token", required=True)
    rc.add_argument("--public", action="store_true", help="the public part only")
    rc.add_argument("--out", help="also write it to this new file")
    sub.add_parser("status", help="bench mode and the current lease (read-only)")

    lr = sub.add_parser("lease-run", help=argparse.SUPPRESS)
    lr.add_argument("--session", required=True)
    lb = sub.add_parser("lease-baseline", help=argparse.SUPPRESS)
    lb.add_argument("--session", required=True)
    lb.add_argument("--reason", default="re-baseline")
    lb.add_argument("--cooled", action="store_true")
    le = sub.add_parser("lease-exec", help=argparse.SUPPRESS)
    le.add_argument("--session", required=True)
    le.add_argument("command", nargs=argparse.REMAINDER)
    ls = sub.add_parser("lease-sample", help=argparse.SUPPRESS)
    ls.add_argument("--session", required=True)
    ls.add_argument("--window", required=True)

    d = sub.add_parser("drive", help=argparse.SUPPRESS)
    d.add_argument("--session-dir", required=True)
    d.add_argument("--token", required=True)
    d.add_argument("--unit", required=True)
    dm = sub.add_parser("deadman", help=argparse.SUPPRESS)
    dm.add_argument("--session-dir", required=True)
    dm.add_argument("--token", required=True)
    dm.add_argument("--unit", required=True)
    dmm = sub.add_parser("deadman-manual", help=argparse.SUPPRESS)
    dmm.add_argument("--token", help="omitted for a lease: read from its folder")
    dmm.add_argument("--session", required=True)
    dmm.add_argument("--deadline", type=float, required=True)
    return ap


def _lease_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max", required=True,
                   help="hard cap on the lease (e.g. 2h; 1 s to 24 h)")
    p.add_argument("--idle", help="end the lease when no token call comes within this long")
    p.add_argument("--wait-lease",
                   help="wait up to this long for another lease or session to end")
    p.add_argument("--owner-approved", metavar="WHO_AND_WHEN",
                   help="needed for --max above 2 h: who approved it and when (recorded)")
    p.add_argument("--toggle", action="append", default=[], metavar="K=V",
                   help="gpu_clock_lock=MIN,MAX, cpu_turbo=on|off or swappiness=N "
                   "(root helper)")
    p.add_argument("--keep-project", action="append", default=[], metavar="NAME",
                   help="keep this running compose project running for this lease only, "
                   "on top of the profile's containers.keep_projects (repeatable)")
    p.add_argument("--harness", metavar="DIR",
                   help="the caller's git repository: its commit and dirty state are "
                   "recorded, and a dirty tree makes the run not publishable")
    p.add_argument("--subject", choices=["ollama"],
                   help="what the lease measures: `ollama` makes the profile's live Ollama "
                   "the subject (its CPU and GPU count as the benchmark's own)")
    p.add_argument("--ollama-model", action="append", default=[], metavar="NAME",
                   help="with --subject ollama: a model the benchmark loads (repeatable); "
                   "restore unloads these, and only these")


LEASE_CMDS = ("with", "prepare", "restore", "ready", "window", "exec", "record", "status",
              "lease-run", "lease-baseline", "lease-sample", "lease-exec")


def main(argv: list[str] | None = None, host: Host | None = None) -> int:
    args = build().parse_args(argv)
    host = host or Host()
    try:
        prof = profile.load(args.profile)
    except (OSError, profile.ProfileError) as e:
        print(f"bench: profile: {e}", file=sys.stderr)
        return 2
    os.umask(0o077)
    out = lambda d: print(json.dumps(d, indent=1, sort_keys=True, default=str))
    if args.cmd in LEASE_CMDS:
        return _lease_cmd(host, prof, args, out)
    q = Quiet(host, prof, _log)
    try:
        if args.cmd == "probe":
            out(probe.snapshot(host, prof))
        elif args.cmd == "identity":
            repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            out({"software": identity.software(host, prof, repo),
                 "platform": probe.platform(host),
                 "gpu": probe.gpu(host) if profile.has_gpu(prof) else None,
                 "gpu_power": identity.gpu_power(host, prof)})
        elif args.cmd == "quiet":
            return _quiet(host, prof, q, args, out)
        elif args.cmd == "gate":
            r = gate.wait_for(host, prof, q, args.token, args.session, args.duration,
                              args.vram_ref, max_s=args.wait, log=_log)
            out(r)
            return gate.EXIT[r["verdict"]]
        elif args.cmd == "baseline":
            if q.state() is None:
                _log("turn bench mode on first (quiet on)")
                return 2
            r = thermal.baseline(host, prof, thermal.baseline_path(prof), args.seconds, _log)
            out({k: v for k, v in r.items() if k not in ("series", "snapshot_before",
                                                           "snapshot_after")})
            return 0 if r["valid"] else 1
        elif args.cmd == "cooldown":
            b, why = thermal.usable_baseline(host, prof, thermal.baseline_path(prof))
            if not b:
                _log(why)
                return 2
            r = thermal.cooldown(host, prof, b, None, _log)
            out(r)
            return 0 if r["result"] == "cool" else 1
        elif args.cmd in ("run", "resume"):
            info = supervise.launch(host, prof, args.profile,
                                 args.plan if args.cmd == "run" else None,
                                 resume=args.session if args.cmd == "resume" else None,
                                 log=_log)
            out(info)
            if args.follow:
                return supervise.follow(host, info["unit"], log=_log)
        elif args.cmd == "stop":
            unit = supervise.unit_names(prof, args.session)["driver"]
            r = host.run(["systemctl", "--user", "stop", unit], timeout=600)
            return 0 if r.ok else 1
        elif args.cmd == "aggregate":
            from . import aggregate
            sdir = args.session if os.path.isdir(args.session) else \
                os.path.join(prof["paths"]["results_dir"], args.session)
            path = aggregate.write(sdir)
            print(path)
        elif args.cmd == "sessions":
            root = prof["paths"]["results_dir"]
            for s in sorted(os.listdir(root)) if os.path.isdir(root) else []:
                print(s)
        elif args.cmd == "swap-reset":
            rec = q.swap_reset()
            out(rec)
            return 0 if rec["ok"] else 1
        elif args.cmd == "recover":
            return supervise.recover(host, prof, log=_log)
        elif args.cmd == "drive":
            from . import driver
            return driver.Driver(host, prof, args.profile, args.session_dir, args.token,
                                 args.unit).run()
        elif args.cmd == "deadman":
            return supervise.deadman(host, prof, args.session_dir, args.token, args.unit,
                                  log=_log)
        elif args.cmd == "deadman-manual":
            token = args.token or (leasefile.load(prof, args.session) or {}).get("token")
            if not token:
                _log(f"dead-man: no lease {args.session}; disarming")
                supervise.disarm_deadman(host, prof, args.session)
                return 0
            return supervise.manual_deadman(host, prof, token, args.session, args.deadline,
                                         log=_log)
    except (QuietError, lease.LeaseError, LeakError) as e:
        _log(str(e))
        return 3
    return 0


def _quiet(host, prof, q: Quiet, args, out) -> int:
    if args.action == "status":
        out(q.status())
    elif args.action == "check":
        dev = q.check()
        out({"deviations": dev})
        return 1 if dev else 0
    elif args.action == "on":
        try:
            max_s = parse_duration(args.max or "")
        except ValueError as e:
            _log(f"quiet on needs --max DURATION (e.g. 2h): {e}")
            return 2
        token = lease.new_token()
        session = f"manual-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(host.now()))}"
        owner = lease.owner_for_pid(host, args.owner_pid or os.getppid(), token, session)
        deadline = host.now() + max_s
        q.on(owner)
        try:
            supervise.arm_manual_deadman(host, prof, args.profile, token, session, deadline)
        except BaseException as e:
            _log("cannot arm the dead-man timer; restoring")
            q.off(token=token, reason="dead-man not armed")
            if isinstance(e, SessionAbort):
                raise QuietError(str(e)) from e
            raise
        out({"token": token, "session": session, "owner_pid": owner["pid"],
             "until": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(deadline)),
             "note": "end with: quiet off --token TOKEN"})
    elif args.action == "off":
        st = q.state()
        rec = leasefile.find(prof, args.token) if args.token else \
            leasefile.load(prof, args.session) if args.session else None
        if args.session and not args.token:
            # The session is not a secret (unit names carry it), so it is taken only from
            # the lease's own units (its ExecStopPost). A guard against mistakes, not a
            # security boundary: a same-user process can name a unit under the marker.
            if not cgroups.self_is_own(host, leasefile.marker(prof, args.session)):
                _log("quiet off --session is only for the lease's own units; "
                     "use --token, or bench restore")
                return 3
        if args.session and rec is None:
            _log(f"no lease {args.session}; nothing done")
            return 1
        if rec is not None and not args.force and not args.waive:
            # A lease's token (its unit's ExecStopPost, for one): end the lease, which stops
            # its units, restores and writes the restore record.
            ok = supervise.finish_lease(host, prof, rec,
                                        _stop_reason(args.reason, rec, host.now()), log=_log)
            return 0 if ok else 1
        ok = q.off(token=args.token, force=args.force, waive=args.waive, reason=args.reason)
        if ok and rec is not None:
            supervise.finish_lease(host, prof, rec, args.reason, log=_log)
        if ok and st and str(st["owner"].get("session", "")).startswith("manual-"):
            supervise.disarm_deadman(host, prof, st["owner"]["session"])
        return 0 if ok else 1
    elif args.action == "reconcile":
        out({"deviations": q.reconcile(args.token)})
    return 0


def _stop_reason(reason: str, rec: dict | None = None, now: float | None = None) -> str:
    """In a unit's ExecStopPost, why the unit ended (systemd sets SERVICE_RESULT). A
    timeout is RuntimeMaxSec only at the lease's deadline; before it, the unit was being
    stopped and outlasted TimeoutStopSec."""
    res = os.environ.get("SERVICE_RESULT")
    if reason != "stop-post" or not res:
        return reason
    if res == "timeout":
        deadline = (rec or {}).get("deadline")
        if deadline is not None and now is not None and now < float(deadline) - 1:
            return "lease unit stop timed out (TimeoutStopSec)"
        return "maximum duration reached (RuntimeMaxSec)"
    if res == "success":
        return "lease unit ended"
    return (f"lease unit ended: {res} ({os.environ.get('EXIT_CODE', '')} "
            f"{os.environ.get('EXIT_STATUS', '')})").replace(" ( )", "")


def _command(rest: list[str]) -> list[str]:
    return rest[1:] if rest and rest[0] == "--" else list(rest)


def _lease_cmd(host, prof, args, out) -> int:
    """The lease commands: one JSON object on stdout, logs on stderr."""
    from . import leases
    from .errors import LeakError as _Leak

    def usage(msg: str) -> int:
        _log(msg)
        out({"error": msg})
        return leases.USAGE
    try:
        if args.cmd in ("with", "prepare"):
            try:
                max_s = parse_duration(args.max)
                idle_s = parse_duration(args.idle) if args.idle else None
                wait_s = parse_duration(args.wait_lease) if args.wait_lease else 0
                toggles = leases.parse_toggles(args.toggle)
            except ValueError as e:
                return usage(str(e))
            if args.cmd == "with":
                cmd = _command(args.command)
                if not cmd:
                    return usage("with needs a command: bench with --max DUR -- CMD...")
                rc, res = leases.start(host, prof, args.profile, mode="with", max_s=max_s,
                                       idle_s=idle_s, toggles=toggles, command=cmd,
                                       wait_lease_s=wait_s, follow=args.follow,
                                       cwd=os.getcwd(), owner_approved=args.owner_approved,
                                       keep_projects=args.keep_project,
                                       harness=args.harness, subject=args.subject,
                                       ollama_models=args.ollama_model, log=_log)
            else:
                if args.owner_pid is None and idle_s is None:
                    return usage("prepare needs --owner-pid PID or --idle DUR (an owner)")
                rc, res = leases.start(host, prof, args.profile, mode="prepare",
                                       max_s=max_s, idle_s=idle_s, owner_pid=args.owner_pid,
                                       toggles=toggles, wait_lease_s=wait_s,
                                       cwd=os.getcwd(), owner_approved=args.owner_approved,
                                       keep_projects=args.keep_project,
                                       harness=args.harness, subject=args.subject,
                                       ollama_models=args.ollama_model, log=_log)
        elif args.cmd == "restore":
            rc, res = leases.restore(host, prof, args.token, log=_log)
        elif args.cmd == "ready":
            try:
                wait_s = parse_duration(args.wait) if args.wait else None
            except ValueError as e:
                return usage(str(e))
            rc, res = leases.ready(host, prof, args.token, args.duration, wait_s,
                                   args.swap_reset_above, log=_log)
        elif args.cmd == "window":
            if args.action == "open":
                rc, res = leases.window_open(host, prof, args.token, args.duration, log=_log)
            else:
                if not args.window:
                    return usage("window close needs --window ID")
                rc, res = leases.window_close(host, prof, args.token, args.window, log=_log)
        elif args.cmd == "exec":
            rc, res = leases.exec_unit(host, prof, args.token, _command(args.command),
                                       name=args.name, cwd=os.getcwd(), log=_log)
        elif args.cmd == "record":
            try:
                rc, res = leases.make_record(host, prof, args.token, args.public, args.out)
            except FileExistsError:
                return usage(f"{args.out} exists")
        elif args.cmd == "status":
            rc, res = 0, leases.status(host, prof)
        elif args.cmd == "lease-run":
            return leases.run(host, prof, args.profile, args.session, log=_log)
        elif args.cmd == "lease-baseline":
            return leases.baseline_job(host, prof, args.session, args.reason, args.cooled,
                                       log=_log)
        elif args.cmd == "lease-exec":
            return leases.exec_with_env(host, prof, args.session, _command(args.command))
        elif args.cmd == "lease-sample":
            return leases.sample_window(host, prof, args.session, args.window)
        else:
            return usage(f"unknown command {args.cmd}")
    except leases.LeaseLost as e:
        _log(f"lease lost: {e}")
        out({"error": "lease lost", "reason": str(e)})
        return leases.LOST
    except leases.NotYet as e:
        _log(str(e))
        out({"ready": False, "phase": "preparing", "reasons": [str(e)]})
        return leases.NOT_YET
    except _Leak as e:
        _log(str(e))
        out({"error": str(e)})
        return leases.REFUSED
    out(res)
    return rc
