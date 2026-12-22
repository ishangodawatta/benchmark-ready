"""Command line. Run `bench.py --help` (or the host's wrapper) for the commands."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

# Restore paths (quiet, deadman, deadman-manual, recover) must not depend on the session or
# workload code: driver and aggregate are imported only by the commands that need them.
from . import gate, identity, lease, probe, profile, supervise, thermal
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

    r = sub.add_parser("run", help="start a session from a plan (transient systemd unit)")
    r.add_argument("plan")
    r.add_argument("--follow", action="store_true",
                   help="show the log; Ctrl-C or closing the terminal stops and restores")
    rs = sub.add_parser("resume", help="resume a session from its journal")
    rs.add_argument("session")
    rs.add_argument("--follow", action="store_true")
    st = sub.add_parser("stop", help="stop a running session (restore follows)")
    st.add_argument("session")
    a = sub.add_parser("aggregate", help="summarise a session (private and public)")
    a.add_argument("session")
    sub.add_parser("sessions", help="list sessions")
    sub.add_parser("recover", help="boot-time recovery: restore if the owner is gone")
    sub.add_parser("swap-reset", help="empty swap through the root helper (sudo -n); "
                   "exit 0 done, 1 failed or refused, 3 no helper")

    d = sub.add_parser("drive", help=argparse.SUPPRESS)
    d.add_argument("--session-dir", required=True)
    d.add_argument("--token", required=True)
    d.add_argument("--unit", required=True)
    dm = sub.add_parser("deadman", help=argparse.SUPPRESS)
    dm.add_argument("--session-dir", required=True)
    dm.add_argument("--token", required=True)
    dm.add_argument("--unit", required=True)
    dmm = sub.add_parser("deadman-manual", help=argparse.SUPPRESS)
    dmm.add_argument("--token", required=True)
    dmm.add_argument("--session", required=True)
    dmm.add_argument("--deadline", type=float, required=True)
    return ap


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
    q = Quiet(host, prof, _log)
    try:
        if args.cmd == "probe":
            out(probe.snapshot(host, prof))
        elif args.cmd == "identity":
            repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            out({"software": identity.software(host, prof, repo),
                 "platform": probe.platform(host), "gpu": probe.gpu(host),
                 "gpu_power": identity.gpu_power(host)})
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
            return supervise.manual_deadman(host, prof, args.token, args.session, args.deadline,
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
        ok = q.off(token=args.token, force=args.force, waive=args.waive, reason=args.reason)
        if ok and st and str(st["owner"].get("session", "")).startswith("manual-"):
            supervise.disarm_deadman(host, prof, st["owner"]["session"])
        return 0 if ok else 1
    elif args.action == "reconcile":
        out({"deviations": q.reconcile(args.token)})
    return 0
