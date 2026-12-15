"""Command line. Run `bench.py --help` (or the host's wrapper) for the commands."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import aggregate, driver, gate, lease, probe, profile, thermal
from .hostio import Host
from .quiet import Quiet, QuietError


def _log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} bench: {m}", file=sys.stderr, flush=True)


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

    d = sub.add_parser("drive", help=argparse.SUPPRESS)
    d.add_argument("--session-dir", required=True)
    d.add_argument("--token", required=True)
    d.add_argument("--unit", required=True)
    dm = sub.add_parser("deadman", help=argparse.SUPPRESS)
    dm.add_argument("--session-dir", required=True)
    dm.add_argument("--token", required=True)
    dm.add_argument("--unit", required=True)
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
            out({"software": probe.software(host, prof, repo),
                 "platform": probe.platform(host), "gpu": probe.gpu(host)})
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
            info = driver.launch(host, prof, args.profile,
                                 args.plan if args.cmd == "run" else None,
                                 resume=args.session if args.cmd == "resume" else None,
                                 log=_log)
            out(info)
            if args.follow:
                return driver.follow(host, info["unit"], log=_log)
        elif args.cmd == "stop":
            unit = driver.unit_names(prof, args.session)["driver"]
            r = host.run(["systemctl", "--user", "stop", unit], timeout=600)
            return 0 if r.ok else 1
        elif args.cmd == "aggregate":
            sdir = args.session if os.path.isdir(args.session) else \
                os.path.join(prof["paths"]["results_dir"], args.session)
            path = aggregate.write(sdir)
            print(path)
        elif args.cmd == "sessions":
            root = prof["paths"]["results_dir"]
            for s in sorted(os.listdir(root)) if os.path.isdir(root) else []:
                print(s)
        elif args.cmd == "recover":
            return driver.recover(host, prof, log=_log)
        elif args.cmd == "drive":
            return driver.Driver(host, prof, args.profile, args.session_dir, args.token,
                                 args.unit).run()
        elif args.cmd == "deadman":
            return driver.deadman(host, prof, args.session_dir, args.token, args.unit,
                                  log=_log)
    except (QuietError, lease.LeaseError, aggregate.LeakError) as e:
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
        token = lease.new_token()
        session = f"manual-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        owner = lease.owner_for_pid(host, args.owner_pid or os.getppid(), token, session)
        q.on(owner)
        out({"token": token, "session": session, "owner_pid": owner["pid"],
             "note": "end with: quiet off --token TOKEN"})
    elif args.action == "off":
        return 0 if q.off(token=args.token, force=args.force, waive=args.waive,
                          reason=args.reason) else 1
    elif args.action == "reconcile":
        out({"deviations": q.reconcile(args.token)})
    return 0
