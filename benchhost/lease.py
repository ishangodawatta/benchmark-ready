"""Ownership of bench mode.

Two locks, two jobs:

- `StateLock` (flock on `state.lock`) serialises every change to the quiet state, so two
  sessions can never interleave their `on`, `off` or `reconcile`.
- The lease itself is the `owner` record in the state file: a session token plus either the
  systemd unit that runs the driver or a process (pid and start time). Bench mode can be
  ended only with the token, when the owner is provably dead, or with `--force`.

`GpuLock` is held by the driver for the whole session, so other GPU benchmark tooling that
uses the same lock file waits instead of running alongside.
"""
from __future__ import annotations

import fcntl
import os
import secrets

from . import probe
from .hostio import Host


class LeaseError(RuntimeError):
    """Another live session owns bench mode."""


class _Flock:
    def __init__(self, path: str):
        self.path = path
        self.fd: int | None = None

    def acquire(self, host: Host, timeout: float = 0, poll: float = 1.0) -> bool:
        os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        waited = 0.0
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                if waited >= timeout:
                    os.close(self.fd)
                    self.fd = None
                    return False
                host.sleep(poll)
                waited += poll

    def release(self) -> None:
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None


class StateLock(_Flock):
    def __init__(self, path: str, host: Host):
        super().__init__(path)
        self.host = host

    def __enter__(self):
        if not self.acquire(self.host, timeout=600, poll=0.5):
            raise LeaseError(f"state lock {self.path} held for over 10 minutes")
        return self

    def __exit__(self, *exc):
        self.release()


class GpuLock(_Flock):
    pass


def new_token() -> str:
    return secrets.token_hex(8)


def owner_for_unit(unit: str, token: str, session: str) -> dict:
    return {"kind": "unit", "unit": unit, "token": token, "session": session}


def owner_for_pid(host: Host, pid: int, token: str, session: str) -> dict:
    return {"kind": "pid", "pid": pid, "starttime": probe.proc_starttime(host, pid),
            "token": token, "session": session}


def owner_alive(host: Host, owner: dict, boot_id: str | None) -> bool:
    """True only when the owner is provably still running. A different boot means dead."""
    if boot_id is not None and probe.boot_id(host) not in (None, boot_id):
        return False
    if owner.get("kind") == "unit":
        r = host.run(["systemctl", "--user", "show", "-p", "ActiveState", "--value",
                      owner["unit"]], timeout=10)
        if not r.ok:
            return True  # cannot tell: treat as alive (fail closed for the other session)
        return r.out.strip() in ("active", "activating", "reloading")
    if owner.get("kind") == "pid":
        st = probe.proc_starttime(host, int(owner["pid"]))
        return st is not None and st == owner.get("starttime")
    return True


def authorise(host: Host, state: dict, token: str | None, force: bool) -> tuple[bool, str]:
    owner = state.get("owner") or {}
    if force:
        return True, "forced"
    if token and token == owner.get("token"):
        return True, "owner"
    if not owner_alive(host, owner, state.get("boot_id")):
        return True, "owner dead"
    who = owner.get("unit") or f"pid {owner.get('pid')}"
    return False, f"bench mode is held by {who} (session {owner.get('session')})"
