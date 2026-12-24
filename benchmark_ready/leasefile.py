"""A lease's files under `<state_dir>/leases/<session>/` (mode 700).

- `lease.json`: the lease (token, unit, mode, limits, phase, end), written by the front
  end that creates it, by the lease unit and by whoever finishes it, never by token calls.
- `heartbeat.json`: the time of the last token call (renewed by every one).
- `units.jsonl`: every unit started under the lease (exec, window sampler, baseline), so
  restore can stop them before it puts the machine back.
- `ready.json`: what `bench ready` carries between calls (cool-down start, last window end,
  warmer baselines).
- `record-prepare.json`, `record-restore.json`, `baseline.json`, `windows/<id>/`.

Used by the restore paths, so it imports no session or workload code.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os

from . import probe
from .hostio import Host
from .store import append_jsonl, ensure_private_dir, read_json, read_jsonl, write_json_atomic

ACTIVE = ("active", "activating", "reloading", "deactivating")
PREPARING = ("starting", "lock", "quiet-on", "toggles", "baseline", "cool-down", "gate")
HELD = ("running", "held")


def root(prof: dict) -> str:
    return os.path.join(prof["paths"]["state_dir"], "leases")


def lease_dir(prof: dict, session: str) -> str:
    return os.path.join(root(prof), session)


def marker(prof: dict, session: str) -> str:
    return f"{prof['units']['prefix']}-{session}"


def create(prof: dict, rec: dict) -> dict:
    ensure_private_dir(root(prof))
    d = lease_dir(prof, rec["session"])
    os.mkdir(d, 0o700)
    rec = {**rec, "dir": d}
    save(rec)
    return rec


def save(rec: dict) -> None:
    write_json_atomic(os.path.join(rec["dir"], "lease.json"), rec)


def load(prof: dict, session: str) -> dict | None:
    if not session or "/" in session or session.startswith("."):
        return None
    return read_json(os.path.join(lease_dir(prof, session), "lease.json"))


def all_leases(prof: dict) -> list[dict]:
    r = root(prof)
    out = []
    for s in sorted(os.listdir(r)) if os.path.isdir(r) else []:
        rec = load(prof, s)
        if rec:
            out.append(rec)
    return sorted(out, key=lambda x: x.get("created_epoch") or 0)


def find(prof: dict, token: str | None) -> dict | None:
    if not token:
        return None
    return next((x for x in all_leases(prof) if x.get("token") == token), None)


def unit_active(host: Host, unit: str | None) -> bool:
    return bool(unit) and probe.unit_state(host, unit)["ActiveState"] in ACTIVE


def beat(host: Host, rec: dict) -> None:
    write_json_atomic(os.path.join(rec["dir"], "heartbeat.json"), {"at": host.now()})


def idle_for(host: Host, rec: dict) -> float:
    """Seconds since the last token call, or since the lease was held (or created)."""
    hb = read_json(os.path.join(rec["dir"], "heartbeat.json"), {}) or {}
    marks = [float(x) for x in (hb.get("at"), rec.get("running_epoch"))
             if x is not None]
    last = max(marks) if marks else float(rec.get("created_epoch") or host.now())
    return max(0.0, host.now() - last)


def add_unit(rec: dict, unit: str, kind: str) -> None:
    append_jsonl(os.path.join(rec["dir"], "units.jsonl"), {"unit": unit, "kind": kind})


def units(rec: dict) -> list[dict]:
    return read_jsonl(os.path.join(rec["dir"], "units.jsonl"))


def ready_state(rec: dict) -> dict:
    return read_json(os.path.join(rec["dir"], "ready.json"), {}) or {}


def save_ready_state(rec: dict, st: dict) -> None:
    write_json_atomic(os.path.join(rec["dir"], "ready.json"), st)


# The claim: one file created with O_EXCL by the front end before it starts a lease's unit,
# removed when the lease ends. Two `with` calls cannot both pass it. Reading the holder and
# acting on it (taking over a stale claim, releasing one's own) happen under `claim.lock`,
# so a front end never removes a claim another has just made.
CLAIM = "claim.json"
CLAIM_LOCK = "claim.lock"
CLAIM_STALE_S = 300  # a claim whose lease never started its unit for this long is stale


@contextlib.contextmanager
def _claim_lock(prof: dict):
    ensure_private_dir(root(prof))
    fd = os.open(os.path.join(root(prof), CLAIM_LOCK), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # releases the lock


def claim(host: Host, prof: dict, session: str) -> bool:
    with _claim_lock(prof):
        try:
            fd = os.open(os.path.join(root(prof), CLAIM),
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            json.dump({"session": session, "at": host.now()}, f)
            f.flush()
            os.fsync(f.fileno())
        return True


def claim_holder(prof: dict) -> dict | None:
    path = os.path.join(root(prof), CLAIM)
    if not os.path.exists(path):
        return None
    return read_json(path) or {"session": None, "at": 0}


def release_claim(prof: dict, session: str) -> None:
    with _claim_lock(prof):
        h = claim_holder(prof)
        if h is not None and h.get("session") == session:
            try:
                os.unlink(os.path.join(root(prof), CLAIM))
            except FileNotFoundError:
                pass


def claim_stale(host: Host, prof: dict, h: dict) -> bool:
    """The holder ended, or its front end died before (or just after) starting its unit."""
    rec = load(prof, h.get("session") or "")
    if rec is None:
        return host.now() - float(h.get("at") or 0) > CLAIM_STALE_S
    if rec.get("ended_at"):
        return True
    if unit_active(host, rec.get("unit")):
        return False
    started = float(rec.get("created_epoch") or h.get("at") or 0)
    return rec.get("phase") != "starting" or host.now() - started > CLAIM_STALE_S


def drop_stale_claim(host: Host, prof: dict) -> None:
    with _claim_lock(prof):
        h = claim_holder(prof)
        if h is not None and claim_stale(host, prof, h):
            try:
                os.unlink(os.path.join(root(prof), CLAIM))
            except FileNotFoundError:
                pass


def summary(host: Host, rec: dict) -> dict:
    """The lease as `bench status` shows it: never the token."""
    out = {k: rec.get(k) for k in ("session", "unit", "mode", "phase", "progress",
                                   "phase_at", "created_at", "deadline_at", "running_at",
                                   "ended_at", "end_reason", "result", "cmd_rc", "restored",
                                   "idle_s", "owner_pid", "dir", "baseline_gate",
                                   "first_gate")}
    out["unit_active"] = unit_active(host, rec.get("unit"))
    # Not ended, yet no unit runs it: its front end died, or the unit never started.
    out["stale"] = not rec.get("ended_at") and not out["unit_active"]
    if not rec.get("ended_at"):
        out["remaining_s"] = round(max(0.0, float(rec["deadline"]) - host.now()), 1)
        # --idle counts only once the lease is held: 0 whilst it prepares.
        out["idle_for_s"] = round(idle_for(host, rec), 1) \
            if rec.get("running_epoch") is not None else 0.0
    rs = ready_state(rec)
    if rs.get("progress"):
        out["ready"] = rs["progress"]
    return out
