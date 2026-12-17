"""Plan: the configurations, rounds and order of a session.

Ordering uses randomised complete blocks: every round runs every configuration once, in an
order drawn from the recorded seed. With `design = "abba"` (exactly two configurations,
for binary infrastructure toggles) each round runs A B B A, the starting arm drawn from the
seed. The order of cases inside a workload is never shuffled (prefix caches make it
matter).
"""
from __future__ import annotations

import hashlib
import random
import secrets
import tomllib

WORKLOADS = {"dry-sleep", "dry-cpu", "command", "llama-server"}
TOGGLES = {"gpu_clock_lock", "cpu_turbo"}


class PlanError(ValueError):
    pass


def load(path: str) -> dict:
    with open(path, "rb") as f:
        raw = f.read()
    plan = tomllib.loads(raw.decode())
    plan["_sha256"] = hashlib.sha256(raw).hexdigest()
    return validate(plan)


def validate(plan: dict) -> dict:
    s = plan.setdefault("session", {})
    s.setdefault("name", "session")
    s.setdefault("purpose", "measure")
    s.setdefault("design", "rcb")
    s.setdefault("rounds", 3)
    s.setdefault("warmup", 1)
    s.setdefault("iteration_budget_s", 1800)
    s.setdefault("gate_duration_s", 600)
    s.setdefault("retry_cap", None)
    s.setdefault("max_s", 86400)
    if s.get("seed") is None:
        s["seed"] = secrets.randbits(32)
    if s["purpose"] not in ("measure", "one-off", "test"):
        raise PlanError("session.purpose must be measure, one-off or test")
    s.setdefault("thermal", True)
    s.setdefault("swap_reset", False)
    if not isinstance(s["swap_reset"], bool):
        raise PlanError("session.swap_reset must be true or false")
    # Between rounds, empty swap again when more than this many MiB are in use (None: never).
    s.setdefault("swap_reset_round_mib", None)
    v = s["swap_reset_round_mib"]
    if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
        raise PlanError("session.swap_reset_round_mib must be a number of MiB, at least 0")
    # Before a slot at risk of swap traffic (the run's first slot, a retry, or the slot after
    # one that moved swap pages or first launched its configuration), empty swap when more
    # than this many MiB are in use (None: never). A failed reset is recorded, not fatal.
    s.setdefault("swap_reset_slot_mib", None)
    v = s["swap_reset_slot_mib"]
    if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
        raise PlanError("session.swap_reset_slot_mib must be a number of MiB, at least 0")
    # vm.swappiness for the whole session (None: left alone); restored with bench mode.
    s.setdefault("swappiness", None)
    v = s["swappiness"]
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 100):
        raise PlanError("session.swappiness must be a whole number from 0 to 100")
    s.setdefault("require_cpu_energy", False)
    if not isinstance(s["require_cpu_energy"], bool):
        raise PlanError("session.require_cpu_energy must be true or false")
    if not s["thermal"] and s["purpose"] != "test":
        raise PlanError("only a test session may skip the baseline and cool-down")
    if s["purpose"] == "one-off" and int(s["rounds"]) != 1:
        raise PlanError("a one-off session (for example a cold start) has exactly one round")
    if s["purpose"] == "measure" and not 3 <= int(s["rounds"]) <= 5:
        raise PlanError("a measuring session repeats every configuration 3 to 5 times")
    if int(s["rounds"]) < 1:
        raise PlanError("rounds must be at least 1")
    cfgs = plan.get("config") or []
    if not cfgs:
        raise PlanError("no [[config]] entries")
    ids = [c.get("id") for c in cfgs]
    if None in ids or len(set(ids)) != len(ids):
        raise PlanError("every config needs a unique id")
    for c in cfgs:
        if c.get("workload") not in WORKLOADS:
            raise PlanError(f"{c['id']}: workload must be one of {sorted(WORKLOADS)}")
        c.setdefault("params", {})
        c.setdefault("toggles", {})
        bad = set(c["toggles"]) - TOGGLES
        if bad:
            raise PlanError(f"{c['id']}: unknown toggles {sorted(bad)}")
        if c["workload"] == "llama-server" and not c["params"].get("model"):
            raise PlanError(f"{c['id']}: a model workload must name its model file")
    if s["design"] == "abba" and len(cfgs) != 2:
        raise PlanError("design abba needs exactly two configurations")
    if s["design"] not in ("rcb", "abba"):
        raise PlanError("session.design must be rcb or abba")
    return plan


def order(ids: list[str], rounds: int, seed: int, design: str = "rcb") -> list[tuple[int, str]]:
    out = []
    for r in range(1, rounds + 1):
        rng = random.Random(f"{seed}:{r}")
        if design == "abba":
            a, b = ids if rng.random() < 0.5 else list(reversed(ids))
            block = [a, b, b, a]
        else:
            block = list(ids)
            rng.shuffle(block)
        out += [(r, c) for c in block]
    return out
