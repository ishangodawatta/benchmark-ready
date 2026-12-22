"""Swap during a session: emptied through the root helper at the start, before rounds and
before slots as the plan asks, so pages swapped out earlier do not swap back in whilst
measuring. The rules for what a reset's result means are pure functions here; `SwapResets`
runs them for the driver and journals every check and reset.
"""
from __future__ import annotations

from collections.abc import Callable

from . import probe
from .errors import QuietError, SessionAbort
from .journal import Journal
from .quiet import Quiet
from .store import utcnow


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


class SwapResets:
    """The plan's swap resets (`[session]` swap_reset, swap_reset_round_mib,
    swap_reset_slot_mib) for one driver run. `beat(seconds, what)` renews the dead-man's
    deadline before a reset, which may take minutes."""

    def __init__(self, q: Quiet, journal: Journal, session: dict, beat: Callable,
                 log=lambda m: None):
        self.q, self.journal, self.s, self.beat, self.log = q, journal, session, beat, log
        self.start_rec: dict | None = None  # the reset at the start, for the manifest
        self.slot_rec: dict | None = None  # the check just before the current slot
        self.checked = False  # a slot's swap check has run in this driver run

    def at_start(self) -> None:
        """With session.swap_reset, empty swap after the machine is quiet (most memory
        free) and before the baseline. Fails closed: no helper, no sudo, or a failed or
        refused reset ends the session."""
        self.start_rec = None
        if not self.s["swap_reset"]:
            return
        self.beat(900, "swap reset")
        try:
            rec = self.q.swap_reset()
        except QuietError as e:
            raise SessionAbort(f"swap reset unavailable: {e}") from e
        self.start_rec = rec
        if not rec["ok"]:
            raise SessionAbort(f"swap reset failed: {rec['output']}")
        if swap_left_off(rec):
            raise SessionAbort(f"swap reset left swap off: {rec['output']}")

    def before_round(self, round_: int) -> None:
        """With session.swap_reset_round_mib, empty swap again before a new round once more
        than that is in use. Same checks and failure as the reset at the start (Ollama must
        be empty, helper and sudo needed); any failure ends the session."""
        limit = self.s["swap_reset_round_mib"]
        if limit is None:
            return
        used = probe.meminfo(self.q.host)["swap_used_mib"]
        if used is not None and used <= limit:
            self.journal.append("swap-check", round=round_, swap_used_mib=round(used, 1),
                                limit_mib=limit)
            return
        self.log(f"round {round_}: swap in use {used} MiB (limit {limit}); resetting")
        self.beat(900, "swap reset")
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

    def before_slot(self, slot: dict, prev_slot: dict | None) -> None:
        """With session.swap_reset_slot_mib, check swap before every slot and empty it once
        more than that is in use. Each check is journalled (`swap-check` or `swap-reset`,
        with the slot, trigger label and floor) and kept for the slot's result. A reset
        refused before swap was touched (swap_reset_refused) is recorded and the session
        carries on, the contamination rule judging the slot; any other failure, or swap
        left off, ends the session through the normal restore path."""
        self.slot_rec = None
        floor = self.s["swap_reset_slot_mib"]
        if floor is None:
            return
        trigger = slot_swap_trigger(slot, prev_slot, not self.checked)
        self.checked = True
        used = probe.meminfo(self.q.host)["swap_used_mib"]
        ctx = {"slot": slot["slot"], "round": slot["round"], "trigger": trigger,
               "floor_mib": floor}
        if used is not None and used <= floor:
            rec = {**ctx, "swap_used_mib": round(used, 1)}
            self.journal.append("swap-check", **rec)
            self.slot_rec = {"action": "check", **rec}
            return
        self.log(f"slot {slot['slot']} ({trigger}): swap in use {used} MiB (floor {floor}); "
                 "resetting")
        self.beat(900, "swap reset")
        try:
            rec = self.q.swap_reset()
        except QuietError as e:
            rec = {"ok": False, "rc": None, "output": str(e),
                   "refused": str(e).startswith("swap reset refused"),
                   "before_swap_used_mib": used, "after_swap_used_mib": None, "at": utcnow()}
        rec = {**ctx, **rec, "refused": swap_reset_refused(rec)}
        self.journal.append("swap-reset", **rec)
        self.slot_rec = {"action": "reset", **rec}
        if rec["ok"] and not swap_left_off(rec):
            return
        if rec["refused"]:
            self.log(f"swap reset before slot {slot['slot']} refused; carrying on (the "
                     "contamination rule judges the slot)")
            return
        what = "left swap off" if rec["ok"] else "failed"
        raise SessionAbort(f"swap reset before slot {slot['slot']} {what}: {rec['output']}")
