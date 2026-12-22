"""Append-only session journal (JSONL, fsync per record) and resume.

Records:
  session        the plan, seed and slot order (first record)
  start          an attempt of a slot began (with its iteration directory)
  end            an attempt ended: clean | contaminated | failed | gate-timeout |
                 cool-timeout | interrupted
  requeue        a replacement slot was added for a non-clean attempt
  dropped        a slot reached the retry cap and gets no replacement
  session-end    every slot is settled
  baseline       an adopted idle baseline (the first one is the session's reference)
  baseline-rejected  a new baseline warmer than the first by more than the margin

Nothing is ever rewritten. A driver restarted on the same session replays the journal:
an attempt with a start but no end is closed as `interrupted` and re-queued.
"""
from __future__ import annotations

from .store import append_jsonl, read_jsonl, utcnow

CLEAN = "clean"


class Journal:
    def __init__(self, path: str):
        self.path = path

    def append(self, kind: str, **kw) -> dict:
        rec = {"kind": kind, "at": utcnow(), **kw}
        append_jsonl(self.path, rec)
        return rec

    def records(self) -> list[dict]:
        return read_jsonl(self.path)


class Schedule:
    """The slot list rebuilt from journal records (pure, testable)."""

    def __init__(self, records: list[dict]):
        self.slots: list[dict] = []
        self.ends: dict[int, dict] = {}
        self.open: dict[int, dict] = {}
        self.dropped: set[int] = set()
        self.finished = False
        self.session: dict | None = None
        for r in records:
            self.apply(r)

    def apply(self, r: dict) -> None:
        k = r["kind"]
        if k == "session":
            self.session = r
            self.slots = [dict(s) for s in r["order"]]
        elif k == "start":
            self.open[r["slot"]] = r
        elif k == "end":
            self.open.pop(r["slot"], None)
            self.ends[r["slot"]] = r
        elif k == "requeue":
            self._insert(r["new"])
        elif k == "dropped":
            self.dropped.add(r["slot"])
        elif k == "session-end":
            self.finished = True

    def _insert(self, slot: dict) -> None:
        """A replacement runs at the end of its own round, so every round stays a complete
        block."""
        pos = next((i for i, s in enumerate(self.slots) if s["round"] > slot["round"]),
                   len(self.slots))
        self.slots.insert(pos, slot)

    def next_slot_id(self) -> int:
        return 1 + max((s["slot"] for s in self.slots), default=0)

    def pending(self) -> list[dict]:
        return [s for s in self.slots if s["slot"] not in self.ends]

    def interrupted(self) -> list[dict]:
        return list(self.open.values())

    def replacement(self, slot: dict, retry_cap: int) -> dict | None:
        """The replacement for a non-clean slot, or None at the retry cap."""
        tries = slot.get("try", 0) + 1
        if tries > retry_cap:
            return None
        return {"slot": self.next_slot_id(), "round": slot["round"], "config": slot["config"],
                "try": tries, "replaces": slot["slot"]}


def initial_order(order: list[tuple[int, str]]) -> list[dict]:
    return [{"slot": i + 1, "round": r, "config": c, "try": 0}
            for i, (r, c) in enumerate(order)]
