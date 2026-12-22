"""Panel brightness and sound volume in bench mode: dimmed and muted on entry, put back on
restore through the current graphical session (logind and wpctl). Without a graphical
session (for example after a reboot before login) the originals stay pending in the state
directory and are applied later, by boot recovery once someone logs in or by the next
`quiet off` or `quiet on`; after a day they are dropped and kept as a note in the history.
"""
from __future__ import annotations

import os
from collections.abc import Callable

from . import probe
from .hostio import Host
from .store import ensure_private_dir, read_json, utcnow, write_json_atomic, write_json_new

PENDING_MAX_S = 24 * 3600


class Display:
    def __init__(self, host: Host, prof: dict, state_dir: str, log=None):
        self.host, self.prof = host, prof
        self.history = os.path.join(state_dir, "history")
        # Brightness and volume that could not be put back yet. Kept apart from the state so
        # the lease is released.
        self.pending_path = os.path.join(state_dir, "display-pending.json")
        self.log = log or (lambda m: None)

    def record(self) -> dict:
        """The values to put back, read before bench mode changes them."""
        vol = probe.volume(self.host)
        return {"brightness": probe.brightness(self.host, self.prof),
                "volume": vol["volume"] if vol else None,
                "muted": vol["muted"] if vol else None,
                "session": probe.graphical_session(self.host)}

    def set_brightness(self, value: int, session: str | None) -> bool:
        dev = self.prof["display"]["backlight"]
        if not dev:
            return True
        path = "/org/freedesktop/login1/session/auto"
        if session:
            r = self.host.run(["busctl", "call", "org.freedesktop.login1",
                               "/org/freedesktop/login1", "org.freedesktop.login1.Manager",
                               "GetSession", "s", session])
            if r.ok and '"' in r.out:
                path = r.out.split('"')[1]
        for _ in range(5):
            r = self.host.run(["busctl", "call", "org.freedesktop.login1", path,
                               "org.freedesktop.login1.Session", "SetBrightness", "ssu",
                               "backlight", dev, str(int(value))])
            if not r.ok:
                return False
            if probe.brightness(self.host, self.prof) == int(value):
                return True
            self.host.sleep(0.5)
        return False

    def set_volume(self, vol: float | None, muted: bool | None) -> bool:
        """Set and read back: wpctl sometimes exits 0 without applying an absolute volume,
        so retry a few times and report failure if it never takes."""
        for _ in range(5):
            if vol is not None:
                self.host.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{vol:.2f}"])
            if muted is not None:
                self.host.run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@",
                               "1" if muted else "0"])
            now = probe.volume(self.host)
            if now and (vol is None or abs(now["volume"] - vol) < 0.006) and \
                    (muted is None or now["muted"] == muted):
                return True
            self.host.sleep(0.5)
        return False

    def quiet(self, d: dict, event: Callable[..., None]) -> None:
        """Dim and mute, as the profile says; `d` is the recorded display. Anything that
        cannot be done is noted through `event` and left alone."""
        if d["brightness"] is None:
            event("display", note="no backlight reading; panel left alone")
        elif not d["session"]:
            event("display", note="no graphical session; panel left alone")
        elif not self.set_brightness(self.prof["display"]["brightness"], d["session"]):
            event("display", note="SetBrightness refused")
        if d["volume"] is None:
            event("display", note="no audio sink; volume left alone")
        elif not self.set_volume(float(self.prof["display"]["volume"]), True):
            event("display", note="wpctl refused")

    def restore(self, d: dict) -> dict[str, str]:
        """Brightness and volume as recorded, through the current graphical session (the
        recorded one may be gone after a reboot). Without one: pending."""
        results: dict[str, str] = {}
        try:
            sess = probe.graphical_session(self.host)
            if d.get("brightness") is not None:
                if sess is None:
                    results["display:brightness"] = "pending (no graphical session)"
                elif self.set_brightness(d["brightness"], sess):
                    results["display:brightness"] = "ok"
                else:
                    results["display:brightness"] = "SetBrightness refused"
            if d.get("volume") is not None:
                if self.set_volume(d["volume"], d.get("muted")):
                    results["display:volume"] = "ok"
                elif sess is None:
                    results["display:volume"] = "pending (no graphical session)"
                else:
                    results["display:volume"] = "not applied (read back differs)"
        except Exception as e:  # noqa: BLE001
            results["display"] = f"error: {e!r}"
        return results

    def leave_pending(self, d: dict, session: str | None) -> None:
        write_json_atomic(self.pending_path,
                          {"brightness": d.get("brightness"), "volume": d.get("volume"),
                           "muted": d.get("muted"), "session": session,
                           "since": utcnow(), "since_epoch": self.host.now()})
        self.log("display left pending until a graphical session exists")

    def pending(self) -> dict | None:
        """Brightness and volume still to put back. After a day they are dropped (kept as a
        note in the history): by then someone has set the panel and sound by hand."""
        d = read_json(self.pending_path, None)
        if d is None:
            return None
        if self.host.now() - float(d.get("since_epoch") or 0) > PENDING_MAX_S:
            ensure_private_dir(self.history)
            stamp = utcnow().replace(":", "").replace("+0000", "Z")
            note = os.path.join(self.history, f"{stamp}-display-expired.json")
            if not os.path.exists(note):
                write_json_new(note, {**d, "dropped_at": utcnow(),
                                      "note": "pending display older than 24 h; not applied"})
            os.unlink(self.pending_path)
            self.log("pending display older than 24 h dropped; see the history")
            return None
        return d

    def apply_pending(self) -> bool:
        """True when nothing is pending (any more)."""
        d = self.pending()
        if d is None:
            return True
        res = self.restore(d)
        if all(v.startswith("ok") for v in res.values()):
            os.unlink(self.pending_path)
            self.log("pending display restored")
            return True
        return False

    def drop_pending(self) -> None:
        """The new bench-mode state carries the pending originals now."""
        os.unlink(self.pending_path)
