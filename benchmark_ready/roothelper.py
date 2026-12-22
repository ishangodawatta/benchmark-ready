"""The narrow root helper (`root/bench-root-helper`, run with `sudo -n`): root toggles, the
swap reset and the CPU energy reading. Only the verbs the installed helper accepts are used
here; `root/sudoers.example` allows exactly those.

Toggles are recorded in the quiet state by `quiet` before the helper runs, so every restore
path can undo them; this module only runs the helper.
"""
from __future__ import annotations

import os

from . import probe
from .errors import QuietError
from .hostio import Host, Result
from .store import utcnow

# Per-configuration toggles a plan may ask for (`[[config]] toggles`).
TOGGLES = ("gpu_clock_lock", "cpu_turbo")
# Toggles that hold for the whole session, not per configuration.
SESSION_TOGGLES = ("swappiness",)
NO_TURBO = "/sys/devices/system/cpu/intel_pstate/no_turbo"
SWAPPINESS = "/proc/sys/vm/swappiness"


class RootHelper:
    def __init__(self, host: Host, prof: dict, log=None):
        self.host, self.prof = host, prof
        self.log = log or (lambda m: None)

    def installed(self) -> bool:
        helper = self.prof["root"]["helper"]
        return bool(helper) and os.path.exists(helper)

    def run(self, *args: str, timeout: float = 30) -> Result:
        """Raises QuietError when no helper is installed; otherwise the helper's result."""
        helper = self.prof["root"]["helper"]
        if not self.installed():
            raise QuietError("root helper not installed (root.helper in the profile)")
        return self.host.run(["sudo", "-n", helper, *args], timeout=timeout)

    def original(self, kind: str) -> str | None:
        """The value a toggle restores to, read before it is applied (None: not needed)."""
        if kind == "cpu_turbo":
            return probe.first_line(self.host, NO_TURBO)
        if kind == "swappiness":
            return probe.first_line(self.host, SWAPPINESS)
        return None

    def apply(self, kind: str, value) -> Result:
        if kind == "gpu_clock_lock":
            return self.run("gpu-lock-clocks", str(int(value[0])), str(int(value[1])))
        if kind == "cpu_turbo":
            return self.run("cpu-turbo", "on" if value else "off")
        if kind == "swappiness":
            return self.run("swappiness", str(int(value)))
        raise QuietError(f"unknown toggle {kind}")

    def undo(self, t: dict) -> bool:
        """Put a recorded toggle back (idempotent). False if it could not be."""
        try:
            if t["kind"] == "gpu_clock_lock":
                return self.run("gpu-reset-clocks").ok
            if t["kind"] == "cpu_turbo":
                return self.run("cpu-turbo", "off" if t.get("original") == "1" else "on").ok
            if t["kind"] == "swappiness" and str(t.get("original", "")).isdigit():
                return self.run("swappiness", str(t["original"])).ok
        except QuietError:
            return False
        return False

    def swap_reset(self) -> dict:
        """Empty swap (swapoff -a, then always swapon -a), so pages swapped out earlier do
        not swap back in whilst measuring. Raises QuietError when the helper is not
        installed or the reset is refused before swap is touched; `ok` is False when sudo or
        the helper refused or failed."""
        # A model loaded in the live Ollama would be forced back into RAM or fight swapoff
        # for it, so it must be empty; unknown counts as loaded. Only a profile that names
        # no live Ollama at all (neither URL nor unit) has nothing to ask.
        live = self.prof["live"]
        if live["ollama_url"] or live["ollama_unit"]:
            loaded = probe.ollama_loaded(self.host, live["ollama_url"])
        else:
            loaded = []
        if loaded is None:
            raise QuietError("swap reset refused: cannot tell whether Ollama has a model "
                             "loaded")
        if loaded:
            raise QuietError(f"swap reset refused: Ollama has a model loaded ({loaded})")
        m0 = probe.meminfo(self.host)
        r = self.run("swap-reset", timeout=660)  # the helper allows swapoff 600 s
        m1 = probe.meminfo(self.host)
        before, after = m0["swap_used_mib"], m1["swap_used_mib"]
        rec = {"ok": r.ok, "rc": r.rc, "output": (r.out + r.err).strip()[-500:],
               "before_swap_used_mib": before, "after_swap_used_mib": after,
               "before_swap_total_mib": m0["swap_total_mib"],
               "after_swap_total_mib": m1["swap_total_mib"], "at": utcnow()}
        self.log(f"swap reset: {'ok' if r.ok else 'FAILED'}; swap in use {before} -> "
                 f"{after} MiB ({rec['output']})")
        return rec

    def cpu_energy(self) -> Result | None:
        """The read-only `cpu-energy` verb's result; None without a helper."""
        try:
            return self.run("cpu-energy", timeout=10)
        except QuietError:
            return None
