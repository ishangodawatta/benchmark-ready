"""sampler: a 1 Hz time series for one iteration.

GPU values come from one long-running `nvidia-smi -lms 1000` (not a process per second),
each stamped with the monotonic time it was read (`gpu_mono`), not the time the record is
written, so GPU energy is integrated on the readings' own times.
Each record: GPU temperature, power, SM clock, utilisation, memory, throttle reasons and the
enforced power limit; CPU package temperature; per-core frequency summary; system CPU idle since the previous
sample; swap pages; the cumulative CPU seconds of every live-service cgroup; major faults of
the measured process if known. Fans are read through the laptop's SMM interface, which
stalls the CPU, so they are sampled only every `sensors.fan_sample_s` (0: never).
On a machine whose profile has no GPU, nvidia-smi is never started and `gpu`, `gpu_mono`
and `gpu_apps` are null.
"""
from __future__ import annotations

import json
import threading

from . import cgroups, probe
from .hostio import Host
from .profile import has_gpu


class Sampler:
    def __init__(self, host: Host, prof: dict, path: str, interval: float = 1.0,
                 pid_fn=None):
        self.host, self.prof, self.path, self.interval = host, prof, path, interval
        self.pid_fn = pid_fn
        self._stop = threading.Event()
        # (monotonic time read, parsed reading): one attribute, replaced in one store, so
        # a record never pairs a reading with another reading's time.
        # Until nvidia-smi's first reading arrives, every GPU value is unread: null, never
        # an empty object that a reader could take for a reading.
        self._gpu: tuple[float | None, dict] = (
            None, {f.replace(".", "_"): None for f in probe.GPU_SAMPLE_FIELDS})
        self._prev_cpu = None
        self._threads: list[threading.Thread] = []
        self._smi = None
        self.count = 0
        self.gpu = has_gpu(prof)
        self.live = cgroups.live_cgroups(host, prof)
        fs = float(prof["sensors"].get("fan_sample_s", 10))
        self.fan_every = 0 if fs <= 0 else max(1, round(fs / interval))

    def _read_smi(self) -> None:
        f = probe.GPU_SAMPLE_FIELDS
        try:
            self._smi = self.host.popen(["nvidia-smi", f"--query-gpu={','.join(f)}",
                                         "--format=csv,noheader,nounits", "-lms", "1000"])
        except OSError:
            return
        for line in self._smi.stdout:
            if self._stop.is_set():
                break
            self._gpu = (round(self.host.monotonic(), 3), probe.parse_gpu_csv(line, f))

    def _major_faults(self) -> int | None:
        pid = self.pid_fn() if self.pid_fn else None
        s = self.host.read(f"/proc/{pid}/stat") if pid else None
        if not s:
            return None
        try:
            return int(s.rsplit(")", 1)[1].split()[9])
        except (IndexError, ValueError):
            return None

    def record(self, n: int | None) -> dict:
        """One sample. `n` is its index (fans and GPU processes are read only every few);
        None reads neither."""
        cur = probe.cpu_times(self.host)
        idle = None
        prev = self._prev_cpu
        if prev and cur and cur[0] > prev[0]:
            idle = round(100.0 * (cur[1] - prev[1]) / (cur[0] - prev[0]), 1)
        self._prev_cpu = cur
        gpu_mono, gpu = self._gpu
        rec = {
            "t": round(self.host.now(), 3),
            "mono": round(self.host.monotonic(), 3),  # the energy readings' clock
            "gpu": dict(gpu) if self.gpu else None,
            "gpu_mono": gpu_mono,  # when that GPU reading was taken
            "cpu_package_c": probe.cpu_package_c(self.host, self.prof),
            "core_mhz": probe.core_freqs_mhz(self.host),
            "cpu_idle_pct": idle,
            "swap_pages": probe.swap_pages(self.host),
            "live_cpu_s": cgroups.cgroup_cpu(self.host, self.live),
            "major_faults": self._major_faults(),
        }
        if n is not None and self.fan_every and n % self.fan_every == 0:
            rec["fans_rpm"] = probe.fans_rpm(self.host, self.prof)
        if n is not None and n % 5 == 0:
            rec["gpu_apps"] = probe.gpu_apps(self.host) if self.gpu else None
        return rec

    def _loop(self) -> None:
        with open(self.path, "a", encoding="utf-8") as out:
            n = 0
            self._prev_cpu = probe.cpu_times(self.host)
            while not self._stop.is_set():
                rec = self.record(n)
                out.write(json.dumps(rec, sort_keys=True) + "\n")
                out.flush()
                self.count += 1
                n += 1
                self._stop.wait(self.interval)

    def start(self) -> Sampler:
        for fn in ((self._read_smi,) if self.gpu else ()) + (self._loop,):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._smi is not None:
            self._smi.terminate()
            try:
                self._smi.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self._smi.kill()
        for t in self._threads:
            t.join(timeout=5)
