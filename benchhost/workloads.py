"""Workload adapters. Each one owns starting its subject, the uncounted warm-up and the
measurement; none touches machine state or gates.

Interface: prepare() once per configuration (frozen settings, kept in the session), then
per iteration start() -> warmup(n) -> measure() -> stop(). measure() returns
{"metrics": {name: [values]}, ...}; the aggregator summarises each launch first.

Processes started here live in the driver's cgroup or in transient units named after the
session, so gate and contamination checks recognise them as the benchmark's own.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import time

from . import probe
from .hostio import Host


class WorkloadError(RuntimeError):
    pass


class Workload:
    kind = ""

    def __init__(self, host: Host, prof: dict, cfg: dict, ctx: dict):
        self.host, self.prof, self.cfg, self.ctx = host, prof, cfg, ctx
        self.p = cfg.get("params", {})
        self.log = ctx.get("log", lambda m: None)

    def prepare(self) -> dict:
        return {}

    def identity(self) -> dict:
        return {"workload": self.kind}

    def start(self, iter_dir: str) -> dict:
        return {}

    def warmup(self, n: int) -> None:
        pass

    def measure(self) -> dict:
        raise NotImplementedError

    def stop(self) -> None:
        pass

    def pid(self) -> int | None:
        return None


class DrySleep(Workload):
    """No model: sleeps. Exercises the whole loop without load."""
    kind = "dry-sleep"

    def measure(self) -> dict:
        t = time.monotonic()
        self.host.sleep(float(self.p.get("seconds", 1)))
        return {"metrics": {"wall_s": [time.monotonic() - t]}}


class DryCpu(Workload):
    """No model: hashes a small buffer for a fixed amount of work."""
    kind = "dry-cpu"

    def _work(self) -> float:
        buf = b"\0" * (1 << 20)
        t = time.monotonic()
        h = hashlib.sha256()
        for _ in range(int(self.p.get("mib", 64))):
            h.update(buf)
        return time.monotonic() - t

    def warmup(self, n: int) -> None:
        for _ in range(n):
            self._work()

    def measure(self) -> dict:
        reps = int(self.p.get("reps", 3))
        walls = [self._work() for _ in range(reps)]
        mib = int(self.p.get("mib", 64))
        return {"metrics": {"wall_s": walls, "mib_per_s": [mib / w for w in walls]}}


class Command(Workload):
    """Any external measurement: runs `argv`, whose last stdout line is JSON with a
    "metrics" object. `warmup_argv` (optional) runs uncounted first."""
    kind = "command"

    def _run(self, argv: list[str]) -> dict:
        r = self.host.run(argv, timeout=float(self.p.get("timeout_s", 3600)))
        if not r.ok:
            raise WorkloadError(f"command failed ({r.rc}): {r.err.strip()[-300:]}")
        try:
            return json.loads(r.out.strip().splitlines()[-1])
        except (ValueError, IndexError) as e:
            raise WorkloadError("command printed no JSON result") from e

    def identity(self) -> dict:
        return {"workload": self.kind, "command": os.path.basename(self.p["argv"][0]),
                "identity": self.p.get("identity", {})}

    def warmup(self, n: int) -> None:
        if self.p.get("warmup_argv"):
            for _ in range(n):
                self._run(self.p["warmup_argv"])

    def measure(self) -> dict:
        return self._run(self.p["argv"])


INVENTED = ("The Hollins family keeps a shared list of chores, school pick-ups and "
            "appointments. On Tuesdays Wren takes the bins out, Otto walks the dog before "
            "breakfast, and the piano lesson moves to four o'clock during the winter term. ")


class LlamaServer(Workload):
    """llama-server with frozen offload flags, launched as a transient unit bound to the
    driver. Figures per launch: reload (process start to the first token of the first
    request, with page-cache residency measured before the launch) and warm fixed-token
    prompt and generation rates after W uncounted warm-up requests.

    params: binary, model, flags (list; must fix the GPU/CPU split, no --fit),
    port, n_predict, prompt_repeats, reps, cache ("warm" or "cold"), max_runtime_s."""
    kind = "llama-server"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.unit: str | None = None
        self.port = int(self.p.get("port", 18180))

    def prepare(self) -> dict:
        flags = [str(x) for x in self.p.get("flags", [])]
        joined = " ".join(flags)
        if re.search(r"(^|\s)(--fit|-fit|-fitt)(\s|$)", joined):
            raise WorkloadError("flags must freeze the split (-ngl, -ot or --n-cpu-moe), "
                                "not --fit: free VRAM would decide it per launch")
        if not re.search(r"(^|\s)(-ngl|--n-gpu-layers|--gpu-layers)(\s|$)", joined):
            raise WorkloadError("flags must set -ngl explicitly")
        return {"flags": flags}

    def shards(self) -> list[str]:
        return probe.model_shards(self.p["model"])

    def identity(self) -> dict:
        v = self.host.run([self.p["binary"], "--version"], timeout=30)
        ldd = self.host.run(["ldd", self.p["binary"]], timeout=30)
        libs = {}
        for line in ldd.out.splitlines() if ldd.ok else []:
            m = re.match(r"\s*(lib(?:cudart|cublas|cublasLt|ggml-cuda)\S*)\s*=>\s*(\S+)", line)
            if m:
                libs[m.group(1)] = os.path.basename(os.path.realpath(m.group(2)))
        return {"workload": self.kind,
                "server_version": (v.out + v.err).strip()[-400:] or None,
                "cuda_libs": libs,
                "model": [probe.hf_identity(s) for s in self.shards()],
                "flags": self.ctx.get("frozen", {}).get("flags"),
                "sampling": {"temperature": 0, "ignore_eos": True,
                             "n_predict": int(self.p.get("n_predict", 128))}}

    def _req(self, n_predict: int) -> dict:
        prompt = "Summarise the household notes below in three bullet points.\n\n" + \
            INVENTED * int(self.p.get("prompt_repeats", 125))
        body = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": False,
                "temperature": 0, "seed": 1, "ignore_eos": True}
        return self.host.http_json(f"http://127.0.0.1:{self.port}/completion",
                                   timeout=900, body=body)

    def start(self, iter_dir: str) -> dict:
        shards = self.shards()
        out: dict = {}
        if self.p.get("cache", "warm") == "cold":
            probe.evict_page_cache(shards)
        out["page_cache_residency"] = probe.page_cache_residency(self.host, shards)
        if self.p.get("cache") == "cold" and (out["page_cache_residency"] or 1) > 0.01:
            raise WorkloadError(f"cold start wanted but {out['page_cache_residency']:.1%} "
                                "of the model is cached")
        self.unit = f"{self.ctx['unit_base']}-srv-{self.ctx['slot']}"
        argv = [self.p["binary"], "-m", self.p["model"], *self.ctx["frozen"]["flags"],
                "--host", "127.0.0.1", "--port", str(self.port)]
        with open(os.path.join(iter_dir, "server.cmd"), "w") as f:
            f.write(shlex.join(argv) + "\n")
        t0 = time.monotonic()
        r = self.host.run(["systemd-run", "--user", f"--unit={self.unit}", "--collect",
                           "--quiet", "-p", f"BindsTo={self.ctx['driver_unit']}",
                           "-p", f"After={self.ctx['driver_unit']}",
                           "-p", f"RuntimeMaxSec={int(self.p.get('max_runtime_s', 3600))}",
                           "-p", "StandardOutput=journal", *argv], timeout=60)
        if not r.ok:
            raise WorkloadError(f"cannot start server: {r.err.strip()}")
        deadline = t0 + float(self.p.get("load_timeout_s", 600))
        while True:
            try:
                if self.host.http_json(f"http://127.0.0.1:{self.port}/health",
                                       timeout=2).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001 - not up yet
                pass
            st = probe.unit_state(self.host, f"{self.unit}.service")
            if st["ActiveState"] not in ("active", "activating"):
                raise WorkloadError(f"server unit ended ({st['ActiveState']})")
            if time.monotonic() > deadline:
                raise WorkloadError("server did not become healthy in time")
            self.host.sleep(0.25)
        out["health_s"] = time.monotonic() - t0
        self._req(1)
        out["reload_first_token_s"] = time.monotonic() - t0
        out["gpu_after_load"] = probe.gpu(self.host, ["memory.used", "memory.free"])
        return out

    def warmup(self, n: int) -> None:
        for _ in range(n):
            self._req(int(self.p.get("n_predict", 128)))

    def measure(self) -> dict:
        pp, tg = [], []
        for _ in range(int(self.p.get("reps", 3))):
            t = self._req(int(self.p.get("n_predict", 128)))["timings"]
            pp.append(t["prompt_per_second"])
            tg.append(t["predicted_per_second"])
        return {"metrics": {"prompt_tps": pp, "gen_tps": tg}}

    def pid(self) -> int | None:
        if not self.unit:
            return None
        r = self.host.run(["systemctl", "--user", "show", "-p", "MainPID", "--value",
                           f"{self.unit}.service"])
        return int(r.out.strip()) if r.ok and r.out.strip().isdigit() and \
            r.out.strip() != "0" else None

    def stop(self) -> None:
        if self.unit:
            self.host.run(["systemctl", "--user", "stop", f"{self.unit}.service"], timeout=60)
            self.unit = None


REGISTRY = {c.kind: c for c in (DrySleep, DryCpu, Command, LlamaServer)}


def make(host: Host, prof: dict, cfg: dict, ctx: dict) -> Workload:
    return REGISTRY[cfg["workload"]](host, prof, cfg, ctx)
