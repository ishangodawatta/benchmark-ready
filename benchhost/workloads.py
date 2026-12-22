"""Workload adapters. Each one owns starting its subject, the uncounted warm-up and the
measurement; none touches machine state or gates.

Interface: prepare() once per configuration (frozen settings, kept in the session), then
per iteration start() -> warmup(n) -> measure() -> stop(). measure() returns
{"metrics": {name: [values]}, ...}; the aggregator summarises each launch first.

Processes started here live in the driver's cgroup or in transient units named after the
session, so gate and contamination checks recognise them as the benchmark's own.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shlex
import time

from . import modelfiles, probe
from .hostio import Host
from .store import read_json, write_json_atomic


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

    def prehash(self) -> None:
        """Hash whatever the identity needs, before the session's first cool-down (the
        driver calls it at every start and resume); identity() inside a slot never
        hashes."""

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


# Every request uses the same seed (sampling is greedy at temperature 0 anyway).
REQUEST_SEED = 1
# CUDA libraries an `ldd` line may name: runtime, BLAS, the ggml CUDA backend, the driver.
CUDA_LIB = re.compile(r"\s*(lib(?:cudart|cublasLt|cublas|ggml-cuda|cuda|nvrtc)[.-]\S*)"
                      r"\s*=>\s*(.*)$")


def _flag_value(flags: list[str], names: tuple[str, ...]) -> str | None:
    """The value of the last of `names` in an argv list (`-x V` or `--x=V`); '' if it has
    none; None if absent."""
    val = None
    for i, x in enumerate(flags):
        head, eq, tail = x.partition("=")
        if eq and head in names:
            val = tail
        elif x in names:
            nxt = flags[i + 1] if i + 1 < len(flags) else ""
            val = "" if nxt.startswith("-") and not nxt.lstrip("-").isdigit() else nxt
    return val


class LlamaServer(Workload):
    """llama-server with frozen offload flags, launched as a transient unit bound to the
    driver. Figures per launch: reload (process start to the first token of the first
    request, with page-cache residency measured before the launch) and warm fixed-token
    prompt and generation rates after W uncounted warm-up requests.

    params: binary, model, flags (list; must contain `--fit off`, -ngl, -c and -np 1, and
    any MoE override in full; `--flag=value` forms are accepted), port, n_predict, prompt_repeats, prompt_n (expected prompt tokens;
    else the first request fixes it), reps, cache ("warm" or "cold"), max_runtime_s,
    fit_output (optional file holding the llama-fit-params output the flags came from),
    env (optional table of environment variables for the server and its identity calls,
    for example LD_LIBRARY_PATH for a build that bundles its CUDA runtime), log_verbosity
    (optional whole number passed as --log-verbosity). The server's journal is saved as
    server.log in the iteration folder after each launch."""
    kind = "llama-server"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.unit: str | None = None
        self.port = int(self.p.get("port", 18180))
        self._pid: int | None = None
        self.iter_dir: str | None = None
        self.prompt_n: int | None = int(self.p["prompt_n"]) if "prompt_n" in self.p else None

    def prepare(self) -> dict:
        flags = [str(x) for x in self.p.get("flags", [])]
        fit = _flag_value(flags, ("--fit", "-fit"))
        if fit != "off":
            raise WorkloadError("flags must contain `--fit off`: with fitting on, free VRAM "
                                "would decide the GPU/CPU split per launch")
        for x in flags:
            head = x.partition("=")[0]
            if head.startswith(("-fit", "--fit")) and head not in ("--fit", "-fit"):
                raise WorkloadError(f"{x} is a fitting option; freeze the split instead")
        if not _flag_value(flags, ("-ngl", "--n-gpu-layers", "--gpu-layers")):
            raise WorkloadError("flags must set -ngl explicitly")
        ctx = _flag_value(flags, ("-c", "--ctx-size"))
        if not ctx or not ctx.isdigit() or int(ctx) == 0:
            raise WorkloadError("flags must set -c to a fixed context size")
        # One slot: /props then reports the planned context, and no request shares it.
        if _flag_value(flags, ("-np", "--parallel")) != "1":
            raise WorkloadError("flags must set -np 1 (one slot holding the planned context)")
        for names in (("--n-cpu-moe", "-ncmoe"), ("-ot", "--override-tensor")):
            v = _flag_value(flags, names)
            if v == "":
                raise WorkloadError(f"{names[0]} needs its value")
        lv = self.p.get("log_verbosity")
        if lv is not None and (isinstance(lv, bool) or not isinstance(lv, int) or lv < 0):
            raise WorkloadError("params.log_verbosity must be a whole number, at least 0")
        out = {"flags": flags, "n_ctx": int(ctx), "n_parallel": 1, "env": self._env()}
        # Fail before the first slot, not once per slot, if the build cannot load its CUDA
        # libraries.
        self._cuda_libs()
        if self.p.get("fit_output"):
            with open(self.p["fit_output"], "rb") as f:
                raw = f.read()
            out["fit_output"] = {"path": self.p["fit_output"],
                                 "sha256": hashlib.sha256(raw).hexdigest(),
                                 "text": raw.decode(errors="replace")[-4000:]}
        return out

    def shards(self) -> list[str]:
        return modelfiles.model_shards(self.p["model"])

    HASHES = "file-sha256.json"

    def _hashes(self) -> dict:
        """The session's record of file hashes (path, size, mtime), so a resume does not
        hash a multi-GB model again; in memory when there is no session directory."""
        if "hashes" not in self.ctx:
            sdir = self.ctx.get("sdir")
            self.ctx["hashes"] = read_json(os.path.join(sdir, self.HASHES), {}) if sdir else {}
        return self.ctx["hashes"]

    def prehash(self) -> None:
        h = self._hashes()
        before = json.dumps(h, sort_keys=True)
        modelfiles.cached_sha256(self.p["binary"], h)
        for s in self.shards():
            modelfiles.hf_identity(s, h)
        if self.ctx.get("sdir") and json.dumps(h, sort_keys=True) != before:
            write_json_atomic(os.path.join(self.ctx["sdir"], self.HASHES), h)

    def _env(self) -> dict[str, str]:
        """params.env, validated: names as the shell knows them, string values on one line."""
        env = self.p.get("env", {})
        if not isinstance(env, dict):
            raise WorkloadError("params.env must be a table of NAME = \"value\"")
        for k, v in env.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                raise WorkloadError(f"params.env: {k!r} is not a variable name")
            if not isinstance(v, str):
                raise WorkloadError(f"params.env: {k} must be a string")
            if "\n" in v or "\0" in v:
                raise WorkloadError(f"params.env: {k} contains a newline or NUL")
        return dict(env)

    def _backends(self) -> list[str]:
        """ggml CUDA backends loaded at run time (GGML_BACKEND_DL builds): libggml-cuda*.so
        beside the binary or in the build's lib directory."""
        d = os.path.dirname(os.path.realpath(self.p["binary"]))
        found: list[str] = []
        for cand in (d, os.path.join(os.path.dirname(d), "lib")):
            for f in sorted(glob.glob(os.path.join(cand, "libggml-cuda*.so*"))):
                if os.path.isfile(f) and \
                        os.path.realpath(f) not in {os.path.realpath(x) for x in found}:
                    found.append(f)
        return found

    def _cuda_libs(self) -> dict:
        """CUDA libraries the binary and any run-time CUDA backend link, from `ldd` under
        params.env: soname -> resolved path (each backend under its own file name). Fails
        closed when any of them is not found (`=> not found`) or ldd fails: a server that
        cannot load its CUDA runtime would fall back or crash per launch."""
        env = self._env()
        libs: dict[str, str] = {}
        missing = []
        for target in [self.p["binary"], *self._backends()]:
            r = self.host.run(["ldd", target], timeout=30, env=env)
            if not r.ok:
                raise WorkloadError(f"ldd failed for {os.path.basename(target)}: "
                                    f"{r.err.strip()[-200:]}")
            if target != self.p["binary"]:
                libs[os.path.basename(target)] = target
            for line in r.out.splitlines():
                m = CUDA_LIB.match(line)
                if not m:
                    continue
                res = m.group(2).strip()
                if res.startswith("not found") or not res.startswith("/"):
                    missing.append(f"{m.group(1)} (for {os.path.basename(target)})")
                    continue
                libs[m.group(1)] = res.split()[0]
        if missing:
            raise WorkloadError("CUDA libraries not found for the server: "
                                + ", ".join(missing) + "; set params.env, for example "
                                "LD_LIBRARY_PATH")
        return libs

    def identity(self) -> dict:
        env = self._env()
        v = self.host.run([self.p["binary"], "--version"], timeout=30, env=env)
        paths = self._cuda_libs()
        opts = self._build_options()
        frozen = self.ctx.get("frozen", {})
        # True: a CUDA library or backend is linked, or the CMake cache says GGML_CUDA;
        # False: the cache says it is not and nothing CUDA is linked; None: unknown (no
        # cache, nothing found), which blocks publishing.
        if paths or str((opts or {}).get("GGML_CUDA", "")).upper() in ("ON", "1", "TRUE",
                                                                     "YES"):
            cuda_build: bool | None = True
        else:
            cuda_build = False if opts is not None else None
        return {"workload": self.kind,
                "server_version": (v.out + v.err).strip()[-400:] or None,
                "binary": os.path.realpath(self.p["binary"]),
                "binary_sha256": modelfiles.cached_sha256(self.p["binary"], self._hashes(),
                                                     allow_hash=False)[0],
                "env": env,
                "build_options": opts,
                "cuda_build": cuda_build,
                # soname -> the file it resolves to (its name carries the full version)
                "cuda_libs": {k: os.path.basename(os.path.realpath(p))
                              for k, p in paths.items()},
                "cuda_lib_paths": {k: os.path.realpath(p) for k, p in paths.items()},
                "model": [modelfiles.hf_identity(s, self._hashes(), allow_hash=False)
                          for s in self.shards()],
                "flags": frozen.get("flags"),
                "log_verbosity": self.p.get("log_verbosity"),
                "fit_output": frozen.get("fit_output"),
                "sampling": {"temperature": 0, "ignore_eos": True, "seed": REQUEST_SEED,
                             "cache_prompt": False,
                             "n_predict": int(self.p.get("n_predict", 128))}}

    def _build_options(self) -> dict | None:
        """GGML_* and CMAKE_BUILD_TYPE from the build tree's CMakeCache.txt, if the binary
        sits in one (build/bin/llama-server)."""
        d = os.path.dirname(os.path.realpath(self.p["binary"]))
        for cand in (os.path.join(d, "..", "CMakeCache.txt"), os.path.join(d, "CMakeCache.txt")):
            try:
                with open(cand) as f:
                    opts = {}
                    for line in f:
                        m = re.match(r"((?:GGML|LLAMA)_\w+|CMAKE_BUILD_TYPE|"
                                     r"CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER_VERSION)"
                                     r":\w+=(.*)", line.strip())
                        if m:
                            opts[m.group(1)] = m.group(2)
                    return opts
            except OSError:
                continue
        return None

    def _req(self, n_predict: int) -> dict:
        prompt = "Summarise the household notes below in three bullet points.\n\n" + \
            INVENTED * int(self.p.get("prompt_repeats", 125))
        body = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": False,
                "temperature": 0, "seed": REQUEST_SEED, "ignore_eos": True}
        r = self.host.http_json(f"http://127.0.0.1:{self.port}/completion",
                                timeout=900, body=body)
        t_end = self.host.monotonic()  # generation ends just before the reply arrives
        t = r.get("timings") or {}
        counts = {k: t.get(k) for k in ("prompt_n", "predicted_n", "prompt_ms",
                                         "predicted_ms", "prompt_per_second",
                                         "predicted_per_second")}
        counts["t_end"] = float(t_end)
        if counts["predicted_n"] != n_predict:
            raise WorkloadError(f"predicted_n {counts['predicted_n']} differs from the "
                                f"plan's {n_predict}")
        if self.prompt_n is None:
            self.prompt_n = counts["prompt_n"]
        if counts["prompt_n"] != self.prompt_n:
            raise WorkloadError(f"prompt_n {counts['prompt_n']} differs from the plan's "
                                f"{self.prompt_n}")
        return counts

    def _unit_active(self) -> bool:
        return probe.unit_state(self.host, f"{self.unit}.service")["ActiveState"] == "active"

    def start(self, iter_dir: str) -> dict:
        shards = self.shards()
        frozen = self.ctx["frozen"]
        out: dict = {}
        if self.host.port_in_use(self.port):
            raise WorkloadError(f"port {self.port} is already in use; refusing to measure "
                                "a server this session did not start")
        if self.p.get("cache", "warm") == "cold":
            self.host.evict(shards)
        res = modelfiles.page_cache_residency(self.host, shards)
        out["page_cache_residency"] = res
        if res is None:
            raise WorkloadError("page-cache residency could not be measured")
        if self.p.get("cache") == "cold" and res > 0.01:
            raise WorkloadError(f"cold start wanted but {res:.1%} of the model is cached")
        self.unit = f"{self.ctx['unit_base']}-srv-{self.ctx['slot']}"
        self.iter_dir = iter_dir
        argv = [self.p["binary"], "-m", self.p["model"], *frozen["flags"],
                "--host", "127.0.0.1", "--port", str(self.port)]
        if self.p.get("log_verbosity") is not None:
            argv += ["--log-verbosity", str(int(self.p["log_verbosity"]))]
        out["argv"] = argv
        with open(os.path.join(iter_dir, "server.cmd"), "w") as f:
            f.write(shlex.join(argv) + "\n")
        t0 = self.host.monotonic()
        r = self.host.run(["systemd-run", "--user", f"--unit={self.unit}", "--collect",
                           "--quiet", "-p", f"BindsTo={self.ctx['driver_unit']}",
                           "-p", f"After={self.ctx['driver_unit']}",
                           "-p", f"RuntimeMaxSec={int(self.p.get('max_runtime_s', 3600))}",
                           "-p", "StandardOutput=journal",
                           *[f"--setenv={k}={v}" for k, v in frozen.get("env", {}).items()],
                           *argv], timeout=60)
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
            if self.host.monotonic() > deadline:
                raise WorkloadError("server did not become healthy in time")
            self.host.sleep(0.25)
        out["health_s"] = self.host.monotonic() - t0
        # The server answering must be ours, serving the planned model and context.
        if not self._unit_active():
            raise WorkloadError(f"server unit {self.unit} is not active after /health")
        props = self.host.http_json(f"http://127.0.0.1:{self.port}/props", timeout=10)
        mp = props.get("model_path")
        if mp is None or os.path.realpath(mp) != os.path.realpath(self.p["model"]):
            raise WorkloadError(f"the server on port {self.port} serves {mp}, "
                                f"not {self.p['model']}")
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        if n_ctx != frozen["n_ctx"]:
            raise WorkloadError(f"server reports n_ctx {n_ctx}, plan has {frozen['n_ctx']}")
        out["n_ctx"] = n_ctx
        slots = props.get("total_slots")
        if slots not in (None, 1):
            raise WorkloadError(f"server reports {slots} slots, plan has 1")
        out["total_slots"] = slots
        out["server_build"] = props.get("build_info")
        out["first_request"] = self._req(1)
        out["reload_first_token_s"] = self.host.monotonic() - t0
        out["prompt_n"] = self.prompt_n
        out["gpu_after_load"] = probe.gpu(self.host, ["memory.used", "memory.free"])
        self._pid = self._query_pid()
        out["server_pid"] = self._pid
        return out

    def warmup(self, n: int) -> None:
        for _ in range(n):
            self._req(int(self.p.get("n_predict", 128)))

    def measure(self) -> dict:
        reqs = [self._req(int(self.p.get("n_predict", 128)))
                for _ in range(int(self.p.get("reps", 3)))]
        if not self._unit_active() or self._query_pid() != self._pid:
            raise WorkloadError("server unit restarted or ended during measurement")
        return {"metrics": {"prompt_tps": [r["prompt_per_second"] for r in reqs],
                            "gen_tps": [r["predicted_per_second"] for r in reqs]},
                "requests": reqs}

    def _query_pid(self) -> int | None:
        if not self.unit:
            return None
        r = self.host.run(["systemctl", "--user", "show", "-p", "MainPID", "--value",
                           f"{self.unit}.service"])
        return int(r.out.strip()) if r.ok and r.out.strip().isdigit() and \
            r.out.strip() != "0" else None

    def pid(self) -> int | None:
        """Cached at start: the sampler calls this every second."""
        return self._pid

    def stop(self) -> None:
        if self.unit:
            self.host.run(["systemctl", "--user", "stop", f"{self.unit}.service"], timeout=60)
            self._save_log()
            self.unit = None
            self._pid = None

    def _save_log(self) -> None:
        """The stopped server's journal (load, offload and errors) into the iteration
        folder. Best effort: a missing log never fails the iteration."""
        if not self.iter_dir:
            return
        r = self.host.run(["journalctl", "--user", "-u", f"{self.unit}.service",
                           "-o", "short-monotonic", "--no-pager"], timeout=60)
        if not r.ok:
            self.log(f"server log not saved: {r.err.strip()[-200:]}")
            return
        try:
            fd = os.open(os.path.join(self.iter_dir, "server.log"),
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(r.out)
        except OSError as e:
            self.log(f"server log not saved: {e}")


REGISTRY = {c.kind: c for c in (DrySleep, DryCpu, Command, LlamaServer)}


def make(host: Host, prof: dict, cfg: dict, ctx: dict) -> Workload:
    return REGISTRY[cfg["workload"]](host, prof, cfg, ctx)
