"""A fake machine: docker, systemctl, nvidia-smi, sensors (hwmon), logind, wpctl, timers,
Ollama and a virtual clock. Tests never touch the real machine."""
from __future__ import annotations

import json
import os
import shlex
import time

from benchmark_ready.hostio import Host, Result

BOOT = "boot-aaaa"


class FakeMachine(Host):
    def __init__(self, root: str):
        super().__init__(root)
        self.t = 1_000_000.0
        self.calls: list[list[str]] = []
        self.containers: dict[str, dict] = {}
        self.units: dict[str, dict] = {}
        self.timers: list[dict] = []
        self.gpu = {"temperature.gpu": "45", "utilization.gpu": "0", "memory.free": "7000",
                    "memory.used": "1000", "power.draw": "5", "clocks.sm": "210",
                    "clocks_event_reasons.active": "0x1", "name": "Fake GPU"}
        self.gpu_ok = True
        self.gpu_apps: list[tuple[int, str, int]] = []
        self.ollama: list[str] | None = []
        self.ollama_posts: list[tuple[str, dict]] = []  # (path, body) of every POST
        self.ollama_unload_fails: set[str] = set()
        self.volume = {"volume": 0.4, "muted": False}
        self.brightness_ok = True
        self.volume_ignores = 0
        self.http: dict = {}  # url suffix -> fn(body) for fake HTTP servers
        self.bound_ports: set[int] = set()
        self.evicted: list[str] = []
        self.residency: float | None = 0.9
        self.started_units: list = []
        self.docker_down = 0  # `docker info` fails this many more times
        self.session = "7"
        self.fail_start: set[str] = set()
        self.fail_rm: set[str] = set()
        self.rm_gone: set[str] = set()
        self.docker_fails = False  # every docker command fails (the daemon is down)
        self.killed: list[int] = []
        self.on_sleep = None  # hook(t) called on every sleep
        self.helper_calls: list[list[str]] = []
        self.sudo_timeouts: list[float] = []
        # cpu-energy outputs, one per call (the last one repeats); empty: no zones
        self.rapl: list[str] = []
        self.sudo_result: Result | None = None  # e.g. sudo refusing without a password
        self.swap_reset_result: Result | None = None  # e.g. the helper refusing for memory
        self.swap_reset_leaves_off = False  # the reset ends with no swap device on
        self.cpu_temp = 50.0
        self.fans = [2000.0, 2100.0]
        self.ldd_out = ""  # what `ldd` prints
        self.envs: list[tuple[list[str], dict | None]] = []  # (argv, extra env) per run
        self.spawned: list[tuple[list[str], dict, str | None]] = []
        # A lease's command: called on every poll whilst it runs; returns its exit code,
        # or None while it is still running.
        self.spawn_hook = None
        self.group_stops: list[list[str]] = []
        self.on_group_stop = None
        # git repositories by directory: {"commit": ..., "dirty": bool}. None: every
        # directory answers as a clean repository with an empty commit.
        self.git_repos: dict[str, dict] | None = None
        self.write("/proc/sys/kernel/random/boot_id", BOOT + "\n")
        self.set_cpu(total=1000, idle=990)
        for top in ("/system.slice", "/user.slice", "/init.scope"):
            self.write(f"/sys/fs/cgroup{top}/cpu.stat", "usage_usec 1000000000\n")
        self.write("/proc/vmstat", "pswpin 10\npswpout 20\n")
        self.set_disk(0, 0)
        self.write("/sys/block/loop0/stat", "9 0 999999 0 0 0 999999 0 0 0 0\n")
        self.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 1000 kB\n"
                   "SwapFree: 1000 kB\n")
        self.write("/sys/class/hwmon/hwmon0/name", "coretemp\n")
        self.write("/sys/class/hwmon/hwmon0/temp1_label", "Package id 0\n")
        self.write("/sys/class/hwmon/hwmon1/name", "fanchip\n")
        self.write("/sys/class/power_supply/AC/type", "Mains\n")
        self.write("/sys/class/power_supply/AC/online", "1\n")
        self.write("/sys/class/backlight/panel/brightness", "300\n")
        self.sync_sensors()

    # Fake files -----------------------------------------------------------------------------
    def write(self, p: str, text: str) -> None:
        full = self.path(p)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(text)

    def remove(self, p: str) -> None:
        try:
            os.unlink(self.path(p))
        except FileNotFoundError:
            pass

    def sync_sensors(self) -> None:
        if self.cpu_temp is None:
            self.remove("/sys/class/hwmon/hwmon0/temp1_input")
        else:
            self.write("/sys/class/hwmon/hwmon0/temp1_input", f"{int(self.cpu_temp * 1000)}\n")
        for i in range(4):
            self.remove(f"/sys/class/hwmon/hwmon1/fan{i + 1}_input")
        for i, f in enumerate(self.fans or []):
            self.write(f"/sys/class/hwmon/hwmon1/fan{i + 1}_input", f"{int(f)}\n")

    def set_disk(self, read_sectors: int, written_sectors: int) -> None:
        self.write("/sys/block/nvme0n1/stat",
                   f"1 0 {read_sectors} 0 1 0 {written_sectors} 0 0 0 0 0 0 0 0 0 0\n")

    def set_cpu(self, total: int, idle: int) -> None:
        user = total - idle
        self.write("/proc/stat", f"cpu  {user} 0 0 {idle} 0 0 0 0 0 0\n")

    def add_proc(self, pid: int, comm: str, ticks: int, cgroup: str, ppid: int = 1,
                 start: int = 5000, child_ticks: int = 0) -> None:
        fields = ["S", str(ppid)] + ["0"] * 9 + [str(ticks), "0", str(child_ticks), "0"] + \
            ["0"] * 4 + [str(start)]
        self.write(f"/proc/{pid}/stat", f"{pid} ({comm}) " + " ".join(fields) + "\n")
        self.write(f"/proc/{pid}/cgroup", f"0::{cgroup}\n")

    def drop_proc(self, pid: int) -> None:
        for f in ("stat", "cgroup"):
            self.remove(f"/proc/{pid}/{f}")

    def cgroup_cpu(self, cg: str) -> float:
        s = self.read(f"/sys/fs/cgroup{cg}/cpu.stat") or "usage_usec 0"
        return int(s.split()[1]) / 1e6

    def set_cgroup_cpu(self, cg: str, seconds: float) -> None:
        """Set a cgroup's usage; ancestors grow by the same amount, as in cgroup v2 (a
        parent's usage includes its children's, exited ones too)."""
        delta = seconds - self.cgroup_cpu(cg)
        self.write(f"/sys/fs/cgroup{cg}/cpu.stat", f"usage_usec {int(seconds * 1e6)}\n")
        parts = cg.strip("/").split("/")
        for i in range(1, len(parts)):
            anc = "/" + "/".join(parts[:i])
            self.write(f"/sys/fs/cgroup{anc}/cpu.stat",
                       f"usage_usec {int((self.cgroup_cpu(anc) + delta) * 1e6)}\n")

    def add_cgroup_cpu(self, cg: str, seconds: float) -> None:
        self.set_cgroup_cpu(cg, self.cgroup_cpu(cg) + seconds)

    # Clock ----------------------------------------------------------------------------------
    def now(self) -> float:
        return self.t

    def monotonic(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += max(s, 0.001)
        if self.on_sleep:
            self.on_sleep(self.t)

    def kill(self, pid: int, sig: int = 15) -> bool:
        self.killed.append(pid)
        self.drop_proc(pid)
        return True

    def uid(self) -> int:
        return 1000

    def popen(self, argv):
        raise OSError("fake machine: no long-running processes")

    def stop_group(self, p, timeout: float = 30) -> None:
        """Stop a spawned command and its whole process group."""
        self.group_stops.append(p.argv)
        if self.on_group_stop:
            self.on_group_stop(p)
        p.terminate()

    def spawn(self, argv, env, cwd, log_path):
        self.spawned.append((list(argv), dict(env), cwd))
        return FakeProc(self, list(argv), dict(env))

    def port_in_use(self, port: int) -> bool:
        return port in self.bound_ports

    def evict(self, paths) -> None:
        self.evicted.extend(paths)
        self.residency = 0.0

    def http_json(self, url: str, timeout: float = 5, body=None):
        for suffix, fn in self.http.items():
            if url.endswith(suffix):
                return fn(body)
        if url.endswith("/api/ps"):
            if self.ollama is None:
                raise OSError("down")
            return {"models": [{"name": n} for n in self.ollama]}
        if url.endswith("/api/version"):
            return {"version": "0.0-fake"}
        if url.endswith("/api/generate") and body is not None:
            self.ollama_posts.append(("/api/generate", dict(body)))
            if self.ollama is None or body.get("model") in self.ollama_unload_fails:
                raise OSError("unload failed")
            if body.get("keep_alive") == 0 and body.get("model") in self.ollama:
                self.ollama.remove(body["model"])
            return {"model": body.get("model"), "done": True, "done_reason": "unload"}
        raise OSError(url)

    # Containers -----------------------------------------------------------------------------
    def add_container(self, cid: str, name: str, project: str | None, service: str,
                      running=True, health=None, depends_on=(), procs=(),
                      labels=None, started: float | None = None) -> None:
        """`started`: when it started (epoch; default now on the fake clock)."""
        self.containers[cid] = {"Id": cid, "Name": "/" + name, "running": running,
                                "health": health, "project": project, "service": service,
                                "depends_on": list(depends_on), "procs": list(procs),
                                "labels": dict(labels or {}),
                                "started": self.t if started is None else started}

    def _inspect(self, c: dict) -> dict:
        labels = {**c.get("labels", {}), "com.docker.compose.service": c["service"]}
        if c["project"]:
            labels["com.docker.compose.project"] = c["project"]
        if c["depends_on"]:
            labels["com.docker.compose.depends_on"] = ",".join(
                f"{d}:service_started:false" for d in c["depends_on"])
        st = {"Running": c["running"],
              # As Docker prints it: RFC 3339 with nanoseconds.
              "StartedAt": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(c["started"]))
              + f".{int(round((c['started'] % 1) * 1e9)):09d}Z"}
        if c["health"]:
            st["Health"] = {"Status": c["health"]}
        return {"Id": c["Id"], "Name": c["Name"], "Config": {"Labels": labels}, "State": st,
                "HostConfig": {"RestartPolicy": {"Name": "unless-stopped"}}}

    def _docker(self, a: list[str]) -> Result:
        if a[0] == "ps":
            ids = [i for i, c in self.containers.items() if c["running"] or "-a" in a]
            for f in (a[i + 1] for i, x in enumerate(a) if x == "--filter"):
                k, _, v = f.removeprefix("label=").partition("=")
                ids = [i for i in ids if self.containers[i]["labels"].get(k) == v]
            if "--format" in a:  # only the form the code uses
                assert a[a.index("--format") + 1] == "{{.ID}} {{.Names}} {{.State}}"
                return Result(0, "".join(
                    f"{i} {self.containers[i]['Name'][1:]} "
                    f"{'running' if self.containers[i]['running'] else 'exited'}\n"
                    for i in ids))
            return Result(0, "\n".join(ids) + ("\n" if ids else ""))
        if a[0] == "rm":
            if a[-1] in self.rm_gone:  # removed by someone else after it was listed
                self.containers.pop(a[-1], None)
                return Result(1, "", f"Error response from daemon: No such container: "
                                     f"{a[-1]}")
            if a[-1] not in self.containers or a[-1] in self.fail_rm:
                return Result(1, "", "Error response from daemon: cannot remove container")
            del self.containers[a[-1]]
            return Result(0, a[-1])
        if a[0] == "inspect":
            try:
                return Result(0, json.dumps([self._inspect(self.containers[i]) for i in a[1:]]))
            except KeyError:
                return Result(1, "", "no such object")
        if a[0] == "stop":
            c = self.containers.get(a[-1])
            if not c:
                return Result(1, "", "no such container")
            c["running"] = False
            return Result(0, a[-1])
        if a[0] == "start":
            c = self.containers.get(a[-1])
            if not c or a[-1] in self.fail_start:
                return Result(1, "", "cannot start")
            c["running"] = True
            return Result(0, a[-1])
        if a[0] == "top":
            c = self.containers.get(a[1])
            if not c or not c["running"]:
                return Result(1, "", "not running")
            return Result(0, "PID COMMAND\n" + "".join(f"{p} {args}\n" for p, args in c["procs"]))
        if a[0] == "info":
            if self.docker_down > 0:
                self.docker_down -= 1
                return Result(1, "", "Cannot connect to the Docker daemon")
            return Result(0, "ok")
        return Result(1, "", f"fake docker: {a}")

    # systemd --------------------------------------------------------------------------------
    def unit(self, name: str, active=False, load="loaded", cgroup=None) -> dict:
        self.units[name] = {"active": active, "load": load, "runtime_mask": False,
                            "cgroup": cgroup}
        return self.units[name]

    def _systemctl(self, a: list[str]) -> Result:
        a = [x for x in a if x != "--user"]
        verb = a[0]
        if verb == "show":
            name = a[-1]
            u = self.units.get(name) or {"active": False, "load": "not-found", "cgroup": None,
                                          "runtime_mask": False}
            props = [a[i + 1] for i, x in enumerate(a) if x == "-p"]
            state = u["active"] if isinstance(u["active"], str) else \
                "active" if u["active"] else "inactive"
            vals = {"ActiveState": state,
                    "LoadState": "masked" if u["runtime_mask"] else u["load"],
                    "UnitFileState": "masked-runtime" if u["runtime_mask"] else "static",
                    "ControlGroup": u.get("cgroup") or "", "MainPID": str(u.get("pid", 0)),
                    "FragmentPath": u.get("fragment", ""),
                    "ExecStart": u.get("exec", ""),
                    "WorkingDirectory": u.get("workdir", ""),
                    "ActiveEnterTimestamp": "Mon 2026-12-14 09:00:00 UTC"
                    if u["active"] else ""}
            if "--value" in a:
                return Result(0, "\n".join(vals[p] for p in props) + "\n")
            return Result(0, "".join(f"{p}={vals[p]}\n" for p in props))
        if verb == "mask":
            u = self.units.setdefault(a[-1], {"active": False, "load": "loaded",
                                              "runtime_mask": False, "cgroup": None})
            if not u.get("user_config"):  # a unit in ~/.config outranks /run
                u["runtime_mask"] = True
            if "--now" in a:
                u["active"] = False
            return Result(0)
        if verb == "unmask":
            self.units[a[-1]]["runtime_mask"] = False
            return Result(0)
        if verb == "start":
            u = self.units[a[-1]]
            if u["runtime_mask"]:
                return Result(1, "", "unit is masked")
            t = self.units.get(u.get("triggers") or "")
            if t is not None and t["runtime_mask"]:  # as systemd refuses a timer
                return Result(1, "", "unit to trigger not loaded")
            u["active"] = True
            return Result(0)
        if verb == "stop":
            if a[-1] in self.units:
                self.units[a[-1]]["active"] = False
            return Result(0)
        if verb == "list-timers":
            user = "--user" in self.calls[-1]
            return Result(0, json.dumps([
                {"unit": t["unit"], "next": int(t["next"] * 1e6) if t["next"] else None,
                 "last": int(t["last"] * 1e6) if t.get("last") else None}
                for t in self.timers if t.get("user", False) == user]))
        return Result(1, "", f"fake systemctl: {a}")

    # nvidia-smi -----------------------------------------------------------------------------
    def _smi(self, a: list[str]) -> Result:
        if not self.gpu_ok:
            return Result(9, "", "NVIDIA-SMI has failed")
        q = next((x for x in a if x.startswith("--query-gpu=")), None)
        if q:
            fields = q.split("=", 1)[1].split(",")
            return Result(0, ", ".join(self.gpu.get(f, "[N/A]") for f in fields) + "\n")
        if any(x.startswith("--query-compute-apps") for x in a):
            return Result(0, "".join(f"{p}, {n}, {m}\n" for p, n, m in self.gpu_apps))
        return Result(0, "| NVIDIA-SMI 550 Driver Version: 550 CUDA Version: 12.4 |\n")

    # dispatcher -----------------------------------------------------------------------------
    def run(self, argv: list[str], timeout: float = 60, stdin=None,
            env: dict | None = None) -> Result:
        self.calls.append(list(argv))
        self.envs.append((list(argv), env))
        cmd = argv[0]
        if cmd == "docker":
            if self.docker_fails:
                return Result(1, "", "Cannot connect to the Docker daemon")
            return self._docker(argv[1:])
        if cmd == "systemctl":
            return self._systemctl(argv[1:])
        if cmd == "nvidia-smi":
            return self._smi(argv[1:])
        if cmd == "powerprofilesctl":
            return Result(0, "performance\n")
        if cmd == "loginctl":
            if argv[1] == "list-sessions":
                return Result(0, json.dumps([{"session": self.session, "uid": 1000}]
                                            if self.session else []))
            return Result(0, "wayland\nyes\n")
        if cmd == "busctl":
            if "GetSession" in argv:
                return Result(0, f'o "/org/freedesktop/login1/session/_3{self.session}"\n')
            if "SetBrightness" in argv:
                if not self.brightness_ok:
                    return Result(1, "", "access denied")
                self.write("/sys/class/backlight/panel/brightness", argv[-1] + "\n")
                return Result(0)
        if cmd == "wpctl":
            if self.session is None:  # no user audio session before login
                return Result(1, "", "Could not connect to PipeWire")
            if argv[1] == "get-volume":
                v = self.volume
                return Result(0, f"Volume: {v['volume']:.2f}" + (" [MUTED]" if v["muted"]
                                                                  else "") + "\n")
            if argv[1] == "set-volume":
                if self.volume_ignores > 0:  # wpctl exits 0 without applying it
                    self.volume_ignores -= 1
                    return Result(0)
                self.volume["volume"] = float(argv[-1])
                return Result(0)
            if argv[1] == "set-mute":
                self.volume["muted"] = argv[-1] == "1"
                return Result(0)
        if cmd == "sudo":
            self.helper_calls.append(argv[3:])
            self.sudo_timeouts.append(timeout)
            if self.sudo_result is not None:
                return self.sudo_result
            if argv[3:] == ["cpu-energy"]:
                if not self.rapl:
                    return Result(2, "", "bench-root-helper: cpu-energy: no RAPL zone readable")
                out = self.rapl.pop(0) if len(self.rapl) > 1 else self.rapl[0]
                return Result(0, out)
            if argv[3:4] == ["swappiness"] and len(argv) == 5:
                self.write("/proc/sys/vm/swappiness", argv[4] + "\n")
                return Result(0, f"swappiness: {argv[4]}\n")
            if argv[3:] == ["swap-reset"] and self.swap_reset_leaves_off:
                self.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 0 kB\n"
                           "SwapFree: 0 kB\n")
            if argv[3:] == ["swap-reset"] and self.swap_reset_result is not None:
                return self.swap_reset_result
            if argv[3:] == ["swap-reset"] and self.swap_reset_leaves_off:
                return Result(0, "swap-reset: ok; swap in use 600 kB -> 0 kB\n")
            if argv[3:] == ["swap-reset"]:  # swap emptied
                self.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 1000 kB\n"
                           "SwapFree: 1000 kB\n")
                return Result(0, "swap-reset: ok; swap in use 600 kB -> 0 kB\n")
            return Result(0)
        if cmd == "systemd-run":
            unit = next((x.split("=", 1)[1] for x in argv if x.startswith("--unit=")), None)
            if unit and not any(x.startswith("--on-") for x in argv):
                name = unit if unit.endswith(".service") else unit + ".service"
                self.unit(name, active=True)["pid"] = 4242
                self.started_units.append((name, argv))
            return Result(0, "")
        if cmd == "fincore":
            if self.residency is None:
                return Result(1, "", "fincore failed")
            size = 1000
            return Result(0, f"{int(size * self.residency)} {size}\n")
        if cmd == "journalctl":
            unit = argv[argv.index("-u") + 1] if "-u" in argv else ""
            return Result(0, f"[ 1.0] {unit}: server listening\n")
        if cmd == "ldd":  # one output for every file, or a map of path -> output
            if isinstance(self.ldd_out, dict):
                return Result(0, self.ldd_out.get(argv[-1], ""))
            return Result(0, self.ldd_out)
        if cmd == "git":
            if self.git_repos is None:
                return Result(0, "")
            repo = self.git_repos.get(argv[argv.index("-C") + 1]) if "-C" in argv else None
            if repo is None:
                return Result(128, "", "fatal: not a git repository")
            if "rev-parse" in argv:
                return Result(0, repo["commit"] + "\n")
            if "status" in argv:  # `-- .` limits it to the directory's own subtree
                dirty = repo["dirty"] or ("." not in argv and repo.get("dirty_elsewhere"))
                return Result(0, " M changed.py\n" if dirty else "")
            return Result(1, "", f"fake git: {argv}")
        return Result(127, "", f"fake: unknown command {shlex.join(argv)}")


class FakeProc:
    """A lease's command on the fake machine: `spawn_hook` plays what it does."""

    def __init__(self, m: FakeMachine, argv: list[str], env: dict):
        self.m, self.argv, self.env = m, argv, env
        self.rc: int | None = None
        self.terminated = False

    def poll(self):
        if self.rc is None and not self.terminated:
            hook = self.m.spawn_hook
            self.rc = hook(self.argv, self.env) if hook else 0
        return self.rc

    def terminate(self):
        self.terminated = True
        if self.rc is None:
            self.rc = -15

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        return self.rc


def make_profile(tmp: str, **over) -> dict:
    from benchmark_ready import profile
    base = {
        "paths": {"state_dir": os.path.join(tmp, "state"),
                  "results_dir": os.path.join(tmp, "results"),
                  "gpu_lock": os.path.join(tmp, "state", "gpu.lock")},
        "units": {"prefix": "bench", "mask_runtime": ["calendar-data.service"],
                  "expect_masked": ["indexer.service"]},
        "containers": {"stop_projects": ["photos"], "ci_projects": ["ci"],
                       "keep_projects": ["bridge"], "ci_poll_s": 10, "ci_wait_max_s": 60,
                       "health_wait_s": 30},
        "live": {"user_units": ["assistant.service"], "system_units": ["ollama.service"],
                 "projects": ["bridge"], "ollama_url": "http://fake:11434",
                 "ollama_unit": "ollama.service"},
        "display": {"backlight": "panel", "brightness": 0, "volume": 0.0},
        "other_bench": {"comm": ["llama-bench"], "action": "refuse"},
        "gate": {"sample_s": 10, "forbidden_comm": ["apt-get"]},
        "sensors": {"fan_hwmon": "fanchip"},
    }
    for k, v in over.items():
        base.setdefault(k, {}).update(v)
    os.makedirs(tmp, exist_ok=True)
    path = os.path.join(tmp, "profile.toml")
    with open(path, "w") as f:
        f.write(to_toml(base))
    return profile.load(path)


def to_toml(d: dict) -> str:
    out = []
    for section, vals in d.items():
        out.append(f"[{section}]")
        for k, v in vals.items():
            out.append(f"{k} = {json.dumps(v)}")
        out.append("")
    return "\n".join(out)


def standard_machine(root: str) -> FakeMachine:
    m = FakeMachine(root)
    m.add_container("b" * 64, "bridge-1", "bridge", "bridge")
    m.add_container("d" * 64, "photos_db", "photos", "database", health="healthy")
    m.add_container("e" * 64, "photos_server", "photos", "server", health="healthy",
                    depends_on=["database"])
    m.add_container("f" * 64, "ci-runner-1", "ci", "runner", procs=[(4001, "Runner.Listener run")])
    m.add_container("a" * 64, "ci-mysql-1", "ci", "mysql", health="healthy",
                    procs=[(4002, "mysqld")])
    m.unit("calendar-data.service", active=True)
    m.unit("indexer.service", load="masked")
    m.unit("assistant.service", active=True, cgroup="/user.slice/app.slice/assistant.service")
    m.unit("ollama.service", active=True, cgroup="/system.slice/ollama.service")
    m.set_cgroup_cpu("/user.slice/app.slice/assistant.service", 10)
    m.set_cgroup_cpu("/system.slice/ollama.service", 50)
    m.set_cgroup_cpu("/system.slice/docker-" + "b" * 64 + ".scope", 3)
    return m
