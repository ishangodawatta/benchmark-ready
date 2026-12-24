"""A machine without Docker, without an NVIDIA GPU, or without either: the profile says so
(`containers.docker = false`, `sensors.gpu = "none"`), and then no docker or nvidia-smi
command is ever run, from a lease's start to its restore, in boot recovery and in the
read-only commands. GPU values are null, never zero."""
import json
import os

import pytest
from benchmark_ready import cli, gate, lease, leasefile, leases, profile, supervise, thermal
from benchmark_ready.hostio import Result
from benchmark_ready.quiet import Quiet
from fakes import FakeMachine, make_profile, to_toml

NO_DOCKER = {"docker": False, "stop_projects": [], "ci_projects": [], "keep_projects": []}


def machine_without(root: str, docker: bool, gpu: bool) -> FakeMachine:
    """The standard machine's units, with containers only if it has Docker. What it lacks
    fails when asked (as on a real machine), so a call would also show in a verdict."""
    m = FakeMachine(root)
    if docker:
        m.add_container("d" * 64, "photos_db", "photos", "database", health="healthy")
    else:
        m.docker_fails = True
    m.gpu_ok = gpu
    m.unit("calendar-data.service", active=True)
    m.unit("indexer.service", load="masked")
    m.unit("assistant.service", active=True, cgroup="/user.slice/app.slice/assistant.service")
    m.unit("ollama.service", active=True, cgroup="/system.slice/ollama.service")
    m.set_cgroup_cpu("/user.slice/app.slice/assistant.service", 10)
    m.set_cgroup_cpu("/system.slice/ollama.service", 50)
    state = {"n": 0}

    def tick(t):  # every sleep: CPU counters advance with the machine idle
        state["n"] += 1
        n = state["n"]
        m.set_cpu(total=1000 + n * 10000, idle=990 + n * 9995)
    m.on_sleep = tick
    return m


def profile_without(tmp: str, docker: bool, gpu: bool) -> dict:
    over: dict = {"live": {"projects": []}}
    over["containers"] = {"stop_projects": ["photos"], "ci_projects": [],
                          "keep_projects": []} if docker else dict(NO_DOCKER)
    if not gpu:
        over["sensors"] = {"fan_hwmon": "fanchip", "gpu": "none"}
    return make_profile(tmp, **over)


def calls_to(m: FakeMachine, cmd: str) -> list[list[str]]:
    """Every command run as `cmd`, directly or through sudo (the root helper)."""
    return [c for c in m.calls if c and (c[0] == cmd or cmd in c[:4])]


def bench(m, tmp_path, capsys, *argv):
    capsys.readouterr()
    rc = cli.main(["--profile", str(tmp_path / "profile.toml"), *argv], host=m)
    text = capsys.readouterr().out
    return rc, (json.loads(text) if text.strip() else None)


CASES = [  # (docker, gpu)
    pytest.param(False, False, id="neither"),
    pytest.param(False, True, id="no-docker"),
    pytest.param(True, False, id="no-gpu"),
]


@pytest.mark.parametrize("docker,gpu", CASES)
def test_a_lease_from_start_to_restore(tmp_path, capsys, monkeypatch, docker, gpu):
    m = machine_without(str(tmp_path / "root"), docker, gpu)
    prof = profile_without(str(tmp_path), docker, gpu)
    monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.0)
    rc, out = bench(m, tmp_path, capsys, "with", "--max", "2h", "--", "bench-script")
    assert rc == 0, out
    tok, seen = out["token"], {}

    def command(argv, env):
        if "done" in seen:
            return 0
        seen["done"] = True
        seen["running"] = Quiet(m, prof).state()
        seen["ready"] = bench(m, tmp_path, capsys, "ready", "--token", tok,
                              "--duration", "60")
        rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        assert rc == 0, o
        m.t += 60
        seen["window"] = bench(m, tmp_path, capsys, "window", "close", "--token", tok,
                               "--window", o["window"])
        seen["record"] = bench(m, tmp_path, capsys, "record", "--token", tok)
        return 0
    m.spawn_hook = command
    assert leases.run(m, prof, str(tmp_path / "profile.toml"), out["session"],
                      log=lambda s: None) == 0

    rec = leasefile.load(prof, out["session"])
    assert rec["restored"] is True and rec["end_reason"] == "command exited with 0"
    assert Quiet(m, prof).state() is None
    rc, r = seen["ready"]
    assert rc == 0 and r["ready"] is True and r["gate"]["verdict"] == "pass", r
    assert r["cool"]["result"] == "cool" and r["baseline"]["cpu"] is not None
    rc, w = seen["window"]
    assert rc == 0 and w["verdict"] == "clean", w["reasons"]
    assert seen["record"][0] == 0
    restore = json.load(open(os.path.join(rec["dir"], "record-restore.json")))
    if not docker:
        assert calls_to(m, "docker") == []
        assert seen["running"]["containers"] == []
    else:
        assert seen["running"]["containers"][0]["name"] == "photos_db"
        assert m.containers["d" * 64]["running"], "Docker present: stopped and restored"
    if not gpu:
        assert calls_to(m, "nvidia-smi") == []
        assert r["baseline"]["gpu"] is None
        assert set(restore["public"]["gpu"].values()) == {None}, "null, never zero"
    else:
        assert calls_to(m, "nvidia-smi")
        assert restore["public"]["gpu"]["name"] == "Fake GPU"


def test_without_a_gpu_a_sampler_that_did_not_start_does_not_contaminate(
        tmp_path, capsys, monkeypatch):
    """The sampler gives a window only GPU samples to judge; without a GPU its absence is no
    reason. With a GPU it still is."""
    for gpu in (False, True):
        sub = tmp_path / ("gpu" if gpu else "none")
        sub.mkdir()
        m = machine_without(str(sub / "root"), docker=False, gpu=gpu)
        prof = profile_without(str(sub), docker=False, gpu=gpu)
        monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.0)
        real_launch = supervise.launch_child

        def no_sampler(host, prof_, rec, unit, kind, argv, *a, **kw):
            if kind == "sampler":
                return Result(1, "", "refused")
            return real_launch(host, prof_, rec, unit, kind, argv, *a, **kw)
        monkeypatch.setattr(supervise, "launch_child", no_sampler)
        rc, out = bench(m, sub, capsys, "with", "--max", "2h", "--", "bench-script")
        seen = {}

        def command(argv, env, m=m, sub=sub, out=out, seen=seen):
            if "w" not in seen:
                rc, o = bench(m, sub, capsys, "window", "open", "--token", out["token"])
                m.t += 60
                seen["w"] = bench(m, sub, capsys, "window", "close", "--token",
                                  out["token"], "--window", o["window"])
            return 0
        m.spawn_hook = command
        leases.run(m, prof, str(sub / "profile.toml"), out["session"], log=lambda s: None)
        reasons = seen["w"][1]["reasons"]
        assert any("sampler did not start" in x for x in reasons) is gpu, reasons


def test_containers_stopped_under_an_earlier_profile_are_never_docker_now(tmp_path):
    """Docker turned off in the profile whilst bench mode held stopped containers: the
    restore runs no docker command and stays incomplete, for the owner to settle."""
    m = machine_without(str(tmp_path / "root"), docker=True, gpu=True)
    prof = profile_without(str(tmp_path), docker=True, gpu=True)
    q = Quiet(m, prof)
    q.on(lease.owner_for_unit("bench-s.service", "tokr", "s"))
    assert q.state()["containers"]
    off = profile_without(str(tmp_path / "off"), docker=False, gpu=True)
    off["paths"] = prof["paths"]
    before = len(calls_to(m, "docker"))
    assert Quiet(m, off).off(force=True) is False
    assert len(calls_to(m, "docker")) == before
    assert Quiet(m, off).state()["phase"] == "restore-incomplete"


def test_without_docker_recover_never_waits_for_docker(tmp_path):
    m = machine_without(str(tmp_path / "root"), docker=False, gpu=False)
    prof = profile_without(str(tmp_path), docker=False, gpu=False)
    q = Quiet(m, prof)
    m.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokr", "s"))
    m.write("/proc/sys/kernel/random/boot_id", "new-boot\n")
    start = m.monotonic()
    assert supervise.recover(m, prof) == 0
    assert q.state() is None
    assert m.monotonic() - start < prof["recover"]["docker_wait_s"]
    assert calls_to(m, "docker") == [] and calls_to(m, "nvidia-smi") == []


def test_read_only_commands_read_no_gpu_and_no_docker(tmp_path, capsys):
    m = machine_without(str(tmp_path / "root"), docker=False, gpu=False)
    profile_without(str(tmp_path), docker=False, gpu=False)
    rc, snap = bench(m, tmp_path, capsys, "probe")
    assert rc == 0 and snap["gpu"] is None and snap["gpu_apps"] is None
    assert snap["containers_running"] is None
    rc, ident = bench(m, tmp_path, capsys, "identity")
    assert rc == 0 and ident["gpu"] is None
    assert ident["software"]["nvidia_driver"] is None
    assert ident["software"]["cuda_supported"] is None
    assert set(ident["gpu_power"].values()) == {None}
    assert calls_to(m, "docker") == [] and calls_to(m, "nvidia-smi") == []


def test_gpu_clock_lock_and_keep_project_need_what_they_lock_or_keep(tmp_path, capsys):
    m = machine_without(str(tmp_path / "root"), docker=False, gpu=False)
    profile_without(str(tmp_path), docker=False, gpu=False)
    rc, out = bench(m, tmp_path, capsys, "with", "--max", "2h", "--toggle",
                    "gpu_clock_lock=1500", "--", "x")
    assert rc == leases.USAGE and "no GPU" in out["error"]
    rc, out = bench(m, tmp_path, capsys, "with", "--max", "2h", "--keep-project", "web",
                    "--", "x")
    assert rc == leases.USAGE and "no Docker" in out["error"]
    assert not m.started_units


@pytest.mark.parametrize("mode", ["fixed", "settle"])
def test_without_a_gpu_the_baseline_and_cool_down_use_the_cpu_only(tmp_path, mode):
    m = machine_without(str(tmp_path / "root"), docker=False, gpu=False)
    prof = make_profile(str(tmp_path), containers=dict(NO_DOCKER), live={"projects": []},
                        sensors={"fan_hwmon": "fanchip", "gpu": "none"},
                        thermal={"baseline_mode": mode})
    m.add_proc(5100, "idle-daemon", 0, "/user.slice/user-1000.slice/session-2.scope")
    base = thermal.baseline(m, prof, str(tmp_path / "b.json"))
    assert base["valid"], base["reasons"]
    assert base["cpu"] == 50.0 and base["gpu"] is None
    assert all(s["gpu"] is None for s in base["series"])
    m.cpu_temp = 60.0  # warmer than the baseline by more than margin_c: not cool
    m.sync_sensors()
    cd = thermal.Cooldown(base, prof, fans=False)
    s = thermal.sample(m, prof)
    assert cd.feed(s) == "warm" and "CPU" in cd.last_reason and "GPU" not in cd.last_reason
    assert calls_to(m, "nvidia-smi") == []


def test_without_a_gpu_the_gate_reads_and_judges_no_gpu(tmp_path):
    m = machine_without(str(tmp_path / "root"), docker=False, gpu=False)
    prof = profile_without(str(tmp_path), docker=False, gpu=False)
    q = Quiet(m, prof)
    q.on(lease.owner_for_unit("bench-s1.service", "tok1", "s1"))
    m.unit("bench-s1.service", active=True)
    r = gate.check(m, prof, q, "tok1", "s1", 600, vram_ref_mib=5000.0)
    assert r["verdict"] == "pass", r["reasons"]
    assert r["gpu"] is None and r["gpu_apps"] is None
    assert calls_to(m, "nvidia-smi") == [] and calls_to(m, "docker") == []


# Profile validation ----------------------------------------------------------------------------
def load(tmp_path, data: dict) -> dict:
    p = tmp_path / "p.toml"
    p.write_text(to_toml(data))
    return profile.load(str(p))


def test_profile_accepts_a_machine_without_docker_or_gpu(tmp_path):
    prof = load(tmp_path, {"containers": {"docker": False}, "sensors": {"gpu": "none"}})
    assert not profile.has_docker(prof) and not profile.has_gpu(prof)


@pytest.mark.parametrize("data,why", [
    ({"sensors": {"gpu": "amd"}}, "sensors.gpu"),
    ({"sensors": {"gpu": "none"}, "gate": {"nvidia_powerd": "active"}}, "nvidia_powerd"),
    ({"containers": {"docker": "no"}}, "containers.docker"),
    ({"containers": {"docker": False, "stop_projects": ["web"]}}, "stop_projects"),
    ({"containers": {"docker": False, "ci_projects": ["ci"]}}, "ci_projects"),
    ({"containers": {"docker": False, "keep_projects": ["db"]}}, "keep_projects"),
    ({"containers": {"docker": False}, "live": {"projects": ["bridge"]}}, "live.projects"),
])
def test_profile_refuses_inconsistent_docker_and_gpu_settings(tmp_path, data, why):
    with pytest.raises(profile.ProfileError, match=why.replace(".", r"\.")):
        load(tmp_path, data)


def test_a_gpu_less_baseline_is_not_used_once_the_profile_has_a_gpu(tmp_path):
    m = machine_without(str(tmp_path / "root"), docker=False, gpu=False)
    prof = make_profile(str(tmp_path), containers=dict(NO_DOCKER), live={"projects": []},
                        sensors={"fan_hwmon": "fanchip", "gpu": "none"})
    path = str(tmp_path / "b.json")
    assert thermal.baseline(m, prof, path)["valid"]
    assert thermal.usable_baseline(m, prof, path)[0] is not None
    prof["sensors"]["gpu"] = "nvidia"  # the profile now says the machine has one
    b, why = thermal.usable_baseline(m, prof, path)
    assert b is None and "no GPU reading" in why
