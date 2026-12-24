"""Leases: `bench with` and `bench prepare`, the lease unit, the token commands (ready,
window, exec, record, restore) and their exit codes. The lease unit's main program
(`leases.run`) is called directly, as systemd would run it; `spawn_hook` plays the
benchmark's command, which calls the token commands as a project's script would."""
import json
import os

import pytest
from benchmark_ready import cli, lease, leasefile, leases, record, supervise, thermal
from benchmark_ready.quiet import Quiet
from fakes import make_profile


def ticking(machine):
    """Every sleep: CPU counters advance with the machine idle."""
    state = {"n": 0}

    def hook(t):
        state["n"] += 1
        n = state["n"]
        machine.set_cpu(total=1000 + n * 10000, idle=990 + n * 9995)
    machine.on_sleep = hook


@pytest.fixture
def m(machine, monkeypatch):
    ticking(machine)
    # This test process's real CPU time must not leak into the fake windows.
    monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.0)
    return machine


def bench(m, tmp_path, capsys, *argv):
    capsys.readouterr()
    rc = cli.main(["--profile", str(tmp_path / "profile.toml"), *argv], host=m)
    text = capsys.readouterr().out
    return rc, (json.loads(text) if text.strip() else None)


def start_with(m, tmp_path, capsys, *extra, cmd=("bench-script", "--iterations", "3")):
    return bench(m, tmp_path, capsys, "with", "--max", "24h", "--owner-approved",
                 "test owner, test time", *extra, "--", *cmd)


def unit_main(m, prof, tmp_path, out):
    """What the lease's systemd unit runs."""
    return leases.run(m, prof, str(tmp_path / "profile.toml"), out["session"],
                      log=lambda s: None)


def lease_rec(prof, out):
    return leasefile.load(prof, out["session"])


def stopped_items_back(m):
    return all(c["running"] for c in m.containers.values())


# with: the supervised unit ---------------------------------------------------------------------
def test_with_starts_the_lease_as_a_supervised_unit(m, prof, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "value-never-on-a-command-line")
    rc, out = start_with(m, tmp_path, capsys)
    assert rc == 0 and out["token"] and out["session"].startswith("lease-")
    assert out["unit"] == f"bench-{out['session']}.service"
    argv = next(a for n, a in m.started_units if n == out["unit"])
    props = [argv[i + 1] for i, x in enumerate(argv) if x == "-p"]
    assert "RuntimeMaxSec=86400" in props
    stop_post = next(p for p in props if p.startswith("ExecStopPost="))
    assert f"quiet off --session {out['session']}" in stop_post
    assert argv[-3:] == ["lease-run", "--session", out["session"]]
    assert "--setenv=SOME_API_KEY" not in argv, "only the allowlist is passed by name"
    assert "--setenv=PATH" in argv and "--setenv=HOME" in argv
    assert not any("value-never-on-a-command-line" in a for a in argv)
    assert out["phase"] == "starting", "returns within a bounded wait whilst preparing"
    assert Quiet(m, prof).state() is None, "the front end changes nothing itself"


@pytest.mark.parametrize("argv", [
    ["with", "--", "x"],  # no --max
    ["with", "--max", "2h"],  # no command
    ["with", "--max", "25h", "--", "x"],
    ["with", "--max", "2h", "--toggle", "cpu_turbo=maybe", "--", "x"],
    ["with", "--max", "2h", "--toggle", "fan=9", "--", "x"],
    ["prepare", "--max", "2h"],  # no owner
])
def test_usage_errors_exit_2(m, prof, tmp_path, capsys, argv):
    with pytest.raises(SystemExit) if "--max" not in argv else _nothing():
        rc, out = bench(m, tmp_path, capsys, *argv)
        assert rc == 2
    assert not m.started_units


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_no_secret_on_any_systemd_run_argument(machine, tmp_path, capsys,
                                                       monkeypatch):
    """The token and the caller's other variables go to a 0600 file in the lease folder,
    read by the lease unit and exec units at start; no value is ever a unit property."""
    prof = make_profile(str(tmp_path), lease={"pass_env": ["SOME_API_KEY"]})
    m = machine
    ticking(m)
    monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.0)
    secret = "sk-not-a-real-key-0123456789"
    monkeypatch.setenv("SOME_API_KEY", secret)
    monkeypatch.setenv("OTHER_TOKEN", "other-value-0123456789")
    rc, out = start_with(m, tmp_path, capsys)
    tok = out["token"]
    seen = {}

    def command(argv, env):
        seen["env"] = env
        bench(m, tmp_path, capsys, "exec", "--token", tok, "--", "srv")
        rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        bench(m, tmp_path, capsys, "window", "close", "--token", tok, "--window", o["window"])
        m.t += prof["thermal"]["baseline_max_age_s"] + 1
        bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration", "60", "--wait", "5s")
        return 0
    m.spawn_hook = command
    unit_main(m, prof, tmp_path, out)
    runs = [c for c in m.calls if c[0] == "systemd-run"]
    assert len(runs) >= 5
    for argv in runs:
        for a in argv:
            assert secret not in a and "other-value" not in a, argv
            assert "SOME_API_KEY" not in a and "OTHER_TOKEN" not in a, argv
    assert seen["env"]["SOME_API_KEY"] == secret and seen["env"]["BENCH_TOKEN"] == tok
    envf = os.path.join(lease_rec(prof, out)["dir"], "env.json")
    assert os.stat(envf).st_mode & 0o777 == 0o600
    data = json.load(open(envf))
    assert data["SOME_API_KEY"] == secret and data["BENCH_TOKEN"] == tok
    assert "OTHER_TOKEN" not in data


def test_lease_exec_reads_the_env_file(m, prof, tmp_path, capsys, monkeypatch):
    rc, out = start_with(m, tmp_path, capsys)
    seen = {}

    def fake_exec(argv, env):
        seen.update(argv=argv, env=env)
    monkeypatch.setattr(leases, "_execvpe", fake_exec)
    assert leases.exec_with_env(m, prof, out["session"], ["srv", "-p", "1"]) == 0
    assert seen["argv"] == ["srv", "-p", "1"] and seen["env"]["BENCH_TOKEN"] == out["token"]


def test_token_is_on_no_command_line(m, prof, tmp_path, capsys):
    """ExecStopPost, lease-run, lease-baseline, lease-exec, the sampler and the dead-man
    take the session and read the token from the mode-700 lease folder."""
    rc, out = start_with(m, tmp_path, capsys)
    tok = out["token"]

    def command(argv, env):
        bench(m, tmp_path, capsys, "exec", "--token", tok, "--", "srv")
        rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        bench(m, tmp_path, capsys, "window", "close", "--token", tok, "--window", o["window"])
        m.t += prof["thermal"]["baseline_max_age_s"] + 1
        bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration", "60", "--wait", "5s")
        return 0
    m.spawn_hook = command
    unit_main(m, prof, tmp_path, out)
    runs = [c for c in m.calls if c[0] == "systemd-run"]
    kinds = {k for c in runs for k in ("lease-run", "lease-exec", "lease-sample",
                                       "lease-baseline", "deadman-manual") if k in c}
    assert kinds == {"lease-run", "lease-exec", "lease-sample", "lease-baseline",
                     "deadman-manual"}
    assert not any(tok in a for c in runs for a in c)


def test_dead_man_and_baseline_job_find_the_token_by_session(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]))
    m.units[out["unit"]]["active"] = False
    rec = lease_rec(prof, out)
    rc, _ = bench(m, tmp_path, capsys, "deadman-manual", "--session", out["session"],
                  "--deadline", str(int(rec["deadline"])))
    assert rc == 0 and Quiet(m, prof).state() is None
    assert lease_rec(prof, out)["end_reason"] == "dead-man: lease unit gone"


def test_quiet_off_by_token_still_ends_a_lease(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]))
    assert bench(m, tmp_path, capsys, "quiet", "off", "--token", out["token"])[0] == 0
    assert lease_rec(prof, out)["restored"] and Quiet(m, prof).state() is None


def test_a_deactivating_unit_is_still_active(m, prof, tmp_path, capsys):
    """Whilst its ExecStopPost restores, a lease unit is deactivating: not gone."""
    rc, out = start_with(m, tmp_path, capsys)
    m.units[out["unit"]]["active"] = "deactivating"
    assert leasefile.unit_active(m, out["unit"])
    rec = lease_rec(prof, out)
    assert supervise.lease_end_reason(m, rec) is None
    m.units[out["unit"]]["active"] = "inactive"
    assert supervise.lease_end_reason(m, rec) == "lease unit gone"


def test_parse_toggles():
    assert leases.parse_toggles(["gpu_clock_lock=1500", "cpu-turbo=off", "swappiness=10"]) \
        == {"gpu_clock_lock": [1500, 1500], "cpu_turbo": False, "swappiness": 10}
    assert leases.parse_toggles(["gpu_clock_lock=900,1800"])["gpu_clock_lock"] == [900, 1800]
    for bad in (["gpu_clock_lock=1800,900"], ["swappiness=101"], ["swappiness=010"],
                ["cpu_turbo=on", "cpu_turbo=off"], ["x"]):
        with pytest.raises(ValueError):
            leases.parse_toggles(bad)


def test_lease_unit_prepares_runs_the_command_and_restores(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    seen = {}

    def command(argv, env):
        st = Quiet(m, prof).state()
        seen.update(argv=argv, token=env.get("BENCH_TOKEN"), session=env.get("BENCH_SESSION"),
                    on=st is not None and st["phase"] == "on",
                    phase=lease_rec(prof, out)["phase"],
                    lock_free=lease.GpuLock(prof["paths"]["gpu_lock"]).acquire(m))
        return 0
    m.spawn_hook = command
    assert unit_main(m, prof, tmp_path, out) == 0
    assert seen["argv"] == ["bench-script", "--iterations", "3"]
    assert seen["token"] == out["token"] and seen["session"] == out["session"]
    assert seen["on"] and seen["phase"] == "running"
    assert seen["lock_free"] is False, "the lease holds the GPU lock whilst the command runs"
    rec = lease_rec(prof, out)
    assert rec["end_reason"] == "command exited with 0" and rec["restored"] is True
    assert rec["cmd_rc"] == 0
    assert Quiet(m, prof).state() is None and stopped_items_back(m)
    assert any(c[0] == "systemd-run" and "deadman-manual" in c for c in m.calls)
    assert ["systemctl", "--user", "stop", f"bench-{out['session']}-deadman.timer"] in m.calls
    for kind in ("prepare", "restore"):
        r = json.load(open(os.path.join(rec["dir"], f"record-{kind}.json")))
        assert r["schema_version"] == 1 and len(r["comparability_key"]) == 64
    restore = json.load(open(os.path.join(rec["dir"], "record-restore.json")))
    assert restore["public"]["lease"]["end_category"] == "command-ok"
    assert "end_reason" not in restore["public"]["lease"]
    assert restore["private"]["end_reason"] == "command exited with 0"


def test_exec_stop_post_after_a_normal_end_keeps_the_restore_record(m, prof, tmp_path,
                                                                    capsys, monkeypatch):
    rc, out = start_with(m, tmp_path, capsys, "--toggle", "swappiness=10")
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof["root"]["helper"] = str(helper)
    m.write("/proc/sys/vm/swappiness", "60\n")
    m.spawn_hook = lambda argv, env: 0
    assert unit_main(m, prof, tmp_path, out) == 0
    path = os.path.join(lease_rec(prof, out)["dir"], "record-restore.json")
    before = json.load(open(path))
    assert before["public"]["bench_mode"]["toggles"][0]["original"] == "60"
    m.units[out["unit"]]["active"] = False
    monkeypatch.setenv("SERVICE_RESULT", "success")
    with monkeypatch.context() as mp:
        mp.setattr("benchmark_ready.profile.load", lambda p: prof)
        in_lease_unit(m, out)
        assert bench(m, tmp_path, capsys, "quiet", "off", "--session", out["session"],
                     "--reason", "stop-post")[0] == 0
    assert json.load(open(path)) == before
    assert lease_rec(prof, out)["end_reason"] == "command exited with 0"
    assert lease.GpuLock(prof["paths"]["gpu_lock"]).acquire(m), "lock released"


def in_lease_unit(m, out):
    """Run what follows as the lease unit's ExecStopPost does: inside the unit's cgroup
    (after a v1 controller line, as on a hybrid system)."""
    m.write("/proc/self/cgroup", "12:freezer:/\n0::/user.slice/user-1000.slice/"
            f"user@1000.service/app.slice/{out['unit']}\n")


@pytest.mark.parametrize("cgroup", [
    None,
    "12:freezer:/\n0::/user.slice/user-1000.slice/user@1000.service/app.slice/x.scope\n",
    "0::/user.slice/user-1000.slice/user@1000.service/app.slice/tmux-spawn-1.scope\n",
    "0::/user.slice/user-1000.slice/user@1000.service/app.slice/bench-other.service\n",
])
def test_quiet_off_by_session_is_refused_outside_the_lease(m, prof, tmp_path, capsys,
                                                           cgroup):
    """The session is no secret: from an agent's shell, or another lease's unit, quiet
    off --session must not end the lease; the token, or the lease's own unit, can."""
    rc, out = start_with(m, tmp_path, capsys)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]))
    if cgroup is not None:
        m.write("/proc/self/cgroup", cgroup)
    rc, _ = bench(m, tmp_path, capsys, "quiet", "off", "--session", out["session"],
                  "--reason", "stop-post")
    assert rc == 3
    assert Quiet(m, prof).state() is not None
    assert not lease_rec(prof, out).get("ended_at")
    rc, _ = bench(m, tmp_path, capsys, "quiet", "off", "--session", out["session"],
                  "--force")
    assert rc == 3 and Quiet(m, prof).state() is not None
    assert bench(m, tmp_path, capsys, "quiet", "off", "--token", out["token"])[0] == 0
    assert Quiet(m, prof).state() is None

def test_command_failure_is_reported_and_restored(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    m.spawn_hook = lambda argv, env: 3
    assert unit_main(m, prof, tmp_path, out) == 3
    rec = lease_rec(prof, out)
    assert rec["result"]["exit"] == 1 and rec["restored"]
    assert Quiet(m, prof).state() is None


def test_an_agent_shell_exiting_does_not_restore(m, prof, tmp_path, capsys):
    """The agent launches `with` from a shell that then exits: the lease belongs to its
    own unit, so nothing is restored until the command ends."""
    m.add_proc(5555, "bash", 1, "/user.slice/user-1000.slice/session-2.scope")
    rc, out = start_with(m, tmp_path, capsys)
    seen = {}

    def command(argv, env):
        m.drop_proc(5555)  # the agent's tool call ends and its shell exits
        rec = lease_rec(prof, out)
        supervise.manual_deadman(m, prof, out["token"], out["session"], rec["deadline"],
                                 log=lambda s: None)
        seen["on"] = Quiet(m, prof).state() is not None
        seen["ended"] = lease_rec(prof, out).get("ended_at")
        rc2, st = bench(m, tmp_path, capsys, "status")
        seen["status"] = st
        return 0
    m.spawn_hook = command
    unit_main(m, prof, tmp_path, out)
    assert seen["on"] and not seen["ended"]
    assert seen["status"]["lease"]["phase"] == "running"
    assert "token" not in json.dumps(seen["status"])
    assert out["token"] not in json.dumps(seen["status"])


def test_two_leases_are_refused(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    assert rc == 0
    rc, out2 = start_with(m, tmp_path, capsys)
    assert rc == 3 and "is starting" in out2["error"]
    t0 = m.t
    rc, _ = start_with(m, tmp_path, capsys, "--wait-lease", "2m")
    assert rc == 3 and m.t - t0 >= 120, "waits up to --wait-lease, then refuses"
    m.spawn_hook = lambda argv, env: (
        bench(m, tmp_path, capsys, "with", "--max", "1h", "--", "x")[0])
    assert unit_main(m, prof, tmp_path, out) == 3, "refused whilst the first runs"


def claimed_but_not_launched(m, prof, session="lease-x-0000"):
    """Another front end has claimed the machine and not yet started its unit."""
    rec = leasefile.create(prof, {"session": session, "token": "t" * 16, "mode": "with",
                                  "unit": f"bench-{session}.service", "phase": "starting",
                                  "created_epoch": m.now(), "deadline": m.now() + 3600})
    assert leasefile.claim(m, prof, session)
    return rec


def test_lease_start_is_exclusive(m, prof, tmp_path, capsys):
    claimed_but_not_launched(m, prof)
    rc, out = start_with(m, tmp_path, capsys)
    assert rc == 3 and "lease-x-0000" in out["error"]
    t0 = m.t
    rc, out = start_with(m, tmp_path, capsys, "--wait-lease", "2m")
    assert rc == 3 and m.t - t0 >= 120
    assert not m.started_units


def test_a_stale_claim_is_taken_over(m, prof, tmp_path, capsys):
    rec = claimed_but_not_launched(m, prof)
    m.t += leasefile.CLAIM_STALE_S + 1  # its front end died before starting the unit
    rc, out = start_with(m, tmp_path, capsys)
    assert rc == 0 and leasefile.claim_holder(prof)["session"] == out["session"]
    assert leasefile.load(prof, rec["session"])["phase"] == "starting"


def test_a_stale_claim_takeover_cannot_remove_a_fresh_claim(m, prof, monkeypatch):
    """Two front ends find the same stale claim. Whilst one has judged it stale and not yet
    removed it, the other cannot take over: otherwise the first would then remove the
    second's fresh claim, and both would start a lease."""
    import threading
    claimed_but_not_launched(m, prof)
    m.t += leasefile.CLAIM_STALE_S + 1
    real = leasefile.claim_stale
    other = {}

    def other_front_end():
        leasefile.drop_stale_claim(m, prof)
        other["claimed"] = leasefile.claim(m, prof, "lease-b-0000")

    def stale_then_race(host, p, h):
        verdict = real(host, p, h)
        if "t" not in other:  # the first front end, between judging and removing
            other["t"] = threading.Thread(target=other_front_end)
            other["t"].start()
            other["t"].join(0.3)
            other["blocked"] = other["t"].is_alive()
        return verdict
    monkeypatch.setattr(leasefile, "claim_stale", stale_then_race)
    leasefile.drop_stale_claim(m, prof)
    mine = leasefile.claim(m, prof, "lease-a-0000")
    other["t"].join(5)
    assert other["blocked"], "the second front end must wait for the first's takeover"
    assert [mine, other["claimed"]].count(True) == 1
    holder = leasefile.claim_holder(prof)["session"]
    assert holder == ("lease-a-0000" if mine else "lease-b-0000")


def test_the_claim_is_released_when_the_lease_ends(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    m.spawn_hook = lambda argv, env: 0
    unit_main(m, prof, tmp_path, out)
    assert leasefile.claim_holder(prof) is None
    m.units[out["unit"]]["active"] = False
    assert start_with(m, tmp_path, capsys)[0] == 0


def test_with_is_refused_whilst_manual_bench_mode_is_on(m, prof, tmp_path, capsys):
    m.add_proc(5555, "bash", 1, "/user.slice/session-2.scope")
    assert bench(m, tmp_path, capsys, "quiet", "on", "--max", "1h", "--owner-pid",
                 "5555")[0] == 0
    rc, out = start_with(m, tmp_path, capsys)
    assert rc == 3 and "held by" in out["error"]


def test_with_waits_for_the_gpu_lock_holder(m, prof, tmp_path, capsys):
    other = lease.GpuLock(prof["paths"]["gpu_lock"])
    assert other.acquire(m)
    rc, out = start_with(m, tmp_path, capsys)
    assert rc == 3 and "GPU benchmark lock" in out["error"]
    other.release()


# A killed prepare ------------------------------------------------------------------------------
class Killed(BaseException):
    """SIGKILL: nothing in the process runs after it."""


def kill_during_baseline(m, prof, tmp_path, out, monkeypatch):
    def die(*a, **k):
        raise Killed()
    with monkeypatch.context() as mp:
        mp.setattr(leases, "ensure_baseline", die)
        mp.setattr(supervise, "finish_lease", lambda *a, **k: True)  # finally never runs
        with pytest.raises(Killed):
            unit_main(m, prof, tmp_path, out)
    m.units[out["unit"]]["active"] = False
    assert Quiet(m, prof).state() is not None and not stopped_items_back(m)


def test_a_killed_prepare_is_restored_by_its_exec_stop_post(m, prof, tmp_path, capsys,
                                                            monkeypatch):
    rc, out = start_with(m, tmp_path, capsys)
    kill_during_baseline(m, prof, tmp_path, out, monkeypatch)
    monkeypatch.setenv("SERVICE_RESULT", "signal")
    monkeypatch.setenv("EXIT_CODE", "killed")
    monkeypatch.setenv("EXIT_STATUS", "KILL")
    in_lease_unit(m, out)
    rc, _ = bench(m, tmp_path, capsys, "quiet", "off", "--session", out["session"],
                  "--reason", "stop-post")
    assert rc == 0
    assert Quiet(m, prof).state() is None and stopped_items_back(m)
    rec = lease_rec(prof, out)
    assert rec["restored"] and "signal" in rec["end_reason"] and "KILL" in rec["end_reason"]
    assert os.path.exists(os.path.join(rec["dir"], "record-restore.json"))


def test_a_killed_prepare_is_restored_by_the_dead_man(m, prof, tmp_path, capsys,
                                                      monkeypatch):
    rc, out = start_with(m, tmp_path, capsys)
    kill_during_baseline(m, prof, tmp_path, out, monkeypatch)
    rec = lease_rec(prof, out)
    assert supervise.manual_deadman(m, prof, out["token"], out["session"], rec["deadline"],
                                    log=lambda s: None) == 0
    assert Quiet(m, prof).state() is None and stopped_items_back(m)
    assert lease_rec(prof, out)["end_reason"] == "dead-man: lease unit gone"


def test_dead_man_leaves_a_preparing_lease_alone(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    rec = lease_rec(prof, out)
    assert supervise.manual_deadman(m, prof, out["token"], out["session"], rec["deadline"],
                                    log=lambda s: None) == 0
    assert not lease_rec(prof, out).get("ended_at")
    assert ["systemctl", "--user", "stop",
            f"bench-{out['session']}-deadman.timer"] not in m.calls


def test_exec_stop_post_after_max_records_the_reason(m, prof, tmp_path, capsys, monkeypatch):
    rc, out = start_with(m, tmp_path, capsys)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]))
    monkeypatch.setenv("SERVICE_RESULT", "timeout")
    m.t = float(lease_rec(prof, out)["deadline"])  # RuntimeMaxSec fires at the deadline
    in_lease_unit(m, out)
    assert bench(m, tmp_path, capsys, "quiet", "off", "--session", out["session"],
                 "--reason", "stop-post")[0] == 0
    assert lease_rec(prof, out)["end_reason"] == "maximum duration reached (RuntimeMaxSec)"


def test_exec_stop_post_after_a_stop_timeout_records_the_reason(m, prof, tmp_path, capsys,
                                                                monkeypatch):
    """A stop (restore, the dead-man, Ctrl-C) whose unit outlasted TimeoutStopSec also gives
    SERVICE_RESULT=timeout; before the deadline that is not the maximum duration."""
    rc, out = start_with(m, tmp_path, capsys)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]))
    monkeypatch.setenv("SERVICE_RESULT", "timeout")
    in_lease_unit(m, out)
    assert bench(m, tmp_path, capsys, "quiet", "off", "--session", out["session"],
                 "--reason", "stop-post")[0] == 0
    rec = lease_rec(prof, out)
    assert rec["end_reason"] == "lease unit stop timed out (TimeoutStopSec)"
    assert record.end_category(rec["end_reason"]) == "unit-ended"


# Expiry, exec and lost leases ------------------------------------------------------------------
def test_expiry_stops_exec_units_and_token_calls_exit_5(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys, cmd=("bench-script",))
    tok = out["token"]
    seen = {}

    def command(argv, env):
        rc, ex = bench(m, tmp_path, capsys, "exec", "--token", tok, "--name", "server",
                       "--", "llama-server", "-m", "model.gguf")
        seen["exec"] = (rc, ex)
        rec = lease_rec(prof, out)
        m.t = rec["deadline"] + 1  # --max passes
        supervise.manual_deadman(m, prof, tok, out["session"], rec["deadline"],
                                 log=lambda s: None)
        seen["after"] = {
            "ready": bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration", "60"),
            "open": bench(m, tmp_path, capsys, "window", "open", "--token", tok),
            "close": bench(m, tmp_path, capsys, "window", "close", "--token", tok,
                           "--window", "w-0001"),
            "exec": bench(m, tmp_path, capsys, "exec", "--token", tok, "--", "x"),
            "record": bench(m, tmp_path, capsys, "record", "--token", tok),
            "restore": bench(m, tmp_path, capsys, "restore", "--token", tok)}
        return None  # still running: the unit's stop ends it
    m.spawn_hook = command
    unit_main(m, prof, tmp_path, out)
    rc, ex = seen["exec"]
    assert rc == 0 and ex["unit"] == f"bench-{out['session']}-exec-server.service"
    argv = next(a for n, a in m.started_units if n == ex["unit"])
    assert f"BindsTo={out['unit']}" in argv and f"After={out['unit']}" in argv
    assert argv[-4:] == ["--", "llama-server", "-m", "model.gguf"]
    assert not any("BENCH_TOKEN" in a or tok in a for a in argv)
    assert "lease-exec" in argv, "exec reads the lease's env file at start"
    assert ["systemctl", "--user", "stop", ex["unit"]] in m.calls, "exec unit stopped"
    assert ["systemctl", "--user", "stop", out["unit"]] in m.calls, "lease unit stopped"
    for name, (rc, body) in seen["after"].items():
        assert rc == 5 and body["error"] == "lease lost", name
    rec = lease_rec(prof, out)
    assert rec["end_reason"] == "dead-man: maximum duration passed" and rec["restored"]
    assert Quiet(m, prof).state() is None and stopped_items_back(m)


def test_the_command_group_is_stopped_before_the_restore(m, prof, tmp_path, capsys):
    """A command still running when the lease ends (here --max) is stopped with its whole
    process group, and only then is the machine restored."""
    rc, out = start_with(m, tmp_path, capsys, cmd=("bench-script",))
    seen = {}

    def command(argv, env):
        m.t = lease_rec(prof, out)["deadline"] + 1
        return None  # still running
    m.spawn_hook = command
    m.on_group_stop = lambda p: seen.setdefault("on", Quiet(m, prof).state() is not None)
    unit_main(m, prof, tmp_path, out)
    assert m.group_stops == [["bench-script"]]
    assert seen["on"] is True, "stopped whilst bench mode was still on"
    assert Quiet(m, prof).state() is None
    assert lease_rec(prof, out)["end_reason"] == "maximum duration passed"


def test_unknown_token_is_lease_lost(m, prof, tmp_path, capsys):
    for argv in (["ready", "--duration", "5"], ["window", "open"], ["record"], ["restore"],
                 ["exec", "--", "x"]):
        rc, body = bench(m, tmp_path, capsys, argv[0], "--token", "nope", *argv[1:])
        assert rc == 5 and body["error"] == "lease lost", argv


def test_token_calls_whilst_preparing_say_not_yet(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    rc, body = bench(m, tmp_path, capsys, "ready", "--token", out["token"], "--duration",
                     "60")
    assert rc == 75 and "preparing" in body["reasons"][0]
    rc, body = bench(m, tmp_path, capsys, "record", "--token", out["token"])
    assert rc == 0, "a record can be taken at any time"


def test_exec_refuses_a_second_unit_of_the_same_name(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    seen = {}

    def command(argv, env):
        seen["a"] = bench(m, tmp_path, capsys, "exec", "--token", out["token"], "--name",
                          "srv", "--", "x")[0]
        seen["b"] = bench(m, tmp_path, capsys, "exec", "--token", out["token"], "--name",
                          "srv", "--", "x")[0]
        return 0
    m.spawn_hook = command
    unit_main(m, prof, tmp_path, out)
    assert seen == {"a": 0, "b": 3}


# Manual prepare --------------------------------------------------------------------------------
def test_prepare_holds_until_the_owner_goes(m, prof, tmp_path, capsys):
    m.add_proc(6000, "python3", 1, "/user.slice/session-2.scope")
    rc, out = bench(m, tmp_path, capsys, "prepare", "--max", "2h", "--owner-pid", "6000")
    assert rc == 0 and out["token"]
    held = {}

    def tick(t):
        rec = lease_rec(prof, out)
        if rec.get("phase") == "held" and "t" not in held:
            held["t"] = t
            held["on"] = Quiet(m, prof).state() is not None
            m.drop_proc(6000)
    ticking(m)
    inner = m.on_sleep
    m.on_sleep = lambda t: (inner(t), tick(t))
    assert unit_main(m, prof, tmp_path, out) == 0
    assert held["on"]
    rec = lease_rec(prof, out)
    assert rec["end_reason"] == "owner process gone" and rec["restored"]
    assert m.t - held["t"] <= 2 * leases.POLL_S


def test_prepare_with_idle_ends_without_token_calls(m, prof, tmp_path, capsys):
    rc, out = bench(m, tmp_path, capsys, "prepare", "--max", "24h", "--idle", "10m",
                       "--owner-approved", "test owner, test time")
    assert rc == 0
    assert unit_main(m, prof, tmp_path, out) == 0
    rec = lease_rec(prof, out)
    assert "--idle" in rec["end_reason"] and rec["restored"]
    assert 600 < rec["ended_epoch"] - rec["running_epoch"] <= 600 + 2 * leases.POLL_S


def test_idle_does_not_count_during_preparation(m, prof, tmp_path, capsys):
    """A preparation longer than --idle (a slow cool-down, say) does not end the lease:
    the dead-man counts --idle only from when the lease is held."""
    rc, out = bench(m, tmp_path, capsys, "prepare", "--max", "24h", "--idle", "10m",
                    "--owner-approved", "test owner, test time")
    seen = {}

    def tick(t):
        rec = lease_rec(prof, out)
        if rec.get("phase") not in leases.leasefile.HELD and "dm" not in seen \
                and rec.get("phase") in ("baseline", "cool-down", "gate"):
            m.t += 1200  # twice --idle, still preparing
            seen["dm"] = supervise.manual_deadman(m, prof, out["token"], out["session"],
                                                  rec["deadline"], log=lambda s: None)
            seen["ended"] = lease_rec(prof, out).get("ended_at")
    ticking(m)
    inner = m.on_sleep
    m.on_sleep = lambda t: (inner(t), tick(t))
    unit_main(m, prof, tmp_path, out)
    assert "dm" in seen and not seen["ended"], "ended whilst preparing"
    rec = lease_rec(prof, out)
    assert "--idle" in rec["end_reason"]
    assert 600 < rec["ended_epoch"] - rec["running_epoch"] <= 600 + 2 * leases.POLL_S


def test_token_calls_renew_the_idle_heartbeat(m, prof, tmp_path, capsys):
    rc, out = bench(m, tmp_path, capsys, "prepare", "--max", "24h", "--idle", "10m",
                       "--owner-approved", "test owner, test time")
    calls = {"n": 0}

    def tick(t):
        rec = lease_rec(prof, out)
        if rec.get("phase") == "held":
            calls["n"] += 1
            if calls["n"] % 60 == 0 and calls["n"] <= 600:  # every 5 min, for 50 min
                bench(m, tmp_path, capsys, "record", "--token", out["token"])
    ticking(m)
    inner = m.on_sleep
    m.on_sleep = lambda t: (inner(t), tick(t))
    unit_main(m, prof, tmp_path, out)
    rec = lease_rec(prof, out)
    assert rec["running_epoch"] + 3000 < rec["ended_epoch"], "kept alive by token calls"


def test_restore_ends_a_manual_lease(m, prof, tmp_path, capsys):
    m.add_proc(6000, "python3", 1, "/user.slice/session-2.scope")
    rc, out = bench(m, tmp_path, capsys, "prepare", "--max", "2h", "--owner-pid", "6000")
    seen = {}

    def tick(t):
        if lease_rec(prof, out).get("phase") == "held" and "rc" not in seen:
            seen["rc"], seen["body"] = bench(m, tmp_path, capsys, "restore", "--token",
                                             out["token"])
    ticking(m)
    inner = m.on_sleep
    m.on_sleep = lambda t: (inner(t), tick(t))
    unit_main(m, prof, tmp_path, out)
    assert seen["rc"] == 0 and seen["body"]["restored"] is True
    assert "token" not in seen["body"]
    rec = lease_rec(prof, out)
    assert rec["end_reason"] == "restore requested"
    assert Quiet(m, prof).state() is None and stopped_items_back(m)


# ready -----------------------------------------------------------------------------------------
def run_with(m, prof, tmp_path, capsys, body, *extra):
    rc, out = start_with(m, tmp_path, capsys, *extra)
    seen = {}

    def command(argv, env):
        if "done" not in seen:
            seen["done"] = True
            body(out, seen)
        return 0
    m.spawn_hook = command
    unit_main(m, prof, tmp_path, out)
    return out, seen


def test_ready_cools_down_and_gates(m, prof, tmp_path, capsys):
    def body(out, seen):
        seen["r"] = bench(m, tmp_path, capsys, "ready", "--token", out["token"],
                          "--duration", "60")
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["r"]
    assert rc == 0 and r["ready"] is True and r["gate"]["verdict"] == "pass"
    assert r["cool"]["result"] == "cool" and r["baseline"]["cpu"] is not None


def test_ready_waits_for_a_timer_due_within_the_iteration(m, prof, tmp_path, capsys):
    def body(out, seen):
        m.timers.append({"unit": "backup.timer", "next": m.t + 300, "user": True})
        seen["r"] = bench(m, tmp_path, capsys, "ready", "--token", out["token"],
                          "--duration", "600", "--wait", "1m")
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["r"]
    assert rc == 75 and any("backup.timer" in x for x in r["reasons"])


def test_ready_needs_a_person_when_the_gate_aborts(m, prof, tmp_path, capsys):
    def body(out, seen):
        m.write("/sys/class/power_supply/AC/online", "0\n")
        seen["r"] = bench(m, tmp_path, capsys, "ready", "--token", out["token"],
                          "--duration", "60")
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["r"][0] == 4


def test_ready_rebaselines_an_aged_baseline_under_the_lease(m, prof, tmp_path, capsys):
    def body(out, seen):
        tok = out["token"]
        m.t += prof["thermal"]["baseline_max_age_s"] + 1
        seen["first"] = bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration",
                              "60", "--wait", "30s")
        unit = f"bench-{out['session']}-baseline.service"
        seen["argv"] = next(a for n, a in m.started_units if n == unit)
        seen["job"] = leases.baseline_job(m, prof, out["session"], "baseline is old",
                                          log=lambda s: None)
        m.units[unit]["active"] = False
        seen["second"] = bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration",
                               "60")
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["first"]
    assert rc == 75 and r["phase"] == "baseline"
    assert "lease-baseline" in seen["argv"] and f"BindsTo={out['unit']}" in seen["argv"]
    assert seen["job"] == 0
    assert seen["second"][0] == 0
    b = json.load(open(os.path.join(lease_rec(prof, out)["dir"], "baseline.json")))
    assert b["session"] == out["session"], "only the lease's own baseline"


def test_ready_never_adopts_a_warmer_baseline(m, prof, tmp_path, capsys):
    def body(out, seen):
        tok = out["token"]
        m.t += prof["thermal"]["baseline_max_age_s"] + 1
        bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration", "60", "--wait",
              "10s")
        m.cpu_temp += prof["thermal"]["margin_c"] + 2
        m.sync_sensors()
        seen["job"] = leases.baseline_job(m, prof, out["session"], "baseline is old",
                                          log=lambda s: None)
        m.units[f"bench-{out['session']}-baseline.service"]["active"] = False
        seen["r"] = bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration", "60")
        m.t += prof["thermal"]["warmer_max_s"] + 1
        seen["job2"] = leases.baseline_job(m, prof, out["session"], "retry",
                                           cooled=True, log=lambda s: None)
        seen["r2"] = bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration", "60")
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["job"] == 75
    rc, r = seen["r"]
    assert rc == 75 and r["phase"] == "warmer-wait" and "warmer" in r["reasons"][0]
    assert seen["job2"] == 4 and seen["r2"][0] == 4


def test_ready_swap_reset_needs_the_helper(m, prof, tmp_path, capsys):
    def body(out, seen):
        m.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 1000000 kB\n"
                "SwapFree: 400000 kB\n")
        seen["r"] = bench(m, tmp_path, capsys, "ready", "--token", out["token"],
                          "--duration", "60", "--swap-reset-above", "100")
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["r"][0] == 3 and "root helper" in seen["r"][1]["reasons"][0]


def test_ready_resets_swap_through_the_helper(machine, tmp_path, capsys, monkeypatch):
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)})
    ticking(machine)
    monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.0)

    def body(out, seen):
        machine.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 1000000 kB\n"
                      "SwapFree: 400000 kB\n")
        seen["r"] = bench(machine, tmp_path, capsys, "ready", "--token", out["token"],
                          "--duration", "60", "--swap-reset-above", "100")
    out, seen = run_with(machine, prof, tmp_path, capsys, body)
    rc, r = seen["r"]
    assert rc == 0 and r["swap_reset"]["ok"] and ["swap-reset"] in machine.helper_calls


# Windows ---------------------------------------------------------------------------------------
def window(m, tmp_path, capsys, tok, during=None, seconds=60):
    rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
    assert rc == 0, o
    m.t += seconds
    if during:
        during()
    return bench(m, tmp_path, capsys, "window", "close", "--token", tok, "--window",
                 o["window"])


def test_window_verdicts(m, prof, tmp_path, capsys):
    def body(out, seen):
        tok, own = out["token"], "/user.slice/user-1000.slice/user@1000.service/app.slice/"
        seen["clean"] = window(m, tmp_path, capsys, tok)

        def own_server():  # an exec unit's server, busy: the benchmark's own
            cg = own + f"bench-{out['session']}-exec-srv.service"
            m.add_proc(7001, "llama-server", 3000, cg)
            m.add_cgroup_cpu(cg, 30.0)
        seen["own"] = window(m, tmp_path, capsys, tok, own_server)

        def agent_shell():  # the agent's own shell is foreign
            cg = "/user.slice/user-1000.slice/session-2.scope"
            m.add_proc(7002, "bash", 2000, cg)
            m.add_cgroup_cpu(cg, 20.0)
        seen["foreign"] = window(m, tmp_path, capsys, tok, agent_shell)
        seen["again"] = bench(m, tmp_path, capsys, "window", "close", "--token", tok,
                              "--window", seen["clean"][1]["window"])
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["clean"]
    assert rc == 0 and r["verdict"] == "clean" and r["reasons"] == []
    assert r["window"] == "w-0001" and r["measure_s"] == 60
    assert seen["own"][0] == 0, seen["own"][1]["reasons"]
    rc, r = seen["foreign"]
    assert rc == 1 and r["verdict"] == "contaminated"
    assert any("bash(7002)" in x for x in r["reasons"])
    assert seen["again"][0] == 2, "a window closes once"
    wdir = os.path.join(lease_rec(prof, out)["dir"], "windows", "w-0001")
    assert {"open.json", "result.json"} <= set(os.listdir(wdir))
    sampler = [n for n, a in m.started_units if n.endswith("-win-w-0001.service")]
    assert sampler and ["systemctl", "--user", "stop", sampler[0]] in m.calls


def test_window_subtracts_the_bench_commands_own_cpu(m, prof, tmp_path, capsys,
                                                    monkeypatch):
    """The `window` commands run in the caller's cgroup; their CPU inside the window is
    accounted like the dead-man's and taken off the foreign CPU."""
    def body(out, seen):
        tok = out["token"]
        rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        m.t += 10
        cg = "/user.slice/user-1000.slice/session-2.scope"
        m.add_cgroup_cpu(cg, 0.6)  # the close command's own start-up, in the shell's cgroup
        monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.6)
        seen["r"] = bench(m, tmp_path, capsys, "window", "close", "--token", tok,
                          "--window", o["window"])
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["r"]
    assert rc == 0, r["reasons"]
    assert r["counters"]["deadman_cpu_s"] == 0.6 and r["counters"]["foreign_cpu_s"] == 0


def test_window_inside_the_lease_does_not_account_its_own_cpu(m, prof, tmp_path, capsys,
                                                              monkeypatch):
    """Run from the lease's command, the window commands are in an own cgroup: their CPU
    is already the benchmark's own and must not also be taken off the foreign CPU."""
    def body(out, seen):
        tok = out["token"]
        m.write("/proc/self/cgroup", "0::/user.slice/user-1000.slice/user@1000.service/"
                f"app.slice/bench-{out['session']}.service\n")
        monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.6)
        rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        m.t += 10
        seen["r"] = bench(m, tmp_path, capsys, "window", "close", "--token", tok,
                          "--window", o["window"])
        seen["file"] = os.path.exists(os.path.join(lease_rec(prof, out)["dir"],
                                                   supervise.DEADMAN_CPU))
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["r"]
    assert rc == 0 and r["counters"]["deadman_cpu_s"] == 0
    assert not seen["file"]


def test_window_open_rechecks_the_quiet_state(m, prof, tmp_path, capsys):
    def body(out, seen):
        m.containers["d" * 64]["running"] = True  # a stopped container came back
        seen["drift"] = bench(m, tmp_path, capsys, "window", "open", "--token", out["token"])
        m.containers["d" * 64]["running"] = False
        m.timers.append({"unit": "backup.timer", "next": m.t + 30, "user": True})
        seen["timer"] = bench(m, tmp_path, capsys, "window", "open", "--token", out["token"],
                              "--duration", "60")
        m.timers.clear()
        m.add_proc(7100, "llama-bench", 1, "/user.slice/session-3.scope")
        seen["other"] = bench(m, tmp_path, capsys, "window", "open", "--token", out["token"])
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    for k, needle in (("drift", "container restarted"), ("timer", "backup.timer"),
                      ("other", "other benchmark process")):
        rc, r = seen[k]
        assert rc == 75 and any(needle in x for x in r["reasons"]), (k, r)


# record, status --------------------------------------------------------------------------------
def test_record_command(m, prof, tmp_path, capsys):
    def body(out, seen):
        seen["full"] = bench(m, tmp_path, capsys, "record", "--token", out["token"])
        seen["pub"] = bench(m, tmp_path, capsys, "record", "--token", out["token"],
                            "--public", "--out", str(tmp_path / "pub.json"))
        seen["again"] = bench(m, tmp_path, capsys, "record", "--token", out["token"],
                              "--out", str(tmp_path / "pub.json"))
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, full = seen["full"]
    assert rc == 0 and full["private"]["command"] == ["bench-script", "--iterations", "3"]
    assert full["public"]["bench_mode"]["containers_stopped"] > 0
    assert full["public"]["lease"]["mode"] == "with"
    rc, pub = seen["pub"]
    assert rc == 0 and "private" not in pub
    assert json.load(open(tmp_path / "pub.json")) == pub
    assert seen["again"][0] == 2


def test_status_without_a_lease(m, prof, tmp_path, capsys):
    rc, st = bench(m, tmp_path, capsys, "status")
    assert rc == 0 and st["bench_mode"] == "off" and st["lease"] is None


def test_status_after_a_lease_shows_the_last_one(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    m.spawn_hook = lambda argv, env: 0
    unit_main(m, prof, tmp_path, out)
    rc, st = bench(m, tmp_path, capsys, "status")
    assert st["lease"] is None and st["last_lease"]["end_reason"] == "command exited with 0"


def test_status_marks_a_lease_whose_unit_never_started_as_stale(m, prof, tmp_path, capsys):
    claimed_but_not_launched(m, prof)
    rc, st = bench(m, tmp_path, capsys, "status")
    assert rc == 0 and st["lease"] is None
    assert st["last_lease"]["session"] == "lease-x-0000" and st["last_lease"]["stale"]
    rc, out = start_with(m, tmp_path, capsys, "--wait-lease", "10m")  # stale claim: taken
    rc, st = bench(m, tmp_path, capsys, "status")
    assert st["lease"]["session"] == out["session"] and st["lease"]["stale"] is False


def test_recover_ends_a_lease_whose_unit_is_gone(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]))
    m.units[out["unit"]]["active"] = False  # rebooted
    assert bench(m, tmp_path, capsys, "recover")[0] == 0
    rec = lease_rec(prof, out)
    assert rec["ended_at"] and rec["restored"] and Quiet(m, prof).state() is None


def test_thermal_warmer_is_the_drivers_rule(prof):
    assert thermal.warmer(prof, None, {"cpu": 90}) is None
    assert thermal.warmer(prof, {"cpu": 40, "gpu": 40}, {"cpu": 42, "gpu": 40}) is None
    assert "CPU" in thermal.warmer(prof, {"cpu": 40, "gpu": 40}, {"cpu": 44, "gpu": 40})


def test_host_stop_group_stops_the_commands_children(tmp_path):
    """Real processes (sh and sleep only): a background child of the command dies too."""
    import signal
    import time as _t
    from benchmark_ready.hostio import Host
    # Earlier tests run the lease unit's finally, which ignores SIGTERM in this process;
    # an ignored signal would be inherited by the command.
    old = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        _stop_group_check(tmp_path, Host, _t)
    finally:
        signal.signal(signal.SIGTERM, old)


def _stop_group_check(tmp_path, Host, _t):
    h = Host(str(tmp_path / "root"))
    log = str(tmp_path / "cmd.log")
    p = h.spawn(["sh", "-c", "sleep 60 & echo $!; wait"], {"PATH": os.environ["PATH"]},
                str(tmp_path), log)
    child = None
    for _ in range(100):
        text = open(log).read().strip() if os.path.exists(log) else ""
        if text:
            child = int(text.splitlines()[0])
            break
        _t.sleep(0.05)
    assert child
    h.stop_group(p, timeout=5)
    assert p.poll() is not None
    for _ in range(50):
        if not os.path.exists(f"/proc/{child}") or \
                open(f"/proc/{child}/stat").read().split()[2] == "Z":
            break
        _t.sleep(0.05)
    else:
        raise AssertionError("the background child survived")


def test_deadman_cpu_updates_are_locked(tmp_path):
    """The dead-man and window commands of one lease add to the same total at once."""
    import multiprocessing as mp
    d = str(tmp_path)
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_add_many, args=(d, 150)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    rec = json.load(open(os.path.join(d, supervise.DEADMAN_CPU)))
    assert rec["runs"] == 600 and abs(rec["cpu_s"] - 0.6) < 1e-6


def _add_many(d, n):
    for _ in range(n):
        supervise.account_deadman_cpu(d, 0.001)



# Unattended limit ------------------------------------------------------------------------------
def test_max_above_the_unattended_limit_needs_the_owner(m, prof, tmp_path, capsys):
    assert leases.MAX_UNATTENDED_S == 2 * 3600
    for cmd in (["with", "--max", "3h", "--", "x"],
                ["prepare", "--max", "2h1s", "--idle", "10m"],
                ["with", "--max", "3h", "--owner-approved", " ", "--", "x"]):
        rc, out = bench(m, tmp_path, capsys, *cmd)
        assert rc == 3 and "owner" in out["error"] and "--owner-approved" in out["error"]
    assert not m.started_units and leasefile.all_leases(prof) == []
    assert leasefile.claim_holder(prof) is None
    rc, out = bench(m, tmp_path, capsys, "with", "--max", "2h", "--", "x")
    assert rc == 0 and "owner_approved" not in out


def test_owner_approval_is_recorded(m, prof, tmp_path, capsys):
    rc, out = bench(m, tmp_path, capsys, "with", "--max", "6h", "--owner-approved",
                    "A. Owner in chat, 22 Dec 2026 10:00", "--", "bench-script")
    assert rc == 0
    assert lease_rec(prof, out)["owner_approved"] == "A. Owner in chat, 22 Dec 2026 10:00"
    m.spawn_hook = lambda argv, env: 0
    unit_main(m, prof, tmp_path, out)
    d = lease_rec(prof, out)["dir"]
    for kind in ("prepare", "restore"):
        r = json.load(open(os.path.join(d, f"record-{kind}.json")))
        assert r["private"]["owner_approved"] == "A. Owner in chat, 22 Dec 2026 10:00"
        assert "owner_approved" not in json.dumps(r["public"])


def test_unattended_limit_is_policy_not_a_profile_key(tmp_path):
    """The two-hour rule is the owner's policy, fixed in code; the profile holds machine
    specifics only."""
    from benchmark_ready import profile
    assert "max_unattended" not in json.dumps(profile.DEFAULTS)
    with pytest.raises(profile.ProfileError):
        make_profile(str(tmp_path), lease={"max_unattended": "24h"})


def _gpu_samples(prof, out, wid, reasons):
    """Write the window's 1 Hz GPU samples, one per clock-event reasons value."""
    path = os.path.join(lease_rec(prof, out)["dir"], "windows", wid, "samples.jsonl")
    with open(path, "a") as f:
        for r in reasons:
            f.write(json.dumps({"gpu": {"clocks_event_reasons_active": r},
                                "gpu_apps": []}) + "\n")


@pytest.mark.parametrize("recorded, clean", [([], False), (["sw-thermal-slowdown"], True)])
def test_window_throttle_recorded_not_judged(m, tmp_path, capsys, recorded, clean):
    """A reason the profile lists in `throttle_recorded` leaves the window clean but its
    share of samples is still recorded; without it the same samples contaminate."""
    prof = make_profile(str(tmp_path), contamination={"throttle_recorded": recorded})

    def body(out, seen):
        def hot():
            _gpu_samples(prof, out, "w-0001", ["0x24", "0x24", "0x4", "0x1"])
        seen["w"] = window(m, tmp_path, capsys, out["token"], hot)
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["w"]
    assert (rc == 0) is clean and r["clean"] is clean
    assert ("GPU throttled (sw-thermal-slowdown) during the run" in r["reasons"]) is not clean
    fr = r["counters"]["throttle_fractions"]
    assert fr["sw-thermal-slowdown"] == 0.5 and fr["hw-slowdown"] == 0.0
    assert r["counters"]["sw_power_cap_fraction"] == 0.75


def test_window_throttle_recorded_still_judges_other_reasons(m, tmp_path, capsys):
    prof = make_profile(str(tmp_path), contamination={"throttle_recorded":
                                                      ["sw-thermal-slowdown"]})

    def body(out, seen):
        seen["w"] = window(m, tmp_path, capsys, out["token"],
                           lambda: _gpu_samples(prof, out, "w-0001", ["0x60"]))
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["w"]
    assert rc == 1
    assert "GPU throttled (hw-thermal-slowdown) during the run" in r["reasons"]
    assert not any("sw-thermal-slowdown" in x for x in r["reasons"])


def _ended_unit_still_restoring(m, prof, session="lease-f-0000"):
    """A lease whose unit has ended it but is still in its ExecStopPost restore."""
    unit = f"bench-{session}.service"
    rec = leasefile.create(prof, {"session": session, "token": "t" * 16, "mode": "with",
                                  "unit": unit, "phase": "ended", "cmd_rc": 0,
                                  "ended_at": "2026-01-01T00:00:00Z", "restored": False,
                                  "result": {"exit": 0}, "created_epoch": m.now(),
                                  "deadline": m.now() + 3600})
    m.units[unit] = {"active": "deactivating", "load": "loaded", "cgroup": None,
                     "runtime_mask": False}
    return rec, unit


def test_follow_reports_after_the_unit_has_restored(m, prof):
    rec, unit = _ended_unit_still_restoring(m, prof)
    n = {"i": 0}

    def restore_finishes(t):
        n["i"] += 1
        if n["i"] == 3:  # the ExecStopPost pass completes
            cur = leasefile.load(prof, rec["session"])
            cur["restored"] = True
            leasefile.save(cur)
            m.units[unit]["active"] = False
    m.on_sleep = restore_finishes
    rc, out = leases._await(m, prof, rec, True, lambda s: None)
    assert n["i"] >= 3 and rc == 0 and out["restored"] is True


def test_follow_gives_up_waiting_for_a_stuck_unit(m, prof):
    rec, unit = _ended_unit_still_restoring(m, prof)
    t0 = m.monotonic()
    rc, out = leases._await(m, prof, rec, True, lambda s: None)
    assert rc == leases.NOT_CLEAN and out["restored"] is False
    assert leases.ENDED_WAIT_S <= m.monotonic() - t0 <= leases.ENDED_WAIT_S + 5


def test_without_follow_an_ended_unrestored_lease_is_never_ok(m, prof):
    """Ended but not restored, its unit still restoring past START_WAIT_S: `with` without
    --follow waits for the unit, then reports the failure, never 0."""
    rec, unit = _ended_unit_still_restoring(m, prof)
    cur = leasefile.load(prof, rec["session"])
    cur["result"] = {"exit": 4}
    leasefile.save(cur)
    t0 = m.monotonic()

    def unit_stops(t):
        if m.monotonic() - t0 > leases.START_WAIT_S + 30:
            m.units[unit]["active"] = False
    m.on_sleep = unit_stops
    rc, out = leases._await(m, prof, rec, False, lambda s: None)
    assert rc == leases.NOT_CLEAN and out["restored"] is False
    assert m.monotonic() - t0 > leases.START_WAIT_S
