import json
import os

import pytest
from benchhost import driver, lease, workloads
from benchhost.journal import Journal
from benchhost.quiet import Quiet
from benchhost.store import read_jsonl, write_json_atomic

PLAN = """
[session]
name = "dry"
purpose = "test"
rounds = 2
seed = 11
warmup = 1
gate_duration_s = 60
iteration_budget_s = 120
retry_cap = 1

[[config]]
id = "sleep"
workload = "dry-sleep"
params = { seconds = 2 }

[[config]]
id = "cpu"
workload = "dry-cpu"
params = { mib = 1, reps = 2 }
"""


def ticking(machine):
    """Every sleep: CPU counters advance with the machine idle."""
    state = {"n": 0}

    def hook(t):
        state["n"] += 1
        n = state["n"]
        machine.set_cpu(total=1000 + n * 10000, idle=990 + n * 9950)
    machine.on_sleep = hook


def make_session(prof, tmp_path, plan=PLAN):
    sdir = os.path.join(prof["paths"]["results_dir"], "20260101T000000Z-dry")
    os.makedirs(sdir)
    with open(os.path.join(sdir, "plan.toml"), "w") as f:
        f.write(plan)
    return sdir


def drive(machine, prof, sdir, token="tok"):
    machine.unit("bench-20260101T000000Z-dry.service", active=True)
    d = driver.Driver(machine, prof, None, sdir, token, "bench-20260101T000000Z-dry.service")
    return d.run()


def test_full_dry_session_restores_and_journals(machine, prof, tmp_path):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ends = [r for r in recs if r["kind"] == "end"]
    assert [e["status"] for e in ends] == ["clean"] * 4
    assert recs[-1]["kind"] == "session-end"
    assert Quiet(machine, prof).state() is None, "machine restored"
    assert all(c["running"] for c in machine.containers.values())
    assert len(os.listdir(os.path.join(sdir, "iterations"))) == 4
    res = json.load(open(os.path.join(sdir, "iterations", ends[0]["dir"], "result.json")))
    assert res["status"] == "clean" and "wall_s" in res["metrics"]
    # deadman armed then disarmed
    assert any(c[0] == "systemd-run" and any("deadman" in x for x in c) for c in machine.calls)


def test_contaminated_iteration_is_kept_and_requeued(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    calls = {"n": 0}
    real = workloads.DrySleep.measure

    def noisy(self):
        calls["n"] += 1
        if calls["n"] == 1:  # Ollama woke up during the first measurement
            machine.set_cgroup_cpu("/system.slice/ollama.service", 55)
        return real(self)
    monkeypatch.setattr(workloads.DrySleep, "measure", noisy)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ends = [r for r in recs if r["kind"] == "end"]
    assert [e["status"] for e in ends].count("contaminated") == 1
    assert [e["status"] for e in ends].count("clean") == 4
    assert any(r["kind"] == "requeue" for r in recs)
    bad = next(e for e in ends if e["status"] == "contaminated")
    assert any("ollama.service" in x for x in bad["reasons"])
    assert os.path.exists(os.path.join(sdir, "iterations", bad["dir"], "result.json"))


def test_retry_cap_drops_slot(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)

    def always_fails(self):
        raise workloads.WorkloadError("boom")
    monkeypatch.setattr(workloads.DryCpu, "measure", always_fails)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    assert sum(r["kind"] == "dropped" for r in recs) == 2  # one per round, cap 1
    assert Quiet(machine, prof).state() is None


def test_type_error_in_workload_is_an_iteration_failure(machine, prof, tmp_path, monkeypatch):
    """A bug tripped by a missing reading fails the iteration; the session carries on."""
    ticking(machine)
    sdir = make_session(prof, tmp_path)

    def none_format(self):
        return f"{None:.1%}"
    monkeypatch.setattr(workloads.DryCpu, "measure", none_format)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ends = [r for r in recs if r["kind"] == "end"]
    failed = [e for e in ends if e["status"] == "failed"]
    assert failed and all("TypeError" in e["reasons"][0] for e in failed)
    assert any(e["status"] == "clean" for e in ends)  # the other configuration carried on
    assert Quiet(machine, prof).state() is None


def test_resume_after_kill_mid_iteration(machine, prof, tmp_path):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    assert drive(machine, prof, sdir) == 0
    # simulate a second session dir killed mid-run: copy the session header + a start only
    sdir2 = os.path.join(prof["paths"]["results_dir"], "20260101T000000Z-dry2")
    os.makedirs(sdir2)
    with open(os.path.join(sdir2, "plan.toml"), "w") as f:
        f.write(PLAN)
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    j = Journal(os.path.join(sdir2, "journal.jsonl"))
    j.append("session", **{k: v for k, v in recs[0].items() if k not in ("kind", "at")})
    j.append("start", slot=1, dir="slot001-0001")
    d = driver.Driver(machine, prof, None, sdir2, "tok2", "bench-x.service")
    machine.unit("bench-x.service", active=True)
    assert d.run() == 0
    recs2 = read_jsonl(os.path.join(sdir2, "journal.jsonl"))
    ends = [r for r in recs2 if r["kind"] == "end"]
    assert ends[0]["status"] == "interrupted"
    assert [e["status"] for e in ends[1:]] == ["clean"] * 4
    # same order as the original session (seed taken from the journal)
    assert recs2[0]["order"] == recs[0]["order"]


def test_gate_abort_ends_session_and_restores(machine, prof, tmp_path):
    ticking(machine)
    machine.units["indexer.service"]["load"] = "loaded"  # owner's permanent mask lost
    sdir = make_session(prof, tmp_path)
    assert drive(machine, prof, sdir) == 1
    assert Quiet(machine, prof).state() is None
    assert any(r["kind"] == "aborted" for r in read_jsonl(os.path.join(sdir, "journal.jsonl")))


def test_stop_signal_restores(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)

    def interrupted(self):
        raise driver.Stopped("SIGHUP")
    monkeypatch.setattr(workloads.DrySleep, "measure", interrupted)
    assert drive(machine, prof, sdir) == 130
    assert Quiet(machine, prof).state() is None


def test_contamination_rule():
    import tempfile

    from fakes import make_profile
    prof = make_profile(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    before = {"assistant.service": 1.0, "ollama.service": 5.0}
    assert driver.contamination(prof, before, {"assistant.service": 1.5,
                                               "ollama.service": 5.1}, [], [], [], [], []) == []
    r = driver.contamination(prof, before, {"assistant.service": 3.0, "ollama.service": 6.0},
                             ["x"], [{"unit": "t", "user": False, "last": 1}],
                             [{"unit": "t", "user": False, "last": 2}], ["m"], ["g(1)"])
    assert len(r) == 6
    assert driver.contamination(prof, before, {"assistant.service": None,
                                               "ollama.service": 5.0}, [], [], [], [], [])


def test_deadman_restores_when_driver_gone(machine, prof, tmp_path):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokd", "s"))
    sdir = str(tmp_path / "sess")
    os.makedirs(sdir)
    write_json_atomic(os.path.join(sdir, "heartbeat.json"), {"deadline": 1e12})
    assert driver.deadman(machine, prof, sdir, "tokd", "bench-s.service") == 0
    assert q.state() is not None, "driver alive and within deadline: nothing happens"
    machine.units["bench-s.service"]["active"] = False  # SIGKILL
    driver.deadman(machine, prof, sdir, "tokd", "bench-s.service")
    assert q.state() is None
    assert ["systemctl", "--user", "stop", "bench-sess-deadman.timer"] in machine.calls


def test_deadman_stops_driver_past_deadline(machine, prof, tmp_path):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokd", "s"))
    sdir = str(tmp_path / "sess")
    os.makedirs(sdir)
    write_json_atomic(os.path.join(sdir, "heartbeat.json"), {"deadline": 1.0})
    driver.deadman(machine, prof, sdir, "tokd", "bench-s.service")
    assert ["systemctl", "--user", "stop", "bench-s.service"] in machine.calls
    assert q.state() is None


def test_recover_at_boot(machine, prof):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokr", "s"))
    assert driver.recover(machine, prof) == 0
    assert q.state() is not None, "owner alive: recover leaves it"
    machine.write("/proc/sys/kernel/random/boot_id", "new-boot\n")
    assert driver.recover(machine, prof) == 0
    assert q.state() is None


def test_llama_flags_must_be_frozen(machine, prof):
    cfg = {"id": "m", "workload": "llama-server",
           "params": {"model": "/x.gguf", "binary": "/b", "flags": ["--fit", "on"]}}
    with pytest.raises(workloads.WorkloadError, match="--fit off"):
        workloads.make(machine, prof, cfg, {}).prepare()
    cfg["params"]["flags"] = ["--fit", "off", "-ngl", "99", "--n-cpu-moe", "20", "-c", "4096"]
    assert workloads.make(machine, prof, cfg, {}).prepare() == {
        "flags": ["--fit", "off", "-ngl", "99", "--n-cpu-moe", "20", "-c", "4096"],
        "n_ctx": 4096}


def test_launch_refused_whilst_held_leaves_nothing(machine, prof, tmp_path):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokl", "s"))
    plan = tmp_path / "p.toml"
    plan.write_text(PLAN)
    with pytest.raises(SystemExit, match="already on"):
        driver.launch(machine, prof, None, str(plan))
    assert not os.path.exists(prof["paths"]["results_dir"]) or \
        os.listdir(prof["paths"]["results_dir"]) == []
    assert not any(c[0] == "systemd-run" for c in machine.calls)


def test_launch_builds_unit_with_stop_post_restore(machine, prof, tmp_path):
    plan = tmp_path / "p.toml"
    plan.write_text(PLAN)
    info = driver.launch(machine, prof, None, str(plan))
    run = next(c for c in machine.calls if c[0] == "systemd-run")
    assert f"--unit={info['unit']}" in run and "--collect" in run
    post = next(run[i + 1] for i, x in enumerate(run) if x == "-p"
                and run[i + 1].startswith("ExecStopPost="))
    assert "quiet off --token" in post and "stop-post" in post
    assert os.stat(info["dir"]).st_mode & 0o777 == 0o700


def test_driver_waits_for_transient_refusal(machine, prof, tmp_path):
    ticking(machine)
    machine.add_container("c" * 64, "adhoc-build", None, "x")
    hook = machine.on_sleep
    state = {"n": 0}

    def gone_later(t):
        hook(t)
        state["n"] += 1
        if state["n"] == 3:
            machine.containers.pop("c" * 64, None)
    machine.on_sleep = gone_later
    sdir = make_session(prof, tmp_path)
    assert drive(machine, prof, sdir) == 0
    assert "c" * 64 not in machine.containers  # never stopped by us, it ended on its own


def test_test_session_without_thermal(machine, prof, tmp_path):
    ticking(machine)
    sdir = make_session(prof, tmp_path, PLAN.replace('purpose = "test"',
                                                     'purpose = "test"\nthermal = false'))
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    assert any(r["kind"] == "baseline" and r.get("skipped") for r in recs)
    assert [r["status"] for r in recs if r["kind"] == "end"] == ["clean"] * 4


def test_own_deadman_firing_is_not_contamination(prof):
    t0 = [{"unit": "bench-x-deadman.timer", "user": True, "last": 1}]
    t1 = [{"unit": "bench-x-deadman.timer", "user": True, "last": 2}]
    assert driver.contamination(prof, {}, {}, [], t0, t1, [], []) == []


def test_live_service_restart_is_contamination(prof):
    r = driver.contamination(prof, {"assistant.service": 17.0}, {"assistant.service": 0.2},
                             [], [], [], [], [])
    assert r == ["live service assistant.service restarted during the run"]
