import json
import os

import pytest
from benchmark_ready import contamination, driver, lease, supervise, swap, workloads
from benchmark_ready.journal import Journal
from benchmark_ready.quiet import Quiet
from benchmark_ready.store import read_jsonl, write_json_atomic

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
        machine.set_cpu(total=1000 + n * 10000, idle=990 + n * 9995)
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


def _during_measure(monkeypatch, fn):
    """Run `fn(machine)` inside every dry-cpu measurement."""
    real = workloads.DryCpu.measure

    def measure(self):
        fn(self.host)
        return real(self)
    monkeypatch.setattr(workloads.DryCpu, "measure", measure)


def _cpu_ends(sdir):
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ends = [r for r in recs if r["kind"] == "end"]
    return [e for e in ends if e["status"] != "clean"], recs


def test_foreign_cpu_during_measurement_contaminates(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    machine.add_proc(7000, "compiler", 0, "/user.slice/user-1000.slice/session-2.scope")
    state = {"ticks": 0}

    def burn(m):  # a foreign process uses a whole core across the window
        state["ticks"] += 100000
        m.add_proc(7000, "compiler", state["ticks"], "/user.slice/user-1000.slice/session-2.scope")
    _during_measure(monkeypatch, burn)
    assert drive(machine, prof, sdir) == 0
    bad, recs = _cpu_ends(sdir)
    assert bad and all(e["status"] == "contaminated" for e in bad)
    assert any("compiler(7000)" in x for e in bad for x in e["reasons"])
    assert any(r["kind"] == "requeue" for r in recs)


def test_new_foreign_process_during_measurement_contaminates(machine, prof, tmp_path,
                                                             monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    pids = iter(range(7100, 7200))

    def spawn(m):  # started and ran within the window: no "before" reading
        m.add_proc(next(pids), "indexer", 100000, "/user.slice/x.scope")
    _during_measure(monkeypatch, spawn)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad and any("indexer" in x for e in bad for x in e["reasons"])


def test_own_and_live_cpu_during_measurement_is_clean(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    own = "/user.slice/user-1000.slice/user@1000.service/app.slice/" \
          "bench-20260101T000000Z-dry.service"
    state = {"ticks": 0}

    def burn(m):
        state["ticks"] += 100000
        m.add_proc(7200, "python3", state["ticks"], own)
    _during_measure(monkeypatch, burn)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad == []


def test_session_with_similar_name_is_not_own(machine, prof, tmp_path, monkeypatch):
    """Own processes are matched by exact unit name, not by a substring."""
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    other = "/user.slice/user-1000.slice/user@1000.service/app.slice/" \
            "bench-20260101T000000Z-dry2.service"
    state = {"ticks": 0}

    def burn(m):
        state["ticks"] += 100000
        m.add_proc(7300, "python3", state["ticks"], other)
    _during_measure(monkeypatch, burn)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad and any("python3(7300)" in x for e in bad for x in e["reasons"])


def test_swap_during_measurement_contaminates(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    state = {"n": 30}

    def swap(m):
        state["n"] += 50
        m.write("/proc/vmstat", f"pswpin 10\npswpout {state['n']}\n")
    _during_measure(monkeypatch, swap)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad and any("swap" in x for e in bad for x in e["reasons"])


def test_disk_io_during_measurement_contaminates(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    state = {"s": 0}

    def io(m):
        state["s"] += 1_000_000  # ~490 MiB written
        m.set_disk(0, state["s"])
    _during_measure(monkeypatch, io)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad and any("disk" in x for e in bad for x in e["reasons"])


SESSION_SCOPE = "/user.slice/user-1000.slice/session-2.scope"
OWN_UNIT = "/user.slice/user-1000.slice/user@1000.service/app.slice/" \
    "bench-20260101T000000Z-dry.service"


def test_exited_foreign_process_counted_from_cgroups(machine, prof, tmp_path, monkeypatch):
    """A process that ran and exited inside the window leaves its time in its cgroup."""
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    _during_measure(monkeypatch, lambda m: m.add_cgroup_cpu(SESSION_SCOPE, 30.0))
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad and any("foreign CPU" in x and "CPU-s/s" in x for e in bad
                       for x in e["reasons"])


def test_own_and_live_cgroup_cpu_subtracted(machine, prof, tmp_path, monkeypatch):
    """The session's own units (an exited child's time included) and live services within
    their limit leave the foreign total at zero."""
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    machine.add_proc(7600, "server", 0, OWN_UNIT)
    machine.set_cgroup_cpu(OWN_UNIT, 1.0)

    def work(m):
        m.add_cgroup_cpu(OWN_UNIT, 500.0)  # incl. children that exited
        m.add_cgroup_cpu("/user.slice/app.slice/assistant.service", 0.5)
    _during_measure(monkeypatch, work)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad == []


def test_proc_stat_accounting_error_not_judged(machine, prof, tmp_path, monkeypatch):
    """/proc/stat busy versus per-process ticks disagree on NO_HZ_FULL kernels; neither is
    used for the totals any more."""
    ticking(machine)
    sdir = make_session(prof, tmp_path)

    def skew(m):
        v = m.read("/proc/stat").split()
        user, idle = int(v[1]), int(v[4])
        m.set_cpu(total=user + idle + 100000, idle=idle)
    _during_measure(monkeypatch, skew)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad == []


def test_reaped_children_judged_by_cgroup_not_cutime(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    machine.add_proc(7400, "bash", 0, SESSION_SCOPE)
    state = {"c": 0}

    def cutime_only(m):  # cutime alone is not judged
        state["c"] += 100000
        m.add_proc(7400, "bash", 0, SESSION_SCOPE, child_ticks=state["c"])
    _during_measure(monkeypatch, cutime_only)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad == []


def test_foreign_cpu_unreadable_fails_closed(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    _during_measure(monkeypatch, lambda m: m.remove("/sys/fs/cgroup/user.slice/cpu.stat"))
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad and any("foreign CPU unreadable" in x for e in bad for x in e["reasons"])


def test_own_page_in_recorded_and_not_judged(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    own = "/user.slice/user-1000.slice/user@1000.service/app.slice/" \
          "bench-20260101T000000Z-dry.service"
    machine.add_proc(7500, "server", 0, own)
    machine.write("/proc/7500/io", "read_bytes: 0\nwrite_bytes: 0\n")
    state = {"s": 0}

    def page_in(m):
        state["s"] += 2_000_000  # ~1 GiB read by our own server
        m.set_disk(state["s"], 0)
        m.write("/proc/7500/io", f"read_bytes: {state['s'] * 512}\nwrite_bytes: 0\n")
    _during_measure(monkeypatch, page_in)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad == []
    it = os.path.join(sdir, "iterations")
    wins = [json.load(open(os.path.join(it, d, "result.json")))["window"]
            for d in os.listdir(it)]
    assert any(w["own_read_bytes"] >= 10 ** 9 for w in wins)


def test_samples_record_system_idle(machine, prof, tmp_path):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    assert drive(machine, prof, sdir) == 0
    it = os.path.join(sdir, "iterations")
    lines = [json.loads(x) for d in os.listdir(it)
             for x in open(os.path.join(it, d, "samples.jsonl"))]
    assert lines and all("cpu_idle_pct" in x for x in lines)
    assert all(isinstance(x["mono"], float) for x in lines), "monotonic time for energy"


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


QUIET_WINDOW = {"seconds": 10.0, "foreign_cpu_s": 0.0, "activity": {"foreign": []},
                "swap_pages": 0, "disk_bytes": 0, "own_disk_bytes": 0, "throttle": []}


def test_window_unreadable_is_contamination(prof):
    r = contamination.judge(prof, {}, {}, [], [], [], [], [], None)
    assert set(r) == {"foreign CPU unreadable", "swap activity unreadable",
                      "disk I/O unreadable"}


def test_window_rules(prof):
    w = {"seconds": 10.0, "foreign_cpu_s": 2.5,
         "activity": {"foreign": [{"comm": "a", "pid": 1, "cpu_s": 0.4, "pct": 4.0},
                                  {"comm": "b", "pid": 2, "cpu_s": 0.1, "pct": 9.0}]},
         "swap_pages": 3, "disk_bytes": 70 * 2 ** 20,
         "own_disk_bytes": 5 * 2 ** 20, "throttle": ["hw-thermal-slowdown"]}
    r = contamination.judge(prof, {}, {}, [], [], [], [], [], w)
    assert any("b(2)" in x and "9.0%" in x for x in r)
    assert not any(x.startswith("foreign process a(1)") for x in r)
    assert any("0.25 CPU-s/s" in x and "a(1)" in x for x in r), r
    assert not any("unattributed" in x for x in r)
    assert any("swap: 3" in x for x in r)
    assert any("disk I/O: 65 MiB" in x for x in r), "own I/O is subtracted"
    assert "GPU throttled (hw-thermal-slowdown) during the run" in r


def test_foreign_cpu_is_a_rate_not_a_total(prof):
    """A long window with a trickle of foreign CPU stays clean."""
    w = dict(QUIET_WINDOW, seconds=3600.0, foreign_cpu_s=30.0)
    assert contamination.judge(prof, {}, {}, [], [], [], [], [], w) == []
    w["seconds"] = 60.0
    r = contamination.judge(prof, {}, {}, [], [], [], [], [], w)
    assert any("foreign CPU" in x for x in r)


def test_own_cgroups_from_processes():
    from benchmark_ready import cgroups
    procs = {1: {"cgroup": "/u/app.slice/bench-s1.service"},
             2: {"cgroup": "/u/app.slice/bench-s1-srv-2.service/sub"},
             3: {"cgroup": "/u/app.slice/bench-s10.service"},
             4: {"cgroup": "/u/session-2.scope"}}
    assert cgroups.own_cgroups("bench-s1", procs) == {"/u/app.slice/bench-s1.service",
                                                   "/u/app.slice/bench-s1-srv-2.service"}


def test_own_model_page_in_is_not_foreign_io(prof):
    w = dict(QUIET_WINDOW, disk_bytes=2 * 2 ** 30, own_disk_bytes=2 * 2 ** 30 - 2 ** 20)
    assert contamination.judge(prof, {}, {}, [], [], [], [], [], w) == []


def test_cpu_activity_splits_own_live_kernel_foreign():
    from benchmark_ready import cgroups
    own = "/a/bench-s1.service"
    p0 = {10: {"comm": "x", "ticks": 0, "cgroup": own, "ppid": 1},
          11: {"comm": "kworker", "ticks": 0, "cgroup": "/", "ppid": 2},
          12: {"comm": "svc", "ticks": 0, "cgroup": "/live/a.service", "ppid": 1},
          13: {"comm": "f", "ticks": 0, "cgroup": "/u/s.scope", "ppid": 1}}
    p1 = {k: dict(v, ticks=100) for k, v in p0.items()}
    p1[14] = {"comm": "new", "ticks": 50, "cgroup": "/u/t.scope", "ppid": 1}
    a = cgroups.cpu_activity(p0, p1, 100, 10.0, "bench-s1", {"/live/a.service"}, count_new=True)
    assert (a["own_ticks"], a["live_ticks"], a["kernel_ticks"]) == (100, 100, 100)
    assert a["foreign_cpu_s"] == 1.5
    assert [x["comm"] for x in a["foreign"]] == ["f", "new"]
    b = cgroups.cpu_activity(p0, p1, 100, 10.0, "bench-s1", {"/live/a.service"}, count_new=False)
    assert b["foreign_cpu_s"] == 1.0


def test_clock_event_bits():
    from benchmark_ready import probe
    assert probe.clock_event_bits("0x0000000000000084") == 0x84
    assert probe.clock_event_bits("[N/A]") is None and probe.clock_event_bits(None) is None


@pytest.mark.parametrize("raw,judged", [
    ("0x0000000000000001", []),                               # idle
    ("0x0000000000000004", []),                               # sw power cap: recorded only
    ("0x0000000000000104", []),                               # + display clock: never judged
    ("0x0000000000000012", []),                               # app clocks + sync boost
    ("0x0000000000000024", ["sw-thermal-slowdown"]),
    ("0x0000000000000048", ["hw-slowdown", "hw-thermal-slowdown"]),
    ("0x0000000000000088", ["hw-slowdown", "hw-power-brake-slowdown"]),
    ("0x00000000000001FF", ["hw-slowdown", "sw-thermal-slowdown", "hw-thermal-slowdown",
                            "hw-power-brake-slowdown"]),
])
def test_throttle_judged_with_nvml_bits(raw, judged):
    from benchmark_ready import probe
    assert probe.throttle_judged(probe.clock_event_bits(raw)) == judged
    assert probe.has_sw_power_cap(probe.clock_event_bits(raw)) == bool(int(raw, 16) & 0x4)


def test_throttle_judged_leaves_out_recorded_reasons():
    from benchmark_ready import probe
    bits = probe.clock_event_bits("0x0000000000000064")  # SW power cap, SW + HW thermal
    assert probe.throttle_judged(bits, ["sw-thermal-slowdown"]) == ["hw-thermal-slowdown"]
    assert probe.throttle_judged(bits) == ["sw-thermal-slowdown", "hw-thermal-slowdown"]


def test_contamination_rule():
    import tempfile

    from fakes import make_profile
    prof = make_profile(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    before = {"assistant.service": 1.0, "ollama.service": 5.0}
    assert contamination.judge(prof, before, {"assistant.service": 1.5,
                                               "ollama.service": 5.1}, [], [], [], [], [],
                                QUIET_WINDOW) == []
    r = contamination.judge(prof, before, {"assistant.service": 3.0, "ollama.service": 6.0},
                             ["x"], [{"unit": "t", "user": False, "last": 1}],
                             [{"unit": "t", "user": False, "last": 2}], ["m"], ["g(1)"],
                             QUIET_WINDOW)
    assert len(r) == 6
    assert contamination.judge(prof, before, {"assistant.service": None,
                                               "ollama.service": 5.0}, [], [], [], [], [])


def test_deadman_restores_when_driver_gone(machine, prof, tmp_path):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokd", "s"))
    sdir = str(tmp_path / "sess")
    os.makedirs(sdir)
    write_json_atomic(os.path.join(sdir, "heartbeat.json"), {"deadline": 1e12})
    assert supervise.deadman(machine, prof, sdir, "tokd", "bench-s.service") == 0
    assert q.state() is not None, "driver alive and within deadline: nothing happens"
    machine.units["bench-s.service"]["active"] = False  # SIGKILL
    supervise.deadman(machine, prof, sdir, "tokd", "bench-s.service")
    assert q.state() is None
    assert ["systemctl", "--user", "stop", "bench-sess-deadman.timer"] in machine.calls


def test_deadman_stops_driver_past_deadline(machine, prof, tmp_path):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokd", "s"))
    sdir = str(tmp_path / "sess")
    os.makedirs(sdir)
    write_json_atomic(os.path.join(sdir, "heartbeat.json"), {"deadline": 1.0})
    supervise.deadman(machine, prof, sdir, "tokd", "bench-s.service")
    assert ["systemctl", "--user", "stop", "bench-s.service"] in machine.calls
    assert q.state() is None


def test_recover_at_boot(machine, prof):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokr", "s"))
    assert supervise.recover(machine, prof) == 0
    assert q.state() is not None, "owner alive: recover leaves it"
    machine.write("/proc/sys/kernel/random/boot_id", "new-boot\n")
    assert supervise.recover(machine, prof) == 0
    assert q.state() is None


def test_recover_waits_long_for_docker_and_a_login(machine, prof):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokr", "s"))
    machine.write("/proc/sys/kernel/random/boot_id", "new-boot\n")
    machine.session = None
    machine.docker_down = 100  # five minutes at 3 s polls: past the old one-minute wait
    start = machine.t

    def login_later(t):
        if t - start > 1200:
            machine.session = "9"
    machine.on_sleep = login_later
    assert supervise.recover(machine, prof) == 0
    assert q.state() is None
    assert machine.containers["d" * 64]["running"]
    assert q.display_pending() is None
    assert machine.volume == {"volume": 0.4, "muted": False}


def test_recover_gives_up_on_display_but_keeps_it_pending(machine, prof):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokr", "s"))
    machine.write("/proc/sys/kernel/random/boot_id", "new-boot\n")
    machine.session = None
    assert supervise.recover(machine, prof) == 0
    assert q.state() is None and q.display_pending() is not None


def test_llama_flags_must_be_frozen(machine, prof):
    cfg = {"id": "m", "workload": "llama-server",
           "params": {"model": "/x.gguf", "binary": "/b", "flags": ["--fit", "on"]}}
    with pytest.raises(workloads.WorkloadError, match="--fit off"):
        workloads.make(machine, prof, cfg, {}).prepare()
    cfg["params"]["flags"] = ["--fit", "off", "-ngl", "99", "--n-cpu-moe", "20", "-c", "4096",
                              "-np", "1"]
    assert workloads.make(machine, prof, cfg, {}).prepare() == {
        "flags": ["--fit", "off", "-ngl", "99", "--n-cpu-moe", "20", "-c", "4096", "-np", "1"],
        "n_ctx": 4096, "n_parallel": 1, "env": {}}


def test_launch_refused_whilst_held_leaves_nothing(machine, prof, tmp_path):
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokl", "s"))
    plan = tmp_path / "p.toml"
    plan.write_text(PLAN)
    with pytest.raises(SystemExit, match="already on"):
        supervise.launch(machine, prof, None, str(plan))
    assert not os.path.exists(prof["paths"]["results_dir"]) or \
        os.listdir(prof["paths"]["results_dir"]) == []
    assert not any(c[0] == "systemd-run" for c in machine.calls)


def test_launch_builds_unit_with_stop_post_restore(machine, prof, tmp_path):
    plan = tmp_path / "p.toml"
    plan.write_text(PLAN)
    info = supervise.launch(machine, prof, None, str(plan))
    run = next(c for c in machine.calls if c[0] == "systemd-run")
    assert f"--unit={info['unit']}" in run and "--collect" in run
    post = next(run[i + 1] for i, x in enumerate(run) if x == "-p"
                and run[i + 1].startswith("ExecStopPost="))
    assert "quiet off --token" in post and "stop-post" in post
    assert os.stat(info["dir"]).st_mode & 0o777 == 0o700


def test_stop_timeout_covers_the_restore(machine, tmp_path):
    """ExecStopPost waits for container health: the stop timeout must allow for it."""
    from fakes import make_profile
    prof = make_profile(str(tmp_path), containers={"health_wait_s": 300})
    plan = tmp_path / "p.toml"
    plan.write_text(PLAN)
    supervise.launch(machine, prof, None, str(plan))
    run = next(c for c in machine.calls if c[0] == "systemd-run")
    t = next(int(x.split("=")[1]) for x in run if x.startswith("TimeoutStopSec="))
    assert t >= 300 + 300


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
    assert contamination.judge(prof, {}, {}, [], t0, t1, [], [], QUIET_WINDOW) == []


def test_live_service_restart_is_contamination(prof):
    r = contamination.judge(prof, {"assistant.service": 17.0}, {"assistant.service": 0.2},
                             [], [], [], [], [], QUIET_WINDOW)
    assert r == ["live service assistant.service restarted during the run"]


THERMAL_PLAN = """
[session]
name = "thermal"
purpose = "measure"
rounds = 3
seed = 5
warmup = 0
gate_duration_s = 60
iteration_budget_s = 120

[[config]]
id = "a"
workload = "dry-sleep"
params = { seconds = 1 }

[[config]]
id = "b"
workload = "dry-sleep"
params = { seconds = 1 }
"""


def _baselines(sdir):
    return [r for r in read_jsonl(os.path.join(sdir, "journal.jsonl"))
            if r["kind"] == "baseline"]


def test_rebaseline_mid_session_when_baseline_ages(machine, tmp_path):
    from fakes import make_profile
    prof = make_profile(str(tmp_path), thermal={"baseline_max_age_s": 300})
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    assert drive(machine, prof, sdir) == 0
    b = _baselines(sdir)
    assert len(b) >= 2, "an aged baseline is replaced during the session"
    assert any(r.get("why", "").startswith("baseline is") for r in b[1:])


def test_no_rebaseline_whilst_fresh(machine, prof, tmp_path):
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    assert drive(machine, prof, sdir) == 0
    assert len(_baselines(sdir)) == 1


def test_rebaseline_between_rounds_when_asked(machine, tmp_path):
    from fakes import make_profile
    prof = make_profile(str(tmp_path), thermal={"rebaseline_each_round": True})
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    assert drive(machine, prof, sdir) == 0
    b = _baselines(sdir)
    assert len(b) == 3 and [r.get("why") for r in b[1:]] == ["new round"] * 2


def test_rebaseline_cools_down_against_old_baseline_first(machine, tmp_path, monkeypatch):
    from benchmark_ready import thermal
    from fakes import make_profile
    prof = make_profile(str(tmp_path), thermal={"rebaseline_each_round": True})
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    calls = []
    real_cool, real_base = thermal.cooldown, thermal.baseline

    def cool(host, prof_, base, last_end, log=None):
        calls.append(("cool", last_end is not None and
                      host.now() - last_end >= prof_["thermal"]["min_gap_s"] or None))
        r = real_cool(host, prof_, base, last_end, log=log or (lambda m: None))
        calls[-1] = ("cool", host.now() - (last_end or 0) >= prof_["thermal"]["min_gap_s"])
        return r

    def base(*a, **k):
        calls.append(("baseline", None))
        return real_base(*a, **k)
    real_slot = driver.Driver._slot

    def slot(self, sl):
        r = real_slot(self, sl)
        calls.append(("slot", None))
        return r
    monkeypatch.setattr(thermal, "cooldown", cool)
    monkeypatch.setattr(thermal, "baseline", base)
    monkeypatch.setattr(driver.Driver, "_slot", slot)
    assert drive(machine, prof, sdir) == 0
    kinds = [c[0] for c in calls]
    assert kinds.count("baseline") == 3
    # every baseline after the first is preceded by a cool-down that kept the minimum gap
    for i, k in enumerate(kinds):
        if k == "baseline" and i > 0:
            assert kinds[i - 1] == "cool" and calls[i - 1][1] is True


WARM_THERMAL = {"rebaseline_each_round": True, "warmer_retry_s": 600, "warmer_max_s": 1800}


def _warm_after(machine, monkeypatch, first_warm, back_after=None):
    """Baselines from call `first_warm` on are warmer than the margin; from call
    `back_after` on the machine is back to its first temperature."""
    from benchmark_ready import thermal
    real_base = thermal.baseline
    n = {"i": 0}

    def base(host, prof_, path, *a, **k):
        n["i"] += 1
        warm = n["i"] >= first_warm and (back_after is None or n["i"] < back_after)
        machine.cpu_temp = 50.0 + (prof_["thermal"]["margin_c"] + 2 if warm else 0)
        machine.sync_sensors()
        return real_base(host, prof_, path, *a, **k)
    monkeypatch.setattr(thermal, "baseline", base)
    return n


def test_warmer_rebaseline_retried_then_session_ends(machine, tmp_path, monkeypatch):
    from benchmark_ready import thermal
    from fakes import make_profile
    prof = make_profile(str(tmp_path), thermal=WARM_THERMAL)
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    _warm_after(machine, monkeypatch, 2)
    monkeypatch.setattr(thermal, "cooldown", lambda *a, **k: {"result": "cool", "reason": None})
    t0 = machine.t
    assert drive(machine, prof, sdir) == 1
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    rej = [r for r in recs if r["kind"] == "baseline-rejected"]
    assert len(rej) >= 2, "retried after warmer_retry_s until warmer_max_s"
    ab = next(r for r in recs if r["kind"] == "aborted")
    assert "warmer" in ab["error"] and "first baseline" in ab["error"]
    assert machine.t - t0 >= 1800
    saved = json.load(open(thermal.baseline_path(prof)))
    assert saved["valid"] is False, "a rejected baseline is never left marked valid"
    assert Quiet(machine, prof).state() is None


def test_warmer_rebaseline_accepted_once_back_within_margin(machine, tmp_path, monkeypatch):
    from benchmark_ready import thermal
    from fakes import make_profile
    prof = make_profile(str(tmp_path), thermal=WARM_THERMAL)
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    _warm_after(machine, monkeypatch, 2, back_after=3)
    monkeypatch.setattr(thermal, "cooldown", lambda *a, **k: {"result": "cool", "reason": None})
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    assert sum(r["kind"] == "baseline-rejected" for r in recs) == 1
    assert any(r["kind"] == "session-end" for r in recs)


def test_cooldown_timeout_rebaseline_is_guarded(machine, tmp_path, monkeypatch):
    """The re-baseline after a cool-down timeout goes through the same checks."""
    from benchmark_ready import thermal
    from fakes import make_profile
    prof = make_profile(str(tmp_path), thermal={"warmer_retry_s": 600, "warmer_max_s": 1200})
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    _warm_after(machine, monkeypatch, 2)
    monkeypatch.setattr(thermal, "cooldown",
                        lambda *a, **k: {"result": "timeout", "reason": "still warm"})
    assert drive(machine, prof, sdir) == 1
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    assert any(r["kind"] == "baseline-rejected" for r in recs)
    assert sum(r["kind"] == "baseline" and r.get("cpu") is not None for r in recs) == 1


def test_resume_compares_against_the_sessions_first_baseline(machine, tmp_path):
    from benchmark_ready import thermal
    from fakes import make_profile
    prof = make_profile(str(tmp_path), thermal={"warmer_retry_s": 600, "warmer_max_s": 1200})
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    for first_cpu, want in ((40.0, 1), (49.0, 0)):
        os.unlink(thermal.baseline_path(prof))  # resume must measure a new one
        sdir2 = os.path.join(prof["paths"]["results_dir"], f"20260101T000000Z-r{want}")
        os.makedirs(sdir2)
        with open(os.path.join(sdir2, "plan.toml"), "w") as f:
            f.write(THERMAL_PLAN)
        j = Journal(os.path.join(sdir2, "journal.jsonl"))
        j.append("session", **{k: v for k, v in recs[0].items() if k not in ("kind", "at")})
        j.append("baseline", cpu=first_cpu, gpu=45.0, fan=2100.0, at="x",
                 session=os.path.basename(sdir2))
        j.append("start", slot=1, dir="slot001-0001")
        unit = f"bench-20260101T000000Z-r{want}.service"
        machine.unit(unit, active=True)
        d = driver.Driver(machine, prof, None, sdir2, f"tok{want}", unit)
        assert d.run() == want
        if want:
            recs2 = read_jsonl(os.path.join(sdir2, "journal.jsonl"))
            ab = next(r for r in recs2 if r["kind"] == "aborted")
            assert "warmer" in ab["error"]


SWAP_PLAN = PLAN.replace('retry_cap = 1', 'retry_cap = 1\nswap_reset = true')


def test_plan_swap_reset_runs_before_the_baseline_and_is_in_the_manifest(machine, tmp_path):
    from fakes import make_profile
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)})
    machine.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 1000 kB\n"
                  "SwapFree: 400 kB\n")
    ticking(machine)
    sdir = make_session(prof, tmp_path, SWAP_PLAN)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    kinds = [r["kind"] for r in recs]
    assert kinds.index("manifest") < kinds.index("baseline")
    man = next(r for r in recs if r["kind"] == "manifest")
    assert man["swap_reset"]["ok"] is True
    assert man["swap_reset"]["before_swap_used_mib"] > 0
    assert man["swap_reset"]["after_swap_used_mib"] == 0
    assert ["swap-reset"] in machine.helper_calls


@pytest.mark.parametrize("helper_installed", [False, True])
def test_plan_swap_reset_fails_closed(machine, tmp_path, helper_installed):
    from benchmark_ready.hostio import Result
    from fakes import make_profile
    over = {}
    if helper_installed:
        helper = tmp_path / "helper"
        helper.write_text("#!/bin/sh\n")
        over = {"root": {"helper": str(helper)}}
        machine.sudo_result = Result(1, "", "sudo: a password is required")
    prof = make_profile(str(tmp_path), **over)
    ticking(machine)
    sdir = make_session(prof, tmp_path, SWAP_PLAN)
    assert drive(machine, prof, sdir) == 1
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ab = next(r for r in recs if r["kind"] == "aborted")
    assert "swap reset" in ab["error"]
    assert not any(r["kind"] == "start" for r in recs), "nothing measured"
    assert Quiet(machine, prof).state() is None


def test_plan_swap_reset_must_be_boolean():
    from benchmark_ready import plan
    with pytest.raises(plan.PlanError, match="swap_reset"):
        plan.validate({"session": {"purpose": "test", "swap_reset": "yes"},
                       "config": [{"id": "a", "workload": "dry-sleep"}]})


def test_manifest_records_each_configurations_environment(machine, prof, tmp_path):
    ticking(machine)
    plan = PLAN.replace('params = { seconds = 2 }',
                        'params = { seconds = 2, env = { LD_LIBRARY_PATH = "/opt/b/lib" } }')
    sdir = make_session(prof, tmp_path, plan)
    assert drive(machine, prof, sdir) == 0
    man = next(r for r in read_jsonl(os.path.join(sdir, "journal.jsonl"))
               if r["kind"] == "manifest")
    assert man["workload_env"] == {"sleep": {"LD_LIBRARY_PATH": "/opt/b/lib"}}


def test_session_measures_its_own_baseline_not_a_stored_one(machine, prof, tmp_path,
                                                             monkeypatch):
    """A valid baseline left by an earlier session (or `bench baseline`) is never adopted."""
    from benchmark_ready import thermal
    ticking(machine)
    os.makedirs(prof["paths"]["state_dir"], exist_ok=True)
    rec = thermal.baseline(machine, prof, thermal.baseline_path(prof), session="earlier")
    assert rec["valid"] and rec["session"] == "earlier"
    calls = []
    real = thermal.baseline

    def base(*a, **k):
        calls.append(k.get("session"))
        return real(*a, **k)
    monkeypatch.setattr(thermal, "baseline", base)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    assert drive(machine, prof, sdir) == 0
    own = os.path.basename(sdir)
    assert calls == [own]
    b = _baselines(sdir)
    assert len(b) == 1 and b[0]["session"] == own and b[0]["at"]
    assert "another session" in b[0]["why"]
    # each iteration names the baseline its cool-down was judged against
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    end = next(r for r in recs if r["kind"] == "end" and r["status"] == "clean")
    res = json.load(open(os.path.join(sdir, "iterations", end["dir"], "result.json")))
    assert res["baseline"]["session"] == own and res["baseline"]["at"] == b[0]["at"]


def test_warmer_check_ignores_baselines_of_other_sessions(machine, tmp_path):
    """Only the session's own first baseline is the reference for "warmer than first"."""
    from fakes import make_profile
    prof = make_profile(str(tmp_path), thermal={"warmer_retry_s": 600, "warmer_max_s": 1200})
    ticking(machine)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    j = Journal(os.path.join(sdir, "journal.jsonl"))
    j.append("baseline", cpu=40.0, gpu=45.0, fan=2100.0, at="x", session="someone-else")
    assert drive(machine, prof, sdir) == 0, "a cooler foreign baseline is not the reference"


def _helper_profile(tmp_path):
    from fakes import make_profile
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    return make_profile(str(tmp_path), root={"helper": str(helper)})


def test_plan_swappiness_applied_for_the_session_and_restored(machine, tmp_path,
                                                             monkeypatch):
    prof = _helper_profile(tmp_path)
    machine.write("/proc/sys/vm/swappiness", "60\n")
    ticking(machine)
    seen = []
    real = workloads.DrySleep.measure

    def measure(self):
        seen.append(machine.read("/proc/sys/vm/swappiness").strip())
        return real(self)
    monkeypatch.setattr(workloads.DrySleep, "measure", measure)
    sdir = make_session(prof, tmp_path, PLAN.replace('retry_cap = 1',
                                                     'retry_cap = 1\nswappiness = 10'))
    assert drive(machine, prof, sdir) == 0
    assert seen and set(seen) == {"10"}
    assert machine.read("/proc/sys/vm/swappiness").strip() == "60"


ROUND_SWAP_PLAN = PLAN.replace('retry_cap = 1', 'retry_cap = 1\nswap_reset_round_mib = 100')


def _swap_grows(machine, monkeypatch, mib):
    """Each dry-sleep measurement leaves `mib` MiB more in swap."""
    real = workloads.DrySleep.measure

    def measure(self):
        info = machine.read("/proc/meminfo")
        total = 4 * 2 ** 20
        used = 0
        for line in info.splitlines():
            if line.startswith("SwapTotal:"):
                total = int(line.split()[1])
            if line.startswith("SwapFree:"):
                used = total - int(line.split()[1])
        used += mib * 1024
        machine.write("/proc/meminfo", f"MemAvailable: 20000000 kB\nSwapTotal: {total} kB\n"
                      f"SwapFree: {total - used} kB\n")
        return real(self)
    monkeypatch.setattr(workloads.DrySleep, "measure", measure)


def test_swap_reset_between_rounds_above_the_threshold(machine, tmp_path, monkeypatch):
    prof = _helper_profile(tmp_path)
    machine.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 4194304 kB\n"
                  "SwapFree: 4194304 kB\n")
    ticking(machine)
    _swap_grows(machine, monkeypatch, 300)
    sdir = make_session(prof, tmp_path, ROUND_SWAP_PLAN)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    resets = [r for r in recs if r["kind"] == "swap-reset"]
    assert len(resets) == 1 and resets[0]["round"] == 2
    assert resets[0]["before_swap_used_mib"] >= 300 and resets[0]["ok"] is True
    # between the rounds: after round 1's last slot, before round 2's first
    kinds = [(r["kind"], r.get("round")) for r in recs if r["kind"] in ("start", "swap-reset")]
    assert kinds.index(("swap-reset", 2)) == 2


def test_no_swap_reset_between_rounds_below_the_threshold(machine, tmp_path, monkeypatch):
    prof = _helper_profile(tmp_path)
    machine.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 4194304 kB\n"
                  "SwapFree: 4194304 kB\n")
    ticking(machine)
    _swap_grows(machine, monkeypatch, 10)
    sdir = make_session(prof, tmp_path, ROUND_SWAP_PLAN)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    assert not [r for r in recs if r["kind"] == "swap-reset"]
    assert ["swap-reset"] not in machine.helper_calls
    checks = [r for r in recs if r["kind"] == "swap-check"]
    assert len(checks) == 1 and checks[0]["swap_used_mib"] == 10  # one dry-sleep a round


def test_round_swap_reset_refused_with_ollama_loaded_ends_the_session(machine, tmp_path,
                                                                     monkeypatch):
    prof = _helper_profile(tmp_path)
    machine.write("/proc/meminfo", "MemAvailable: 20000000 kB\nSwapTotal: 4194304 kB\n"
                  "SwapFree: 4194304 kB\n")
    ticking(machine)
    _swap_grows(machine, monkeypatch, 300)
    grown = workloads.DrySleep.measure

    def measure(self):
        r = grown(self)
        machine.ollama = ["some-model"]  # loaded after the measurement, before round 2
        return r
    monkeypatch.setattr(workloads.DrySleep, "measure", measure)
    sdir = make_session(prof, tmp_path, ROUND_SWAP_PLAN)
    assert drive(machine, prof, sdir) == 1
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ab = next(r for r in recs if r["kind"] == "aborted")
    assert "Ollama" in ab["error"]
    assert ["swap-reset"] not in machine.helper_calls
    assert Quiet(machine, prof).state() is None


@pytest.mark.parametrize("key,value", [("swappiness", 101), ("swappiness", "10"),
                                       ("swappiness", True), ("swap_reset_round_mib", -1),
                                       ("swap_reset_round_mib", "100"),
                                       ("swap_reset_slot_mib", -1),
                                       ("swap_reset_slot_mib", "1"),
                                       ("swap_reset_slot_mib", True)])
def test_plan_swap_options_validated(key, value):
    from benchmark_ready import plan
    with pytest.raises(plan.PlanError, match=key):
        plan.validate({"session": {"purpose": "test", key: value},
                       "config": [{"id": "a", "workload": "dry-sleep"}]})


# Swap reset before slots -------------------------------------------------------------------
SLOT_SWAP_PLAN = PLAN.replace('retry_cap = 1', 'retry_cap = 1\nswap_reset_slot_mib = 1')
SWAP_TOTAL_KB = 4 * 2 ** 20


def _swap_used_kb(machine):
    info = dict(line.split(":", 1) for line in machine.read("/proc/meminfo").splitlines())
    return int(info["SwapTotal"].split()[0]) - int(info["SwapFree"].split()[0])


def _set_swap_used_kb(machine, used):
    machine.write("/proc/meminfo", f"MemAvailable: 20000000 kB\nSwapTotal: {SWAP_TOTAL_KB} kB\n"
                  f"SwapFree: {SWAP_TOTAL_KB - used} kB\n")


def _bump_vmstat(machine, pin=0, pout=0):
    vm = dict(x.split() for x in machine.read("/proc/vmstat").splitlines())
    machine.write("/proc/vmstat", f"pswpin {int(vm['pswpin']) + pin}\n"
                  f"pswpout {int(vm['pswpout']) + pout}\n")


def _load_then_trickle(machine, monkeypatch, load_mib=500, pages=12):
    """The run's first workload start (a large model load) pushes `load_mib` MiB of other
    processes' pages out to swap before the measured window. From then on, whilst anything
    is in swap, every measured window sees `pages` pages swap back in, as observed on the
    bench host (3, 4, 12, 64, 125 pages per run)."""
    _set_swap_used_kb(machine, 0)
    state = {"loaded": False}
    real_start = workloads.Workload.start

    def start(self, idir):
        if not state["loaded"]:
            state["loaded"] = True
            _set_swap_used_kb(machine, _swap_used_kb(machine) + load_mib * 1024)
        return real_start(self, idir)
    monkeypatch.setattr(workloads.Workload, "start", start)
    for cls in (workloads.DrySleep, workloads.DryCpu):
        def measure(self, _real=cls.measure):
            if _swap_used_kb(machine) > 0:
                _bump_vmstat(machine, pin=pages)
            return _real(self)
        monkeypatch.setattr(cls, "measure", measure)


def _every_launch_pushes_out(machine, monkeypatch, load_mib=500, pages=12):
    """Every workload start with swap empty (a large model load, for example after a reset
    pulled the pages back into RAM) pushes `load_mib` MiB out, outside the window. The pages
    are touched again later: a window whose slot started with something already in swap
    sees `pages` pages swap back in."""
    _set_swap_used_kb(machine, 0)
    state = {"dirty": False}
    real_start = workloads.Workload.start

    def start(self, idir):
        used = _swap_used_kb(machine)
        state["dirty"] = used > 0
        if not used:
            _set_swap_used_kb(machine, load_mib * 1024)
            _bump_vmstat(machine, pout=load_mib * 256)
        return real_start(self, idir)
    monkeypatch.setattr(workloads.Workload, "start", start)
    for cls in (workloads.DrySleep, workloads.DryCpu):
        def measure(self, _real=cls.measure):
            if state["dirty"]:
                _bump_vmstat(machine, pin=pages)
            return _real(self)
        monkeypatch.setattr(cls, "measure", measure)


def _ends(sdir):
    return [r for r in read_jsonl(os.path.join(sdir, "journal.jsonl")) if r["kind"] == "end"]


def _result(sdir, end):
    with open(os.path.join(sdir, "iterations", end["dir"], "result.json")) as f:
        return json.load(f)


def test_in_round_swap_trickle_exhausts_retries_without_slot_reset(machine, tmp_path,
                                                                  monkeypatch):
    """The failure seen on the bench host: after the first load, the trickle of pages
    swapping back in contaminates the retries too and every slot reaches the retry cap."""
    prof = _helper_profile(tmp_path)
    ticking(machine)
    _load_then_trickle(machine, monkeypatch)
    sdir = make_session(prof, tmp_path, PLAN)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    assert sum(r["kind"] == "dropped" for r in recs) == 4
    assert not any(e["status"] == "clean" for e in _ends(sdir))


def test_slot_swap_reset_stops_the_trickle_before_retries(machine, tmp_path, monkeypatch):
    prof = _helper_profile(tmp_path)
    ticking(machine)
    _load_then_trickle(machine, monkeypatch)
    sdir = make_session(prof, tmp_path, SLOT_SWAP_PLAN)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ends = _ends(sdir)
    # Only the slot whose own start swapped pages out is contaminated; its retry is clean.
    assert [e["status"] for e in ends].count("contaminated") == 1
    assert not any(r["kind"] == "dropped" for r in recs)
    resets = [r for r in recs if r["kind"] == "swap-reset"]
    assert len(resets) == 1
    r = resets[0]
    assert r["ok"] is True and r["slot"] == 2 and r["trigger"] == "swap-moved"
    assert r["floor_mib"] == 1 and r["before_swap_used_mib"] >= 500
    # every slot was checked, and the check is in the slot's result as well
    checks = [r for r in recs if r["kind"] in ("swap-check", "swap-reset")]
    assert len(checks) == len(ends)
    first = checks[0]
    assert first["kind"] == "swap-check" and first["slot"] == 1
    assert first["trigger"] == "first-slot" and first["swap_used_mib"] == 0
    for e in ends:
        sc = _result(sdir, e)["swap_check"]
        assert sc["slot"] == e["slot"] and sc["action"] in ("check", "reset")
    end2 = next(e for e in ends if e["slot"] == 2)
    sc = _result(sdir, end2)["swap_check"]
    assert sc["action"] == "reset" and sc["ok"] is True and sc["trigger"] == "swap-moved"
    assert Quiet(machine, prof).state() is None


def test_slot_swap_reset_after_every_relaunch_keeps_retries(machine, tmp_path, monkeypatch):
    """A reset pulls pages back into RAM, so the next launch (a later round, or a retry of
    a configuration already launched) pushes them out again before its window. Swap is
    checked before every slot, so those pages never trickle into a window."""
    prof = _helper_profile(tmp_path)
    ticking(machine)
    _every_launch_pushes_out(machine, monkeypatch)
    calls = {"n": 0}
    pushed_cpu = workloads.DryCpu.measure

    def measure(self):
        calls["n"] += 1
        if calls["n"] == 1:  # Ollama woke up once: a retry follows
            machine.set_cgroup_cpu("/system.slice/ollama.service", 55)
        return pushed_cpu(self)
    monkeypatch.setattr(workloads.DryCpu, "measure", measure)
    sdir = make_session(prof, tmp_path, SLOT_SWAP_PLAN)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ends = _ends(sdir)
    assert [e["status"] for e in ends].count("contaminated") == 1
    assert not any(r["kind"] == "dropped" for r in recs)
    bad = next(e for e in ends if e["status"] == "contaminated")
    assert not any("swap" in x for x in bad["reasons"])
    retry = next(r["new"] for r in recs if r["kind"] == "requeue")
    assert next(e for e in ends if e["slot"] == retry["slot"])["status"] == "clean"
    resets = [r for r in recs if r["kind"] == "swap-reset"]
    assert len(resets) == len(ends) - 1  # every slot but the first started with swap in use
    assert any(r["trigger"] == "every-slot" for r in resets)
    assert all(r["ok"] for r in resets)
    # the launch's swap-out is recorded, though outside the window
    for e in ends:
        w = _result(sdir, e)["window"]
        assert w["swap_pages"] == 0 or e is bad
        assert w["swap_pages_since_launch"] >= 500 * 256


def test_slot_swap_reset_before_a_retry(machine, tmp_path, monkeypatch):
    """Swap that grew without moving pages in a window is emptied before the retry."""
    prof = _helper_profile(tmp_path)
    ticking(machine)
    _set_swap_used_kb(machine, 0)
    plan = SLOT_SWAP_PLAN.replace("rounds = 2", "rounds = 1").split("[[config]]")
    plan = plan[0] + "[[config]]" + plan[2]  # dry-cpu only
    real = workloads.DryCpu.measure
    calls = {"n": 0}

    def measure(self):
        calls["n"] += 1
        if calls["n"] == 1:  # Ollama woke up, and swap grew 50 MiB without a page moving
            machine.set_cgroup_cpu("/system.slice/ollama.service", 55)
            _set_swap_used_kb(machine, 50 * 1024)
        return real(self)
    monkeypatch.setattr(workloads.DryCpu, "measure", measure)
    sdir = make_session(prof, tmp_path, plan)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    assert [e["status"] for e in _ends(sdir)] == ["contaminated", "clean"]
    resets = [r for r in recs if r["kind"] == "swap-reset"]
    assert len(resets) == 1 and resets[0]["trigger"] == "retry" and resets[0]["slot"] == 2
    kinds = [(r["kind"], r.get("slot")) for r in recs if r["kind"] in ("start", "swap-reset")]
    assert kinds == [("start", 1), ("swap-reset", 2), ("start", 2)]


def _record_events(monkeypatch, events):
    from benchmark_ready import thermal
    real_cool, real_base, real_reset = thermal.cooldown, thermal.baseline, Quiet.swap_reset
    real_start = workloads.Workload.start
    real_measure = workloads.DrySleep.measure

    def cool(*a, **k):
        events.append("cool")
        return real_cool(*a, **k)

    def base(*a, **k):
        events.append("baseline")
        return real_base(*a, **k)

    def reset(self):
        events.append("reset")
        return real_reset(self)

    def start(self, idir):
        events.append("start")
        return real_start(self, idir)

    def measure(self):
        events.append("measure")
        return real_measure(self)
    monkeypatch.setattr(thermal, "cooldown", cool)
    monkeypatch.setattr(thermal, "baseline", base)
    monkeypatch.setattr(Quiet, "swap_reset", reset)
    monkeypatch.setattr(workloads.Workload, "start", start)
    monkeypatch.setattr(workloads.DrySleep, "measure", measure)


def test_slot_swap_reset_precedes_the_cool_down(machine, tmp_path, monkeypatch):
    """The reset's I/O never falls between a cool-down (or baseline) and its measurement."""
    prof = _helper_profile(tmp_path)
    ticking(machine)
    _every_launch_pushes_out(machine, monkeypatch)
    events = []
    _record_events(monkeypatch, events)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN.replace(
        "warmup = 0", "warmup = 0\nswap_reset_slot_mib = 1"))
    assert drive(machine, prof, sdir) == 0
    assert events.count("reset") == events.count("measure") - 1
    for i, e in enumerate(events):
        if e == "reset":
            assert events[i + 1] == "cool", events
    # between any cool-down and the measurement that follows it, no reset
    for i, e in enumerate(events):
        if e == "measure":
            last_cool = max(j for j in range(i) if events[j] == "cool")
            assert "reset" not in events[last_cool:i], events


def test_slot_swap_reset_precedes_a_rebaseline(machine, tmp_path, monkeypatch):
    """A new round re-baselines: the reset comes first, then the cool-down and the baseline,
    then the slot's own cool-down and the measurement."""
    from fakes import make_profile
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)},
                        thermal={"rebaseline_each_round": True})
    ticking(machine)
    _every_launch_pushes_out(machine, monkeypatch)
    events = []
    _record_events(monkeypatch, events)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN.replace(
        "warmup = 0", "warmup = 0\nswap_reset_slot_mib = 1"))
    assert drive(machine, prof, sdir) == 0
    rebases = [i for i, e in enumerate(events) if e == "baseline" and "measure" in events[:i]]
    assert len(rebases) == 2, events  # rounds 2 and 3
    for i in rebases:
        prev_measure = max(j for j in range(i) if events[j] == "measure")
        seg = events[prev_measure + 1:i]
        assert seg == ["reset", "cool"], events
        nxt = events[i + 1:events.index("measure", i)]
        assert nxt == ["cool", "start"], events


@pytest.mark.parametrize("how", ["refused", "unavailable"])
def test_refused_slot_swap_reset_is_recorded_and_the_session_carries_on(machine, tmp_path,
                                                                        monkeypatch, how):
    from benchmark_ready.hostio import Result
    from benchmark_ready.quiet import QuietError
    prof = _helper_profile(tmp_path)
    machine.write("/proc/sys/vm/swappiness", "60\n")
    ticking(machine)
    _load_then_trickle(machine, monkeypatch)
    if how == "refused":  # the helper's memory check refused before touching swap
        machine.swap_reset_result = Result(
            2, "", "bench-root-helper: swap-reset refused: MemAvailable 100 kB is below swap "
            "in use 512000 kB plus 4194304 kB\n")
    else:
        def refuse(self):
            raise QuietError("swap reset refused: Ollama has a model loaded (m)")
        monkeypatch.setattr(Quiet, "swap_reset", refuse)
    sdir = make_session(prof, tmp_path, SLOT_SWAP_PLAN.replace(
        "swap_reset_slot_mib = 1", "swap_reset_slot_mib = 1\nswappiness = 10"))
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    resets = [r for r in recs if r["kind"] == "swap-reset"]
    assert resets and all(r["ok"] is False and r["refused"] is True for r in resets)
    assert all(r["trigger"] and r["slot"] for r in resets)
    what = "MemAvailable 100 kB" if how == "refused" else "Ollama has a model loaded"
    assert what in resets[0]["output"]
    # the contamination rule still judges every slot: none of the trickle counts as clean
    assert not any(e["status"] == "clean" for e in _ends(sdir))
    assert any(r["kind"] == "session-end" for r in recs)
    assert machine.read("/proc/sys/vm/swappiness").strip() == "60"
    assert Quiet(machine, prof).state() is None


@pytest.mark.parametrize("how", ["swapon-failed", "left-off", "sudo-refused",
                                 "helper-missing"])
def test_slot_swap_reset_that_breaks_swap_ends_the_session(machine, tmp_path, monkeypatch,
                                                           how):
    """Anything but a clean refusal ends the session through the normal restore path:
    swap left off (swapon failed, or no swap after an `ok`), sudo refusing, or an error."""
    from benchmark_ready.hostio import Result
    from benchmark_ready.quiet import QuietError
    prof = _helper_profile(tmp_path)
    machine.write("/proc/sys/vm/swappiness", "60\n")
    ticking(machine)
    _load_then_trickle(machine, monkeypatch)
    if how == "swapon-failed":
        machine.swap_reset_leaves_off = True
        machine.swap_reset_result = Result(
            1, "swap-reset: failed (swapoff rc=0, swapon rc=1); swap in use 512000 kB -> "
            "0 kB\n")
    elif how == "left-off":
        machine.swap_reset_leaves_off = True
    elif how == "sudo-refused":
        machine.swap_reset_result = Result(1, "", "sudo: a password is required\n")
    else:
        def gone(self):
            raise QuietError("root helper not installed (root.helper in the profile)")
        monkeypatch.setattr(Quiet, "swap_reset", gone)
    sdir = make_session(prof, tmp_path, SLOT_SWAP_PLAN.replace(
        "swap_reset_slot_mib = 1", "swap_reset_slot_mib = 1\nswappiness = 10"))
    assert drive(machine, prof, sdir) == 1
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    reset = next(r for r in recs if r["kind"] == "swap-reset")
    assert reset["ok"] is False or reset["after_swap_total_mib"] == 0
    ab = next(r for r in recs if r["kind"] == "aborted")
    assert "swap reset before slot" in ab["error"]
    assert recs.index(reset) < recs.index(ab)
    assert not any(r["kind"] == "start" and r["slot"] == reset["slot"] for r in recs)
    assert machine.read("/proc/sys/vm/swappiness").strip() == "60"
    assert Quiet(machine, prof).state() is None


@pytest.mark.parametrize("plan_text", [SWAP_PLAN, ROUND_SWAP_PLAN])
def test_start_and_round_swap_reset_that_leaves_swap_off_ends_the_session(
        machine, tmp_path, monkeypatch, plan_text):
    prof = _helper_profile(tmp_path)
    _set_swap_used_kb(machine, 300 * 1024)
    ticking(machine)
    _swap_grows(machine, monkeypatch, 300)
    machine.swap_reset_leaves_off = True
    sdir = make_session(prof, tmp_path, plan_text)
    assert drive(machine, prof, sdir) == 1
    ab = next(r for r in read_jsonl(os.path.join(sdir, "journal.jsonl"))
              if r["kind"] == "aborted")
    assert "swap" in ab["error"] and "off" in ab["error"]
    assert Quiet(machine, prof).state() is None


def test_slot_swap_reset_without_the_helper_fails_before_quiet(machine, prof, tmp_path,
                                                               monkeypatch):
    entered = []
    monkeypatch.setattr(Quiet, "on", lambda self, owner: entered.append(owner))
    ticking(machine)
    sdir = make_session(prof, tmp_path, SLOT_SWAP_PLAN)
    assert drive(machine, prof, sdir) == 1
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    ab = next(r for r in recs if r["kind"] == "aborted")
    assert "swap_reset_slot_mib" in ab["error"] and "helper" in ab["error"]
    assert entered == [], "bench mode never entered"
    assert not any(r["kind"] == "start" for r in recs), "nothing measured"
    assert Quiet(machine, prof).state() is None


@pytest.mark.parametrize("slot,prev,first,want", [
    ({"try": 0}, None, True, "first-slot"),
    ({"try": 1}, None, True, "first-slot"),
    ({"try": 1}, {"swap_pages": 0, "first_launch": True}, False, "retry"),
    ({"try": 0}, {"swap_pages": 3, "first_launch": True}, False, "swap-moved"),
    ({"try": 0}, {"swap_pages": None, "first_launch": False}, False, "swap-moved"),
    ({"try": 0}, {"swap_pages": 0, "first_launch": True}, False, "after-first-launch"),
    ({"try": 0}, {"swap_pages": 0, "first_launch": False}, False, "every-slot"),
    ({"try": 0}, None, False, "every-slot"),  # earlier slots of the run never launched
])
def test_slot_swap_trigger(slot, prev, first, want):
    assert swap.slot_swap_trigger(slot, prev, first) == want


@pytest.mark.parametrize("rec,want", [
    ({"ok": False, "rc": 2, "output": "bench-root-helper: swap-reset refused: MemAvailable "
      "1 kB is below swap in use 2 kB plus 3 kB"}, True),
    ({"ok": False, "rc": None, "refused": True, "output": "swap reset refused: Ollama"}, True),
    ({"ok": False, "rc": 1, "output": "swap-reset: failed (swapoff rc=0, swapon rc=1)"}, False),
    ({"ok": False, "rc": 1, "output": "sudo: a password is required"}, False),
    ({"ok": False, "rc": 2, "output": "bench-root-helper: usage: swap-reset"}, False),
    ({"ok": True, "rc": 0, "output": "swap-reset: ok"}, False),
])
def test_swap_reset_clean_refusal(rec, want):
    assert swap.swap_reset_refused(rec) is want


def test_gate_or_cool_timeout_keeps_the_previous_launch_facts(machine, tmp_path,
                                                             monkeypatch):
    """A slot that never launches (gate or cool-down timeout) does not hide that the slot
    before it moved swap pages."""
    from benchmark_ready import gate
    prof = _helper_profile(tmp_path)
    ticking(machine)
    _load_then_trickle(machine, monkeypatch)
    real_wait = gate.wait_for
    calls = {"n": 0}

    def wait_for(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            return {"verdict": gate.WAIT, "reasons": ["test: gate timed out"]}
        return real_wait(*a, **k)
    monkeypatch.setattr(gate, "wait_for", wait_for)
    plan = SLOT_SWAP_PLAN.replace("swap_reset_slot_mib = 1", "swap_reset_slot_mib = 100000")
    plan += '\n[[config]]\nid = "third"\nworkload = "dry-sleep"\nparams = { seconds = 1 }\n'
    sdir = make_session(prof, tmp_path, plan)
    assert drive(machine, prof, sdir) == 0
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    checks = [r for r in recs if r["kind"] in ("swap-check", "swap-reset")]
    ends = {e["slot"]: e["status"] for e in _ends(sdir)}
    assert ends[2] == "gate-timeout"
    # slot 1 moved pages; slot 2 timed out at the gate; slot 3 still says swap moved
    assert [(c["slot"], c["trigger"]) for c in checks[:3]] == [
        (1, "first-slot"), (2, "swap-moved"), (3, "swap-moved")]


def test_manifest_unit_counts_match_quiet(machine, tmp_path):
    from fakes import make_profile
    prof = make_profile(str(tmp_path), units={"mask_runtime": ["calendar-data.service",
                                                               "worker.service"]})
    machine.unit("worker.service", active=True)["user_config"] = True
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    assert drive(machine, prof, sdir) == 0
    man = next(r for r in read_jsonl(os.path.join(sdir, "journal.jsonl"))
               if r["kind"] == "manifest")
    assert man["quiet"]["units_masked"] == 1 and man["quiet"]["units_stopped_only"] == 1
    assert man["quiet"]["units"] == ["calendar-data.service", "worker.service"]


def test_deadman_accounts_its_own_cpu(machine, prof, tmp_path):
    sdir = str(tmp_path / "s")
    os.makedirs(sdir)
    supervise.deadman(machine, prof, sdir, "tokd", "bench-s.service")
    first = json.load(open(os.path.join(sdir, supervise.DEADMAN_CPU)))
    supervise.deadman(machine, prof, sdir, "tokd", "bench-s.service")
    second = json.load(open(os.path.join(sdir, supervise.DEADMAN_CPU)))
    assert first["runs"] == 1 and second["runs"] == 2
    assert 0 < first["cpu_s"] <= second["cpu_s"]


def test_deadman_cpu_in_the_window_is_not_foreign(machine, prof, tmp_path, monkeypatch):
    """The dead-man's run exits within the window, so its cgroup is gone at the end; the
    CPU it recorded for itself is taken off the foreign total."""
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    dm = "/user.slice/user-1000.slice/user@1000.service/app.slice/" \
         "bench-20260101T000000Z-dry-deadman.service"
    path = os.path.join(sdir, supervise.DEADMAN_CPU)

    def deadman_ran(m):
        m.add_cgroup_cpu(dm, 0.9)
        m.remove(f"/sys/fs/cgroup{dm}/cpu.stat")  # exited: the cgroup is removed
        rec = json.load(open(path)) if os.path.exists(path) else {"cpu_s": 0.0, "runs": 0}
        write_json_atomic(path, {"cpu_s": rec["cpu_s"] + 0.9, "runs": rec["runs"] + 1})
    _during_measure(monkeypatch, deadman_ran)
    assert drive(machine, prof, sdir) == 0
    bad, recs = _cpu_ends(sdir)
    assert bad == [], [e["reasons"] for e in bad]
    res = [json.load(open(os.path.join(sdir, "iterations", e["dir"], "result.json")))
           for e in recs if e["kind"] == "end"]
    assert any(r["window"].get("deadman_cpu_s") == 0.9 for r in res if "window" in r)


def test_unaccounted_exited_cpu_is_still_foreign(machine, prof, tmp_path, monkeypatch):
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    other = "/user.slice/user-1000.slice/user@1000.service/app.slice/cron-job.service"

    def ran(m):
        m.add_cgroup_cpu(other, 0.9)
        m.remove(f"/sys/fs/cgroup{other}/cpu.stat")
    _during_measure(monkeypatch, ran)
    assert drive(machine, prof, sdir) == 0
    bad, _ = _cpu_ends(sdir)
    assert bad and any("foreign CPU" in x for e in bad for x in e["reasons"])


def test_driver_hashes_before_the_first_baseline(machine, prof, tmp_path, monkeypatch):
    from benchmark_ready import thermal
    ticking(machine)
    order = []
    monkeypatch.setattr(workloads.DrySleep, "prehash", lambda self: order.append("hash"),
                        raising=False)
    real = thermal.baseline

    def base(*a, **k):
        order.append("baseline")
        return real(*a, **k)
    monkeypatch.setattr(thermal, "baseline", base)
    sdir = make_session(prof, tmp_path, THERMAL_PLAN)
    assert drive(machine, prof, sdir) == 0
    assert order[:3] == ["hash", "hash", "baseline"]


def test_gpu_window_without_samples_records_no_fractions():
    from benchmark_ready.contamination import gpu_window
    gpu = gpu_window([{"gpu": {}}], {}, "bench-x", set())
    assert gpu["samples"] == 0
    assert gpu["throttle_samples"] == {n: 0 for n in
                                       ("hw-slowdown", "sw-thermal-slowdown",
                                        "hw-thermal-slowdown", "hw-power-brake-slowdown")}
