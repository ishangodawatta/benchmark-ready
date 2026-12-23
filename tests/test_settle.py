"""The "settle" baseline: wait until the CPU and GPU are flat, then a short reference.
Driven on the fake machine through its clock: `on_sleep` sets the temperatures and the
processes' CPU ticks for the time since the baseline started."""
import json
import math
import os

import pytest
from benchmark_ready import profile, record, thermal
from fakes import make_profile

HZ = os.sysconf("SC_CLK_TCK")
FOREIGN_CG = "/user.slice/user-1000.slice/session-2.scope"
IDLE_PID, BURST_PID = 5100, 5200


def settle_profile(tmp_path, **thermal_over):
    return make_profile(str(tmp_path), thermal={"baseline_mode": "settle", **thermal_over})


@pytest.fixture
def sprof(tmp_path):
    return settle_profile(tmp_path)


def drive(machine, cpu=lambda e: 50.0, gpu=lambda e: 45.0, procs=lambda e: ()):
    """From now on, every sleep sets the sensors and the processes for `e`, the seconds
    since this call. `procs(e)` yields (pid, comm, ticks, cgroup, ppid)."""
    t0 = machine.t
    machine.add_proc(IDLE_PID, "idle-daemon", 0, FOREIGN_CG)

    def hook(t):
        e = t - t0
        machine.cpu_temp = cpu(e)
        g = gpu(e)
        machine.gpu["temperature.gpu"] = "" if g is None else f"{g:.1f}"
        machine.sync_sensors()
        for pid, comm, ticks, cg, ppid in procs(e):
            machine.add_proc(pid, comm, ticks, cg, ppid=ppid)
    hook(t0)
    machine.on_sleep = hook


def flat_settle_s(th):
    return th["settle_window_s"] + (th["settle_consecutive"] - 1) * th["interval_s"]


def burst(start, length, pct, comm="indexer", pid=BURST_PID, cg=FOREIGN_CG, ppid=1):
    """A process using `pct` of one core from `start` for `length` seconds."""
    def procs(e):
        busy = min(max(e - start, 0), length)
        yield pid, comm, int(busy * HZ * pct / 100), cg, ppid
    return procs


@pytest.mark.parametrize("over", [{}, {"settle_window_s": 60, "settle_consecutive": 2,
                                       "reference_s": 30, "interval_s": 3}])
def test_flat_machine_settles_after_one_window_then_takes_the_reference(machine, tmp_path,
                                                                       over):
    prof = settle_profile(tmp_path, **over)
    th = prof["thermal"]
    drive(machine)
    rec = thermal.baseline(machine, prof, str(tmp_path / "b.json"))
    assert rec["valid"], rec["reasons"]
    assert rec["mode"] == "settle" and rec["restarts"] == []
    assert rec["settle_s"] == pytest.approx(flat_settle_s(th), abs=th["interval_s"])
    ref = rec["reference"]
    assert ref["span_s"] == pytest.approx(th["reference_s"], abs=th["interval_s"])
    assert ref["start_s"] > rec["settle_s"]
    assert rec["span_s"] < flat_settle_s(th) + th["reference_s"] + 3 * th["interval_s"]
    assert rec["cpu"] == 50.0 and rec["gpu"] == 45.0 and rec["fan"] == 2100.0
    assert rec["cpu_slope_per_min"] == 0 and rec["gpu_slope_per_min"] == 0


def test_cooling_machine_waits_until_flat(machine, sprof, tmp_path):
    th = sprof["thermal"]
    tau = 180.0
    drive(machine, cpu=lambda e: 50 + 15 * math.exp(-e / tau),
          gpu=lambda e: 45 + 8 * math.exp(-e / tau))
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"))
    assert rec["valid"], rec["reasons"]
    # The CPU's slope, 15/tau C/s times e^(-t/tau), is within the limit only from here.
    flat_from = -tau * math.log(th["baseline_slope_max"] / 60 * tau / 15)
    assert rec["settle_s"] >= flat_from
    assert abs(rec["cpu_slope_per_min"]) <= th["baseline_slope_max"]
    assert rec["cpu"] == pytest.approx(50, abs=th["margin_c"])


@pytest.mark.parametrize("sign", [1, -1])
def test_a_change_during_the_reference_is_invalid(machine, sprof, tmp_path, sign):
    th = sprof["thermal"]
    start = flat_settle_s(th) + th["interval_s"]
    drive(machine, cpu=lambda e: 50 + sign * max(0.0, e - start) / 15)
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"))
    assert rec["settle_s"] is not None and not rec["valid"]
    word = "rose" if sign > 0 else "fell"
    assert any(f"cpu {word} during the reference" in r for r in rec["reasons"])
    assert rec["cpu_late_step_c"] * sign > th["baseline_step_max_c"]


def test_a_foreign_burst_restarts_settling_and_is_recorded(machine, sprof, tmp_path):
    th = sprof["thermal"]
    at = th["settle_window_s"] / 2
    drive(machine, procs=burst(at, 2 * th["interval_s"], 4 * th["settle_proc_cpu_pct_max"]))
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"))
    assert rec["valid"], rec["reasons"]
    assert rec["restarts"] and "indexer(5200)" in rec["restarts"][0]["reason"]
    assert rec["settle_s"] >= at + flat_settle_s(th)
    top = rec["foreign_top"][0]
    assert (top["comm"], top["pid"], top["kind"]) == ("indexer", BURST_PID, "foreign")
    assert top["cpu_s"] == pytest.approx(2 * th["interval_s"] *
                                         4 * th["settle_proc_cpu_pct_max"] / 100, rel=0.05)
    assert set(top) == {"comm", "pid", "kind", "cpu_s", "max_pct"}, "no command line"


def test_a_burst_during_the_reference_settles_again(machine, sprof, tmp_path):
    th = sprof["thermal"]
    at = flat_settle_s(th) + th["reference_s"] / 2
    drive(machine, procs=burst(at, th["interval_s"], 50))
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"))
    assert rec["valid"], rec["reasons"]
    assert "during the reference" in rec["restarts"][0]["reason"]
    assert rec["reference"]["start_s"] > at + flat_settle_s(th)


def test_a_busy_kernel_thread_also_restarts(machine, sprof, tmp_path):
    drive(machine, procs=burst(20, 10, 50, comm="kswapd0", pid=90, cg="/", ppid=2))
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"))
    assert rec["restarts"] and "kswapd0(90)" in rec["restarts"][0]["reason"]
    assert rec["foreign_top"][0]["kind"] == "kernel"


def test_the_benchmarks_own_and_quiet_processes_do_not_restart(machine, sprof, tmp_path):
    th = sprof["thermal"]
    own = "/system.slice/bench-s1-baseline.service"
    small = burst(10, 600, th["settle_proc_cpu_pct_max"] / 2, comm="cron", pid=5300)

    def procs(e):
        yield from burst(10, 600, 90, comm="python3", pid=5400, cg=own)(e)
        yield from small(e)
    drive(machine, procs=procs)
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"), session="s1")
    assert rec["valid"] and rec["restarts"] == []
    assert [x["comm"] for x in rec["foreign_top"]] == ["cron"], "own work is not foreign"


def test_never_flat_gives_up_after_settle_max_s(machine, tmp_path):
    prof = settle_profile(tmp_path, settle_max_s=600)
    th = prof["thermal"]
    drive(machine, cpu=lambda e: 40 + e / 60)  # 1 C/min, for ever
    start = machine.t
    rec = thermal.baseline(machine, prof, str(tmp_path / "b.json"))
    assert not rec["valid"] and rec["settle_s"] is None and rec["reference"] is None
    assert "not settled within 600s" in rec["reasons"][0] and "not flat" in rec["reasons"][0]
    assert th["settle_max_s"] <= machine.t - start <= th["settle_max_s"] + 3 * th["interval_s"]
    assert thermal.usable_baseline(machine, prof, str(tmp_path / "b.json"))[0] is None


def test_a_missing_sensor_is_never_settled(machine, sprof, tmp_path):
    th = sprof["thermal"]
    drive(machine, gpu=lambda e: None)
    start = machine.t
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"))
    assert not rec["valid"] and rec["settle_s"] is None
    assert "sensor missing" in rec["reasons"][0] and "gpu" in rec["reasons"][0]
    assert machine.t - start <= th["missing_max_s"] + 2 * th["interval_s"]


def test_an_occasional_gap_is_never_settled(machine, tmp_path):
    prof = settle_profile(tmp_path, settle_max_s=600)
    th = prof["thermal"]
    gap = th["settle_window_s"] / 2
    drive(machine, cpu=lambda e: None if e % gap < th["interval_s"] else 50.0)
    rec = thermal.baseline(machine, prof, str(tmp_path / "b.json"))
    assert not rec["valid"] and "missing cpu in the window" in rec["reasons"][0]


def test_settle_state_machine_needs_consecutive_flat_windows(sprof):
    th = sprof["thermal"]
    st = thermal.Settle(sprof)
    out = [st.feed({"t": i * th["interval_s"], "cpu": 50.0, "gpu": 45.0, "fan": 2000.0}, [])
           for i in range(60)]
    first = out.index("settled")
    assert first * th["interval_s"] == flat_settle_s(th)
    assert out[first - 1] == "settling"
    assert st.feed({"t": 61 * th["interval_s"], "cpu": 50.0, "gpu": 45.0, "fan": 2000.0},
                   None) == "settling", "an unreadable process table is never settled"


def test_reference_judged_against_the_settle_window(sprof):
    th = sprof["thermal"]
    win = [{"t": i * 5.0, "cpu": 50.0 + (i % 2) * 0.5, "gpu": 45.0, "fan": 2000.0}
           for i in range(25)]
    ok = [dict(s, t=200 + s["t"]) for s in win[:13]]
    assert thermal.evaluate_reference(win, ok, sprof)["valid"]
    gone = [dict(s, fan=None) for s in ok]
    r = thermal.evaluate_reference(win, gone, sprof)
    assert not r["valid"] and any("missing fan" in x for x in r["reasons"])
    warm = [dict(s, gpu=45.0 + 2 * th["baseline_step_max_c"]) for s in ok]
    assert not thermal.evaluate_reference(win, warm, sprof)["valid"]


def test_seconds_lengthens_the_reference_only(machine, sprof, tmp_path):
    th = sprof["thermal"]
    drive(machine)
    longer = th["reference_s"] + 6 * th["interval_s"]
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"), seconds=longer)
    assert rec["reference"]["span_s"] == pytest.approx(longer, abs=th["interval_s"])
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"), seconds=1)
    assert rec["reference"]["span_s"] == pytest.approx(th["reference_s"], abs=th["interval_s"])


def test_stored_record_keeps_the_existing_fields(machine, sprof, tmp_path):
    path = str(tmp_path / "b.json")
    drive(machine, procs=burst(10, 10, 50))
    thermal.baseline(machine, sprof, path, session="s1")
    b = json.load(open(path))
    for k in ("cpu", "gpu", "fan", "cpu_slope_per_min", "gpu_slope_per_min", "valid",
              "reasons", "session", "at", "at_epoch", "boot_id", "span_s", "samples",
              "series", "mode", "settle_s", "restarts", "reference", "foreign_top"):
        assert k in b, k
    assert {s["phase"] for s in b["series"]} == {"settle", "reference"}
    assert thermal.usable_baseline(machine, sprof, path, session="s1")[0] is not None
    assert thermal.usable_baseline(machine, sprof, path, session="s2")[0] is None
    r = record.build(machine, sprof, "prepare", baseline=b)
    assert set(r["public"]["baseline"]) == {"cpu", "gpu", "fan", "at", "session", "mode"}
    record.check_public(r)


def test_budget_covers_the_longest_measurement(sprof, prof):
    th = sprof["thermal"]
    assert thermal.baseline_budget_s(sprof) == th["settle_max_s"] + th["reference_s"]
    assert thermal.baseline_budget_s(prof) == prof["thermal"]["baseline_min_s"]
    assert thermal.baseline_budget_s(prof, 900) == 900


def test_fixed_mode_is_the_default_and_unchanged(machine, prof, tmp_path):
    assert prof["thermal"]["baseline_mode"] == "fixed"
    start = machine.t
    rec = thermal.baseline(machine, prof, str(tmp_path / "b.json"))
    assert rec["valid"] and rec["mode"] == "fixed" and "settle_s" not in rec
    assert machine.t - start >= prof["thermal"]["baseline_min_s"]


# Profile validation ----------------------------------------------------------------------------
def test_settle_mode_does_not_need_a_long_baseline_min_s(tmp_path):
    p = settle_profile(tmp_path, baseline_min_s=300)
    assert p["thermal"]["baseline_min_s"] == 300
    with pytest.raises(profile.ProfileError, match="600"):
        make_profile(str(tmp_path), thermal={"baseline_mode": "fixed", "baseline_min_s": 300})


@pytest.mark.parametrize("over, match", [
    ({"baseline_mode": "quick"}, "baseline_mode"),
    ({"baseline_mode": "settle", "settle_window_s": 10}, "settle_window_s"),
    ({"baseline_mode": "settle", "reference_s": 10}, "reference_s"),
    ({"baseline_mode": "settle", "settle_consecutive": 0}, "settle_consecutive"),
    ({"baseline_mode": "settle", "settle_max_s": 60}, "settle_max_s"),
    ({"baseline_mode": "settle", "settle_proc_cpu_pct_max": 0}, "settle_proc_cpu_pct_max"),
])
def test_bad_settle_keys_rejected(tmp_path, over, match):
    with pytest.raises(profile.ProfileError, match=match):
        make_profile(str(tmp_path), thermal=over)


# Under a lease --------------------------------------------------------------------------------
def test_a_lease_uses_a_settle_baseline(machine, tmp_path, capsys, monkeypatch):
    from benchmark_ready import supervise
    from test_leases import bench, lease_rec, run_with, ticking
    prof = settle_profile(tmp_path)
    monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.0)
    ticking(machine)
    tick = machine.on_sleep
    drive(machine)
    temps = machine.on_sleep

    def both(t):
        tick(t)
        temps(t)
    machine.on_sleep = both

    def body(out, seen):
        seen["r"] = bench(machine, tmp_path, capsys, "ready", "--token", out["token"],
                          "--duration", "60")
    out, seen = run_with(machine, prof, tmp_path, capsys, body)
    rc, r = seen["r"]
    assert rc == 0 and r["ready"] is True
    b = json.load(open(os.path.join(lease_rec(prof, out)["dir"], "baseline.json")))
    assert b["mode"] == "settle" and b["valid"] and b["session"] == out["session"]
    assert b["span_s"] < prof["thermal"]["baseline_min_s"]


@pytest.mark.parametrize("extra", [0.03, 0.15, 1.7])
def test_settles_when_the_real_period_is_longer_than_interval_s(sprof, extra):
    """A real loop takes interval_s plus the time to sample, never exactly interval_s."""
    th = sprof["thermal"]
    period = th["interval_s"] + extra
    st = thermal.Settle(sprof)
    out = [st.feed({"t": i * period, "cpu": 50.0, "gpu": 45.0, "fan": 2000.0}, [])
           for i in range(80)]
    first = out.index("settled")
    span = st.window[-1]["t"] - st.window[0]["t"]
    assert th["settle_window_s"] <= span < th["settle_window_s"] + period
    assert first * period < flat_settle_s(th) + th["settle_consecutive"] * period


def test_a_baseline_with_slow_sampling_settles(machine, sprof, tmp_path, monkeypatch):
    th = sprof["thermal"]
    drive(machine)
    plain = machine.sleep
    monkeypatch.setattr(machine, "sleep", lambda s: plain(s + 0.2))
    rec = thermal.baseline(machine, sprof, str(tmp_path / "b.json"))
    assert rec["valid"], rec["reasons"]
    assert rec["settle_s"] < flat_settle_s(th) + 2 * th["interval_s"]
    assert rec["restarts"] == []
