import os

import pytest
from benchmark_ready import lease
from benchmark_ready.profile import ProfileError
from benchmark_ready.quiet import Quiet, QuietError
from fakes import make_profile

B, D, E, F, A = ("b" * 64, "d" * 64, "e" * 64, "f" * 64, "a" * 64)


def owner(token="tok1", session="s1"):
    return lease.owner_for_unit("bench-s1.service", token, session)


def running(m, cid):
    return m.containers[cid]["running"]


def unit_active(m, name):
    m.units[name]["active"] = True


def test_on_off_round_trip(machine, prof):
    machine.units["bench-s1.service"] = {"active": True, "load": "loaded",
                                         "runtime_mask": False, "cgroup": None}
    q = Quiet(machine, prof)
    st = q.on(owner())
    assert not running(machine, D) and not running(machine, E)
    assert not running(machine, F) and not running(machine, A)
    assert running(machine, B), "kept project must never be stopped"
    assert machine.units["calendar-data.service"]["runtime_mask"]
    assert not machine.units["calendar-data.service"]["active"]
    assert machine.volume == {"volume": 0.0, "muted": True}
    assert machine.read("/sys/class/backlight/panel/brightness").strip() == "0"
    assert {c["role"] for c in st["containers"]} == {"background", "ci-runner", "ci-support"}
    # live services untouched
    assert machine.units["assistant.service"]["active"]
    assert q.off(token="tok1")
    for cid in (D, E, F, A, B):
        assert running(machine, cid)
    assert machine.units["calendar-data.service"]["active"]
    assert not machine.units["calendar-data.service"]["runtime_mask"]
    assert machine.volume == {"volume": 0.4, "muted": False}
    assert machine.read("/sys/class/backlight/panel/brightness").strip() == "300"
    assert q.state() is None
    assert len(os.listdir(q.history)) == 1


def test_stop_order_dependents_first_and_start_order_dependencies_first(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    stops = [c[-1] for c in machine.calls if c[:2] == ["docker", "stop"]]
    assert stops.index(E) < stops.index(D), "server stopped before its database"
    assert stops.index(F) < stops.index(A), "CI runner stopped before its support"
    machine.calls.clear()
    q.off(token="tok1")
    starts = [c[-1] for c in machine.calls if c[:2] == ["docker", "start"]]
    assert starts.index(D) < starts.index(E)


def test_lease_conflict(machine, prof):
    machine.unit("bench-s1.service", active=True)
    q = Quiet(machine, prof)
    q.on(owner())
    with pytest.raises(lease.LeaseError):
        q.on(lease.owner_for_unit("bench-s2.service", "tok2", "s2"))
    with pytest.raises(lease.LeaseError):
        q.off(token="wrong")
    with pytest.raises(lease.LeaseError):
        q.off()
    assert q.state() is not None
    assert q.off(token="tok1")


def test_dead_owner_may_be_ended_and_force(machine, prof):
    machine.unit("bench-s1.service", active=True)
    q = Quiet(machine, prof)
    q.on(owner())
    machine.units["bench-s1.service"]["active"] = False
    assert q.off()  # owner dead
    q.on(owner("tok3"))
    machine.units["bench-s1.service"]["active"] = True
    assert q.off(force=True)


def test_other_boot_means_owner_dead(machine, prof):
    machine.unit("bench-s1.service", active=True)
    q = Quiet(machine, prof)
    q.on(owner())
    machine.write("/proc/sys/kernel/random/boot_id", "boot-bbbb\n")
    assert lease.owner_alive(machine, q.state()["owner"], q.state()["boot_id"]) is False
    assert q.off(reason="boot recovery")
    # after a reboot the units are left to their session, not started blind
    assert not machine.units["calendar-data.service"]["active"]


def test_pid_owner(machine, prof):
    machine.add_proc(555, "bash", 0, "/user.slice/x", start=777)
    o = lease.owner_for_pid(machine, 555, "tokp", "m")
    assert lease.owner_alive(machine, o, None)
    machine.drop_proc(555)
    assert not lease.owner_alive(machine, o, None)
    machine.add_proc(555, "bash", 0, "/user.slice/x", start=999)  # pid reused
    assert not lease.owner_alive(machine, o, None)


def test_same_session_on_is_idempotent(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    machine.containers[D]["running"] = True  # something restarted it
    q.on(owner())
    assert not running(machine, D)


def test_restore_is_per_item_and_keeps_state_on_failure(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    del machine.containers[D]  # removed, and no container for its service exists
    machine.brightness_ok = False
    assert q.off(token="tok1") is False
    # everything else still restored
    assert running(machine, E) and running(machine, F) and running(machine, A)
    assert machine.units["calendar-data.service"]["active"]
    assert machine.volume["volume"] == 0.4
    st = q.state()
    assert st["phase"] == "restore-incomplete"
    assert st["restore_results"]["container:photos_db"].startswith("missing")
    # retry with the missing item waived clears the state
    assert q.off(token="tok1", waive=["photos_db"])
    assert q.state() is None


def test_restore_falls_back_to_compose_service(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    old = machine.containers.pop(D)
    machine.add_container("9" * 64, "photos_db", "photos", "database", running=False,
                          health="healthy")
    assert q.off(token="tok1")
    assert running(machine, "9" * 64)
    assert old["Id"] not in machine.containers


def test_start_failure_does_not_stop_others(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    machine.fail_start.add(E)
    assert q.off(token="tok1") is False
    assert running(machine, D) and running(machine, F)
    assert "start failed" in q.state()["restore_results"]["container:photos_server"]


def test_ci_runner_never_stopped_mid_job(machine, prof):
    machine.write("/proc/4001/task/4001/children", "5000\n")  # listener has a job child
    q = Quiet(machine, prof)
    seen = []

    def finish_job(t):
        seen.append(running(machine, F))
        if len(seen) == 3:
            machine.write("/proc/4001/task/4001/children", "\n")
    machine.on_sleep = finish_job
    q.on(owner())
    assert all(seen[:3]), "runner kept running whilst busy"
    assert not running(machine, F)
    # support container stopped only after the runner
    stops = [c[-1] for c in machine.calls if c[:2] == ["docker", "stop"]]
    assert stops.index(F) < stops.index(A)


def test_ci_busy_timeout_rolls_back(machine, prof):
    machine.containers[F]["procs"].append((4003, "Runner.Worker spawnclient"))
    q = Quiet(machine, prof)
    with pytest.raises(QuietError, match="still busy"):
        q.on(owner())
    assert q.state() is None, "failed entry restores and clears"
    for cid in (D, E, F, A):
        assert running(machine, cid)
    assert machine.volume["volume"] == 0.4


def test_unknown_container_refused_before_any_change(machine, prof):
    machine.add_container("c" * 64, "mystery", None, "x")
    q = Quiet(machine, prof)
    with pytest.raises(QuietError, match="mystery"):
        q.on(owner())
    assert running(machine, D) and q.state() is None
    assert not any(c[:2] == ["docker", "stop"] for c in machine.calls)


def test_other_benchmark_refused_never_killed(machine, tmp_path):
    machine.add_proc(900, "llama-bench", 10, "/user.slice/other.scope")
    prof = make_profile(str(tmp_path / "a"))
    with pytest.raises(QuietError, match="other benchmark"):
        Quiet(machine, prof).on(owner())
    assert machine.killed == [] and Quiet(machine, prof).state() is None
    with pytest.raises(ProfileError, match="never killed"):
        make_profile(str(tmp_path / "b"), other_bench={"comm": ["llama-bench"],
                                                       "action": "kill"})


def test_other_benchmark_mid_session_is_a_deviation_not_killed(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    machine.add_proc(902, "llama-bench", 10, "/user.slice/other.scope")
    assert any("other benchmark" in d for d in q.reconcile("tok1"))
    assert machine.killed == []


def test_own_benchmark_processes_not_counted(machine, prof):
    machine.add_proc(901, "llama-bench", 10, "/user.slice/app.slice/bench-s1-srv-3.service")
    Quiet(machine, prof).on(owner())
    assert 901 not in machine.killed


def test_foreign_state_file_refused(machine, tmp_path):
    f = tmp_path / "old-stopped.json"
    f.write_text("{}")
    prof = make_profile(str(tmp_path), paths={"foreign_state": [str(f)]})
    with pytest.raises(QuietError, match="another bench tool"):
        Quiet(machine, prof).on(owner())


def test_check_and_reconcile_detect_restart(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    assert q.check() == []
    machine.containers[D]["running"] = True
    machine.units["calendar-data.service"]["runtime_mask"] = False
    machine.units["calendar-data.service"]["active"] = True
    dev = q.check()
    assert any("photos_db" in d for d in dev) and any("calendar" in d for d in dev)
    assert q.reconcile("tok1")
    assert q.check() == []
    with pytest.raises(lease.LeaseError):
        q.reconcile("other")


def test_display_best_effort_without_session(machine, prof):
    machine.session = None
    q = Quiet(machine, prof)
    st = q.on(owner())
    assert any("no graphical session" in e.get("note", "") for e in st["events"])
    assert q.off(token="tok1")


def test_toggles_recorded_and_undone(machine, tmp_path):
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)})
    machine.write("/sys/devices/system/cpu/intel_pstate/no_turbo", "0\n")
    q = Quiet(machine, prof)
    q.on(owner())
    q.set_toggles("tok1", {"gpu_clock_lock": [1500, 1500], "cpu_turbo": False})
    assert ["gpu-lock-clocks", "1500", "1500"] in machine.helper_calls
    assert ["cpu-turbo", "off"] in machine.helper_calls
    q.set_toggles("tok1", {})  # next configuration has none: both undone
    assert ["gpu-reset-clocks"] in machine.helper_calls
    assert ["cpu-turbo", "on"] in machine.helper_calls
    q.set_toggles("tok1", {"gpu_clock_lock": [1200, 1200]})
    machine.helper_calls.clear()
    assert q.off(token="tok1")
    assert machine.helper_calls == [["gpu-reset-clocks"]]


def test_toggle_without_helper_fails_closed(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    with pytest.raises(QuietError, match="root helper not installed"):
        q.set_toggles("tok1", {"cpu_turbo": False})


def test_live_service_never_treated_as_other_benchmark(machine, tmp_path):
    prof = make_profile(str(tmp_path), other_bench={"comm": ["assistant"]})
    machine.add_proc(950, "assistant", 10, "/user.slice/app.slice/assistant.service")
    Quiet(machine, prof).on(owner())  # not refused: a live service is not a benchmark
    assert 950 not in machine.killed


def test_runtime_mask_ineffective_for_user_config_unit(machine, tmp_path):
    prof = make_profile(str(tmp_path), units={"mask_runtime": ["worker.service"]})
    u = machine.unit("worker.service", active=True)
    u["user_config"] = True
    q = Quiet(machine, prof)
    st = q.on(owner())
    rec = st["units"][0]
    assert rec["masked"] is False and rec["stopped_only"] and not u["active"]
    assert q.check() == []
    u["active"] = True  # restarted by someone
    assert any("worker.service" in d for d in q.check())
    q.reconcile("tok1")
    assert not u["active"]
    assert q.off(token="tok1") and u["active"]


def test_volume_read_back_and_retried(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    machine.volume_ignores = 2
    assert q.off(token="tok1")
    assert machine.volume == {"volume": 0.4, "muted": False}


def test_volume_never_applied_is_reported(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    machine.volume_ignores = 99
    assert q.off(token="tok1")  # display never blocks clearing, but it is recorded
    import glob
    import json
    rec = json.load(open(glob.glob(os.path.join(q.history, "*.json"))[0]))
    assert rec["restore_results"]["display:volume"] == "not applied (read back differs)"


def test_toggle_recorded_pending_before_helper_and_reset_on_restore(machine, tmp_path):
    """A crash while the helper runs must not leave a lock behind: the toggle is on record
    (pending) before the call, and restore resets every recorded toggle."""
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)})
    q = Quiet(machine, prof)
    q.on(owner())
    seen = {}
    real_run = machine.run

    def crash_in_helper(argv, timeout=60, stdin=None):
        if argv[:2] == ["sudo", "-n"] and "gpu-lock-clocks" in argv:
            seen["state"] = q.state()["toggles"][-1]["state"]
            raise KeyboardInterrupt  # the driver dies whilst the helper runs
        return real_run(argv, timeout, stdin)
    machine.run = crash_in_helper
    with pytest.raises(KeyboardInterrupt):
        q.set_toggles("tok1", {"gpu_clock_lock": [1500, 1500]})
    machine.run = real_run
    assert seen["state"] == "pending"
    machine.helper_calls.clear()
    assert q.off(token="tok1")
    assert ["gpu-reset-clocks"] in machine.helper_calls


def test_failed_toggle_reset_failure_keeps_state(machine, tmp_path):
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)})
    q = Quiet(machine, prof)
    q.on(owner())
    q.set_toggles("tok1", {"cpu_turbo": False})
    real_run = machine.run
    machine.run = lambda argv, timeout=60, stdin=None: (
        __import__("benchmark_ready.hostio").hostio.Result(1, "", "denied")
        if argv[0] == "sudo" else real_run(argv, timeout, stdin))
    assert q.off(token="tok1") is False
    assert q.state()["restore_results"]["toggle:cpu_turbo"] == "failed"


def test_health_regression_keeps_state_pending(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    machine.containers[D]["health"] = "unhealthy"  # comes back unhealthy after start
    assert q.off(token="tok1") is False
    st = q.state()
    assert st["phase"] == "restore-incomplete"
    assert "health unhealthy, was healthy" in st["restore_results"]["container:photos_db"]
    assert not st["restore_results"]["container:photos_db"].startswith("ok")
    # Once it recovers, a later off completes the restore.
    machine.containers[D]["health"] = "healthy"
    assert q.off(token="tok1") is True and q.state() is None


def test_health_regression_can_be_waived(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    machine.containers[D]["health"] = "unhealthy"
    assert q.off(token="tok1", waive=["photos_db"], reason="owner waived") is True


def _reboot_without_login(machine):
    machine.write("/proc/sys/kernel/random/boot_id", "boot-bbbb\n")
    machine.session = None


def test_display_kept_pending_after_reboot(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    _reboot_without_login(machine)
    assert q.off(reason="boot recovery") is True, "the lease is released"
    pend = q.display_pending()
    assert pend["brightness"] == 300 and pend["volume"] == 0.4 and pend["muted"] is False
    assert q.apply_pending_display() is False, "still no graphical session"
    machine.session = "9"  # the owner logs in
    assert q.apply_pending_display() is True
    assert q.display_pending() is None
    assert machine.read("/sys/class/backlight/panel/brightness").strip() == "300"
    assert machine.volume == {"volume": 0.4, "muted": False}


def test_off_applies_pending_display(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    _reboot_without_login(machine)
    q.off(reason="boot recovery")
    machine.session = "9"
    q.off()  # bench mode is off: still settles the pending display
    assert q.display_pending() is None and machine.volume["volume"] == 0.4


def test_on_takes_originals_from_pending_display(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    _reboot_without_login(machine)
    q.off(reason="boot recovery")
    machine.session = "9"
    machine.volume = {"volume": 0.0, "muted": True}  # still quiet, not yet restored
    machine.write("/sys/class/backlight/panel/brightness", "0\n")
    real = q.apply_pending_display
    q.apply_pending_display = lambda: False  # say it could not be applied yet
    st = q.on(owner(token="tok2", session="s2"))
    q.apply_pending_display = real
    assert st["display"]["brightness"] == 300 and st["display"]["volume"] == 0.4
    assert q.display_pending() is None, "the new state now carries the originals"
    assert q.off(token="tok2")
    assert machine.volume == {"volume": 0.4, "muted": False}


@pytest.mark.parametrize("recorded,after", [("starting", "healthy"),
                                            ("unhealthy", "healthy"),
                                            ("unhealthy", "starting"),
                                            ("starting", "unhealthy")])
def test_restore_needs_only_as_healthy_as_recorded(machine, prof, recorded, after):
    """Healthy > starting > unhealthy; a container not healthy when stopped passes."""
    machine.containers[D]["health"] = recorded
    q = Quiet(machine, prof)
    q.on(owner())
    machine.containers[D]["health"] = after
    assert q.off(token="tok1") is True
    assert q.state() is None


def test_recorded_healthy_waits_through_starting(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    machine.containers[D]["health"] = "starting"
    n = {"i": 0}

    def settle(t):
        n["i"] += 1
        if n["i"] == 3:
            machine.containers[D]["health"] = "healthy"
    machine.on_sleep = settle
    assert q.off(token="tok1") is True


def test_pending_display_expires_after_a_day(machine, prof):
    q = Quiet(machine, prof)
    q.on(owner())
    _reboot_without_login(machine)
    q.off(reason="boot recovery")
    assert q.display_pending() is not None
    machine.t += 24 * 3600 + 1
    machine.session = "9"
    machine.volume = {"volume": 0.7, "muted": False}  # the owner has set it since
    assert q.display_pending() is None
    assert q.apply_pending_display() is True
    assert machine.volume == {"volume": 0.7, "muted": False}, "stale values never applied"
    notes = [f for f in os.listdir(q.history) if "display-expired" in f]
    assert notes, "the dropped values are kept as a note in the history"


def _helper_prof(tmp_path):
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    return make_profile(str(tmp_path), root={"helper": str(helper)})


def _swap_in_use(machine, kb):
    machine.write("/proc/meminfo", f"MemAvailable: 20000000 kB\nSwapTotal: 1000 kB\n"
                  f"SwapFree: {1000 - kb} kB\n")


def test_swap_reset_calls_the_helper_and_records_swap_use(machine, tmp_path):
    prof = _helper_prof(tmp_path)
    _swap_in_use(machine, 600)
    r = Quiet(machine, prof).swap_reset()
    assert machine.helper_calls == [["swap-reset"]]
    assert machine.sudo_timeouts[-1] >= 600, "the helper may take its full 600 s"
    assert r["ok"] is True and r["rc"] == 0 and "swap-reset: ok" in r["output"]
    assert r["before_swap_used_mib"] == pytest.approx(600 / 1024)
    assert r["after_swap_used_mib"] == 0


def test_swap_reset_reports_sudo_refusal(machine, tmp_path):
    from benchmark_ready.hostio import Result
    prof = _helper_prof(tmp_path)
    machine.sudo_result = Result(1, "", "sudo: a password is required")
    r = Quiet(machine, prof).swap_reset()
    assert r["ok"] is False and "password" in r["output"]


def test_swap_reset_without_helper_fails_closed(machine, prof):
    with pytest.raises(QuietError, match="root helper not installed"):
        Quiet(machine, prof).swap_reset()


@pytest.mark.parametrize("loaded,match", [(["m:7b"], "Ollama has a model loaded"),
                                          (None, "cannot tell whether Ollama")])
def test_swap_reset_refused_whilst_ollama_may_hold_a_model(machine, tmp_path, loaded, match):
    prof = _helper_prof(tmp_path)
    machine.ollama = loaded
    with pytest.raises(QuietError, match=match):
        Quiet(machine, prof).swap_reset()
    assert machine.helper_calls == [], "the helper is never called"


def test_swap_reset_without_ollama_configured_needs_no_ollama_check(machine, tmp_path):
    """A machine with no live Ollama (live.ollama_url empty) can still empty swap."""
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)},
                        live={"ollama_url": "", "ollama_unit": ""})
    machine.ollama = None  # nothing answers
    r = Quiet(machine, prof).swap_reset()
    assert r["ok"] is True and machine.helper_calls == [["swap-reset"]]


def test_swap_reset_with_only_an_ollama_unit_still_asks_ollama(machine, tmp_path):
    """An Ollama unit without a URL is still an Ollama that may hold a model: unknown
    counts as loaded, so the reset is refused."""
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)},
                        live={"ollama_url": "", "ollama_unit": "ollama.service"})
    with pytest.raises(QuietError, match="cannot tell whether Ollama"):
        Quiet(machine, prof).swap_reset()
    assert machine.helper_calls == []


# swappiness ---------------------------------------------------------------------------------
def test_swappiness_lowered_for_bench_mode_and_restored(machine, tmp_path):
    prof = _helper_prof(tmp_path)
    machine.write("/proc/sys/vm/swappiness", "60\n")
    q = Quiet(machine, prof)
    q.on(owner())
    q.set_swappiness("tok1", 10)
    assert machine.read("/proc/sys/vm/swappiness").strip() == "10"
    rec = next(t for t in q.state()["toggles"] if t["kind"] == "swappiness")
    assert rec["original"] == "60" and rec["state"] == "applied"
    assert any(t["kind"] == "swappiness" for t in q.status()["toggles"]), "status shows it"
    q.set_toggles("tok1", {})  # a configuration's toggles never undo the session's
    assert machine.read("/proc/sys/vm/swappiness").strip() == "10"
    q.set_swappiness("tok1", 10)  # already applied: nothing to do
    assert machine.helper_calls.count(["swappiness", "10"]) == 1
    assert q.off(token="tok1")
    assert machine.read("/proc/sys/vm/swappiness").strip() == "60"
    assert q.state() is None


def test_swappiness_restored_by_boot_recovery(machine, tmp_path):
    from benchmark_ready import supervise
    prof = _helper_prof(tmp_path)
    machine.write("/proc/sys/vm/swappiness", "60\n")
    q = Quiet(machine, prof)
    machine.unit("bench-s.service", active=True)
    q.on(lease.owner_for_unit("bench-s.service", "tokr", "s"))
    q.set_swappiness("tokr", 5)
    machine.units["bench-s.service"]["active"] = False  # the driver died
    assert supervise.recover(machine, prof) == 0
    assert machine.read("/proc/sys/vm/swappiness").strip() == "60"


def test_swappiness_fails_closed(machine, tmp_path, prof):
    q = Quiet(machine, prof)  # no helper
    q.on(owner())
    machine.write("/proc/sys/vm/swappiness", "60\n")
    with pytest.raises(QuietError, match="root helper not installed"):
        q.set_swappiness("tok1", 10)
    q.off(token="tok1")
    (tmp_path / "h").mkdir()
    q = Quiet(machine, _helper_prof(tmp_path / "h"))
    q.on(owner())
    machine.remove("/proc/sys/vm/swappiness")  # cannot record what to restore
    with pytest.raises(QuietError, match="swappiness"):
        q.set_swappiness("tok1", 10)
    assert ["swappiness", "10"] not in machine.helper_calls


def test_status_and_counts_include_stopped_only_units(machine, tmp_path):
    prof = make_profile(str(tmp_path), units={"mask_runtime": ["calendar-data.service",
                                                               "worker.service"]})
    machine.unit("worker.service", active=True)["user_config"] = True
    logs = []
    q = Quiet(machine, prof, logs.append)
    st = q.on(owner())
    status = q.status()
    assert status["units_masked"] == ["calendar-data.service"]
    assert status["units_stopped_only"] == ["worker.service"]
    assert Quiet.unit_counts(st) == {"units_masked": 1, "units_stopped_only": 1}
    assert any(m.startswith("on:") and "1 units masked, 1 stopped only" in m for m in logs)
    assert q.off(token="tok1")


def test_off_unmasks_every_unit_before_starting_any(machine, tmp_path):
    """A timer listed before its service: systemd refuses to start the timer while the
    service it triggers is still masked, so restore unmasks them all first."""
    prof = make_profile(str(tmp_path), units={"mask_runtime": ["pull.timer", "pull.service"]})
    machine.unit("pull.timer", active=True)["triggers"] = "pull.service"
    machine.unit("pull.service")
    q = Quiet(machine, prof)
    q.on(owner())
    assert machine.units["pull.service"]["runtime_mask"]
    assert not machine.units["pull.timer"]["active"]
    assert q.off(token="tok1")
    assert machine.units["pull.timer"]["active"]
    assert not machine.units["pull.service"]["runtime_mask"]
    assert not machine.units["pull.service"]["active"], "was not active: left stopped"
