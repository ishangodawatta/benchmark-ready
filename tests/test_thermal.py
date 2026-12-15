import pytest
from benchhost import thermal


def series(n, step, cpu, gpu, fan=2000.0, t0=0.0):
    return [{"t": t0 + i * step, "cpu": cpu(i), "gpu": gpu(i), "fan": fan} for i in range(n)]


def test_slope():
    assert thermal.slope_per_min([0, 60, 120], [1, 2, 3]) == pytest.approx(1.0)
    assert thermal.slope_per_min([0, 1], [1, 2]) is None


def test_flat_baseline_valid(prof):
    s = series(121, 5, lambda i: 55 + (i % 3) * 0.5, lambda i: 45.0)
    b = thermal.evaluate_baseline(s, prof)
    assert b["valid"], b["reasons"]
    assert b["cpu"] == pytest.approx(55.5) and b["gpu"] == 45.0


def test_still_cooling_baseline_invalid(prof):
    s = series(121, 5, lambda i: 70 - i * 0.1, lambda i: 50 - i * 0.05)
    b = thermal.evaluate_baseline(s, prof)
    assert not b["valid"] and any("not flat" in r for r in b["reasons"])


def test_short_baseline_invalid(prof):
    s = series(30, 5, lambda i: 55.0, lambda i: 45.0)
    assert not thermal.evaluate_baseline(s, prof)["valid"]


def test_missing_samples_invalidate_baseline(prof):
    s = series(121, 5, lambda i: None if i == 50 else 55.0, lambda i: 45.0)
    b = thermal.evaluate_baseline(s, prof)
    assert not b["valid"] and any("missing cpu" in r for r in b["reasons"])


BASE = {"cpu": 55.0, "gpu": 45.0, "fan": 2000.0}


def feed(cd, samples):
    return [cd.feed(s) for s in samples]


def test_cooldown_needs_consecutive_passes_and_full_window(prof):
    cd = thermal.Cooldown(BASE, prof)
    out = feed(cd, series(20, 5, lambda i: 56.0, lambda i: 46.0))
    first_cool = out.index("cool")
    # window must be at least half filled (30 s) and then 3 passes
    assert first_cool * 5 >= 30 and out[first_cool - 1] == "warm"


def test_cooldown_never_cool_on_missing_values(prof):
    cd = thermal.Cooldown(BASE, prof)
    out = feed(cd, series(30, 5, lambda i: None, lambda i: 40.0))
    assert "cool" not in out
    assert out[-1] == "sensor-missing"


def test_missing_fan_is_not_cool(prof):
    cd = thermal.Cooldown(BASE, prof)
    s = series(30, 5, lambda i: 50.0, lambda i: 40.0, fan=None)
    assert "cool" not in feed(cd, s)


def test_missing_resets_consecutive(prof):
    cd = thermal.Cooldown(BASE, prof)
    s = series(10, 5, lambda i: 50.0, lambda i: 45.0)
    out = feed(cd, s)
    assert out[-1] == "cool"
    assert cd.feed({"t": 50, "cpu": None, "gpu": 45.0, "fan": 2000.0}) == "warm"
    assert cd.passes == 0


def test_hot_cpu_median_blocks(prof):
    cd = thermal.Cooldown(BASE, prof)
    out = feed(cd, series(30, 5, lambda i: 61.0 if i % 2 else 57.0, lambda i: 45.0))
    # median of alternating 57/61 is 59 > 55 + 3
    assert "cool" not in out


def test_gpu_still_falling_blocks(prof):
    cd = thermal.Cooldown(BASE, prof)
    out = feed(cd, series(30, 5, lambda i: 55.0, lambda i: 48.0 - i * 0.1))
    assert "cool" not in out  # -1.2 C/min is still falling


def test_cooldown_loop_times_out_not_cool(machine, prof):
    machine.cpu_temp = 80.0
    machine.sync_sensors()
    r = thermal.cooldown(machine, prof, BASE, None)
    assert r["result"] == "timeout"


def test_cooldown_loop_fails_closed_without_sensor(machine, prof):
    machine.cpu_temp = None
    machine.sync_sensors()
    r = thermal.cooldown(machine, prof, BASE, None)
    assert r["result"] == "sensor-missing"


def test_cooldown_loop_honours_min_gap(machine, prof):
    r = thermal.cooldown(machine, prof, {"cpu": 50.0, "gpu": 45.0, "fan": 2100.0},
                         last_end=machine.now())
    assert r["result"] == "cool" and r["waited_s"] >= prof["thermal"]["min_gap_s"]


def test_baseline_loop_and_usable(machine, prof, tmp_path):
    path = str(tmp_path / "b.json")
    rec = thermal.baseline(machine, prof, path)
    assert rec["valid"], rec["reasons"]
    b, why = thermal.usable_baseline(machine, prof, path)
    assert b is not None, why
    machine.t += prof["thermal"]["baseline_max_age_s"] + 1
    assert thermal.usable_baseline(machine, prof, path)[0] is None
    machine.t -= prof["thermal"]["baseline_max_age_s"] + 1
    machine.write("/proc/sys/kernel/random/boot_id", "other\n")
    assert "another boot" in thermal.usable_baseline(machine, prof, path)[1]
