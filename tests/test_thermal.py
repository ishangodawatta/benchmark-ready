import pytest
from benchmark_ready import thermal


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


# Flatness on noisy sensors ------------------------------------------------------------------
def _noisy(rate_per_min, seed, settle=0.0, spiky=False):
    """121 samples, 5 s apart (600 s), CPU in whole degrees as the sensor reports it: noise
    of +-3 C between samples (or rare spikes), an optional fall of `settle` C over the
    first two minutes, and a steady trend."""
    import random
    rng = random.Random(seed)

    def cpu(i):
        t = i * 5
        v = 53 + rate_per_min * t / 60 + settle * max(0.0, 1 - t / 120)
        v += rng.choice([0] * 8 + [3, -2]) if spiky else rng.uniform(-3, 3)
        return float(round(v))
    return series(121, 5, cpu, lambda i: 45.0)


def test_noisy_flat_baselines_are_valid(prof):
    """+-3 C of jitter on a flat package: the old least-squares fit over the last third
    rejected about 29% of such baselines; the median slope plus the late-rise guard about
    2.4% (measured over 1000 seeds), each costing one more baseline."""
    bad = [seed for seed in range(400)
           if not thermal.evaluate_baseline(_noisy(0.0, seed), prof)["valid"]]
    assert len(bad) <= 16, bad


@pytest.mark.parametrize("seed", range(25))
def test_spiky_flat_baseline_is_valid(prof, seed):
    b = thermal.evaluate_baseline(_noisy(0.0, seed, spiky=True), prof)
    assert b["valid"], b["reasons"]


def test_settling_in_the_first_third_is_allowed(prof):
    # 8 C falling over the first two minutes, then flat with +-2 C of jitter
    s = series(121, 5, lambda i: 53 + 8 * max(0.0, 1 - i * 5 / 120) + (2, -2, 0)[i % 3],
               lambda i: 45.0)
    b = thermal.evaluate_baseline(s, prof)
    assert b["valid"], b["reasons"]


@pytest.mark.parametrize("seed", range(25))
def test_noisy_rising_baseline_is_invalid(prof, seed):
    b = thermal.evaluate_baseline(_noisy(1.0, seed), prof)
    assert not b["valid"] and any("cpu not flat" in r for r in b["reasons"])


def test_steady_rise_above_the_limit_is_invalid(prof):
    # 0.5 C/min without noise: 5 C over the window, well within any single sample's noise
    s = series(121, 5, lambda i: 50 + i * 5 * 0.5 / 60, lambda i: 45.0)
    b = thermal.evaluate_baseline(s, prof)
    assert not b["valid"] and b["cpu_slope_per_min"] == pytest.approx(0.5, abs=0.01)


def test_gpu_rising_is_invalid_too(prof):
    s = series(121, 5, lambda i: 53.0, lambda i: 40 + i * 5 / 60)
    b = thermal.evaluate_baseline(s, prof)
    assert not b["valid"] and any("gpu not flat" in r for r in b["reasons"])


def test_theil_sen_ignores_a_spike():
    ts = [i * 5.0 for i in range(40)]
    vs = [50.0] * 40
    vs[39] = 90.0  # one wild reading at the end would tip a least-squares fit
    assert thermal.robust_slope_per_min(ts, vs) == 0.0
    assert thermal.slope_per_min(ts, vs) > 0.3


def test_usable_baseline_belongs_to_the_session(machine, prof, tmp_path):
    path = str(tmp_path / "b.json")
    thermal.baseline(machine, prof, path, session="s1")
    assert thermal.usable_baseline(machine, prof, path, session="s1")[0] is not None
    b, why = thermal.usable_baseline(machine, prof, path, session="s2")
    assert b is None and "another session" in why


# Late-onset rise -----------------------------------------------------------------------------
def _late(rise_c, over_s, n=121, step=5, base=45.0, jitter=lambda i: 0.0):
    """Flat in whole degrees, then rising by `rise_c` over the last `over_s` seconds."""
    end = (n - 1) * step

    def v(i):
        return float(round(base + jitter(i) + rise_c * max(0.0, i * step - (end - over_s))
                           / over_s))
    return v


@pytest.mark.parametrize("rise_c,over_s", [(6, 110), (3, 100), (4, 120)])
def test_late_gpu_rise_is_invalid(prof, rise_c, over_s):
    s = series(121, 5, lambda i: 53.0, _late(rise_c, over_s))
    b = thermal.evaluate_baseline(s, prof)
    assert not b["valid"] and any("gpu rose at the end" in r for r in b["reasons"]), b


def test_late_cpu_rise_under_jitter_is_invalid(prof):
    cpu = _late(2, 120, base=53.0, jitter=lambda i: (2, -2, 0)[i % 3])
    b = thermal.evaluate_baseline(series(121, 5, cpu, lambda i: 45.0), prof)
    assert not b["valid"] and any("cpu rose at the end" in r for r in b["reasons"]), b


def test_late_cpu_rise_under_random_jitter_is_mostly_invalid(prof):
    """+-2 C of random jitter with a 2 C rise over the last 2 minutes is a small signal:
    about 83% are caught (the rest are within the noise)."""
    import random
    caught = 0
    for seed in range(100):
        rng = random.Random(seed)
        cpu = _late(2, 120, base=53.0, jitter=lambda i: rng.uniform(-2, 2))
        caught += not thermal.evaluate_baseline(series(121, 5, cpu, lambda i: 45.0),
                                                prof)["valid"]
    assert caught >= 70, caught


def test_late_fall_is_invalid_too(prof):
    s = series(121, 5, lambda i: 53.0, _late(-3, 100))
    assert not thermal.evaluate_baseline(s, prof)["valid"]
