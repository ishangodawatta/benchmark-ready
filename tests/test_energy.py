"""CPU (RAPL through the root helper) and GPU energy around the measured window."""
import json
import os

import pytest
from benchhost import aggregate, driver, energy
from benchhost.quiet import Quiet
from benchhost.store import read_jsonl

RANGE = 262143328850


def rapl(pkg, core, psys, pkg1=None):
    out = f"intel-rapl:0 package-0 {pkg} {RANGE}\nintel-rapl:0:0 core {core} {RANGE}\n"
    if pkg1 is not None:
        out += f"intel-rapl:2 package-1 {pkg1} {RANGE}\n"
    return out + f"intel-rapl:1 psys {psys} {RANGE}\n"


def test_parse_rapl_keeps_only_well_formed_lines():
    z = energy.parse_rapl(rapl(10, 4, 30) + "intel-rapl:9 bad\njunk line here x\n"
                          "intel-rapl:0:0:0 deep 1 2\nintel-rapl:3 name -1 5\n")
    assert sorted(z) == ["intel-rapl:0", "intel-rapl:0:0", "intel-rapl:1"]
    assert z["intel-rapl:0"] == {"name": "package-0", "uj": 10, "max_uj": RANGE}


@pytest.mark.parametrize("b,a,want", [(100, 350, 250),
                                      (RANGE - 1000, 500, 1500),  # wrapped once
                                      (5, 5, 0)])
def test_counter_delta_handles_wraparound(b, a, want):
    assert energy.delta_uj(b, a, RANGE) == want


def test_counter_delta_without_a_range_is_unknown():
    assert energy.delta_uj(500, 100, 0) is None


def test_window_sums_packages_and_keeps_subzones():
    before = {"cpu": energy.parse_rapl(rapl(1_000_000, 400_000, 3_000_000, pkg1=0)),
              "gpu_mj": 1000, "t": 10.0}
    after = {"cpu": energy.parse_rapl(rapl(21_000_000, 10_400_000, 53_000_000,
                                           pkg1=5_000_000)),
             "gpu_mj": 61000, "t": 20.0}
    w = energy.window(before, after)
    assert w["seconds"] == 10.0
    assert w["cpu_package_j"] == pytest.approx(25.0)   # 20 J + 5 J, psys not included
    assert w["cpu_package_w"] == pytest.approx(2.5)
    assert w["cpu_zones"]["intel-rapl:0:0"] == {"name": "core", "joules": 10.0}
    assert w["cpu_zones"]["intel-rapl:1"]["joules"] == 50.0
    assert w["gpu_j"] == pytest.approx(60.0) and w["gpu_w"] == pytest.approx(6.0)


def test_window_with_unavailable_readings_is_null():
    w = energy.window({"cpu": None, "gpu_mj": None, "t": 1.0},
                      {"cpu": None, "gpu_mj": None, "t": 2.0})
    assert w["cpu_package_j"] is None and w["gpu_j"] is None and w["cpu_zones"] == {}


def test_gpu_counter_going_back_is_null():
    w = energy.window({"cpu": None, "gpu_mj": 5000, "t": 1.0},
                      {"cpu": None, "gpu_mj": 100, "t": 2.0})
    assert w["gpu_j"] is None


def test_sampled_gpu_energy_from_power_draw():
    samples = [{"t": 0.0, "gpu": {"power_draw": 10.0}}, {"t": 1.0, "gpu": {"power_draw": 20.0}},
               {"t": 2.0, "gpu": {"power_draw": None}}, {"t": 3.0, "gpu": {"power_draw": 30.0}}]
    assert energy.sampled_gpu_j(samples) == pytest.approx(10.0 + 20.0 + 0 + 0)
    assert energy.sampled_gpu_j([]) is None


def test_quiet_reads_cpu_energy_through_the_helper(machine, tmp_path):
    from fakes import make_profile
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    prof = make_profile(str(tmp_path), root={"helper": str(helper)})
    machine.rapl = [rapl(1, 2, 3)]
    z = energy.read_cpu(Quiet(machine, prof))
    assert z["intel-rapl:0"]["uj"] == 1 and ["cpu-energy"] in machine.helper_calls


def test_cpu_energy_unavailable_is_none(machine, prof):
    assert energy.read_cpu(Quiet(machine, prof)) is None  # no helper installed


# Driver and aggregate --------------------------------------------------------------------------
def _helper_profile(tmp_path):
    from fakes import make_profile
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    return make_profile(str(tmp_path), root={"helper": str(helper)})


def _results(sdir):
    it = os.path.join(sdir, "iterations")
    return [json.load(open(os.path.join(it, d, "result.json"))) for d in sorted(os.listdir(it))]


def test_driver_records_energy_per_iteration_with_wraparound(machine, tmp_path):
    from test_driver import PLAN, drive, make_session, ticking
    prof = _helper_profile(tmp_path)
    # each iteration reads twice: before (near the top of the range) and after (wrapped)
    machine.rapl = [rapl(RANGE - 1_000_000, 0, 0), rapl(4_000_000, 1_000_000, 2_000_000)] * 4
    machine.gpu["total_energy_consumption"] = "1000"
    ticking(machine)
    sdir = make_session(prof, tmp_path, PLAN)
    assert drive(machine, prof, sdir) == 0
    res = [r for r in _results(sdir) if r["status"] == "clean"]
    assert res and all(r["energy"]["cpu_package_j"] == pytest.approx(5.0) for r in res)
    assert all(r["energy"]["gpu_j"] == 0 for r in res)
    calls = [c for c in machine.helper_calls if c == ["cpu-energy"]]
    assert len(calls) == 2 * len(_results(sdir)), "start and end only, never at 1 Hz"


def test_driver_energy_unavailable_is_null_not_failure(machine, prof, tmp_path):
    from test_driver import PLAN, drive, make_session, ticking
    ticking(machine)
    sdir = make_session(prof, tmp_path, PLAN)
    assert drive(machine, prof, sdir) == 0
    res = _results(sdir)
    assert all(r["status"] == "clean" for r in res)
    assert all(r["energy"]["cpu_package_j"] is None for r in res)


def test_require_cpu_energy_fails_closed(machine, prof, tmp_path):
    from test_driver import PLAN, drive, make_session, ticking
    ticking(machine)
    plan = PLAN.replace("retry_cap = 1", "retry_cap = 1\nrequire_cpu_energy = true")
    sdir = make_session(prof, tmp_path, plan)
    assert drive(machine, prof, sdir) == 1
    recs = read_jsonl(os.path.join(sdir, "journal.jsonl"))
    assert any(r["kind"] == "aborted" and "CPU energy" in r["error"] for r in recs)
    assert not any(r["kind"] == "start" for r in recs)


def test_require_cpu_energy_lost_mid_session_fails_iteration(machine, tmp_path):
    from test_driver import PLAN, drive, make_session, ticking
    prof = _helper_profile(tmp_path)
    machine.rapl = [rapl(1, 1, 1)]
    ticking(machine)
    plan = PLAN.replace("retry_cap = 1", "retry_cap = 1\nrequire_cpu_energy = true")
    sdir = make_session(prof, tmp_path, plan)
    real = driver.energy.read_cpu
    n = {"i": 0}

    def flaky(q):
        n["i"] += 1
        return None if n["i"] == 3 else real(q)
    driver.energy.read_cpu = flaky
    try:
        assert drive(machine, prof, sdir) == 0
    finally:
        driver.energy.read_cpu = real
    res = _results(sdir)
    assert any(r["status"] == "failed" and "CPU energy" in r["reasons"][0] for r in res)


def test_aggregate_energy_per_token_and_request():
    res = {"metrics": {"gen_tps": [50.0]},
           "requests": [{"predicted_n": 128}, {"predicted_n": 128}],
           "energy": {"cpu_package_j": 25.6, "cpu_package_w": 12.0, "gpu_j": 51.2,
                      "gpu_w": 30.0, "gpu_j_sampled": 50.0}}
    f = aggregate.per_launch(res)
    assert f["cpu_j_per_token"] == pytest.approx(0.1)
    assert f["gpu_j_per_token"] == pytest.approx(0.2)
    assert f["cpu_j_per_request"] == pytest.approx(12.8)
    assert f["gpu_j_per_request"] == pytest.approx(25.6)
    assert f["gpu_sampled_j_per_token"] == pytest.approx(50.0 / 256)
    assert f["cpu_package_w"] == 12.0


def test_aggregate_energy_null_leaves_figures_out():
    f = aggregate.per_launch({"metrics": {}, "requests": [{"predicted_n": 1}],
                              "energy": {"cpu_package_j": None, "gpu_j": None}})
    assert not any("_j_" in k for k in f)
