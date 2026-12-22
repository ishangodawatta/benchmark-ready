"""CPU (RAPL through the root helper) and GPU energy around the measured window."""
import json
import os

import pytest
from benchmark_ready import aggregate, driver, energy
from benchmark_ready.quiet import Quiet
from benchmark_ready.store import read_jsonl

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


def _p(mono, w, t=None):
    return {"mono": mono, "t": 1e9 + mono if t is None else t, "gpu": {"power_draw": w}}


# 10 W per second ramp, sampled at 0.5, 1.5, 2.5, 3.5 (monotonic clock)
RAMP = [_p(0.5, 10.0), _p(1.5, 20.0), _p(2.5, 30.0), _p(3.5, 40.0)]


def test_sampled_gpu_energy_is_clipped_and_interpolated_at_both_edges():
    # power at 1.0 is 15 W and at 3.0 is 35 W: 8.75 + 25 + 16.25 J
    assert energy.sampled_gpu_j(RAMP, 1.0, 3.0) == pytest.approx(50.0)
    # samples just inside the window: the edges are still interpolated, not truncated
    assert energy.sampled_gpu_j(RAMP, 1.5, 2.5) == pytest.approx(25.0)


def test_sampled_gpu_energy_includes_the_final_interval():
    # past the last sample the last reading is held: 8.75 + 25 + 35 + 20 J
    assert energy.sampled_gpu_j(RAMP, 1.0, 4.0) == pytest.approx(88.75)
    # before the first sample the first reading is held
    assert energy.sampled_gpu_j(RAMP, 0.0, 0.5) == pytest.approx(5.0)


def test_sampled_gpu_energy_uses_the_monotonic_clock_only():
    jumped = [_p(0.5, 10.0, t=5.0), _p(1.5, 20.0, t=-100.0), _p(2.5, 30.0, t=9e9)]
    assert energy.sampled_gpu_j(jumped, 1.0, 2.0) == pytest.approx(20.0)
    no_mono = [{"t": 1.0, "gpu": {"power_draw": 10.0}}, {"t": 2.0, "gpu": {"power_draw": 10.0}}]
    assert energy.sampled_gpu_j(no_mono, 1.0, 2.0) is None, "never mixes clocks"


def test_sampled_gpu_energy_skips_missing_readings():
    gap = [_p(0.0, 10.0), _p(1.0, None), _p(2.0, 30.0)]
    assert energy.sampled_gpu_j(gap, 0.0, 2.0) == pytest.approx(40.0)
    assert energy.sampled_gpu_j([], 0.0, 1.0) is None
    assert energy.sampled_gpu_j([_p(0.0, None)], 0.0, 1.0) is None
    assert energy.sampled_gpu_j(RAMP, 2.0, 1.0) is None


def test_sampled_gpu_energy_split_by_request_phase():
    samples = [_p(float(t), 10.0 * t) for t in range(0, 25)]
    # generation ends at t_end and lasts predicted_ms; prompt processing comes just before
    reqs = [{"prompt_ms": 3000.0, "predicted_ms": 2000.0, "t_end": 10.0},
            {"prompt_ms": 3000.0, "predicted_ms": 2000.0, "t_end": 20.0}]
    ph = energy.sampled_gpu_phases(samples, reqs)
    # integral of 10 t: prompt over [5, 8] and [15, 18], generation over [8, 10] and [18, 20]
    assert ph["prompt_j"] == pytest.approx(195.0 + 495.0)
    assert ph["generated_j"] == pytest.approx(180.0 + 380.0)


def test_sampled_gpu_phases_need_timings_for_every_request():
    samples = [_p(0.0, 10.0), _p(5.0, 10.0)]
    assert energy.sampled_gpu_phases(samples, []) is None
    assert energy.sampled_gpu_phases(samples, [{"prompt_ms": 1.0, "predicted_ms": 1.0}]) is None
    assert energy.sampled_gpu_phases([], [{"prompt_ms": 1.0, "predicted_ms": 1.0,
                                           "t_end": 1.0}]) is None


def test_window_warns_when_subzones_exceed_the_package():
    b = {"cpu": energy.parse_rapl(f"intel-rapl:0 package-0 0 {RANGE}\n"
                                  f"intel-rapl:0:0 core 0 {RANGE}\n"
                                  f"intel-rapl:0:1 uncore 0 {RANGE}\n"), "gpu_mj": None, "t": 0.0}
    a = {"cpu": energy.parse_rapl(f"intel-rapl:0 package-0 5000000 {RANGE}\n"
                                  f"intel-rapl:0:0 core 4000000 {RANGE}\n"
                                  f"intel-rapl:0:1 uncore 2000000 {RANGE}\n"), "gpu_mj": None,
         "t": 1.0}
    w = energy.window(b, a)
    assert "intel-rapl:0" in w["cpu_warning"]
    a["cpu"]["intel-rapl:0:1"]["uj"] = 1000000
    assert "cpu_warning" not in energy.window(b, a)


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
    # the sampled estimate covers exactly the window between the two readings
    for d in sorted(os.listdir(os.path.join(sdir, "iterations"))):
        r = json.load(open(os.path.join(sdir, "iterations", d, "result.json")))
        if r["status"] != "clean":
            continue
        s = read_jsonl(os.path.join(sdir, "iterations", d, "samples.jsonl"))
        e = r["energy"]
        assert e["t_end"] - e["t_start"] == pytest.approx(e["seconds"], abs=1e-3)
        assert e["gpu_j_sampled"] == energy.sampled_gpu_j(s, e["t_start"], e["t_end"])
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


def test_aggregate_energy_per_request_and_per_phase_token():
    req = {"prompt_n": 1000, "predicted_n": 128}
    res = {"metrics": {"gen_tps": [50.0]}, "requests": [req, req],
           "energy": {"cpu_package_j": 25.6, "cpu_package_w": 12.0, "gpu_j": 51.2,
                      "gpu_w": 30.0, "gpu_j_sampled": 50.0,
                      "gpu_sampled_phase_j": {"prompt_j": 40.0, "generated_j": 8.0}}}
    f = aggregate.per_launch(res)
    assert f["cpu_j_per_request"] == pytest.approx(12.8)
    assert f["gpu_j_per_request"] == pytest.approx(25.6)
    assert f["gpu_sampled_j_per_request"] == pytest.approx(25.0)
    # the per-request figures carry the token counts they cover
    assert f["prompt_tokens_per_request"] == 1000
    assert f["generated_tokens_per_request"] == 128
    assert f["gpu_sampled_j_per_prompt_token"] == pytest.approx(40.0 / 2000)
    assert f["gpu_sampled_j_per_generated_token"] == pytest.approx(8.0 / 256)
    # the whole window is never charged to the generated tokens alone
    assert not {"cpu_j_per_token", "gpu_j_per_token", "gpu_sampled_j_per_token"} & set(f)
    assert f["cpu_package_w"] == 12.0


def test_aggregate_energy_null_leaves_figures_out():
    f = aggregate.per_launch({"metrics": {}, "requests": [{"predicted_n": 1}],
                              "energy": {"cpu_package_j": None, "gpu_j": None}})
    assert not any("_j_" in k for k in f)
