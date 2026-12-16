import json
import os

import pytest
from benchhost import aggregate
from benchhost.journal import Journal, initial_order
from benchhost.store import write_json_new


def _session(tmp_path):
    sdir = tmp_path / "20260101T000000Z-x"
    (sdir / "iterations").mkdir(parents=True)
    j = Journal(str(sdir / "journal.jsonl"))
    j.append("session", order=initial_order([(1, "a"), (2, "a"), (3, "a"), (1, "b")]),
             seed=9, design="rcb")
    j.append("manifest", purpose="measure", software={"kernel": "6.1", "harness": {
        "commit": "abc", "dirty": False}}, platform={"cpu_model": "Fake CPU"},
        gpu={"name": "Fake GPU"}, quiet={"containers_stopped": 3, "units_masked": 2,
                                          "containers": ["secret-name"]},
        live_services=["x", "y"], plan_sha256="p")
    vals = {1: [10.0, 12.0, 11.0], 2: [20.0, 20.0, 20.0], 3: [30.0, 31.0, 29.0],
            4: [99.0]}
    status = {1: "clean", 2: "contaminated", 3: "clean", 4: "clean"}
    for slot, v in vals.items():
        d = f"slot{slot:03d}-0001"
        os.mkdir(sdir / "iterations" / d)
        write_json_new(str(sdir / "iterations" / d / "result.json"), {
            "slot": {"slot": slot, "round": slot}, "status": status[slot], "workload": "x",
            "toggles": {}, "params": {"model": "/home/someone/m.gguf", "reps": 3},
            "metrics": {"gen_tps": v}, "launch": {"reload_first_token_s": slot * 1.0},
            "identity": {"workload": "llama-server", "model": [{
                "repo": "org/r", "commit": "c", "relative": "m.gguf", "sha256": "s",
                "size": 1, "file": "m.gguf"}], "flags": ["-ngl", "99"],
                "server_version": f"version: 1 (abc)\nbuilt in {os.path.expanduser('~')}"}})
        j.append("end", slot=slot, status=status[slot], dir=d)
    j.append("session-end")
    return str(sdir)


def test_unclean_iterations_excluded_and_counted(tmp_path):
    agg = aggregate.collect(_session(tmp_path))
    a = agg["configs"]["a"]
    assert a["excluded"] == {"contaminated": 1}
    f = a["figures"]["gen_tps"]
    assert f["n"] == 2 and f["values"] == [11.0, 30.0]  # per-launch medians
    assert f["mean"] == pytest.approx(20.5) and f["min"] == 11.0 and f["max"] == 30.0
    assert a["figures"]["reload_first_token_s"]["values"] == [1.0, 3.0]
    assert agg["configs"]["b"]["figures"]["gen_tps"]["sd"] is None


def test_public_output_sanitised(tmp_path):
    sdir = _session(tmp_path)
    out = aggregate.write(sdir)
    pub = open(os.path.join(out, "public.json")).read()
    assert "secret-name" not in pub and os.path.expanduser("~") not in pub
    assert "/home/" not in pub
    d = json.loads(pub)
    assert d["quiet"]["background_containers_stopped"] == 3
    assert d["configs"]["a"]["params"] == {"reps": 3}
    assert d["configs"]["a"]["identity"]["model"][0]["sha256"] == "s"
    # config a lost a repeat to contamination and b ran once of a planned one: a has 2 of 3
    assert d["publishable"] is False
    assert d["not_publishable_because"] == ["a: 2 clean of 3 planned"]
    # private keeps everything; a second aggregation never overwrites the first
    out2 = aggregate.write(sdir)
    assert out2 != out and os.path.exists(os.path.join(out, "private.json"))


def test_leak_check():
    with pytest.raises(aggregate.LeakError):
        aggregate.leak_check("path " + os.path.expanduser("~") + "/x")


def _all_clean(tmp_path, dirty=False):
    sdir = tmp_path / "20260101T000000Z-y"
    (sdir / "iterations").mkdir(parents=True)
    j = Journal(str(sdir / "journal.jsonl"))
    j.append("session", order=initial_order([(1, "a"), (2, "a"), (3, "a")]), seed=1,
             design="rcb")
    j.append("manifest", purpose="measure", software={"harness": {"commit": "abc",
                                                                   "dirty": dirty}})
    for slot in (1, 2, 3):
        d = f"slot{slot:03d}-0001"
        os.mkdir(sdir / "iterations" / d)
        write_json_new(str(sdir / "iterations" / d / "result.json"), {
            "slot": {"slot": slot, "round": slot}, "status": "clean", "workload": "x",
            "toggles": {}, "params": {}, "metrics": {"gen_tps": [float(slot)]}})
        j.append("end", slot=slot, status="clean", dir=d)
    j.append("session-end")
    return str(sdir)


def test_publishable_when_every_repeat_clean_and_harness_committed(tmp_path):
    agg = aggregate.collect(_all_clean(tmp_path))
    assert aggregate.public(agg, "measure")["publishable"] is True


def test_dirty_harness_not_publishable(tmp_path):
    agg = aggregate.collect(_all_clean(tmp_path, dirty=True))
    p = aggregate.public(agg, "measure")
    assert p["publishable"] is False
    assert p["not_publishable_because"] == ["harness had uncommitted changes"]


def test_test_purpose_not_publishable(tmp_path):
    agg = aggregate.collect(_all_clean(tmp_path))
    assert aggregate.public(agg, "test")["publishable"] is False


def test_sw_power_cap_fraction_published(tmp_path):
    sdir = _all_clean(tmp_path)
    for d in sorted(os.listdir(os.path.join(sdir, "iterations"))):
        f = os.path.join(sdir, "iterations", d, "result.json")
        r = json.load(open(f))
        r["window"] = {"sw_power_cap_fraction": 0.5}
        os.chmod(f, 0o600)
        with open(f, "w") as fh:
            json.dump(r, fh)
    agg = aggregate.collect(sdir)
    fig = aggregate.public(agg, "measure")["configs"]["a"]["figures"]
    assert fig["sw_power_cap_fraction"]["mean"] == 0.5


def test_public_summary_carries_energy_figures(tmp_path):
    sdir = _all_clean(tmp_path)
    for d in sorted(os.listdir(os.path.join(sdir, "iterations"))):
        f = os.path.join(sdir, "iterations", d, "result.json")
        r = json.load(open(f))
        r["requests"] = [{"prompt_n": 900, "predicted_n": 100}]
        r["energy"] = {"cpu_package_j": 10.0, "gpu_j": None}
        with open(f, "w") as fh:
            json.dump(r, fh)
    pub = aggregate.public(aggregate.collect(sdir), "measure")
    fig = pub["configs"]["a"]["figures"]
    assert fig["cpu_j_per_request"]["mean"] == pytest.approx(10.0)
    assert fig["prompt_tokens_per_request"]["mean"] == 900
    assert fig["generated_tokens_per_request"]["mean"] == 100
    assert "cpu_j_per_token" not in fig
