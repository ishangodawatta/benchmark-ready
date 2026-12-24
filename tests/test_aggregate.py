import json
import os

import pytest
from benchmark_ready import aggregate
from benchmark_ready.journal import Journal, initial_order
from benchmark_ready.store import write_json_new


HOME = os.path.expanduser("~")


def full_identity(**over):
    ident = {
        "workload": "llama-server",
        "model": [{"repo": "org/r", "commit": "c", "relative": "m.gguf", "sha256": "ab" * 32,
                   "sha256_method": "hf-cache-link", "size": 1, "file": "m.gguf"}],
        "flags": ["-ngl", "99"],
        "server_version": f"version: 1 (abc)\nbuilt in {HOME}",
        "binary": f"{HOME}/llama/bin/llama-server", "binary_sha256": "cd" * 32,
        "env": {"LD_LIBRARY_PATH": f"{HOME}/llama/lib"},
        "build_options": {"GGML_CUDA": "ON", "GGML_CUDA_FA": "ON",
                          "CMAKE_CUDA_ARCHITECTURES": "89", "CMAKE_BUILD_TYPE": "Release",
                          "GGML_CCACHE_PATH": f"{HOME}/bin/ccache", "LLAMA_CURL": "OFF"},
        "cuda_build": True,
        "cuda_libs": {"libcudart.so.12": "libcudart.so.12.4.127",
                      "libcublas.so.12": "libcublas.so.12.4.5.8"},
        "cuda_lib_paths": {"libcudart.so.12": f"{HOME}/llama/lib/libcudart.so.12.4.127"},
        "sampling": {"temperature": 0, "seed": 1}}
    ident.update(over)
    return ident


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
    j.append("baseline", cpu=50.0, gpu=45.0, at="t", session=sdir.name)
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
            "identity": full_identity()})
        j.append("end", slot=slot, status=status[slot], dir=d)
    j.append("session-end")
    return str(sdir)


def test_swap_checks_and_resets_counted(tmp_path):
    sdir = _session(tmp_path)
    j = Journal(os.path.join(sdir, "journal.jsonl"))
    j.append("manifest", purpose="measure", swap_reset={"ok": True})
    j.append("swap-check", slot=1, trigger="first-slot", swap_used_mib=0)
    j.append("swap-reset", slot=2, trigger="swap-moved", ok=True)
    j.append("swap-reset", round=2, ok=True, before_swap_total_mib=8, after_swap_total_mib=0)
    j.append("swap-reset", slot=3, trigger="retry", ok=False, refused=True)
    agg = aggregate.collect(sdir)
    want = {"checks": 1, "resets": 4, "failed_resets": 2}
    assert agg["swap"] == want
    pub = aggregate.public(agg, "measure")
    assert pub["swap"] == want
    assert "Swap: 1 checks, 4 resets, 2 failed." in aggregate.markdown(pub)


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
    ident = d["configs"]["a"]["identity"]
    assert ident["model"][0]["sha256"] == "ab" * 32
    assert ident["model"][0]["sha256_method"] == "hf-cache-link"
    # enough to tell two CUDA builds apart, and no paths
    assert ident["binary_sha256"] == "cd" * 32
    assert ident["cuda_libs"] == {"libcudart.so.12": "libcudart.so.12.4.127",
                                  "libcublas.so.12": "libcublas.so.12.4.5.8"}
    assert ident["build_options"] == {"GGML_CUDA": "ON", "GGML_CUDA_FA": "ON",
                                      "CMAKE_CUDA_ARCHITECTURES": "89"}
    assert ident["cuda_build"] is True
    for private in ("binary", "env", "cuda_lib_paths"):
        assert private not in ident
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
    j.append("baseline", cpu=50.0, gpu=45.0, fan=2000.0, at="2026-01-01T00:10:00+0000",
             session=sdir.name)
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


def test_throttle_fractions_published(tmp_path):
    sdir = _all_clean(tmp_path)
    for d in sorted(os.listdir(os.path.join(sdir, "iterations"))):
        f = os.path.join(sdir, "iterations", d, "result.json")
        r = json.load(open(f))
        r["window"] = {"throttle_fractions": {"sw-thermal-slowdown": 0.25,
                                              "hw-slowdown": 0.0}}
        os.chmod(f, 0o600)
        with open(f, "w") as fh:
            json.dump(r, fh)
    agg = aggregate.collect(sdir)
    fig = aggregate.public(agg, "measure")["configs"]["a"]["figures"]
    assert fig["sw_thermal_slowdown_fraction"]["mean"] == 0.25
    assert fig["hw_slowdown_fraction"]["mean"] == 0.0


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


def _llama_clean(tmp_path, idents):
    """A complete llama-server session whose three clean launches have these identities."""
    sdir = _all_clean(tmp_path)
    for d, ident in zip(sorted(os.listdir(os.path.join(sdir, "iterations"))), idents):
        f = os.path.join(sdir, "iterations", d, "result.json")
        r = json.load(open(f))
        r["workload"] = "llama-server"
        r["identity"] = ident
        with open(f, "w") as fh:
            json.dump(r, fh)
    return sdir


def test_complete_identity_is_publishable(tmp_path):
    pub = aggregate.public(aggregate.collect(_llama_clean(tmp_path, [full_identity()] * 3)),
                           "measure")
    assert pub["publishable"] is True, pub["not_publishable_because"]


@pytest.mark.parametrize("ident,why", [
    (None, "no identity"),
    (full_identity(model=[{"file": "m.gguf", "sha256": None, "sha256_method": None}]),
     "m.gguf sha256 missing or of unknown method"),
    (full_identity(model=[{"file": "m.gguf", "sha256": "ab" * 32}]),
     "m.gguf sha256 missing or of unknown method"),
    (full_identity(model=[]), "no model"),
    (full_identity(binary_sha256=None), "binary sha256"),
    (full_identity(cuda_libs={}), "CUDA libraries"),
    (full_identity(cuda_build=None), "CUDA build unknown"),
])
def test_incomplete_identity_is_not_publishable(tmp_path, ident, why):
    pub = aggregate.public(aggregate.collect(_llama_clean(tmp_path, [ident] * 3)), "measure")
    assert pub["publishable"] is False
    assert any(why in w for w in pub["not_publishable_because"]), pub["not_publishable_because"]


def test_cpu_build_needs_no_cuda_libraries(tmp_path):
    ident = full_identity(cuda_build=False, cuda_libs={}, build_options={"GGML_CUDA": "OFF"})
    pub = aggregate.public(aggregate.collect(_llama_clean(tmp_path, [ident] * 3)), "measure")
    assert pub["publishable"] is True, pub["not_publishable_because"]


def test_identity_changing_between_launches_is_not_publishable(tmp_path):
    other = full_identity(binary_sha256="ef" * 32)
    pub = aggregate.public(aggregate.collect(
        _llama_clean(tmp_path, [full_identity(), other, full_identity()])), "measure")
    assert pub["publishable"] is False
    assert any("identity changed" in w for w in pub["not_publishable_because"])


def test_baseline_provenance_published_and_required(tmp_path):
    sdir = _all_clean(tmp_path)
    pub = aggregate.public(aggregate.collect(sdir), "measure")
    assert pub["baselines"] == [{"at": "2026-01-01T00:10:00+0000", "cpu": 50.0, "gpu": 45.0,
                                 "own_session": True}]
    Journal(os.path.join(sdir, "journal.jsonl")).append(
        "baseline", cpu=49.0, gpu=45.0, at="x", session="an-earlier-session")
    pub = aggregate.public(aggregate.collect(sdir), "measure")
    assert pub["publishable"] is False
    assert "a baseline was not measured by this session" in pub["not_publishable_because"]


def test_measure_session_without_a_baseline_is_not_publishable(tmp_path):
    sdir = tmp_path / "s"
    (sdir / "iterations").mkdir(parents=True)
    j = Journal(str(sdir / "journal.jsonl"))
    j.append("session", order=[], seed=1, design="rcb")
    j.append("manifest", purpose="measure", software={"harness": {"commit": "a",
                                                                   "dirty": False}})
    j.append("session-end")
    pub = aggregate.public(aggregate.collect(str(sdir)), "measure")
    assert "no baseline recorded" in pub["not_publishable_because"]


def test_enforced_power_limit_published(tmp_path):
    sdir = _all_clean(tmp_path)
    Journal(os.path.join(sdir, "journal.jsonl")).append(
        "manifest", purpose="measure", software={"harness": {"commit": "a", "dirty": False}},
        gpu={"name": "Fake GPU", "power_limit": None, "enforced_power_limit": 35.0})
    pub = aggregate.public(aggregate.collect(sdir), "measure")
    assert pub["gpu"]["enforced_power_limit"] == 35.0


def test_launch_context_published(tmp_path):
    """Each figure's context: tokens in the prompt, the foreign CPU rate it was judged
    clean at, and the request seed."""
    res = {"launch": {"prompt_n": 700}, "measure_s": 20.0,
           "window": {"foreign_cpu_s": 0.4}, "metrics": {"gen_tps": [1.0]}}
    v = aggregate.per_launch(res)
    assert v["prompt_n"] == 700 and v["foreign_cpu_rate"] == pytest.approx(0.02)
    sdir = _llama_clean(tmp_path, [full_identity()] * 3)
    pub = aggregate.public(aggregate.collect(sdir), "measure")
    assert pub["configs"]["a"]["identity"]["sampling"]["seed"] == 1


def test_public_quiet_counts_stopped_only_units(tmp_path):
    sdir = _all_clean(tmp_path)
    Journal(os.path.join(sdir, "journal.jsonl")).append(
        "manifest", purpose="measure", software={"harness": {"commit": "a", "dirty": False}},
        quiet={"containers_stopped": 2, "units_masked": 3, "units_stopped_only": 1})
    q = aggregate.public(aggregate.collect(sdir), "measure")["quiet"]
    assert q["background_units_masked"] == 3 and q["background_units_stopped_only"] == 1


def test_public_wording_never_claims_a_byte_verified_hash(tmp_path):
    ident = full_identity(model=[{"file": "m.gguf", "sha256": None, "sha256_method": None}])
    agg = aggregate.collect(_llama_clean(tmp_path, [ident] * 3))
    text = json.dumps(aggregate.public(agg, "measure")) + aggregate.markdown(agg)
    assert "verified" not in text


def test_log_verbosity_published_and_in_the_fingerprint(tmp_path):
    loud = full_identity(log_verbosity=4)
    pub = aggregate.public(aggregate.collect(_llama_clean(tmp_path / "a", [loud] * 3)),
                           "measure")
    assert pub["configs"]["a"]["identity"]["log_verbosity"] == 4
    pub = aggregate.public(aggregate.collect(
        _llama_clean(tmp_path / "b", [full_identity(), loud, full_identity()])), "measure")
    assert any("identity changed" in w for w in pub["not_publishable_because"])
