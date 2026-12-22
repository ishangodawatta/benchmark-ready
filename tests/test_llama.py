"""LlamaServer against a fake llama-server (HTTP) and fake systemd."""
import os

import pytest

from benchmark_ready import workloads

MODEL = "/models/m-Q4.gguf"
GOOD = ["--fit", "off", "-ngl", "99", "--n-cpu-moe", "20", "-c", "8192", "-np", "1",
        "-fa", "on"]


def cfg(**params):
    p = {"binary": "/opt/llama-server", "model": MODEL, "flags": GOOD, "n_predict": 16,
         "reps": 2, "port": 18999}
    p.update(params)
    return {"id": "m", "workload": "llama-server", "params": p}


def fake_server(machine, model=MODEL, n_ctx=8192, prompt_n=700, predicted=None):
    calls = []

    def completion(body):
        calls.append(body)
        n = body["n_predict"] if predicted is None or body["n_predict"] == 1 else predicted
        return {"timings": {"prompt_n": prompt_n, "predicted_n": n, "prompt_ms": 100.0,
                            "predicted_ms": 50.0, "prompt_per_second": 7000.0,
                            "predicted_per_second": 320.0}}
    machine.http = {"/health": lambda b: {"status": "ok"},
                    "/props": lambda b: {"model_path": model,
                                         "default_generation_settings": {"n_ctx": n_ctx}},
                    "/completion": completion}
    return calls


def make(machine, prof, c, tmp_path):
    w = workloads.make(machine, prof, c, {"unit_base": "bench-s", "slot": 1,
                                         "driver_unit": "bench-s.service"})
    w.ctx["frozen"] = w.prepare()
    d = tmp_path / "iter"
    d.mkdir(exist_ok=True)
    return w, str(d)


# prepare: the split must be frozen ---------------------------------------------------------
@pytest.mark.parametrize("flags,msg", [
    (["-ngl", "99", "-c", "8192", "-np", "1"], "--fit off"),
    (["--fit", "on", "-ngl", "99", "-c", "8192", "-np", "1"], "--fit off"),
    (["--fit=on", "-ngl", "99", "-c", "8192", "-np", "1"], "--fit off"),
    (["--fit", "off", "-c", "8192", "-np", "1"], "-ngl"),
    (["--fit", "off", "-ngl", "99", "-np", "1"], "-c"),
    (["--fit", "off", "-ngl", "99", "-c", "8192"], "-np 1"),
    (["--fit", "off", "-ngl", "99", "-c", "8192", "-np", "4"], "-np 1"),
    (["--fit", "off", "-ngl", "99", "-c", "8192", "-np", "1", "--n-cpu-moe"], "--n-cpu-moe"),
    (["--fit", "off", "-ngl", "99", "-c", "8192", "-np", "1", "-ot", "-fa"], "-ot"),
    (["--fit", "off", "-fitt", "512", "-ngl", "99", "-c", "8192", "-np", "1"], "-fitt"),
])
def test_prepare_rejects_unfrozen_flags(machine, prof, flags, msg):
    w = workloads.make(machine, prof, cfg(flags=flags), {})
    with pytest.raises(workloads.WorkloadError, match=msg):
        w.prepare()


def test_prepare_accepts_fit_off_and_records_fit_output(machine, prof, tmp_path):
    fit = tmp_path / "fit.txt"
    fit.write_text("-ngl 99 --n-cpu-moe 20\n")
    w = workloads.make(machine, prof, cfg(fit_output=str(fit)), {})
    fr = w.prepare()
    assert fr["flags"] == GOOD and fr["fit_output"]["text"].startswith("-ngl 99")
    assert len(fr["fit_output"]["sha256"]) == 64


# start --------------------------------------------------------------------------------------
def test_start_records_argv_reload_and_counts(machine, prof, tmp_path):
    calls = fake_server(machine)
    w, d = make(machine, prof, cfg(), tmp_path)
    out = w.start(d)
    name, argv = machine.started_units[-1]
    assert name == "bench-s-srv-1.service"
    assert "BindsTo=bench-s.service" in argv
    assert out["argv"][:3] == ["/opt/llama-server", "-m", MODEL]
    assert "--fit" in out["argv"] and out["n_ctx"] == 8192
    assert out["page_cache_residency"] == pytest.approx(0.9)
    assert out["reload_first_token_s"] >= out["health_s"] >= 0
    assert calls[0]["n_predict"] == 1
    assert os.path.exists(os.path.join(d, "server.cmd"))
    assert w.pid() == 4242
    n = len([c for c in machine.calls if c[:2] == ["systemctl", "--user"] and "MainPID" in c])
    w.pid()
    w.pid()
    assert len([c for c in machine.calls if c[:2] == ["systemctl", "--user"]
                and "MainPID" in c]) == n, "pid is cached, not queried every sample"


def test_refuses_when_port_already_bound(machine, prof, tmp_path):
    fake_server(machine)
    machine.bound_ports.add(18999)
    w, d = make(machine, prof, cfg(), tmp_path)
    with pytest.raises(workloads.WorkloadError, match="port 18999"):
        w.start(d)
    assert not machine.started_units


def test_refuses_foreign_server_on_the_port(machine, prof, tmp_path):
    fake_server(machine, model="/other/model.gguf")
    w, d = make(machine, prof, cfg(), tmp_path)
    with pytest.raises(workloads.WorkloadError, match="serves /other/model.gguf"):
        w.start(d)


def test_refuses_wrong_context(machine, prof, tmp_path):
    fake_server(machine, n_ctx=4096)
    w, d = make(machine, prof, cfg(), tmp_path)
    with pytest.raises(workloads.WorkloadError, match="n_ctx 4096"):
        w.start(d)


def test_unit_not_active_is_an_error(machine, prof, tmp_path):
    fake_server(machine)
    w, d = make(machine, prof, cfg(), tmp_path)
    real = machine._systemctl

    def dead(a):
        if a[-1] == "bench-s-srv-1.service" and "ActiveState" in a:
            machine.units["bench-s-srv-1.service"]["active"] = False
        return real(a)
    machine._systemctl = dead
    with pytest.raises(workloads.WorkloadError, match="unit"):
        w.start(d)


def test_cold_start_with_zero_residency_succeeds(machine, prof, tmp_path):
    fake_server(machine)
    w, d = make(machine, prof, cfg(cache="cold"), tmp_path)
    out = w.start(d)
    assert machine.evicted == [MODEL] and out["page_cache_residency"] == 0.0


def test_cold_start_still_cached_fails(machine, prof, tmp_path):
    fake_server(machine)
    w, d = make(machine, prof, cfg(cache="cold"), tmp_path)
    machine.evict = lambda paths: None  # eviction had no effect
    with pytest.raises(workloads.WorkloadError, match="cached"):
        w.start(d)


def test_unknown_residency_fails_closed_as_workload_error(machine, prof, tmp_path):
    fake_server(machine)
    machine.residency = None
    machine.evict = lambda paths: None
    for cache in ("cold", "warm"):
        w, d = make(machine, prof, cfg(cache=cache), tmp_path)
        with pytest.raises(workloads.WorkloadError, match="residency"):
            w.start(d)


# measure ------------------------------------------------------------------------------------
def test_measure_records_counts(machine, prof, tmp_path):
    fake_server(machine)
    w, d = make(machine, prof, cfg(), tmp_path)
    w.start(d)
    w.warmup(1)
    m = w.measure()
    assert m["metrics"]["gen_tps"] == [320.0, 320.0]
    assert [r["predicted_n"] for r in m["requests"]] == [16, 16]
    assert {r["prompt_n"] for r in m["requests"]} == {700}
    # each request's end on the monotonic clock, to place its phases among the samples
    assert all(isinstance(r["t_end"], float) for r in m["requests"])


def test_measure_fails_when_tokens_differ_from_plan(machine, prof, tmp_path):
    fake_server(machine, predicted=9)
    w, d = make(machine, prof, cfg(), tmp_path)
    w.start(d)
    with pytest.raises(workloads.WorkloadError, match="predicted_n"):
        w.measure()


def test_measure_fails_when_prompt_differs_from_plan(machine, prof, tmp_path):
    fake_server(machine, prompt_n=700)
    w, d = make(machine, prof, cfg(prompt_n=650), tmp_path)
    with pytest.raises(workloads.WorkloadError, match="prompt_n"):
        w.start(d)


def test_example_plan_flags_are_accepted(machine, prof):
    from benchmark_ready import plan
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pl = plan.load(os.path.join(here, "examples", "plan-llama.example.toml"))
    for c in pl["config"]:
        fr = workloads.make(machine, prof, c, {}).prepare()
        assert fr["flags"][:2] == ["--fit", "off"] and fr["n_ctx"] > 0


def test_prepare_accepts_equals_forms(machine, prof):
    flags = ["--fit=off", "--n-gpu-layers=99", "--ctx-size=4096", "--parallel=1",
             "--n-cpu-moe=12"]
    fr = workloads.make(machine, prof, cfg(flags=flags), {}).prepare()
    assert fr["n_ctx"] == 4096 and fr["n_parallel"] == 1


def test_prepare_rejects_empty_equals_value(machine, prof):
    flags = ["--fit=off", "-ngl", "99", "-c", "4096", "-np", "1", "--override-tensor="]
    with pytest.raises(workloads.WorkloadError, match="-ot"):
        workloads.make(machine, prof, cfg(flags=flags), {}).prepare()


def test_refuses_server_with_more_than_one_slot(machine, prof, tmp_path):
    fake_server(machine)
    props = machine.http["/props"]
    machine.http["/props"] = lambda b: dict(props(b), total_slots=4)
    w, d = make(machine, prof, cfg(), tmp_path)
    with pytest.raises(workloads.WorkloadError, match="slots"):
        w.start(d)


# environment and CUDA libraries ---------------------------------------------------------------
ENV = {"LD_LIBRARY_PATH": "/opt/llama/lib"}


def test_env_is_passed_to_the_unit_and_the_identity_calls(machine, prof, tmp_path):
    fake_server(machine)
    w, d = make(machine, prof, cfg(env=ENV), tmp_path)
    assert w.ctx["frozen"]["env"] == ENV
    w.start(d)
    _, argv = machine.started_units[-1]
    i = argv.index("/opt/llama-server")
    assert "--setenv=LD_LIBRARY_PATH=/opt/llama/lib" in argv[:i], "a unit property, not argv"
    ident = w.identity()
    for cmd in (["ldd", "/opt/llama-server"], ["/opt/llama-server", "--version"]):
        env = next(e for a, e in machine.envs if a == cmd)
        assert env == ENV
    assert ident["env"] == ENV  # private: paths, not secrets


@pytest.mark.parametrize("env,msg", [
    ({"BAD KEY": "x"}, "env"),
    ({"1X": "x"}, "env"),
    ({"X": 1}, "string"),
    ({"X": "a\nb"}, "newline"),
    (["X=1"], "table"),
])
def test_env_is_validated(machine, prof, env, msg):
    w = workloads.make(machine, prof, cfg(env=env), {})
    with pytest.raises(workloads.WorkloadError, match=msg):
        w.prepare()


def _libs(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    for name, real in (("libcudart.so.12", "libcudart.so.12.4.127"),
                       ("libcublas.so.12", "libcublas.so.12.4.5.8"),
                       ("libcublasLt.so.12", "libcublasLt.so.12.4.5.8")):
        (lib / real).write_bytes(b"x")
        os.symlink(real, lib / name)
    return lib


def test_unresolved_cuda_library_fails_closed(machine, prof, tmp_path):
    lib = _libs(tmp_path)
    machine.ldd_out = (
        "\tlinux-vdso.so.1 (0x00007fe8061b5000)\n"
        "\tlibcudart.so.12 => not found\n"
        f"\tlibcublas.so.12 => {lib}/libcublas.so.12 (0x00007fe8061b5000)\n"
        "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007fe7f360c000)\n")
    w = workloads.make(machine, prof, cfg(), {})
    with pytest.raises(workloads.WorkloadError, match="libcudart.so.12"):
        w.prepare()
    w.ctx["frozen"] = {"flags": GOOD}
    with pytest.raises(workloads.WorkloadError, match="not found"):
        w.identity()


def test_resolved_cuda_libraries_and_binary_hash_recorded(machine, prof, tmp_path):
    import hashlib
    lib = _libs(tmp_path)
    binary = tmp_path / "bin" / "llama-server"
    binary.parent.mkdir()
    binary.write_bytes(b"fake server")
    machine.ldd_out = "".join(
        f"\t{n} => {lib}/{n} (0x00007fe8061b5000)\n"
        for n in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"))
    w, _ = make(machine, prof, cfg(binary=str(binary)), tmp_path)
    w.prehash()  # the driver hashes before the slots
    ident = w.identity()
    assert ident["cuda_libs"] == {"libcudart.so.12": "libcudart.so.12.4.127",
                                  "libcublas.so.12": "libcublas.so.12.4.5.8",
                                  "libcublasLt.so.12": "libcublasLt.so.12.4.5.8"}
    assert "not" not in ident["cuda_libs"]
    assert ident["binary_sha256"] == hashlib.sha256(b"fake server").hexdigest()
    assert ident["cuda_build"] is True


def test_request_seed_is_recorded_with_the_sampling(machine, prof, tmp_path, monkeypatch):
    from benchmark_ready.workloads import llama
    monkeypatch.setattr(llama, "REQUEST_SEED", 7)
    calls = fake_server(machine)
    w, d = make(machine, prof, cfg(), tmp_path)
    w.start(d)
    w.warmup(1)
    w.measure()
    assert len(calls) == 4 and all(c["seed"] == 7 for c in calls), "in every payload"
    assert w.identity()["sampling"]["seed"] == 7


# server log -----------------------------------------------------------------------------------
def test_server_log_saved_in_the_iteration_folder(machine, prof, tmp_path):
    fake_server(machine)
    w, d = make(machine, prof, cfg(), tmp_path)
    w.start(d)
    w.stop()
    call = next(c for c in machine.calls if c[0] == "journalctl")
    assert call[:4] == ["journalctl", "--user", "-u", "bench-s-srv-1.service"]
    log = os.path.join(d, "server.log")
    assert "server listening" in open(log).read()
    assert oct(os.stat(log).st_mode & 0o777) == "0o600"
    stop = next(i for i, c in enumerate(machine.calls) if c[:3] == ["systemctl", "--user", "stop"])
    assert machine.calls.index(call) > stop, "after the server stopped: the whole log"


def test_server_log_verbosity(machine, prof, tmp_path):
    fake_server(machine)
    w, d = make(machine, prof, cfg(log_verbosity=4), tmp_path)
    out = w.start(d)
    i = out["argv"].index("--log-verbosity")
    assert out["argv"][i + 1] == "4"
    for bad in ("4", -1, True):
        with pytest.raises(workloads.WorkloadError, match="log_verbosity"):
            workloads.make(machine, prof, cfg(log_verbosity=bad), {}).prepare()


# CUDA build detection -------------------------------------------------------------------------
def _build(tmp_path, backend_dir="bin", cmake=False):
    """A build tree: bin/llama-server, optionally a ggml CUDA backend loaded at run time
    (GGML_BACKEND_DL) and a CMakeCache.txt."""
    root = tmp_path / "build"
    (root / "bin").mkdir(parents=True)
    binary = root / "bin" / "llama-server"
    binary.write_bytes(b"server")
    backend = None
    if backend_dir:
        (root / backend_dir).mkdir(exist_ok=True)
        backend = root / backend_dir / "libggml-cuda.so"
        backend.write_bytes(b"backend")
    if cmake:
        (root / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=OFF\n")
    return binary, backend


def test_unknown_cuda_build_when_nothing_says(machine, prof, tmp_path):
    binary, _ = _build(tmp_path, backend_dir=None)
    w, _ = make(machine, prof, cfg(binary=str(binary)), tmp_path)
    ident = w.identity()
    assert ident["cuda_build"] is None and ident["cuda_libs"] == {}


def test_cpu_build_known_from_the_cmake_cache(machine, prof, tmp_path):
    binary, _ = _build(tmp_path, backend_dir=None, cmake=True)
    w, _ = make(machine, prof, cfg(binary=str(binary)), tmp_path)
    assert w.identity()["cuda_build"] is False


@pytest.mark.parametrize("backend_dir", ["bin", "lib"])
def test_backend_dl_cuda_libraries_resolved(machine, prof, tmp_path, backend_dir):
    lib = _libs(tmp_path)
    binary, backend = _build(tmp_path, backend_dir=backend_dir)
    machine.ldd_out = {str(binary): "\tlibc.so.6 => /lib/libc.so.6 (0x1)\n",
                       str(backend): f"\tlibcudart.so.12 => {lib}/libcudart.so.12 (0x1)\n"}
    w, _ = make(machine, prof, cfg(binary=str(binary), env=ENV), tmp_path)
    ident = w.identity()
    assert ident["cuda_build"] is True
    assert ident["cuda_libs"] == {"libggml-cuda.so": "libggml-cuda.so",
                                  "libcudart.so.12": "libcudart.so.12.4.127"}
    assert [e for a, e in machine.envs if a == ["ldd", str(backend)]][0] == ENV


def test_backend_dl_with_unresolved_cuda_library_fails_closed(machine, prof, tmp_path):
    binary, backend = _build(tmp_path)
    machine.ldd_out = {str(backend): "\tlibcublas.so.12 => not found\n"}
    w = workloads.make(machine, prof, cfg(binary=str(binary)), {})
    with pytest.raises(workloads.WorkloadError, match="libcublas.so.12.*libggml-cuda.so"):
        w.prepare()


# hashing happens before the slots -------------------------------------------------------------
def _files(tmp_path):
    import hashlib
    model = tmp_path / "models" / "m.gguf"
    model.parent.mkdir()
    model.write_bytes(b"weights" * 1000)
    binary, _ = _build(tmp_path, backend_dir=None, cmake=True)
    return model, binary, hashlib.sha256(b"weights" * 1000).hexdigest(), \
        hashlib.sha256(b"server").hexdigest()


def _no_hashing(monkeypatch):
    from benchmark_ready import modelfiles

    def boom(*a, **k):
        raise AssertionError("hashed inside a slot")
    monkeypatch.setattr(modelfiles, "file_sha256", boom)


def test_identity_in_a_slot_does_no_hashing(machine, prof, tmp_path, monkeypatch):
    model, binary, msha, bsha = _files(tmp_path)
    sdir = tmp_path / "session"
    sdir.mkdir()
    c = cfg(model=str(model), binary=str(binary))
    w = workloads.make(machine, prof, c, {"sdir": str(sdir)})
    w.prehash()
    w.ctx["frozen"] = w.prepare()
    _no_hashing(monkeypatch)
    ident = w.identity()
    assert ident["model"][0]["sha256"] == msha and ident["model"][0]["sha256_method"] == "hashed"
    assert ident["binary_sha256"] == bsha
    # a resumed driver (a new process) reuses the session's record: no second hash
    w2 = workloads.make(machine, prof, c, {"sdir": str(sdir)})
    w2.prehash()
    w2.ctx["frozen"] = w.ctx["frozen"]
    assert w2.identity()["model"][0]["sha256"] == msha


def test_file_changed_since_prehash_is_not_hashed_in_the_slot(machine, prof, tmp_path,
                                                             monkeypatch):
    model, binary, _, _ = _files(tmp_path)
    sdir = tmp_path / "session"
    sdir.mkdir()
    w = workloads.make(machine, prof, cfg(model=str(model), binary=str(binary)),
                       {"sdir": str(sdir)})
    w.prehash()
    w.ctx["frozen"] = w.prepare()
    model.write_bytes(b"other weights, longer")
    _no_hashing(monkeypatch)
    m = w.identity()["model"][0]
    assert m["sha256"] is None and m["sha256_method"] is None
    assert "changed" in m["note"]


def test_log_verbosity_is_part_of_the_identity(machine, prof, tmp_path):
    w, _ = make(machine, prof, cfg(log_verbosity=4), tmp_path)
    assert w.identity()["log_verbosity"] == 4
    w, _ = make(machine, prof, cfg(), tmp_path)
    assert w.identity()["log_verbosity"] is None
