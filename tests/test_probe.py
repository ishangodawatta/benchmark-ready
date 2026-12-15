import os

from benchhost import probe


def test_gpu_csv_missing_fields_are_null():
    g = probe.parse_gpu_csv("45, [N/A], 210", ["temperature.gpu", "power.limit", "clocks.sm"])
    assert g == {"temperature_gpu": 45.0, "power_limit": None, "clocks_sm": 210.0}


def test_gpu_short_line_never_crashes():
    g = probe.parse_gpu_csv("45", ["temperature.gpu", "pstate", "memory.used"])
    assert g["temperature_gpu"] == 45.0 and g["pstate"] is None and g["memory_used"] is None


def test_gpu_failure_gives_nulls_not_zero(machine):
    machine.gpu_ok = False
    g = probe.gpu(machine)
    assert all(v is None for v in g.values())
    assert probe.gpu_apps(machine) is None


def test_cpu_package_from_hwmon_label(machine, prof):
    machine.cpu_temp = 61.5
    machine.sync_sensors()
    assert probe.cpu_package_c(machine, prof) == 61.5


def test_cpu_package_missing_is_none(machine, prof):
    machine.cpu_temp = None
    machine.sync_sensors()
    assert probe.cpu_package_c(machine, prof) is None


def test_fans(machine, prof):
    assert probe.fan_max(machine, prof) == 2100.0
    machine.fans = []
    machine.sync_sensors()
    assert probe.fan_max(machine, prof) is None


def test_proc_table_reads_comm_with_spaces(machine):
    machine.add_proc(77, "Web Content", 123, "/user.slice/x.scope")
    t = probe.proc_table(machine)
    assert t[77] == {"comm": "Web Content", "ticks": 123, "cgroup": "/user.slice/x.scope",
                     "ppid": 1}


def test_timers_parse(machine):
    machine.timers = [{"unit": "a.timer", "next": machine.t + 30, "last": None},
                      {"unit": "u.timer", "next": None, "last": 5.0, "user": True}]
    t = probe.timers(machine)
    assert {x["unit"]: x["user"] for x in t} == {"a.timer": False, "u.timer": True}


def test_hf_identity_from_cache_layout(tmp_path):
    root = tmp_path / "hub" / "models--org--Repo-GGUF"
    blob = root / "blobs" / ("ab" * 32)
    snap = root / "snapshots" / "c0ffee" / "Q4"
    blob.parent.mkdir(parents=True)
    snap.mkdir(parents=True)
    blob.write_bytes(b"x" * 10)
    os.symlink(blob, snap / "m.gguf")
    ident = probe.hf_identity(str(snap / "m.gguf"))
    assert ident == {"file": "m.gguf", "sha256": "ab" * 32, "repo": "org/Repo-GGUF",
                     "commit": "c0ffee", "relative": "Q4/m.gguf", "size": 10}


def test_model_shards():
    assert probe.model_shards("/m/x-00001-of-00003.gguf") == [
        "/m/x-00001-of-00003.gguf", "/m/x-00002-of-00003.gguf", "/m/x-00003-of-00003.gguf"]
    assert probe.model_shards("/m/x.gguf") == ["/m/x.gguf"]


def test_container_records(machine):
    cs = {c["name"]: c for c in probe.containers(machine)}
    assert cs["photos_server"]["depends_on"] == ["database"]
    assert cs["photos_db"]["health"] == "healthy"


def test_live_identity_records_code_not_environment(machine, prof):
    u = machine.units["assistant.service"]
    u["fragment"] = "/home/u/.config/systemd/user/assistant.service"
    u["exec"] = ("{ path=/opt/assistant/bin/serve ; argv[]=/opt/assistant/bin/serve --port 9 "
                 "--token s3cret ; ignore_errors=no ; start_time=[n/a] }")
    u["workdir"] = "/opt/assistant"
    ids = probe.live_identity(machine, prof)
    a = ids["assistant.service"]
    assert a["exec"] == "/opt/assistant/bin/serve"
    assert a["fragment"].endswith("assistant.service") and a["active_since"]
    assert "s3cret" not in repr(ids), "arguments and environment are never recorded"
    assert "ollama.service" in ids
    assert any(k.startswith("container:") for k in ids)
