import os
import time

import pytest

from benchmark_ready import identity, modelfiles, probe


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
    ident = modelfiles.hf_identity(str(snap / "m.gguf"))
    assert ident == {"file": "m.gguf", "sha256": "ab" * 32, "sha256_method": "hf-cache-link",
                     "repo": "org/Repo-GGUF", "commit": "c0ffee", "relative": "Q4/m.gguf",
                     "size": 10}


def _hub(tmp_path, content=b"model bytes"):
    """A current huggingface_hub cache: the repo's blob is itself a link into a shared
    content store whose file name is not this file's hash."""
    import hashlib
    hub = tmp_path / "hub"
    repo = hub / "models--org--Repo-GGUF"
    own = hashlib.sha256(content).hexdigest()
    shared = hub / "blobs" / "a5" / ("a5" + "6" * 62)
    shared.parent.mkdir(parents=True)
    shared.write_bytes(content)
    (repo / "blobs").mkdir(parents=True)
    os.symlink(os.path.join("..", "..", "blobs", "a5", shared.name), repo / "blobs" / own)
    snap = repo / "snapshots" / "c0ffee"
    snap.mkdir(parents=True)
    os.symlink(os.path.join("..", "..", "blobs", own), snap / "m.gguf")
    return snap / "m.gguf", own


def test_hf_identity_reads_the_snapshot_link_one_step(tmp_path):
    path, own = _hub(tmp_path)
    ident = modelfiles.hf_identity(str(path))
    assert ident["sha256"] == own, "not the shared store's name"
    assert ident["sha256_method"] == "hf-cache-link"
    assert ident["size"] == len(b"model bytes")


def test_hf_identity_hashes_a_file_outside_the_cache_layout(tmp_path):
    import hashlib
    f = tmp_path / "models" / "m.gguf"
    f.parent.mkdir()
    f.write_bytes(b"plain file" * 1000)
    ident = modelfiles.hf_identity(str(f))
    assert ident["sha256"] == hashlib.sha256(b"plain file" * 1000).hexdigest()
    assert ident["sha256_method"] == "hashed"


def test_hf_identity_hashes_when_the_blob_name_is_not_a_sha256(tmp_path):
    import hashlib
    repo = tmp_path / "hub" / "models--org--R"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "not-a-hash").write_bytes(b"abc")
    snap = repo / "snapshots" / "c1"
    snap.mkdir(parents=True)
    os.symlink("../../blobs/not-a-hash", snap / "m.gguf")
    ident = modelfiles.hf_identity(str(snap / "m.gguf"))
    assert ident["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert ident["sha256_method"] == "hashed"
    assert ident["repo"] == "org/R" and ident["commit"] == "c1"


def test_hf_identity_of_a_missing_file_is_null(tmp_path):
    ident = modelfiles.hf_identity(str(tmp_path / "gone.gguf"))
    assert ident["sha256"] is None and ident["sha256_method"] is None


def test_model_shards():
    assert modelfiles.model_shards("/m/x-00001-of-00003.gguf") == [
        "/m/x-00001-of-00003.gguf", "/m/x-00002-of-00003.gguf", "/m/x-00003-of-00003.gguf"]
    assert modelfiles.model_shards("/m/x.gguf") == ["/m/x.gguf"]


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
    ids = identity.live_identity(machine, prof)
    a = ids["assistant.service"]
    assert a["exec"] == "/opt/assistant/bin/serve"
    assert a["fragment"].endswith("assistant.service") and a["active_since"]
    assert "s3cret" not in repr(ids), "arguments and environment are never recorded"
    assert "ollama.service" in ids
    assert any(k.startswith("container:") for k in ids)


@pytest.mark.parametrize("how", ["in-place", "rename"])
def test_replaced_file_with_its_old_mtime_is_hashed_again(tmp_path, how):
    """`cp -p`, `rsync -a` or `touch -r` put back the old mtime on new bytes of the same
    size; the inode or ctime still changes, so the record must not be reused."""
    import hashlib
    f = tmp_path / "m.gguf"
    f.write_bytes(b"A" * 4096)
    st = os.stat(f)
    hashes: dict = {}
    assert modelfiles.cached_sha256(str(f), hashes)[0] == hashlib.sha256(b"A" * 4096).hexdigest()
    time.sleep(0.05)  # the kernel's ctime clock is coarse (a tick, up to 10 ms)
    if how == "in-place":
        f.write_bytes(b"B" * 4096)
    else:
        new = tmp_path / "m.gguf.new"
        new.write_bytes(b"B" * 4096)
        os.replace(new, f)
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(f).st_size == st.st_size and os.stat(f).st_mtime_ns == st.st_mtime_ns
    assert modelfiles.cached_sha256(str(f), hashes, allow_hash=False)[0] is None
    assert modelfiles.cached_sha256(str(f), hashes)[0] == hashlib.sha256(b"B" * 4096).hexdigest()
