"""The machine-state record: what the machine was set to, in a private and a public part,
with a comparability key over a fixed list of fields."""
import hashlib
import json
import os

import pytest
from benchmark_ready import lease, record
from benchmark_ready.errors import LeakError
from benchmark_ready.quiet import Quiet


def dress(machine):
    """Platform files a real machine has."""
    machine.write("/proc/cpuinfo", "model name\t: Fake CPU 9000\nmicrocode\t: 0x4321\n")
    machine.write("/proc/cmdline", "BOOT_IMAGE=/vmlinuz root=UUID=1234 quiet\n")
    machine.write("/proc/sys/kernel/osrelease", "6.1.0-fake\n")
    machine.write("/proc/sys/vm/swappiness", "60\n")
    machine.write("/sys/kernel/mm/transparent_hugepage/enabled", "always [madvise] never\n")
    machine.write("/sys/kernel/mm/transparent_hugepage/defrag", "[madvise] never\n")
    machine.write("/sys/devices/system/cpu/intel_pstate/status", "active\n")
    machine.write("/sys/devices/system/cpu/intel_pstate/no_turbo", "0\n")
    cf = "/sys/devices/system/cpu/cpu0/cpufreq"
    for name, v in (("scaling_governor", "powersave"),
                    ("energy_performance_preference", "balance_performance"),
                    ("cpuinfo_min_freq", "400000"), ("cpuinfo_max_freq", "5000000"),
                    ("scaling_min_freq", "400000"), ("scaling_max_freq", "5000000")):
        machine.write(f"{cf}/{name}", v + "\n")
    machine.write("/sys/class/dmi/id/bios_version", "1.2.3\n")
    machine.write("/sys/class/dmi/id/product_name", "Fake Laptop\n")
    machine.write("/sys/firmware/acpi/platform_profile", "performance\n")
    machine.gpu.update({"vbios_version": "95.00.00", "driver_version": "550.1",
                        "persistence_mode": "Disabled", "power.default_limit": "80",
                        "power.min_limit": "5", "power.max_limit": "115",
                        "enforced.power.limit": "80"})


def build(machine, prof, **kw):
    dress(machine)
    return record.build(machine, prof, kind="prepare", **kw)


def test_record_has_schema_sections_and_key(machine, prof):
    r = build(machine, prof)
    assert r["schema_version"] == record.SCHEMA_VERSION
    assert set(r) >= {"schema_version", "kind", "public", "private", "comparability_key",
                      "comparability_fields"}
    pub = r["public"]
    assert pub["gpu"]["name"] == "Fake GPU" and pub["gpu"]["vbios"] == "95.00.00"
    assert pub["gpu"]["driver"] == "550.1" and pub["gpu"]["cuda"] == "12.4"
    assert pub["gpu"]["power_max_limit"] == 115.0
    assert pub["gpu"]["nvidia_powerd"] == {"active_state": "inactive",
                                           "load_state": "not-found"}
    assert pub["cpu"]["model"] == "Fake CPU 9000" and pub["cpu"]["microcode"] == "0x4321"
    assert pub["cpu"]["governor"] == "powersave" and pub["cpu"]["pstate"] == "active"
    assert pub["cpu"]["no_turbo"] == "0" and pub["cpu"]["max_freq_khz"] == 5000000
    assert pub["platform"]["bios"] == "1.2.3" and pub["platform"]["ac_online"] is True
    assert pub["kernel"]["release"] == "6.1.0-fake" and pub["kernel"]["swappiness"] == "60"
    assert pub["kernel"]["thp"] == "always [madvise] never"
    assert r["comparability_fields"] == list(record.KEY_FIELDS)
    assert len(r["comparability_key"]) == 64


def test_kernel_command_line_is_private_with_a_public_hash(machine, prof):
    r = build(machine, prof)
    cmd = "BOOT_IMAGE=/vmlinuz root=UUID=1234 quiet"
    assert r["private"]["kernel_cmdline"] == cmd
    assert r["public"]["kernel"]["cmdline_sha256"] == hashlib.sha256(cmd.encode()).hexdigest()
    assert "UUID" not in json.dumps(r["public"])


def test_key_is_stable_and_covers_only_its_fields(machine, prof):
    a = build(machine, prof)
    machine.t += 500
    machine.gpu["temperature.gpu"] = "70"  # not a comparability field
    b = record.build(machine, prof, kind="restore", lease={"session": "s", "mode": "with",
                                                           "end_reason": "command exited"})
    assert a["comparability_key"] == b["comparability_key"]
    machine.write("/proc/sys/vm/swappiness", "10\n")
    c = record.build(machine, prof, kind="restore")
    assert c["comparability_key"] != a["comparability_key"]


def test_key_is_a_sha256_over_the_listed_fields(machine, prof):
    r = build(machine, prof)
    vals = [[f, record.field(r["public"], f)] for f in record.KEY_FIELDS]
    want = hashlib.sha256(json.dumps(vals, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()
    assert r["comparability_key"] == want


def test_bench_mode_toggles_and_counts(machine, prof):
    q = Quiet(machine, prof)
    st = q.on(lease.owner_for_unit("bench-s.service", "tok", "s"))
    st["toggles"].append({"kind": "gpu_clock_lock", "value": [1500, 1500],
                          "original": None, "state": "applied"})
    r = build(machine, prof, state=st, baseline={"cpu": 41.0, "gpu": 39.0, "fan": 0.0,
                                                 "at": "x", "session": "s"})
    bm = r["public"]["bench_mode"]
    assert bm["containers_stopped"] == 4 and bm["units_masked"] == 1
    assert bm["toggles"] == [{"kind": "gpu_clock_lock", "value": [1500, 1500],
                              "original": None, "state": "applied"}]
    assert r["public"]["gpu"]["clock_lock"] == [1500, 1500]
    assert r["public"]["baseline"]["cpu"] == 41.0
    assert sorted(r["private"]["containers_stopped"]) == sorted(
        c["name"] for c in st["containers"] if c["stopped"])


def test_harness_commit_and_profile_hash(machine, prof, tmp_path):
    pp = str(tmp_path / "profile.toml")
    r = build(machine, prof, profile_path=pp, repo=str(tmp_path))
    with open(pp, "rb") as f:
        assert r["public"]["harness"]["profile_sha256"] == hashlib.sha256(f.read()).hexdigest()
    assert "commit" in r["public"]["harness"] and "dirty" in r["public"]["harness"]
    assert r["private"]["profile_path"] == pp


def test_public_part_never_holds_the_home_directory(machine, prof):
    r = build(machine, prof)
    record.check_public(r)
    r["public"]["gpu"]["name"] = os.path.expanduser("~") + "/x"
    with pytest.raises(LeakError):
        record.check_public(r)


def test_write_keeps_both_parts_and_public_only(machine, prof, tmp_path):
    r = build(machine, prof)
    path = str(tmp_path / "rec.json")
    record.write(path, r)
    assert json.load(open(path))["private"]["kernel_cmdline"]
    assert "private" not in record.public_view(r)
    assert record.public_view(r)["comparability_key"] == r["comparability_key"]


@pytest.mark.parametrize("reason,category", [
    ("command exited with 0", "command-ok"),
    ("command exited with 3", "command-failed"),
    ("command could not start: no such file /opt/x", "command-failed"),
    ("dead-man: maximum duration passed", "max-duration"),
    ("maximum duration reached (RuntimeMaxSec)", "max-duration"),
    ("no token call for 600 s (--idle)", "idle"),
    ("owner process gone", "owner-gone"),
    ("restore requested", "restore-requested"),
    ("dead-man: lease unit gone", "unit-ended"),
    ("lease unit ended: signal (killed KILL)", "unit-ended"),
    ("prepare failed: gate: abort: not on mains power", "prepare-failed"),
    ("stopped (SIGTERM)", "stopped"),
    ("boot recovery", "boot-recovery"),
    ("lease error: OSError('/srv/data/x')", "other"),
    (None, None),
])
def test_end_reason_is_private_and_public_has_a_category(machine, prof, reason, category):
    r = build(machine, prof, lease={"session": "s", "mode": "with", "end_reason": reason})
    assert r["public"]["lease"]["end_category"] == category
    assert "end_reason" not in r["public"]["lease"]
    assert r["private"]["end_reason"] == reason
    assert category is None or category in record.END_CATEGORIES
