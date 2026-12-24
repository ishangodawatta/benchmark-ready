"""The stable interface other projects call: bin/bench's subcommands, options and exit
codes, and the host profile schema. A change that breaks one of these tests breaks a
caller; change them only compatibly (README.md, "Interface")."""
import argparse
import os
import subprocess

from benchmark_ready import cli, gate, profile
from fakes import to_toml

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Subcommand -> options it must keep accepting (positional arguments by name).
COMMANDS = {
    "probe": set(),
    "identity": set(),
    "quiet": {"action", "--token", "--owner-pid", "--force", "--waive", "--reason", "--max",
              "--session"},
    "gate": {"--token", "--session", "--duration", "--vram-ref", "--wait"},
    "baseline": {"--seconds"},
    "cooldown": set(),
    "run": {"plan", "--follow"},
    "resume": {"session", "--follow"},
    "stop": {"session"},
    "aggregate": {"session"},
    "sessions": set(),
    "recover": set(),
    "swap-reset": set(),
    # Leases: the main interface.
    "with": {"--max", "--idle", "--wait-lease", "--toggle", "--follow", "--owner-approved",
             "--keep-project", "--harness", "--subject", "--ollama-model", "command"},
    "prepare": {"--max", "--idle", "--wait-lease", "--toggle", "--owner-pid",
                "--owner-approved", "--keep-project", "--harness", "--subject",
                "--ollama-model"},
    "restore": {"--token"},
    "ready": {"--token", "--duration", "--wait", "--swap-reset-above"},
    "window": {"action", "--token", "--window", "--duration"},
    "exec": {"--token", "--name", "command"},
    "record": {"--token", "--public", "--out"},
    "status": set(),
    "lease-run": {"--session"},
    "lease-baseline": {"--session", "--reason", "--cooled"},
    "lease-sample": {"--session", "--window"},
    "lease-exec": {"--session", "command"},
    # Hidden: armed systemd units call these with the arguments they were started with.
    "drive": {"--session-dir", "--token", "--unit"},
    "deadman": {"--session-dir", "--token", "--unit"},
    "deadman-manual": {"--token", "--session", "--deadline"},
}

# Every key of the host profile in use on the reference machine (names only; values are
# the defaults). A key here may never be removed or renamed without an alias.
LIVE_SCHEMA = {
    "paths": ["foreign_state", "gpu_lock", "results_dir", "state_dir"],
    "units": ["expect_masked", "mask_runtime", "prefix"],
    "containers": ["ci_listener", "ci_poll_s", "ci_projects", "ci_wait_max_s", "ci_worker",
                   "docker", "health_wait_s", "keep_projects", "stop_projects",
                   "stop_timeout_s", "unknown"],
    "live": ["idle_cpu_pct", "ollama_unit", "ollama_url", "projects", "system_units",
             "user_units"],
    "display": ["backlight", "brightness", "volume"],
    "other_bench": ["action", "comm"],
    "gate": ["forbidden_comm", "max_proc_cpu_pct", "min_idle_pct", "poll_s", "power_profile",
             "require_ac", "sample_s", "timer_margin_s", "vram_tolerance_mib", "wait_max_s"],
    "sensors": ["cpu_hwmon", "cpu_label", "fan_hwmon", "gpu"],
    "thermal": ["baseline_min_s", "baseline_mode", "baseline_slope_max", "consecutive",
                "fan_margin_rpm", "gpu_slope_min", "margin_c", "min_gap_s", "reference_s",
                "settle_consecutive", "settle_max_s", "settle_proc_cpu_pct_max",
                "settle_window_s", "timeout_s", "warmer_max_s", "window_s"],
    "contamination": ["disk_mib_max", "foreign_cpu_rate_max", "foreign_proc_cpu_pct_max",
                      "live_cpu_s_max", "max_swap_pages", "ollama_cpu_s_max", "retry_cap",
                      "throttle_recorded"],
    "root": ["helper"],
}


def _subparsers(ap: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    act = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    return act.choices


def _options(p: argparse.ArgumentParser) -> set[str]:
    out = set()
    for a in p._actions:
        if isinstance(a, argparse._HelpAction):
            continue
        out |= set(a.option_strings) if a.option_strings else {a.dest}
    return out


def test_every_subcommand_and_option_is_still_accepted():
    subs = _subparsers(cli.build())
    for name, opts in COMMANDS.items():
        assert name in subs, f"subcommand {name} removed"
        missing = opts - _options(subs[name])
        assert not missing, f"{name}: options removed: {missing}"


def test_quiet_actions():
    q = _subparsers(cli.build())["quiet"]
    action = next(a for a in q._actions if a.dest == "action")
    assert {"on", "off", "status", "check", "reconcile"} <= set(action.choices)


def test_global_profile_option_and_environment(monkeypatch):
    monkeypatch.setenv("BENCH_HOST_PROFILE", "/some/profile.toml")
    assert cli.build().parse_args(["probe"]).profile == "/some/profile.toml"
    assert cli.build().parse_args(["--profile", "/p.toml", "probe"]).profile == "/p.toml"


def test_gate_exit_codes():
    assert gate.EXIT == {"pass": 0, "wait": 75, "abort": 2}


def test_lease_exit_codes():
    from benchmark_ready import leases
    assert leases.EXIT == {"ok": 0, "not_clean": 1, "usage": 2, "refused": 3,
                           "needs_person": 4, "lease_lost": 5, "not_yet": 75}


def test_window_actions():
    w = _subparsers(cli.build())["window"]
    action = next(a for a in w._actions if a.dest == "action")
    assert {"open", "close"} <= set(action.choices)


def test_bad_profile_exits_2(tmp_path):
    p = tmp_path / "p.toml"
    p.write_text("[gate]\nno_such_key = 1\n")
    assert cli.main(["--profile", str(p), "probe"]) == 2


def test_bin_bench_without_a_profile_exits_2(tmp_path):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path),
           "BENCH_PROFILE": str(tmp_path / "missing.toml")}
    r = subprocess.run([os.path.join(TOP, "bin", "bench"), "probe"], env=env,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "no host profile" in r.stderr


def test_bench_py_is_the_entry_point_armed_units_call():
    """ExecStopPost and the dead-man timers name bench.py at the repository's top."""
    from benchmark_ready import supervise
    assert supervise.BENCH_PY == os.path.join(TOP, "bench.py")
    assert os.path.isfile(supervise.BENCH_PY)


def test_live_schema_keys_load(tmp_path):
    data = {sec: {k: profile.DEFAULTS[sec][k] for k in keys}
            for sec, keys in LIVE_SCHEMA.items()}
    p = tmp_path / "live-schema.toml"
    p.write_text(to_toml(data))
    prof = profile.load(str(p))
    assert prof["gate"]["nvidia_powerd"] == "any", "new keys default so old profiles load"


def test_docker_and_gpu_default_to_present():
    """A profile that says nothing about Docker or the GPU keeps the earlier behaviour."""
    prof = profile.load(None)
    assert prof["containers"]["docker"] is True and profile.has_docker(prof)
    assert prof["sensors"]["gpu"] == "nvidia" and profile.has_gpu(prof)


def test_every_default_key_loads(tmp_path):
    p = tmp_path / "all.toml"
    p.write_text(to_toml(profile.DEFAULTS))
    assert profile.load(str(p)) == profile.load(None)


def test_example_profile_loads():
    profile.load(os.path.join(TOP, "hosts", "example.toml"))


RESTORE_SCRIPT = r'''
import json, os, sys
copy, tests, tmp = sys.argv[1:4]
sys.path[:0] = [copy, tests]
from fakes import make_profile, standard_machine
from benchmark_ready import cli, lease
from benchmark_ready.quiet import Quiet
m = standard_machine(os.path.join(tmp, "root"))
prof = make_profile(tmp)
pp = os.path.join(tmp, "profile.toml")
out = {}
q = Quiet(m, prof)
q.on(lease.owner_for_unit("bench-s.service", "tok", "s"))
out["off"] = cli.main(["--profile", pp, "quiet", "off", "--token", "tok"], host=m)
q.on(lease.owner_for_unit("bench-s.service", "tok", "s"))  # unit gone: owner dead
sdir = os.path.join(tmp, "sess")
os.makedirs(sdir)
out["deadman"] = cli.main(["--profile", pp, "deadman", "--session-dir", sdir, "--token",
                           "tok", "--unit", "bench-s.service"], host=m)
out["deadman_restored"] = Quiet(m, prof).state() is None
q.on(lease.owner_for_unit("bench-s.service", "tok2", "s"))
out["manual"] = cli.main(["--profile", pp, "deadman-manual", "--token", "tok2", "--session",
                          "s", "--deadline", "0"], host=m)
q.on(lease.owner_for_unit("bench-s.service", "tok3", "s"))
out["recover"] = cli.main(["--profile", pp, "recover"], host=m)
out["restored"] = Quiet(m, prof).state() is None
out["loaded"] = sorted(k for k in sys.modules
                       if k.split(".")[-1] in ("workloads", "driver", "aggregate", "plan"))
import benchmark_ready.workloads as w
out["wip_imported"] = "benchmark_ready.workloads.wip" in sys.modules
out["kinds"] = w.kinds()
print(json.dumps(out))
'''


def test_restore_paths_survive_a_broken_workload_module(tmp_path):
    """A stray, half-written module in workloads/ must never stop quiet off, the dead-man
    or boot recovery: they do not import workloads, and workloads are listed, not
    scanned."""
    import json
    import shutil
    import sys
    copy = tmp_path / "repo"
    shutil.copytree(os.path.join(TOP, "benchmark_ready"), copy / "benchmark_ready",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "benchmark_ready" / "workloads" / "wip.py").write_text(
        "raise RuntimeError('half-written')\n")
    work = tmp_path / "work"
    work.mkdir()
    r = subprocess.run([sys.executable, "-I", "-c", RESTORE_SCRIPT, str(copy),
                        os.path.join(TOP, "tests"), str(work)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["off"] == 0 and out["deadman"] == 0 and out["deadman_restored"]
    assert out["manual"] == 0 and out["recover"] == 0 and out["restored"]
    assert out["loaded"] == [], "restore paths import no workload, driver or plan code"
    assert not out["wip_imported"]
    assert {"command", "dry-cpu", "dry-sleep", "llama-server"} == set(out["kinds"])
