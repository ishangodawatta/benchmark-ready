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
    "quiet": {"action", "--token", "--owner-pid", "--force", "--waive", "--reason", "--max"},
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
                   "health_wait_s", "keep_projects", "stop_projects", "stop_timeout_s",
                   "unknown"],
    "live": ["idle_cpu_pct", "ollama_unit", "ollama_url", "projects", "system_units",
             "user_units"],
    "display": ["backlight", "brightness", "volume"],
    "other_bench": ["action", "comm"],
    "gate": ["forbidden_comm", "max_proc_cpu_pct", "min_idle_pct", "poll_s", "power_profile",
             "require_ac", "sample_s", "timer_margin_s", "vram_tolerance_mib", "wait_max_s"],
    "sensors": ["cpu_hwmon", "cpu_label", "fan_hwmon"],
    "thermal": ["baseline_min_s", "baseline_slope_max", "consecutive", "fan_margin_rpm",
                "gpu_slope_min", "margin_c", "min_gap_s", "timeout_s", "warmer_max_s",
                "window_s"],
    "contamination": ["disk_mib_max", "foreign_cpu_rate_max", "foreign_proc_cpu_pct_max",
                      "live_cpu_s_max", "max_swap_pages", "ollama_cpu_s_max", "retry_cap"],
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


def test_every_default_key_loads(tmp_path):
    p = tmp_path / "all.toml"
    p.write_text(to_toml(profile.DEFAULTS))
    assert profile.load(str(p)) == profile.load(None)


def test_example_profile_loads():
    profile.load(os.path.join(TOP, "hosts", "example.toml"))
