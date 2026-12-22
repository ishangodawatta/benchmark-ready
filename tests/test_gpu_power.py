"""GPU power state: nvidia-powerd (NVIDIA's Dynamic Boost daemon) and the GPU power limits.
Dynamic Boost moves power between CPU and GPU, so the limit a run had decides whether its
figures compare with another run's: the state is recorded in the probe, the identity and
each session's manifest, and the gate can require an expected state."""
import json
import os

import pytest
from benchmark_ready import aggregate, cli, gate, identity, probe, profile
from benchmark_ready.hostio import Result
from benchmark_ready.store import read_jsonl
from fakes import make_profile
from test_gate import advance, run, setup

UNIT = "nvidia-powerd.service"


def _limits(machine, enforced="35.00", limit="[N/A]"):
    machine.gpu.update({"power.limit": limit, "enforced.power.limit": enforced,
                        "power.default_limit": "35.00", "power.min_limit": "5.00",
                        "power.max_limit": "50.00"})


def _systemctl_fails_for_powerd(machine):
    real = machine.run

    def run_(argv, timeout=60, stdin=None, env=None):
        if argv[0] == "systemctl" and argv[-1] == UNIT:
            machine.calls.append(list(argv))
            return Result(1, "", "Failed to connect to bus")
        return real(argv, timeout, stdin, env)
    machine.run = run_


# Probe --------------------------------------------------------------------------------------
def test_powerd_state_of_a_unit_that_is_not_installed(machine):
    assert probe.nvidia_powerd(machine) == {"active_state": "inactive",
                                            "load_state": "not-found"}


def test_powerd_state_of_a_running_unit(machine):
    machine.unit(UNIT, active=True)
    assert probe.nvidia_powerd(machine) == {"active_state": "active", "load_state": "loaded"}


def test_powerd_state_unreadable_is_null(machine):
    _systemctl_fails_for_powerd(machine)
    assert probe.nvidia_powerd(machine) == {"active_state": None, "load_state": None}


def test_snapshot_records_powerd_state(machine, prof):
    machine.unit(UNIT, active=True)
    snap = probe.snapshot(machine, prof)
    assert snap["nvidia_powerd"] == {"active_state": "active", "load_state": "loaded"}


# Identity -----------------------------------------------------------------------------------
def test_gpu_power_identity_has_limits_and_powerd(machine):
    _limits(machine)
    p = identity.gpu_power(machine)
    assert p == {"power_limit": None, "enforced_power_limit": 35.0,
                 "power_default_limit": 35.0, "power_min_limit": 5.0,
                 "power_max_limit": 50.0,
                 "nvidia_powerd": {"active_state": "inactive", "load_state": "not-found"}}


def test_gpu_power_without_a_gpu_is_null_not_zero(machine):
    machine.gpu_ok = False
    p = identity.gpu_power(machine)
    assert p["enforced_power_limit"] is None and p["power_max_limit"] is None


def test_cli_identity_includes_gpu_power(machine, prof, tmp_path, capsys):
    _limits(machine, enforced="50.00")
    machine.unit(UNIT, active=True)
    assert cli.main(["--profile", str(tmp_path / "profile.toml"), "identity"],
                    host=machine) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gpu_power"]["enforced_power_limit"] == 50.0
    assert out["gpu_power"]["nvidia_powerd"]["active_state"] == "active"
    assert {"software", "platform", "gpu"} <= set(out), "earlier keys stay"


def test_session_manifest_and_public_summary_record_gpu_power(machine, prof, tmp_path):
    from test_driver import drive, make_session, ticking
    _limits(machine)
    ticking(machine)
    sdir = make_session(prof, tmp_path)
    assert drive(machine, prof, sdir) == 0
    man = next(r for r in read_jsonl(os.path.join(sdir, "journal.jsonl"))
               if r["kind"] == "manifest")
    assert man["gpu_power"]["enforced_power_limit"] == 35.0
    assert man["gpu_power"]["power_max_limit"] == 50.0
    assert man["gpu_power"]["nvidia_powerd"] == {"active_state": "inactive",
                                                 "load_state": "not-found"}
    pub = aggregate.public(aggregate.collect(sdir), "test")
    assert pub["gpu_power"] == man["gpu_power"]


# Profile ------------------------------------------------------------------------------------
def test_profile_default_is_any(prof):
    assert prof["gate"]["nvidia_powerd"] == "any"


@pytest.mark.parametrize("value", ["active", "inactive", "any"])
def test_profile_accepts_the_three_states(tmp_path, value):
    assert make_profile(str(tmp_path), gate={"nvidia_powerd": value})["gate"][
        "nvidia_powerd"] == value


@pytest.mark.parametrize("value", ["on", "Active", "", True])
def test_profile_rejects_other_values(tmp_path, value):
    with pytest.raises(profile.ProfileError, match="nvidia_powerd"):
        make_profile(str(tmp_path), gate={"nvidia_powerd": value})


# Gate ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("want,active,verdict", [
    ("any", False, "pass"), ("any", True, "pass"),
    ("inactive", False, "pass"), ("active", True, "pass"),
    ("active", False, "abort"), ("inactive", True, "abort"),
])
def test_gate_compares_powerd_with_the_profile(machine, tmp_path, want, active, verdict):
    prof = make_profile(str(tmp_path), gate={"nvidia_powerd": want})
    if active:
        machine.unit(UNIT, active=True)
    q = setup(machine, prof)
    advance(machine)
    r = run(machine, prof, q)
    assert r["verdict"] == verdict, r["reasons"]
    assert r["nvidia_powerd"]["active_state"] == ("active" if active else "inactive")
    if verdict == "abort":
        assert any("nvidia-powerd" in x and want in x for x in r["reasons"])


def test_gate_waits_when_powerd_state_is_unreadable(machine, tmp_path):
    prof = make_profile(str(tmp_path), gate={"nvidia_powerd": "inactive"})
    q = setup(machine, prof)
    _systemctl_fails_for_powerd(machine)
    advance(machine)
    r = run(machine, prof, q)
    assert r["verdict"] == "wait" and any("nvidia-powerd" in x for x in r["reasons"])


def test_gate_with_any_ignores_an_unreadable_state(machine, prof):
    q = setup(machine, prof)
    _systemctl_fails_for_powerd(machine)
    advance(machine)
    assert run(machine, prof, q)["verdict"] == "pass"


def test_exit_code_for_a_powerd_mismatch_is_abort(machine, tmp_path):
    prof = make_profile(str(tmp_path), gate={"nvidia_powerd": "active"})
    setup(machine, prof)
    advance(machine)
    rc = cli.main(["--profile", str(tmp_path / "profile.toml"), "gate", "--token", "tok1",
                   "--session", "s1"], host=machine)
    assert rc == gate.EXIT["abort"] == 2


def _powerd_reports(machine, active_state, load_state="loaded"):
    real = machine.run

    def run_(argv, timeout=60, stdin=None, env=None):
        if argv[0] == "systemctl" and argv[-1] == UNIT and "--user" not in argv:
            machine.calls.append(list(argv))
            vals = {"ActiveState": active_state, "LoadState": load_state,
                    "UnitFileState": "enabled"}
            props = [argv[i + 1] for i, x in enumerate(argv) if x == "-p"]
            if "--value" in argv:
                return Result(0, "\n".join(vals[p] for p in props) + "\n")
            return Result(0, "".join(f"{p}={vals[p]}\n" for p in props))
        return real(argv, timeout, stdin, env)
    machine.run = run_


@pytest.mark.parametrize("want", ["active", "inactive"])
@pytest.mark.parametrize("state", ["failed", "activating", "deactivating", "reloading",
                                   "maintenance", "refreshing"])
def test_gate_waits_on_any_state_but_active_or_inactive(machine, tmp_path, want, state):
    """Only exactly active or inactive is a known state; anything else (a failed or
    changing unit) waits rather than counting as not active."""
    prof = make_profile(str(tmp_path), gate={"nvidia_powerd": want})
    q = setup(machine, prof)
    _powerd_reports(machine, state)
    advance(machine)
    r = run(machine, prof, q)
    assert r["verdict"] == "wait", r["reasons"]
    assert any("nvidia-powerd" in x and state in x for x in r["reasons"])


def test_gate_not_installed_counts_as_inactive(machine, tmp_path):
    prof = make_profile(str(tmp_path), gate={"nvidia_powerd": "inactive"})
    q = setup(machine, prof)
    _powerd_reports(machine, "inactive", "not-found")
    advance(machine)
    assert run(machine, prof, q)["verdict"] == "pass"
