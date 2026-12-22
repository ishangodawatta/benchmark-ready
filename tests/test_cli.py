"""Manual bench mode: `quiet on` must carry a maximum duration and arm a dead-man."""
import json
import os

import pytest
from benchmark_ready import cli, supervise
from benchmark_ready.quiet import Quiet


def run(machine, tmp_path, *argv, capsys=None):
    rc = cli.main(["--profile", str(tmp_path / "profile.toml"), *argv], host=machine)
    return rc


def manual_on(machine, tmp_path, capsys, *extra):
    machine.add_proc(5555, "bash", 1, "/user.slice/session-2.scope")
    rc = run(machine, tmp_path, "quiet", "on", "--owner-pid", "5555", *extra)
    return rc, (json.loads(capsys.readouterr().out) if rc == 0 else None)


@pytest.mark.parametrize("text,secs", [("90m", 5400), ("2h", 7200), ("45s", 45),
                                       ("600", 600), ("1h30m", 5400)])
def test_parse_duration(text, secs):
    assert cli.parse_duration(text) == secs


@pytest.mark.parametrize("text", ["", "0", "abc", "-5m", "25h"])
def test_parse_duration_rejects(text):
    with pytest.raises(ValueError):
        cli.parse_duration(text)


def test_manual_on_requires_max(machine, prof, tmp_path, capsys):
    rc, _ = manual_on(machine, tmp_path, capsys)
    assert rc == 2
    assert Quiet(machine, prof).state() is None


def test_manual_on_arms_deadman(machine, prof, tmp_path, capsys):
    rc, out = manual_on(machine, tmp_path, capsys, "--max", "2h")
    assert rc == 0
    st = Quiet(machine, prof).state()
    assert st["phase"] == "on" and st["owner"]["pid"] == 5555
    arm = [c for c in machine.calls if c[0] == "systemd-run" and "deadman-manual" in c]
    assert arm, "the dead-man timer must be armed"
    a = arm[0]
    assert f"--unit=bench-{out['session']}-deadman" in a
    assert a[a.index("--deadline") + 1] == str(int(machine.now() + 7200))
    assert out["until"]


def test_manual_on_restores_if_deadman_cannot_be_armed(machine, prof, tmp_path, capsys,
                                                       monkeypatch):
    real = machine.run

    def no_timer(argv, timeout=60, stdin=None):
        if argv[0] == "systemd-run" and "deadman-manual" in argv:
            from benchmark_ready.hostio import Result
            return Result(1, "", "no user manager")
        return real(argv, timeout, stdin)
    machine.run = no_timer
    rc, _ = manual_on(machine, tmp_path, capsys, "--max", "1h")
    assert rc == 3
    assert Quiet(machine, prof).state() is None
    assert machine.containers["d" * 64]["running"]


def test_manual_deadman_restores_when_owner_gone(machine, prof, tmp_path, capsys):
    rc, out = manual_on(machine, tmp_path, capsys, "--max", "2h")
    deadline = machine.now() + 7200
    assert supervise.manual_deadman(machine, prof, out["token"], out["session"], deadline) == 0
    assert Quiet(machine, prof).state() is not None, "owner alive, before deadline: nothing"
    machine.drop_proc(5555)
    assert supervise.manual_deadman(machine, prof, out["token"], out["session"], deadline) == 0
    assert Quiet(machine, prof).state() is None
    assert ["systemctl", "--user", "stop",
            f"bench-{out['session']}-deadman.timer"] in machine.calls


def test_manual_deadman_restores_after_max(machine, prof, tmp_path, capsys):
    rc, out = manual_on(machine, tmp_path, capsys, "--max", "1h")
    deadline = machine.now() + 3600
    machine.t += 3601
    assert supervise.manual_deadman(machine, prof, out["token"], out["session"], deadline) == 0
    assert Quiet(machine, prof).state() is None


def test_manual_off_disarms_deadman(machine, prof, tmp_path, capsys):
    rc, out = manual_on(machine, tmp_path, capsys, "--max", "1h")
    assert run(machine, tmp_path, "quiet", "off", "--token", out["token"]) == 0
    assert ["systemctl", "--user", "stop",
            f"bench-{out['session']}-deadman.timer"] in machine.calls


def test_cli_swap_reset(machine, tmp_path, capsys):
    from benchmark_ready.hostio import Result
    from fakes import make_profile
    helper = tmp_path / "helper"
    helper.write_text("#!/bin/sh\n")
    make_profile(str(tmp_path), root={"helper": str(helper)})
    assert run(machine, tmp_path, "swap-reset") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and machine.helper_calls == [["swap-reset"]]
    machine.sudo_result = Result(1, "", "sudo: a password is required")
    assert run(machine, tmp_path, "swap-reset") == 1


def test_cli_swap_reset_without_helper(machine, prof, tmp_path, capsys):
    assert run(machine, tmp_path, "swap-reset") == 3
