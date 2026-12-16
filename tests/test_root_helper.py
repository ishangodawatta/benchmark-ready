"""The root helper's swap-reset verb, exercised without root: the file is sourced (which
defines its functions without running them) into a shell whose PATH points at fake
timeout, swapoff and swapon, and whose MEMINFO points at a fake /proc/meminfo. The real
helper is never run and sudo is never called."""
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(os.path.dirname(HERE), "root", "bench-root-helper")
GIB_KB = 1024 * 1024


def test_helper_parses():
    subprocess.run(["bash", "-n", HELPER], check=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_helper_shellcheck():
    subprocess.run(["shellcheck", HELPER], check=True)


@pytest.fixture
def fake(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    log = tmp_path / "calls.log"
    for name in ("swapoff", "swapon"):
        p = bin_ / name
        p.write_text(f'#!/bin/bash\necho "{name} $*" >> "{log}"\n'
                     f'exit "${{FAKE_{name.upper()}_RC:-0}}"\n')
        p.chmod(0o755)
    t = bin_ / "timeout"  # records the limit, then runs the command (or "times out")
    t.write_text(f'#!/bin/bash\necho "timeout $1" >> "{log}"\nshift\n'
                 '[ -n "${FAKE_TIMEOUT:-}" ] && exit 124\nexec "$@"\n')
    t.chmod(0o755)
    return {"bin": str(bin_), "log": log, "meminfo": tmp_path / "meminfo"}


def run(fake, *args, avail_kb, total_kb, free_kb, env=None):
    fake["meminfo"].write_text(f"MemTotal: 32000000 kB\nMemAvailable: {avail_kb} kB\n"
                               f"SwapTotal: {total_kb} kB\nSwapFree: {free_kb} kB\n")
    script = (f'source "{HELPER}"; PATH="{fake["bin"]}:/usr/bin:/bin"; '
              f'MEMINFO="{fake["meminfo"]}"; main "$@"')
    r = subprocess.run(["bash", "-c", script, "helper", *args], capture_output=True,
                       text=True, env={**os.environ, **(env or {})})
    calls = fake["log"].read_text().splitlines() if fake["log"].exists() else []
    return r, calls


def test_swap_reset_runs_swapoff_then_swapon(fake):
    r, calls = run(fake, "swap-reset", avail_kb=10 * GIB_KB, total_kb=8 * GIB_KB,
                   free_kb=7 * GIB_KB)
    assert r.returncode == 0, r.stderr
    assert calls == ["timeout 600", "swapoff -a", "swapon -a"]
    assert len(r.stdout.strip().splitlines()) == 1 and "swap-reset: ok" in r.stdout


def test_swap_reset_takes_no_arguments(fake):
    r, calls = run(fake, "swap-reset", "-a", avail_kb=10 * GIB_KB, total_kb=1, free_kb=1)
    assert r.returncode == 2 and "usage: swap-reset" in r.stderr and calls == []


def test_swap_reset_refused_without_2_gib_headroom(fake):
    used = 3 * GIB_KB
    r, calls = run(fake, "swap-reset", avail_kb=used + 2 * GIB_KB - 1,
                   total_kb=8 * GIB_KB, free_kb=8 * GIB_KB - used)
    assert r.returncode == 2 and "refused" in r.stderr and calls == []
    r, calls = run(fake, "swap-reset", avail_kb=used + 2 * GIB_KB,
                   total_kb=8 * GIB_KB, free_kb=8 * GIB_KB - used)
    assert r.returncode == 0, r.stderr


def test_swap_reset_unreadable_meminfo_refused(fake):
    fake["meminfo"].write_text("garbage\n")
    script = (f'source "{HELPER}"; PATH="{fake["bin"]}:/usr/bin:/bin"; '
              f'MEMINFO="{fake["meminfo"]}"; main swap-reset')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert r.returncode == 2 and not fake["log"].exists()


@pytest.mark.parametrize("env,what", [({"FAKE_SWAPOFF_RC": "1"}, "swapoff rc=1"),
                                      ({"FAKE_TIMEOUT": "1"}, "swapoff rc=124"),
                                      ({"FAKE_SWAPON_RC": "3"}, "swapon rc=3")])
def test_swapon_always_runs_and_failure_is_non_zero(fake, env, what):
    r, calls = run(fake, "swap-reset", avail_kb=10 * GIB_KB, total_kb=8 * GIB_KB,
                   free_kb=7 * GIB_KB, env=env)
    assert r.returncode == 1
    assert calls[-1] == "swapon -a", "swapon runs even when swapoff failed"
    assert what in r.stdout and len(r.stdout.strip().splitlines()) == 1


def test_sourcing_runs_nothing(fake):
    r = subprocess.run(["bash", "-c", f'source "{HELPER}"; echo sourced'],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "sourced"


def test_sudoers_example_allows_swap_reset_exactly():
    """In sudoers, a command with arguments matches those arguments exactly."""
    text = open(os.path.join(os.path.dirname(HELPER), "sudoers.example")).read()
    lines = [x for x in text.splitlines() if "swap-reset" in x and not x.startswith("#")]
    assert len(lines) == 1 and "*" not in lines[0]
    assert "/usr/local/sbin/bench-root-helper swap-reset" in lines[0]
