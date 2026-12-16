"""The root helper's swap-reset verb, exercised without root: the file is sourced (which
defines its functions without running them) into a shell whose PATH points at fake
timeout, swapoff and swapon, and whose MEMINFO points at a fake /proc/meminfo. The real
helper is never run and sudo is never called."""
import os
import shutil
import signal
import subprocess
import time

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


def run(fake, *args, avail_kb, total_kb, free_kb, env=None, mem_total_kb=32000000):
    fake["meminfo"].write_text(f"MemTotal: {mem_total_kb} kB\nMemAvailable: {avail_kb} kB\n"
                               f"SwapTotal: {total_kb} kB\nSwapFree: {free_kb} kB\n")
    script = (f'source "{HELPER}"; PATH="{fake["bin"]}:/usr/bin:/bin"; '
              f'MEMINFO="{fake["meminfo"]}"; main "$@"')
    r = subprocess.run(["bash", "-c", script, "helper", *args], capture_output=True,
                       text=True, env={**os.environ, **(env or {})})
    calls = fake["log"].read_text().splitlines() if fake["log"].exists() else []
    return r, calls


def test_swap_reset_runs_swapoff_then_swapon(fake):
    r, calls = run(fake, "swap-reset", avail_kb=12 * GIB_KB, total_kb=8 * GIB_KB,
                   free_kb=7 * GIB_KB)
    assert r.returncode == 0, r.stderr
    assert calls == ["timeout 600", "swapoff -a", "swapon -a"]
    assert len(r.stdout.strip().splitlines()) == 1 and "swap-reset: ok" in r.stdout


def test_swap_reset_takes_no_arguments(fake):
    r, calls = run(fake, "swap-reset", "-a", avail_kb=10 * GIB_KB, total_kb=1, free_kb=1)
    assert r.returncode == 2 and "usage: swap-reset" in r.stderr and calls == []


@pytest.mark.parametrize("mem_total_kb,used_kb,margin_kb", [
    (32000000, 3 * GIB_KB, 4 * GIB_KB),            # 4 GiB floor (10% of RAM is less)
    (64000000, 3 * GIB_KB, 6400000),               # 10% of MemTotal
    (32000000, 20 * GIB_KB, 5 * GIB_KB),           # 25% of the swap in use
])
def test_swap_reset_headroom_boundary(fake, mem_total_kb, used_kb, margin_kb):
    """Refused unless MemAvailable >= swap used + max(4 GiB, 10% MemTotal, 25% used)."""
    total = 32 * GIB_KB
    r, calls = run(fake, "swap-reset", avail_kb=used_kb + margin_kb - 1, total_kb=total,
                   free_kb=total - used_kb, mem_total_kb=mem_total_kb)
    assert r.returncode == 2 and "refused" in r.stderr and calls == []
    r, calls = run(fake, "swap-reset", avail_kb=used_kb + margin_kb, total_kb=total,
                   free_kb=total - used_kb, mem_total_kb=mem_total_kb)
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
    r, calls = run(fake, "swap-reset", avail_kb=12 * GIB_KB, total_kb=8 * GIB_KB,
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


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT,
                                 signal.SIGTSTP])
def test_signal_during_swapoff_still_turns_swap_back_on(fake, tmp_path, sig):
    """sudo passes SIGTERM or SIGHUP on to the helper: it must not die between swapoff
    and swapon and leave the machine without swap."""
    started, go = tmp_path / "started", tmp_path / "go"
    slow = tmp_path / "bin" / "swapoff"
    slow.write_text(f'#!/bin/bash\necho "swapoff $*" >> "{fake["log"]}"\ntouch "{started}"\n'
                    f'for _ in $(seq 100); do [ -e "{go}" ] && exit 0; sleep 0.05; done\n'
                    'exit 0\n')
    fake["meminfo"].write_text(f"MemTotal: 32000000 kB\nMemAvailable: {12 * GIB_KB} kB\n"
                               f"SwapTotal: {8 * GIB_KB} kB\nSwapFree: {7 * GIB_KB} kB\n")
    script = (f'source "{HELPER}"; PATH="{fake["bin"]}:/usr/bin:/bin"; '
              f'MEMINFO="{fake["meminfo"]}"; main swap-reset')
    p = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    for _ in range(100):
        if started.exists():
            break
        time.sleep(0.05)
    assert started.exists()
    try:
        p.send_signal(sig)
        time.sleep(0.2)
        go.touch()
        out, err = p.communicate(timeout=10)
    finally:
        if p.poll() is None:  # a stopped or stuck helper must not outlive the test
            p.send_signal(signal.SIGCONT)
            p.kill()
            p.wait()
    calls = fake["log"].read_text().splitlines()
    assert "swapon -a" in calls, (p.returncode, err)
    assert calls.count("swapon -a") == 1
    assert p.returncode == 0 and "swap-reset: ok" in out


def test_timeout_still_ends_swapoff_with_signals_ignored():
    """The helper ignores HUP, INT, TERM, QUIT, TSTP, TTIN and TTOU around swapoff; GNU
    timeout resets the terminating ones for its child, so the 600 s limit still ends a
    stuck swapoff."""
    t0 = time.monotonic()
    r = subprocess.run(["bash", "-c",
                        "trap '' HUP INT TERM QUIT TSTP TTIN TTOU; timeout 1 sleep 10"],
                       capture_output=True)
    assert r.returncode == 124 and time.monotonic() - t0 < 5
