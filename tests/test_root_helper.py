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


# cpu-energy ---------------------------------------------------------------------------------
def _zone(root, name, label, uj, rng="262143328850"):
    d = root / name
    d.mkdir()
    (d / "name").write_text(label + "\n")
    (d / "energy_uj").write_text(f"{uj}\n")
    (d / "max_energy_range_uj").write_text(f"{rng}\n")
    return d


def run_energy(tmp_path, *args, now_ns=5_000_000_000):
    """A fake clock (`date +%s%N`) and `sleep` that only logs; the lock file in tmp."""
    bin_ = tmp_path / "ebin"
    if not bin_.exists():
        bin_.mkdir()
        (bin_ / "date").write_text('#!/bin/bash\necho "${FAKE_NOW_NS}"\n')
        (bin_ / "sleep").write_text(f'#!/bin/bash\necho "$1" >> "{tmp_path / "slept"}"\n')
        for f in ("date", "sleep"):
            (bin_ / f).chmod(0o755)
    script = (f'source "{HELPER}"; PATH="{bin_}:/usr/bin:/bin"; '
              f'POWERCAP="{tmp_path / "powercap"}"; ENERGY_LOCK="{tmp_path / "energy.lock"}"; '
              'main "$@"')
    return subprocess.run(["bash", "-c", script, "helper", *args], capture_output=True,
                          text=True, env={**os.environ, "FAKE_NOW_NS": str(now_ns)})


@pytest.fixture
def powercap(tmp_path):
    root = tmp_path / "powercap"
    root.mkdir()
    (root / "intel-rapl").mkdir()  # the control type, not a zone
    _zone(root, "intel-rapl:0", "package-0", 1000)
    _zone(root, "intel-rapl:0:0", "core", 400999)       # rounded down to whole mJ
    _zone(root, "intel-rapl:0:1", "uncore", 50)
    _zone(root, "intel-rapl:1", "psys", 3000)
    return root


def test_cpu_energy_prints_one_line_per_zone(tmp_path, powercap):
    before = {p: p.read_bytes() for p in powercap.rglob("*") if p.is_file()}
    r = run_energy(tmp_path, "cpu-energy")
    assert not (tmp_path / "slept").exists(), "the first read does not wait"
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "intel-rapl:0 package-0 1000 262143328850",
        "intel-rapl:0:0 core 400000 262143328850",
        "intel-rapl:0:1 uncore 0 262143328850",
        "intel-rapl:1 psys 3000 262143328850"]
    after = {p: p.read_bytes() for p in powercap.rglob("*") if p.is_file()}
    assert before == after, "writes nothing"


def test_cpu_energy_takes_no_arguments(tmp_path, powercap):
    r = run_energy(tmp_path, "cpu-energy", "intel-rapl:0")
    assert r.returncode == 2 and "usage: cpu-energy" in r.stderr and r.stdout == ""


def test_cpu_energy_rejects_bad_zones(tmp_path, powercap):
    _zone(powercap, "intel-rapl:0;touch x", "evil", 1)         # not the zone pattern
    _zone(powercap, "intel-rapl:0:0:0", "deep", 1)             # too deep
    _zone(powercap, "intel-rapl:2", "pkg $(id)", 1)            # malicious name
    _zone(powercap, "intel-rapl:3", "package-1", "12ab")       # not a counter
    _zone(powercap, "intel-rapl:4", "package-2", 5, rng="-1")  # bad range
    (powercap / "intel-rapl:5").mkdir()                        # unreadable: no files
    r = run_energy(tmp_path, "cpu-energy")
    assert r.returncode == 0
    zones = [x.split()[0] for x in r.stdout.splitlines()]
    assert zones == ["intel-rapl:0", "intel-rapl:0:0", "intel-rapl:0:1", "intel-rapl:1"]
    assert "id" not in r.stdout and not (tmp_path / "x").exists()
    assert "skipped" in r.stderr


def test_cpu_energy_with_no_zones_fails(tmp_path):
    (tmp_path / "powercap").mkdir()
    r = run_energy(tmp_path, "cpu-energy")
    assert r.returncode == 2 and r.stdout == ""


def test_sudoers_example_allows_cpu_energy_exactly():
    text = open(os.path.join(os.path.dirname(HELPER), "sudoers.example")).read()
    lines = [x for x in text.splitlines() if "cpu-energy" in x and not x.startswith("#")]
    assert len(lines) == 1 and "*" not in lines[0]


def test_cpu_energy_at_most_one_read_per_second(tmp_path, powercap):
    lock = tmp_path / "energy.lock"
    r = run_energy(tmp_path, "cpu-energy", now_ns=10_000_000_000)
    assert r.returncode == 0 and lock.read_text().strip() == "10000000000"
    assert oct(lock.stat().st_mode & 0o777) == "0o600"
    r = run_energy(tmp_path, "cpu-energy", now_ns=10_300_000_000)   # 0.3 s later
    assert r.returncode == 0
    assert (tmp_path / "slept").read_text().split() == ["0.700000000"]
    r = run_energy(tmp_path, "cpu-energy", now_ns=12_000_000_000)   # 1.7 s later
    assert (tmp_path / "slept").read_text().split() == ["0.700000000"], "no second wait"


def test_cpu_energy_holds_an_exclusive_lock(tmp_path, powercap):
    """A second reader waits for the lock (flock on the root-owned lock file)."""
    lock = tmp_path / "energy.lock"
    lock.write_text("0\n")
    holder = subprocess.Popen(["flock", str(lock), "sleep", "1"])
    time.sleep(0.2)
    t0 = time.monotonic()
    r = run_energy(tmp_path, "cpu-energy", now_ns=99_000_000_000)
    holder.wait()
    assert r.returncode == 0 and time.monotonic() - t0 >= 0.5


# swappiness ---------------------------------------------------------------------------------
def run_swappiness(tmp_path, *args, start="60"):
    f = tmp_path / "swappiness"
    f.write_text(start + "\n")
    script = f'source "{HELPER}"; SWAPPINESS="{f}"; main "$@"'
    r = subprocess.run(["bash", "-c", script, "helper", *args], capture_output=True,
                       text=True)
    return r, f.read_text().strip()


@pytest.mark.parametrize("value", ["0", "10", "100", "200"])
def test_swappiness_sets_the_value(tmp_path, value):
    r, now = run_swappiness(tmp_path, "swappiness", value)
    assert r.returncode == 0, r.stderr
    assert now == value and r.stdout.strip() == f"swappiness: 60 -> {value}"


@pytest.mark.parametrize("args", [["swappiness"], ["swappiness", "201"],
                                  ["swappiness", "-1"], ["swappiness", "1e2"],
                                  ["swappiness", "010"], ["swappiness", ""],
                                  ["swappiness", "10", "20"], ["swappiness", "10;id"]])
def test_swappiness_rejects_anything_else(tmp_path, args):
    r, now = run_swappiness(tmp_path, *args)
    assert r.returncode == 2 and now == "60" and r.stdout == ""


def test_status_shows_swappiness(tmp_path):
    f = tmp_path / "swappiness"
    f.write_text("10\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text("#!/bin/sh\necho 210, 2100, 0x1\n")
    (bin_ / "nvidia-smi").chmod(0o755)
    script = (f'source "{HELPER}"; SWAPPINESS="{f}"; PATH="{bin_}:$PATH"; '
              f'NO_TURBO=/nonexistent; main status')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert r.returncode == 0 and "swappiness=10" in r.stdout.splitlines()


def test_sudoers_example_allows_swappiness():
    text = open(os.path.join(os.path.dirname(HELPER), "sudoers.example")).read()
    lines = [x for x in text.splitlines() if "swappiness" in x and not x.startswith("#")]
    assert len(lines) == 1
    assert "/usr/local/sbin/bench-root-helper swappiness *" in lines[0]
