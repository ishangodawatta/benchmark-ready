"""A lease's first gate (after cool-down, before the command starts): it leaves the
transient conditions to `bench ready`, which the benchmark calls before every window, and
still aborts on faults that need a person and waits for drift, unreadable values and Ollama
with nothing loaded. The lease unit's main program (`leases.run`) is called directly and
`spawn_hook` plays the benchmark's command, as in test_leases."""
import json
import os

import pytest
from benchmark_ready import cli, driver, gate, lease, leasefile, leases, supervise, thermal
from benchmark_ready.quiet import Quiet

ASSISTANT = "/user.slice/app.slice/assistant.service"
FOREIGN = "/user.slice/session-3.scope"


class Machine:
    """What every sleep does: the CPU counters advance with the machine idle, and once a
    condition is set, it keeps going (a busy process keeps using CPU, swap keeps moving)."""

    def __init__(self, m):
        self.m, self.n, self.step = m, 0, None
        m.on_sleep = self.tick

    def tick(self, t):
        self.n += 1
        if self.step:
            self.step(self.m)
        else:
            self.m.set_cpu(total=1000 + self.n * 10000, idle=990 + self.n * 9995)


@pytest.fixture
def m(machine, monkeypatch):
    machine.clock = Machine(machine)
    monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.0)
    return machine


def bench(m, tmp_path, capsys, *argv):
    capsys.readouterr()
    rc = cli.main(["--profile", str(tmp_path / "profile.toml"), *argv], host=m)
    text = capsys.readouterr().out
    return rc, (json.loads(text) if text.strip() else None)


def after_cooldown(monkeypatch, fn):
    """Calls fn once, just after the lease's own cool-down: the state the first gate sees."""
    real = thermal.cooldown
    done = {}

    def cooldown(*a, **k):
        r = real(*a, **k)
        if not done:
            done["x"] = True
            fn()
        return r
    monkeypatch.setattr(thermal, "cooldown", cooldown)


def start(m, prof, tmp_path, capsys, monkeypatch, cond, body=None, extra=()):
    """Starts a lease, sets cond after its cool-down and runs its unit. Returns the unit's
    exit code, the lease file and what the command saw (None if it never ran)."""
    rc, out = bench(m, tmp_path, capsys, "with", "--max", "1h", *extra, "--", "bench-script")
    assert rc == 0, out
    after_cooldown(monkeypatch, lambda: cond(m, prof, monkeypatch))
    seen: dict = {}

    def command(argv, env):
        if "ran" not in seen:
            seen["ran"] = True
            seen["first_gate"] = leasefile.load(prof, out["session"]).get("first_gate")
            seen["status"] = bench(m, tmp_path, capsys, "status")[1]
            if body:
                body(out, seen)
        return 0
    m.spawn_hook = command
    code = leases.run(m, prof, str(tmp_path / "profile.toml"), out["session"],
                      log=lambda s: None)
    return code, leasefile.load(prof, out["session"]), (seen if seen else None)


# Transient conditions: the command starts, `ready` judges them --------------------------------
def _idle_step(m, n):
    m.set_cpu(total=1000 + n * 10000, idle=990 + n * 9995)


def _timer(m, prof, mp):
    m.timers.append({"unit": "backup.timer", "next": m.t + 271, "user": True})


def _swap(m, prof, mp):
    def step(m):
        _idle_step(m, m.clock.n)
        m.write("/proc/vmstat", f"pswpin {10 + m.clock.n * 4}\npswpout 20\n")
    m.clock.step = step


def _busy(m, prof, mp):
    m.add_proc(7001, "stress", 0, FOREIGN)

    def step(m):
        _idle_step(m, m.clock.n)
        m.add_proc(7001, "stress", m.clock.n * 5000, FOREIGN)
    m.clock.step = step


def _cpu_idle(m, prof, mp):
    def step(m):
        n = m.clock.n
        m.set_cpu(total=1000 + n * 10000, idle=990 + n * 5000)
    m.clock.step = step


def _live_busy(m, prof, mp):
    def step(m):
        _idle_step(m, m.clock.n)
        m.add_cgroup_cpu(ASSISTANT, 5.0)
    m.clock.step = step


def _gpu_busy(m, prof, mp):
    m.gpu["utilization.gpu"] = "60"


def _gpu_foreign(m, prof, mp):
    m.add_proc(7002, "game", 0, FOREIGN)
    m.gpu_apps = [(7002, "/usr/bin/game", 500)]


def _forbidden(m, prof, mp):
    m.add_proc(7003, "apt-get", 0, FOREIGN)


TRANSIENT = {"timer": (_timer, "backup.timer"), "swap": (_swap, "swapping"),
             "busy": (_busy, "stress(7001)"), "cpu_idle": (_cpu_idle, "idle (need"),
             "live_busy": (_live_busy, "assistant.service busy"),
             "gpu_busy": (_gpu_busy, "GPU 60% busy"),
             "gpu_foreign": (_gpu_foreign, "other GPU process game(7002)"),
             "forbidden": (_forbidden, "apt-get")}


def test_the_first_gate_defers_every_deferrable_kind():
    assert leases.FIRST_GATE_DEFER == gate.DEFERRABLE
    assert set(TRANSIENT) | {"vram"} == gate.DEFERRABLE, "the first gate reads no VRAM"


@pytest.mark.parametrize("kind", sorted(TRANSIENT))
def test_the_command_starts_promptly_and_ready_still_waits(m, prof, tmp_path, capsys,
                                                         monkeypatch, kind):
    cond, needle = TRANSIENT[kind]

    def body(out, seen):
        if kind == "timer":  # the timer's next elapse; the first one has passed by now
            _timer(m, prof, monkeypatch)
        seen["ready"] = bench(m, tmp_path, capsys, "ready", "--token", out["token"],
                              "--duration", "600", "--wait", "5m")
    code, rec, seen = start(m, prof, tmp_path, capsys, monkeypatch, cond, body)
    assert seen is not None, f"the command did not start: {rec.get('end_reason')}"
    fg = seen["first_gate"]
    assert fg["verdict"] == "pass" and fg["reasons"] == []
    assert any(needle in x for x in fg["deferred"]), fg
    assert fg["waited_s"] < prof["gate"]["poll_s"], "no wait for a deferred reason"
    assert fg["at"]
    assert seen["status"]["lease"]["first_gate"] == fg, "bench status shows it"
    assert rec["first_gate"] == fg and code == 0
    rc, r = seen["ready"]
    if kind == "timer":  # ready waits the timer out within its 5-minute budget
        assert rc == 0 and r["gate"]["waited_s"] >= 250, (rc, r)
    else:
        assert rc == 75 and any(needle in x for x in r["reasons"]), (kind, r)


@pytest.mark.parametrize("kind", ["swap", "busy"])
def test_a_window_without_ready_is_contaminated(m, prof, tmp_path, capsys, monkeypatch,
                                                kind):
    cond, _ = TRANSIENT[kind]

    def body(out, seen):
        tok = out["token"]
        rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        assert rc == 0, o
        m.t += 60
        m.clock.tick(m.t)  # the condition goes on inside the window
        seen["close"] = bench(m, tmp_path, capsys, "window", "close", "--token", tok,
                              "--window", o["window"])
    code, rec, seen = start(m, prof, tmp_path, capsys, monkeypatch, cond, body)
    rc, r = seen["close"]
    assert rc == 1 and r["verdict"] == "contaminated" and r["reasons"], r


# Faults that need a person: exit 4, as before ---------------------------------------------------
def _mask_lost(m, prof, mp):
    m.units["indexer.service"]["load"] = "loaded"


def _masked_running(m, prof, mp):
    m.units["indexer.service"]["active"] = True


def _battery(m, prof, mp):
    m.write("/sys/class/power_supply/AC/online", "0\n")


def _power_profile(m, prof, mp):
    prof["gate"]["power_profile"] = "balanced"


def _powerd(m, prof, mp):
    prof["gate"]["nvidia_powerd"] = "active"


def _cpu_temp(m, prof, mp):
    m.cpu_temp = None
    m.sync_sensors()


def _gpu_temp(m, prof, mp):
    m.gpu["temperature.gpu"] = "[N/A]"


@pytest.mark.parametrize("cond,needle", [
    (_mask_lost, "indexer.service is expected to be masked"),
    (_masked_running, "indexer.service is running"),
    (_battery, "not on mains power"), (_power_profile, "power profile"),
    (_powerd, "nvidia-powerd"), (_cpu_temp, "CPU package temperature unreadable"),
    (_gpu_temp, "GPU temperature unreadable")], ids=lambda x: getattr(x, "__name__", "")[1:])
def test_the_first_gate_still_aborts(m, prof, tmp_path, capsys, monkeypatch, cond, needle):
    def both(m, prof, mp):
        _timer(m, prof, mp)  # a deferred reason alongside does not hide the abort
        cond(m, prof, mp)
    code, rec, seen = start(m, prof, tmp_path, capsys, monkeypatch, both)
    assert seen is None and code == leases.PERSON
    assert rec["first_gate"]["verdict"] == "abort"
    assert any(needle in x for x in rec["first_gate"]["reasons"]), rec["first_gate"]
    assert rec["end_reason"].startswith("prepare failed: gate:")


# Drift, unreadable values, Ollama: still waited for, then 75 ------------------------------------
def _drift(m, prof, mp):
    m.containers["d" * 64]["running"] = True


def _timers_unreadable(m, prof, mp):
    mp.setattr(gate.probe, "timers", lambda host: None)


def _swap_unreadable(m, prof, mp):
    m.remove("/proc/vmstat")


def _gpu_unreadable(m, prof, mp):
    m.gpu["utilization.gpu"] = "[N/A]"


def _gpu_apps_unreadable(m, prof, mp):
    mp.setattr(gate.probe, "gpu_apps", lambda host: None)


def _ollama_unreachable(m, prof, mp):
    m.ollama = None


def _ollama_loaded(m, prof, mp):
    m.ollama = ["other:latest"]


def _declared_model_loaded(m, prof, mp):
    m.ollama = ["m1:latest"]


OLLAMA = ("--subject", "ollama", "--ollama-model", "m1")


@pytest.mark.parametrize("cond,needle,extra", [
    (_drift, "container restarted", ()),
    (_timers_unreadable, "cannot list timers", ()),
    (_swap_unreadable, "cannot read swap activity", ()),
    (_gpu_unreadable, "cannot read GPU utilisation", ()),
    (_gpu_apps_unreadable, "cannot list GPU processes", ()),
    (_ollama_unreachable, "cannot ask Ollama", ()),
    (_ollama_loaded, "Ollama has models loaded", ()),
    (_declared_model_loaded, "Ollama has models loaded", OLLAMA),
], ids=lambda x: getattr(x, "__name__", "")[1:] if callable(x) else None)
def test_the_first_gate_still_waits(m, prof, tmp_path, capsys, monkeypatch, cond, needle,
                                    extra):
    def both(m, prof, mp):
        _forbidden(m, prof, mp)  # a deferred reason that lasts the whole wait
        cond(m, prof, mp)
    code, rec, seen = start(m, prof, tmp_path, capsys, monkeypatch, both, extra=extra)
    assert seen is None and code == leases.NOT_YET
    fg = rec["first_gate"]
    assert fg["verdict"] == "wait" and any(needle in x for x in fg["reasons"]), fg
    assert any("apt-get" in x for x in fg["deferred"])
    assert fg["waited_s"] >= prof["gate"]["wait_max_s"]
    assert "gate still waiting" in rec["end_reason"]


def test_the_first_gates_wait_is_capped_by_the_lease_deadline(m, prof, tmp_path, capsys,
                                                             monkeypatch):
    def late_drift(m, prof, mp):
        rec = leasefile.all_leases(prof)[-1]
        m.t = float(rec["deadline"]) - 100
        _drift(m, prof, mp)
    code, rec, seen = start(m, prof, tmp_path, capsys, monkeypatch, late_drift)
    assert seen is None and code == leases.NOT_YET
    w = rec["first_gate"]["waited_s"]
    assert 100 - 2 * prof["gate"]["sample_s"] <= w <= 100, w
    assert m.t <= float(rec["deadline"]), "the first gate ended before the deadline"


def test_a_first_gate_stopped_mid_wait_is_recorded(m, prof, tmp_path, capsys, monkeypatch):
    def stopped_drift(m, prof, mp):
        _drift(m, prof, mp)
        n = {"i": 0}
        plain = m.sleep

        def sleep(s):
            n["i"] += 1
            if n["i"] == 3:
                raise leases.Stopped("SIGTERM")
            plain(s)
        mp.setattr(m, "sleep", sleep)
    code, rec, seen = start(m, prof, tmp_path, capsys, monkeypatch, stopped_drift)
    assert seen is None
    fg = rec["first_gate"]
    assert fg["interrupted"] is True and fg["verdict"] is None and fg["waited_s"] > 0


# The other callers of the gate judge everything, as before -----------------------------------
def test_bench_gate_still_waits_for_a_timer(m, prof, tmp_path, capsys):
    Quiet(m, prof).on(lease.owner_for_unit("bench-s1.service", "tok1", "s1"))
    m.timers.append({"unit": "backup.timer", "next": m.t + 271, "user": True})
    rc, r = bench(m, tmp_path, capsys, "gate", "--token", "tok1", "--session", "s1",
                  "--duration", "600", "--wait", "0")
    assert rc == 75 and any("backup.timer" in x for x in r["reasons"])
    assert "deferred" not in r


def test_the_session_drivers_gate_still_waits_for_a_timer(m, prof, tmp_path, monkeypatch):
    from test_driver import make_session
    m.timers.append({"unit": "backup.timer", "next": m.t + 300, "user": True})
    seen = []
    real = gate.wait_for

    def wait_for(*a, **k):
        assert not k.get("defer"), "the driver defers nothing"
        r = real(*a, **k)
        seen.append(r)
        return r
    monkeypatch.setattr(gate, "wait_for", wait_for)
    sdir = make_session(prof, tmp_path)
    m.unit("bench-20260101T000000Z-dry.service", active=True)
    d = driver.Driver(m, prof, None, sdir, "tok", "bench-20260101T000000Z-dry.service")
    assert d.run() == 0
    assert seen[0]["verdict"] == "pass" and seen[0]["waited_s"] > 0, \
        "the first slot's gate waited for the timer"
    assert "deferred" not in seen[0] and os.path.isdir(sdir)


# The same gate also runs before the baseline ----------------------------------------------------
def start_with_cond_at_once(m, prof, tmp_path, capsys, monkeypatch, cond):
    """Starts a lease with cond true from the start; counts the baselines measured."""
    rc, out = bench(m, tmp_path, capsys, "with", "--max", "1h", "--", "bench-script")
    assert rc == 0, out
    cond(m, prof, monkeypatch)
    real, n = thermal.baseline, {"baselines": 0}

    def baseline(*a, **k):
        n["baselines"] += 1
        return real(*a, **k)
    monkeypatch.setattr(thermal, "baseline", baseline)
    m.spawn_hook = lambda argv, env: 0
    code = leases.run(m, prof, str(tmp_path / "profile.toml"), out["session"],
                      log=lambda s: None)
    return code, leasefile.load(prof, out["session"]), n["baselines"]


def test_an_abort_is_found_before_the_baseline(m, prof, tmp_path, capsys, monkeypatch):
    code, rec, baselines = start_with_cond_at_once(m, prof, tmp_path, capsys, monkeypatch,
                                                   _masked_running)
    assert code == leases.PERSON and baselines == 0
    assert rec["baseline_gate"]["verdict"] == "abort"
    assert "first_gate" not in rec
    assert rec["end_reason"].startswith("prepare failed: gate:")


def test_a_wait_is_found_before_the_baseline(m, prof, tmp_path, capsys, monkeypatch):
    code, rec, baselines = start_with_cond_at_once(m, prof, tmp_path, capsys, monkeypatch,
                                                   _ollama_loaded)
    assert code == leases.NOT_YET and baselines == 0
    bg = rec["baseline_gate"]
    assert bg["verdict"] == "wait" and any("Ollama has models loaded" in x
                                           for x in bg["reasons"])


def test_a_deferred_kind_does_not_hold_the_baseline(m, prof, tmp_path, capsys, monkeypatch):
    code, rec, baselines = start_with_cond_at_once(m, prof, tmp_path, capsys, monkeypatch,
                                                   _timer)
    assert code == 0 and baselines >= 1
    assert rec["baseline_gate"]["verdict"] == "pass" and rec["baseline_gate"]["deferred"]
    assert rec["first_gate"]["verdict"] == "pass"
