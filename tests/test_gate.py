import pytest
from benchmark_ready import cgroups, gate, lease
from benchmark_ready.quiet import Quiet

OWN = "/user.slice/app.slice/bench-s1.service"


def setup(machine, prof):
    q = Quiet(machine, prof)
    q.on(lease.owner_for_unit("bench-s1.service", "tok1", "s1"))
    return q


def advance(machine, procs=(), live=None, idle_frac=0.99):
    """On the gate's sleep: processes and cgroups accrue CPU."""
    def hook(t):
        for pid, comm, ticks, cg in procs:
            machine.add_proc(pid, comm, ticks, cg)
        for cg, s in (live or {}).items():
            machine.set_cgroup_cpu(cg, s)
        machine.set_cpu(total=1000 + 20000, idle=990 + int(20000 * idle_frac))
    machine.on_sleep = hook


def run(machine, prof, q, **kw):
    return gate.check(machine, prof, q, "tok1", "s1", 600, **kw)


def test_quiet_machine_passes(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    r = run(machine, prof, q)
    assert r["verdict"] == "pass", r["reasons"]


def test_busy_process_waits(machine, prof):
    q = setup(machine, prof)
    machine.add_proc(321, "stress", 0, "/user.slice/x.scope")
    advance(machine, procs=[(321, "stress", 1000, "/user.slice/x.scope")])
    r = run(machine, prof, q)
    assert r["verdict"] == "wait" and any("stress(321)" in x for x in r["reasons"])


def test_own_busy_process_exempt_and_not_counted_against_idle(machine, prof):
    q = setup(machine, prof)
    machine.add_proc(322, "llama-server", 0, OWN)
    advance(machine, procs=[(322, "llama-server", 2000, OWN)], idle_frac=0.9)
    r = run(machine, prof, q)
    assert r["verdict"] == "pass", r["reasons"]


def test_substring_names_do_not_exempt(machine, prof):
    q = setup(machine, prof)
    machine.add_proc(323, "stop-assistant", 0, "/user.slice/x.scope")
    advance(machine, procs=[(323, "stop-assistant", 1000, "/user.slice/x.scope")])
    assert run(machine, prof, q)["verdict"] == "wait"


def test_live_service_busy_waits_but_may_exist(machine, prof):
    q = setup(machine, prof)
    cg = "/user.slice/app.slice/assistant.service"
    machine.add_proc(400, "assistant", 0, cg)
    advance(machine, procs=[(400, "assistant", 1, cg)], live={cg: 10.01})
    assert run(machine, prof, q)["verdict"] == "pass"
    advance(machine, live={cg: 13.0})
    r = run(machine, prof, q)
    assert r["verdict"] == "wait" and any("assistant.service busy" in x for x in r["reasons"])


def test_ollama_loaded_waits_and_unreachable_waits(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    machine.ollama = ["some-model"]
    assert run(machine, prof, q)["verdict"] == "wait"
    machine.ollama = None
    assert run(machine, prof, q)["verdict"] == "wait"


def test_timer_due_waits_with_wait_until(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    machine.timers = [{"unit": "sync.timer", "next": machine.t + 300}]
    r = run(machine, prof, q)
    assert r["verdict"] == "wait" and r["wait_until"] > machine.t


def test_expected_mask_lost_aborts(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    machine.units["indexer.service"]["load"] = "loaded"
    assert run(machine, prof, q)["verdict"] == "abort"


def test_missing_temperature_aborts(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    machine.cpu_temp = None
    machine.sync_sensors()
    r = run(machine, prof, q)
    assert r["verdict"] == "abort" and any("unreadable" in x for x in r["reasons"])


def test_vram_reference(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    assert run(machine, prof, q, vram_ref_mib=7040)["verdict"] == "pass"
    assert run(machine, prof, q, vram_ref_mib=7200)["verdict"] == "wait"


def test_foreign_gpu_process_waits(machine, prof):
    q = setup(machine, prof)
    machine.add_proc(600, "game", 0, "/user.slice/x.scope")
    machine.gpu_apps = [(600, "/usr/bin/game", 500)]
    advance(machine)
    assert run(machine, prof, q)["verdict"] == "wait"


def test_swap_activity_waits(machine, prof):
    q = setup(machine, prof)
    def hook(t):
        machine.write("/proc/vmstat", "pswpin 100\npswpout 20\n")
        machine.set_cpu(total=21000, idle=20800)
    machine.on_sleep = hook
    assert run(machine, prof, q)["verdict"] == "wait"


def test_not_on_or_other_token_aborts(machine, prof):
    from benchmark_ready.quiet import Quiet as Q
    q = Q(machine, prof)
    advance(machine)
    assert run(machine, prof, q)["verdict"] == "abort"
    q.on(lease.owner_for_unit("bench-s9.service", "other", "s9"))
    assert run(machine, prof, q)["verdict"] == "abort"


def test_forbidden_process_waits(machine, prof):
    q = setup(machine, prof)
    machine.add_proc(700, "apt-get", 0, "/system.slice/apt.service")
    advance(machine)
    assert run(machine, prof, q)["verdict"] == "wait"


def test_drift_waits(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    machine.containers["d" * 64]["running"] = True
    assert run(machine, prof, q)["verdict"] == "wait"


def test_own_deadman_timer_ignored(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    machine.timers = [{"unit": "bench-s1-deadman.timer", "next": machine.t + 30, "user": True}]
    assert run(machine, prof, q)["verdict"] == "pass"


def test_live_service_restart_waits(machine, prof):
    q = setup(machine, prof)
    advance(machine, live={"/user.slice/app.slice/assistant.service": 0.1})
    r = run(machine, prof, q)
    assert r["verdict"] == "wait" and any("restarted" in x for x in r["reasons"])


def test_similar_session_name_is_not_exempt(machine, prof):
    """Own processes are matched on whole unit names under the session's marker: session
    s1 does not exempt s10, and nothing outside the marker (an agent's own shell) is own."""
    assert cgroups.is_own_cgroup("bench-s1", "/u/app.slice/bench-s1.service")
    assert cgroups.is_own_cgroup("bench-s1", "/u/app.slice/bench-s1-srv-3.service")
    assert cgroups.is_own_cgroup("bench-s1", "/u/app.slice/bench-s1-deadman.service")
    assert not cgroups.is_own_cgroup("bench-s1", "/u/app.slice/bench-s10.service")
    assert not cgroups.is_own_cgroup("bench-s1", "/u/app.slice/bench-s1x.service")
    assert not cgroups.is_own_cgroup("bench-s1", "/u/app.slice/other.service")
    assert not cgroups.is_own_cgroup("bench-s1", "/u/session-2.scope")


def test_every_unit_under_the_marker_is_own():
    """A lease's units (`with`, exec, sampler, baseline) are all named
    `<prefix>-<session>-*.service` or `.scope`; every one of them is the benchmark's own."""
    for unit in ("bench-s1-x.service", "bench-s1-exec-llama.service",
                 "bench-s1-win-w0001.service", "bench-s1-run.scope"):
        assert cgroups.is_own_cgroup("bench-s1", f"/u/app.slice/{unit}/sub"), unit
    assert not cgroups.is_own_cgroup("bench-s1", "/u/app.slice/bench-s1-.service")
    assert not cgroups.is_own_cgroup("bench-s1", "/u/app.slice/bench-s1-x.timer")
    assert not cgroups.is_own_cgroup(None, "/u/app.slice/bench-s1.service")


# defer: the kinds a caller may leave out of the verdict -------------------------------------
def _timer(machine, prof):
    machine.timers = [{"unit": "sync.timer", "next": machine.t + 300}]
    advance(machine)
    return "sync.timer"


def _swap(machine, prof):
    machine.write("/proc/vmstat", "pswpin 10\npswpout 20\n")

    def hook(t):
        machine.write("/proc/vmstat", "pswpin 100\npswpout 20\n")
        machine.set_cpu(total=21000, idle=20800)
    machine.on_sleep = hook
    return "swapping"


def _busy(machine, prof):
    machine.add_proc(321, "stress", 0, "/user.slice/x.scope")
    advance(machine, procs=[(321, "stress", 1000, "/user.slice/x.scope")])
    return "stress(321)"


def _forbidden(machine, prof):
    machine.add_proc(700, "apt-get", 0, "/system.slice/apt.service")
    advance(machine)
    return "forbidden"


def _cpu_idle(machine, prof):
    advance(machine, idle_frac=0.5)
    return "idle (need"


def _live_busy(machine, prof):
    machine.set_cgroup_cpu("/user.slice/app.slice/assistant.service", 10)
    advance(machine, live={"/user.slice/app.slice/assistant.service": 13.0})
    return "assistant.service busy"


def _gpu_busy(machine, prof):
    machine.gpu["utilization.gpu"] = "60"
    advance(machine)
    return "GPU 60% busy"


def _gpu_foreign(machine, prof):
    machine.add_proc(600, "game", 0, "/user.slice/x.scope")
    machine.gpu_apps = [(600, "/usr/bin/game", 500)]
    advance(machine)
    return "other GPU process"


def _vram(machine, prof):
    advance(machine)
    return "free VRAM"


DEFERRABLE_CASES = {"timer": _timer, "swap": _swap, "busy": _busy, "forbidden": _forbidden,
                    "cpu_idle": _cpu_idle, "live_busy": _live_busy, "gpu_busy": _gpu_busy,
                    "gpu_foreign": _gpu_foreign, "vram": _vram}


def test_every_deferrable_kind_has_a_case():
    assert set(DEFERRABLE_CASES) == gate.DEFERRABLE


@pytest.mark.parametrize("kind", sorted(DEFERRABLE_CASES))
def test_default_counts_every_reason_and_defer_leaves_it_out(machine, prof, kind):
    q = setup(machine, prof)
    vram = 7200 if kind == "vram" else None

    def again():  # the counters start again before each check
        machine.set_cpu(total=1000, idle=990)
        return DEFERRABLE_CASES[kind](machine, prof)
    needle = again()
    r = run(machine, prof, q, vram_ref_mib=vram)
    assert r["verdict"] == "wait" and any(needle in x for x in r["reasons"]), r["reasons"]
    assert "deferred" not in r, "the default output is unchanged"
    if kind == "timer":
        assert r["wait_until"] > machine.t
    again()
    d = run(machine, prof, q, vram_ref_mib=vram, defer=gate.DEFERRABLE)
    assert d["verdict"] == "pass", d["reasons"]
    assert d["reasons"] == [] and any(needle in x for x in d["deferred"]), d
    assert d["wait_until"] is None, "a deferred timer is not waited for"
    again()
    only = run(machine, prof, q, vram_ref_mib=vram, defer=frozenset({kind}))
    assert only["verdict"] == "pass" and only["deferred"], only["reasons"]


def test_wait_for_passes_deferred_reasons_without_waiting(machine, prof):
    q = setup(machine, prof)
    _timer(machine, prof)
    r = gate.wait_for(machine, prof, q, "tok1", "s1", 600, defer=gate.DEFERRABLE)
    assert r["verdict"] == "pass" and r["waited_s"] < prof["gate"]["poll_s"]
    assert any("sync.timer" in x for x in r["deferred"])


def test_only_deferrable_kinds_may_be_deferred(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    for kind in ("drift", gate.UNREADABLE, "ollama", "live_restart", "powerd", "power"):
        with pytest.raises(ValueError):
            run(machine, prof, q, defer=frozenset({kind}))


def _unreadable_timers(machine, prof, mp):
    mp.setattr(gate.probe, "timers", lambda host: None)
    return "cannot list timers"


def _unreadable_swap(machine, prof, mp):
    machine.remove("/proc/vmstat")
    return "cannot read swap activity"


def _unreadable_idle(machine, prof, mp):
    mp.setattr(gate.probe, "cpu_times", lambda host: None)
    return "cannot read CPU idle"


def _unreadable_live(machine, prof, mp):
    mp.setattr(gate, "cgroup_cpu", lambda host, live: {k: None for k in live})
    return "cannot read CPU of live service"


def _unreadable_gpu_apps(machine, prof, mp):
    mp.setattr(gate.probe, "gpu_apps", lambda host: None)
    return "cannot list GPU processes"


def _unreadable_gpu_util(machine, prof, mp):
    machine.gpu["utilization.gpu"] = "[N/A]"
    return "cannot read GPU utilisation"


def _drift(machine, prof, mp):
    machine.containers["d" * 64]["running"] = True
    return "container restarted"


def _ollama_loaded(machine, prof, mp):
    machine.ollama = ["some-model"]
    return "Ollama has models loaded"


def _ollama_unreachable(machine, prof, mp):
    machine.ollama = None
    return "cannot ask Ollama"


@pytest.mark.parametrize("case", [_unreadable_timers, _unreadable_swap, _unreadable_idle,
                                  _unreadable_live, _unreadable_gpu_apps,
                                  _unreadable_gpu_util, _drift, _ollama_loaded,
                                  _ollama_unreachable], ids=lambda f: f.__name__[1:])
def test_never_deferred(machine, prof, monkeypatch, case):
    """Drift, a value that cannot be read and Ollama's loaded models count whatever is
    deferred: a value that cannot be read is never a pass."""
    q = setup(machine, prof)
    advance(machine)
    needle = case(machine, prof, monkeypatch)
    r = run(machine, prof, q, defer=gate.DEFERRABLE)
    assert r["verdict"] == "wait" and any(needle in x for x in r["reasons"]), r["reasons"]
    assert not any(needle in x for x in r["deferred"])


def test_unreadable_free_vram_is_never_deferred(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    machine.gpu["memory.free"] = "[N/A]"
    r = run(machine, prof, q, vram_ref_mib=7000, defer=gate.DEFERRABLE)
    assert r["verdict"] == "wait" and any("cannot read free VRAM" in x for x in r["reasons"])


def test_aborts_are_never_deferred(machine, prof):
    q = setup(machine, prof)
    advance(machine)
    machine.units["indexer.service"]["load"] = "loaded"
    _timer(machine, prof)
    r = run(machine, prof, q, defer=gate.DEFERRABLE)
    assert r["verdict"] == "abort" and any("indexer" in x for x in r["reasons"])
