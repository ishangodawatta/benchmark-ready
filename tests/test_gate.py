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
