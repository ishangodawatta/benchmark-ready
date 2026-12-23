"""Options of `with` and `prepare` that widen what a lease counts as its own or keeps:
`--keep-project`, `--harness`, containers labelled with the lease's session and
`--subject ollama`. The lease unit's main program (`leases.run`) is called directly and
`spawn_hook` plays the benchmark's command, as in test_leases."""
import json
import os

import pytest
from benchmark_ready import cli, gate, lease, leasefile, leases, supervise
from benchmark_ready.quiet import Quiet


def ticking(machine):
    state = {"n": 0}

    def hook(t):
        state["n"] += 1
        n = state["n"]
        machine.set_cpu(total=1000 + n * 10000, idle=990 + n * 9995)
    machine.on_sleep = hook


@pytest.fixture
def m(machine, monkeypatch):
    ticking(machine)
    monkeypatch.setattr(supervise, "own_cpu_s", lambda: 0.0)
    return machine


def bench(m, tmp_path, capsys, *argv):
    capsys.readouterr()
    rc = cli.main(["--profile", str(tmp_path / "profile.toml"), *argv], host=m)
    text = capsys.readouterr().out
    return rc, (json.loads(text) if text.strip() else None)


def start_with(m, tmp_path, capsys, *extra, cmd=("bench-script",)):
    return bench(m, tmp_path, capsys, "with", "--max", "1h", *extra, "--", *cmd)


def unit_main(m, prof, tmp_path, out):
    return leases.run(m, prof, str(tmp_path / "profile.toml"), out["session"],
                      log=lambda s: None)


def run_with(m, prof, tmp_path, capsys, body, *extra):
    rc, out = start_with(m, tmp_path, capsys, *extra)
    assert rc == 0, out
    seen = {}

    def command(argv, env):
        if "done" not in seen:
            seen["done"] = True
            body(out, seen)
        return 0
    m.spawn_hook = command
    seen["rc"] = unit_main(m, prof, tmp_path, out)
    return out, seen


def lease_rec(prof, out):
    return leasefile.load(prof, out["session"])


def record_of(prof, out, kind):
    with open(os.path.join(lease_rec(prof, out)["dir"], f"record-{kind}.json")) as f:
        return json.load(f)


def running(m, project):
    return [c["running"] for c in m.containers.values() if c["project"] == project]


# --keep-project --------------------------------------------------------------------------------
def test_keep_project_keeps_a_stopped_project_running_for_this_lease_only(m, prof, tmp_path,
                                                                         capsys):
    def body(out, seen):
        st = Quiet(m, prof).state()
        seen["running"] = running(m, "photos")
        seen["state"] = st["lease"]["keep_projects_extra"]
        seen["check"] = Quiet(m, prof).check()
        seen["reconcile"] = Quiet(m, prof).reconcile(out["token"])
        seen["after_reconcile"] = running(m, "photos")
        seen["gate"] = gate.check(m, prof, Quiet(m, prof), out["token"], out["session"], 60)
    out, seen = run_with(m, prof, tmp_path, capsys, body, "--keep-project", "photos")
    assert seen["rc"] == 0
    assert seen["running"] == [True, True] and seen["after_reconcile"] == [True, True]
    assert seen["state"] == ["photos"] and lease_rec(prof, out)["keep_projects"] == ["photos"]
    assert seen["check"] == [] and seen["reconcile"] == []
    assert not any("photos" in r for r in seen["gate"]["reasons"]), seen["gate"]["reasons"]
    assert not any(c[:2] == ["docker", "stop"] and c[-1] in ("d" * 64, "e" * 64)
                   for c in m.calls), "a kept project is never stopped"
    assert Quiet(m, prof).state() is None
    for kind in ("prepare", "restore"):
        r = record_of(prof, out, kind)
        assert r["public"]["bench_mode"]["kept_projects_extra"] == 1
        assert r["private"]["kept_projects_extra"] == ["photos"]
        assert "photos" not in json.dumps(r["public"])

    # The next lease, without the option, stops the project as the profile says.
    def body2(out, seen):
        seen["running"] = running(m, "photos")
    out, seen = run_with(m, prof, tmp_path, capsys, body2)
    assert seen["running"] == [False, False]
    assert record_of(prof, out, "prepare")["public"]["bench_mode"]["kept_projects_extra"] == 0


def test_keep_project_in_a_stop_or_ci_list_is_logged(m, prof, tmp_path, capsys):
    capsys.readouterr()
    rc = cli.main(["--profile", str(tmp_path / "profile.toml"), "with", "--max", "1h",
                   "--keep-project", "photos", "--keep-project", "ci", "--", "x"], host=m)
    err = capsys.readouterr().err
    assert rc == 0
    assert "photos" in err and "stop_projects" in err
    assert "ci" in err and "ci_projects" in err


def test_keep_project_admits_an_unknown_project_under_refuse(m, prof, tmp_path, capsys):
    m.add_container("9" * 64, "scratch-1", "scratch", "app")

    def body(out, seen):
        seen["running"] = running(m, "scratch")
    out, seen = run_with(m, prof, tmp_path, capsys, body, "--keep-project", "scratch")
    assert seen["rc"] == 0 and seen["running"] == [True]
    rc, out = start_with(m, tmp_path, capsys)
    m.spawn_hook = lambda argv, env: 0
    assert unit_main(m, prof, tmp_path, out) == leases.REFUSED, "without it: refused"
    assert "scratch-1" in lease_rec(prof, out)["end_reason"]


@pytest.mark.parametrize("name", ["nosuch", "stopped", ""])
def test_keep_project_must_be_a_running_compose_project(m, prof, tmp_path, capsys, name):
    m.add_container("8" * 64, "stopped-1", "stopped", "app", running=False)
    for argv in (["with", "--max", "1h", "--keep-project", name, "--", "x"],
                 ["prepare", "--max", "1h", "--idle", "10m", "--keep-project", name]):
        rc, out = bench(m, tmp_path, capsys, *argv)
        assert rc == 2 and "--keep-project" in out["error"], out
    assert not m.started_units and not leasefile.all_leases(prof)


def test_restore_paths_see_the_extra_kept_projects(m, prof, tmp_path, capsys):
    """The dead-man, recover and a plain `quiet off` read the set from the quiet state."""
    rc, out = start_with(m, tmp_path, capsys, "--keep-project", "photos")
    rec = lease_rec(prof, out)
    q = Quiet(m, prof)
    q.on(lease.owner_for_unit(out["unit"], out["token"], out["session"]),
         lease_part=leases.quiet_lease(rec))
    assert running(m, "photos") == [True, True]
    assert Quiet(m, prof).check() == []
    m.units[out["unit"]]["active"] = False  # rebooted: the unit is gone
    assert bench(m, tmp_path, capsys, "recover")[0] == 0
    assert Quiet(m, prof).state() is None and running(m, "photos") == [True, True]


# --harness -------------------------------------------------------------------------------------
@pytest.fixture
def repos(m, tmp_path):
    """bench.py's own repository is clean; the caller's is at `caller`."""
    caller = str(tmp_path / "caller-repo")
    m.git_repos = {supervise.REPO: {"commit": "b" * 40, "dirty": False},
                   caller: {"commit": "c" * 40, "dirty": False}}
    return caller


def public_record(m, tmp_path, capsys, out):
    rc, pub = bench(m, tmp_path, capsys, "record", "--token", out["token"], "--public")
    assert rc == 0, pub
    return pub


def test_harness_records_the_callers_commit_and_a_clean_run_is_publishable(m, prof, tmp_path,
                                                                           capsys, repos):
    def body(out, seen):
        seen["pub"] = public_record(m, tmp_path, capsys, out)
    out, seen = run_with(m, prof, tmp_path, capsys, body, "--harness", repos)
    pub = seen["pub"]
    assert pub["public"]["harness"]["caller"] == {"commit": "c" * 40, "dirty": False}
    assert pub["public"]["harness"]["commit"] == "b" * 40, "bench.py's own, as before"
    assert pub["publishable"] is True and pub["not_publishable_because"] == []
    assert repos not in json.dumps(pub), "the path is private"
    assert lease_rec(prof, out)["harness_dir"] == repos
    for kind in ("prepare", "restore"):
        r = record_of(prof, out, kind)
        assert r["public"]["harness"]["caller"] == {"commit": "c" * 40, "dirty": False}
        assert r["private"]["harness_dir"] == repos
        assert repos not in json.dumps(r["public"])


def test_a_caller_tree_dirty_at_lease_start_is_never_publishable(m, prof, tmp_path, capsys,
                                                                 repos):
    m.git_repos[repos]["dirty"] = True

    def body(out, seen):
        m.git_repos[repos]["dirty"] = False  # committed afterwards: too late
        seen["pub"] = public_record(m, tmp_path, capsys, out)
    out, seen = run_with(m, prof, tmp_path, capsys, body, "--harness", repos)
    pub = seen["pub"]
    assert pub["public"]["harness"]["caller"]["dirty"] is True
    assert pub["publishable"] is False
    assert any("lease start" in w for w in pub["not_publishable_because"])
    assert record_of(prof, out, "restore")["publishable"] is False


def test_a_caller_tree_dirty_at_record_is_not_publishable(m, prof, tmp_path, capsys, repos):
    def body(out, seen):
        seen["before"] = public_record(m, tmp_path, capsys, out)
        m.git_repos[repos]["dirty"] = True
        seen["after"] = public_record(m, tmp_path, capsys, out)
    out, seen = run_with(m, prof, tmp_path, capsys, body, "--harness", repos)
    assert seen["before"]["publishable"] is True
    after = seen["after"]
    assert after["publishable"] is False
    assert after["public"]["harness"]["caller"]["dirty"] is False, "as at lease start"
    assert any("at record" in w for w in after["not_publishable_because"])
    assert not any("lease start" in w for w in after["not_publishable_because"])


def test_benchs_own_dirty_tree_still_blocks_publishing(m, prof, tmp_path, capsys, repos):
    m.git_repos[supervise.REPO]["dirty"] = True

    def body(out, seen):
        seen["pub"] = public_record(m, tmp_path, capsys, out)
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    pub = seen["pub"]
    assert pub["public"]["harness"]["caller"] is None
    assert pub["publishable"] is False
    assert pub["not_publishable_because"] == [
        "harness had uncommitted changes at lease start",
        "harness had uncommitted changes"]


def test_harness_must_be_a_git_repository(m, prof, tmp_path, capsys, repos):
    other = str(tmp_path / "not-a-repo")
    for argv in (["with", "--max", "1h", "--harness", other, "--", "x"],
                 ["prepare", "--max", "1h", "--idle", "10m", "--harness", other]):
        rc, out = bench(m, tmp_path, capsys, *argv)
        assert rc == 2 and "--harness" in out["error"], out
    assert not m.started_units and not leasefile.all_leases(prof)


def test_harness_is_taken_as_an_absolute_path(m, prof, tmp_path, capsys, repos, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc, out = start_with(m, tmp_path, capsys, "--harness", "caller-repo")
    assert rc == 0, out
    assert lease_rec(prof, out)["harness_dir"] == repos


# Containers labelled with the lease's session -----------------------------------------------
LABEL = "benchmark-ready.session"


def labelled(m, cid, name, session, running=True, project=None, started=None):
    m.add_container(cid, name, project, "app", running=running, labels={LABEL: session},
                    started=started)
    cg = f"/system.slice/docker-{cid}.scope"
    return cg


def window(m, tmp_path, capsys, tok, during=None, seconds=60):
    rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
    assert rc == 0, o
    m.t += seconds
    if during:
        during()
    return bench(m, tmp_path, capsys, "window", "close", "--token", tok, "--window",
                 o["window"])


def test_a_container_labelled_with_the_lease_is_its_own(m, prof, tmp_path, capsys):
    def body(out, seen):
        tok, s = out["token"], out["session"]
        cg = labelled(m, "1" * 64, "bench-test-db", s)
        seen["check"] = Quiet(m, prof).check()
        seen["reconcile"] = Quiet(m, prof).reconcile(tok)

        def busy():  # the benchmark's own container, busy during the window
            m.add_proc(7301, "postgres", 3000, cg)
            m.add_cgroup_cpu(cg, 30.0)
        seen["window"] = window(m, tmp_path, capsys, tok, busy)
        seen["gate"] = gate.check(m, prof, Quiet(m, prof), tok, s, 60)
        m.gpu_apps = [(7301, "postgres", 100)]
        seen["gate_gpu"] = gate.check(m, prof, Quiet(m, prof), tok, s, 60)
        m.gpu_apps = []
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["check"] == [] and seen["reconcile"] == []
    rc, r = seen["window"]
    assert rc == 0, r["reasons"]
    assert r["counters"]["foreign_cpu_s"] == 0
    assert f"/system.slice/docker-{'1' * 64}.scope" in r["counters"]["own_cgroups"]
    assert not any("postgres" in x for x in seen["gate"]["reasons"]), seen["gate"]["reasons"]
    assert not any("GPU process" in x for x in seen["gate_gpu"]["reasons"])


@pytest.mark.parametrize("other", ["lease-other-0000", "ended"])
def test_a_container_labelled_with_another_session_is_not_own(m, prof, tmp_path, capsys,
                                                              other):
    def body(out, seen):
        tok, s = out["token"], out["session"]
        if other == "ended":  # this lease's session string, one character off
            name = s[:-1] + ("0" if s[-1] != "0" else "1")
        else:
            name = other
        cg = labelled(m, "2" * 64, "someone-else", name)
        seen["check"] = Quiet(m, prof).check()
        seen["open"] = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        m.containers.pop("2" * 64)
        rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        m.t += 60
        labelled(m, "2" * 64, "someone-else", name)
        m.add_proc(7302, "worker", 3000, cg)
        m.add_cgroup_cpu(cg, 30.0)
        seen["close"] = bench(m, tmp_path, capsys, "window", "close", "--token", tok,
                              "--window", o["window"])
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["check"] == ["new container running: someone-else"]
    assert seen["open"][0] == 75
    rc, r = seen["close"]
    assert rc == 1 and any("someone-else" in x for x in r["reasons"])
    assert any("foreign CPU" in x for x in r["reasons"])
    assert "2" * 64 in m.containers, "another session's container is never removed"
    assert not any(c[:2] == ["docker", "rm"] for c in m.calls)


def test_quiet_on_exempts_only_the_leases_own_labelled_containers(m, prof):
    labelled(m, "3" * 64, "own-1", "lease-a")
    q = Quiet(m, prof)
    st = q.on(lease.owner_for_unit("bench-lease-a.service", "tok", "lease-a"),
              lease_part={"session": "lease-a", "keep_projects_extra": []})
    assert m.containers["3" * 64]["running"], "not stopped"
    assert not any(c["id"] == "3" * 64 for c in st["containers"])
    q.off(token="tok")
    assert "3" * 64 not in m.containers, "lease-a's restore removed it"
    labelled(m, "3" * 64, "own-1", "lease-a")  # say lease-a's command left one late
    from benchmark_ready.errors import QuietError
    with pytest.raises(QuietError, match="own-1"):
        Quiet(m, prof).on(lease.owner_for_unit("bench-lease-b.service", "tok2", "lease-b"),
                          lease_part={"session": "lease-b", "keep_projects_extra": []})
    with pytest.raises(QuietError, match="own-1"):  # bench mode without a lease
        Quiet(m, prof).on(lease.owner_for_unit("bench-s.service", "tok3", "lease-a"))


def test_restore_removes_the_leases_labelled_containers_first(m, prof, tmp_path, capsys):
    def body(out, seen):
        s = out["session"]
        labelled(m, "4" * 64, "own-running", s)
        labelled(m, "5" * 64, "own-exited", s, running=False)
        labelled(m, "6" * 64, "not-ours", "lease-other-0000", running=False)
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["rc"] == 0 and Quiet(m, prof).state() is None
    assert "4" * 64 not in m.containers and "5" * 64 not in m.containers
    assert "6" * 64 in m.containers
    rms = [i for i, c in enumerate(m.calls) if c[:3] == ["docker", "rm", "-f"]]
    assert sorted(m.calls[i][-1] for i in rms) == ["4" * 64, "5" * 64]
    ps = next(c for c in m.calls if c[:2] == ["docker", "ps"] and "--filter" in c)
    assert f"label={LABEL}={out['session']}" in ps and "-a" in ps
    starts = [i for i, c in enumerate(m.calls) if c[:2] == ["docker", "start"]]
    assert starts and max(rms) < min(starts), "removed before the quiet state is restored"
    r = record_of(prof, out, "restore")
    assert r["public"]["bench_mode"]["labelled_containers_removed"] == 2
    assert sorted(r["private"]["labelled_containers_removed"]) == ["own-exited",
                                                                    "own-running"]
    assert "own-running" not in json.dumps(r["public"])


def test_a_labelled_container_that_will_not_go_leaves_the_restore_incomplete(m, prof,
                                                                             tmp_path, capsys):
    def body(out, seen):
        labelled(m, "7" * 64, "stuck", out["session"])
        m.fail_rm.add("7" * 64)
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    st = Quiet(m, prof).state()
    assert st is not None and st["phase"] == "restore-incomplete"
    assert st["restore_results"]["labelled:" + "7" * 12].startswith("rm failed")
    m.fail_rm.clear()
    assert bench(m, tmp_path, capsys, "quiet", "off", "--token", out["token"])[0] == 0
    assert Quiet(m, prof).state() is None and "7" * 64 not in m.containers


def test_recover_removes_the_labelled_containers_of_a_lost_lease(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys)
    rec = lease_rec(prof, out)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]),
                      lease_part=leases.quiet_lease(rec))
    labelled(m, "8" * 64, "left-behind", out["session"])
    m.units[out["unit"]]["active"] = False  # rebooted
    assert bench(m, tmp_path, capsys, "recover")[0] == 0
    assert "8" * 64 not in m.containers and Quiet(m, prof).state() is None
    r = record_of(prof, out, "restore")
    assert r["private"]["labelled_containers_removed"] == ["left-behind"]


def test_a_benchmark_process_in_the_leases_own_container_is_not_another_benchmark(
        m, prof, tmp_path, capsys):
    def body(out, seen):
        own = labelled(m, "a1" * 32, "own-bench", out["session"])
        m.add_proc(7401, "llama-bench", 10, own)
        seen["own"] = Quiet(m, prof).check()
        other = labelled(m, "b2" * 32, "other-bench", "lease-other-0000", running=False)
        m.add_proc(7402, "llama-bench", 10, other)
        seen["other"] = Quiet(m, prof).check()
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["own"] == []
    assert seen["other"] == ["other benchmark process: llama-bench (7402)"]


# --subject ollama ------------------------------------------------------------------------------
OLLAMA = ("--subject", "ollama", "--ollama-model", "m1", "--ollama-model", "m2:7b")
OLLAMA_CG = "/system.slice/ollama.service"


@pytest.mark.parametrize("extra", [
    ["--ollama-model", "m1"],  # only with --subject ollama
    ["--subject", "ollama"],  # declares no model
    ["--subject", "other", "--ollama-model", "m1"],
])
def test_subject_usage_errors(m, prof, tmp_path, capsys, extra):
    for argv in (["with", "--max", "1h", *extra, "--", "x"],
                 ["prepare", "--max", "1h", "--idle", "10m", *extra]):
        if "other" in extra:
            with pytest.raises(SystemExit):
                bench(m, tmp_path, capsys, *argv)
            continue
        rc, out = bench(m, tmp_path, capsys, *argv)
        assert rc == 2 and "error" in out, out
    assert not m.started_units and not leasefile.all_leases(prof)


@pytest.mark.parametrize("key", ["ollama_url", "ollama_unit"])
def test_subject_ollama_needs_the_profiles_ollama(m, tmp_path, capsys, key):
    from fakes import make_profile
    make_profile(str(tmp_path), live={key: ""})
    rc, out = start_with(m, tmp_path, capsys, *OLLAMA)
    assert rc == 2 and key in out["error"]
    assert not m.started_units


def test_prepare_still_needs_ollama_with_nothing_loaded(m, prof, tmp_path, capsys):
    m.ollama = ["m1:latest"]
    rc, out = start_with(m, tmp_path, capsys, *OLLAMA)
    assert rc == 0
    assert lease_rec(prof, out)["subject"] == {
        "kind": "ollama", "models": ["m1", "m2:7b"], "unit": "ollama.service",
        "url": "http://fake:11434"}
    m.spawn_hook = lambda argv, env: 0
    assert unit_main(m, prof, tmp_path, out) == leases.NOT_YET
    assert "Ollama has models loaded" in lease_rec(prof, out)["end_reason"]


def test_declared_models_are_allowed_inside_the_lease(m, prof, tmp_path, capsys):
    def body(out, seen):
        tok = out["token"]
        m.ollama = ["m1:latest", "m2:7b"]
        seen["ready"] = bench(m, tmp_path, capsys, "ready", "--token", tok, "--duration", "60")

        def serving():  # Ollama is the subject: its CPU and GPU are the benchmark's
            m.add_proc(7501, "ollama", 3000, OLLAMA_CG + "/runner")
            m.add_cgroup_cpu(OLLAMA_CG, 30.0)
            m.gpu_apps = [(7501, "ollama", 4000)]
        seen["clean"] = window(m, tmp_path, capsys, tok, serving)
        m.gpu_apps = []
        m.ollama = ["m1:latest", "other:latest"]
        seen["ready_other"] = bench(m, tmp_path, capsys, "ready", "--token", tok,
                                    "--duration", "60")
        seen["at_open"] = window(m, tmp_path, capsys, tok)

        def load_other():
            m.ollama = ["m1:latest", "other:latest"]
        m.ollama = ["m1:latest"]
        seen["at_close"] = window(m, tmp_path, capsys, tok, load_other)
    out, seen = run_with(m, prof, tmp_path, capsys, body, *OLLAMA)
    assert seen["ready"][0] == 0, seen["ready"][1]
    rc, r = seen["clean"]
    assert rc == 0, r["reasons"]
    assert r["ollama"] == {"open": ["m1:latest", "m2:7b"], "close": ["m1:latest", "m2:7b"]}
    assert OLLAMA_CG in r["counters"]["own_cgroups"]
    assert r["counters"]["foreign_cpu_s"] == 0 and "ollama.service" not in r["live_cpu_s"]
    rc, r = seen["ready_other"]
    assert rc == 75 and any("other:latest" in x for x in r["reasons"]), r
    rc, r = seen["at_open"]
    assert rc == 1 and r["ollama"]["open"] == ["m1:latest", "other:latest"]
    assert any("other:latest" in x and "open" in x for x in r["reasons"]), r["reasons"]
    rc, r = seen["at_close"]
    assert rc == 1 and r["ollama"] == {"open": ["m1:latest"],
                                       "close": ["m1:latest", "other:latest"]}
    assert any("other:latest" in x and "close" in x for x in r["reasons"]), r["reasons"]
    assert not any("open" in x and "other" in x for x in r["reasons"])


def test_without_a_subject_ollama_is_a_live_service_as_before(m, prof, tmp_path, capsys):
    def body(out, seen):
        def serving():
            m.add_proc(7501, "ollama", 3000, OLLAMA_CG + "/runner")
            m.add_cgroup_cpu(OLLAMA_CG, 30.0)
            m.ollama = ["m1:latest"]
        seen["w"] = window(m, tmp_path, capsys, out["token"], serving)
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["w"]
    assert rc == 1 and "ollama" not in r
    assert any("live service ollama.service used 30.00" in x for x in r["reasons"])
    assert any("Ollama loaded a model" in x for x in r["reasons"])
    assert not m.ollama_posts, "without a subject nothing is unloaded"


def test_restore_unloads_only_declared_loaded_models(m, prof, tmp_path, capsys):
    def body(out, seen):
        m.ollama = ["m1:latest", "other:latest", "m2:7b"]
    out, seen = run_with(m, prof, tmp_path, capsys, body, *OLLAMA)
    assert seen["rc"] == 0 and Quiet(m, prof).state() is None
    assert m.ollama_posts == [("/api/generate", {"model": "m1:latest", "keep_alive": 0}),
                              ("/api/generate", {"model": "m2:7b", "keep_alive": 0})]
    assert m.ollama == ["other:latest"], "an undeclared model is never unloaded"
    touched = [c for c in m.calls if "ollama.service" in c and c[0] == "systemctl"
               and not {"show"} & set(c)]
    assert touched == [], "ollama.service is never restarted, stopped or reconfigured"
    r = record_of(prof, out, "restore")
    assert r["private"]["ollama_unloaded"] == ["m1:latest", "m2:7b"]
    assert r["private"]["subject"] == {"kind": "ollama", "models": ["m1", "m2:7b"],
                                       "unit": "ollama.service"}
    assert r["public"]["bench_mode"]["subject"] == {"kind": "ollama", "models": 2,
                                                    "unloaded": 2}


def test_an_unload_that_fails_is_recorded_and_does_not_hold_bench_mode(m, prof, tmp_path,
                                                                       capsys):
    def body(out, seen):
        m.ollama = ["m1:latest"]
        m.ollama_unload_fails.add("m1:latest")
    out, seen = run_with(m, prof, tmp_path, capsys, body, *OLLAMA)
    assert Quiet(m, prof).state() is None
    hist = Quiet(m, prof).lease_restore(out["session"])
    assert hist["ollama_unloaded"] == [{"model": "m1:latest", "unloaded": False,
                                        "at": hist["ollama_unloaded"][0]["at"],
                                        "error": hist["ollama_unloaded"][0]["error"]}]
    assert record_of(prof, out, "restore")["private"]["ollama_unloaded"] == []


@pytest.mark.parametrize("path", ["deadman", "recover", "exec-stop-post"])
def test_every_restore_path_unloads_the_declared_models(m, prof, tmp_path, capsys,
                                                         monkeypatch, path):
    rc, out = start_with(m, tmp_path, capsys, *OLLAMA)
    rec = lease_rec(prof, out)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]),
                      lease_part=leases.quiet_lease(rec))
    m.ollama = ["m2:7b", "other:latest"]
    if path == "deadman":
        m.units[out["unit"]]["active"] = False  # killed whole
        rc, _ = bench(m, tmp_path, capsys, "deadman-manual", "--session", out["session"],
                      "--deadline", str(int(rec["deadline"])))
    elif path == "recover":
        m.units[out["unit"]]["active"] = False  # rebooted
        rc, _ = bench(m, tmp_path, capsys, "recover")
    else:
        m.write("/proc/self/cgroup", "0::/user.slice/user-1000.slice/user@1000.service/"
                f"app.slice/{out['unit']}\n")
        with monkeypatch.context() as mp:
            mp.setattr("benchmark_ready.profile.load", lambda p: prof)
            rc, _ = bench(m, tmp_path, capsys, "quiet", "off", "--session", out["session"],
                          "--reason", "stop-post")
    assert rc == 0 and Quiet(m, prof).state() is None
    assert m.ollama == ["other:latest"]
    assert record_of(prof, out, "restore")["private"]["ollama_unloaded"] == ["m2:7b"]


def test_the_subject_survives_into_the_quiet_state(m, prof, tmp_path, capsys):
    def body(out, seen):
        seen["st"] = Quiet(m, prof).state()["lease"]
    out, seen = run_with(m, prof, tmp_path, capsys, body, *OLLAMA)
    assert seen["st"]["subject"] == {"kind": "ollama", "models": ["m1", "m2:7b"],
                                     "unit": "ollama.service", "url": "http://fake:11434"}


def test_model_names_match_with_the_default_tag():
    from benchmark_ready import probe
    assert probe.ollama_model("m1") == probe.ollama_model("m1:latest") == "m1:latest"
    assert probe.ollama_model("m2:7b") == "m2:7b"
    assert probe.ollama_model("host:5000/ns/m3") == "host:5000/ns/m3:latest"


# Review fixes ----------------------------------------------------------------------------------
def test_docker_down_at_restore_does_not_hold_bench_mode(m, prof, tmp_path, capsys):
    """A lease that used no containers: a Docker daemon that is down runs none."""
    from fakes import make_profile
    prof = make_profile(str(tmp_path), containers={"stop_projects": [], "ci_projects": [],
                                                   "unknown": "stop"})
    m.containers.clear()

    def body(out, seen):
        m.docker_fails = True
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["rc"] == 0 and Quiet(m, prof).state() is None
    hist = Quiet(m, prof).lease_restore(out["session"])
    assert "Docker" in hist["containers_list_error"]
    assert lease_rec(prof, out)["restored"] is True


def test_a_listed_running_container_that_will_not_go_still_holds_bench_mode(m, prof,
                                                                            tmp_path, capsys):
    def body(out, seen):
        labelled(m, "c3" * 32, "stuck-running", out["session"])
        labelled(m, "d4" * 32, "stuck-exited", out["session"], running=False)
        m.fail_rm.update({"c3" * 32, "d4" * 32})
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    st = Quiet(m, prof).state()
    assert st["phase"] == "restore-incomplete"
    res = st["restore_results"]
    assert res["labelled:" + "c3" * 6].startswith("rm failed")
    assert res["labelled:" + "d4" * 6].startswith("ok (not running; rm failed")
    tried = {x["id"]: x for x in st["lease_restore"]["containers_removed"]}
    assert tried["c3" * 32]["removed"] is False and "cannot remove" in tried["c3" * 32]["error"]


def test_rm_of_a_container_already_gone_counts_as_removed(m, prof, tmp_path, capsys):
    def body(out, seen):
        labelled(m, "e5" * 32, "gone-meanwhile", out["session"])
        m.rm_gone.add("e5" * 32)
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert Quiet(m, prof).state() is None
    hist = Quiet(m, prof).lease_restore(out["session"])
    assert hist["containers_removed"][0]["removed"] is True
    assert record_of(prof, out, "restore")["private"]["labelled_containers_removed"] == [
        "gone-meanwhile"]


def test_benchs_own_tree_dirty_at_lease_start_blocks_publishing(m, prof, tmp_path, capsys,
                                                               repos):
    m.git_repos[supervise.REPO]["dirty"] = True
    rc, out = start_with(m, tmp_path, capsys)
    m.git_repos[supervise.REPO]["dirty"] = False  # committed afterwards: too late
    assert lease_rec(prof, out)["bench_harness_start"] == {"commit": "b" * 40,
                                                           "dirty": True}

    def body(out_, seen):
        seen["pub"] = public_record(m, tmp_path, capsys, out_)
    m.spawn_hook = lambda argv, env: body(out, seen) or 0
    seen = {}
    unit_main(m, prof, tmp_path, out)
    assert seen["pub"]["publishable"] is False
    assert seen["pub"]["not_publishable_because"] == [
        "harness had uncommitted changes at lease start"]


def test_a_caller_commit_that_changed_since_lease_start_is_not_publishable(
        m, prof, tmp_path, capsys, repos):
    def body(out, seen):
        m.git_repos[repos]["commit"] = "d" * 40  # a new commit, clean tree
        seen["pub"] = public_record(m, tmp_path, capsys, out)
    out, seen = run_with(m, prof, tmp_path, capsys, body, "--harness", repos)
    pub = seen["pub"]
    assert pub["publishable"] is False
    assert pub["not_publishable_because"] == ["caller's harness commit changed since lease "
                                              "start"]
    assert pub["public"]["harness"]["caller"]["commit"] == "c" * 40


def test_the_caller_dirty_check_covers_the_whole_repository(m, prof, tmp_path, capsys,
                                                           repos):
    m.git_repos[repos]["dirty_elsewhere"] = True  # a change outside DIR's own subtree

    def body(out, seen):
        seen["pub"] = public_record(m, tmp_path, capsys, out)
    out, seen = run_with(m, prof, tmp_path, capsys, body, "--harness", repos)
    pub = seen["pub"]
    assert pub["public"]["harness"]["caller"]["dirty"] is True
    assert pub["publishable"] is False
    status = [c for c in m.calls if c[:1] == ["git"] and repos in c and "status" in c]
    assert status and all("." not in c for c in status)


def test_window_close_lists_labelled_containers_after_the_closing_counters(
        m, prof, tmp_path, capsys, monkeypatch):
    """Nothing calls Docker between the opening and closing counters; a labelled
    container started inside the window still counts as own."""
    from benchmark_ready import contamination
    marks = {}
    real_open, real_close = contamination.Window.open, contamination.Window.close

    def mark_open(self):
        r = real_open(self)
        marks.setdefault("open", []).append(len(m.calls))
        return r

    def mark_close(self, *a, **kw):
        marks.setdefault("close_start", []).append(len(m.calls))
        r = real_close(self, *a, **kw)
        marks.setdefault("close", []).append(len(m.calls))
        return r
    monkeypatch.setattr(contamination.Window, "open", mark_open)
    monkeypatch.setattr(contamination.Window, "close", mark_close)

    def body(out, seen):
        seen["plain"] = window(m, tmp_path, capsys, out["token"])

        def start_own():
            cg = labelled(m, "f6" * 32, "own-late", out["session"])
            m.add_proc(7601, "worker", 3000, cg)
            m.add_cgroup_cpu(cg, 30.0)
        seen["late"] = window(m, tmp_path, capsys, out["token"], start_own)
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    for i in range(2):
        inside = m.calls[marks["open"][i]:marks["close"][i]]
        assert not [c for c in inside if c[0] == "docker"], inside
    assert seen["plain"][0] == 0
    rc, r = seen["late"]
    assert rc == 0, r["reasons"]
    assert r["counters"]["foreign_cpu_s"] == 0


def test_after_a_reboot_restore_unloads_no_model(m, prof, tmp_path, capsys):
    rc, out = start_with(m, tmp_path, capsys, *OLLAMA)
    rec = lease_rec(prof, out)
    Quiet(m, prof).on(lease.owner_for_unit(out["unit"], out["token"], out["session"]),
                      lease_part=leases.quiet_lease(rec))
    m.write("/proc/sys/kernel/random/boot_id", "boot-bbbb\n")
    m.units[out["unit"]]["active"] = False
    m.ollama = ["m1:latest"]  # loaded since the reboot: not the lease's
    assert bench(m, tmp_path, capsys, "recover")[0] == 0
    assert m.ollama_posts == [] and m.ollama == ["m1:latest"]
    hist = Quiet(m, prof).lease_restore(out["session"])
    assert hist.get("ollama_unloaded") in (None, [])
    from benchmark_ready.quiet import Quiet as Q
    h = [x for x in os.listdir(Q(m, prof).history) if out["session"] in x]
    with open(os.path.join(Q(m, prof).history, h[-1])) as f:
        results = json.load(f)["restore_results"]
    assert results["subject:ollama"] == "after reboot: not the lease's"


@pytest.mark.parametrize("unknown", ["refuse", "stop"])
def test_a_container_labelled_for_another_session_refuses_quiet_on(m, tmp_path, unknown):
    from benchmark_ready.errors import QuietError
    from fakes import make_profile
    prof = make_profile(str(tmp_path), containers={"unknown": unknown})
    labelled(m, "a7" * 32, "other-sessions", "lease-other-0000")
    with pytest.raises(QuietError, match="other-sessions") as e:
        Quiet(m, prof).on(lease.owner_for_unit("bench-lease-a.service", "tok", "lease-a"),
                          lease_part={"session": "lease-a", "keep_projects_extra": []})
    msg = str(e.value)
    assert "lease-other-0000" in msg and "a7" * 6 in msg
    assert f"docker rm -f {'a7' * 6}" in msg and "once" in msg and "ended" in msg
    assert m.containers["a7" * 32]["running"]
    assert not any(c[:2] == ["docker", "stop"] and c[-1] == "a7" * 32 for c in m.calls)
    assert Quiet(m, prof).state() is None


@pytest.mark.parametrize("where", ["check", "gate", "window"])
def test_seeing_an_own_labelled_container_is_saved_in_the_quiet_state(m, prof, tmp_path,
                                                                      capsys, where):
    def body(out, seen):
        tok, s = out["token"], out["session"]
        seen["before"] = Quiet(m, prof).state()["lease"].get("labelled_seen")
        labelled(m, "b8" * 32, "own-seen", s)
        if where == "check":
            Quiet(m, prof).check()
        elif where == "gate":
            gate.check(m, prof, Quiet(m, prof), tok, s, 60)
        else:
            window(m, tmp_path, capsys, tok)
        seen["after"] = Quiet(m, prof).state()["lease"].get("labelled_seen")
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert seen["before"] is None and seen["after"] is True


def bare(m, tmp_path):
    """A machine with no containers in any profile list, so a Docker that fails at restore
    touches only the labelled containers."""
    from fakes import make_profile
    m.containers.clear()
    return make_profile(str(tmp_path), containers={"stop_projects": [], "ci_projects": [],
                                                   "unknown": "stop"})


def test_cannot_list_holds_bench_mode_once_an_own_container_was_seen(m, tmp_path, capsys):
    """With live-restore containers run whilst dockerd is down, and a busy dockerd can fail
    a listing: a lease known to have had a container of its own must not let go."""
    prof = bare(m, tmp_path)

    def body(out, seen):
        labelled(m, "c9" * 32, "own-live", out["session"])
        Quiet(m, prof).check()
        m.docker_fails = True
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    st = Quiet(m, prof).state()
    assert st is not None and st["phase"] == "restore-incomplete"
    assert st["restore_results"]["labelled-containers"].startswith("cannot list")
    assert lease_rec(prof, out)["restored"] is False
    rc, _ = bench(m, tmp_path, capsys, "quiet", "off", "--token", out["token"],
                  "--waive", "labelled-containers")
    assert rc == 0 and Quiet(m, prof).state() is None


def test_cannot_list_without_an_own_container_seen_does_not_hold(m, tmp_path, capsys):
    prof = bare(m, tmp_path)

    def body(out, seen):
        Quiet(m, prof).check()  # lists, finds none of its own
        m.docker_fails = True
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    assert Quiet(m, prof).state() is None and lease_rec(prof, out)["restored"] is True


@pytest.mark.parametrize("started", ["before", "after"])
def test_a_labelled_container_missed_at_window_open(m, prof, tmp_path, capsys, started):
    """A labelled container the opening listing missed: if it was already running when
    the window opened, its usage has no opening reading and is not counted as own."""
    def body(out, seen):
        tok = out["token"]
        rc, o = bench(m, tmp_path, capsys, "window", "open", "--token", tok)
        t_open = m.t
        m.t += 60
        cg = labelled(m, "d0" * 32, "own-missed", out["session"],
                      started=t_open - 30 if started == "before" else t_open + 10)
        m.add_proc(7701, "worker", 3000, cg)
        m.add_cgroup_cpu(cg, 30.0)
        seen["r"] = bench(m, tmp_path, capsys, "window", "close", "--token", tok,
                          "--window", o["window"])
    out, seen = run_with(m, prof, tmp_path, capsys, body)
    rc, r = seen["r"]
    if started == "after":
        assert rc == 0, r["reasons"]
        assert r["counters"]["foreign_cpu_s"] == 0
    else:
        assert rc == 1
        assert "own labelled container not measured at window open" in r["reasons"]
        assert r["counters"]["foreign_cpu_s"] == 30.0, "its CPU is not hidden as own"


def test_docker_start_times_parse_to_epoch_seconds():
    from benchmark_ready import probe
    assert probe.rfc3339_epoch("1970-01-01T00:00:10.500000000Z") == 10.5
    assert probe.rfc3339_epoch("1970-01-01T01:00:10+01:00") == 10.0
    assert probe.rfc3339_epoch("1970-01-01T00:00:10Z") == 10.0
    assert probe.rfc3339_epoch("yesterday") is None and probe.rfc3339_epoch(None) is None
