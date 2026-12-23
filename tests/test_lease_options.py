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
    assert pub["not_publishable_because"] == ["harness had uncommitted changes"]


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


def labelled(m, cid, name, session, running=True, project=None):
    m.add_container(cid, name, project, "app", running=running, labels={LABEL: session})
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
def test_a_container_labelled_with_another_session_is_unknown(m, prof, tmp_path, capsys,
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
