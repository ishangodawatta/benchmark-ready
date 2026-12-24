"""Docker containers in bench mode: which to stop, CI runners stopped only when idle, and
restore by id in dependency order, waiting for each to be as healthy as recorded.

Each container is recorded in the quiet state (through `save`) before it is stopped, so a
restore by any process can start it again.
"""
from __future__ import annotations

from collections.abc import Callable

from . import probe
from .errors import QuietError
from .hostio import Host
from .profile import has_docker
from .store import utcnow

HEALTH_RANK = {"unhealthy": 0, "starting": 1, "healthy": 2}


def health_ok(recorded: str | None, now: str | None) -> bool:
    """At least as healthy as recorded (healthy > starting > unhealthy). Only a container
    that was healthy has a health to regain; anything else passes."""
    if recorded != "healthy":
        return True
    return HEALTH_RANK.get(now or "", -1) >= HEALTH_RANK["healthy"]


def classify(prof: dict, cs: list[dict], keep_extra=(),
             own_session: str | None = None) -> dict[str, list[dict]]:
    """Running containers by what bench mode does with them: own (labelled with
    `own_session`, the lease holding bench mode), keep (kept and live projects, and
    `keep_extra`, a lease's `--keep-project` names), ci, stop, unknown (in no profile
    list), other_labelled (labelled with any other session, ended or not: another
    benchmark's, which bench mode never stops and refuses to start beside)."""
    c = prof["containers"]
    keep = set(c["keep_projects"]) | set(prof["live"]["projects"]) | set(keep_extra)
    out: dict[str, list[dict]] = {"own": [], "other_labelled": [], "keep": [], "ci": [],
                                  "stop": [], "unknown": []}
    for x in cs:
        if not x["running"]:
            continue
        p = x["project"]
        label = x.get("bench_session")
        if label is not None:
            out["own" if own_session and label == own_session
                else "other_labelled"].append(x)
        elif p in keep:
            out["keep"].append(x)
        elif p in c["ci_projects"]:
            out["ci"].append(x)
        elif p in c["stop_projects"]:
            out["stop"].append(x)
        else:
            out["unknown"].append(x)
    return out


def start_order(items: list[dict]) -> list[dict]:
    """Dependencies first, within each compose project; stable otherwise."""
    by_key = {(i.get("project"), i.get("service")): i for i in items}
    done: list[dict] = []
    seen: set[int] = set()

    def visit(i: dict, stack: tuple = ()) -> None:
        if id(i) in seen or id(i) in stack:
            return
        for d in i.get("depends_on") or []:
            dep = by_key.get((i.get("project"), d))
            if dep is not None:
                visit(dep, stack + (id(i),))
        seen.add(id(i))
        done.append(i)

    for i in items:
        visit(i)
    return done


def stop_order(items: list[dict]) -> list[dict]:
    """Dependents before their dependencies (reverse of start order)."""
    return list(reversed(start_order(items)))


class Containers:
    """Stops and restores containers for the quiet state `st`; `save(st)` persists it."""

    def __init__(self, host: Host, prof: dict, save: Callable[[dict], None], log=None):
        self.host, self.prof, self.save = host, prof, save
        self.log = log or (lambda m: None)

    def ci_busy(self, cid: str) -> bool | None:
        """True when a runner container is running a job, None when it cannot be told.
        Busy: a worker process exists, or the listener has a child (the short window
        between accepting a job and the worker appearing)."""
        procs = probe.container_pids(self.host, cid)
        if procs is None:
            return None
        c = self.prof["containers"]
        for pid, args in procs:
            if c["ci_worker"] in args:
                return True
            if c["ci_listener"] in args and probe.children(self.host, pid):
                return True
        return False

    def is_runner(self, cid: str) -> bool:
        procs = probe.container_pids(self.host, cid) or []
        return any(self.prof["containers"]["ci_listener"] in a for _, a in procs)

    def stop(self, cid: str) -> bool:
        t = str(self.prof["containers"]["stop_timeout_s"])
        return self.host.run(["docker", "stop", "-t", t, cid], timeout=120).ok

    def record(self, st: dict, x: dict, role: str) -> dict:
        rec = {k: x[k] for k in ("id", "name", "project", "service", "depends_on", "health",
                                 "restart")}
        rec.update(role=role, stopped=False, recorded_at=utcnow())
        st["containers"].append(rec)
        self.save(st)
        return rec

    def stop_ci(self, st: dict, ci: list[dict]) -> None:
        """Each runner is re-checked immediately before it is stopped and stopped the moment
        it is idle; never mid-job. Support containers (databases, proxies) of the CI
        project are stopped after every runner is down."""
        c = self.prof["containers"]
        runners = [x for x in ci if self.is_runner(x["id"])]
        support = [x for x in ci if x not in runners]
        waited = 0.0
        pending = list(runners)
        while pending:
            for x in list(pending):
                busy = self.ci_busy(x["id"])
                if busy is False:
                    rec = self.record(st, x, "ci-runner")
                    if self.stop(x["id"]):
                        rec["stopped"] = True
                    else:
                        raise QuietError(f"docker stop failed for {x['name']}")
                    self.save(st)
                    pending.remove(x)
            if not pending:
                break
            if waited >= c["ci_wait_max_s"]:
                raise QuietError("CI runners still busy after "
                                 f"{c['ci_wait_max_s']}s: {[x['name'] for x in pending]}")
            if waited == 0:
                self.log(f"waiting for CI jobs: {[x['name'] for x in pending]}")
            self.host.sleep(c["ci_poll_s"])
            waited += c["ci_poll_s"]
        for x in stop_order(support):
            rec = self.record(st, x, "ci-support")
            if not self.stop(x["id"]):
                raise QuietError(f"docker stop failed for {x['name']}")
            rec["stopped"] = True
            self.save(st)

    def stop_all(self, st: dict, xs: list[dict]) -> None:
        for x in stop_order(xs):
            rec = self.record(st, x, "background")
            if not self.stop(x["id"]):
                raise QuietError(f"docker stop failed for {x['name']}")
            rec["stopped"] = True
            self.save(st)

    def remove_labelled(self, st: dict, session: str, seen: bool = False) -> dict[str, str]:
        """`docker rm -f` every container, running or not, labelled with the lease's
        session: the benchmark's own, never another session's. Each attempt is recorded in
        `st["lease_restore"]["containers_removed"]` before it is made, and kept whatever
        its outcome. A running container that will not go leaves the restore incomplete.
        So does a Docker that cannot list containers once the lease has been `seen` to run
        one of its own (with live-restore containers outlive dockerd; a busy dockerd can
        fail a listing); otherwise that is recorded and the restore goes on."""
        if not has_docker(self.prof):
            # No Docker on the machine: nothing is listed. Only a lease that was seen to
            # run one (the profile changed during it) leaves the restore incomplete.
            return {"labelled-containers": "cannot list (containers.docker is false; "
                                           "the lease ran one)"} if seen else {}
        part = st.setdefault("lease_restore", {})
        r = self.host.run(["docker", "ps", "-a", "--no-trunc", "--filter",
                           f"label={probe.SESSION_LABEL}={session}",
                           "--format", "{{.ID}} {{.Names}} {{.State}}"], timeout=30)
        if not r.ok:
            why = r.err.strip()[:200]
            part["containers_list_error"] = why
            self.save(st)
            if seen:
                return {"labelled-containers": f"cannot list (the lease ran one): {why}"}
            return {"labelled-containers": f"ok (cannot list; the lease never ran one: "
                                           f"{why})"}
        done = part.setdefault("containers_removed", [])
        results: dict[str, str] = {}
        for line in r.out.splitlines():
            cid, name, state = (line.split() + [None, None])[:3]
            if not cid:
                continue
            item = {"id": cid, "name": name, "state": state, "removed": False,
                    "at": utcnow()}
            done.append(item)
            self.save(st)
            rr = self.host.run(["docker", "rm", "-f", cid], timeout=120)
            key = f"labelled:{cid[:12]}"
            err = rr.err.strip()[:200]
            if rr.ok or "no such container" in err.lower():
                item["removed"] = True
                results[key] = "ok (removed)" if rr.ok else "ok (already gone)"
            else:
                item["error"] = err
                results[key] = f"rm failed: {err}" if state == "running" else \
                    f"ok (not running; rm failed: {err})"
            self.save(st)
        return results

    def restore(self, st: dict) -> dict[str, str]:
        results: dict[str, str] = {}
        if not st["containers"]:
            return results
        if not has_docker(self.prof):  # stopped under an earlier profile: never docker now
            return {f"container:{c['name']}": "not restored (containers.docker is false)"
                    for c in st["containers"]}
        cs = probe.containers(self.host, all_=True)
        if cs is None:
            return {f"container:{c['name']}": "docker unavailable" for c in st["containers"]}
        by_id = {c["id"]: c for c in cs}
        by_svc = {(c["project"], c["service"]): c for c in cs if c["project"]}
        started: list[tuple[dict, str]] = []
        for c in start_order(st["containers"]):
            key = f"container:{c['name']}"
            cur = by_id.get(c["id"])
            cid = c["id"]
            note = ""
            if cur is None:
                alt = by_svc.get((c["project"], c["service"]))
                if alt is None:
                    results[key] = "missing (id gone, no container for its compose service)"
                    continue
                cid, cur, note = alt["id"], alt, f" (replaced by {alt['id'][:12]})"
            if not cur["running"]:
                r = self.host.run(["docker", "start", cid], timeout=120)
                if not r.ok:
                    results[key] = f"start failed: {r.err.strip()[:200]}"
                    continue
            started.append((c, cid))
            results[key] = "ok" + note
        # Wait for each to be at least as healthy as when it was stopped.
        deadline = self.host.monotonic() + self.prof["containers"]["health_wait_s"]
        for c, cid in started:
            key = f"container:{c['name']}"
            while True:
                cur = next((x for x in (probe.containers(self.host, all_=True) or [])
                            if x["id"] == cid), None)
                if cur is None or not cur["running"]:
                    results[key] = "not running after start"
                    break
                if health_ok(c["health"], cur["health"]):
                    break
                if self.host.monotonic() >= deadline:
                    # Not restored until it is as healthy as it was: the state stays
                    # pending and a later `quiet off` checks again.
                    results[key] = f"health {cur['health']}, was {c['health']}" + \
                        results[key][2:]
                    break
                self.host.sleep(3)
        return results
