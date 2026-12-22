"""The workload extension point: a new kind registers itself and plans, the driver and the
summaries use it without any other module knowing its name."""
import os

import pytest
from benchmark_ready import aggregate, plan, workloads
from benchmark_ready.store import read_jsonl


class Counter(workloads.Workload):
    """An invented workload, as another project would add one."""
    kind = "test-counter"

    @classmethod
    def check_params(cls, params):
        if "count" not in params:
            raise workloads.WorkloadError("needs params.count")

    def identity(self):
        return {"workload": self.kind, "counter_version": "1.0", "secret_path": "/x/y"}

    def measure(self):
        return {"metrics": {"count": [float(self.p["count"])]}}

    @classmethod
    def public_identity(cls, ident):
        return {"workload": ident["workload"], "counter_version": ident["counter_version"]}


@pytest.fixture
def counter(monkeypatch):
    monkeypatch.setitem(workloads.REGISTRY, Counter.kind, Counter)
    return Counter


PLAN = """
[session]
name = "counter"
purpose = "test"
rounds = 1
seed = 3
gate_duration_s = 60
iteration_budget_s = 120

[[config]]
id = "c"
workload = "test-counter"
params = {{ {params} }}
"""


def _plan(tmp_path, params):
    p = tmp_path / "plan.toml"
    p.write_text(PLAN.format(params=params))
    return str(p)


def test_built_in_kinds_are_registered():
    assert {"command", "dry-cpu", "dry-sleep", "llama-server"} <= set(workloads.kinds())
    assert workloads.workload_class("dry-sleep") is workloads.DrySleep
    assert workloads.workload_class("no-such-kind") is workloads.Workload


def test_register_rejects_a_kind_twice_and_an_empty_kind():
    class Again(workloads.Workload):
        kind = "dry-sleep"

    class Nameless(workloads.Workload):
        pass
    with pytest.raises(ValueError, match="twice"):
        workloads.register(Again)
    with pytest.raises(ValueError, match="no kind"):
        workloads.register(Nameless)
    assert workloads.REGISTRY["dry-sleep"] is workloads.DrySleep


def test_plan_accepts_a_registered_kind_and_checks_its_params(tmp_path, counter):
    assert plan.load(_plan(tmp_path, "count = 4"))["config"][0]["workload"] == "test-counter"
    with pytest.raises(plan.PlanError, match="c: needs params.count"):
        plan.load(_plan(tmp_path, "other = 1"))


def test_plan_rejects_an_unregistered_kind(tmp_path):
    with pytest.raises(plan.PlanError, match="workload must be one of"):
        plan.load(_plan(tmp_path, "count = 4"))


def test_driver_and_summary_use_the_new_kind(machine, prof, tmp_path, counter):
    from test_driver import drive, make_session, ticking
    ticking(machine)
    sdir = make_session(prof, tmp_path, PLAN.format(params="count = 4"))
    assert drive(machine, prof, sdir) == 0
    ends = [r for r in read_jsonl(os.path.join(sdir, "journal.jsonl")) if r["kind"] == "end"]
    assert [e["status"] for e in ends] == ["clean"]
    agg = aggregate.collect(sdir)
    assert agg["configs"]["c"]["figures"]["count"]["values"] == [4.0]
    pub = aggregate.public(agg, "test")
    assert pub["configs"]["c"]["identity"] == {"workload": "test-counter",
                                               "counter_version": "1.0"}
