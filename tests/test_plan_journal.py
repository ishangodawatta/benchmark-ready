import os
from collections import Counter

import pytest
from benchmark_ready import plan
from benchmark_ready.journal import Journal, Schedule, initial_order


def test_complete_blocks_each_round_has_every_config_once():
    ids = ["a", "b", "c", "d"]
    o = plan.order(ids, 5, seed=42)
    assert len(o) == 20
    for r in range(1, 6):
        assert sorted(c for rr, c in o if rr == r) == ids


def test_order_is_reproducible_from_seed_and_varies():
    ids = ["a", "b", "c", "d", "e"]
    assert plan.order(ids, 3, 7) == plan.order(ids, 3, 7)
    assert plan.order(ids, 3, 7) != plan.order(ids, 3, 8)
    rounds = {tuple(c for rr, c in plan.order(ids, 5, 7) if rr == r) for r in range(1, 6)}
    assert len(rounds) > 1, "rounds should not all share one order"


def test_abba():
    o = plan.order(["x", "y"], 4, seed=3, design="abba")
    for r in range(1, 5):
        blk = [c for rr, c in o if rr == r]
        assert blk[0] == blk[3] and blk[1] == blk[2] and blk[0] != blk[1]
    assert Counter(c for _, c in o) == {"x": 8, "y": 8}


def _plan(**session):
    return {"session": session, "config": [{"id": "a", "workload": "dry-sleep"}]}


def test_measure_needs_three_to_five_repeats():
    with pytest.raises(plan.PlanError):
        plan.validate(_plan(rounds=2))
    with pytest.raises(plan.PlanError):
        plan.validate(_plan(rounds=6))
    assert plan.validate(_plan(rounds=2, purpose="test"))["session"]["rounds"] == 2
    assert plan.validate(_plan(rounds=1, purpose="one-off"))
    with pytest.raises(plan.PlanError, match="one round"):
        plan.validate(_plan(rounds=3, purpose="one-off"))


def test_seed_recorded_when_absent():
    p = plan.validate(_plan(rounds=3))
    assert isinstance(p["session"]["seed"], int)


def test_model_config_needs_model_and_known_toggles():
    with pytest.raises(plan.PlanError, match="model"):
        plan.validate({"session": {}, "config": [{"id": "m", "workload": "llama-server"}]})
    with pytest.raises(plan.PlanError, match="toggles"):
        plan.validate({"session": {}, "config": [{"id": "m", "workload": "dry-sleep",
                                                  "toggles": {"fan": 1}}]})


def _journal(tmp_path):
    j = Journal(str(tmp_path / "j.jsonl"))
    j.append("session", order=initial_order(plan.order(["a", "b"], 2, 1)), seed=1)
    return j


def test_resume_closes_interrupted_attempt(tmp_path):
    j = _journal(tmp_path)
    j.append("start", slot=1)
    j.append("end", slot=1, status="clean")
    j.append("start", slot=2)  # driver killed here
    s = Schedule(j.records())
    assert [o["slot"] for o in s.interrupted()] == [2]
    assert [p["slot"] for p in s.pending()] == [2, 3, 4]


def test_replacement_runs_at_end_of_its_round_and_caps(tmp_path):
    j = _journal(tmp_path)
    s = Schedule(j.records())
    first = s.slots[0]
    rep = s.replacement(first, retry_cap=2)
    rec = j.append("requeue", slot=1, new=rep)
    s.apply(rec)
    assert [x["round"] for x in s.slots] == [1, 1, 1, 2, 2]
    assert s.slots[2]["slot"] == rep["slot"] and s.slots[2]["try"] == 1
    rep2 = s.replacement(s.slots[2], retry_cap=2)
    assert rep2["try"] == 2
    assert s.replacement({**rep2}, retry_cap=2) is None


def test_torn_last_line_ignored_and_never_rewritten(tmp_path):
    j = _journal(tmp_path)
    with open(j.path, "a") as f:
        f.write('{"kind": "start", "slo')
    size = (tmp_path / "j.jsonl").stat().st_size
    assert len(j.records()) == 1
    assert (tmp_path / "j.jsonl").stat().st_size == size


def test_only_test_sessions_may_skip_thermal():
    with pytest.raises(plan.PlanError, match="skip"):
        plan.validate(_plan(rounds=3, thermal=False))
    assert plan.validate(_plan(rounds=1, purpose="test", thermal=False))


def test_write_json_new_is_exclusive_and_never_torn(tmp_path, monkeypatch):
    import json as _json

    from benchmark_ready import store
    p = str(tmp_path / "state.json")
    store.write_json_new(p, {"a": 1})
    with pytest.raises(FileExistsError):
        store.write_json_new(p, {"a": 2})
    assert store.read_json(p) == {"a": 1}
    q = str(tmp_path / "other.json")

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(_json, "dump", boom)
    with pytest.raises(OSError):
        store.write_json_new(q, {"b": 1})
    assert not os.path.exists(q), "a failed write leaves no half-written file behind"
    assert os.listdir(tmp_path) == ["state.json"]
