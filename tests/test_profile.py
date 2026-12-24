import pytest
from benchmark_ready import profile
from fakes import make_profile


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "p.toml"
    p.write_text("[gate]\nmin_idel_pct = 3\n")
    with pytest.raises(profile.ProfileError, match="min_idel_pct"):
        profile.load(str(p))


def test_kept_and_stopped_overlap_rejected(tmp_path):
    with pytest.raises(profile.ProfileError, match="both kept and stopped"):
        make_profile(str(tmp_path), containers={"keep_projects": ["photos"]})


def test_live_project_never_stopped(tmp_path):
    with pytest.raises(profile.ProfileError):
        make_profile(str(tmp_path), live={"projects": ["photos"]})


def test_short_baseline_rejected(tmp_path):
    with pytest.raises(profile.ProfileError, match="600"):
        make_profile(str(tmp_path), thermal={"baseline_min_s": 300})


def test_examples_load():
    import os

    from benchmark_ready import plan
    top = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ex = os.path.join(top, "examples")
    profile.load(os.path.join(top, "hosts", "example.toml"))
    for name in ("plan-dry.example.toml", "plan-llama.example.toml"):
        plan.load(os.path.join(ex, name))


def test_throttle_recorded_accepts_known_reasons(tmp_path):
    p = make_profile(str(tmp_path), contamination={"throttle_recorded":
                                                   ["sw-thermal-slowdown"]})
    assert p["contamination"]["throttle_recorded"] == ["sw-thermal-slowdown"]
    assert make_profile(str(tmp_path / "d"))["contamination"]["throttle_recorded"] == []


def test_throttle_recorded_rejects_unknown_reasons(tmp_path):
    with pytest.raises(profile.ProfileError, match="sw-thermal-slowdwn"):
        make_profile(str(tmp_path), contamination={"throttle_recorded":
                                                   ["sw-thermal-slowdwn"]})


@pytest.mark.parametrize("value", [5, "sw-thermal-slowdown", [1]])
def test_throttle_recorded_must_be_a_list_of_names(tmp_path, value):
    with pytest.raises(profile.ProfileError, match="list of reason names"):
        make_profile(str(tmp_path), contamination={"throttle_recorded": value})
