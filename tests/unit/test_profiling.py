import time

from app.core.profiling import profiled, stage


def test_stages_are_not_measured_unless_profiling() -> None:
    with profiled(False) as profile, stage("work"):
        pass
    assert profile is None


def test_stage_outside_a_profile_is_a_no_op() -> None:
    with stage("work"):
        pass


def test_nested_stages_are_named_by_path_and_repeats_add_up() -> None:
    with profiled(True) as profile:
        assert profile is not None
        with stage("detect"):
            with stage("inference"):
                time.sleep(0.01)
            with stage("inference"):
                time.sleep(0.01)
        with stage("order"):
            pass
    assert list(profile.stages_ms) == ["detect.inference", "detect", "order"]
    assert profile.stages_ms["detect.inference"] >= 20
    assert profile.stages_ms["detect"] >= profile.stages_ms["detect.inference"]


def test_a_failing_stage_is_still_recorded_and_closed() -> None:
    with profiled(True) as profile:
        assert profile is not None
        try:
            with stage("boom"):
                raise ValueError
        except ValueError:
            pass
        with stage("after"):
            pass
    assert list(profile.stages_ms) == ["boom", "after"]


def test_server_timing_lists_every_stage_and_the_total() -> None:
    with profiled(True) as profile:
        assert profile is not None
        with stage("decode"):
            pass
    header = profile.server_timing()
    assert header.startswith("decode;dur=")
    assert ", total;dur=" in header
