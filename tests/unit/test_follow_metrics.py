"""Following metrics on simulation time."""
import pytest

from examples.leader_follower import metrics


def rows(gaps, v_ego, v_lead, dt=0.1):
    return [{"sim_time": i * dt, "gap_m": g, "ego_speed": v_ego[i], "leader_speed": v_lead[i]}
            for i, g in enumerate(gaps)]


def test_valid_needs_sim_close_to_wall():
    assert metrics.valid(80.0, 80.0) and metrics.valid(76.0, 80.0)
    assert not metrics.valid(60.0, 80.0) and not metrics.valid(10.0, 0.0)


def test_gap_error_is_against_the_headway_target():
    trace = rows([15.0] * 5, [10.0] * 5, [10.0] * 5)
    out = metrics.score(trace, [], [("cruise", 0.0)], 0.0, d0=5.0, h=1.0)
    assert out["gap_error_rms_m"] == pytest.approx(0.0)
    assert out["min_ttc_s"] is None and out["jerk_rms_mps3"] == pytest.approx(0.0)


def test_min_ttc_and_brake_closing():
    gaps = [20.0, 20.0, 18.0, 15.0, 12.0, 12.0, 12.5]
    trace = rows(gaps, [10.0] * 7, [10.0, 10.0, 6.0, 4.0, 4.0, 10.0, 10.0])
    out = metrics.score(trace, [], [("cruise", 0.0), ("brake1", 0.1), ("accel", 0.3)], 0.0, 5.0, 1.0)
    assert out["min_ttc_s"] == pytest.approx(2.0)
    assert out["brake_gap_closing_m"] == [pytest.approx(8.0)]
    assert out["min_gap_m"] == 12.0


def test_rows_before_release_are_ignored_and_effort_is_command_rms():
    trace = rows([1.0, 1.0, 15.0, 15.0], [0.0] * 4, [0.0] * 4)
    cmds = [{"capture_sim": 0.0, "throttle": 1.0, "brake": 0.0}, {"capture_sim": 0.25, "throttle": 0.0, "brake": 0.5}]
    out = metrics.score(trace, cmds, [("cruise", 0.0)], 0.2, 0.0, 0.0)
    assert out["min_gap_m"] == 15.0 and out["control_effort_rms"] == pytest.approx(0.5)
