"""The headway-law controller: coast fallback, integral anti-windup."""
import types

import pytest

pytest.importorskip("cvxpy")
from examples.av_pipeline import params
from examples.av_pipeline.pipeline.control.controller import Controller


def wp(n=5, v=10.0):
    return types.SimpleNamespace(waypoints=list(range(n)), target_speeds=[v] * n)


@pytest.fixture
def ctl(monkeypatch):
    monkeypatch.setattr(params, "gap_law", True)
    monkeypatch.setattr(params, "gap_fallback", "coast")
    monkeypatch.setattr(params, "gap_integral", True)
    monkeypatch.setattr(params, "gap_v21", False)
    return Controller()


def feed(c, gap, t, speed=10.0):
    return c.compute_v_ref({"gap": gap, "sim_time": t}, speed, wp())


def test_v_ref_tracks_leader_speed_at_desired_gap(ctl):
    desired = params.gap_d0 + params.gap_h * 10.0
    v = None
    for i in range(30):
        v = feed(ctl, desired, 0.1 * i)  # constant gap: leader speed = ego speed
    assert abs(v - 10.0) < 0.6


def test_coast_holds_leader_speed_then_ramps_down(ctl):
    desired = params.gap_d0 + params.gap_h * 10.0
    for i in range(20):
        feed(ctl, desired, 0.1 * i)
    last = (wp(), {"gap": desired, "sim_time": 1.9}, 1.9)
    v1 = ctl.coast_v_ref(2.4, 10.0, last)  # 0.5 s after loss: still about the leader speed
    assert 8.5 < v1 < 11.5 and ctl.coasting == 1
    for k in range(5, 30):  # up to 4.8 s: past gap_coast_s (2 s)
        v = ctl.coast_v_ref(1.9 + 0.1 * k, 10.0, last)
    v_b = ctl.coast_v_ref(1.9 + 0.1 * 30, 10.0, last)
    assert v_b < v  # ramping down
    assert abs((v - v_b) - params.gap_coast_decel * 0.1) < 1e-6


def test_integral_clamped_and_frozen_when_saturated(ctl):
    for i in range(400):  # persistent +5 m error inside the integration band
        feed(ctl, params.gap_d0 + params.gap_h * 10.0 + 5.0, 0.1 * i)
    assert ctl._gap_int <= params.gap_int_clamp + 1e-9
    ctl._sat = True
    g = ctl._gap_int
    feed(ctl, params.gap_d0 + params.gap_h * 10.0 + 5.0, 100.0)
    assert ctl._gap_int < g  # saturated: no integration, decays
