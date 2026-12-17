"""The speed loop and the headway loop on a vehicle model (no simulator).

The vehicle is a first-order lag on commanded acceleration: throttle gives
``ACCEL_PER_THROTTLE`` m/s^2, brake ``DECEL_PER_BRAKE``, drag ``DRAG`` per second,
and a command takes effect ``LAG_TICKS`` ticks after it is computed. The numbers
are typical of a passenger car in CARLA, so the checks are about the loop shape
(overshoot, oscillation), not about one vehicle.
"""
import types

import pytest

pytest.importorskip("cvxpy")
from examples.av_pipeline import params
from examples.av_pipeline.pipeline.control.controller import Controller

DT = 0.1
ACCEL_PER_THROTTLE, DECEL_PER_BRAKE, DRAG = 4.0, 8.0, 0.05
LAG_TICKS = 1


@pytest.fixture
def ctl(monkeypatch):
    for name, value in dict(gap_law=True, gap_integral=True, gap_v21=False, gap_d0=5.0, gap_h=1.0,
                            gap_kg=0.6, gap_ff=True, simulator_fps=10).items():
        monkeypatch.setattr(params, name, value)
    return Controller()


def step_speed(ctl, targets, seconds_each=12.0):
    """Speed history of the inner loop for a list of reference speeds."""
    v, history, pending = 0.0, [], [(0.0, 0.0)] * LAG_TICKS
    for target in targets:
        seg = []
        for _ in range(int(seconds_each / DT)):
            throttle, brake = ctl.compute_throttle_and_brake(ctl._pid, v, target)
            pending.append((throttle, brake))
            th, br = pending.pop(0)
            v = max(0.0, v + DT * (ACCEL_PER_THROTTLE * th - DECEL_PER_BRAKE * br - DRAG * v))
            seg.append(v)
        history.append(seg)
    return history


def crossings(seg, target, band):
    """Sign changes of the error that leave the +-band around the target."""
    err = [v - target for v in seg]
    signs = [1 if e > band else -1 if e < -band else 0 for e in err]
    signs = [s for s in signs if s]
    return sum(1 for a, b in zip(signs[:-1], signs[1:]) if a != b)


@pytest.mark.parametrize("start,target", [(0.0, 10.0), (10.0, 4.0), (4.0, 10.0)])
def test_inner_speed_loop_does_not_oscillate(ctl, start, target):
    hist = step_speed(ctl, [start, target]) if start else step_speed(ctl, [target])
    seg = hist[-1]
    size = abs(target - start)
    overshoot = max(v - target for v in seg) if target > start else max(target - v for v in seg)
    assert overshoot < 0.1 * size
    assert crossings(seg, target, 0.02 * size) <= 2
    settled = next(i for i in range(len(seg)) if all(abs(v - target) < 0.1 * size for v in seg[i:]))
    assert settled * DT < 5.0


def follow(ctl, delay_s, lead_v=(10.0, 4.0, 10.0), seconds_each=15.0):
    """Gap-error history of the headway law behind a leader that steps its speed."""
    v, gap, hist = 10.0, 15.0, []
    pending = [(0.0, 0.0)] * LAG_TICKS
    seen = [gap] * int(round(delay_s / DT))
    t = 0.0
    for vl in lead_v:
        for _ in range(int(seconds_each / DT)):
            gap += DT * (vl - v)
            seen.append(gap)
            g = seen.pop(0) if delay_s else gap
            ref = ctl.compute_v_ref({"gap": g, "sim_time": t}, v, types.SimpleNamespace(target_speeds=[]))
            throttle, brake = ctl.compute_throttle_and_brake(ctl._pid, v, ref)
            pending.append((throttle, brake))
            th, br = pending.pop(0)
            v = max(0.0, v + DT * (ACCEL_PER_THROTTLE * th - DECEL_PER_BRAKE * br - DRAG * v))
            hist.append(gap - (params.gap_d0 + params.gap_h * v))
            t += DT
    return hist


def test_headway_law_settles_after_leader_steps(ctl):
    err = follow(ctl, 0.0)
    assert max(abs(e) for e in err[-50:]) < 1.0


def test_delay_sensitive_variant_is_stable_without_delay_and_degrades_with_it(monkeypatch, ctl):
    monkeypatch.setattr(params, "gap_kg", 2.0)
    monkeypatch.setattr(params, "gap_ff", False)
    base = follow(Controller(), 0.0)
    delayed = follow(Controller(), 0.4)
    assert max(abs(e) for e in base[-50:]) < 1.0
    assert max(abs(e) for e in delayed) > max(abs(e) for e in base)
