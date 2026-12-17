"""Closed-loop following metrics on simulation time.

What this is for:
    Scores a run from the per-tick trace (sim time, ego and leader speed, gap)
    and the per-reply commands, so a slow wall clock cannot change them. Wall
    time enters only the sim/wall ratio that marks a run valid.

What it contains:
    :func:`score` turns the rows into the run's numbers; :func:`valid` applies the
    ratio rule.

How it fits into CADET:
    :class:`examples.leader_follower.app.FollowClientApp` calls :func:`score` for
    its summary. The functions are pure and unit tested.
"""
import math

MIN_SIM_OVER_WALL = 0.95  # a run slower than this against the wall clock is invalid
BRAKE_PREFIX = "brake"  # profile segments with this name prefix are the hard brakes
BRAKE_WINDOW_S = 4.0  # the gap is followed this long after a brake ends


def valid(sim_s, wall_s):
    """True when the simulator kept at least :data:`MIN_SIM_OVER_WALL` of wall time."""
    return wall_s > 0 and sim_s / wall_s >= MIN_SIM_OVER_WALL


def _rms(values):
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else None


def _ttc(gap, ego_speed, leader_speed):
    closing = ego_speed - leader_speed
    return gap / closing if closing > 1e-3 and gap > 0 else None


def score(trace, commands, phases, t_release, d0, h):
    """The run's metrics.

    ``trace``: dicts with ``sim_time``, ``ego_speed``, ``leader_speed``, ``gap_m``,
    one per world tick. ``commands``: dicts with ``capture_sim``, ``throttle``,
    ``brake``. ``phases``: ``[(name, t0)]`` of the leader profile, ``t0`` seconds
    after ``t_release``. ``d0`` and ``h``: the target gap ``d0 + h * v_ego``.
    """
    rows = [r for r in trace if r["sim_time"] >= t_release]
    errors = [r["gap_m"] - (d0 + h * r["ego_speed"]) for r in rows]
    ttcs = [t for t in (_ttc(r["gap_m"], r["ego_speed"], r["leader_speed"]) for r in rows) if t is not None]
    accel = [(b["ego_speed"] - a["ego_speed"]) / (b["sim_time"] - a["sim_time"])
             for a, b in zip(rows[:-1], rows[1:]) if b["sim_time"] > a["sim_time"]]
    jerk = [(y - x) / (b["sim_time"] - a["sim_time"])
            for x, y, a, b in zip(accel[:-1], accel[1:], rows[1:-1], rows[2:]) if b["sim_time"] > a["sim_time"]]
    effort = [c["throttle"] - c["brake"] for c in commands if c["capture_sim"] >= t_release]
    ends = [t for _, t in phases[1:]] + [float("inf")]
    closing = []
    for (name, t0), t1 in zip(phases, ends):
        if not name.startswith(BRAKE_PREFIX):
            continue
        window = [r["gap_m"] for r in rows if t_release + t0 <= r["sim_time"] <= t_release + t1 + BRAKE_WINDOW_S]
        if window:
            closing.append(window[0] - min(window))
    return {
        "gap_error_rms_m": _rms(errors),
        "min_ttc_s": min(ttcs) if ttcs else None,
        "min_gap_m": min(r["gap_m"] for r in rows) if rows else None,
        "brake_gap_closing_m": closing,
        "jerk_rms_mps3": _rms(jerk),
        "control_effort_rms": _rms(effort),
    }
