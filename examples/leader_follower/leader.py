"""The leader's motion: a piecewise speed profile followed along the lane.

What this is for:
    The leader of the leader-follower app has physics off and is moved by its
    client, from a speed profile given in the config. This module turns the
    profile into a distance-over-time table and the lane into a polyline, and
    places the leader on it at any time.

What it contains:
    - :func:`build_profile`: ``segments`` (a ramp to a speed, or a hold) to
      tables of distance and speed at 1 ms.
    - :func:`lane_route`: a lane-following polyline from a waypoint, 1 m apart.
    - :class:`Route`: position and heading at a distance along the polyline.
    - :class:`LeaderDriver`: the thread that, on every world tick after release,
      sets the leader's transform for that tick and records the leader's pose
      and the ego's by world frame (``trace`` keeps every tick).

How it fits into CADET:
    :mod:`examples.leader_follower.app` builds a :class:`LeaderDriver` once the
    ego and leader exist, releases it when the first command comes back, and
    reads the recorded poses to score each frame. The tables and the polyline
    are pure Python, so they are unit tested without CARLA.
"""
import bisect
import math
import threading

STEP_S = 0.001
TAIL_S = 20.0  # the last speed is held this long after the segments


def build_profile(segments):
    """Tables ``(s, v)`` of distance and speed every 1 ms, from rest.

    Each segment is ``{name, to, accel}`` (ramp to speed ``to`` at ``|accel|``
    m/s^2) or ``{name, hold}`` (hold the speed for ``hold`` seconds). The last
    speed is held for :data:`TAIL_S` afterwards. Also returns ``[(name, t0)]``.
    """
    s_tab, v_tab, phases = [0.0], [0.0], []
    v = s = t = 0.0
    for seg in segments:
        phases.append((seg["name"], t))
        if "to" in seg:
            a = seg["accel"] if seg["to"] >= v else -seg["accel"]
            for _ in range(int(round(abs(seg["to"] - v) / seg["accel"] / STEP_S))):
                v += a * STEP_S
                s += v * STEP_S
                t += STEP_S
                s_tab.append(s)
                v_tab.append(v)
            v = seg["to"]
        else:
            for _ in range(int(round(seg["hold"] / STEP_S))):
                s += v * STEP_S
                t += STEP_S
                s_tab.append(s)
                v_tab.append(v)
    for _ in range(int(TAIL_S / STEP_S)):
        s += v * STEP_S
        s_tab.append(s)
        v_tab.append(v)
    return s_tab, v_tab, phases


def lane_route(waypoint, length_m):
    """Lane-following ``(x, y)`` points 1 m apart from a CARLA waypoint.

    At a junction the option that turns least is taken.
    """
    def turn(w, cur):
        return abs(((w.transform.rotation.yaw - cur.transform.rotation.yaw) + 180) % 360 - 180)

    loc = waypoint.transform.location
    pts, cur, total = [(loc.x, loc.y)], waypoint, 0.0
    while total < length_m:
        options = cur.next(1.0)
        cur = min(options, key=lambda w: turn(w, cur)) if len(options) > 1 else options[0]
        loc = cur.transform.location
        total += math.hypot(loc.x - pts[-1][0], loc.y - pts[-1][1])
        pts.append((loc.x, loc.y))
    return pts


class Route:
    """A polyline with position and heading at a distance along it."""

    def __init__(self, pts):
        self.pts = pts
        self.cum = [0.0]
        for a, b in zip(pts[:-1], pts[1:]):
            self.cum.append(self.cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    def at(self, s):
        """``(x, y, yaw_deg)`` at distance ``s`` (clamped to the polyline)."""
        s = min(max(s, 0.0), self.cum[-1])
        i = min(max(bisect.bisect_right(self.cum, s) - 1, 0), len(self.pts) - 2)
        seg = self.cum[i + 1] - self.cum[i]
        f = 0.0 if seg <= 0 else (s - self.cum[i]) / seg
        a, b = self.pts[i], self.pts[i + 1]
        return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]),
                math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))


class LeaderDriver:
    """Moves the leader along its lane on every world tick, and records poses.

    Until :meth:`release` the leader stays where the scenario put it. After, on
    each tick it is placed where the profile says it will be one tick on, and
    ``poses[frame]`` holds ``(ego_pose, leader_pose, leader_speed, sim_time)``
    for that world frame, read from the snapshot rather than from a remote call.
    """

    def __init__(self, world, ego, leader, segments, route_m=1500.0):
        import carla

        self._carla = carla
        self._world, self._ego, self._leader = world, ego, leader
        self.s_tab, self.v_tab, self.phases = build_profile(segments)
        start = world.get_map().get_waypoint(leader.get_location())
        self._route = Route(lane_route(start, route_m))
        self._z = start.transform.location.z + 0.05  # the scenario spawns the leader 1 m up to clear the ground
        self._t0 = None
        self.poses = {}
        self.trace = []
        self._stop = threading.Event()
        self._tick_id = world.on_tick(self._record)
        self._thread = threading.Thread(target=self._drive, daemon=True)
        self._thread.start()

    def release(self, sim_time=None):
        """Start the profile at ``sim_time`` (default: the current world time)."""
        self._t0 = self._world.get_snapshot().timestamp.elapsed_seconds if sim_time is None else sim_time

    def speed_at(self, sim_time):
        """The profile's speed at world time ``sim_time`` (0 before release)."""
        if self._t0 is None or sim_time < self._t0:
            return 0.0
        return self.v_tab[min(int((sim_time - self._t0) / STEP_S), len(self.v_tab) - 1)]

    def _record(self, snapshot):
        e, l = snapshot.find(self._ego.id), snapshot.find(self._leader.id)
        if e is None or l is None:
            return
        et, lt, ev = e.get_transform(), l.get_transform(), e.get_velocity()
        ego = (et.location.x, et.location.y, et.location.z, et.rotation.yaw,
               (ev.x ** 2 + ev.y ** 2 + ev.z ** 2) ** 0.5)
        t = snapshot.timestamp.elapsed_seconds
        leader = (lt.location.x, lt.location.y, lt.location.z, lt.rotation.yaw)
        row = (ego, leader, self.speed_at(t), t)
        self.poses[snapshot.frame] = row
        self.poses.pop(snapshot.frame - 300, None)
        self.trace.append((snapshot.frame,) + row)

    def _drive(self):
        carla = self._carla
        while not self._stop.is_set():
            try:
                snapshot = self._world.wait_for_tick(2.0)
            except RuntimeError:
                continue
            if self._t0 is None:
                continue
            ts = snapshot.timestamp
            k = min(int((ts.elapsed_seconds + ts.delta_seconds - self._t0) / STEP_S), len(self.s_tab) - 1)
            x, y, yaw = self._route.at(self.s_tab[k])
            self._leader.set_transform(carla.Transform(
                carla.Location(x, y, self._z), carla.Rotation(yaw=yaw)))

    def close(self):
        self._stop.set()
        self._world.remove_on_tick(self._tick_id)
        self._thread.join(timeout=3.0)
