"""The leader-follower app: the leader's profile, the gap, and where each stage runs."""
import math
import types

import pytest

from examples.leader_follower.app import FollowParams, FollowServerApp, bumper_gap
from examples.leader_follower.leader import Route, build_profile
from cadet.core.codec import decode, encode


def test_profile_ramps_holds_and_stops():
    s, v, phases = build_profile([
        {"name": "up", "to": 10.0, "accel": 2.0}, {"name": "hold", "hold": 3.0},
        {"name": "down", "to": 0.0, "accel": 5.0}])
    assert [n for n, _ in phases] == ["up", "hold", "down"]
    assert phases[1][1] == pytest.approx(5.0, abs=0.01) and phases[2][1] == pytest.approx(8.0, abs=0.01)
    assert v[int(6.0 / 0.001)] == pytest.approx(10.0)
    # 25 m ramping up, 30 m holding, 10 m braking, then at rest
    assert s[-1] == pytest.approx(65.0, abs=0.1)
    assert v[-1] == pytest.approx(0.0, abs=1e-6)


def test_route_places_a_point_and_its_heading():
    route = Route([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)])
    assert route.at(5.0) == pytest.approx((5.0, 0.0, 0.0))
    x, y, yaw = route.at(15.0)
    assert (x, y, yaw) == pytest.approx((10.0, 5.0, 90.0))
    assert route.at(999.0)[:2] == pytest.approx((10.0, 10.0))


def test_bumper_gap_is_the_distance_between_box_surfaces():
    ego, leader = (0.0, 0.0, 0.0, 90.0), (0.0, 20.0, 0.0, 90.0)
    assert bumper_gap(ego, leader, 2.5, (2.5, 1.0)) == pytest.approx(15.0)
    turned = (0.0, 20.0, 0.0, 180.0)  # a leader across the lane: its half width is what counts
    assert bumper_gap(ego, turned, 2.5, (2.5, 1.0)) == pytest.approx(20.0 - 2.5 - 1.0)


def test_defaults_are_the_ch3_leader_and_placement():
    p = FollowParams.model_validate({"plugin": "leader_follower"})
    assert (p.placement.perception, p.placement.control) == ("device", "device")
    assert p.leader_profile[0]["to"] == 15.0 and p.start_gap_m == 30.0
    assert p.ch3 == {"stop_for_vehicles": True}


class _Stage:
    """Stands in for a stage: records that it ran."""

    def __init__(self, tier, log, kind):
        self.tier, self.log, self.kind = tier, log, kind

    def run(self, msg):
        self.log.append((self.tier, self.kind))
        if self.kind == "perception":
            return dict(msg, kind="plan", waypoints={"wps": [], "speeds": []}, info={})
        return {"kind": "control", "frame_id": msg["frame_id"], "throttle": 1.0, "info": dict(msg["info"])}


class _Hop:
    """A link to the cloud node: what is sent is handled there, the reply is read back."""

    def __init__(self, cloud):
        self.cloud, self.reply = cloud, None

    def send(self, payload):
        self.reply = self.cloud.handle(payload)

    def recv(self):
        return self.reply


def _pair(perception, control):
    params = {"plugin": "leader_follower", "placement": {"perception": perception, "control": control}}
    config = types.SimpleNamespace(app=types.SimpleNamespace(params=params))
    log = []
    nodes = {}
    for tier in ("device", "cloud"):
        node = FollowServerApp(config, [], node_name=tier)
        if perception == tier:
            node._perception = _Stage(tier, log, "perception")
        if control == tier:
            node._control = _Stage(tier, log, "control")
        nodes[tier] = node
    nodes["device"]._cloud = _Hop(nodes["cloud"]) if "cloud" in (perception, control) else None
    return nodes, log


@pytest.mark.parametrize("perception,control", [
    ("device", "device"), ("cloud", "cloud"), ("device", "cloud"), ("cloud", "device")])
def test_each_stage_runs_on_its_node_and_the_command_comes_back(perception, control):
    nodes, log = _pair(perception, control)
    reply = decode(nodes["device"].handle(encode({"kind": "frame", "frame_id": 7})))
    assert reply["kind"] == "control" and reply["frame_id"] == 7
    assert log == [(perception, "perception"), (control, "control")]
    assert reply["info"]["perception_tier"] == perception and reply["info"]["control_tier"] == control
    assert ("cloud_ms" in reply["info"]) == ("cloud" in (perception, control))


def test_each_tier_can_name_its_own_detector_and_overrides():
    p = FollowParams.model_validate({"plugin": "leader_follower", "tiers": {
        "device": {"model": "yolov8s", "ch3": {"controller_type": "pid"}}, "cloud": {"model": "yolov8x"}}})
    assert p.tiers["device"].model == "yolov8s" and p.tiers["cloud"].ch3 == {}


def test_the_server_refuses_a_node_that_is_not_a_tier():
    config = types.SimpleNamespace(app=types.SimpleNamespace(params={"plugin": "leader_follower"}))
    with pytest.raises(RuntimeError):
        FollowServerApp(config, [], node_name="server")


def test_waypoints_survive_the_wire_and_the_trim():
    from examples.leader_follower.stages import pack_waypoints, unpack_waypoints
    from examples.av_pipeline.pipeline.objects.objects import Location, Rotation, Transform, Waypoints
    from collections import deque

    wps = Waypoints(deque(Transform(Location(i, 2.0 * i, 0.0), Rotation(0, 90, 0)) for i in range(30)),
                    deque(float(i) for i in range(30)))
    back = unpack_waypoints(decode(encode(pack_waypoints(wps, 10))))
    assert len(back.waypoints) == 10 and len(back.target_speeds) == 30
    assert back.waypoints[3].location.y == 6.0 and math.isclose(back.waypoints[3].rotation.yaw, 90)
    assert pack_waypoints(None) is None
