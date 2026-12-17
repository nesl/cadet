#!/usr/bin/env python
"""Leader-follower scenario: an ego and a leader ahead of it on its lane, both at rest.

What this is for:
    Spawns the two vehicles of the leader-follower app. The ego is the ``hero``
    the CADET client attaches to. The leader has its physics off and the role
    name ``leader``; the client moves it from the speed profile in the config.
    The scenario drives nothing: it idles until ``DURATION_S`` and then destroys
    both.

How it fits into CADET:
    Loaded by ScenarioRunner via ``Follow.xml`` (scenario type
    ``LeaderFollowScenario``) as the app's sim hook. ``CADET_FOLLOW_SPAWN``
    (``x,y,z,yaw,gap_m``, set from ``app.params``) gives the ego's pose and how
    far along its lane the leader starts; the ego's model is
    ``CADET_SCENARIO_VEHICLE``. Uses the ScenarioRunner (``srunner``) API, an
    external dependency.
"""
import os

import carla
import py_trees
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import ActorDestroy, Idle
from srunner.scenarios.basic_scenario import BasicScenario

EGO_NAME = os.environ.get("CADET_SCENARIO_VEHICLE", "lincoln.mkz_2017")
LEADER_NAME = "nissan.patrol"
LEADER_COLOUR = "255,255,0"
DURATION_S = 300


def _spawn():
    x, y, z, yaw, gap = (float(v) for v in os.environ.get(
        "CADET_FOLLOW_SPAWN", "396.0,175.0,0.3,-90.0,30.0").split(","))
    return carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)), gap


class LeaderFollowScenario(BasicScenario):
    """The ego and the leader, spawned at rest."""

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=DURATION_S + 30):
        self.timeout = timeout
        self.actors = []
        # ScenarioRunner has spawned the XML's ego; the pair takes its place.
        for actor in world.get_actors().filter("vehicle.*"):
            actor.destroy()
        super(LeaderFollowScenario, self).__init__(
            "LeaderFollowScenario", ego_vehicles, config, world, debug_mode,
            criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        library = CarlaDataProvider._blueprint_library
        ego_at, gap = _spawn()
        ahead = self.world.get_map().get_waypoint(ego_at.location).next(gap)[0].transform
        # One metre up, so the leader does not spawn inside the road.
        leader_at = carla.Transform(
            carla.Location(ahead.location.x, ahead.location.y, ahead.location.z + 1.0), ahead.rotation)
        ego_bp = library.find("vehicle." + EGO_NAME)
        ego_bp.set_attribute("role_name", "hero")
        leader_bp = library.find("vehicle." + LEADER_NAME)
        leader_bp.set_attribute("role_name", "leader")
        leader_bp.set_attribute("color", LEADER_COLOUR)
        for blueprint, at in ((ego_bp, ego_at), (leader_bp, leader_at)):
            actor = self.world.spawn_actor(blueprint, at)
            actor.set_autopilot(False)
            self.actors.append(actor)
            self.other_actors.append(actor)
        self.actors[1].set_simulate_physics(False)

    def _create_behavior(self):
        behavior = py_trees.composites.Sequence("LeaderFollowSequence")
        behavior.add_child(Idle(DURATION_S))
        for actor in self.actors:
            behavior.add_child(ActorDestroy(actor))
        return behavior

    def _create_test_criteria(self):
        return []
