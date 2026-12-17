#!/usr/bin/env python
"""Surveillance scenario: one red car at rest in a lane, 140 m from a roadside camera.

What this is for:
    Spawns the target of the surveillance app and keeps it in the world. The
    client starts it and holds its speed, so the scenario drives nothing: it
    idles until ``DURATION_S`` and then destroys the target.

How it fits into CADET:
    Loaded by ScenarioRunner via ``Approach.xml`` (scenario type
    ``SurveillanceApproachScenario``) as the surveillance app's sim hook. The
    target is spawned with role name ``hero``, which is how the CADET client
    finds it. Uses the ScenarioRunner (``srunner``) API, an external dependency.
"""
import os

import carla
import py_trees
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import ActorDestroy, Idle
from srunner.scenarios.basic_scenario import BasicScenario

VEHICLE_NAME = os.environ.get("CADET_SCENARIO_VEHICLE", "audi.a2")
# Red, because a car's colour changes whether a detector finds it.
COLOUR = "255,0,0"
SPAWN = carla.Transform(carla.Location(x=154.0, y=105.4, z=0.5), carla.Rotation(yaw=180.0))
DURATION_S = 120


class SurveillanceApproachScenario(BasicScenario):
    """A single target vehicle, spawned at rest."""

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=DURATION_S + 30):
        self.timeout = timeout
        self.target = None
        # ScenarioRunner has spawned the XML's ego; the target takes its place.
        for actor in world.get_actors().filter("vehicle.*"):
            actor.destroy()
        super(SurveillanceApproachScenario, self).__init__(
            "SurveillanceApproachScenario", ego_vehicles, config, world, debug_mode,
            criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        blueprint = CarlaDataProvider._blueprint_library.find("vehicle." + VEHICLE_NAME)
        blueprint.set_attribute("color", COLOUR)
        blueprint.set_attribute("role_name", "hero")
        self.target = self.world.spawn_actor(blueprint, SPAWN)
        self.target.set_autopilot(False)
        self.other_actors.append(self.target)

    def _create_behavior(self):
        behavior = py_trees.composites.Sequence("SurveillanceSequence")
        behavior.add_child(Idle(DURATION_S))
        behavior.add_child(ActorDestroy(self.target))
        return behavior

    def _create_test_criteria(self):
        return []
