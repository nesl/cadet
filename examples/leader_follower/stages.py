"""The perception and control stages of the leader-follower app.

What this is for:
    Runs the Ch3 pipeline on a frame: detector, tracker, depth location history,
    linear prediction and waypoint planner (perception), then the PID or MPC
    controller (control). The two halves are separate so each can sit on the
    device or the cloud node.

What it contains:
    - :func:`configure`: sets the pipeline's parameters from the config.
    - :class:`Perception`: a frame message in, a plan message out.
    - :class:`Control`: a plan message in, a control message out.
    - :func:`pack_waypoints` / :func:`unpack_waypoints`: the plan as plain data.

How it fits into CADET:
    :mod:`examples.leader_follower.app` builds one or both per node. Messages are
    plain dicts (numbers, lists, numpy arrays) so they cross a link in the safe
    wire encoding. The calls mirror the Ch3 local and cloud servers, over the
    library in :mod:`examples.av_pipeline`.
"""
import time
from collections import deque

import numpy as np

from examples.av_pipeline import params
from examples.leader_follower import images
from examples.av_pipeline.pipeline.control.controller import Controller
from examples.av_pipeline.pipeline.detection.object_detection import ObjectDetector
from examples.av_pipeline.pipeline.objects.frames import CameraFrame, DepthFrame
from examples.av_pipeline.pipeline.objects.messages import ObstacleTrajectoriesMessage
from examples.av_pipeline.pipeline.objects.objects import (
    DepthCameraSetup, Location, Pose, Rotation, Transform, Vector3D, Waypoints,
)
from examples.av_pipeline.pipeline.perception.location_history import ObstacleLocationHistory
from examples.av_pipeline.pipeline.perception.object_tracking import ObjectTracker
from examples.av_pipeline.pipeline.planning.planner import WaypointPlanner
from examples.av_pipeline.pipeline.prediction.predictor import get_predictions


def configure(config, overrides, detector_weights, detector_device):
    """Set the pipeline's module-level parameters for this process.

    The camera size, field of view and rate come from ``source``; ``overrides``
    (``app.params.ch3``) may set any other parameter of
    :mod:`examples.av_pipeline.params`, and a name that is not one is an error.
    """
    cam = config.source.camera
    params.camera_image_width, params.camera_image_height = cam.width, cam.height
    params.camera_fov = cam.fov
    params.simulator_fps = config.source.fps
    params.detector_weights, params.detector_device = detector_weights, detector_device
    for name, value in overrides.items():
        if not hasattr(params, name):
            raise ValueError("app.params.ch3.{}: not a pipeline parameter".format(name))
        setattr(params, name, value)


def pose_of(values):
    """A pipeline pose from ``(x, y, z, yaw, speed, pitch, roll, vx, vy, vz)``."""
    x, y, z, yaw, speed, pitch, roll, vx, vy, vz = values
    return Pose(Transform(Location(x, y, z), Rotation(pitch, yaw, roll)), speed, Vector3D(vx, vy, vz))


def pack_waypoints(waypoints, limit=None):
    """A planner's waypoints as ``{wps: [[x, y, z, pitch, yaw, roll]], speeds}``, or None."""
    if waypoints is None:
        return None
    wps = list(waypoints.waypoints)[:limit]
    return {
        "wps": [[t.location.x, t.location.y, t.location.z,
                 t.rotation.pitch, t.rotation.yaw, t.rotation.roll] for t in wps],
        "speeds": [float(v) for v in waypoints.target_speeds],
    }


def unpack_waypoints(packed):
    """The inverse of :func:`pack_waypoints`."""
    if packed is None:
        return None
    wps = deque(Transform(Location(x, y, z), Rotation(p, yw, r)) for x, y, z, p, yw, r in packed["wps"])
    return Waypoints(wps, deque(packed["speeds"]))


def _boxes(obstacles):
    """``id:xmin,ymin,xmax,ymax`` per obstacle, joined by ``;``."""
    return ";".join("{}:{:.0f},{:.0f},{:.0f},{:.0f}".format(
        o.id, o.bounding_box_2D.x_min, o.bounding_box_2D.y_min, o.bounding_box_2D.x_max, o.bounding_box_2D.y_max)
        for o in obstacles)


def _num(value):
    return None if value is None else float(value)


class Perception:
    """Frame message to plan message: detect, track, locate, predict, plan."""

    def __init__(self):
        self.detector = ObjectDetector()
        self.tracker = ObjectTracker()
        self.history = ObstacleLocationHistory()
        self.planner = WaypointPlanner(None)
        self._depth_setup = DepthCameraSetup(
            "depth_center_camera", params.camera_image_width, params.camera_image_height,
            Transform(Location(1.3, 0.0, 1.8), Rotation(pitch=-15)), params.camera_fov)

    def run(self, msg):
        """``msg``: ``{frame_id, sim_time, pose}`` and the frame as ``rgb`` and ``depth_raw``, or ``rgb_jpeg`` and ``depth_png``."""
        t0 = time.time()
        pose = pose_of(msg["pose"])
        if "rgb_jpeg" in msg:
            rgb, depth_norm = images.decode(msg["rgb_jpeg"], msg["depth_png"])
            depth = DepthFrame(depth_norm, self._depth_setup)
        else:
            rgb = msg["rgb"]
            depth = DepthFrame.from_simulator_frame(
                SimpleNamespace(raw_data=msg["depth_raw"], height=rgb.shape[0], width=rgb.shape[1]), self._depth_setup)
        frame = CameraFrame(np.ascontiguousarray(rgb[:, :, ::-1]), "BGR")
        timestamp = msg["frame_id"]
        info = {"sim_time": msg["sim_time"], "depth_ms": (time.time() - t0) * 1000}
        td = time.time()
        timestamp, obstacles, _ = self.detector.get_obstacles(timestamp, frame)
        info["infer_ms"] = (time.time() - td) * 1000
        timestamp, tracked, info["tracker_ms"] = self.tracker.get_tracked_obstacles(timestamp, frame, obstacles)
        trajectories, predictions, waypoints = [], [], None
        info["perceived_gap"] = None
        th = time.time()
        if tracked:
            timestamp, trajectories = self.history.get_location_history(timestamp, pose, depth, tracked)
            if trajectories:
                location = trajectories[0].obstacle.transform.location
                info["perceived_gap"] = pose.transform.location.distance(location) - params.ego_half_length
        info["history_ms"] = (time.time() - th) * 1000
        tp = time.time()
        if trajectories:
            predictions, _ = get_predictions(ObstacleTrajectoriesMessage(trajectories))
        info["predict_ms"] = (time.time() - tp) * 1000
        if predictions:
            waypoints, info["planner_ms"] = self.planner.get_waypoints(timestamp, pose, predictions)
        info["n_dets"], info["n_tracks"] = len(obstacles), len(tracked)
        info["detections"] = _boxes(obstacles)
        info["tracks"] = _boxes(tracked)
        info["perception_ms"] = (time.time() - t0) * 1000
        return {"kind": "plan", "frame_id": msg["frame_id"], "sim_time": msg["sim_time"],
                "pose": msg["pose"], "waypoints": waypoints, "info": info}


class Control:
    """Plan message to control message."""

    def __init__(self):
        self.controller = Controller()

    def run(self, plan):
        """``plan['waypoints']`` is a planner's waypoints, or already packed."""
        t0 = time.time()
        waypoints = plan["waypoints"]
        if isinstance(waypoints, dict):
            waypoints = unpack_waypoints(waypoints)
        gap = {"gap": plan["info"].get("perceived_gap"), "sim_time": plan["sim_time"]}
        steer, throttle, brake, _ = self.controller.get_control_instructions(
            plan["frame_id"], pose_of(plan["pose"]), waypoints, gap)
        ctl = self.controller
        lead = getattr(ctl, "v_lead_est", None) if ctl.v_ref is not None else None
        info = dict(plan["info"], control_ms=(time.time() - t0) * 1000, pid_output=_num(ctl.last_pid_output),
                    v_ref=_num(ctl.v_ref), v_lead_est=_num(lead))
        return {"kind": "control", "frame_id": plan["frame_id"], "steer": float(steer),
                "throttle": float(throttle), "brake": float(brake), "info": info}
