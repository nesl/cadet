"""Leader-follower app (CADET example): an ego follows a leader, perception and control placed on nodes.

What this is for:
    A closed-loop car-following run. The leader drives a speed profile from the
    config; the ego's camera frames go through the Ch3 perception and control
    pipeline and its commands drive the ego. The perception half and the control
    half each sit on the device or the cloud node, independently, so a run can
    be device/device, cloud/cloud, device/cloud or cloud/device, each hop with
    its own link.

What it contains:
    - :class:`FollowParams`: the placement, the leader profile, the run length
      and the pipeline parameter overrides.
    - :class:`FollowServerApp`: one node. It runs the stages placed on it and
      forwards what remains to the cloud node.
    - :class:`FollowClientApp`: holds the leader's profile, sends one frame at a
      time, applies each reply to the ego and scores it against ground truth.
    - :class:`FollowApp`: the plugin, registered on import.
    The stages are in :mod:`examples.leader_follower.stages`, the leader's motion
    in :mod:`examples.leader_follower.leader`.

How it fits into CADET:
    ``--app-module examples.leader_follower.app`` with
    ``examples/leader_follower/leader_follower.yaml``. Nodes ``client``,
    ``device`` and ``cloud``: the client talks to the device, and the device to
    the cloud when a stage is placed there, over the link declared for each hop.
    The source is a CARLA source with ``camera.depth`` (an RGB and depth pair at
    the ego mount), in the asynchronous world. ``scenarios/follow_scenario.py``
    spawns the ego and the leader.
"""
import csv
import json
import math
import os
import time
from queue import Empty, Queue
from threading import Thread
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Literal

from cadet.config.schema import Spawn
from cadet.core.apps import AppPlugin, register_app
from cadet.core.codec import decode as wire_decode
from cadet.core.codec import encode as wire_encode
from cadet.core.model_registry import ModelRegistry, device_for_models, torch_device_for
from cadet.core.transport import FramedSocketTransport
from examples.braking.flat.app import BrakingApp

LEADER_ROLE = "leader"
CLOUD_CONNECT_RETRY_S = 30.0
PLAN_WAYPOINTS = 10  # waypoints sent to a control stage on another node (as the Ch3 device did)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Placement(_Strict):
    """The node each half of the pipeline runs on."""

    perception: Literal["device", "cloud"] = "device"
    control: Literal["device", "cloud"] = "device"


def _ch3_leader() -> List[Dict[str, Any]]:
    """The Ch3 leader: 15 m/s for 100 m from a standing start, then a hard stop."""
    return [{"name": "drive", "to": 15.0, "accel": 1000.0},
            {"name": "cruise", "hold": 100.0 / 15.0},
            {"name": "stop", "to": 0.0, "accel": 1000.0}]


class Tier(_Strict):
    """What one node runs: its detector, and the pipeline parameters it sets over the common ones."""

    model: str
    ch3: Dict[str, Any] = Field(default_factory=dict)


class FollowParams(_Strict):
    """Parameters for the leader-follower app."""

    plugin: Literal["leader_follower"] = "leader_follower"
    placement: Placement = Field(default_factory=Placement)
    cloud_node: str = "cloud"
    # Where the ego starts, and how far ahead along its lane the leader does.
    ego_spawn: Spawn = Field(default_factory=lambda: Spawn(x=396.0, y=175.0, z=0.3, yaw=-90.0))
    start_gap_m: float = 30.0
    # The leader's speed from rest: ``{name, to, accel}`` ramps, ``{name, hold}`` holds.
    leader_profile: List[Dict[str, Any]] = Field(default_factory=_ch3_leader)
    max_sim_s: float = 34.0  # the run ends this long (simulation time) after the profile starts
    max_wall_s: float = 300.0
    # How a frame crosses a link: the raw arrays (the wire codec zlib-compresses them, as Ch3 did),
    # or a JPEG and a 16-bit PNG depth (examples.leader_follower.images).
    frame_encoding: Literal["zlib", "jpeg"] = "zlib"
    jpeg_quality: int = 90
    # Overrides of examples.av_pipeline.params (controller_type, gap_law, gap_d0, ...).
    ch3: Dict[str, Any] = Field(default_factory=lambda: {"stop_for_vehicles": True})
    # Per node: its detector and its own overrides (tracker_type, controller_type). A node
    # with no entry runs ``models.model`` and the common overrides.
    tiers: Dict[str, Tier] = Field(default_factory=dict)


class FollowServerApp:
    """One node: runs its stages, forwards what is left to the cloud node."""

    def __init__(self, config, model_search_dirs: List[str], logger=None, node_name=None):
        self.cfg = config
        self.params = FollowParams.model_validate(config.app.params)
        self.search_dirs = model_search_dirs
        self._log = logger or (lambda m: None)
        if node_name not in ("device", "cloud"):
            raise RuntimeError("the leader-follower server nodes are 'device' and 'cloud', not {!r}".format(node_name))
        self._tier = node_name
        self._perception = self._control = self._cloud = None

    def setup(self, ctx=None) -> None:
        from examples.leader_follower import stages

        place = self.params.placement
        tier = self.params.tiers.get(self._tier)
        weights = None
        if place.perception == self._tier:
            res = ModelRegistry.from_config(self.cfg.models, device_for_models(self.cfg)).resolve(
                tier.model if tier else self.cfg.models.model, self.search_dirs)
            if res.path is None:
                raise RuntimeError(
                    "model artifact {!r} not found under {}".format(res.artifact, self.search_dirs))
            weights = res.path
        stages.configure(self.cfg, dict(self.params.ch3, **(tier.ch3 if tier else {})), weights,
                         torch_device_for(self.cfg))
        if weights is not None:
            self._perception = stages.Perception()
        if place.control == self._tier:
            self._control = stages.Control()
        self._log("[{}] perception={} control={}".format(
            self._tier, self._perception is not None, self._control is not None))

    def _connect_cloud(self):
        """The link to the cloud node, opened on the first frame: the cloud node starts after this one."""
        node = next(n for n in self.cfg.nodes if n.name == self.params.cloud_node)
        return FramedSocketTransport.connect(
            node.host, node.port, retry_s=CLOUD_CONNECT_RETRY_S,
            protocol=self.cfg.transport.protocol, mode=self.cfg.transport.mode)

    def _run(self, msg):
        if msg["kind"] == "frame" and self._perception is not None:
            msg = self._perception.run(msg)
            msg["info"]["perception_tier"] = self._tier
        if msg["kind"] == "plan" and self._control is not None:
            msg = self._control.run(msg)
            msg["info"]["control_tier"] = self._tier
        return msg

    @staticmethod
    def _on_wire(msg, limit=None):
        """The message with a planner's waypoints as plain data."""
        from examples.leader_follower.stages import pack_waypoints

        if msg["kind"] == "plan" and not isinstance(msg["waypoints"], dict):
            msg = dict(msg, waypoints=pack_waypoints(msg["waypoints"], limit))
        return wire_encode(msg)

    def handle(self, payload: bytes, ctx=None) -> Optional[bytes]:
        t_in = t0 = time.time()
        msg = wire_decode(payload)
        decode_ms = (time.time() - t0) * 1000.0
        out = self._run(msg)
        if out["kind"] != "control" and self._tier == "device":
            if self._cloud is None:
                self._cloud = self._connect_cloud()
            t0 = time.time()
            # A frame no stage here touched goes on as it came.
            self._cloud.send(payload if out is msg else self._on_wire(out, PLAN_WAYPOINTS))
            out = self._run(wire_decode(self._cloud.recv()))
            out["info"]["cloud_ms"] = (time.time() - t0) * 1000.0
        out["info"][self._tier + "_decode_ms"] = decode_ms
        out["info"][self._tier + "_handle_ms"] = (time.time() - t_in) * 1000.0
        return self._on_wire(out)

    def stop_after_reply(self) -> bool:
        return False

    def teardown(self, ctx=None) -> None:
        if self._cloud is not None:
            self._cloud.close()


def bumper_gap(ego, leader, ego_half_length, leader_extent):
    """The gap between the two boxes' surfaces along the ego's heading (m).

    ``ego`` and ``leader`` are ``(x, y, z, yaw_deg, ...)``; ``leader_extent`` is
    the leader's half length and half width.
    """
    yaw = math.radians(ego[3])
    along = (leader[0] - ego[0]) * math.cos(yaw) + (leader[1] - ego[1]) * math.sin(yaw)
    dyaw = math.radians(leader[3] - ego[3])
    half_leader = abs(leader_extent[0] * math.cos(dyaw)) + abs(leader_extent[1] * math.sin(dyaw))
    return along - ego_half_length - half_leader


FRAME_FIELDS = [
    "frame_id", "capture_sim", "send_s", "reply_s", "rtt_ms", "payload_bytes", "gt_gap_m", "perceived_gap_m",
    "gap_error_m", "ego_speed_mps", "leader_speed_mps", "v_ref", "v_lead_est", "throttle",
    "steer", "brake", "n_dets", "n_tracks", "infer_ms", "tracker_ms", "planner_ms", "perception_ms",
    "control_ms", "perception_tier", "control_tier", "cloud_ms",
    "capture_to_send_ms", "encode_ms", "depth_ms", "history_ms", "predict_ms",
    "device_decode_ms", "device_handle_ms", "cloud_decode_ms", "cloud_handle_ms",
    "detections", "tracks",
]
TRACE_FIELDS = ["frame", "sim_time", "ego_x", "ego_y", "ego_yaw", "ego_speed",
                "leader_x", "leader_y", "leader_speed", "gap_m"]


class FollowClientApp:
    """Drives the leader, sends one frame at a time, applies each command, scores the run."""

    def __init__(self, config, run_id: str, rep: int, csv_path: str, logger=None, node_name=None):
        self.cfg = config
        self.params = FollowParams.model_validate(config.app.params)
        self._log = logger or (lambda m: None)
        self._out_dir = os.path.dirname(csv_path)
        self._replies: "Queue" = Queue()
        self._rows: Dict[int, Dict[str, Any]] = {}
        self._in_flight = None
        self._next_id = 0
        self._skipped = 0  # frames the camera offered while one was still in flight
        self._wall0 = None
        self._t_release = None  # simulation time the profile started
        self._wall_release = None
        self._done = False
        self._driver = None
        self._extents = None
        self.source = None
        self.transport = None

    def setup(self, ctx) -> None:
        self.source = ctx.source
        self.transport = ctx.transport
        Thread(target=self._reply_listener, daemon=True).start()

    def _reply_listener(self) -> None:
        while True:
            try:
                raw = self.transport.recv()
            except Exception:
                break
            if raw is None:
                break
            self._replies.put((time.time(), wire_decode(raw)))

    def poll_reply(self, ctx) -> Optional[tuple]:
        try:
            return self._replies.get_nowait()
        except Empty:
            return None

    def _attach_driver(self) -> None:
        """Take hold of the leader once the scenario has spawned it."""
        from examples.leader_follower.leader import LeaderDriver

        leader = self.source.find_vehicle(LEADER_ROLE)
        if leader is None:
            return
        e, l = self.source.vehicle.bounding_box.extent, leader.bounding_box.extent
        self._extents = (e.x, (l.x, l.y))
        self._driver = LeaderDriver(
            self.source.world, self.source.vehicle, leader, self.params.leader_profile)

    def translate_action(self, frame, reply, ctx) -> None:
        if self._driver is None:
            self._attach_driver()
        if reply is not None:
            self._on_reply(*reply)
        if self._t_release is not None and self._driver.trace:
            elapsed = self._driver.trace[-1][-1] - self._t_release
            if elapsed >= self.params.max_sim_s or time.time() - self._wall0 > self.params.max_wall_s:
                self._log("[client] run ended after {:.1f} s of simulation".format(elapsed))
                self._done = True

    def should_transmit(self, ctx) -> bool:
        if self._driver is None or self._done:
            return False
        if self._in_flight is not None:
            self._skipped += 1
            return False
        return True

    def process_frame(self, frame, ctx) -> bytes:
        number = frame.meta["frame"]
        pose = self.source.pose_at(number) or self.source.pose_at(None)
        if self._wall0 is None:
            self._wall0 = time.time()
        gt = self._driver.poses.get(number)
        self._in_flight = self._next_id
        self._rows[self._next_id] = {
            "frame_id": self._next_id, "capture_sim": frame.meta["capture_sim"],
            "send_s": time.time() - self._wall0,
            "gt_gap_m": bumper_gap(gt[0], gt[1], *self._extents) if gt else None,
            "ego_speed_mps": pose[4], "leader_speed_mps": gt[2] if gt else None,
        }
        t_enc = time.time()
        message = {"kind": "frame", "frame_id": self._next_id, "sim_time": frame.meta["capture_sim"],
                   "pose": tuple(pose)}
        if self.params.frame_encoding == "jpeg":
            from examples.leader_follower import images

            height, width = frame.image.shape[:2]
            message["rgb_jpeg"], message["depth_png"] = images.encode(
                frame.image, images.depth_normalised(frame.meta["depth_raw"], height, width), self.params.jpeg_quality)
        else:
            message.update(rgb=frame.image, depth_raw=frame.meta["depth_raw"])
        payload = wire_encode(message)
        self._rows[self._next_id].update(
            payload_bytes=len(payload), encode_ms=(time.time() - t_enc) * 1000,
            capture_to_send_ms=(t_enc - frame.meta["capture_time"]) * 1000)
        return payload

    def on_frame_sent(self, frame, ctx) -> None:
        self._next_id += 1

    def collect_metrics(self, frame, ctx) -> None:
        pass

    def _on_reply(self, t_reply: float, reply: dict) -> None:
        if self._t_release is None:
            self._driver.release()
            self._t_release = self._driver.trace[-1][-1] if self._driver.trace else 0.0
            self._wall_release = time.time()
        self.source.apply_control(reply["throttle"], reply["steer"], reply["brake"])
        row = self._rows[reply["frame_id"]]
        info = reply["info"]
        perceived = info.get("perceived_gap")
        row.update({
            "reply_s": t_reply - self._wall0, "rtt_ms": (t_reply - self._wall0 - row["send_s"]) * 1000.0,
            "perceived_gap_m": perceived,
            "gap_error_m": None if perceived is None or row["gt_gap_m"] is None else perceived - row["gt_gap_m"],
            "throttle": reply["throttle"], "steer": reply["steer"], "brake": reply["brake"],
            **{k: info.get(k) for k in ("v_ref", "v_lead_est", "n_dets", "n_tracks", "infer_ms", "tracker_ms",
                                        "planner_ms", "perception_ms", "control_ms", "perception_tier",
                                        "control_tier", "cloud_ms", "depth_ms", "history_ms", "predict_ms",
                                        "device_decode_ms", "device_handle_ms", "cloud_decode_ms",
                                        "cloud_handle_ms", "detections", "tracks")},
        })
        self._in_flight = None

    def is_done(self, ctx) -> bool:
        return self._done and self._in_flight is None

    def message_stats(self):
        from cadet.metrics.link_report import MessageStats

        answered = [r for r in self._rows.values() if "reply_s" in r]
        return MessageStats(
            sent=len(self._rows), received=len(answered), latencies_ms=[r["rtt_ms"] for r in answered])

    def _trace_rows(self) -> List[Dict[str, Any]]:
        out = []
        for frame, ego, leader, speed, t in self._driver.trace:
            out.append(dict(zip(TRACE_FIELDS, (
                frame, t, ego[0], ego[1], ego[3], ego[4], leader[0], leader[1], speed,
                bumper_gap(ego, leader, *self._extents)))))
        return out

    def summary(self, trace: List[Dict[str, Any]]) -> dict:
        """Gap error, closest approach and the first detection, from the rows."""
        rows = [r for r in self._rows.values() if "reply_s" in r]
        errors = [abs(r["gap_error_m"]) for r in rows if r["gap_error_m"] is not None]
        gaps = [r["gap_m"] for r in trace]
        first = next((r for r in rows if r["n_dets"]), None)
        return {
            "frames_sent": len(self._rows), "frames_answered": len(rows), "frames_skipped": self._skipped,
            "loop_hz": (len(rows) - 1) / (rows[-1]["reply_s"] - rows[0]["reply_s"]) if len(rows) > 1 else None,
            "first_detection_sim_s": first["capture_sim"] - self._t_release if first and self._t_release is not None else None,
            "gap_error_mean_abs_m": sum(errors) / len(errors) if errors else None,
            "min_gap_m": min(gaps) if gaps else None, "final_gap_m": gaps[-1] if gaps else None,
            "collision": bool(gaps) and min(gaps) <= 0.0,
            "rtt_mean_ms": sum(r["rtt_ms"] for r in rows) / len(rows) if rows else None,
            "pair_rejects": getattr(self.source, "pair_rejects", None),
            **self._following(trace, rows),
        }

    def _following(self, trace, rows):
        """Sim-time metrics, and whether the simulator kept up with the wall clock."""
        from examples.av_pipeline import params
        from examples.leader_follower import metrics

        if self._t_release is None or not trace:
            return {}
        gains = self.params.ch3
        sim_s, wall_s = trace[-1]["sim_time"] - self._t_release, time.time() - self._wall_release
        return {
            "sim_s": sim_s, "wall_s": wall_s, "sim_over_wall": sim_s / wall_s, "valid": metrics.valid(sim_s, wall_s),
            **metrics.score(trace, rows, self._driver.phases, self._t_release,
                            gains.get("gap_d0", params.gap_d0), gains.get("gap_h", params.gap_h)),
        }

    def finish(self, ctx) -> None:
        for name, fields, rows in (
            ("frames.csv", FRAME_FIELDS, [self._rows[k] for k in sorted(self._rows)]),
            ("trace.csv", TRACE_FIELDS, self._trace_rows() if self._driver else []),
        ):
            with open(os.path.join(self._out_dir, name), "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, restval="", extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
        summary = self.summary(self._trace_rows() if self._driver else [])
        with open(os.path.join(self._out_dir, "summary.json"), "w") as handle:
            json.dump(summary, handle, indent=2)
        if self._driver is not None:
            self._driver.close()
        self._log("[client] ==== FINAL REPORT ==== {}".format(json.dumps(summary)))


@register_app
class FollowApp(AppPlugin):
    name = "leader_follower"
    params_model = FollowParams

    @staticmethod
    def sim_hooks(config, model_search_dirs):
        """The braking app's ScenarioRunner hook, plus where the two vehicles start."""
        specs = BrakingApp.sim_hooks(config, model_search_dirs)
        p = FollowParams.model_validate(config.app.params)
        spawn = p.ego_spawn
        for spec in specs:
            spec.env = dict(spec.env or {}, CADET_FOLLOW_SPAWN="{},{},{},{},{}".format(
                spawn.x, spawn.y, spawn.z, spawn.yaw, p.start_gap_m))
        return specs

    @staticmethod
    def build_server(config, model_search_dirs, logger=None, node_name=None) -> FollowServerApp:
        return FollowServerApp(config, model_search_dirs, logger=logger, node_name=node_name)

    @staticmethod
    def build_client(config, run_id, rep, csv_path, logger=None, node_name=None):
        return FollowClientApp(config, run_id, rep, csv_path, logger=logger, node_name=node_name)
