"""Surveillance app (CADET example): a roadside camera watches a car approach.

What this is for:
    Measures how far away a detector first finds an approaching car, and how
    well it estimates the car's speed, when the camera frames cross a link to a
    detection server. A static RGB and depth pair looks along a straight road at
    a target driving toward it at constant speed.

What it contains:
    - :class:`SurveillanceParams`: the app's typed parameters.
    - :class:`SurveillanceServerApp`: YOLO on the RGB frame, the depth of each
      car detection, its world position and an online speed estimate.
    - :class:`SurveillanceClientApp`: holds the target's speed, sends one frame
      at a time (the next goes out only when the last is answered), and scores
      each reply against the projected ground truth.
    - :class:`SurveillanceApp`: the plugin, registered on import.
    The geometry lives in :mod:`examples.surveillance.geometry`.

How it fits into CADET:
    ``--app-module examples.surveillance.app``. The source is a CARLA source
    with ``camera.static`` set, so frames are the roadside camera's, with the
    depth image as raw bytes in the frame meta. The scenario that spawns the
    target is ``scenarios/approach_scenario.py``.
"""
import csv
import json
import math
import os
import time
from queue import Empty, Queue
from threading import Thread
from typing import List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Literal

from cadet.core.apps import AppPlugin, register_app
from cadet.core import frames
from cadet.core.codec import decode as wire_decode
from cadet.core.codec import encode as wire_encode
from cadet.core.model_registry import ModelRegistry, device_for_models, torch_device_for
from examples.braking.flat.app import BrakingApp
from examples.surveillance.geometry import (
    Camera, SpeedWindow, box_corners_world, central_depth, decode_depth, iou, project_box,
)

COCO_CAR = 2


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SurveillanceParams(_Strict):
    """Parameters for the surveillance app."""

    plugin: Literal["surveillance"] = "surveillance"
    target_speed_mps: float = 10.0  # re-applied on every client loop
    end_distance_m: float = 10.0  # the run ends at this camera-to-target distance
    max_wall_s: float = 40.0
    preroll_s: float = 1.5  # first frame to the target starting, at rest
    conf: float = 0.3
    iou_gt: float = 0.3  # IoU with the projected ground-truth box for a detection to count
    confirm_frames: int = 3  # consecutive matched replies for a confirmed detection
    central_frac: float = 0.2  # central share of a box whose median depth is used
    window: int = 10  # positions in the speed fit
    jpeg_quality: int = 90  # RGB JPEG quality on the wire
    imgsz: List[int] = Field(default_factory=lambda: [480, 640])


def camera_from_config(config) -> Camera:
    """The static camera's pinhole model, from ``source.camera``."""
    cam = config.source.camera
    pose = cam.static
    return Camera(pose.x, pose.y, pose.z, pose.yaw, pose.pitch, cam.width, cam.height, cam.fov)


class SurveillanceServerApp:
    """Detects cars, takes each one's depth, replies with the boxes and a speed estimate."""

    def __init__(self, config, model_search_dirs: List[str], logger=None):
        self.cfg = config
        self.params = SurveillanceParams.model_validate(config.app.params)
        self.search_dirs = model_search_dirs
        self._log = logger or (lambda m: None)
        self._cam = camera_from_config(config)
        self._speed = SpeedWindow(self.params.window)
        self._model = None

    def setup(self, ctx=None) -> None:
        from ultralytics import YOLO

        device = device_for_models(self.cfg)
        res = ModelRegistry.from_config(self.cfg.models, device).resolve(
            self.cfg.models.model, self.search_dirs)
        if res.path is None:
            raise RuntimeError(
                "model artifact {!r} not found under {}".format(res.artifact, self.search_dirs))
        self._device = torch_device_for(self.cfg)
        self._log("[server] loading model {} ({}) on {}".format(
            self.cfg.models.model, res.path, self._device))
        self._model = YOLO(res.path)

    def _predict(self, bgr):
        return self._model.predict(
            bgr, verbose=False, device=self._device, conf=self.params.conf,
            classes=[COCO_CAR], imgsz=self.params.imgsz)

    def warmup(self) -> None:
        cam = self.cfg.source.camera
        self._predict(np.full((cam.height, cam.width, 3), 114, np.uint8))

    def handle(self, payload: bytes, ctx=None) -> Optional[bytes]:
        message = wire_decode(payload)
        t_start = time.time()
        rgb = frames.decode_rgb(message["rgb_jpeg"])
        result = self._predict(np.ascontiguousarray(rgb[:, :, ::-1]))  # the detector takes BGR, as OpenCV frames are
        depth = frames.decode_depth(message["depth_png"])
        detections = []
        for box in result[0].boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].cpu().numpy()]
            metres = central_depth(depth, (x1, y1, x2, y2), self.params.central_frac)
            world = None
            if math.isfinite(metres):
                world = [float(v) for v in self._cam.backproject(
                    (x1 + x2) / 2.0, (y1 + y2) / 2.0, metres)]
            detections.append({"box": [x1, y1, x2, y2], "conf": float(box.conf[0]),
                               "depth_m": metres if world else None, "world": world})
        located = [d for d in detections if d["world"] is not None]
        speed = None
        if located:
            best = max(located, key=lambda d: d["conf"])
            speed = self._speed.add(message["capture_sim"], best["world"])
        return wire_encode({
            "frame_id": message["frame_id"], "detections": detections, "est_speed": speed,
            "server_processing_time": time.time() - t_start,
        })

    def stop_after_reply(self) -> bool:
        return False

    def teardown(self, ctx=None) -> None:
        pass


FRAME_FIELDS = [
    "frame_id", "capture_sim", "gt_distance_m", "gt_speed_mps", "gt_box", "send_s", "reply_s",
    "server_ms", "n_detections", "matched", "est_speed", "payload_bytes",
]


class SurveillanceClientApp:
    """Holds the target's speed, sends one frame at a time, scores each reply."""

    def __init__(self, config, run_id: str, rep: int, csv_path: str, logger=None):
        self.cfg = config
        self.params = SurveillanceParams.model_validate(config.app.params)
        self._log = logger or (lambda m: None)
        self._out_dir = os.path.dirname(csv_path)
        self._cam = camera_from_config(config)
        self._replies: "Queue" = Queue()
        self._rows = {}
        self._in_flight = None
        self._next_id = 0
        self._t_first = None
        self._t_run = None  # wall time the target was released
        self._done = False
        self._bounds = None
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

    def translate_action(self, frame, reply, ctx) -> None:
        now = time.time()
        if frame is not None and self._t_first is None:
            self._t_first = now
        released = self._t_first is not None and now - self._t_first >= self.params.preroll_s
        if released:
            if self._t_run is None:
                self._t_run = now
            self.source.set_target_velocity(self.params.target_speed_mps)
            self.source.apply_control(0.4, 0.0, 0.0)
        if reply is not None:
            self._score(*reply)
        if released and self._distance_now() <= self.params.end_distance_m:
            self._log("[client] target reached {} m".format(self.params.end_distance_m))
            self._done = True
        elif self._t_run is not None and now - self._t_run > self.params.max_wall_s:
            self._done = True

    def _target_box(self, pose):
        """The target's projected ground-truth box and camera distance at ``pose``."""
        if self._bounds is None:
            self._bounds = self.source.vehicle.bounding_box
        extent = self._bounds
        offset = (extent.location.x, extent.location.y, extent.location.z)
        corners = box_corners_world(
            pose[:3], pose[3], (extent.extent.x, extent.extent.y, extent.extent.z), offset)
        centre = (pose[0] + offset[0], pose[1] + offset[1], pose[2] + offset[2])
        distance = math.sqrt(sum((c - p) ** 2 for c, p in zip(centre, self._cam.pos)))
        return project_box(self._cam, corners), distance

    def _distance_now(self) -> float:
        pose = self.source.pose_at(None)
        return self._target_box(pose)[1] if pose else float("inf")

    def should_transmit(self, ctx) -> bool:
        return self._t_run is not None and not self._done and self._in_flight is None

    def process_frame(self, frame, ctx) -> bytes:
        pose = self.source.pose_at(frame.meta["frame"])
        box, distance = self._target_box(pose) if pose else (None, float("nan"))
        self._in_flight = self._next_id
        self._rows[self._next_id] = {
            "frame_id": self._next_id, "capture_sim": frame.meta["capture_sim"],
            "gt_distance_m": distance, "gt_speed_mps": pose[4] if pose else None,
            "gt_box": box, "send_s": time.time() - self._t_run,
        }
        height, width = frame.image.shape[:2]
        payload = wire_encode({
            "frame_id": self._next_id, "capture_sim": frame.meta["capture_sim"],
            "rgb_jpeg": frames.encode_rgb(frame.image, self.params.jpeg_quality),
            "depth_png": frames.encode_depth(decode_depth(frame.meta["depth_raw"], height, width)),
        })
        self._rows[self._next_id]["payload_bytes"] = len(payload)
        return payload

    def on_frame_sent(self, frame, ctx) -> None:
        self._next_id += 1

    def collect_metrics(self, frame, ctx) -> None:
        pass

    def _score(self, t_reply: float, reply: dict) -> None:
        row = self._rows[reply["frame_id"]]
        gt_box = row["gt_box"]
        best = max((iou(d["box"], gt_box) for d in reply["detections"]), default=0.0) \
            if gt_box else 0.0
        row.update({
            "reply_s": t_reply - self._t_run, "server_ms": reply["server_processing_time"] * 1000.0,
            "n_detections": len(reply["detections"]), "matched": best >= self.params.iou_gt,
            "est_speed": reply["est_speed"],
        })
        self._in_flight = None

    def is_done(self, ctx) -> bool:
        return self._done and self._in_flight is None

    def message_stats(self):
        from cadet.metrics.link_report import MessageStats

        rows = [r for r in self._rows.values()]
        answered = [r for r in rows if "reply_s" in r]
        return MessageStats(
            sent=len(rows), received=len(answered),
            latencies_ms=[(r["reply_s"] - r["send_s"]) * 1000.0 for r in answered])

    def summary(self) -> dict:
        """First and confirmed detection distances, and speed error, from the scored frames."""
        rows = [self._rows[k] for k in sorted(self._rows) if "reply_s" in self._rows[k]]
        first = next((r for r in rows if r["matched"]), None)
        confirmed = None
        for i in range(len(rows) - self.params.confirm_frames + 1):
            run = rows[i:i + self.params.confirm_frames]
            if all(r["matched"] for r in run):
                confirmed = run[0]
                break
        errors = [abs(r["est_speed"] - r["gt_speed_mps"]) for r in rows
                  if r["est_speed"] is not None and r["gt_speed_mps"] is not None]
        return {
            "frames_sent": len(self._rows), "frames_answered": len(rows),
            "first_detection_m": first["gt_distance_m"] if first else None,
            "confirmed_detection_m": confirmed["gt_distance_m"] if confirmed else None,
            "speed_error_mean_mps": sum(errors) / len(errors) if errors else None,
            "speed_estimates": len(errors),
            "pair_rejects": getattr(self.source, "pair_rejects", None),
        }

    def finish(self, ctx) -> None:
        with open(os.path.join(self._out_dir, "frames.csv"), "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FRAME_FIELDS, restval="")
            writer.writeheader()
            for key in sorted(self._rows):
                writer.writerow(self._rows[key])
        summary = self.summary()
        with open(os.path.join(self._out_dir, "summary.json"), "w") as handle:
            json.dump(summary, handle, indent=2)
        self._log("[client] ==== FINAL REPORT ==== {}".format(json.dumps(summary)))


@register_app
class SurveillanceApp(AppPlugin):
    name = "surveillance"
    params_model = SurveillanceParams
    sim_hooks = staticmethod(BrakingApp.sim_hooks)

    @staticmethod
    def build_server(config, model_search_dirs, logger=None, node_name=None) -> SurveillanceServerApp:
        return SurveillanceServerApp(config, model_search_dirs, logger=logger)

    @staticmethod
    def build_client(config, run_id, rep, csv_path, logger=None, node_name=None):
        return SurveillanceClientApp(config, run_id, rep, csv_path, logger=logger)
