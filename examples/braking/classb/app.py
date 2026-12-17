"""Class B emergency-braking app (CADET example, built on the flat braking app).

What this is for:
    The camera-and-detector braking scenario with the sender and trigger of the
    CLASPR Class B runs: the ego drives at a static obstacle, one JPEG frame is
    in flight at a time, the server answers every frame, and braking is decided
    by a rate-aware time-window rule instead of consecutive detections.

What it contains:
    - :class:`RateTrigger`: fire when ``k`` detections have capture times within
      a window ``W = max(window_s, 1.2 * (k - 1) * p90 inter-result interval)``.
    - :class:`ClassBServerApp` / :class:`ClassBClientApp`: the flat braking apps
      with that trigger, JPEG frames and the one-frame-in-flight sender.
    - :class:`ClassBApp`: the plugin ``braking_b``.

How it fits into CADET:
    Launch with ``--app-module examples.braking.classb.app``. Scenario, brake
    controller, metrics and sim hooks are the flat braking app's.
"""
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np
from typing_extensions import Literal

from cadet.core.apps import register_app
from cadet.core.codec import decode as wire_decode
from cadet.core.codec import encode as wire_encode
from examples.braking.flat.app import (
    BrakingApp,
    BrakingClientApp,
    BrakingParams,
    BrakingServerApp,
)

RATE_FACTOR = 1.2      # W = max(window_s, RATE_FACTOR * (k - 1) * p90 inter-result interval)
RATE_TRAIL = 20        # results in the trailing window for the p90
RATE_MIN_RESULTS = 5   # below this many results W is the floor


class ClassBParams(BrakingParams):
    """Flat braking parameters plus the Class B trigger and framing."""

    plugin: Literal["braking_b"] = "braking_b"
    trigger_k: int = 2          # detections needed inside the window
    trigger_window_s: float = 0.5   # window floor
    jpeg_quality: int = 90


class RateTrigger:
    """Pure trigger state: no I/O, no clock unless ``now`` is omitted."""

    def __init__(self, k: int, window_s: float):
        self.k, self.window_s = k, window_s
        self.hits = deque()                       # (capture time, frame id) of counted detections
        self.results = deque(maxlen=RATE_TRAIL + 1)   # server result times

    def window(self) -> float:
        if len(self.results) < RATE_MIN_RESULTS:
            return self.window_s
        iv = np.diff(np.array(self.results))
        return max(self.window_s, RATE_FACTOR * (self.k - 1) * float(np.percentile(iv, 90)))

    def update(self, t: float, hit: bool, frame_id: int, now: Optional[float] = None) -> bool:
        """Feed one processed frame (capture time ``t``); True when the trigger fires on it."""
        w = self.window()
        self.results.append(time.time() if now is None else now)
        if hit:
            self.hits.append((t, frame_id))
        while self.hits and t - self.hits[0][0] > w + 1e-9:
            self.hits.popleft()
        return len(self.hits) >= self.k

    def first_hit(self) -> int:
        return self.hits[0][1]


class ClassBServerApp(BrakingServerApp):
    """YOLO on each JPEG frame; replies to every frame, with ``brake`` set once the trigger fires."""

    params_model = ClassBParams

    def __init__(self, config, model_search_dirs, logger=None):
        super().__init__(config, model_search_dirs, logger)
        self._trigger = RateTrigger(self.params.trigger_k, self.params.trigger_window_s)
        self._braked = False

    def _frame_rgb(self, message):
        bgr = cv2.imdecode(np.frombuffer(message["rgb_frame"], np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(bgr[:, :, ::-1])

    def handle(self, payload: bytes, ctx=None) -> Optional[bytes]:
        message = wire_decode(payload)
        frame_id = message["frame_id"]
        t_start = time.time()
        _, found = self._detect(self._frame_rgb(message), frame_id)
        fired = self._trigger.update(message["timestamp"], found, frame_id)
        self._braked = fired
        if fired:
            self._log("[server] brake issued at frame {} (first detection {}, window {:.2f}s)".format(
                frame_id, self._trigger.first_hit(), self._trigger.window()))
        return wire_encode({"brake": fired, "frame_id": frame_id,
                            "server_processing_time": time.time() - t_start})

    def stop_after_reply(self) -> bool:
        return self._braked


class ClassBClientApp(BrakingClientApp):
    """Sends JPEG frames with one in flight: the next frame goes out once the previous is answered."""

    params_model = ClassBParams

    def __init__(self, config, run_id, rep, csv_path, logger=None):
        super().__init__(config, run_id, rep, csv_path, logger)
        self._in_flight = None
        self._obstacle_y = None
        self._loops = 0
        self._sent_at = None
        self._rtts = []

    def setup(self, ctx) -> None:
        super().setup(ctx)
        self._obstacle_y = self.source.obstacle_location().y   # static; read before the brake removes it

    def translate_action(self, frame, reply, ctx) -> None:
        self._loops += 1
        super().translate_action(frame, reply, ctx)

    def _on_reply(self, cmd: dict) -> None:
        self._rtts.append(time.time() - self._sent_at)
        self._in_flight = None
        super()._on_reply(cmd)

    def should_transmit(self, ctx) -> bool:
        return self._transmit and self._in_flight is None

    def _frame_payload(self, image):
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(image[:, :, ::-1]),
                               [cv2.IMWRITE_JPEG_QUALITY, self.params.jpeg_quality])
        if not ok:
            raise ValueError("jpeg encode failed")
        return buf.tobytes()

    def process_frame(self, frame, ctx) -> bytes:
        payload = super().process_frame(frame, ctx)
        self._in_flight = self._cur_fid
        self._sent_at = time.time()
        return payload

    def finish(self, ctx) -> None:
        super().finish(ctx)
        s = self.metrics.summary()
        self._log("[client] control loop {:.1f} Hz, frame round trip p50 {:.1f} ms (n={})".format(
            self._loops / (time.time() - self._start), 1000 * float(np.median(self._rtts)), len(self._rtts)))
        if s["brake_loc"] is not None:
            self._log("[client] brake received {:.1f} m from the obstacle centre".format(
                s["brake_loc"][1] - self._obstacle_y))
        if s["stop_loc"] is not None:
            self._log("[client] stopped {:.1f} m from the obstacle centre".format(
                s["stop_loc"][1] - self._obstacle_y))


@register_app
class ClassBApp(BrakingApp):
    """Class B braking app plugin."""

    name = "braking_b"
    params_model = ClassBParams

    @staticmethod
    def build_server(config, model_search_dirs, logger=None, node_name=None) -> ClassBServerApp:
        return ClassBServerApp(config, model_search_dirs, logger=logger)

    @staticmethod
    def build_client(config, run_id, rep, csv_path, logger=None, node_name=None) -> ClassBClientApp:
        return ClassBClientApp(config, run_id, rep, csv_path, logger=logger)
