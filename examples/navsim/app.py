"""NAVSIM planning app: a planner served over a NAVSIM split, one call per observation.

What this is for:
    One client replays the planner observations of a NAVSIM split (the
    :mod:`cadet.sources.dataset` source, ``task: planning``) to one server that
    runs a planning agent and returns a trajectory. The client records the
    trajectories and the latency of every call. The NAVSIM score is not computed
    here: ``score_trajectories.py`` hands the recorded trajectories to the
    devkit's own scorer, so the score is the benchmark's.

What it contains:
    - :class:`NavsimParams`: the agent to serve.
    - :class:`ConstantVelocityAgent`: the devkit's constant velocity baseline.
    - :class:`ClientApp`, :class:`ServerApp` and :class:`NavsimApp`: the plugin
      (``--app-module examples.navsim.app``).

How it fits into CADET:
    The same two roles as ``examples/dataset_vlm``; only the payload differs. The
    server needs no devkit for this agent. An agent that does need it belongs in
    the devkit's own environment behind the same wire format.

How to configure it:
    ``app.params.agent`` names the agent. ``source`` is ``kind: dataset, task:
    planning`` with ``path`` set to the folder written by
    ``export_observations.py``.
"""

import csv
import json
import os
import time
from queue import Empty, Queue
from threading import Thread
from typing import Dict, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict
from typing_extensions import Literal

from cadet.core.apps import AppPlugin, register_app
from cadet.metrics.link_report import MessageStats
from examples.dataset_vlm.app import DRAIN_TIMEOUT_S, _rounded, node_id, pack, unpack

# The devkit's trajectory: 8 poses, 0.5 s apart, as (x, y, heading) in the ego frame.
NUM_POSES = 8
INTERVAL_S = 0.5

CLIENT_COLUMNS = [
    "sample_id",
    "token",
    "stage",
    "send_time",
    "reply_time",
    "e2e_latency_ms",
    "server_infer_ms",
    "poses",
]


class NavsimParams(BaseModel):
    """Parameters of the NAVSIM app."""

    model_config = ConfigDict(extra="forbid")
    plugin: Literal["navsim"] = "navsim"
    agent: Literal["constant_velocity"] = "constant_velocity"


class ConstantVelocityAgent:
    """Drive straight at the current speed (the devkit's baseline, same float32 arithmetic)."""

    def compute_trajectory(self, ego_statuses):
        velocity = np.array(ego_statuses[-1]["velocity"], dtype=np.float32)
        speed = (velocity ** 2).sum(-1) ** 0.5
        poses = np.array(
            [[(i + 1) * INTERVAL_S * speed, 0.0, 0.0] for i in range(NUM_POSES)], dtype=np.float32
        )
        return poses.tolist()


class ClientApp:
    """The replay node: send each observation, record the trajectory and the latency."""

    def __init__(self, config, run_id, rep, csv_path, logger=None, node_name=None):
        self.cfg = config
        self._log = logger or (lambda m: None)
        self.node = node_id(node_name)
        self.csv_path = os.path.join(os.path.dirname(csv_path), "samples_{}.csv".format(self.node))
        self.transport = None
        self._rows: Dict[int, Dict] = {}
        self._sent = 0
        self._answered = 0
        self._current = None
        self._source_done = False
        self._server_closed = False
        self._drain_started = None
        self._replies = Queue()

    def setup(self, ctx) -> None:
        self.transport = ctx.transport
        Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        while True:
            try:
                raw = self.transport.recv()
            except Exception:
                raw = None
            if raw is None:
                self._server_closed = True
                return
            self._replies.put((unpack(raw), time.time()))

    def poll_reply(self, ctx):
        try:
            return self._replies.get_nowait()
        except Empty:
            return None

    def translate_action(self, frame, reply, ctx) -> None:
        if frame is None:
            self._source_done = True
        if reply is None:
            return
        reply, arrived_at = reply
        row = self._rows.get(reply.get("sample_id"))
        if row is None:
            return
        self._answered += 1
        row["reply_time"] = round(arrived_at, 6)
        row["e2e_latency_ms"] = _rounded((arrived_at - row["send_time"]) * 1000.0)
        row["server_infer_ms"] = _rounded(reply.get("infer_ms"))
        row["poses"] = json.dumps(reply.get("poses"))

    def should_transmit(self, ctx) -> bool:
        return not self._source_done

    def process_frame(self, frame, ctx) -> bytes:
        sample_id = frame.meta["sample_id"]
        self._rows[sample_id] = {
            "sample_id": sample_id,
            "token": frame.meta["token"],
            "stage": frame.meta["stage"],
            "send_time": None,
        }
        self._current = sample_id
        return pack({"sample_id": sample_id, "ego_statuses": frame.meta["ego_statuses"]})

    def on_frame_sent(self, frame, ctx) -> None:
        self._rows[self._current]["send_time"] = time.time()
        self._sent += 1

    def collect_metrics(self, frame, ctx) -> None:
        """Nothing extra per tick: the per-sample rows carry the measurements."""

    def is_done(self, ctx) -> bool:
        if self._server_closed:
            return True
        if not self._source_done or not self._sent:
            return False
        if self._answered >= self._sent:
            return True
        if self._drain_started is None:
            self._drain_started = time.time()
            return False
        return (time.time() - self._drain_started) >= DRAIN_TIMEOUT_S

    def message_stats(self):
        latencies = [r["e2e_latency_ms"] for r in self._rows.values() if r.get("e2e_latency_ms")]
        return MessageStats(sent=self._sent, received=self._answered, latencies_ms=latencies)

    def finish(self, ctx) -> None:
        rows = [self._rows[sid] for sid in sorted(self._rows) if self._rows[sid]["send_time"]]
        with open(self.csv_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CLIENT_COLUMNS, restval="")
            writer.writeheader()
            writer.writerows(rows)
        self._log(
            "[navsim] node {} sent={} answered={} csv={}".format(
                self.node, self._sent, self._answered, self.csv_path
            )
        )


class ServerApp:
    """The planner node: run the agent on each observation."""

    def __init__(self, config, model_search_dirs, logger=None):
        self.params = NavsimParams.model_validate(config.app.params)
        self._log = logger or (lambda m: None)
        self._agent = ConstantVelocityAgent()

    def setup(self, ctx=None) -> None:
        """Nothing to load for the constant velocity agent."""

    def warmup(self) -> None:
        """Nothing to warm up."""

    def handle(self, payload: bytes, ctx=None) -> Optional[bytes]:
        message = unpack(payload)
        started = time.monotonic()
        poses = self._agent.compute_trajectory(message["ego_statuses"])
        return pack(
            {
                "sample_id": message["sample_id"],
                "poses": poses,
                "infer_ms": (time.monotonic() - started) * 1000.0,
            }
        )

    def stop_after_reply(self) -> bool:
        return False

    def teardown(self, ctx=None) -> None:
        """Nothing to release."""


@register_app
class NavsimApp(AppPlugin):
    """Serve a planning agent over a NAVSIM split."""

    name = "navsim"
    params_model = NavsimParams

    @staticmethod
    def client_success(client_app):
        stats = client_app.message_stats()
        if stats is None or stats.sent < 1:
            return False, "client sent no observations"
        if stats.received < stats.sent:
            return False, "client sent {} observations and got {} trajectories".format(
                stats.sent, stats.received
            )
        return True, "sent={} answered={}".format(stats.sent, stats.received)

    @staticmethod
    def build_server(config, model_search_dirs, logger=None) -> ServerApp:
        return ServerApp(config, model_search_dirs, logger=logger)

    @staticmethod
    def build_client(config, run_id, rep, csv_path, logger=None, node_name=None) -> ClientApp:
        return ClientApp(config, run_id, rep, csv_path, logger=logger, node_name=node_name)
