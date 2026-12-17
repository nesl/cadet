"""Unit tests for the NAVSIM planning example: config, planning source, agent, wire."""

import json
import os

import pytest

import examples.navsim.app as app
from cadet.config.loader import load_run_configs
from cadet.config.schema import DatasetSource
from cadet.sources.dataset import DatasetSource as Source

CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "examples",
    "navsim",
    "constant_velocity.yaml",
)

SAMPLE = {
    "sample_id": 0,
    "token": "t0",
    "stage": "one",
    "ego_statuses": [{"velocity": [3.0, 4.0]}],
}


class _Cfg:
    def __init__(self, source):
        self.source = source


def test_config_loads_with_the_planning_source():
    config = load_run_configs(CONFIG, [])[0][0]
    assert config.source.task == "planning"
    app.NavsimParams.model_validate(config.app.params)


def test_planning_source_needs_a_path():
    source = Source(_Cfg(DatasetSource(kind="dataset", task="planning")))
    with pytest.raises(RuntimeError, match="source.path"):
        source.open()


def test_planning_source_carries_the_observation_without_an_image(tmp_path):
    (tmp_path / "planning_manifest.json").write_text(json.dumps({"samples": [SAMPLE]}))
    source = Source(_Cfg(DatasetSource(kind="dataset", task="planning", path=str(tmp_path))))
    source.open()
    frame = source.next_frame()
    assert frame.image is None
    assert frame.meta["token"] == "t0" and frame.meta["stage"] == "one"
    assert frame.meta["ego_statuses"] == SAMPLE["ego_statuses"]
    assert source.next_frame() is None


def test_constant_velocity_drives_straight_at_the_current_speed():
    poses = app.ConstantVelocityAgent().compute_trajectory(SAMPLE["ego_statuses"])
    assert len(poses) == app.NUM_POSES
    assert poses[0] == pytest.approx([2.5, 0.0, 0.0])
    assert poses[-1] == pytest.approx([20.0, 0.0, 0.0])


def test_server_answers_a_request_with_the_trajectory():
    params = {"plugin": "navsim", "agent": "constant_velocity"}
    config = type("C", (), {"app": type("A", (), {"params": params})()})()
    reply = app.unpack(
        app.ServerApp(config, []).handle(app.pack({**SAMPLE, "sample_id": 7}))
    )
    assert reply["sample_id"] == 7 and len(reply["poses"]) == app.NUM_POSES
