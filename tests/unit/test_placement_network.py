"""The placement overlays give one network rule: device none, edge LAN, cloud trace."""

import os

import pytest

from cadet.config import load_config_data

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
OVERLAYS = os.path.join(ROOT, "configs", "placement")
APPS = {"examples/surveillance/surveillance.yaml": "device", "examples/braking/classb/classb_braking.yaml": "cloud_wifi"}


def _network(path):
    (link,) = load_config_data(path)["links"]
    return link["network"]


def test_device_has_no_injected_delay():
    assert _network(os.path.join(OVERLAYS, "device.yaml"))["mode"] == "none"


def test_edge_replays_the_measured_lan_trace():
    net = _network(os.path.join(OVERLAYS, "edge.yaml"))
    assert net["distribution"] == {"kind": "trace", "path": "configs/network/traces/edge_lan.txt", "scale": 0.5}
    # the trace itself is site-measured and not shipped (see the note in configs/placement/edge.yaml)


@pytest.mark.parametrize("trace", ["wifi", "5g", "public_cloud"])
def test_cloud_replays_trace_half_each_way(trace):
    dist = _network(os.path.join(OVERLAYS, "cloud_%s.yaml" % trace))["distribution"]
    assert dist == {"kind": "trace", "path": "configs/network/traces/%s.txt" % trace, "scale": 0.5}
    assert os.path.exists(os.path.join(ROOT, dist["path"]))


@pytest.mark.parametrize("trace,mbps", [("wifi", 11.478), ("5g", 0.526), ("public_cloud", 0.526)])
def test_cloud_adds_serialization_beyond_the_probe_size(trace, mbps):
    from types import SimpleNamespace

    from cadet.core.network import build_network_model

    cfg = _network(os.path.join(OVERLAYS, "cloud_%s.yaml" % trace))
    model = build_network_model(SimpleNamespace(**{**cfg, "distribution": SimpleNamespace(kind="constant", value_ms=0.0)}))
    assert model.serialization_s(20480) == 0.0 and model.serialization_s(100) == 0.0
    assert model.serialization_s(20480 + 100000) == pytest.approx(100000 * 8 / (mbps * 1e6))


@pytest.mark.parametrize("app", APPS)
def test_app_configs_take_their_network_from_an_overlay(app):
    data = load_config_data(os.path.join(ROOT, app))
    assert data["links"] == load_config_data(os.path.join(OVERLAYS, APPS[app] + ".yaml"))["links"]
