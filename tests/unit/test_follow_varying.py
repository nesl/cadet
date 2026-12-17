"""The varying-leader config: profile shape, headway, and the sweep's links match the overlays."""
import os

import pytest

from cadet.config import load_config_data
from examples.leader_follower.leader import build_profile

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CONFIG = load_config_data(os.path.join(ROOT, "examples", "leader_follower", "varying.yaml"))
PARAMS = CONFIG["app"]["params"]


def test_profile_runs_80_s_with_three_hard_brakes_and_never_stops():
    s_tab, v_tab, phases = build_profile(PARAMS["leader_profile"])
    brakes = [n for n, _ in phases if n.startswith("brake")]
    run_s = (len(s_tab) - 1) * 0.001 - 20.0  # the tail holds the last speed for 20 s
    assert len(brakes) == 3 and 78.0 <= run_s <= 84.0
    assert min(v_tab[6000 : int(run_s / 0.001)]) >= 2.0


def test_curve_is_taken_slowly_at_the_route_curve():
    s_tab, v_tab, phases = build_profile(PARAMS["leader_profile"])
    t0 = dict(phases)["curve"]
    k0, k1 = int(t0 / 0.001), int(dict(phases)["accel4"] / 0.001)
    assert s_tab[k0] <= 268.0 and s_tab[k1] >= 320.0  # the 90 degree curve and the 36 m after it
    assert v_tab[k0] == pytest.approx(5.0) and v_tab[k1 - 1] == pytest.approx(5.0)


def test_headway_target_is_5_m_and_1_s():
    assert PARAMS["ch3"]["gap_d0"] == 5.0 and PARAMS["ch3"]["gap_h"] == 1.0


def test_sweep_links_are_the_placement_overlays():
    nets = CONFIG["sweep"]["axes"]["links.1.network"]
    for net, name in zip(nets, ["edge", "cloud_wifi", "cloud_5g", "cloud_public_cloud"]):
        (link,) = load_config_data(os.path.join(ROOT, "configs", "placement", name + ".yaml"))["links"]
        want = dict(link["network"], distribution=dict(link["network"]["distribution"], random_start=True))
        assert net == want
