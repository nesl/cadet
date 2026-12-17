"""Class B braking app: trigger rule, one-frame-in-flight sender, JPEG framing, config."""
import time
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import numpy as np

from cadet.config import build_config, load_config_data, resolve_app_params
from examples.braking.classb.app import ClassBClientApp, ClassBParams, ClassBServerApp, RateTrigger

CONFIG = Path(__file__).resolve().parents[2] / "examples" / "braking" / "classb" / "classb_braking.yaml"


def test_trigger_fires_on_two_hits_inside_window():
    t = RateTrigger(k=2, window_s=0.5)
    assert not t.update(0.0, True, 0, now=0.0)
    assert t.update(0.4, True, 1, now=0.1)
    assert t.first_hit() == 0


def test_trigger_drops_hit_older_than_window():
    t = RateTrigger(k=2, window_s=0.5)
    t.update(0.0, True, 0, now=0.0)
    assert not t.update(0.6, True, 1, now=0.1)
    assert t.update(0.8, True, 2, now=0.2)


def test_window_grows_with_slow_results():
    t = RateTrigger(k=2, window_s=0.5)
    for i in range(6):
        t.update(i * 2.0, False, i, now=i * 2.0)   # a result every 2 s
    assert t.window() == 1.2 * 2.0
    assert not t.update(12.0, True, 6, now=12.0)
    assert t.update(14.0, True, 7, now=14.0)       # 2 s apart: fits the widened window


def test_sender_keeps_one_frame_in_flight():
    app = SimpleNamespace(_transmit=True, _in_flight=None)
    assert ClassBClientApp.should_transmit(app, None)
    app._in_flight = 3
    assert not ClassBClientApp.should_transmit(app, None)


def test_reply_frees_the_sender():
    app = object.__new__(ClassBClientApp)
    app._in_flight, app._replies, app._sent_at, app._rtts = 3, Queue(), time.time(), []
    app._on_reply({"brake": False, "frame_id": 3})
    assert app._in_flight is None and app._replies.empty() and len(app._rtts) == 1
    app._on_reply({"brake": True, "frame_id": 4})
    assert app._replies.get_nowait()["frame_id"] == 4


def test_jpeg_round_trip():
    rgb = np.full((60, 80, 3), (200, 40, 40), np.uint8)
    payload = ClassBClientApp._frame_payload(SimpleNamespace(params=ClassBParams()), rgb)
    out = ClassBServerApp._frame_rgb(None, {"rgb_frame": payload})
    assert out.shape == rgb.shape
    assert np.abs(out.astype(int) - rgb).max() < 8


def test_config_validates_with_class_b_params():
    cfg = build_config(load_config_data(str(CONFIG)))
    params = resolve_app_params(cfg)
    assert params.plugin == "braking_b" and params.trigger_k == 2 and params.jpeg_quality == 90


def test_trace_scale_halves_an_rtt_trace(tmp_path):
    import random

    from cadet.core.network import _Trace

    f = tmp_path / "rtt.txt"
    f.write_text("20\n40\n")
    t = _Trace(str(f), 0.5)
    assert [t.sample_s(random.Random(0)) for _ in range(2)] == [0.01, 0.02]
