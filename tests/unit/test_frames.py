"""RGB JPEG and 16-bit PNG depth: round trip, and the payload is far below the raw arrays."""

import numpy as np
import pytest

from cadet.core import frames


def _image():
    y, x = np.mgrid[0:120, 0:160]
    return np.stack([x * 1.5, y * 2.0, (x + y)], axis=-1).astype(np.uint8)


def test_rgb_round_trip_keeps_channel_order():
    rgb = _image()
    out = frames.decode_rgb(frames.encode_rgb(rgb, 95))
    assert out.shape == rgb.shape
    assert np.abs(out.astype(int) - rgb.astype(int)).mean() < 3


def test_lower_quality_is_smaller():
    rgb = _image()
    assert len(frames.encode_rgb(rgb, 75)) < len(frames.encode_rgb(rgb, 95))


def test_depth_round_trip_within_resolution():
    depth = np.linspace(0.5, 200.0, 120 * 160, dtype=np.float32).reshape(120, 160)
    out = frames.decode_depth(frames.encode_depth(depth))
    assert out.dtype == np.float32
    assert np.abs(out - depth).max() <= frames.FAR_PLANE_M / 65535.0


def test_payload_is_smaller_than_raw():
    rgb = _image()
    depth = np.full(rgb.shape[:2], 30.0, np.float32)
    assert len(frames.encode_rgb(rgb, 90)) + len(frames.encode_depth(depth)) < rgb.nbytes + depth.nbytes // 10
