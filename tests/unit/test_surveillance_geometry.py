"""The surveillance app's geometry: depth decode, projection, matching, speed."""
import numpy as np

from examples.surveillance.geometry import (
    Camera, SpeedWindow, box_corners_world, central_depth, decode_depth, iou, project_box,
)


def _encode(depth_m, h, w):
    v = np.round(np.asarray(depth_m, float) / 1000.0 * (256 ** 3 - 1)).astype(np.int64)
    out = np.zeros((h, w, 4), np.uint8)
    out[:, :, 2], out[:, :, 1], out[:, :, 0] = v % 256, (v // 256) % 256, (v // 65536) % 256
    return out.tobytes()


def test_depth_decode_round_trips_metres():
    depth = np.full((2, 3), 37.5)
    assert np.allclose(decode_depth(_encode(depth, 2, 3), 2, 3), depth, atol=1e-3)


def test_backproject_inverts_project():
    cam = Camera(14, 101.6, 5.0, 0.0, -3.0, 800, 600, 90)
    pt = np.array([[60.0, 104.0, 1.0]])
    u, v, z = cam.project(pt)
    assert np.allclose(cam.backproject(u[0], v[0], z[0]), pt[0], atol=1e-6)


def test_projected_box_matches_itself_and_not_a_distant_box():
    cam = Camera(14, 101.6, 5.0, 0.0, -3.0, 800, 600, 90)
    corners = box_corners_world((60.0, 105.4, 0.5), 180.0, (2.2, 1.0, 0.7), (0.0, 0.0, 0.7))
    box = project_box(cam, corners)
    assert box is not None and iou(box, box) == 1.0
    assert iou(box, (0.0, 0.0, 5.0, 5.0)) == 0.0


def test_central_depth_ignores_the_far_plane():
    depth = np.full((20, 20), 1000.0, np.float32)
    depth[8:12, 8:12] = 25.0
    assert central_depth(depth, (4, 4, 16, 16), 0.5) == 25.0
    assert np.isnan(central_depth(np.full((20, 20), 1000.0, np.float32), (4, 4, 16, 16)))


def test_speed_window_recovers_a_constant_speed_after_n_positions():
    win = SpeedWindow(5)
    est = [win.add(0.1 * i, (100.0 - 10.0 * 0.1 * i, 0.0, 0.0)) for i in range(7)]
    assert est[:4] == [None] * 4
    assert abs(est[-1] - 10.0) < 1e-6
