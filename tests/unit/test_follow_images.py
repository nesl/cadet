"""The leader-follower frame compression round trip."""
import numpy as np

from examples.leader_follower import images


def test_depth_and_rgb_survive_the_round_trip():
    rng = np.random.RandomState(0)
    rgb = rng.randint(0, 255, (16, 24, 3), dtype=np.uint8)
    bgra = np.zeros((16, 24, 4), dtype=np.uint8)
    bgra[:, :, 0] = 3   # the blue byte is the most significant
    bgra[:, :, 1] = rng.randint(0, 255, (16, 24))
    depth = images.depth_normalised(bgra.tobytes(), 16, 24)
    assert depth.shape == (16, 24) and 0.0 <= depth.min() and depth.max() <= 1.0
    jpeg, png = images.encode(rgb, depth, 90)
    back_rgb, back_depth = images.decode(jpeg, png)
    assert back_rgb.shape == rgb.shape
    assert np.abs(back_depth - depth).max() * 1000.0 < 0.02   # metres: within the 16-bit step
