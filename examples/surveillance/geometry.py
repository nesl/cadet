"""Pinhole geometry and the speed estimator for the surveillance app.

What this is for:
    The numeric pieces of a roadside-camera detection: decoding a CARLA depth
    image, projecting a world box into the image, back-projecting a pixel with
    its depth, matching a detection to a projected box, and estimating speed from
    a window of positions.

What it contains:
    Pure functions and two small classes, with no CARLA and no torch, so they
    are unit tested. CARLA axes: x forward, y right, z up (left-handed); a
    camera's pitch is about its right axis, negative looking down.

How it fits into CADET:
    :mod:`examples.surveillance.app` uses :class:`Camera` and the helpers on
    both roles: the client scores a detection against the projected ground
    truth, the server turns a detection and its depth into a world position.
"""
import math

import numpy as np


def decode_depth(raw, height, width):
    """CARLA depth bytes (BGRA, uint8) to float32 metres.

    depth_m = (R + G*256 + B*65536) / (2^24 - 1) * 1000, from the colour
    channels; byte 0 is B, byte 1 is G, byte 2 is R.
    """
    a = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4).astype(np.float64)
    b, g, r = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return ((r + g * 256.0 + b * 65536.0) / (256.0 ** 3 - 1.0) * 1000.0).astype(np.float32)


class Camera:
    """A static pinhole camera: pose in the world, image size and field of view."""

    def __init__(self, x, y, z, yaw, pitch, width, height, fov):
        self.pos = np.array([x, y, z], float)
        self.w, self.h = int(width), int(height)
        self.f = self.w / (2.0 * math.tan(math.radians(fov) / 2.0))
        self.cx, self.cy = self.w / 2.0, self.h / 2.0
        cy_, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        self.fwd = np.array([cp * cy_, cp * sy, sp])
        self.right = np.array([-sy, cy_, 0.0])
        self.up = np.cross(self.fwd, self.right)

    def project(self, pts):
        """World points (N, 3) to pixel ``(u, v)`` and depth along the optical axis."""
        d = np.asarray(pts, float) - self.pos
        zc = d @ self.fwd
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.cx + self.f * (d @ self.right) / zc
            v = self.cy - self.f * (d @ self.up) / zc
        return u, v, zc

    def backproject(self, u, v, depth):
        """A pixel and its depth along the optical axis to a world point."""
        return (self.pos + depth * self.fwd + depth * (u - self.cx) / self.f * self.right
                - depth * (v - self.cy) / self.f * self.up)


def box_corners_world(location, yaw_deg, extent, offset):
    """The 8 world corners of an actor's oriented box.

    ``location`` is the actor origin, ``offset`` the box centre in the actor
    frame and ``extent`` its half sizes.
    """
    sy, cy = math.sin(math.radians(yaw_deg)), math.cos(math.radians(yaw_deg))
    out = []
    for sx in (-1, 1):
        for sy_ in (-1, 1):
            for sz in (-1, 1):
                lx, ly, lz = (offset[0] + sx * extent[0], offset[1] + sy_ * extent[1],
                              offset[2] + sz * extent[2])
                out.append((location[0] + cy * lx - sy * ly, location[1] + sy * lx + cy * ly,
                            location[2] + lz))
    return np.array(out)


def project_box(cam, corners):
    """Clipped ``(x1, y1, x2, y2)`` of a projected box, or None if behind or outside the image."""
    u, v, z = cam.project(corners)
    if np.any(z <= 0.1):
        return None
    x1, x2 = max(0.0, u.min()), min(cam.w - 1.0, u.max())
    y1, y2 = max(0.0, v.min()), min(cam.h - 1.0, v.max())
    if x2 <= x1 or y2 <= y1:
        return None
    return float(x1), float(y1), float(x2), float(y2)


def iou(a, b):
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def central_depth(depth, box, frac=0.2):
    """Median depth in the central ``frac`` (of width and height) of a box; NaN if unusable.

    Pixels at or beyond the far plane (sky, 999 m and more) are ignored.
    """
    h, w = depth.shape
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    hw, hh = (box[2] - box[0]) * frac / 2.0, (box[3] - box[1]) * frac / 2.0
    x1, x2 = int(max(0, math.floor(cx - hw))), int(min(w, math.ceil(cx + hw) + 1))
    y1, y2 = int(max(0, math.floor(cy - hh))), int(min(h, math.ceil(cy + hh) + 1))
    roi = depth[y1:y2, x1:x2].ravel()
    roi = roi[np.isfinite(roi) & (roi < 999.0) & (roi > 0.0)]
    return float(np.median(roi)) if roi.size else float("nan")


class SpeedWindow:
    """Speed from a sliding window of timestamped positions.

    Each coordinate gets a least-squares line over the window; the speed is the
    norm of the three slopes. The first estimate needs ``n`` positions.
    """

    def __init__(self, n=10):
        self.n = n
        self.t, self.p = [], []

    def add(self, t, pos):
        """Add a position at time ``t`` and return the estimate, or None."""
        self.t.append(float(t))
        self.p.append(np.asarray(pos, float))
        if len(self.t) > self.n:
            self.t.pop(0)
            self.p.pop(0)
        if len(self.t) < self.n or max(self.t) - min(self.t) <= 0:
            return None
        t = np.array(self.t)
        pts = np.array(self.p)
        tc = t - t.mean()
        slopes = (tc[:, None] * (pts - pts.mean(axis=0))).sum(axis=0) / (tc ** 2).sum()
        return float(np.linalg.norm(slopes))
