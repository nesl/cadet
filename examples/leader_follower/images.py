"""Frame compression for the leader-follower wire: JPEG for the RGB, 16-bit PNG for the depth.

What this is for:
    The alternative to sending the raw arrays (which the wire codec then zlib-compresses, as
    the Ch3 pipeline did). A frame goes as a JPEG and a lossless 16-bit PNG of the
    normalised depth (1.5 cm steps over the 1000 m far plane), a few hundred kilobytes
    instead of three megabytes.

What it contains:
    - :func:`depth_normalised`: CARLA's BGRA depth image as depth over the far plane, in [0, 1].
    - :func:`encode` / :func:`decode`: the frame as two byte strings, and back.

How it fits into CADET:
    The client of :mod:`examples.leader_follower.app` encodes with
    ``app.params.frame_encoding: jpeg`` and the perception stage decodes whichever it gets.
"""
import cv2
import numpy as np


def depth_normalised(raw, height, width):
    """CARLA's depth image (BGRA bytes) as float32 depth over the far plane."""
    bgra = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4).astype(np.float32)
    return (np.dot(bgra[:, :, :3], [65536.0, 256.0, 1.0]) / 16777215.0).astype(np.float32)


def encode(rgb, depth, quality):
    """``(jpeg, png)`` of an RGB uint8 image and a normalised float depth image."""
    d16 = np.clip(np.rint(depth * 65535.0), 0, 65535).astype(np.uint16)
    return (cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes(),
            cv2.imencode(".png", d16, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes())


def decode(jpeg, png):
    """The RGB uint8 image and the normalised float32 depth image from :func:`encode`'s bytes."""
    rgb = np.ascontiguousarray(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])
    d16 = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    return rgb, d16.astype(np.float32) / 65535.0
