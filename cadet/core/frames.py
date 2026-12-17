"""Image payload encoding shared by the closed-loop example apps.

RGB goes as a JPEG and depth as a 16-bit lossless PNG, so a frame costs a fraction
of the raw arrays on the wire. Depth is metres over a 1000 m far plane, which
gives 1.5 cm resolution. Apps that do not use depth send the JPEG alone.
"""

import cv2
import numpy as np

FAR_PLANE_M = 1000.0


def encode_rgb(rgb, quality: int) -> bytes:
    """RGB uint8 image to JPEG bytes."""
    return cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def decode_rgb(data: bytes):
    """JPEG bytes to an RGB uint8 image."""
    return np.ascontiguousarray(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])


def encode_depth(depth_m) -> bytes:
    """Depth in metres (float32) to 16-bit PNG bytes."""
    d16 = np.clip(np.rint(depth_m / FAR_PLANE_M * 65535.0), 0, 65535).astype(np.uint16)
    return cv2.imencode(".png", d16, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()


def decode_depth(data: bytes):
    """16-bit PNG bytes to depth in metres (float32)."""
    d16 = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    return d16.astype(np.float32) / 65535.0 * FAR_PLANE_M
