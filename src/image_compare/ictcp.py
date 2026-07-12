from pathlib import Path

import cv2
import numpy as np

# BT.2124-0 (2019)  matrices
_M1 = np.array([
    [0.3592832590121217,  0.6976037129475894, -0.03589830367311195],
    [-0.1920788644038378,  1.1004698553757585,  0.075374807278824],
    [0.00687477752465674, 0.0744645526326808,  0.8430976934556102],
])

_M2 = np.array([
    [2048,  2048,     0],
    [6610, -13613,  7003],
    [17933, -17390,  -543],
], dtype=np.float64) / 4096

COLOR_SPACE_NAMES = {
    "ictcp": ("I", "Ct", "Cp", "ICtCp"),
    "lab": ("L*", "a*", "b*", "LAB"),
}


def srgb_to_linear(rgb):
    mask = rgb <= 0.04045
    return np.where(mask, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def rgb_to_ictcp(rgb):
    orig = rgb.shape
    p = rgb.reshape(-1, 3).astype(np.float64)
    linear = srgb_to_linear(p)
    lms = linear @ _M1.T
    safe = np.maximum(np.abs(lms), 1e-10)
    lmsp = np.sign(lms) * (safe ** 0.43)
    ictcp = lmsp @ _M2.T
    return ictcp.reshape(orig)


def rgb_to_lab(rgb):
    orig = rgb.shape
    p = rgb.reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(p[np.newaxis, ...], cv2.COLOR_RGB2LAB)[0]
    lab = lab.astype(np.float64)
    lab[:, 0] /= 100.0
    lab[:, 1] /= 127.0
    lab[:, 2] /= 127.0
    return lab.reshape(orig)


def detect_color_space(img_bgr, filename=""):
    ext = Path(filename).suffix.lower() if filename else ""
    if ext in {".exr", ".hdr", ".pfm"}:
        return "ictcp"
    dtype = img_bgr.dtype
    if dtype in (np.float32, np.float64):
        return "ictcp"
    if dtype == np.uint16:
        return "ictcp"
    return "lab"
