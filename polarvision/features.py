"""
Feature extraction and risk scoring
===================================

Feature vector:
    x = [L, W, A_c, theta, C, N_b, N_t, P_mean, P_max, A_s, G_t, H]

Risk score:
    R = w1 * L/Lmax + w2 * As/Amax + w3 * Gt/Gmax + w4 * Pmax/Pref

Performance: uses OpenCV ximgproc.thinning rather than
skimage.skeletonize for a 3-5x speedup, with a morphology-based
fallback when OpenCV contrib is unavailable.
"""

from __future__ import annotations

import numpy as np
import cv2
from dataclasses import dataclass, asdict
from typing import Dict


def _fast_skeleton(binary: np.ndarray) -> np.ndarray:
    """
    Fast binary skeletonization.

    Prefers cv2.ximgproc.thinning (Zhang-Suen in C++, very fast) and falls
    back to an iterative morphological approximation when unavailable.
    """
    bin_uint8 = (binary > 0).astype(np.uint8) * 255
    # Try the thinning shipped with opencv-contrib-python
    try:
        return cv2.ximgproc.thinning(
            bin_uint8, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN
        )
    except (AttributeError, cv2.error):
        pass
    # Fallback: iterative morphological skeleton approximation
    skel = np.zeros(bin_uint8.shape, dtype=np.uint8)
    img = bin_uint8.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    # Cap iterations so pathological inputs cannot spin forever
    for _ in range(30):
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
    return skel


@dataclass
class CrackFeatures:
    """Crack feature vector x."""
    L: float          # total crack length [px]
    W: float          # mean width [px]
    A_c: float        # crack area [px^2]
    theta: float      # principal direction [rad]
    C: float          # mean curvature proxy
    N_b: int          # branch count
    N_t: int          # endpoint count
    P_mean: float     # mean polar response [0..1]
    P_max: float      # max polar response [0..1]
    A_s: float        # stress anomaly area [px^2]
    G_t: float        # crack tip gradient
    H: float          # texture entropy

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)

    def as_vector(self) -> np.ndarray:
        return np.array(list(self.as_dict().values()), dtype=np.float32)


# ----------------------------- Geometry helpers ----------------------------- #

def _skeleton_endpoints_branches(skel: np.ndarray) -> tuple[int, int]:
    """Count endpoints and branch points on a skeleton."""
    sk = (skel > 0).astype(np.uint8)
    # 3x3 neighbor count
    k = np.ones((3, 3), dtype=np.uint8)
    neighbor_sum = cv2.filter2D(sk, ddepth=-1, kernel=k) * sk
    endpoints = int(np.sum(neighbor_sum == 2))   # self + 1 neighbor
    branches = int(np.sum(neighbor_sum >= 4))    # self + 3 or more neighbors
    return endpoints, branches


def _principal_orientation(crack_mask: np.ndarray) -> float:
    """Principal crack direction via image moments."""
    ys, xs = np.nonzero(crack_mask)
    if xs.size < 5:
        return 0.0
    pts = np.column_stack([xs, ys]).astype(np.float32) - np.mean(
        np.column_stack([xs, ys]), axis=0
    )
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v = eigvecs[:, np.argmax(eigvals)]
    return float(np.arctan2(v[1], v[0]))


def _texture_entropy(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Grayscale entropy over the whole image or a masked region."""
    if mask is not None and mask.any():
        vals = gray[mask > 0]
    else:
        vals = gray.ravel()
    if vals.size == 0:
        return 0.0
    hist, _ = np.histogram(vals, bins=64, range=(0, 256))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _tip_gradient(gray: np.ndarray, skel: np.ndarray) -> float:
    """Mean gradient magnitude at skeleton endpoints (crack tips)."""
    sk = (skel > 0).astype(np.uint8)
    k = np.ones((3, 3), dtype=np.uint8)
    nbr = cv2.filter2D(sk, ddepth=-1, kernel=k) * sk
    endpoints = (nbr == 2)
    if not endpoints.any():
        return 0.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(mag[endpoints].mean())


# ----------------------------- Main API ----------------------------- #

def extract_features(
    frame_bgr: np.ndarray,
    enhanced: np.ndarray,
    crack_mask: np.ndarray,
    stress_mask: np.ndarray,
    polar_response: np.ndarray,
) -> CrackFeatures:
    """
    Extract the full feature vector from one frame's pipeline outputs.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    crack_bin = (crack_mask > 0).astype(np.uint8)
    stress_bin = (stress_mask > 0).astype(np.uint8)

    # Geometry
    A_c = float(crack_bin.sum())                # area in pixels
    skel = _fast_skeleton(crack_bin)
    L = float((skel > 0).sum())                  # skeleton length approximates total length
    W = (A_c / L) if L > 0 else 0.0              # mean width
    theta = _principal_orientation(crack_bin)

    # Curvature proxy: skeleton length over endpoint distance; higher = more curved
    # Curvature proxy: skeleton length / endpoint distance
    C = 0.0
    if L > 0:
        ys, xs = np.nonzero(skel)
        if xs.size >= 2:
            d = np.hypot(xs.max() - xs.min(), ys.max() - ys.min())
            C = float(L / max(d, 1.0))

    N_t, N_b = _skeleton_endpoints_branches(skel)

    # Polar response statistics
    if crack_bin.any():
        P_mean = float(polar_response[crack_bin > 0].mean())
        P_max = float(polar_response[crack_bin > 0].max())
    else:
        P_mean = float(polar_response.mean())
        P_max = float(polar_response.max())

    A_s = float(stress_bin.sum())
    G_t = _tip_gradient(gray, skel)
    H = _texture_entropy(gray, crack_bin if crack_bin.any() else None)

    return CrackFeatures(
        L=L, W=W, A_c=A_c, theta=theta, C=C,
        N_b=N_b, N_t=N_t,
        P_mean=P_mean, P_max=P_max,
        A_s=A_s, G_t=G_t, H=H,
    )


# ----------------------------- Risk scoring ----------------------------- #

@dataclass
class RiskWeights:
    """Weights and normalization constants for the risk score R.

    The normalization constants are empirical starting points. Recalibrate
    L_max / A_max / G_max / P_ref against known high-risk reference samples
    once real measurement data is available.
    """
    w1: float = 0.30
    w2: float = 0.30
    w3: float = 0.20
    w4: float = 0.20
    L_max: float = 6000.0       # upper bound on total skeleton length [px]
    A_max: float = 200000.0     # upper bound on stress area [px], ~65% of 640x480
    G_max: float = 120.0        # upper bound on tip gradient
    P_ref: float = 1.0          # polar response reference


def compute_risk(feat: CrackFeatures, w: RiskWeights | None = None) -> float:
    """
    Risk score:
        R = w1 * L/Lmax + w2 * As/Amax + w3 * Gt/Gmax + w4 * Pmax/Pref
    Clipped to [0, 1].
    """
    w = w or RiskWeights()
    R = (
        w.w1 * (feat.L / w.L_max)
        + w.w2 * (feat.A_s / w.A_max)
        + w.w3 * (feat.G_t / w.G_max)
        + w.w4 * (feat.P_max / w.P_ref)
    )
    return float(np.clip(R, 0.0, 1.0))


def risk_to_grade(R: float) -> str:
    """Map a risk score R to a grade label."""
    if R < 0.15:
        return "INTACT"
    elif R < 0.35:
        return "MINOR"
    elif R < 0.65:
        return "MEDIUM"
    else:
        return "HIGH"


GRADE_DESC = {
    "INTACT": "no significant defects",
    "MINOR": "minor cracking, monitor",
    "MEDIUM": "moderate risk, re-inspect",
    "HIGH": "high risk, replacement advised",
}

GRADE_COLOR = {
    "INTACT": (0, 200, 0),       # green
    "MINOR": (0, 220, 220),      # yellow
    "MEDIUM": (0, 140, 255),     # orange
    "HIGH": (0, 0, 255),         # red
}
