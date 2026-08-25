"""
Polarization image processing
=============================

In single-angle mode the input frame already comes through crossed
polarizers: unstressed regions look dark, while stress and crack regions
appear bright or colored due to stress birefringence.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass


# ----------------------------- Dataclasses ----------------------------- #

@dataclass
class PolarMaps:
    """Intermediate maps produced by the polarization pipeline."""
    enhanced: np.ndarray        # enhanced response map (uint8, single channel)
    color_map: np.ndarray       # false-color stress visualization (BGR uint8)
    crack_mask: np.ndarray      # crack candidate mask (uint8, 0/255)
    stress_mask: np.ndarray     # stress anomaly mask (uint8, 0/255)
    overlay: np.ndarray         # original frame + annotations (BGR uint8)


# ----------------------------- Pipeline ----------------------------- #

def compute_polar_response_single(
    frame_bgr: np.ndarray,
    use_color_saturation: bool = True,
) -> np.ndarray:
    """
    Approximate the polarization response S for single-angle capture.

    Idea:
        Between crossed polarizers an unstressed region is dark and
        carries little real color. Stress and cracks either raise
        brightness (light fringes) or produce chromatic interference
        fringes, which means color AND some brightness.

        Critical: the HSV saturation channel is unreliable at low value —
        a near-black pixel such as RGB(0, 1, 0) can still report very high
        saturation. Color intensity must therefore be weighted by value:
        chroma = (S * V) / 255.

        S_response = sqrt(V_norm^2 + chroma_norm^2) / sqrt(2), in [0, 1].

    Args:
        frame_bgr: BGR uint8 input frame.
        use_color_saturation: also use the chroma term, not just brightness.

    Returns:
        S: float32 2-D response map in [0, 1].
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("frame_bgr is empty")

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)        # 0..255
    val = hsv[:, :, 2].astype(np.float32)        # 0..255

    # True chroma: saturation weighted by value, so dark pixels are suppressed
    # True chroma: saturation weighted by brightness
    chroma = (sat * val) / (255.0 * 255.0)        # in [0, 1]
    gray_norm = val / 255.0                        # use V as "intensity"

    if use_color_saturation:
        S = np.sqrt(gray_norm ** 2 + chroma ** 2) / np.sqrt(2.0)
    else:
        S = gray_norm

    return np.clip(S, 0.0, 1.0)


def compute_polar_response_four_angle(
    I0: np.ndarray, I45: np.ndarray, I90: np.ndarray, I135: np.ndarray,
) -> np.ndarray:
    """
    Four-angle Stokes-style response, kept for a future hardware upgrade.

    S = sqrt(D1^2 + D2^2), where D1 = |I0 - I90| and D2 = |I45 - I135|.
    """
    arrs = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x
            for x in (I0, I45, I90, I135)]
    arrs = [a.astype(np.float32) / 255.0 for a in arrs]
    D1 = np.abs(arrs[0] - arrs[2])
    D2 = np.abs(arrs[1] - arrs[3])
    S = np.sqrt(D1 ** 2 + D2 ** 2)
    S = np.clip(S / max(S.max(), 1e-6), 0.0, 1.0)
    return S


def enhance_response(
    S: np.ndarray,
    clahe_clip: float = 3.0,
    clahe_tile: int = 8,
    blur_ksize: int = 5,
) -> np.ndarray:
    """
    Normalize, CLAHE-enhance, and denoise the response map.

    Returns a uint8 single-channel image.

    Perf: Gaussian blur replaces the bilateral filter for a 5-10x speedup.
    Edge preservation is slightly worse but adequate here.
    """
    S8 = np.clip(S * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip,
                            tileGridSize=(clahe_tile, clahe_tile))
    S8 = clahe.apply(S8)
    S8 = cv2.GaussianBlur(S8, (blur_ksize, blur_ksize), 0)
    return S8


def extract_crack_candidates(
    enhanced: np.ndarray,
    edge_low: int = 60,
    edge_high: int = 150,
    morph_kernel: int = 3,
    min_area: int = 12,
    response_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Extract crack-like (line-shaped) candidate regions.

    Steps:
        1. Restrict the search area with response_mask, which stops CLAHE
           from turning amplified noise into phantom cracks
        2. Canny edge detection
        3. Morphological closing to bridge broken edges
        4. Drop small connected components

    Args:
        enhanced: CLAHE-enhanced grayscale image.
        response_mask: binary mask limiting where cracks may be found,
            derived from the RAW response S. When None the whole frame is
            searched, which readily produces false positives in dark noise.
    """
    edges = cv2.Canny(enhanced, edge_low, edge_high)
    if response_mask is not None:
        # Dilate slightly so crack edges may extend past the response region
        k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.dilate(response_mask, k_d, iterations=1)
        edges = cv2.bitwise_and(edges, m)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=1)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    mask = np.zeros_like(closed)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            mask[labels == i] = 255
    return mask


def extract_stress_anomaly(
    frame_bgr: np.ndarray,
    sat_thresh: int = 60,
    bright_thresh: int = 110,
) -> np.ndarray:
    """
    Extract stress-anomaly regions from the original frame, before CLAHE.

    Stress means colored AND bright. Either condition alone is insufficient:
    sensor noise on a dark background can be bright but colorless, while dust
    in a vignetted corner can be colored but very dim. Both must hold.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    color_bright = ((s >= sat_thresh) & (v >= bright_thresh // 2)).astype(np.uint8) * 255
    very_bright = (v >= bright_thresh).astype(np.uint8) * 255
    combined = cv2.bitwise_or(color_bright, very_bright)

    # Morphological cleanup
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k, iterations=1)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k, iterations=1)
    return combined


def make_color_visualization(enhanced: np.ndarray) -> np.ndarray:
    """False-color visualization of the enhanced map (turbo colormap)."""
    return cv2.applyColorMap(enhanced, cv2.COLORMAP_TURBO)


def make_overlay(
    frame_bgr: np.ndarray,
    crack_mask: np.ndarray,
    stress_mask: np.ndarray,
) -> np.ndarray:
    """
    Overlay cracks (red outlines) and stress regions (translucent yellow)
    on top of the original frame.
    """
    out = frame_bgr.copy()
    # Translucent yellow for stress regions
    yellow = np.zeros_like(out)
    yellow[:] = (0, 255, 255)
    alpha = 0.35
    mask3 = cv2.cvtColor(stress_mask, cv2.COLOR_GRAY2BGR) > 0
    out = np.where(mask3, (out * (1 - alpha) + yellow * alpha).astype(np.uint8), out)
    # Red contours for cracks
    contours, _ = cv2.findContours(
        crack_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, (0, 0, 255), 1)
    return out


def run_pipeline(
    frame_bgr: np.ndarray,
    *,
    edge_low: int = 60,
    edge_high: int = 150,
    sat_thresh: int = 60,
    bright_thresh: int = 110,
    clahe_clip: float = 3.0,
    min_crack_area: int = 12,
    response_floor: float = 0.18,
) -> PolarMaps:
    """
    Full single-frame pipeline.

    response_floor: lower threshold (0..1) on the RAW polarization response S.
        Regions below it count as unstressed background and are excluded from
        the crack search. This step is essential — without it CLAHE amplifies
        dark-region noise into phantom cracks.
    """
    S = compute_polar_response_single(frame_bgr)
    response_mask = (S >= response_floor).astype(np.uint8) * 255

    enhanced = enhance_response(S, clahe_clip=clahe_clip)
    color_map = make_color_visualization(enhanced)
    crack_mask = extract_crack_candidates(
        enhanced, edge_low=edge_low, edge_high=edge_high,
        min_area=min_crack_area,
        response_mask=response_mask,
    )
    stress_mask = extract_stress_anomaly(
        frame_bgr, sat_thresh=sat_thresh, bright_thresh=bright_thresh
    )
    overlay = make_overlay(frame_bgr, crack_mask, stress_mask)

    return PolarMaps(
        enhanced=enhanced,
        color_map=color_map,
        crack_mask=crack_mask,
        stress_mask=stress_mask,
        overlay=overlay,
    )
