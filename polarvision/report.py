"""
Detection report generation
===========================
"""
from __future__ import annotations

import os
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .features import CrackFeatures, GRADE_DESC, GRADE_COLOR
from .processing import PolarMaps


def _put_label_box(img: np.ndarray, text: str,
                   org: tuple[int, int],
                   color: tuple[int, int, int],
                   scale: float = 0.6, thickness: int = 1) -> None:
    """Draw a small outlined text label."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def build_report_image(
    frame_bgr: np.ndarray,
    maps: PolarMaps,
    feat: CrackFeatures,
    label: str,
    risk_R: float,
) -> np.ndarray:
    """
    Compose the original, enhanced, false-color and annotated views plus
    a feature sidebar into a single report image.
    Compose a single report image with 2x2 panels + sidebar.
    """
    h, w = frame_bgr.shape[:2]
    # Scale every panel to a common width, preserving aspect ratio
    pw, ph = 480, int(480 * h / w)

    def fit(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.resize(img, (pw, ph))

    p1 = fit(frame_bgr)
    p2 = fit(maps.color_map)
    p3 = fit(maps.enhanced)
    p4 = fit(maps.overlay)

    _put_label_box(p1, "Original / yuan tu", (8, 22), (255, 255, 255))
    _put_label_box(p2, "Polar Enhanced (color)", (8, 22), (255, 255, 255))
    _put_label_box(p3, "Polar Enhanced (gray)", (8, 22), (255, 255, 255))
    _put_label_box(p4, "Detection Overlay", (8, 22), (255, 255, 255))

    top = np.hstack([p1, p2])
    bot = np.hstack([p3, p4])
    panels = np.vstack([top, bot])

    # Right-hand text sidebar
    sidebar_w = 360
    sidebar = np.full((panels.shape[0], sidebar_w, 3), 30, dtype=np.uint8)

    color = GRADE_COLOR.get(label, (200, 200, 200))
    _put_label_box(sidebar, "PolarVision Report", (12, 32), (255, 255, 255),
                   scale=0.7, thickness=2)
    _put_label_box(sidebar, time.strftime("%Y-%m-%d %H:%M:%S"),
                   (12, 60), (180, 180, 180), scale=0.5)
    _put_label_box(sidebar, f"Risk Grade: {label}", (12, 110), color,
                   scale=0.8, thickness=2)
    _put_label_box(sidebar, f"Risk Score R = {risk_R:.3f}", (12, 140),
                   (255, 255, 255), scale=0.55)

    # Feature breakdown
    lines = [
        f"L (length px)    : {feat.L:.0f}",
        f"W (width)        : {feat.W:.2f}",
        f"A_c (crack area) : {feat.A_c:.0f}",
        f"theta (rad)      : {feat.theta:+.3f}",
        f"C (curvature)    : {feat.C:.2f}",
        f"N_b (branches)   : {feat.N_b}",
        f"N_t (endpoints)  : {feat.N_t}",
        f"P_mean           : {feat.P_mean:.3f}",
        f"P_max            : {feat.P_max:.3f}",
        f"A_s (stress)     : {feat.A_s:.0f}",
        f"G_t (tip grad)   : {feat.G_t:.2f}",
        f"H (entropy)      : {feat.H:.2f}",
    ]
    y0 = 190
    for i, t in enumerate(lines):
        _put_label_box(sidebar, t, (12, y0 + 22 * i),
                       (220, 220, 220), scale=0.5)

    full = np.hstack([panels, sidebar])
    return full


def save_report(
    out_dir: str | os.PathLike,
    name: str,
    frame_bgr: np.ndarray,
    maps: PolarMaps,
    feat: CrackFeatures,
    label: str,
    risk_R: float,
) -> dict:
    """
    Write the PNG report and the JSON feature file.
    Returns dict with file paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{name}.png"
    json_path = out_dir / f"{name}.json"

    report = build_report_image(frame_bgr, maps, feat, label, risk_R)
    cv2.imwrite(str(png_path), report)

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "label_desc": GRADE_DESC.get(label, label),
        "risk_R": risk_R,
        "features": feat.as_dict(),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return {"png": str(png_path), "json": str(json_path)}
