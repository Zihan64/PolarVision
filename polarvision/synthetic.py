"""
Synthetic test images
=====================

Simulates glass viewed through crossed polarizers:
- near-black background
- radial colored fringes in the centre from stress birefringence
- thin line-shaped cracks overlaid on top

Used as input for headless pipeline validation.
"""

from __future__ import annotations
import os
import numpy as np
import cv2


def make_intact_sample(h: int = 480, w: int = 640) -> np.ndarray:
    """Intact specimen: almost fully black under crossed polarizers."""
    img = np.full((h, w, 3), 8, dtype=np.uint8)
    noise = np.random.normal(0, 3, (h, w, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


def make_stressed_sample(
    h: int = 480, w: int = 640,
    n_rays: int = 12,
    crack: bool = True,
    severity: float = 0.7,
) -> np.ndarray:
    """
    Stressed specimen, optionally with cracks.
    """
    img = np.full((h, w, 3), 6, dtype=np.uint8)
    cy, cx = h // 2, w // 2

    # Radial colored stress fringes
    yy, xx = np.mgrid[0:h, 0:w]
    angle = np.arctan2(yy - cy, xx - cx)
    radius = np.hypot(yy - cy, xx - cx)
    max_r = min(h, w) * 0.42

    # Hue follows the angle; intensity falls off with radius
    band = (np.sin(n_rays * angle) + 1.0) * 0.5  # [0,1]
    inner = np.clip(1.0 - radius / max_r, 0.0, 1.0)
    intensity = (band * inner * severity)

    # HSV: hue from angle, saturation and value from intensity
    hue = ((angle + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
    sat = np.clip(intensity * 255, 0, 255).astype(np.uint8)
    val = np.clip(intensity * 220 + 10, 0, 255).astype(np.uint8)
    hsv = cv2.merge([hue, sat, val])
    fringes = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    img = cv2.add(img, fringes)

    # Add a few thin cracks
    if crack:
        rng = np.random.default_rng(42)
        for _ in range(3):
            x0 = int(rng.integers(w // 4, 3 * w // 4))
            y0 = int(rng.integers(h // 4, 3 * h // 4))
            length = int(rng.integers(40, 120))
            ang = float(rng.uniform(0, np.pi))
            x1 = int(x0 + length * np.cos(ang))
            y1 = int(y0 + length * np.sin(ang))
            cv2.line(img, (x0, y0), (x1, y1),
                     (240, 240, 240), thickness=1, lineType=cv2.LINE_AA)
            # Branch
            mx, my = (x0 + x1) // 2, (y0 + y1) // 2
            ang2 = ang + float(rng.uniform(-0.6, 0.6))
            length2 = int(length * 0.4)
            cv2.line(img, (mx, my),
                     (mx + int(length2 * np.cos(ang2)),
                      my + int(length2 * np.sin(ang2))),
                     (235, 235, 235), thickness=1, lineType=cv2.LINE_AA)

    # Add a little capture noise
    noise = np.random.normal(0, 2, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


if __name__ == "__main__":
    out_dir = "sample_images"
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(f"{out_dir}/intact.png", make_intact_sample())
    cv2.imwrite(f"{out_dir}/minor.png",
                make_stressed_sample(severity=0.3, crack=True, n_rays=8))
    cv2.imwrite(f"{out_dir}/medium.png",
                make_stressed_sample(severity=0.55, crack=True, n_rays=12))
    cv2.imwrite(f"{out_dir}/high.png",
                make_stressed_sample(severity=0.85, crack=True, n_rays=16))
    print("synthetic samples written to", out_dir)
