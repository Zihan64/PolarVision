"""
Command-line interface
======================

Runs the full pipeline on a single saved image and writes a report,
without touching the camera. Useful for sanity checks and batch work.

Usage:
    python -m polarvision.cli path/to/image.jpg
    python -m polarvision.cli path/to/image.jpg --out reports/
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from .processing import run_pipeline, compute_polar_response_single
from .features import extract_features
from .classifier import PolarVisionClassifier
from .report import save_report


def run_on_image(img_path: str, out_dir: str = "reports") -> None:
    frame = cv2.imread(img_path)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    maps = run_pipeline(frame)
    polar = compute_polar_response_single(frame)
    feat = extract_features(
        frame, maps.enhanced, maps.crack_mask, maps.stress_mask, polar
    )
    clf = PolarVisionClassifier()
    label, R, _ = clf.predict(feat)

    name = Path(img_path).stem + "_" + time.strftime("%H%M%S")
    paths = save_report(out_dir, name, frame, maps, feat, label, R)
    print(f"label = {label}")
    print(f"R     = {R:.3f}")
    print(f"report PNG : {paths['png']}")
    print(f"features   : {paths['json']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="Input image path")
    ap.add_argument("--out", default="reports", help="Output directory")
    args = ap.parse_args()
    run_on_image(args.image, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
