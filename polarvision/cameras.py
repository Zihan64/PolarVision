"""
Camera enumeration
==================

Cross-platform discovery of available cameras, both USB and built-in.
On Windows it prefers the DirectShow backend so devices report friendly
names such as "HD 1080P WEBCAM", and falls back to probing indices 0..N
elsewhere or when DirectShow is unavailable.
"""
from __future__ import annotations

import contextlib
import os
import platform
import sys
from dataclasses import dataclass
from typing import List

import cv2


@dataclass
class CameraInfo:
    """One discovered camera."""
    index: int                # OpenCV device index
    name: str                 # friendly name, e.g. "HD 1080P WEBCAM"
    backend: int              # recommended cv2.CAP_* backend constant
    backend_name: str         # human-readable backend name

    def __str__(self) -> str:
        return f"[{self.index}] {self.name}  ({self.backend_name})"


@contextlib.contextmanager
def _suppress_stderr():
    """Temporarily silence stderr; probing makes OpenCV emit noisy warnings."""
    try:
        # Redirect at the OS fd level so C++ (cv2) output is captured too
        old_fd = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        try:
            yield
        finally:
            os.dup2(old_fd, 2)
            os.close(old_fd)
            os.close(devnull)
    except Exception:
        # fd redirection can fail under some Windows/IDE setups; ignore
        yield


# ============================================================ #
#  Windows only - DirectShow device enumeration
# ============================================================ #

def _enumerate_windows_dshow() -> List[CameraInfo]:
    """
    Enumerate video devices with friendly names via the DirectShow API.
    Returns [] if pygrabber or DirectShow is unavailable.
    """
    cams: List[CameraInfo] = []
    try:
        # pygrabber is a light DirectShow wrapper, an optional dependency
        from pygrabber.dshow_graph import FilterGraph  # type: ignore
        graph = FilterGraph()
        names = graph.get_input_devices()  # list of names; position maps to the cv2 index
        for i, name in enumerate(names):
            cams.append(CameraInfo(
                index=i,
                name=name or f"Camera {i}",
                backend=cv2.CAP_DSHOW,
                backend_name="DirectShow",
            ))
        return cams
    except ImportError:
        pass
    except Exception as e:
        print(f"[cameras] DSHOW enumerate error: {e}", file=sys.stderr)
    return cams


# ============================================================ #
#  Generic brute-force probe
# ============================================================ #

def _probe_indices(max_index: int = 8,
                   preferred_backend: int | None = None) -> List[CameraInfo]:
    """
    Try opening indices 0..max_index and keep the ones that yield a frame.
    Brute-force open indices and keep the ones that actually deliver a frame.

    This path cannot recover friendly names, so devices are labelled "Camera N".
    """
    cams: List[CameraInfo] = []

    # Backend choice: DSHOW on Windows, platform default elsewhere
    if preferred_backend is None:
        if platform.system() == "Windows":
            preferred_backend = cv2.CAP_DSHOW
        else:
            preferred_backend = cv2.CAP_ANY

    backend_name = {
        cv2.CAP_DSHOW: "DirectShow",
        cv2.CAP_MSMF: "MediaFoundation",
        cv2.CAP_V4L2: "V4L2",
        cv2.CAP_AVFOUNDATION: "AVFoundation",
        cv2.CAP_ANY: "Auto",
    }.get(preferred_backend, "Auto")

    for i in range(max_index + 1):
        cap = None
        try:
            with _suppress_stderr():
                cap = cv2.VideoCapture(i, preferred_backend)
                if not cap.isOpened():
                    continue
                # Actually read a frame to confirm the device is alive
                ok, _ = cap.read()
                if not ok:
                    continue
            cams.append(CameraInfo(
                index=i,
                name=f"Camera {i}",
                backend=preferred_backend,
                backend_name=backend_name,
            ))
        except Exception:
            continue
        finally:
            if cap is not None:
                cap.release()

    return cams


# ============================================================ #
#  Public API
# ============================================================ #

def list_cameras(max_probe_index: int = 8) -> List[CameraInfo]:
    """
    Enumerate all available cameras, including external USB webcams.
    Enumerate all available cameras including USB ones.

    Strategy:
        1. On Windows, try DirectShow first for friendly names
        2. If that yields nothing, fall back to brute-force probing

    Returns:
        List[CameraInfo], possibly empty when no camera is present.
    """
    system = platform.system()

    cams: List[CameraInfo] = []
    if system == "Windows":
        cams = _enumerate_windows_dshow()

    if not cams:
        cams = _probe_indices(max_index=max_probe_index)

    return cams


def open_camera(info: CameraInfo,
                width: int = 1280,
                height: int = 720) -> cv2.VideoCapture | None:
    """
    Open a camera described by CameraInfo and apply a capture resolution.
    Open a camera using its CameraInfo entry.

    Returns:
        A cv2.VideoCapture, or None if the device could not be opened.
    """
    cap = cv2.VideoCapture(info.index, info.backend)
    if not cap.isOpened():
        # Fall back to CAP_ANY
        cap = cv2.VideoCapture(info.index, cv2.CAP_ANY)
        if not cap.isOpened():
            return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # Keep the buffer short so the preview stays close to real time
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


# ============================================================ #
#  Priority scoring: external USB outranks built-in
#  Priority scoring: external USB > built-in camera
# ============================================================ #

# Keywords that commonly indicate a built-in camera
_BUILTIN_PATTERNS = (
    "integrated", "built-in", "built in", "builtin",
    "internal", "facetime",
    "lenovo easy camera", "hp truevision", "hp wide vision",
    "dell webcam", "asus usb2.0", "thinkpad", "ideapad",
)

# Keywords that commonly indicate an external USB webcam
_EXTERNAL_PATTERNS = (
    "usb", "1080p", "720p", "4k", "uvc",
    "logitech", "logi ", "razer kiyo",
    "obs", "elgato", "anker",
    "hd webcam", "hd camera", "hd pro",
    "webcam", "web cam",   # generic names usually mean an external USB device
)


def score_camera(info: CameraInfo) -> int:
    """
    Score a camera; the highest score becomes the default selection.
    Score a camera; higher = more likely to be the user's intended target.

    Heuristics:
        +100  the name looks like an external USB webcam
        -50   the name looks like a built-in laptop camera
        -idx  small penalty by index, so ties prefer the lower index
    """
    name = (info.name or "").lower()
    score = 0
    for kw in _EXTERNAL_PATTERNS:
        if kw in name:
            score += 100
            break
    for kw in _BUILTIN_PATTERNS:
        if kw in name:
            score -= 50
            break
    # Index penalty so ties prefer the lower index
    score -= info.index
    return score


def pick_default_camera(cams: list[CameraInfo]) -> CameraInfo | None:
    """
    Pick the most suitable camera from those discovered.
    Pick the best default camera from a detected list.

    External USB cameras win over built-in ones. A lone device is chosen as is.
    Strategy: prefer external USB over built-in. With only one device, just use it.
    """
    if not cams:
        return None
    if len(cams) == 1:
        return cams[0]
    # Sort by score, descending
    ranked = sorted(cams, key=score_camera, reverse=True)
    return ranked[0]


if __name__ == "__main__":
    # Debug helper: run this module directly to list all cameras
    cams = list_cameras()
    if not cams:
        print("No cameras found.")
    else:
        print(f"Found {len(cams)} camera(s):")
        for c in cams:
            print(f"  {c}")
