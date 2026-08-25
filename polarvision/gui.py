"""
PolarVision GUI (PyQt5)
=======================

Live camera preview, polarization enhancement, crack and stress
detection, and one-click report generation.
Real-time webcam preview + polar enhancement + crack/stress detection
+ one-click report generation.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from PyQt5 import QtCore, QtGui, QtWidgets

from .processing import run_pipeline, PolarMaps
from .features import (
    extract_features, compute_risk, risk_to_grade,
    GRADE_COLOR, RiskWeights,
)
from .classifier import PolarVisionClassifier
from .report import save_report
from .cameras import CameraInfo, list_cameras, open_camera, pick_default_camera


# ----------------------------- Demo mode thread ----------------------------- #

class DemoThread(QtCore.QThread):
    """
    Cycles through sample images when no camera can be opened, so the
    application still starts and shows a complete interface on machines
    without a webcam.

    Fallback mode: cycles through synthetic sample images when no real
    camera is available, so the exe never shows a black screen at demos.
    """
    frame_ready = QtCore.pyqtSignal(np.ndarray)

    def __init__(self, image_paths: list[Path], parent=None):
        super().__init__(parent)
        self.image_paths = image_paths
        self._running = False
        self._idx = 0

    def run(self) -> None:
        if not self.image_paths:
            return
        # Preload every frame into memory
        frames = []
        for p in self.image_paths:
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(img)
        if not frames:
            return
        self._running = True
        # ~3 seconds per image, emitting ~10 fps so the view looks live
        frame_interval_ms = 100
        ticks_per_image = 30
        tick = 0
        while self._running:
            self.frame_ready.emit(frames[self._idx])
            # Sleep in chunks so stop() is responsive
            for _ in range(10):
                if not self._running:
                    break
                self.msleep(frame_interval_ms // 10)
            tick += 1
            if tick >= ticks_per_image:
                tick = 0
                self._idx = (self._idx + 1) % len(frames)

    def stop(self) -> None:
        self._running = False
        self.wait(500)


# ----------------------------- Camera thread ----------------------------- #

class CameraThread(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(np.ndarray)
    error = QtCore.pyqtSignal(str)

    def __init__(self, cam_info: CameraInfo,
                 width: int = 640, height: int = 480):
        super().__init__()
        self.cam_info = cam_info
        self.width = width
        self.height = height
        self._running = False

    def run(self) -> None:
        cap = open_camera(self.cam_info, self.width, self.height)
        if cap is None:
            self.error.emit(
                f"Cannot open camera: {self.cam_info.name} "
                f"(index {self.cam_info.index})"
            )
            return
        self._running = True
        while self._running:
            ok, frame = cap.read()
            if not ok:
                self.error.emit(
                    f"Camera read failed on {self.cam_info.name} — "
                    "the device may have been unplugged."
                )
                break
            # Force-resize so the pipeline cost stays fixed
            # Force-resize to 640x480 so the pipeline stays light
            if frame.shape[1] > 640 or frame.shape[0] > 480:
                frame = cv2.resize(frame, (640, 480),
                                   interpolation=cv2.INTER_AREA)
            self.frame_ready.emit(frame)
            # Cap at ~15 fps, roughly halving CPU use versus 30
            self.msleep(66)
        cap.release()

    def stop(self) -> None:
        self._running = False
        self.wait(1500)


# ----------------------------- Main window ----------------------------- #

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, autostart_camera: bool = True):
        super().__init__()
        self.setWindowTitle("PolarVision — Polarized Inspection System")
        self.resize(1280, 760)

        # ---- State ---- #
        self.latest_frame: np.ndarray | None = None
        self.latest_maps: PolarMaps | None = None
        self.latest_features = None
        self.latest_label: str = "INTACT"
        self.latest_R: float = 0.0

        self.classifier = PolarVisionClassifier(
            model_path=self._default_model_path()
        )
        self.weights = RiskWeights()

        self.output_dir = Path.cwd() / "reports"
        self.output_dir.mkdir(exist_ok=True)

        # ---- Build the UI ---- #
        self._build_ui()

        # ---- Camera state ---- #
        self.cam_thread: CameraThread | None = None
        self.demo_thread: DemoThread | None = None
        self.available_cameras: list[CameraInfo] = []
        # Rescan every 3 seconds to pick up hot-plugged devices
        # Periodic re-scan for hot-plug USB cameras
        self._hotplug_timer = QtCore.QTimer(self)
        self._hotplug_timer.setInterval(3000)
        self._hotplug_timer.timeout.connect(self._refresh_cameras_silent)

        if autostart_camera:
            # Scan and connect shortly after launch
            QtCore.QTimer.singleShot(300, self._initial_camera_setup)

    # --------------------------- Build UI --------------------------- #
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # --- Left: the four views --- #
        grid_box = QtWidgets.QGroupBox("Live View")
        grid = QtWidgets.QGridLayout(grid_box)
        self.view_original = self._make_view("Original")
        self.view_color = self._make_view("Polar Enhanced (color)")
        self.view_gray = self._make_view("Polar Enhanced (gray)")
        self.view_overlay = self._make_view("Detection")
        grid.addWidget(self.view_original[0], 0, 0)
        grid.addWidget(self.view_color[0], 0, 1)
        grid.addWidget(self.view_gray[0], 1, 0)
        grid.addWidget(self.view_overlay[0], 1, 1)
        root.addWidget(grid_box, 4)

        # --- Right: control panel --- #
        side = QtWidgets.QVBoxLayout()
        root.addLayout(side, 2)

        # Camera selection
        cam_box = QtWidgets.QGroupBox("Camera")
        cam_layout = QtWidgets.QVBoxLayout(cam_box)

        # Dropdown of detected devices
        self.cam_combo = QtWidgets.QComboBox()
        self.cam_combo.setMinimumWidth(180)
        self.cam_combo.setToolTip(
            "Detected cameras. USB webcams appear here once plugged in."
        )

        cam_layout.addWidget(QtWidgets.QLabel("Device:"))
        cam_layout.addWidget(self.cam_combo)

        # Button row
        btn_row = QtWidgets.QHBoxLayout()
        self.btn_cam_refresh = QtWidgets.QPushButton("Refresh")
        self.btn_cam_refresh.setToolTip(
            "Re-scan USB devices. Click after plugging in a new camera."
        )
        self.btn_cam_refresh.clicked.connect(self._refresh_cameras)
        self.btn_cam_apply = QtWidgets.QPushButton("Connect")
        self.btn_cam_apply.clicked.connect(self._connect_selected_camera)
        btn_row.addWidget(self.btn_cam_refresh)
        btn_row.addWidget(self.btn_cam_apply)
        cam_layout.addLayout(btn_row)

        # Status line
        self.cam_status = QtWidgets.QLabel("Scanning...")
        self.cam_status.setStyleSheet("color: #888; font-size: 11px;")
        self.cam_status.setWordWrap(True)
        cam_layout.addWidget(self.cam_status)

        side.addWidget(cam_box)

        # Parameter panel
        param_box = QtWidgets.QGroupBox("Detection Parameters")
        form = QtWidgets.QFormLayout(param_box)

        self.slider_edge_low = self._slider(0, 255, 60)
        self.slider_edge_high = self._slider(0, 255, 150)
        self.slider_sat = self._slider(0, 255, 60)
        self.slider_bright = self._slider(0, 255, 110)
        self.slider_clahe = self._slider(1, 80, 30)   # /10
        self.slider_min_area = self._slider(0, 200, 12)

        form.addRow("Edge low:", self.slider_edge_low[0])
        form.addRow("Edge high:", self.slider_edge_high[0])
        form.addRow("Saturation thr:", self.slider_sat[0])
        form.addRow("Brightness thr:", self.slider_bright[0])
        form.addRow("CLAHE clip x10:", self.slider_clahe[0])
        form.addRow("Min crack area:", self.slider_min_area[0])

        side.addWidget(param_box)

        # Result display
        result_box = QtWidgets.QGroupBox("Result")
        res_layout = QtWidgets.QVBoxLayout(result_box)
        self.label_grade = QtWidgets.QLabel("— —")
        self.label_grade.setAlignment(QtCore.Qt.AlignCenter)
        self.label_grade.setStyleSheet(
            "font-size: 28px; font-weight: bold; padding: 12px;"
        )
        self.label_R = QtWidgets.QLabel("R = 0.000")
        self.label_R.setAlignment(QtCore.Qt.AlignCenter)
        self.label_R.setStyleSheet("font-size: 16px;")
        self.text_features = QtWidgets.QPlainTextEdit()
        self.text_features.setReadOnly(True)
        self.text_features.setMaximumHeight(200)
        self.text_features.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 11px;"
        )
        res_layout.addWidget(self.label_grade)
        res_layout.addWidget(self.label_R)
        res_layout.addWidget(self.text_features)
        side.addWidget(result_box)

        # Report buttons
        btn_layout = QtWidgets.QHBoxLayout()
        self.btn_save = QtWidgets.QPushButton("Save Report")
        self.btn_save.clicked.connect(self._save_report)
        self.btn_snapshot = QtWidgets.QPushButton("Snapshot")
        self.btn_snapshot.clicked.connect(self._save_snapshot)
        btn_layout.addWidget(self.btn_save)
        btn_layout.addWidget(self.btn_snapshot)
        side.addLayout(btn_layout)

        side.addStretch(1)

        # Status bar
        self.status = self.statusBar()
        self.status.showMessage("Ready.")

    def _make_view(self, title: str):
        box = QtWidgets.QGroupBox(title)
        vb = QtWidgets.QVBoxLayout(box)
        label = QtWidgets.QLabel()
        label.setAlignment(QtCore.Qt.AlignCenter)
        label.setMinimumSize(380, 280)
        label.setStyleSheet("background-color: #111; color: #888;")
        label.setText("waiting for camera...")
        vb.addWidget(label)
        return box, label

    def _slider(self, lo: int, hi: int, val: int):
        s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        lbl = QtWidgets.QLabel(str(val))
        s.valueChanged.connect(lambda v, L=lbl: L.setText(str(v)))
        row = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(s, 4)
        h.addWidget(lbl, 1)
        return row, s, lbl

    # --------------------------- Camera control --------------------------- #
    def _initial_camera_setup(self) -> None:
        """Scan for devices and auto-connect the best one at launch."""
        self._refresh_cameras()
        if self.available_cameras:
            # Prefer an external USB camera over the built-in one
            # Auto-pick the best camera (prefer external USB over built-in)
            best = pick_default_camera(self.available_cameras)
            if best is not None:
                # Locate it in the combobox
                for i in range(self.cam_combo.count()):
                    if self.cam_combo.itemData(i) is best:
                        self.cam_combo.setCurrentIndex(i)
                        break
            self._connect_selected_camera()
        else:
            # No camera at all: fall back to demo mode
            self._start_demo_mode()
        # Start background hot-plug detection
        self._hotplug_timer.start()

    def _start_demo_mode(self) -> None:
        """
Start demo mode, cycling sample images so there is always a picture.
        Start demo mode: cycle through real sample images.
        """
        # Stop the camera thread if one is running
        if self.cam_thread is not None:
            self.cam_thread.stop()
            self.cam_thread = None

        # Locate sample images; PyInstaller puts them under _MEIPASS
        sample_dir = self._find_sample_images_dir()
        paths: list[Path] = []
        if sample_dir is not None:
            # Prefer the photographed specimens, ordered intact -> damaged
            # Prefer real glass photos in progressive order
            preferred_order = ["real_intact.png", "real_minor.png", "real_high.png"]
            for name in preferred_order:
                p = sample_dir / name
                if p.exists():
                    paths.append(p)
            # Fall back to the synthetic images
            if not paths:
                paths = sorted(sample_dir.glob("*.png"))

        if not paths:
            self.cam_status.setText(
                "No camera detected. Plug in a USB webcam and click Refresh."
            )
            return

        # Start the demo thread
        if self.demo_thread is not None:
            self.demo_thread.stop()
        self.demo_thread = DemoThread(paths, self)
        self.demo_thread.frame_ready.connect(self._on_frame)
        self.demo_thread.start()
        self.cam_status.setText(
            "DEMO MODE: cycling sample images.\n"
            "Plug in a USB camera and click Refresh for live mode."
        )
        self.status.showMessage("Demo mode active (no camera detected)")

    def _find_sample_images_dir(self) -> Path | None:
        """Locate the sample_images directory across possible layouts."""
        candidates = []
        # Bundled by PyInstaller
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "sample_images")
        # Next to the exe
        if getattr(sys, "frozen", False):
            candidates.append(Path(sys.executable).parent / "sample_images")
        # Running from source
        candidates.append(Path.cwd() / "sample_images")
        candidates.append(Path(__file__).parent.parent / "sample_images")

        for c in candidates:
            if c.exists() and any(c.glob("*.png")):
                return c
        return None

    def _refresh_cameras(self) -> None:
        """Rescan devices and refresh the dropdown."""
        self.cam_status.setText("Scanning...")
        QtWidgets.QApplication.processEvents()
        cams = list_cameras()
        self._update_camera_combo(cams)
        if cams:
            self.cam_status.setText(
                f"Found {len(cams)} camera(s)."
            )
        else:
            self.cam_status.setText(
                "No camera detected."
            )

    def _refresh_cameras_silent(self) -> None:
        """Silent background rescan; only touches the UI when devices change."""
        try:
            cams = list_cameras()
        except Exception:
            return
        # Only refresh when the device set changed, to avoid UI churn
        old_keys = [(c.index, c.name) for c in self.available_cameras]
        new_keys = [(c.index, c.name) for c in cams]
        if old_keys != new_keys:
            self._update_camera_combo(cams)
            self.cam_status.setText(
                f"Devices changed: {len(cams)} now available."
            )

    def _update_camera_combo(self, cams: list[CameraInfo]) -> None:
        """Fill the combobox."""
        self.available_cameras = cams
        # Remember the current selection
        current_text = self.cam_combo.currentText()
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        for c in cams:
            self.cam_combo.addItem(str(c), userData=c)
        # Try to restore the previous selection
        idx = self.cam_combo.findText(current_text)
        if idx >= 0:
            self.cam_combo.setCurrentIndex(idx)
        self.cam_combo.blockSignals(False)

    def _connect_selected_camera(self) -> None:
        """Connect the device currently selected in the dropdown."""
        info = self.cam_combo.currentData()
        if info is None:
            QtWidgets.QMessageBox.information(
                self, "Camera",
                "No camera selected. Click Refresh to scan for devices."
            )
            return
        self._start_camera(info)

    def _start_camera(self, info: CameraInfo) -> None:
        """Start the camera worker thread."""
        # Kill demo mode if it is running
        if self.demo_thread is not None:
            self.demo_thread.stop()
            self.demo_thread = None
        if self.cam_thread is not None:
            self.cam_thread.stop()
            self.cam_thread = None
        self.cam_thread = CameraThread(cam_info=info)
        self.cam_thread.frame_ready.connect(self._on_frame)
        self.cam_thread.error.connect(self._on_cam_error)
        self.cam_thread.start()
        self.cam_status.setText(
            f"Connected: {info.name}"
        )
        self.status.showMessage(f"Camera connected: {info.name}")

    def _on_cam_error(self, msg: str) -> None:
        self.status.showMessage(f"Camera error: {msg}")
        self.cam_status.setText(f"Error: {msg}")
        # Device dropped: rescan, and fall back to demo mode if none remain
        # Device fell off: refresh; if still nothing, demo mode kicks in
        def _retry():
            self._refresh_cameras()
            if not self.available_cameras:
                self._start_demo_mode()
        QtCore.QTimer.singleShot(500, _retry)

    # --------------------------- Frame handling --------------------------- #
    def _on_frame(self, frame: np.ndarray) -> None:
        """
        Handle an incoming frame. For performance the full pipeline runs
        only every Nth frame; in between, just the original view refreshes
        so motion stays smooth while the other panels hold their last result.

        Process every Nth frame through the full pipeline; in between,
        only refresh the "original" panel to keep the UI smooth.
        """
        self.latest_frame = frame

        # Frame-skip counter
        if not hasattr(self, "_frame_count"):
            self._frame_count = 0
        self._frame_count += 1
        # Full pipeline every 2nd frame: ~7 fps detection, 15 fps preview
        # Run full pipeline every 2 frames
        run_full = (self._frame_count % 2 == 0) or self.latest_maps is None

        try:
            # Always refresh the original view
            self._show_image(self.view_original[1], frame)

            if not run_full:
                return  # skip the heavy work this frame

            maps = run_pipeline(
                frame,
                edge_low=self.slider_edge_low[1].value(),
                edge_high=self.slider_edge_high[1].value(),
                sat_thresh=self.slider_sat[1].value(),
                bright_thresh=self.slider_bright[1].value(),
                clahe_clip=self.slider_clahe[1].value() / 10.0,
                min_crack_area=self.slider_min_area[1].value(),
            )
            self.latest_maps = maps

            # Raw polarization response, used for the feature statistics
            from .processing import compute_polar_response_single
            polar = compute_polar_response_single(frame)
            feat = extract_features(
                frame, maps.enhanced, maps.crack_mask,
                maps.stress_mask, polar,
            )
            label, R, _probs = self.classifier.predict(feat)
            self.latest_features = feat
            self.latest_label = label
            self.latest_R = R

            # Update the other three views
            self._show_image(self.view_color[1], maps.color_map)
            self._show_image(self.view_gray[1], maps.enhanced)
            self._show_image(self.view_overlay[1], maps.overlay)

            # Update the result panel
            color = GRADE_COLOR.get(label, (200, 200, 200))
            css_color = f"rgb({color[2]}, {color[1]}, {color[0]})"  # BGR->RGB
            self.label_grade.setText(label)
            self.label_grade.setStyleSheet(
                f"font-size: 28px; font-weight: bold; padding: 12px; color: {css_color};"
            )
            self.label_R.setText(f"R = {R:.3f}")
            self.text_features.setPlainText(
                "\n".join(f"{k:8s} = {v:>12.3f}" if isinstance(v, float)
                         else f"{k:8s} = {v:>12d}"
                         for k, v in feat.as_dict().items())
            )
        except Exception as e:
            self.status.showMessage(f"Pipeline error: {e}")

    def _show_image(self, label_widget: QtWidgets.QLabel, img: np.ndarray) -> None:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        label_widget.setPixmap(pix.scaled(
            label_widget.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        ))

    # --------------------------- Reports --------------------------- #
    def _save_report(self) -> None:
        if self.latest_frame is None or self.latest_maps is None or self.latest_features is None:
            QtWidgets.QMessageBox.information(self, "Report", "No frame yet.")
            return
        name = "report_" + time.strftime("%Y%m%d_%H%M%S")
        paths = save_report(
            self.output_dir, name,
            self.latest_frame, self.latest_maps,
            self.latest_features, self.latest_label, self.latest_R,
        )
        self.status.showMessage(f"Saved: {paths['png']}")
        QtWidgets.QMessageBox.information(
            self, "Report Saved",
            f"PNG:  {paths['png']}\nJSON: {paths['json']}"
        )

    def _save_snapshot(self) -> None:
        if self.latest_frame is None:
            return
        out = self.output_dir / ("snap_" + time.strftime("%Y%m%d_%H%M%S") + ".png")
        cv2.imwrite(str(out), self.latest_frame)
        self.status.showMessage(f"Snapshot: {out}")

    # --------------------------- Resources --------------------------- #
    def _default_model_path(self) -> Path:
        # Look for model.joblib beside the exe or in the working directory
        candidates = [
            Path.cwd() / "model.joblib",
            Path(getattr(sys, "_MEIPASS", "")) / "model.joblib"
            if getattr(sys, "_MEIPASS", None) else None,
        ]
        for c in candidates:
            if c and c.exists():
                return c
        return Path("model.joblib")  # missing is fine; rules are used instead

    def closeEvent(self, ev) -> None:
        if hasattr(self, "_hotplug_timer"):
            self._hotplug_timer.stop()
        if self.cam_thread is not None:
            self.cam_thread.stop()
        if self.demo_thread is not None:
            self.demo_thread.stop()
        ev.accept()


# ----------------------------- Entry point ----------------------------- #

def main() -> int:
    """
    Program entry point.

    Flow:
        1. Show the welcome screen and play the intro animation
        2. The user presses START and the welcome screen fades out
        3. Build the main window and auto-connect a camera
    """
    from .welcome import WelcomeScreen

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("PolarVision")

    welcome = WelcomeScreen()
    welcome.setWindowTitle("PolarVision")
    welcome.resize(1280, 760)

    # Mutable holder so the closure can assign to it
    main_holder: list[MainWindow] = []

    def _go_to_main():
        win = MainWindow(autostart_camera=True)
        # Inherit geometry from the welcome screen for a smooth transition
        win.setGeometry(welcome.geometry())
        win.show()
        main_holder.append(win)        # keep a reference so it is not GCed
        welcome.close()

    welcome.start_clicked.connect(_go_to_main)
    welcome.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
