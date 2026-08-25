"""
Animated welcome screen
=======================

- title typed out character by character
- subtitle and description fade in
- backdrop draws a slowly rotating optical path: two polarizers with a
  colored stress rosette between them
- glowing START button
- clicking fades the screen out and emits start_clicked, after which the
  main window takes over
"""
from __future__ import annotations

import math

from PyQt5 import QtCore, QtGui, QtWidgets


# ============================================================ #
#  Glowing button
# ============================================================ #

class GlowButton(QtWidgets.QPushButton):
    """
    Button with a soft breathing glow.
    """

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self._glow = 0.0
        self.setMinimumSize(280, 64)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setStyleSheet("""
            QPushButton {
                background-color: rgba(0, 170, 255, 220);
                color: white;
                font-size: 20px;
                font-weight: bold;
                border: 2px solid rgba(120, 220, 255, 255);
                border-radius: 32px;
                padding: 8px 32px;
            }
            QPushButton:hover {
                background-color: rgba(40, 200, 255, 240);
            }
            QPushButton:pressed {
                background-color: rgba(0, 140, 220, 240);
            }
        """)

        # Breathing glow timer
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._phase = 0.0
        self._timer.start(66)  # ~15 fps to save CPU

    def _tick(self):
        self._phase += 0.13  # larger step keeps the apparent speed at 15 fps
        self._glow = (math.sin(self._phase) + 1.0) * 0.5  # 0..1
        self.update()

    def paintEvent(self, ev):
        # Draw the halo outside the button first
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = self.rect().adjusted(6, 6, -6, -6)

        for i in range(8, 0, -1):
            alpha = int(20 * self._glow * (i / 8.0))
            color = QtGui.QColor(80, 200, 255, alpha)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(
                rect.adjusted(-i, -i, i, i),
                32 + i, 32 + i
            )
        painter.end()
        # Let the base class paint the button body
        super().paintEvent(ev)


# ============================================================ #
#  Optical-path background canvas
# ============================================================ #

class OpticalBackdrop(QtWidgets.QWidget):
    """
    Decorative animated backdrop showing the optical path:
        polarizer - specimen (colored stress rosette) - analyzer
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self._angle = 0.0
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(66)  # ~15 fps to save CPU

    def _tick(self):
        self._angle = (self._angle + 0.6) % 360.0  # matched to the 15 fps timer
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)

        w, h = self.width(), self.height()

        # Gradient background
        grad = QtGui.QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QtGui.QColor(8, 14, 32))
        grad.setColorAt(0.5, QtGui.QColor(14, 22, 48))
        grad.setColorAt(1.0, QtGui.QColor(6, 10, 24))
        p.fillRect(self.rect(), grad)

        # Central polarization rosette
        cx, cy = w // 2, int(h * 0.42)
        r = min(w, h) // 4

        self._draw_rosette(p, cx, cy, r)
        # Polarizer rings on both sides
        self._draw_polarizer_ring(p, cx - r * 2, cy, int(r * 0.85),
                                  self._angle)
        self._draw_polarizer_ring(p, cx + r * 2, cy, int(r * 0.85),
                                  self._angle + 90.0)

        p.end()

    def _draw_rosette(self, p: QtGui.QPainter, cx: int, cy: int, r: int):
        """Draw colored radial stress fringes."""
        n_rays = 14
        for i in range(n_rays):
            angle = (i / n_rays) * 360.0 + self._angle * 0.5
            color = QtGui.QColor.fromHsvF(
                (i / n_rays + self._angle / 360.0) % 1.0,
                0.85, 0.95, 0.45
            )
            path = QtGui.QPainterPath()
            path.moveTo(cx, cy)
            a1 = math.radians(angle - 360.0 / n_rays / 2.0)
            a2 = math.radians(angle + 360.0 / n_rays / 2.0)
            path.lineTo(cx + r * math.cos(a1), cy + r * math.sin(a1))
            path.arcTo(cx - r, cy - r, 2 * r, 2 * r,
                       -math.degrees(a1), -(360.0 / n_rays))
            path.lineTo(cx, cy)
            p.fillPath(path, color)

        # Dark centre
        center_grad = QtGui.QRadialGradient(cx, cy, r * 0.3)
        center_grad.setColorAt(0.0, QtGui.QColor(0, 0, 0, 220))
        center_grad.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(center_grad)
        p.drawEllipse(QtCore.QPointF(cx, cy), r * 0.3, r * 0.3)

    def _draw_polarizer_ring(self, p: QtGui.QPainter,
                             cx: int, cy: int, r: int, angle_deg: float):
        """Draw a polarizer: a ring plus hatching for its transmission axis."""
        # Ring
        pen = QtGui.QPen(QtGui.QColor(180, 220, 255, 180), 2)
        p.setPen(pen)
        p.setBrush(QtGui.QColor(30, 50, 90, 80))
        p.drawEllipse(QtCore.QPointF(cx, cy), r, r)

        # Transmission-axis hatching
        p.save()
        p.translate(cx, cy)
        p.rotate(angle_deg)
        pen2 = QtGui.QPen(QtGui.QColor(140, 200, 255, 110), 1)
        p.setPen(pen2)
        step = max(6, r // 8)
        for y in range(-r, r + 1, step):
            half = int(math.sqrt(max(r * r - y * y, 0)))
            p.drawLine(-half, y, half, y)
        p.restore()


# ============================================================ #
#  Welcome widget
# ============================================================ #

class WelcomeScreen(QtWidgets.QWidget):
    """
    Full welcome screen.

    Signals:
        start_clicked(): the user pressed START
    """

    start_clicked = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WelcomeScreen")
        self.setMinimumSize(1100, 700)

        # Layer 1: optical backdrop
        self.backdrop = OpticalBackdrop(self)

        # Layer 2: dim overlay so text stays readable
        self.dim = QtWidgets.QWidget(self)
        self.dim.setStyleSheet("background-color: rgba(0, 0, 0, 90);")
        self.dim.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)

        # Layer 3: content
        self._build_content()

        # Kick off the animation
        QtCore.QTimer.singleShot(100, self._animate_in)

    # ---------------------------------------------------------- #
    def resizeEvent(self, ev):
        self.backdrop.setGeometry(self.rect())
        self.dim.setGeometry(self.rect())
        self.content.setGeometry(self.rect())
        super().resizeEvent(ev)

    # ---------------------------------------------------------- #
    def _build_content(self):
        self.content = QtWidgets.QWidget(self)
        self.content.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        lay = QtWidgets.QVBoxLayout(self.content)
        lay.setContentsMargins(40, 60, 40, 60)
        lay.setAlignment(QtCore.Qt.AlignCenter)



        # Main title, typed out
        self.title = QtWidgets.QLabel("")
        self.title.setAlignment(QtCore.Qt.AlignCenter)
        self.title.setStyleSheet("""
            color: white;
            font-size: 48px;
            font-weight: 900;
            letter-spacing: 4px;
        """)
        self._full_title = "PolarVision"

        # Subtitle
        self.subtitle = QtWidgets.QLabel(
            "Welcome to PolarVision —"
            " Intelligent Polarization Inspection System"
        )
        self.subtitle.setAlignment(QtCore.Qt.AlignCenter)
        self.subtitle.setStyleSheet("""
            color: rgba(200, 220, 255, 220);
            font-size: 16px;
            font-style: italic;
        """)
        self.subtitle.setWordWrap(True)

        # Description
        self.desc = QtWidgets.QLabel(
            "Crack and stress detection for transparent components\n"
            "using polarized optical imaging"
        )
        self.desc.setAlignment(QtCore.Qt.AlignCenter)
        self.desc.setStyleSheet("""
            color: rgba(180, 200, 230, 200);
            font-size: 14px;
            line-height: 1.6;
        """)

        # Start button
        self.btn = GlowButton("START")
        self.btn.clicked.connect(self._on_start_clicked)
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(self.btn)
        btn_row.addStretch()

        # Footer
        self.footer = QtWidgets.QLabel(
            "v0.1.0   ·   Polarized Inspection System"
        )
        self.footer.setAlignment(QtCore.Qt.AlignCenter)
        self.footer.setStyleSheet("""
            color: rgba(150, 170, 200, 150);
            font-size: 11px;
        """)

        # Assemble
        lay.addStretch(2)
        lay.addWidget(self.title)
        lay.addSpacing(16)
        lay.addWidget(self.subtitle)
        lay.addSpacing(8)
        lay.addWidget(self.desc)
        lay.addStretch(1)
        lay.addLayout(btn_row)
        lay.addStretch(2)
        lay.addWidget(self.footer)

        # Opacity effects, everything hidden initially
        self._fx_subtitle = self._add_opacity(self.subtitle, 0.0)
        self._fx_desc = self._add_opacity(self.desc, 0.0)
        self._fx_btn = self._add_opacity(self.btn, 0.0)
        self._fx_footer = self._add_opacity(self.footer, 0.0)

    @staticmethod
    def _add_opacity(widget: QtWidgets.QWidget, value: float):
        fx = QtWidgets.QGraphicsOpacityEffect(widget)
        fx.setOpacity(value)
        widget.setGraphicsEffect(fx)
        return fx

    # ---------------------------------------------------------- #
    def _animate_in(self):
        """Fade-in sequence."""
        # Typewriter title
        QtCore.QTimer.singleShot(200, self._start_typewriter)
        self._fade(self._fx_subtitle, 0.0, 1.0, 800, delay=1400)
        self._fade(self._fx_desc, 0.0, 1.0, 800, delay=1800)
        self._fade(self._fx_btn, 0.0, 1.0, 700, delay=2300)
        self._fade(self._fx_footer, 0.0, 1.0, 600, delay=2600)

    def _start_typewriter(self):
        self._tw_idx = 0
        self._tw_timer = QtCore.QTimer(self)
        self._tw_timer.timeout.connect(self._tw_step)
        self._tw_timer.start(85)  # per-character delay

    def _tw_step(self):
        self._tw_idx += 1
        self.title.setText(self._full_title[: self._tw_idx])
        if self._tw_idx >= len(self._full_title):
            self._tw_timer.stop()

    def _fade(self, fx: QtWidgets.QGraphicsOpacityEffect,
              start: float, end: float, duration: int, delay: int = 0):
        anim = QtCore.QPropertyAnimation(fx, b"opacity", self)
        anim.setStartValue(start)
        anim.setEndValue(end)
        anim.setDuration(duration)
        anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        # keep ref so GC doesn't kill it
        if not hasattr(self, "_anims"):
            self._anims = []
        self._anims.append(anim)
        QtCore.QTimer.singleShot(delay, anim.start)

    # ---------------------------------------------------------- #
    def _on_start_clicked(self):
        """Fade the screen out, then emit start_clicked.

        Uses windowOpacity rather than QGraphicsOpacityEffect: the latter
        fights the backdrop's custom paintEvent and emits QPainter warnings.
        """
        self.btn.setEnabled(False)

        # Freeze child animations
        self.backdrop._timer.stop()
        self.btn._timer.stop()

        # Fade the top-level window
        top = self.window()
        anim = QtCore.QPropertyAnimation(top, b"windowOpacity", self)
        anim.setStartValue(1.0)
        anim.setEndValue(0.0)
        anim.setDuration(450)
        anim.setEasingCurve(QtCore.QEasingCurve.InCubic)
        anim.finished.connect(self.start_clicked.emit)
        self._exit_anim = anim
        anim.start()


# ============================================================ #
#  Standalone preview for debugging
# ============================================================ #

def _preview():
    import sys
    app = QtWidgets.QApplication(sys.argv)
    w = WelcomeScreen()
    w.start_clicked.connect(lambda: print("START clicked"))
    w.resize(1280, 760)
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    _preview()
