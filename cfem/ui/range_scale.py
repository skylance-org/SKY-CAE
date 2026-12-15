"""Colour scale with two draggable handles: the band between them is what the 3D view
shows, everything outside is hidden. Replaces the VTK scalar bar for the flow scene."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal, QRectF, QPointF
from PySide6.QtGui import QPainter, QLinearGradient, QColor, QPen, QBrush, QPolygonF, QFont
from PySide6.QtWidgets import QWidget

WIDTH = 132
BAR_X, BAR_W = 16, 22
TOP, BOTTOM = 48, 30          # space for the title above, the band readout below
GRAB = 12                     # px around a handle that grabs it


def _fmt(v: float) -> str:
    return f"{v:.3g}"


class RangeScale(QWidget):
    rangeChanged = Signal(float, float)        # lower, upper value of the band (data units)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(WIDTH)
        self.setMinimumHeight(220)
        self.setMouseTracking(True)
        self.setToolTip("Drag the two lines to choose the band of values the view shows; everything outside "
                        "it is hidden (contours, streamlines, planes). Double-click to show the full range again.")
        self.title = ""
        self.cmap = "jet"
        self.lo, self.hi = 0.0, 1.0            # scale limits (data units)
        self.f_lo, self.f_hi = 0.0, 1.0        # handles as fractions of the scale, 0 = bottom
        self._drag: str | None = None          # "lo" | "hi" while dragging
        self._stops: list[tuple[float, QColor]] = []
        self._set_cmap("jet")

    # ---------------------------------------------------------------- state
    def configure(self, title: str, cmap: str, clim) -> bool:
        """New scale. The band is kept when the title stays the same (sliding a station
        through the body keeps the filter); a new quantity starts with the full range.
        Returns True when the band is narrower than the full range."""
        same = title == self.title and self._stops and cmap == self.cmap
        self.title = title
        self._set_cmap(cmap)
        lo, hi = float(clim[0]), float(clim[1])
        if hi <= lo:
            hi = lo + 1.0
        if not same or (lo, hi) != (self.lo, self.hi):
            if same and (self.f_lo, self.f_hi) != (0.0, 1.0):
                # same quantity, other limits: keep the band in data units where possible
                v_lo, v_hi = self.values()
                self.lo, self.hi = lo, hi
                self.f_lo = min(max((v_lo - lo) / (hi - lo), 0.0), 1.0)
                self.f_hi = min(max((v_hi - lo) / (hi - lo), 0.0), 1.0)
                if self.f_hi - self.f_lo < 1e-3:
                    self.f_lo, self.f_hi = 0.0, 1.0
            else:
                self.lo, self.hi = lo, hi
                if not same:
                    self.f_lo, self.f_hi = 0.0, 1.0
        self.update()
        return self.is_narrowed()

    def is_narrowed(self) -> bool:
        return self.f_lo > 0.0 or self.f_hi < 1.0

    def values(self) -> tuple[float, float]:
        return self.lo + self.f_lo * (self.hi - self.lo), self.lo + self.f_hi * (self.hi - self.lo)

    def set_values(self, v_lo: float, v_hi: float, emit: bool = True):
        span = self.hi - self.lo
        self.f_lo = min(max((v_lo - self.lo) / span, 0.0), 1.0)
        self.f_hi = min(max((v_hi - self.lo) / span, 0.0), 1.0)
        if self.f_lo > self.f_hi:
            self.f_lo, self.f_hi = self.f_hi, self.f_lo
        self.update()
        if emit:
            self.rangeChanged.emit(*self.values())

    def reset_band(self, emit: bool = True):
        self.f_lo, self.f_hi = 0.0, 1.0
        self.update()
        if emit:
            self.rangeChanged.emit(*self.values())

    def _set_cmap(self, cmap: str):
        self.cmap = cmap
        try:
            import matplotlib
            cm = matplotlib.colormaps[cmap]
        except Exception:  # noqa: BLE001
            cm = None
        self._stops = []
        for t in np.linspace(0.0, 1.0, 33):
            if cm is not None:
                r, g, b, _ = cm(float(t))
            else:
                r, g, b = t, t, t
            self._stops.append((float(t), QColor.fromRgbF(r, g, b)))

    # ------------------------------------------------------------- geometry
    def _bar(self) -> QRectF:
        return QRectF(BAR_X, TOP, BAR_W, max(10, self.height() - TOP - BOTTOM))

    def _y_of(self, f: float) -> float:
        b = self._bar()
        return b.bottom() - f * b.height()

    def _f_of(self, y: float) -> float:
        b = self._bar()
        return min(max((b.bottom() - y) / b.height(), 0.0), 1.0)

    # ---------------------------------------------------------------- paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("white"))
        font = QFont(p.font())
        font.setPointSize(9)
        p.setFont(font)
        p.setPen(QColor("black"))
        p.drawText(QRectF(2, 2, self.width() - 4, TOP - 6),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self.title)
        bar = self._bar()
        grad = QLinearGradient(QPointF(bar.left(), bar.bottom()), QPointF(bar.left(), bar.top()))
        for t, c in self._stops:
            grad.setColorAt(t, c)
        p.fillRect(bar, QBrush(grad))
        # grey out the hidden parts
        hidden = QColor(255, 255, 255, 190)
        y_lo, y_hi = self._y_of(self.f_lo), self._y_of(self.f_hi)
        if self.f_hi < 1.0:
            p.fillRect(QRectF(bar.left(), bar.top(), bar.width(), y_hi - bar.top()), hidden)
        if self.f_lo > 0.0:
            p.fillRect(QRectF(bar.left(), y_lo, bar.width(), bar.bottom() - y_lo), hidden)
        p.setPen(QPen(QColor("#444444"), 1))
        p.drawRect(bar)
        # tick labels
        n = 6
        for i in range(n):
            f = i / (n - 1)
            y = self._y_of(f)
            p.drawLine(QPointF(bar.right(), y), QPointF(bar.right() + 4, y))
            p.drawText(QRectF(bar.right() + 6, y - 8, self.width() - bar.right() - 6, 16),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, _fmt(self.lo + f * (self.hi - self.lo)))
        # handles: a line across the bar with a triangle on the left
        for y in (y_lo, y_hi):
            p.setPen(QPen(QColor("#202020"), 2))
            p.drawLine(QPointF(bar.left() - 6, y), QPointF(bar.right() + 3, y))
            tri = QPolygonF([QPointF(bar.left() - 14, y - 5), QPointF(bar.left() - 14, y + 5), QPointF(bar.left() - 6, y)])
            p.setBrush(QBrush(QColor("#202020")))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(tri)
        # band readout
        v_lo, v_hi = self.values()
        p.setPen(QColor("black"))
        text = f"{_fmt(v_lo)} to {_fmt(v_hi)}" if self.is_narrowed() else "full range"
        p.drawText(QRectF(0, self.height() - BOTTOM + 4, self.width(), BOTTOM - 6),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, text)
        p.end()

    # ---------------------------------------------------------------- mouse
    def _handle_at(self, y: float) -> str | None:
        d_lo, d_hi = abs(y - self._y_of(self.f_lo)), abs(y - self._y_of(self.f_hi))
        if min(d_lo, d_hi) > GRAB:
            return None
        if abs(d_lo - d_hi) < 1e-6:                      # handles on top of each other: take by direction
            return "hi" if y < self._y_of(self.f_lo) else "lo"
        return "lo" if d_lo < d_hi else "hi"

    def mousePressEvent(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        y = ev.position().y()
        h = self._handle_at(y)
        if h is None:                                     # click elsewhere: move the nearer handle there
            d_lo, d_hi = abs(y - self._y_of(self.f_lo)), abs(y - self._y_of(self.f_hi))
            h = "lo" if d_lo < d_hi else "hi"
        self._drag = h
        self._move_to(y)

    def mouseMoveEvent(self, ev):
        y = ev.position().y()
        if self._drag:
            self._move_to(y)
        else:
            self.setCursor(Qt.CursorShape.SizeVerCursor if self._handle_at(y) else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, ev):
        if self._drag:
            self._drag = None
            self.rangeChanged.emit(*self.values())

    def mouseDoubleClickEvent(self, ev):
        self._drag = None
        self.reset_band()

    def _move_to(self, y: float):
        f = self._f_of(y)
        if self._drag == "lo":
            self.f_lo = min(f, self.f_hi)
        else:
            self.f_hi = max(f, self.f_lo)
        self.update()
        self.rangeChanged.emit(*self.values())
