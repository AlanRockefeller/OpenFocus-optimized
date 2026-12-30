"""Shared zoom and pan of the flip review viewer (no Qt types, unit-testable)."""
from typing import List

# Zoom ladder used by keys and the wheel, so 100/200/400/800 % are exact.
ZOOM_STEPS = (0.125, 1 / 6, 0.25, 1 / 3, 0.5, 2 / 3, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
MAX_ZOOM = 8.0
EPS = 1e-9


class ViewState:
    """Shared zoom/pan of all candidates.

    ``scale`` is screen pixels per image pixel; ``center`` is the image point
    at the middle of the viewport. In fit mode the scale follows the viewport.
    """

    def __init__(self, image_size=(1, 1), viewport=(1, 1)):
        self.image_w, self.image_h = (max(1, int(v)) for v in image_size)
        self.view_w, self.view_h = (max(1, int(v)) for v in viewport)
        self.fit = True
        self.scale = self.fit_scale()
        self.cx, self.cy = self.image_w / 2, self.image_h / 2

    # -- limits --
    def fit_scale(self) -> float:
        return min(MAX_ZOOM, self.view_w / self.image_w, self.view_h / self.image_h)

    def min_scale(self) -> float:
        return min(self.fit_scale(), 1.0)

    def steps(self) -> List[float]:
        """Zoom ladder from the minimum up to 800 %, including the fit scale."""
        low, fit = self.min_scale(), self.fit_scale()
        steps = [low] + [s for s in ZOOM_STEPS if s > low + EPS]
        if all(abs(fit - s) > EPS for s in steps):
            steps.append(fit)
        return sorted(steps)

    # -- updates --
    def set_image_size(self, width, height) -> None:
        self.image_w, self.image_h = max(1, int(width)), max(1, int(height))
        self.set_fit()

    def set_viewport(self, width, height) -> None:
        self.view_w, self.view_h = max(1, int(width)), max(1, int(height))
        if self.fit:
            self.set_fit()
        else:
            self.scale = max(self.min_scale(), self.scale)
            self._clamp()

    def set_fit(self) -> None:
        self.fit = True
        self.scale = self.fit_scale()
        self.cx, self.cy = self.image_w / 2, self.image_h / 2

    def zoom_to(self, scale: float, anchor=None) -> None:
        """Zoom keeping the image point under ``anchor`` (view coords) fixed."""
        scale = max(self.min_scale(), min(MAX_ZOOM, float(scale)))
        if anchor is None:
            anchor = (self.view_w / 2, self.view_h / 2)
        # The unsnapped mapping keeps repeated zooms free of drift.
        ix, iy = self.view_to_image(*anchor, exact=True)
        self.scale = scale
        self.fit = abs(scale - self.fit_scale()) < EPS
        if self.fit:
            self.set_fit()
            return
        self.cx = ix - (anchor[0] - self.view_w / 2) / scale
        self.cy = iy - (anchor[1] - self.view_h / 2) / scale
        self._clamp()

    def zoom_in(self, anchor=None) -> None:
        for step in self.steps():
            if step > self.scale + EPS:
                self.zoom_to(step, anchor)
                return

    def zoom_out(self, anchor=None) -> None:
        lower = [step for step in self.steps() if step < self.scale - EPS]
        if lower:
            self.zoom_to(lower[-1], anchor)

    def toggle_actual(self, anchor=None) -> None:
        """Fit <-> 100 %."""
        if abs(self.scale - 1.0) < EPS:
            self.set_fit()
        else:
            self.zoom_to(1.0, anchor)

    def pan(self, dx: float, dy: float) -> None:
        self.cx -= dx / self.scale
        self.cy -= dy / self.scale
        if not self.fit or self._overflows():
            self.fit = False
        self._clamp()

    def center_on(self, x: float, y: float) -> None:
        self.cx, self.cy = float(x), float(y)
        self.fit = False
        self._clamp()

    def _overflows(self) -> bool:
        return (self.image_w * self.scale > self.view_w + EPS
                or self.image_h * self.scale > self.view_h + EPS)

    def _clamp(self) -> None:
        for axis in ("x", "y"):
            size = self.image_w if axis == "x" else self.image_h
            view = self.view_w if axis == "x" else self.view_h
            half = view / 2 / self.scale
            value = self.cx if axis == "x" else self.cy
            value = size / 2 if size * self.scale <= view else max(half, min(size - half, value))
            if axis == "x":
                self.cx = value
            else:
                self.cy = value

    # -- mapping --
    def origin(self, exact: bool = False):
        """View position of image pixel (0, 0); whole pixels from 100 % up."""
        ox = self.view_w / 2 - self.cx * self.scale
        oy = self.view_h / 2 - self.cy * self.scale
        if self.scale >= 1.0 - EPS and not exact:
            ox, oy = round(ox), round(oy)
        return ox, oy

    def image_to_view(self, x: float, y: float):
        ox, oy = self.origin()
        return ox + x * self.scale, oy + y * self.scale

    def view_to_image(self, x: float, y: float, exact: bool = False):
        ox, oy = self.origin(exact)
        return (x - ox) / self.scale, (y - oy) / self.scale

    def visible_image_rect(self):
        """(x0, y0, x1, y1) of the image area on screen, clipped to the image."""
        x0, y0 = self.view_to_image(0, 0)
        x1, y1 = self.view_to_image(self.view_w, self.view_h)
        return (max(0.0, x0), max(0.0, y0), min(float(self.image_w), x1),
                min(float(self.image_h), y1))

    def percent(self) -> float:
        return self.scale * 100.0
