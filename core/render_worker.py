"""Вычисление поля полосами. Старый запрос можно отменить между полосами."""

from __future__ import annotations
from time import perf_counter
from threading import Event
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
from .field_lines import trace
from .contours import contours
from .physics_engine import PhysicsEngine, Scene


class FieldWorker(QThread):
    result = Signal(int, object)
    failed = Signal(int, str)

    def __init__(
        self,
        version: int,
        width: float,
        height: float,
        h: float,
        scene: Scene,
        draft: bool,
        project,
        colors: dict,
        engine: PhysicsEngine,
        previous: tuple | None = None,
    ) -> None:
        super().__init__()
        self.version, self.width, self.height, self.step, self.scene, self.draft = (
            version,
            width,
            height,
            h,
            scene,
            draft,
        )
        self.project, self.colors, self.engine = project, colors, engine
        self.previous = previous
        self.stop: Event = Event()

    def run(self) -> None:
        try:
            t: float = perf_counter()
            nx: int = int(np.ceil(self.width / self.step)) + 1
            ny: int = int(np.ceil(self.height / self.step)) + 1
            x: np.ndarray = np.linspace(-self.width / 2, self.width / 2, nx)
            y: np.ndarray = np.linspace(self.height / 2, -self.height / 2, ny)
            old = self.previous
            if old and (
                old[1].shape != (ny, nx)
                or tuple(s.signature for s in old[2].sources)
                != tuple(s.signature for s in self.scene.sources)
            ):
                old = None
            v = old[1] if old else self.engine.calculate_potential(self.scene, x, y, self.stop)
            if self.stop.is_set():
                return
            finite: np.ndarray = np.isfinite(v)
            p = self.project
            limit = float(np.percentile(abs(v[finite]), p.percentile)) if finite.any() else 0.0
            limit = limit or 1.0
            scale = (-limit, limit) if p.auto else (p.phi_min, p.phi_max)
            z = np.clip(np.nan_to_num(v) / np.where(v < 0, -scale[0], scale[1]), -1, 1)
            if p.nonlinear:
                z = np.arcsinh(z * 5) / np.arcsinh(5)

            def color(k: str) -> np.ndarray:
                return np.array(tuple(bytes.fromhex(self.colors[k][1:])), dtype=float)

            base = color("Ноль / полотно")
            rgb = (
                base
                + np.maximum(z, 0)[..., None] * (color("Положительный φ") - base)
                + np.maximum(-z, 0)[..., None] * (color("Отрицательный φ") - base)
            )
            rgb[~finite] = base
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            image: QImage = QImage(rgb.data, nx, ny, nx * 3, QImage.Format_RGB888).copy()
            lines: list[np.ndarray] = []
            vectors = None
            previous = old[5] if old else None
            same_lines = previous and previous.params.get("lines") == p.line_density
            same_iso = previous and previous.params.get("iso") == (p.angle_step, p.angles, p.line_density)
            if p.lines and same_lines:
                lines = old[4]
            if (p.lines and not same_lines) or (p.iso and not same_iso) or p.probe:
                density = int(p.line_density)
                size = max(self.width, self.height)
                resolution = min(96, max(48, density * 3)) if self.draft else min(240, max(144, density * 6))

                def axis(length: float) -> np.ndarray:
                    return np.linspace(-length / 2, length / 2, max(3, round(resolution * length / size) + 1))

                xx, yy = np.meshgrid(axis(self.width), axis(self.height))
                ex, ey = self.engine.line_grid(self.scene, xx.ravel(), yy.ravel(), self.stop)
                ex, ey = ex.reshape(xx.shape), ey.reshape(xx.shape)
                vectors = xx[0], yy[:, 0], ex, ey
                if p.lines and not same_lines:
                    lines = trace(ex, ey, self.width, self.height, density, self.stop)
            overlay = contours(p, x, y[::-1], v[::-1], scale, vectors, self.stop, previous)
            if p.probe:
                phi, gx, gy = self.engine.calculate_point(self.scene, *p.probe)
                if not np.isfinite(phi[0]):
                    overlay.probe_level = None
                if np.isfinite(np.hypot(gx[0], gy[0])) and np.hypot(gx[0], gy[0]) > 0:
                    overlay.probe_line = trace(
                        ex, ey, self.width, self.height, density, self.stop, overlay.point
                    )
            if not self.stop.is_set():
                self.result.emit(
                    self.version,
                    (image, v, self.scene, scale, lines, overlay, perf_counter() - t, self.draft),
                )
        except InterruptedError:
            return
        except Exception as exc:
            self.failed.emit(self.version, str(exc))
