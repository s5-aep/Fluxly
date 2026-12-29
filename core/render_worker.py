"""Вычисление поля полосами. Старый запрос можно отменить между полосами."""

from __future__ import annotations
from time import perf_counter
from threading import Event
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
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
        self.stop: Event = Event()

    def run(self) -> None:
        try:
            t: float = perf_counter()
            nx: int = int(np.ceil(self.width / self.step)) + 1
            ny: int = int(np.ceil(self.height / self.step)) + 1
            x: np.ndarray = np.linspace(-self.width / 2, self.width / 2, nx)
            y: np.ndarray = np.linspace(self.height / 2, -self.height / 2, ny)
            v = self.engine.calculate_potential(self.scene, x, y, self.stop)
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
            self.result.emit(self.version, (image, v, self.scene, scale, perf_counter() - t, self.draft))
        except InterruptedError:
            return
        except Exception as exc:
            self.failed.emit(self.version, str(exc))
