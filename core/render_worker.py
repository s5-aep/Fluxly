"""Вычисление поля полосами. Старый запрос можно отменить между полосами."""

from __future__ import annotations
from time import perf_counter
from threading import Event
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
from .physics_engine import _serial


class FieldWorker(QThread):
    result = Signal(int, object)
    failed = Signal(int, str)

    def __init__(
        self,
        version: int,
        width: float,
        height: float,
        h: float,
        parts: list[tuple[np.ndarray, ...]],
        draft: bool,
        project,
        colors: dict,
        exact: list,
    ) -> None:
        super().__init__()
        self.version, self.width, self.height, self.step, self.parts, self.draft = (
            version,
            width,
            height,
            h,
            parts,
            draft,
        )
        self.project, self.colors, self.exact = project, colors, exact
        self.stop: Event = Event()

    def run(self) -> None:
        try:
            t: float = perf_counter()
            nx: int = int(np.ceil(self.width / self.step)) + 1
            ny: int = int(np.ceil(self.height / self.step)) + 1
            x: np.ndarray = np.linspace(-self.width / 2, self.width / 2, nx)
            y: np.ndarray = np.linspace(self.height / 2, -self.height / 2, ny)
            sx, sy, q = (
                (np.concatenate(a) for a in zip(*self.parts)) if self.parts else (np.empty(0),) * 3
            )
            use: np.ndarray = q != 0
            sx, sy, q = sx[use], sy[use], q[use]
            buf: np.ndarray = np.empty((3, ny * nx))
            chunk: int = max(8, min(65536, 3000000 // max(1, len(q))))
            for a in range(0, nx * ny, chunk):
                if self.stop.is_set():
                    return
                ids: np.ndarray = np.arange(a, min(nx * ny, a + chunk))
                buf[:, a : a + len(ids)] = _serial(x[ids % nx], y[ids // nx], sx, sy, q)
            v, gx, gy = buf.reshape(3, ny, nx)
            for source in self.exact:
                v0, ex, ey = source.contribution(x[None, :], y[:, None])
                v += v0
                gx -= ex
                gy -= ey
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
            self.result.emit(self.version, (image, -gx, -gy, scale, perf_counter() - t, self.draft))
        except Exception as exc:
            self.failed.emit(self.version, str(exc))
