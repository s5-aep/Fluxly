"""Электростатика в вакууме. Координаты в метрах, заряды в Кл.

Пример:
    from core.physics_engine import PhysicsEngine
    engine = PhysicsEngine()
    result = engine.calculate_field(objects, 1.0, 2.0)
    print(float(result.potential), float(result.ex), float(result.ey))
    grid = engine.calculate_grid(objects, np.linspace(-5, 5, 101),
                                 np.linspace(-4, 4, 81), max_dl=0.05)
    # grid.ex[j, i] соответствует точке (x_axis[i], y_axis[j]).
"""

from dataclasses import dataclass
import math
from typing import Iterable, Optional

import numpy as np
from numba import njit, prange
from numpy.typing import ArrayLike

from .field_cache import FieldCache
from .settings import get_settings
from hashlib import blake2b
from copy import copy
from threading import Event
from .constants import K_COULOMB
from .objects import ChargeObject, AnalyticSource


@dataclass(frozen=True)
class FieldResult:
    """Все массивы повторяют форму точек наблюдения. Для одной точки форма ()."""

    potential: np.ndarray  # В
    grad_x: np.ndarray  # В/м
    grad_y: np.ndarray  # В/м
    ex: np.ndarray  # В/м
    ey: np.ndarray  # В/м
    magnitude: np.ndarray  # В/м
    valid_mask: np.ndarray
    warnings: tuple[str, ...]


def _sum_sources(
    x: np.ndarray,
    y: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    dq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Потенциал и его аналитические производные по координатам наблюдателя."""
    n: int = x.size
    phi: np.ndarray = np.empty(n, dtype=np.float64)
    gx: np.ndarray = np.empty(n, dtype=np.float64)
    gy: np.ndarray = np.empty(n, dtype=np.float64)
    # Каждая точка независима. Матрицу всех пар точка–заряд не создаём.
    for i in prange(n):
        value: float = 0.0
        dx_sum: float = 0.0
        dy_sum: float = 0.0
        for j in range(dq.size):
            dx: float = x[i] - sx[j]
            dy: float = y[i] - sy[j]
            r2: float = dx * dx + dy * dy
            if r2 == 0.0:
                # Поле точечной модели в самом источнике не определено.
                value = dx_sum = dy_sum = np.nan
                break
            term: float = dq[j] / math.sqrt(r2)
            value += term
            factor: float = term / r2
            dx_sum -= factor * dx
            dy_sum -= factor * dy
        phi[i] = K_COULOMB * value
        gx[i] = K_COULOMB * dx_sum
        gy[i] = K_COULOMB * dy_sum
    return phi, gx, gy


# Для малых задач затраты на запуск параллельного цикла избыточны.
_serial = njit(cache=True, nogil=True)(_sum_sources)
_parallel = njit(cache=True, nogil=True, parallel=True)(_sum_sources)


@njit(cache=True, nogil=True)
def _potential(x: np.ndarray, y: np.ndarray, sx: np.ndarray, sy: np.ndarray, q: np.ndarray) -> np.ndarray:
    out = np.empty(x.size)
    for i in range(x.size):
        value = 0.0
        for j in range(q.size):
            dx = x[i] - sx[j]
            dy = y[i] - sy[j]
            r2 = dx * dx + dy * dy
            if r2 == 0.0:
                value = np.nan
                break
            value += q[j] / math.sqrt(r2)
        out[i] = K_COULOMB * value
    return out


@dataclass(frozen=True)
class Source:
    owner: int
    signature: tuple
    data: tuple
    analytic: Optional[AnalyticSource] = None


@dataclass(frozen=True)
class Scene:
    sources: tuple[Source, ...]
    draft: bool
    moving: Optional[int]
    epoch: int


class PhysicsEngine:
    """Снимки сцены для интерактивного расчёта и независимый расчёт произвольных точек."""

    def __init__(self) -> None:
        self.cache = FieldCache()

    def snapshot(
        self,
        items: Iterable[tuple[ChargeObject, float]],
        draft: bool,
        moving: Optional[ChargeObject] = None,
    ) -> Scene:
        sources: list[Source] = []
        for obj, h in items:
            if isinstance(obj, AnalyticSource):
                if obj.is_valid:
                    sources.append(Source(id(obj), tuple(obj.to_dict().items()), (), copy(obj)))
                continue
            x, y, q = obj.get_elements(h)
            if not len(q):
                continue
            use = q != 0
            data = (x[use], y[use], q[use])
            fingerprint = blake2b(digest_size=24)
            for a in data:
                a.setflags(write=False)
                fingerprint.update(a)
            sources.append(Source(id(obj), (fingerprint.digest(),), data))
        epoch = self.cache.begin(
            {src.owner for src in sources}, get_settings().performance, moving is not None
        )
        return Scene(tuple(sources), draft, id(moving) if moving is not None else None, epoch)

    def calculate_point(self, scene: Scene, x: float, y: float) -> np.ndarray:
        a, b = np.array([x], float), np.array([y], float)
        result = np.zeros((3, 1))
        for src in scene.sources:
            if src.analytic is not None:
                result += np.asarray(src.analytic.contribution(a, b))
            else:
                v, gx, gy = _serial(a, b, *src.data)
                result[0] += v
                result[1] -= gx
                result[2] -= gy
        return result

    @staticmethod
    def _grid_signature(x: np.ndarray, y: np.ndarray) -> tuple:
        return tuple(
            (a.shape, a.dtype.str, blake2b(a.tobytes(), digest_size=16).digest()) for a in (x, y)
        )

    def calculate_potential(
        self, scene: Scene, x: np.ndarray, y: np.ndarray, stop: Optional[Event] = None
    ) -> np.ndarray:
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        grid = self._grid_signature(x, y)
        return self._sum_grid(scene, "phi", grid, x, y, stop)[0].reshape(len(y), len(x))

    def line_grid(self, scene: Scene, x: np.ndarray, y: np.ndarray, stop: Event) -> np.ndarray:
        # Отдельный ключ защищает кэш стрелок при построении линий.
        return self._sum_grid(scene, "lines", self._grid_signature(x, y), x, y, stop)

    def calculate_vectors(self, scene: Scene, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        grid = self._grid_signature(x, y)
        if len(x) != len(y):
            raise ValueError("Ожидались пары координат")
        return self._sum_grid(scene, "E", grid, x, y, None)

    def _sum_grid(
        self, scene: Scene, kind: str, grid: tuple, x: np.ndarray, y: np.ndarray, stop: Optional[Event]
    ) -> np.ndarray:
        """Карта использует равномерные оси, стрелки используют пары координат."""
        phi = kind == "phi"
        shape = (1, len(x) * len(y)) if phi else (2, len(x))

        def contribution(src: Source) -> np.ndarray:
            key = (src.owner, kind)
            sig = (grid, src.signature)
            saved = self.cache.read(scene.draft, key, sig)
            if saved is not None:
                return saved
            out = np.empty(shape)
            count = 0 if src.analytic else len(src.data[2])
            chunk = max(8, min(65536, 3000000 // max(1, count)))
            for start in range(0, shape[1], chunk):
                if stop is not None and stop.is_set():
                    raise InterruptedError
                sl = slice(start, min(start + chunk, shape[1]))
                if phi:
                    ids = np.arange(sl.start, sl.stop)
                    a, b = x[ids % len(x)], y[ids // len(x)]
                else:
                    a, b = x[sl], y[sl]
                if src.analytic:
                    v, ex, ey = src.analytic.contribution(a, b)
                    if phi:
                        out[0, sl] = v
                    else:
                        out[:, sl] = ex, ey
                elif phi:
                    out[0, sl] = _potential(a, b, *src.data)
                else:
                    _, gx, gy = _serial(a, b, *src.data)
                    out[:, sl] = -gx, -gy
            self.cache.write(scene.epoch, scene.draft, key, sig, out)
            return out

        static = tuple(s for s in scene.sources if s.owner != scene.moving)
        sig = (grid, tuple((s.owner, s.signature) for s in static))
        aggregate = scene.moving is not None and len(static) > 1
        key = (None, kind)
        total = self.cache.read(scene.draft, key, sig) if aggregate else None
        if total is None:
            total = np.zeros(shape)
            for src in static:
                if stop is not None and stop.is_set():
                    raise InterruptedError
                total += contribution(src)
            if aggregate:
                self.cache.write(scene.epoch, scene.draft, key, sig, total)
        for src in scene.sources:
            if src.owner == scene.moving:
                return total + contribution(src)
        return total

    def calculate_field(
        self,
        objects: Iterable[ChargeObject],
        x: ArrayLike,
        y: ArrayLike,
        max_dl: Optional[float] = None,
    ) -> FieldResult:
        """Считает поле в точке, наборе пар координат или на сетке NumPy.

        Невалидные объекты пропускаются с предупреждением. При совпадении
        с ненулевым элементом получаем NaN и valid_mask=False. Вблизи
        распределённых источников точность зависит от шага разбиения.
        """
        if max_dl is not None and (not math.isfinite(max_dl) or max_dl <= 0):
            raise ValueError("Шаг разбиения должен быть конечным и положительным")
        xx, yy = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if not (np.isfinite(xx).all() and np.isfinite(yy).all()):
            raise ValueError("Координаты наблюдения должны быть конечными")

        parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        messages: list[str] = []
        exact: list[AnalyticSource] = []
        for obj in objects:
            if isinstance(obj, AnalyticSource):
                if obj.is_valid:
                    exact.append(obj)
                else:
                    messages.append(f"{obj.name}: {obj.error_message}")
                continue
            sx, sy, dq = obj.get_elements(max_dl)
            if not dq.size:
                messages.append(f"{obj.name}: {obj.error_message or 'нет элементов'}")
                continue
            if obj.has_invalid_density:
                messages.append(f"{obj.name}: часть значений плотности не определена")
            if obj.is_truncated:
                messages.append(f"{obj.name}: достигнут предел уточнения или разбиения")
            active: np.ndarray = dq != 0.0
            if active.any():
                parts.append((sx[active], sy[active], dq[active]))

        if parts:
            xs, ys, charges = (np.concatenate(column) for column in zip(*parts))
            kernel = _parallel if xx.size >= 256 and xx.size * charges.size >= 2_000_000 else _serial
            potential, grad_x, grad_y = (
                arr.reshape(xx.shape) for arr in kernel(xx.ravel(), yy.ravel(), xs, ys, charges)
            )
        else:
            potential, grad_x, grad_y = (np.zeros(xx.shape, dtype=float) for _ in range(3))

        for source in exact:
            v, fx, fy = source.contribution(xx, yy)
            potential += v
            grad_x -= fx
            grad_y -= fy

        # Напряжённость равна отрицательному градиенту потенциала.
        ex: np.ndarray = np.asarray(-grad_x)
        ey: np.ndarray = np.asarray(-grad_y)
        magnitude: np.ndarray = np.asarray(np.hypot(ex, ey))
        valid: np.ndarray = np.asarray(np.isfinite(potential) & np.isfinite(magnitude))
        return FieldResult(potential, grad_x, grad_y, ex, ey, magnitude, valid, tuple(messages))

    def calculate_grid(
        self,
        objects: Iterable[ChargeObject],
        x_axis: ArrayLike,
        y_axis: ArrayLike,
        max_dl: Optional[float] = None,
    ) -> FieldResult:
        """Строит прямоугольную сетку по двум одномерным массивам координат."""
        xs: np.ndarray = np.asarray(x_axis, dtype=float)
        ys: np.ndarray = np.asarray(y_axis, dtype=float)
        if xs.ndim != 1 or ys.ndim != 1 or not xs.size or not ys.size:
            raise ValueError("Оси сетки должны быть непустыми одномерными массивами")
        return self.calculate_field(objects, xs[None, :], ys[:, None], max_dl)
