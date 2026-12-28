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
_serial = njit(nogil=True)(_sum_sources)
_parallel = njit(nogil=True, parallel=True)(_sum_sources)


class PhysicsEngine:
    """Суперпозиция полей элементов в плоскости z = 0. Кэша результатов нет."""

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
