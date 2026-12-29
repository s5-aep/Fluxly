from __future__ import annotations
from typing import Any
import numpy as np
from core.settings import get_settings, DiscretizationSettings
from core.geometry.types import Array, _Geometry, _empty
from core.geometry.sampling import _sample, _settings_key
from core.geometry.discretization import _line
from core.geometry.mesh import _mesh


def _eval_cubic_local(
    t: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    u = 1.0 - t
    u2 = u * u
    t2 = t * t
    w0 = u2 * u
    w1 = 3.0 * u2 * t
    w2 = 3.0 * u * t2
    w3 = t2 * t
    x = w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0]
    y = w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1]
    return x, y


def _bezier(obj: Any, step: float, closed: bool) -> _Geometry:
    """Сегмент пересчитываем только при изменении его управляющих точек или точности."""
    d: DiscretizationSettings = get_settings().discretization
    n: int = len(obj.nodes)
    count: int = n if closed or getattr(obj, "closed", False) else n - 1
    if n < 2 or 2 * count + 1 > d.max_geometry_points:
        return _empty("Недостаточно узлов или превышен лимит точек Безье", sampling=n >= 2)
    budget: int = 1 + (d.max_geometry_points - 1) // count
    for idx in list(obj._seg_cache):
        if idx >= count:
            del obj._seg_cache[idx]
    xs: list[Array] = []
    ys: list[Array] = []
    sampling: bool = False
    for idx in range(count):
        u, v = obj.nodes[idx], obj.nodes[(idx + 1) % n]
        p0, p3 = tuple(map(float, u["pos"])), tuple(map(float, v["pos"]))
        p1 = tuple(a + float(b) for a, b in zip(p0, u["handle_out"]))
        p2 = tuple(a + float(b) for a, b in zip(p3, v["handle_in"]))
        key: tuple[Any, ...] = (p0, p1, p2, p3, step, budget, _settings_key(closed, "bezier"))
        cached = obj._seg_cache.get(idx)
        if cached is None or cached[0] != key:

            def evaluate(t: Array) -> tuple[Array, Array]:
                return _eval_cubic_local(t, p0, p1, p2, p3)

            (x, y, _), hit, gaps = _sample(
                evaluate,
                lambda a, b: np.isfinite(a) & np.isfinite(b),
                0.0,
                1.0,
                step,
                d.rough_bezier_points,
                budget,
                closed,
                True,
            )
            if gaps or not len(x):
                raise ValueError("Некорректный сегмент Безье")
            obj._seg_cache[idx] = (key, x, y, hit)
        _, x, y, hit = obj._seg_cache[idx]
        sampling |= hit
        xs.append(x[1:] if idx else x)
        ys.append(y[1:] if idx else y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    return _mesh(x, y, step, sampling) if closed else _line(x, y, step, sampling=sampling)
