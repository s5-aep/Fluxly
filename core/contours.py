"""Линии уровня на прямоугольной сетке. Строки идут снизу вверх."""

from __future__ import annotations
from threading import Event
from dataclasses import dataclass, field
import math
import numpy as np
from numba import njit


@dataclass
class Overlay:
    params: dict = field(default_factory=dict)
    potentials: list[tuple[float, np.ndarray]] = field(default_factory=list)
    slopes: list[tuple[float, np.ndarray]] = field(default_factory=list)
    probe_line: list[np.ndarray] = field(default_factory=list)
    probe_level: np.ndarray | None = None
    point: complex | None = None
    voltage: float | None = None


def numbers(text: str) -> list[float]:
    vals = [float(t) for t in text.replace(";", " ").replace(",", " ").split()]
    if not 1 <= len(vals) <= 48 or not all(map(math.isfinite, vals)):
        raise ValueError("Укажите от 1 до 48 конечных значений через пробел.")
    return sorted(set(vals))


@njit(cache=True, nogil=True)
def segments(z: np.ndarray, x: np.ndarray, y: np.ndarray, level: float, limit: int) -> np.ndarray:
    """Marching Squares с разрешением седловых ячеек по билинейному интерполянту."""
    out = np.empty((min(limit, 2 * z.size), 2), np.complex128)
    cuts = np.empty(4, np.complex128)
    n = 0
    for j in range(len(y) - 1):
        for i in range(len(x) - 1):
            a, b = z[j, i] - level, z[j, i + 1] - level
            c, d = z[j + 1, i + 1] - level, z[j + 1, i] - level
            if not math.isfinite(a + b + c + d):
                continue
            if min(a, b, c, d) >= 0 or max(a, b, c, d) < 0:
                continue
            vals = (a, b, c, d)
            corners = (
                complex(x[i], y[j]),
                complex(x[i + 1], y[j]),
                complex(x[i + 1], y[j + 1]),
                complex(x[i], y[j + 1]),
            )
            count = 0
            for k in range(4):
                m = (k + 1) % 4
                if (vals[k] < 0) != (vals[m] < 0):
                    t = vals[k] / (vals[k] - vals[m])
                    cuts[count] = corners[k] + t * (corners[m] - corners[k])
                    count += 1
            if count == 4 and a * c < b * d:
                cuts[1], cuts[3] = cuts[3], cuts[1]
            for k in range(0, count, 2):
                if cuts[k] != cuts[k + 1]:
                    if n >= limit:
                        raise ValueError("Слишком много сегментов. Уменьшите число уровней.")
                    out[n, 0], out[n, 1] = cuts[k], cuts[k + 1]
                    n += 1
    return out[:n].copy()


def probe_contour(z: np.ndarray, x: np.ndarray, y: np.ndarray, point: complex) -> tuple:
    """Вставляем узел в билинейную сетку, затем обходим связный контур."""
    for axis, pos in enumerate((point.real, point.imag)):
        coords = y if axis else x
        idx = int(np.searchsorted(coords, pos))
        if idx < len(coords) and coords[idx] == pos:
            continue
        if not 0 < idx < len(coords):
            return None, None
        t = (pos - coords[idx - 1]) / (coords[idx] - coords[idx - 1])
        data = z if axis else z.T
        row = data[idx - 1] * (1 - t) + data[idx] * t
        z = np.insert(z, idx, row, axis=1 - axis)
        if axis:
            y = np.insert(y, idx, pos)
        else:
            x = np.insert(x, idx, pos)
    level = float(z[np.searchsorted(y, point.imag), np.searchsorted(x, point.real)])
    if not math.isfinite(level):
        return None, None
    edges = segments(z, x, y, level, 60000)
    tol = max(np.ptp(x), np.ptp(y)) * 1e-10

    def key(v: complex) -> tuple[int, int]:
        return round(v.real / tol), round(v.imag / tol)

    graph: dict = {}
    for i, pair in enumerate(edges):
        for v in pair:
            graph.setdefault(key(v), []).append(i)
    stack = [key(point)]
    seen: set[int] = set()
    while stack:
        for i in graph.pop(stack.pop(), []):
            if i not in seen:
                seen.add(i)
                stack.extend(map(key, edges[i]))
    return level, edges[list(seen)]


def contours(
    p,
    x: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    scale: tuple,
    vectors: tuple | None,
    stop: Event,
    previous: Overlay | None = None,
) -> Overlay:
    result = Overlay()
    budget = 180000
    result.params = {
        "phi": (p.level_count, p.volts),
        "iso": (p.angle_step, p.angles, p.line_density),
        "lines": p.line_density,
    }
    if not p.equip:
        result.params.pop("phi")
    if not p.iso:
        result.params.pop("iso")
    if not p.lines:
        result.params.pop("lines")
    if p.equip and previous and previous.params.get("phi") == result.params["phi"]:
        result.potentials = previous.potentials
        budget -= sum(len(edges) for _, edges in result.potentials)
    elif p.equip:
        levels = numbers(p.volts) if p.volts.strip() else np.linspace(*scale, int(p.level_count) + 2)[1:-1]
        for level in levels:
            if stop.is_set():
                raise InterruptedError
            if abs(level) < 1e-13 * max(map(abs, scale)) and not p.volts.strip():
                level = 0.0
            edges = segments(v, x, y, level, budget)
            budget -= len(edges)
            if len(edges):
                result.potentials.append((level, edges))
    if p.iso and previous and previous.params.get("iso") == result.params["iso"]:
        result.slopes = previous.slopes
    elif p.iso:
        xs, ys, ex, ey = vectors
        mag = np.hypot(ex, ey)
        angles = numbers(p.angles) if p.angles.strip() else np.arange(0.0, 180.0, p.angle_step)
        for angle in sorted(set(a % 180 for a in angles)):
            if stop.is_set():
                raise InterruptedError
            r = math.radians(angle)
            with np.errstate(all="ignore"):
                value = (ey * math.cos(r) - ex * math.sin(r)) / mag
            value[(mag == 0) | ~np.isfinite(mag)] = np.nan
            value[np.abs(value) < 1e-14] = 0
            edges = segments(value, xs, ys, 0.0, budget)
            # Убираем ложные переходы через смену знака поля и нулевые узлы.
            if len(edges):
                mid = edges.mean(axis=1)
                i = np.clip(np.searchsorted(xs, mid.real) - 1, 0, len(xs) - 2)
                j = np.clip(np.searchsorted(ys, mid.imag) - 1, 0, len(ys) - 2)
                with np.errstate(all="ignore"):
                    parallel = (ex * math.cos(r) + ey * math.sin(r)) / mag
                q = np.stack([parallel[j, i], parallel[j + 1, i], parallel[j, i + 1], parallel[j + 1, i + 1]])
                edges = edges[(q.min(0) > 0) | (q.max(0) < 0)]
            budget -= len(edges)
            if len(edges):
                result.slopes.append((angle, edges))
    if p.probe:
        result.point = complex(*p.probe)
        result.voltage, result.probe_level = probe_contour(v, x, y, result.point)
    return result
