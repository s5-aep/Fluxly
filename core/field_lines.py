"""Силовые линии в мировых координатах. Направление обхода совпадает с E."""

from __future__ import annotations

from threading import Event
import numpy as np


from numba import njit


@njit(cache=True, nogil=True)
def direction(z: complex, unit: np.ndarray, width: float, height: float, dx: float, dy: float) -> complex:
    ny, nx = unit.shape
    x = (z.real + width / 2) / dx
    y = (z.imag + height / 2) / dy
    if not (0 <= x < nx - 1 and 0 <= y < ny - 1):
        return 0j
    i, j = int(x), int(y)
    a, b = x - i, y - j
    u, v = unit[j], unit[j + 1]
    d = (1 - b) * ((1 - a) * u[i] + a * u[i + 1]) + b * ((1 - a) * v[i] + a * v[i + 1])
    return d / abs(d) if abs(d) > 0.35 else 0j


@njit(cache=True, nogil=True)
def branch(z: complex, h: float, unit: np.ndarray, width: float, height: float) -> np.ndarray:
    ny, nx = unit.shape
    dx, dy = width / (nx - 1), height / (ny - 1)
    points = np.empty(6 * max(nx, ny), np.complex128)
    count = 0
    previous = 0j
    for n in range(6 * max(nx, ny)):
        a = direction(z, unit, width, height, dx, dy)
        if not a or (a * previous.conjugate()).real < 0:
            break
        b = direction(z + h * a / 2, unit, width, height, dx, dy)
        c = direction(z + h * b / 2, unit, width, height, dx, dy)
        d = direction(z + h * c, unit, width, height, dx, dy)
        if not b or not c or not d or (a * d.conjugate()).real < 0.3:
            break
        z += h * (a + 2 * b + 2 * c + d) / 6
        if not direction(z, unit, width, height, dx, dy):
            break
        points[count] = z
        count += 1
        previous = d
    return points[:count]


def through(unit: np.ndarray, seed: complex, step: float, width: float, height: float) -> np.ndarray:
    return np.concatenate(
        (branch(seed, -step, unit, width, height)[::-1], [seed], branch(seed, step, unit, width, height))
    )


def trace(
    ex: np.ndarray,
    ey: np.ndarray,
    width: float,
    height: float,
    density: int,
    stop: Event,
    seed_only: complex | None = None,
) -> list[np.ndarray]:
    """Узлы сетки идут слева направо и снизу вверх. Шаг RK4 меньше ячейки."""
    ny, nx = ex.shape
    dx, dy = width / (nx - 1), height / (ny - 1)
    step: float = min(dx, dy) * 0.48
    gap: float = max(width, height) / density
    with np.errstate(all="ignore"):
        magnitude = np.hypot(ex, ey)
        unit = np.where(np.isfinite(magnitude) & (magnitude > 0), ex / magnitude + 1j * (ey / magnitude), 0j)
    if seed_only is not None:
        return [through(unit, seed_only, step, width, height)]

    def cell(z: complex) -> tuple[int, int]:
        return round(z.real * 2 / gap), round(z.imag * 2 / gap)

    occupied: set[tuple[int, int]] = set()

    cols, rows = max(1, round(width / gap)), max(1, round(height / gap))
    cols, rows = cols | 1, rows | 1
    seeds = [
        complex(width * ((i + 0.5) / cols - 0.5), height * ((j + 0.5) / rows - 0.5))
        for i in range(cols)
        for j in range(rows)
    ]
    lines: list[np.ndarray] = []
    for seed in sorted(seeds, key=abs):
        if stop.is_set():
            raise InterruptedError
        i, j = cell(seed)
        if any((i + u, j + v) in occupied for u, v in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))):
            continue
        path = through(unit, seed, step, width, height)
        if len(path) >= 3 and len(path) * step > min(gap, min(width, height) / 2):
            cells = set(map(cell, path.tolist()))
            if len(cells - occupied) < 0.53 * len(cells):
                continue
            occupied.update(cells)
            lines.append(path)
    return lines
