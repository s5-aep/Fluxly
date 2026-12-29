from __future__ import annotations
import math
import numpy as np
from numba import njit
from core.settings import get_settings, AppSettings, RefinementSettings
from core.geometry.types import Array, Triple, _Geometry, _empty


@njit(cache=True)
def _points_in_polygon(
    px: np.ndarray,
    py: np.ndarray,
    poly_x: np.ndarray,
    poly_y: np.ndarray,
) -> np.ndarray:
    """
    Векторизованный алгоритм Ray Casting (even-odd rule):
    определяет, какие точки (px, py) лежат внутри замкнутого многоугольника (poly_x, poly_y).
    """

    n_pts = len(px)
    n_verts = len(poly_x)
    inside = np.zeros(n_pts, dtype=np.bool_)
    if n_pts == 0 or n_verts < 3:
        return inside

    for p in range(n_pts):
        x = px[p]
        y = py[p]
        c = False
        j = n_verts - 1
        for i in range(n_verts):
            yi = poly_y[i]
            yj = poly_y[j]
            if (yi > y) != (yj > y):
                xi = poly_x[i]
                xj = poly_x[j]
                if x < xi + (y - yi) * (xj - xi) / (yj - yi):
                    c = not c
            j = i
        inside[p] = c
    return inside


@njit(cache=True)
def _classify(xs: Array, ys: Array, hx: float, hy: float, px: Array, py: Array) -> Array:
    """0 — снаружи, 1 — внутри, 2 — ребро пересекает внутренность ячейки.
    Для каждой горизонтальной полосы проверяем только подходящие рёбра.
    """
    out = np.zeros(len(xs), dtype=np.int8)
    if not len(xs):
        return out
    # Ограничиваем число полос для очень вытянутых сеток.
    bins = min(256, max(1, int(math.sqrt(len(xs)))))
    low = ys.min()
    scale = (ys.max() - low + 2 * hy) / bins
    head = np.full(bins, -1, dtype=np.int64)
    link = np.empty(len(xs), dtype=np.int64)
    ymin = np.full(bins, math.inf)
    ymax = np.full(bins, -math.inf)
    for k in range(len(xs)):
        band = min(bins - 1, int((ys[k] - low) / scale))
        link[k] = head[band]
        head[band] = k
        ymin[band] = min(ymin[band], ys[k] - hy)
        ymax[band] = max(ymax[band], ys[k] + hy)
    edges = np.empty(len(px) - 1, dtype=np.int64)
    for band in range(bins):
        k = head[band]
        if k < 0:
            continue
        count = 0
        for j in range(len(px) - 1):
            if max(py[j], py[j + 1]) >= ymin[band] and min(py[j], py[j + 1]) <= ymax[band]:
                edges[count] = j
                count += 1
        while k >= 0:
            x, y = xs[k], ys[k]
            inside = False
            for index in range(count):
                j = edges[index]
                ax, ay = px[j] - x, py[j] - y
                bx, by = px[j + 1] - x, py[j + 1] - y
                if (ay > 0) != (by > 0) and ax - ay * (bx - ax) / (by - ay) > 0:
                    inside = not inside
                if min(ay, by) >= hy or max(ay, by) <= -hy or min(ax, bx) >= hx or max(ax, bx) <= -hx:
                    continue
                # Проверка разделяющей оси по нормали к отрезку.
                if abs(ax * by - ay * bx) < hx * abs(by - ay) + hy * abs(bx - ax):
                    out[k] = 2
                    break
            if out[k] == 0 and inside:
                out[k] = 1
            k = link[k]
    return out


def _mesh(px: Array, py: Array, step: float, sampling: bool) -> _Geometry:
    """Итеративное дерево квадрантов. Уровень принимаем целиком для сохранения симметрии."""
    cfg: AppSettings = get_settings()
    r: RefinementSettings = cfg.refinement
    cap: int = cfg.discretization.max_body_cells
    if len(px) < 3 or not (np.isfinite(px).all() and np.isfinite(py).all()):
        return _empty("Некорректный контур", True, sampling)
    if math.hypot(px[0] - px[-1], py[0] - py[-1]) > r.closure_tolerance:
        return _empty("Контур не замкнут", True, sampling)
    px, py = np.r_[px, px[0]], np.r_[py, py[0]]
    width, height = float(np.ptp(px)), float(np.ptp(py))
    if min(width, height) <= 0.0 or not math.isfinite(width * height) or width * height == 0.0:
        return _empty("Вырожденная фигура", sampling=sampling)
    # Подбираем начальную сетку так, чтобы к последнему полному уровню
    # получить близкое к требуемому число ячеек и оставить резерв для границы.
    # Проверяем коллинеарность, не используя знаковую площадь:
    # у самопересекающейся восьмёрки она тоже может быть нулевой.
    u, v = (px - px[0]) / width, (py - py[0]) / height
    pivot: int = int(np.argmax(np.abs(u)))
    if np.max(np.abs(u[pivot] * v - v[pivot] * u)) <= 32 * np.finfo(float).eps:
        return _empty("Все точки контура лежат на одной прямой", sampling=sampling)
    target: float = max(step, math.sqrt(width * height / cap))
    cols: int = max(1, min(cap, math.ceil(width / target)))
    rows: int = max(1, min(cap // cols, math.ceil(height / target)))
    levels: int = max(0, int(math.log2(max(1, min(cols, rows) / 5))))
    divisor: int = 2**levels
    nx, ny = math.ceil(cols / divisor), math.ceil(rows / divisor)
    if nx * ny * divisor**2 > cap:
        nx, ny = max(1, cols // divisor), max(1, rows // divisor)
    hx, hy = width / (2 * nx), height / (2 * ny)
    x, y = np.meshgrid(px.min() + (2 * np.arange(nx) + 1) * hx, py.min() + (2 * np.arange(ny) + 1) * hy)
    x, y = x.ravel(), y.ravel()
    kind: Array = _classify(x, y, hx, hy, px, py)
    saved: list[Triple] = []
    used: int = 0
    effective: float = 0.0
    limited: bool = False

    def save(u: Array, v: Array, dx: float, dy: float) -> None:
        nonlocal used, effective
        if len(u):
            saved.append((u, v, np.full(len(u), 4 * dx * dy)))
            used += len(u)
            effective = max(effective, 2 * max(dx, dy))

    for depth in range(r.max_body_refinement_depth + 1):
        coarse: bool = 2 * max(hx, hy) > step * (1 + 1e-12)
        boundary: bool = 2 * max(hx, hy) > step / (2**r.boundary_extra_depth)
        refine: Array = ((kind == 1) & coarse) | ((kind == 2) & boundary)
        if not refine.any() or depth == r.max_body_refinement_depth:
            limited |= bool(refine.any())
            break
        u, v = x[refine], y[refine]
        xx: Array = (u[:, None] + hx * np.array([-0.5, 0.5, -0.5, 0.5])).ravel()
        yy: Array = (v[:, None] + hy * np.array([-0.5, -0.5, 0.5, 0.5])).ravel()
        children: Array = _classify(xx, yy, hx / 2, hy / 2, px, py)
        keep: Array = (kind == 1) & ~refine
        occupied: Array = children != 0
        if used + int(keep.sum()) + int(occupied.sum()) > cap:
            limited = True
            # Если весь уровень не помещается, углубляем только границу.
            border: Array = kind[refine] == 2
            if not border.any():
                break
            pick: Array = np.repeat(border, 4)
            keep = kind == 1
            occupied = (children != 0) & pick
            if used + int(keep.sum()) + int(occupied.sum()) > cap:
                break
        save(x[keep], y[keep], hx, hy)
        x, y, kind = xx[occupied], yy[occupied], children[occupied]
        hx, hy = hx / 2, hy / 2
    inside: Array = kind == 1
    edge: Array = kind == 2
    if edge.any():
        inside[edge] = _points_in_polygon(x[edge], y[edge], px, py)
    save(x[inside], y[inside], hx, hy)
    if not saved:
        return _empty(
            "Нулевая площадь или недостаточно ячеек внутри контура", sampling=sampling, limited=limited
        )
    xs, ys, w = (np.concatenate(seq) for seq in zip(*saved))
    return _Geometry(
        xs, ys, w, effective=effective, limited=limited, sampling=sampling, trace=(px, py, None)
    )
