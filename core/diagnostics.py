from __future__ import annotations
import math
from typing import Any, Optional
import numpy as np
import sympy as sp
from core.geometry.types import Array, _Geometry
from core.expressions import parse_math_expression
from core.geometry.mesh import _points_in_polygon


def _poles(obj: Any, g: _Geometry, expr: str) -> list[tuple[float, float]]:
    """Ищем нули знаменателей на ветвях, а у фигуры также на сечениях ячеек.
    Это численная диагностика, не доказательство сходимости произвольного интеграла.
    """
    if g.trace is None:
        return []
    x, y, t = g.trace
    body = hasattr(obj, "sigma_expr")

    def variables(a: Array, b: Array, u: Optional[Array], s: Array) -> dict[str, Array]:
        values = {"x": a, "y": b}
        if body:
            angle = np.arctan2(b, a)
            values.update(r=np.hypot(a, b), phi=angle, theta=angle)
        else:
            values.update(s=s)
            if u is not None:
                values.update(t=u)
                if obj.mode == "polar":
                    values.update(r=np.hypot(a, b), phi=u, theta=u)
        return values

    arc = np.r_[0.0, np.cumsum(np.nan_to_num(np.hypot(np.diff(x), np.diff(y)), nan=0.0))]
    names = tuple(variables(x, y, t, arc))
    f = parse_math_expression(expr, names)
    parsed = getattr(f, "symbolic", None)
    if parsed is None:
        return []
    factors = [
        term.base
        for term in parsed.atoms(sp.Pow)
        if term.exp.is_number and term.exp.is_real and term.exp <= -1 and term.base.free_symbols
    ]
    factors.extend(sp.cos(term.args[0]) for term in parsed.atoms(sp.tan))
    if not factors:
        return []
    good = np.isfinite(x) & np.isfinite(y)
    i = np.flatnonzero(good[:-1] & good[1:])
    a, b = x[i], y[i]
    c, d = x[i + 1], y[i + 1]
    if body:
        radius = 0.5 * np.sqrt(g.weights)
        a, b = np.r_[a, g.x - radius, g.x], np.r_[b, g.y, g.y - radius]
        c, d = np.r_[c, g.x + radius, g.x], np.r_[d, g.y, g.y + radius]
    found: list[tuple[float, float]] = []
    for base in factors:
        if base.func == sp.Abs:
            base = base.args[0]
        den = sp.lambdify([sp.Symbol(n) for n in names], base, "numpy")

        def at(idx: Array, z: Array) -> dict[str, Array]:
            j = None if body else i[idx]
            u = None if t is None else t[j] + z * (t[j + 1] - t[j])
            path = z if body else arc[j] + z * (arc[j + 1] - arc[j])
            return variables(a[idx] + z * (c[idx] - a[idx]), b[idx] + z * (d[idx] - b[idx]), u, path)

        def value(idx: Array, z: Array) -> Array:
            return np.broadcast_to(np.asarray(den(**at(idx, z)), float), idx.shape)

        full = np.arange(len(a))
        start = value(full, np.zeros(len(a)))
        stop = value(full, np.ones(len(a)))
        hit = (start == 0) | (stop == 0) | (np.signbit(start) != np.signbit(stop))
        idx = np.flatnonzero(hit)[:128]
        # На гладкой кривой знаменатель может коснуться нуля без смены знака.
        # Ищем минимум модуля на исходной параметризации между соседними узлами.
        if t is not None and not body and not any(str(v) == "s" for v in base.free_symbols):
            vals = np.abs(np.broadcast_to(np.asarray(den(**variables(x, y, t, arc)), float), x.shape))
            midvals = vals[1:-1]
            candidates = (
                np.flatnonzero(
                    good[:-2]
                    & good[1:-1]
                    & good[2:]
                    & (midvals <= vals[:-2])
                    & (midvals <= vals[2:])
                    & ((midvals < vals[:-2]) | (midvals < vals[2:]))
                    & (midvals > 0)
                )[:128]
                + 1
            )
            if candidates.size:
                start_t, end_t = t[candidates - 1], t[candidates + 1]
                width = end_t - start_t
                ts, ss = t[good], arc[good]
                if ts[0] > ts[-1]:
                    ts, ss = ts[::-1], ss[::-1]

                def sample(z: Array) -> dict[str, Array]:
                    u = start_t + z * width
                    xx, yy = obj._eval_xy_local(u)
                    dist = np.interp(u, ts, ss)
                    return variables(xx, yy, u, dist)

                def magnitude(z: Array) -> Array:
                    return np.abs(np.broadcast_to(np.asarray(den(**sample(z)), float), z.shape))

                lo, hi = np.zeros_like(width), np.ones_like(width)
                for _ in range(65):
                    left = (2 * lo + hi) / 3
                    right = (lo + 2 * hi) / 3
                    choose = magnitude(left) < magnitude(right)
                    lo, hi = np.where(choose, lo, left), np.where(choose, right, hi)
                z0 = (lo + hi) * 0.5
                center = sample(z0)
                suspect = (
                    magnitude(z0) <= 1e-10 * np.maximum(vals[candidates - 1], vals[candidates + 1])
                ) & obj._local_filter_mask(center["x"], center["y"])
                growth = np.zeros_like(suspect)
                for sign in (-1, 1):
                    near = np.abs(f(**sample(z0 + sign * 1e-6)))
                    far = np.abs(f(**sample(z0 + sign * 1e-3)))
                    growth |= (
                        (z0 + sign * 1e-3 >= 0)
                        & (z0 + sign * 1e-3 <= 1)
                        & ((near > 650 * far) | ~np.isfinite(near))
                    )
                for k in np.flatnonzero(suspect & growth):
                    pt = (float(center["x"][k]), float(center["y"][k]))
                    if all(math.dist(pt, old) > 1e-5 for old in found):
                        found.append(pt)
                    if len(found) == 8:
                        return found
        if not len(idx):
            continue
        lo, hi = np.zeros(len(idx)), np.ones(len(idx))
        for _ in range(42):
            mid = (lo + hi) * 0.5
            v = value(idx, mid)
            left = (np.signbit(v) == np.signbit(start[idx])) & (v != 0)
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        root = np.where(start[idx] == 0, 0.0, np.where(stop[idx] == 0, 1.0, (lo + hi) / 2))
        center = at(idx, root)
        # При полюсе |ρ| растёт примерно как 1/расстояние или быстрее.
        bad = np.zeros(len(idx), bool)
        for side in (-1, 1):
            z = root + side * 1e-3
            near = np.abs(f(**at(idx, root + side * 1e-6)))
            far = np.abs(f(**at(idx, z)))
            bad |= (z >= 0) & (z <= 1) & ((near > far * 650) | ~np.isfinite(near))
        if body:
            bad &= _points_in_polygon(center["x"], center["y"], x, y) | (idx < len(i))
        for j in np.flatnonzero(bad):
            pt = (float(center["x"][j]), float(center["y"][j]))
            if all(math.dist(pt, old) > 1e-5 for old in found):
                found.append(pt)
            if len(found) == 8:
                return found
    return found
