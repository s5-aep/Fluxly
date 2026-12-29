from __future__ import annotations
from typing import Optional
import numpy as np
from core.settings import get_settings
from core.geometry.types import Array, _Geometry, _empty


def _line(
    x: Array,
    y: Array,
    step: float,
    p: Optional[Array] = None,
    sampling: bool = False,
    gaps: bool = False,
) -> _Geometry:
    """Сначала измеряем все ветви, затем выделяем каждой минимум один заряд."""
    cap: int = get_settings().discretization.max_curve_pieces
    valid: Array = np.isfinite(x) & np.isfinite(y)
    bounds: Array = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    parts: list[tuple[Array, Array, Array, Optional[Array]]] = []
    for start, end in bounds:
        u, v = x[start:end], y[start:end]
        dl: Array = np.hypot(np.diff(u), np.diff(v))
        if not np.any(dl > 0):
            continue
        take: Array = np.r_[True, dl > 0]
        parts.append(
            (
                np.r_[0.0, np.cumsum(dl[dl > 0])],
                u[take],
                v[take],
                None if p is None else p[start:end][take],
            )
        )
    gaps |= not valid.all() or len(parts) > 1
    if not parts:
        return _empty("Нет участков положительной длины", bool(gaps), sampling)
    if len(parts) > cap:
        return _empty("Лимит меньше числа непрерывных участков", True, sampling, True)
    lengths: Array = np.array([part[0][-1] for part in parts])
    if not np.isfinite(lengths.sum()):
        raise ValueError("Слишком большая длина кривой")
    counts: Array = np.maximum(1, np.minimum(cap + 1, np.ceil(lengths / step - 1e-12))).astype(np.int64)
    limited: bool = int(counts.sum()) > cap
    if limited:
        # Метод наибольших остатков с гарантией представления каждой ветви.
        quota: Array = lengths / lengths.sum() * (cap - len(parts))
        counts = 1 + np.floor(quota).astype(int)
        extra: int = cap - int(counts.sum())
        counts[np.argsort(-(quota - np.floor(quota)), kind="stable")[:extra]] += 1
    xs: list[Array] = []
    ys: list[Array] = []
    ps: list[Array] = []
    weights: list[Array] = []
    for (s, u, v, param), count in zip(parts, counts):
        edges: Array = np.linspace(0.0, s[-1], count + 1)
        mid: Array = (edges[1:] + edges[:-1]) * 0.5
        xs.append(np.interp(mid, s, u))
        ys.append(np.interp(mid, s, v))
        weights.append(np.diff(edges))
        if param is not None:
            ps.append(np.interp(mid, s, param))
    w: Array = np.concatenate(weights)
    return _Geometry(
        np.concatenate(xs),
        np.concatenate(ys),
        w,
        np.concatenate(ps) if ps else None,
        tuple(map(int, np.cumsum(counts))),
        float(w.max()),
        bool(gaps),
        limited,
        sampling,
        trace=(x, y, p),
    )
