from __future__ import annotations
import math
from typing import Any, Callable
import numpy as np
from core.settings import get_settings, AppSettings, DiscretizationSettings
from core.geometry.types import Array, Triple, _BrokenContour, _Geometry, _empty
from core.geometry.discretization import _line
from core.geometry.mesh import _mesh


def _sample(
    evaluate: Callable[[Array], tuple[Array, Array]],
    valid: Callable[[Array, Array], Array],
    start: float,
    stop: float,
    step: float,
    count: int,
    budget: int,
    body: bool = False,
    bezier: bool = False,
) -> tuple[Triple, bool, bool]:
    """Делим только активные интервалы. Дочерние интервалы наследуют глубину.
    Индексы концов в общем массиве позволяют повторно использовать середины.
    """
    cfg: AppSettings = get_settings()
    d, r = cfg.discretization, cfg.refinement
    n: int = min(count, budget)
    t: Array = np.empty(budget)
    x: Array = np.empty(budget)
    y: Array = np.empty(budget)
    ok: Array = np.zeros(budget, dtype=bool)
    t[:n] = np.linspace(start, stop, n)

    def fill(a: int, b: int) -> None:
        with np.errstate(all="ignore"):
            x[a:b], y[a:b] = evaluate(t[a:b])
            ok[a:b] = valid(x[a:b], y[a:b])

    def distance(i: Array, j: Array) -> Array:
        with np.errstate(all="ignore"):
            return np.hypot(x[i] - x[j], y[i] - y[j])

    fill(0, n)
    if body and not ok[:n].all():
        raise _BrokenContour("Контур содержит нечисловые координаты или выходит за границы")
    missing: bool = not bool((np.isfinite(x[:n]) & np.isfinite(y[:n])).all())
    left: Array = np.arange(n - 1)
    right: Array = left + 1
    lengths: Array = distance(left, right)
    lengths = np.where(ok[left] & ok[right], lengths, 0.0)
    estimate: float = float(lengths.sum())
    if body and ok[:n].any():
        # Не строим десятки тысяч вершин для сетки, которая гораздо грубее.
        area_box: float = float(np.ptp(x[:n]) * np.ptp(y[:n]))
        step = max(step, 0.25 * math.sqrt(area_box / d.max_body_cells))

    # Пакеты отложенных участков просматриваем только при снижении рабочего шага.
    active: list[tuple[Array, Array, int, Array]] = [(left, right, 0, np.zeros(n - 1, dtype=int))]
    deferred: list[tuple[float, Array, Array, int, Array]] = []
    finished: list[tuple[Array, Array]] = []
    gaps: bool = missing
    limited: bool = False
    while active:
        new: list[tuple[Array, Array, int, Array]] = []
        h: float = step if body else max(step, estimate / d.max_curve_pieces)
        for i, j, depth, streak in active:
            mid: Array = t[i] * 0.5 + t[j] * 0.5
            can: Array = (mid != t[i]) & (mid != t[j]) & (depth < r.max_refinement_depth)
            ids: Array = np.flatnonzero(can)
            if len(ids) > budget - n:
                # Сначала исследуем возможные скачки.
                ids = ids[np.argsort(-streak[ids], kind="stable")[: budget - n]]
            skip: Array = np.ones(len(i), dtype=bool)
            skip[ids] = False
            if skip.any():
                limited = True
                suspect: Array = (streak >= 2) | (distance(i, j) > r.max_jump_meters)
                reject: Array = skip & (~ok[i] | ~ok[j] | (suspect & (not bezier)))
                gaps |= bool((reject & suspect).any())
                keep: Array = skip & ~reject
                finished.append((i[keep], j[keep]))
            if not len(ids):
                continue
            i, j, streak = i[ids], j[ids], streak[ids]
            k: Array = np.arange(n, n + len(i))
            t[k] = mid[ids]
            fill(n, n + len(i))
            n += len(i)
            if body and not ok[k].all():
                raise _BrokenContour("Контур выходит за границы или содержит разрыв")
            a, b = np.concatenate((i, k)), np.concatenate((k, j))
            mask: Array = ok[a] & ok[b]
            dl: Array = np.where(mask, distance(a, b), 0.0)
            old: Array = np.where(ok[i] & ok[j], distance(i, j), 0.0)
            half: Array = dl[: len(i)] + dl[len(i) :]
            estimate += float((half - old).sum())
            bend: Array = np.tile((half - old) > r.curvature_tolerance * half, 2)
            # У скачка одно дочернее расстояние почти не убывает.
            slow: Array = (dl > 0.88 * np.tile(half, 2)) & (dl > max(1e-12, min(step * 0.02, 1e-5)))
            history: Array = (
                np.where(slow, np.tile(streak, 2) + 1, 0) if not bezier else np.zeros(len(a), dtype=int)
            )
            edge: Array = ok[a] ^ ok[b]
            outside: Array = ~ok[a] & ~ok[b]
            gaps |= bool((~np.isfinite(x[k]) | ~np.isfinite(y[k])).any())
            # Приближаемся к границе допустимой области с обеих сторон.
            refine: Array = (~outside) & (
                edge | bend | (dl > h) | (history > 0) | (dl > r.max_jump_meters)
            )
            hold: Array = mask & ~refine & (dl > step)
            done: Array = mask & ~refine & ~hold
            if done.any():
                finished.append((a[done], b[done]))
            if hold.any():
                deferred.append((float(dl[hold].max()), a[hold], b[hold], depth + 1, dl[hold]))
            if refine.any():
                new.append((a[refine], b[refine], depth + 1, history[refine]))
        h = step if body else max(step, estimate / d.max_curve_pieces)
        pending: list[tuple[float, Array, Array, int, Array]] = []
        for peak, a, b, level, dl in deferred:
            if peak <= h:
                pending.append((peak, a, b, level, dl))
                continue
            take: Array = dl > h
            new.append((a[take], b[take], level, np.zeros(int(take.sum()), dtype=int)))
            if (~take).any():
                pending.append((float(dl[~take].max()), a[~take], b[~take], level, dl[~take]))
        deferred = pending
        active = new
    finished.extend((a, b) for _, a, b, _, _ in deferred)
    if not finished:
        return (np.empty(0),) * 3, limited, True
    a, b = (np.concatenate(seq) for seq in zip(*finished))
    order: Array = np.argsort(t[a] if stop > start else -t[a])
    a, b = a[order], b[order]
    # Разделитель NaN не попадёт в итоговые координаты зарядов.
    cuts: Array = np.flatnonzero(b[:-1] != a[1:]) + 1
    idx: Array = np.r_[a, b[-1:]]
    if len(cuts):
        idx = np.insert(idx, cuts, b[cuts - 1])

    def gather(v: Array) -> Array:
        return np.insert(v[idx], cuts + 1 + np.arange(len(cuts)), np.nan) if len(cuts) else v[idx]

    return (gather(x), gather(y), gather(t)), limited, gaps or bool(len(cuts))


def _settings_key(body: bool, kind: str) -> tuple[Any, ...]:
    """Настройки отображения не влияют на кэш геометрии."""
    cfg: AppSettings = get_settings()
    d, r = cfg.discretization, cfg.refinement
    key: tuple[Any, ...] = (
        (d.max_body_cells, r.max_body_refinement_depth, r.boundary_extra_depth, r.closure_tolerance)
        if body
        else (d.max_curve_pieces,)
    )
    if kind != "free":
        key += (
            d.max_geometry_points,
            r.max_refinement_depth,
            r.curvature_tolerance,
            r.max_jump_meters,
            d.rough_formula_points if kind == "formula" else d.rough_bezier_points,
        )
    return key


def _formula(obj: Any, step: float, body: bool) -> _Geometry:
    d: DiscretizationSettings = get_settings().discretization
    if (
        not (math.isfinite(obj.param_min) and math.isfinite(obj.param_max))
        or obj.param_min == obj.param_max
    ):
        return _empty("Некорректный интервал параметра")
    clipped: bool = False

    def check(x: Array, y: Array) -> Array:
        nonlocal clipped
        keep: Array = obj._local_filter_mask(x, y)
        clipped |= bool(np.any(np.isfinite(x) & np.isfinite(y) & ~keep))
        return keep

    (x, y, t), limited, gaps = _sample(
        obj._eval_xy_local,
        check,
        obj.param_min,
        obj.param_max,
        step,
        d.rough_formula_points,
        d.max_geometry_points,
        body,
    )
    if body:
        if gaps:
            return _empty("Обнаружен разрыв контура", True, limited)
        return _mesh(x, y, step, limited)
    result = _line(x, y, step, t, limited, gaps)
    result.clipped = clipped
    return result
