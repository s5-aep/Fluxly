from __future__ import annotations
from abc import ABC, abstractmethod
from collections import OrderedDict
from functools import lru_cache
import math
from typing import Any, Callable, Optional
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)
from numba import njit

from dataclasses import dataclass, field
import re
from .constants import EPS_0, K_COULOMB
from .settings import get_settings, AppSettings, DiscretizationSettings, RefinementSettings

DEFAULT_MAX_DL: float = DiscretizationSettings().default_max_dl
_FORMULA_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _normalize_bounds(
    bounds: Optional[tuple[Optional[float], Optional[float]] | list[Optional[float]]],
) -> Optional[tuple[Optional[float], Optional[float]]]:
    """Приводит границы (min, max) к кортежу float | None для надёжного кэширования."""
    if bounds is None:
        return None
    b_min, b_max = bounds
    return (
        None if b_min is None else float(b_min),
        None if b_max is None else float(b_max),
    )


def _resolve_max_dl(max_dl: Optional[float], fallback: Optional[float] = None) -> float:
    cfg: DiscretizationSettings = get_settings().discretization
    value: float = cfg.default_max_dl if fallback is None else fallback
    if max_dl is not None and math.isfinite(float(max_dl)) and float(max_dl) > 0:
        value = float(max_dl)
    return max(cfg.min_max_dl, value)


def _compile_expression(
    expr_str: str,
    var_names: tuple[str, ...] = ("t",),
) -> Callable[..., np.ndarray]:
    """
    Превращает строковую формулу в векторизованную функцию NumPy от указанных переменных.
    Кэширует скомпилированные функции.
    """
    cleaned = str(expr_str).replace("π", "pi").replace("φ", "phi").strip()
    if not cleaned:
        return lambda *args, **kwargs: np.asarray(0.0, dtype=float)

    ordered_vars: list[str] = []
    for name in var_names:
        if name not in ordered_vars:
            ordered_vars.append(name)

    local_dict: dict[str, Any] = {}
    for name in ordered_vars:
        local_dict[name] = sp.Symbol(name)

    local_dict.setdefault("pi", sp.pi)
    local_dict.setdefault("e", sp.E)
    local_dict.setdefault("E", sp.E)

    # Ограничиваем синтаксис арифметикой и известными математическими функциями.
    if not re.fullmatch(r"[a-zA-Z0-9+*/^().,% \t-]+", cleaned) or re.search(
        r"[a-zA-Z]\s*\.|\.\s*[a-zA-Z]", cleaned
    ):
        raise ValueError("Недопустимый символ в формуле")
    functions: tuple[str, ...] = (
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "asin",
        "acos",
        "atan",
        "atan2",
        "acot",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "sqrt",
        "exp",
        "log",
        "ln",
        "Abs",
        "sign",
        "floor",
        "ceiling",
        "Min",
        "Max",
        "Heaviside",
        "erf",
        "sinc",
        "Mod",
    )
    local_dict.update({key: getattr(sp, key) for key in functions})
    local_dict["abs"] = sp.Abs
    local_dict["tg"] = sp.tan
    local_dict["ctg"] = sp.cot
    parsed: sp.Expr = parse_expr(
        cleaned,
        local_dict=local_dict,
        global_dict={
            "__builtins__": {},
            "Integer": sp.Integer,
            "Float": sp.Float,
            "Rational": sp.Rational,
            "Symbol": sp.Symbol,
            "factorial": sp.factorial,
        },
        transformations=_FORMULA_TRANSFORMATIONS,
    )
    if parsed in (sp.zoo, sp.oo, -sp.oo, sp.nan):
        return lambda *args, **kwargs: np.asarray(np.nan, dtype=float)
    if not isinstance(parsed, sp.Expr) or parsed.free_symbols - set(
        local_dict[name] for name in ordered_vars
    ):
        raise ValueError("Неизвестная переменная в формуле")
    symbols = [local_dict[name] for name in ordered_vars]
    raw_func = sp.lambdify(symbols, parsed, modules=["numpy"])

    def _wrapped(*args: Any, **kwargs: Any) -> np.ndarray:
        vals: list[Any] = []
        for idx, name in enumerate(ordered_vars):
            if name in kwargs:
                vals.append(kwargs[name])
            elif idx < len(args):
                vals.append(args[idx])
            else:
                vals.append(0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            res = raw_func(*vals)
        if np.iscomplexobj(res):
            res = np.where(np.imag(res) == 0, np.real(res), np.nan)
        return np.asarray(res, dtype=float)

    _wrapped.symbolic = parsed
    return _wrapped


_compiled = lru_cache(maxsize=get_settings().performance.formula_cache_size)(_compile_expression)


def parse_math_expression(expr_str: str, var_names: tuple[str, ...] = ("t",)) -> Callable[..., Array]:
    global _compiled
    size: int = get_settings().performance.formula_cache_size
    if _compiled.cache_parameters()["maxsize"] != size:
        _compiled = lru_cache(maxsize=size)(_compile_expression)
    return _compiled(expr_str, var_names)


def eval_formula(
    expr: str,
    size: int,
    var_names: tuple[str, ...] = ("t",),
    **variables: Any,
) -> np.ndarray:
    """Вычисляет формулу и возвращает одномерный массив float длины `size`."""
    if size <= 0:
        return np.array([], dtype=float)

    all_names = tuple(dict.fromkeys((*var_names, *variables.keys())))
    func = parse_math_expression(expr, all_names)
    res = func(**variables)

    if res.ndim == 0:
        return np.full(size, float(res), dtype=float)

    arr = np.ravel(res).astype(float, copy=False)
    if len(arr) == size:
        return arr
    if len(arr) == 1:
        return np.full(size, float(arr[0]), dtype=float)

    out = np.full(size, np.nan, dtype=float)
    n_copy = min(size, len(arr))
    out[:n_copy] = arr[:n_copy]
    return out


Array = np.ndarray
Triple = tuple[Array, Array, Array]


@dataclass
class _Geometry:
    """Вес элемента — длина dl, площадь dS или единица для точечного заряда."""

    x: Array
    y: Array
    weights: Array
    param: Optional[Array] = None
    ends: tuple[int, ...] = ()
    effective: float = 0.0
    gaps: bool = False
    limited: bool = False
    sampling: bool = False
    error: Optional[str] = None

    trace: Optional[tuple[Array, Array, Optional[Array]]] = None
    measure: float = field(init=False)

    def __post_init__(self) -> None:
        self.measure = float(self.weights.sum())


@dataclass
class _Entry:
    geometry: _Geometry
    signature: tuple[Any, ...] = ()
    dq: Optional[Array] = None
    total: float = 0.0
    poles: list[tuple[float, float]] = field(default_factory=list)
    bad_density: bool = False
    error: Optional[str] = None


def _empty(message: str, gaps: bool = False, sampling: bool = False, limited: bool = False) -> _Geometry:
    a: Array = np.empty(0)
    return _Geometry(a, a, a, error=message, gaps=gaps, sampling=sampling, limited=limited)


class _BrokenContour(ValueError):
    """Разрыв или недопустимые координаты внутри контура."""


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


class ChargeObject(ABC):
    """Общий интерфейс. Ключ LRU — шаг, у каждого разбиения свой кэш зарядов."""

    def __init__(
        self,
        name: str,
        x0: float = 0.0,
        y0: float = 0.0,
        is_fixed: bool = True,
        default_max_dl: Optional[float] = None,
    ) -> None:
        self.name: str = str(name)
        self.x0: float = float(x0)
        self.y0: float = float(y0)
        self.is_fixed: bool = bool(is_fixed)
        self._default: Optional[float] = default_max_dl
        self._last_step: Optional[float] = None
        self._elements_cache: OrderedDict[float, _Entry] = OrderedDict()
        self._last_geometry_sig: Optional[tuple[Any, ...]] = None
        self.recalc_count: int = 0
        self.geometry_recalc_count: int = 0
        self.on_recalculate: Optional[Callable[["ChargeObject"], None]] = None

    @property
    def default_max_dl(self) -> float:
        return _resolve_max_dl(self._default)

    @default_max_dl.setter
    def default_max_dl(self, value: float) -> None:
        self._default = _resolve_max_dl(value)
        self._last_step = None

    def invalidate_cache(self) -> None:
        self._elements_cache.clear()
        self._last_geometry_sig = None
        self._last_step = None
        if hasattr(self, "_seg_cache"):
            self._seg_cache.clear()

    def clear_cache(self) -> None:
        self.invalidate_cache()

    @abstractmethod
    def _geometry_signature(self) -> tuple[Any, ...]:
        pass

    @abstractmethod
    def _build(self, step: float) -> _Geometry:
        pass

    def _density(self, g: _Geometry, expr: str) -> Array:
        s: Array = np.cumsum(g.weights) - 0.5 * g.weights
        return eval_formula(expr, len(s), ("x", "y", "s"), x=g.x, y=g.y, s=s)

    def _entry(self) -> _Entry:
        cfg: AppSettings = get_settings()
        step: float = _resolve_max_dl(self._last_step, self.default_max_dl)
        try:
            sig: tuple[Any, ...] = self._geometry_signature()
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            return _Entry(_empty(f"Некорректная геометрия: {exc}"))
        if self._last_geometry_sig != sig:
            self._elements_cache.clear()
            self._last_geometry_sig = sig
        e: Optional[_Entry] = self._elements_cache.get(step)
        if e is None:
            self.geometry_recalc_count += 1
            try:
                g: _Geometry = self._build(step)
                if not g.error and (
                    not np.isfinite(g.x).all()
                    or not np.isfinite(g.y).all()
                    or not math.isfinite(g.measure)
                    or g.measure <= 0
                ):
                    g = _empty("Некорректные координаты, длина или площадь")
            except Exception as exc:
                g = _empty(f"Ошибка геометрии: {exc}", gaps=isinstance(exc, _BrokenContour))
            e = _Entry(g)
            self._elements_cache[step] = e
        self._elements_cache.move_to_end(step)
        while len(self._elements_cache) > cfg.performance.object_cache_size:
            self._elements_cache.popitem(last=False)
        q: Optional[float] = getattr(self, "total_charge_val", getattr(self, "q", None))
        expr: str = str(getattr(self, "sigma_expr", getattr(self, "rho_expr", "")))
        signature: tuple[Any, ...] = (q, expr if q is None else None)
        if e.signature != signature:
            g = e.geometry
            e.signature = signature
            e.poles = []
            e.bad_density = False
            e.error = g.error
            e.dq = np.empty(0)
            e.total = 0.0
            if not g.error:
                try:
                    if q is not None:
                        if not math.isfinite(q):
                            raise ValueError("Заряд должен быть конечным")
                        e.dq = float(q) * (g.weights / g.measure)
                    else:
                        with np.errstate(all="ignore"):
                            e.poles = _poles(self, g, expr)
                            if e.poles:
                                raise ValueError("Возможный полюс плотности. Объект исключён из поля.")
                            charges: Array = self._density(g, expr) * g.weights
                        finite: Array = np.isfinite(charges)
                        e.bad_density = not bool(finite.all())
                        if e.bad_density:
                            e.poles = list(zip(g.x[~finite][:8], g.y[~finite][:8]))
                            raise ValueError("Неопределённая плотность. Объект исключён из поля.")
                        e.dq = charges
                    e.total = float(np.sum(e.dq))
                    if not math.isfinite(e.total):
                        raise ValueError("Переполнение при суммировании")
                except Exception as exc:
                    e.error = f"Ошибка распределения заряда: {exc}"
                    e.bad_density = True
                    e.dq = np.empty(0)
                    e.total = 0.0
            self.recalc_count += 1
            if callable(self.on_recalculate):
                self.on_recalculate(self)
        return e

    def get_elements(self, max_dl: Optional[float] = None) -> Triple:
        """Мировые координаты и заряды. Возвращаемые массивы независимы от кэша."""
        self._last_step = None if max_dl is None else _resolve_max_dl(max_dl, self.default_max_dl)
        e: _Entry = self._entry()
        if e.error or not (math.isfinite(self.x0) and math.isfinite(self.y0)):
            return np.empty(0), np.empty(0), np.empty(0)
        return e.geometry.x + self.x0, e.geometry.y + self.y0, e.dq.copy()

    @property
    def error_message(self) -> Optional[str]:
        if not (math.isfinite(self.x0) and math.isfinite(self.y0)):
            return "Некорректные координаты центра"
        return self._entry().error

    @property
    def is_valid(self) -> bool:
        return self.error_message is None

    @property
    def requested_max_dl(self) -> float:
        return _resolve_max_dl(self._last_step, self.default_max_dl)

    @property
    def is_truncated(self) -> bool:
        g: _Geometry = self._entry().geometry
        return g.sampling or g.limited

    @property
    def element_count(self) -> int:
        e: _Entry = self._entry()
        return (
            0 if e.error or not (math.isfinite(self.x0) and math.isfinite(self.y0)) else len(e.geometry.x)
        )

    @property
    def total_charge(self) -> float:
        return self._entry().total if math.isfinite(self.x0) and math.isfinite(self.y0) else 0.0

    @property
    def segment_count(self) -> int:
        return len(self._entry().geometry.ends)

    @property
    def segment_ends(self) -> tuple[int, ...]:
        """Индексы правых границ ветвей в массивах, как в срезах Python."""
        return self._entry().geometry.ends

    def diagnostic_points(self) -> list[str]:
        e = self._entry()

        def fmt(x: float, y: float) -> str:
            return f"({x+self.x0:.5g}, {y+self.y0:.5g})"

        result = [f"Плотность ≈ {fmt(x,y)} м" for x, y in e.poles]
        if e.geometry.trace is not None:
            x, y, t = e.geometry.trace
            valid = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
            for j in np.flatnonzero(np.diff(valid) > 1)[:8]:
                a, b = valid[j], valid[j + 1]
                row = f"Границы разрыва или отсечения {fmt(x[a],y[a])} … {fmt(x[b],y[b])} м"
                if t is not None:
                    row += f" · параметр {t[a]:.5g} … {t[b]:.5g}"
                result.append(row)
        return result

    @property
    def has_invalid_density(self) -> bool:
        return self._entry().bad_density

    @property
    def is_resolution_limited(self) -> bool:
        return self._entry().geometry.limited

    @property
    def is_sampling_limited(self) -> bool:
        return self._entry().geometry.sampling

    @property
    def has_discontinuities(self) -> bool:
        return self._entry().geometry.gaps

    @property
    def effective_max_dl(self) -> float:
        return self._entry().geometry.effective

    @abstractmethod
    def to_dict(self) -> dict:
        pass


class _Curve(ChargeObject):
    @property
    def length(self) -> float:
        return self._entry().geometry.measure

    @property
    def dl(self) -> Array:
        return self._entry().geometry.weights.copy()


class BodyCharge(ChargeObject, ABC):
    """Вся фигура требует одного замкнутого контура."""

    def __init__(
        self,
        name: str,
        sigma_expr: str = "1e-9",
        total_charge: Optional[float] = None,
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: Optional[float] = None,
        is_fixed: bool = True,
    ) -> None:
        super().__init__(name, x0, y0, is_fixed, default_max_dl)
        self.sigma_expr: str = str(sigma_expr)
        self.total_charge_val: Optional[float] = None if total_charge is None else float(total_charge)

    def _density(self, g: _Geometry, expr: str) -> Array:
        angle: Array = np.arctan2(g.y, g.x)
        return eval_formula(
            expr,
            len(g.x),
            ("x", "y", "r", "phi", "theta"),
            x=g.x,
            y=g.y,
            r=np.hypot(g.x, g.y),
            phi=angle,
            theta=angle,
        )

    @property
    def area(self) -> float:
        return self._entry().geometry.measure

    @property
    def dS(self) -> Array:
        return self._entry().geometry.weights.copy()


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
    (x, y, t), limited, gaps = _sample(
        obj._eval_xy_local,
        obj._local_filter_mask,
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
    return _line(x, y, step, t, limited, gaps)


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
                return BezierCharge._eval_cubic_local(t, p0, p1, p2, p3)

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


class PointCharge(ChargeObject):
    """Одиночный точечный заряд в точке (x0, y0)."""

    def __init__(
        self,
        name: str,
        x0: float,
        y0: float,
        q: float,
        is_fixed: bool = True,
        default_max_dl: Optional[float] = None,
    ) -> None:
        super().__init__(name, x0, y0, is_fixed, default_max_dl=default_max_dl)
        q_val = float(q)
        self.q: float = q_val if math.isfinite(q_val) else 0.0

    def _geometry_signature(self) -> tuple[Any, ...]:
        return ()

    def _build(self, step: float) -> _Geometry:
        return _Geometry(np.zeros(1), np.zeros(1), np.ones(1))

    def to_dict(self) -> dict:
        return {
            "type": "PointCharge",
            "name": self.name,
            "x0": float(self.x0),
            "y0": float(self.y0),
            "q": float(self.q),
            "is_fixed": bool(self.is_fixed),
        }


class FormulaCurveCharge(_Curve):
    """
    Заряженная кривая, заданная формулой ('parametric', 'explicit' или 'polar').
    """

    def __init__(
        self,
        name: str,
        mode: str = "parametric",
        expr1: str = "t",
        expr2: str = "0",
        rho_expr: str = "1e-9",
        param_min: float = 0.0,
        param_max: float = 1.0,
        x_bounds: Optional[tuple[Optional[float], Optional[float]]] = (-25.0, 25.0),
        y_bounds: Optional[tuple[Optional[float], Optional[float]]] = (-25.0, 25.0),
        r_bounds: Optional[tuple[Optional[float], Optional[float]]] = (0.0, 25.0),
        r_max: Optional[float] = 25.0,
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: Optional[float] = None,
        total_charge: Optional[float] = None,
        is_fixed: bool = True,
    ) -> None:
        super().__init__(name, x0, y0, is_fixed, default_max_dl=default_max_dl)
        self.mode: str = str(mode)
        self.expr1: str = str(expr1)
        self.expr2: str = str(expr2)
        self.rho_expr: str = str(rho_expr)
        self.param_min: float = float(param_min)
        self.param_max: float = float(param_max)

        self.x_bounds = _normalize_bounds(x_bounds)
        self.y_bounds = _normalize_bounds(y_bounds)
        norm_r = _normalize_bounds(r_bounds)
        if norm_r is None and r_max is not None:
            norm_r = (None, float(r_max))
        self.r_bounds = norm_r
        self.total_charge_val: Optional[float] = None if total_charge is None else float(total_charge)
        self.invalidate_cache()

    @property
    def r_max(self) -> Optional[float]:
        rb = _normalize_bounds(self.r_bounds)
        return None if rb is None else rb[1]

    def _eval_xy_local(self, p_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(p_vals)
        if self.mode == "parametric":
            x_loc = eval_formula(self.expr1, n, var_names=("t",), t=p_vals)
            y_loc = eval_formula(self.expr2, n, var_names=("t",), t=p_vals)
            return x_loc, y_loc

        if self.mode == "explicit":
            x_loc = p_vals.astype(float, copy=True)
            y_loc = eval_formula(self.expr1, n, var_names=("x", "t"), x=p_vals, t=p_vals)
            return x_loc, y_loc

        if self.mode == "polar":
            r_vals = eval_formula(
                self.expr1,
                n,
                var_names=("phi", "theta", "t"),
                phi=p_vals,
                theta=p_vals,
                t=p_vals,
            )
            x_loc = r_vals * np.cos(p_vals)
            y_loc = r_vals * np.sin(p_vals)
            return x_loc, y_loc

        raise ValueError(f"Неизвестный режим кривой: {self.mode}")

    def _local_filter_mask(self, x_loc: np.ndarray, y_loc: np.ndarray) -> np.ndarray:
        """Отсекает невалидные точки и выход за заданные границы x, y, r."""
        mask = np.isfinite(x_loc) & np.isfinite(y_loc)

        xb = _normalize_bounds(self.x_bounds) if self.mode == "parametric" else None
        if xb is not None:
            if xb[0] is not None:
                mask &= x_loc >= xb[0]
            if xb[1] is not None:
                mask &= x_loc <= xb[1]

        yb = _normalize_bounds(self.y_bounds) if self.mode != "polar" else None
        if yb is not None:
            if yb[0] is not None:
                mask &= y_loc >= yb[0]
            if yb[1] is not None:
                mask &= y_loc <= yb[1]

        rb = _normalize_bounds(self.r_bounds) if self.mode == "polar" else None
        if rb is not None:
            r_loc = np.hypot(x_loc, y_loc)
            if rb[0] is not None:
                mask &= r_loc >= rb[0]
            if rb[1] is not None:
                mask &= r_loc <= rb[1]

        return mask

    def _geometry_signature(self) -> tuple[Any, ...]:
        return (
            _settings_key(False, "formula"),
            self.mode,
            self.expr1,
            self.expr2,
            self.param_min,
            self.param_max,
            _normalize_bounds(self.x_bounds),
            _normalize_bounds(self.y_bounds),
            _normalize_bounds(self.r_bounds),
        )

    def _build(self, step: float) -> _Geometry:
        return _formula(self, step, False)

    def _density(self, g: _Geometry, expr: str) -> Array:
        s: Array = np.cumsum(g.weights) - 0.5 * g.weights
        variables: dict[str, Array] = {"x": g.x, "y": g.y, "s": s, "t": g.param}
        if self.mode == "polar":
            variables.update(phi=g.param, theta=g.param, r=np.hypot(g.x, g.y))
        return eval_formula(expr, len(s), tuple(variables), **variables)

    def to_dict(self) -> dict:
        return {
            "type": "FormulaCurveCharge",
            "name": self.name,
            "mode": str(self.mode),
            "expr1": str(self.expr1),
            "expr2": str(self.expr2),
            "rho_expr": str(self.rho_expr),
            "param_min": float(self.param_min),
            "param_max": float(self.param_max),
            "x_bounds": _normalize_bounds(self.x_bounds),
            "y_bounds": _normalize_bounds(self.y_bounds),
            "r_bounds": _normalize_bounds(self.r_bounds),
            "r_max": self.r_max,
            "x0": float(self.x0),
            "y0": float(self.y0),
            "default_max_dl": float(self.default_max_dl),
            "total_charge": None if self.total_charge_val is None else float(self.total_charge_val),
            "is_fixed": bool(self.is_fixed),
        }


class BezierCharge(_Curve):
    """
    Составная кубическая кривая Безье по узлам с ручками:
    каждый узел — {"pos": (x, y), "handle_in": (dx, dy), "handle_out": (dx, dy)}
    в локальных координатах относительно (x0, y0).
    """

    def __init__(
        self,
        name: str,
        nodes: list[dict[str, Any]],
        rho_expr: str = "1e-9",
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: Optional[float] = None,
        total_charge: Optional[float] = None,
        is_fixed: bool = True,
        closed: bool = False,
    ) -> None:
        super().__init__(name, x0, y0, is_fixed, default_max_dl=default_max_dl)
        self.closed: bool = bool(closed)
        self.nodes: list[dict[str, Any]] = nodes
        self.rho_expr: str = str(rho_expr)
        self.total_charge_val: Optional[float] = None if total_charge is None else float(total_charge)
        self._seg_cache: dict[int, tuple[tuple[Any, ...], np.ndarray, np.ndarray, bool]] = {}
        self.invalidate_cache()

    @staticmethod
    def _node_tuple(node: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
        pos = node["pos"]
        h_in = node["handle_in"]
        h_out = node["handle_out"]
        return (
            float(pos[0]),
            float(pos[1]),
            float(h_in[0]),
            float(h_in[1]),
            float(h_out[0]),
            float(h_out[1]),
        )

    def _nodes_signature(self) -> tuple[tuple[float, float, float, float, float, float], ...]:
        return tuple(self._node_tuple(n) for n in self.nodes)

    @staticmethod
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

    def _geometry_signature(self) -> tuple[Any, ...]:
        return (_settings_key(False, "bezier"), self._nodes_signature(), self.closed)

    def _build(self, step: float) -> _Geometry:
        return _bezier(self, step, False)

    def to_dict(self) -> dict:
        clean_nodes = [
            {
                "pos": [float(n["pos"][0]), float(n["pos"][1])],
                "handle_in": [float(n["handle_in"][0]), float(n["handle_in"][1])],
                "handle_out": [float(n["handle_out"][0]), float(n["handle_out"][1])],
            }
            for n in self.nodes
        ]
        return {
            "type": "BezierCharge",
            "closed": self.closed,
            "name": self.name,
            "nodes": clean_nodes,
            "rho_expr": str(self.rho_expr),
            "total_charge": None if self.total_charge_val is None else float(self.total_charge_val),
            "x0": float(self.x0),
            "y0": float(self.y0),
            "default_max_dl": float(self.default_max_dl),
            "is_fixed": bool(self.is_fixed),
        }


class FreehandCharge(_Curve):
    """
    Линия, нарисованная от руки (в локальных координатах относительно x0, y0).
    """

    def __init__(
        self,
        name: str,
        points: list[tuple[float, float]] | np.ndarray,
        total_charge: Optional[float] = None,
        rho_expr: str = "1e-9",
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: Optional[float] = None,
        is_fixed: bool = True,
    ) -> None:
        super().__init__(name, x0, y0, is_fixed, default_max_dl=default_max_dl)
        self.points: np.ndarray = np.asarray(points, dtype=float)
        self.total_charge_val: Optional[float] = None if total_charge is None else float(total_charge)
        self.rho_expr: str = str(rho_expr)
        self.invalidate_cache()

    def _points_signature(self) -> tuple[tuple[int, ...], bytes]:
        pts = np.asarray(self.points, dtype=float)
        if pts.ndim != 2:
            return pts.shape, b""
        contiguous = np.ascontiguousarray(pts)
        return contiguous.shape, contiguous.tobytes()

    def _geometry_signature(self) -> tuple[Any, ...]:
        return (_settings_key(False, "free"), self._points_signature())

    def _build(self, step: float) -> _Geometry:
        pts: Array = np.asarray(self.points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 2:
            return _empty("Некорректный массив точек")
        return _line(pts[:, 0], pts[:, 1], step)

    def to_dict(self) -> dict:
        pts_arr = np.asarray(self.points, dtype=float)
        pts_list = pts_arr.tolist() if pts_arr.ndim == 2 else []
        return {
            "type": "FreehandCharge",
            "name": self.name,
            "points": pts_list,
            "total_charge": None if self.total_charge_val is None else float(self.total_charge_val),
            "rho_expr": str(self.rho_expr),
            "x0": float(self.x0),
            "y0": float(self.y0),
            "default_max_dl": float(self.default_max_dl),
            "is_fixed": bool(self.is_fixed),
        }


class FormulaBodyCharge(BodyCharge):
    """Заряженная плоская фигура, контур которой задан формулой ('parametric' или 'polar')."""

    def __init__(
        self,
        name: str,
        mode: str = "parametric",
        expr1: str = "2.0 * cos(t)",
        expr2: str = "2.0 * sin(t)",
        sigma_expr: str = "1e-9",
        param_min: float = 0.0,
        param_max: float = 2.0 * math.pi,
        x_bounds: Optional[tuple[Optional[float], Optional[float]]] = (-25.0, 25.0),
        y_bounds: Optional[tuple[Optional[float], Optional[float]]] = (-25.0, 25.0),
        r_bounds: Optional[tuple[Optional[float], Optional[float]]] = (0.0, 25.0),
        r_max: Optional[float] = 25.0,
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: Optional[float] = None,
        total_charge: Optional[float] = None,
        is_fixed: bool = True,
    ) -> None:
        super().__init__(
            name=name,
            sigma_expr=sigma_expr,
            total_charge=total_charge,
            x0=x0,
            y0=y0,
            default_max_dl=default_max_dl,
            is_fixed=is_fixed,
        )
        self.mode: str = str(mode)
        self.expr1: str = str(expr1)
        self.expr2: str = str(expr2)
        self.param_min: float = float(param_min)
        self.param_max: float = float(param_max)

        self.x_bounds = _normalize_bounds(x_bounds)
        self.y_bounds = _normalize_bounds(y_bounds)
        norm_r = _normalize_bounds(r_bounds)
        if norm_r is None and r_max is not None:
            norm_r = (None, float(r_max))
        self.r_bounds = norm_r
        self.invalidate_cache()

    def _eval_xy_local(self, p_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(p_vals)
        if self.mode == "parametric":
            x_loc = eval_formula(self.expr1, n, var_names=("t",), t=p_vals)
            y_loc = eval_formula(self.expr2, n, var_names=("t",), t=p_vals)
            return x_loc, y_loc

        if self.mode == "polar":
            r_vals = eval_formula(
                self.expr1,
                n,
                var_names=("phi", "theta", "t"),
                phi=p_vals,
                theta=p_vals,
                t=p_vals,
            )
            x_loc = r_vals * np.cos(p_vals)
            y_loc = r_vals * np.sin(p_vals)
            return x_loc, y_loc

        raise ValueError(
            f"Режим '{self.mode}' не поддерживается для замкнутой фигуры (используйте parametric или polar)."
        )

    def _local_filter_mask(self, x_loc: np.ndarray, y_loc: np.ndarray) -> np.ndarray:
        """Отсекает невалидные точки и выход за заданные границы x, y, r."""
        mask = np.isfinite(x_loc) & np.isfinite(y_loc)

        xb = _normalize_bounds(self.x_bounds) if self.mode == "parametric" else None
        if xb is not None:
            if xb[0] is not None:
                mask &= x_loc >= xb[0]
            if xb[1] is not None:
                mask &= x_loc <= xb[1]

        yb = _normalize_bounds(self.y_bounds) if self.mode != "polar" else None
        if yb is not None:
            if yb[0] is not None:
                mask &= y_loc >= yb[0]
            if yb[1] is not None:
                mask &= y_loc <= yb[1]

        rb = _normalize_bounds(self.r_bounds) if self.mode == "polar" else None
        if rb is not None:
            r_loc = np.hypot(x_loc, y_loc)
            if rb[0] is not None:
                mask &= r_loc >= rb[0]
            if rb[1] is not None:
                mask &= r_loc <= rb[1]

        return mask

    def _geometry_signature(self) -> tuple[Any, ...]:
        return (
            _settings_key(True, "formula"),
            self.mode,
            self.expr1,
            self.expr2,
            self.param_min,
            self.param_max,
            _normalize_bounds(self.x_bounds),
            _normalize_bounds(self.y_bounds),
            _normalize_bounds(self.r_bounds),
        )

    def _build(self, step: float) -> _Geometry:
        return _formula(self, step, True)

    def to_dict(self) -> dict:
        return {
            "type": "FormulaBodyCharge",
            "name": self.name,
            "mode": str(self.mode),
            "expr1": str(self.expr1),
            "expr2": str(self.expr2),
            "sigma_expr": str(self.sigma_expr),
            "param_min": float(self.param_min),
            "param_max": float(self.param_max),
            "x_bounds": _normalize_bounds(self.x_bounds),
            "y_bounds": _normalize_bounds(self.y_bounds),
            "r_bounds": _normalize_bounds(self.r_bounds),
            "x0": float(self.x0),
            "y0": float(self.y0),
            "default_max_dl": float(self.default_max_dl),
            "total_charge": None if self.total_charge_val is None else float(self.total_charge_val),
            "is_fixed": bool(self.is_fixed),
        }


class BezierBodyCharge(BodyCharge):
    """Заряженная плоская фигура, граница которой задана замкнутым сплайном Безье."""

    def __init__(
        self,
        name: str,
        nodes: list[dict[str, Any]],
        sigma_expr: str = "1e-9",
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: Optional[float] = None,
        total_charge: Optional[float] = None,
        is_fixed: bool = True,
    ) -> None:
        super().__init__(
            name=name,
            sigma_expr=sigma_expr,
            total_charge=total_charge,
            x0=x0,
            y0=y0,
            default_max_dl=default_max_dl,
            is_fixed=is_fixed,
        )
        self.nodes: list[dict[str, Any]] = nodes
        self._seg_cache: dict[int, tuple[tuple[Any, ...], np.ndarray, np.ndarray, bool]] = {}
        self.invalidate_cache()

    def _nodes_signature(self) -> tuple[tuple[float, float, float, float, float, float], ...]:
        return tuple(BezierCharge._node_tuple(n) for n in self.nodes)

    def _geometry_signature(self) -> tuple[Any, ...]:
        return (_settings_key(True, "bezier"), self._nodes_signature())

    def _build(self, step: float) -> _Geometry:
        return _bezier(self, step, True)

    def to_dict(self) -> dict:
        clean_nodes = [
            {
                "pos": [float(n["pos"][0]), float(n["pos"][1])],
                "handle_in": [float(n["handle_in"][0]), float(n["handle_in"][1])],
                "handle_out": [float(n["handle_out"][0]), float(n["handle_out"][1])],
            }
            for n in self.nodes
        ]
        return {
            "type": "BezierBodyCharge",
            "name": self.name,
            "nodes": clean_nodes,
            "sigma_expr": str(self.sigma_expr),
            "total_charge": None if self.total_charge_val is None else float(self.total_charge_val),
            "x0": float(self.x0),
            "y0": float(self.y0),
            "default_max_dl": float(self.default_max_dl),
            "is_fixed": bool(self.is_fixed),
        }


class FreehandBodyCharge(BodyCharge):
    """Заряженная плоская фигура, контур которой нарисован от руки."""

    def __init__(
        self,
        name: str,
        points: list[tuple[float, float]] | np.ndarray,
        sigma_expr: str = "1e-9",
        total_charge: Optional[float] = None,
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: Optional[float] = None,
        is_fixed: bool = True,
    ) -> None:
        super().__init__(
            name=name,
            sigma_expr=sigma_expr,
            total_charge=total_charge,
            x0=x0,
            y0=y0,
            default_max_dl=default_max_dl,
            is_fixed=is_fixed,
        )
        self.points: np.ndarray = np.asarray(points, dtype=float)
        self.invalidate_cache()

    def _points_signature(self) -> tuple[tuple[int, ...], bytes]:
        pts = np.asarray(self.points, dtype=float)
        if pts.ndim != 2:
            return pts.shape, b""
        contiguous = np.ascontiguousarray(pts)
        return contiguous.shape, contiguous.tobytes()

    def _geometry_signature(self) -> tuple[Any, ...]:
        return (_settings_key(True, "free"), self._points_signature())

    def _build(self, step: float) -> _Geometry:
        pts: Array = np.asarray(self.points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 2:
            return _empty("Некорректный массив точек")
        return _mesh(pts[:, 0], pts[:, 1], step, False)

    def to_dict(self) -> dict:
        pts_arr = np.asarray(self.points, dtype=float)
        pts_list = pts_arr.tolist() if pts_arr.ndim == 2 else []
        return {
            "type": "FreehandBodyCharge",
            "name": self.name,
            "points": pts_list,
            "sigma_expr": str(self.sigma_expr),
            "total_charge": None if self.total_charge_val is None else float(self.total_charge_val),
            "x0": float(self.x0),
            "y0": float(self.y0),
            "default_max_dl": float(self.default_max_dl),
            "is_fixed": bool(self.is_fixed),
        }


class AnalyticSource(ChargeObject):
    """Идеальный источник. Угол прямой отсчитывается от оси X в градусах."""

    title = "Аналитический источник"

    def __init__(
        self,
        name: str,
        x0: float = 0.0,
        y0: float = 0.0,
        density: float = 1e-9,
        angle: float = 90.0,
        separation: float = 4.0,
        reference: float = 1.0,
    ) -> None:
        super().__init__(name, x0, y0)
        self.density, self.angle, self.separation, self.reference = map(
            float, (density, angle, separation, reference)
        )
        if (
            not all(math.isfinite(v) for v in (self.density, self.angle, self.separation, self.reference))
            or min(self.reference, self.separation) <= 0
        ):
            raise ValueError("Проверьте параметры источника")

    def _geometry_signature(self) -> tuple[Any, ...]:
        return ()

    def _build(self, step: float) -> _Geometry:
        return _Geometry(np.empty(0), np.empty(0), np.empty(0))

    def get_elements(self, max_dl: Optional[float] = None) -> Triple:
        return np.empty(0), np.empty(0), np.empty(0)

    @property
    def error_message(self) -> Optional[str]:
        return (
            None
            if all(
                math.isfinite(v)
                for v in (self.x0, self.y0, self.angle, self.density, self.reference, self.separation)
            )
            and min(self.reference, self.separation) > 0
            else "Некорректные параметры"
        )

    @property
    def is_truncated(self) -> bool:
        return False

    @property
    def total_charge(self) -> float:
        return math.nan

    @property
    def normal(self) -> tuple[float, float]:
        a = math.radians(self.angle)
        return round(math.sin(a), 15), -round(math.cos(a), 15)

    def to_dict(self) -> dict:
        return dict(
            type=type(self).__name__,
            name=self.name,
            x0=self.x0,
            y0=self.y0,
            angle=self.angle,
            density=self.density,
            separation=self.separation,
            reference=self.reference,
        )

    @abstractmethod
    def profile(self, d: Array) -> tuple[Array, Array]:
        """Потенциал и нормальная составляющая E на знаковом расстоянии d."""

    def contribution(self, x: Array, y: Array) -> Triple:
        nx, ny = self.normal
        d = (x - self.x0) * nx + (y - self.y0) * ny
        d = np.where(abs(d) < 1e-14, 0.0, d)
        if self.density == 0:
            return tuple(np.zeros_like(d) for _ in range(3))
        v, e = self.profile(d)
        return v, e * nx, e * ny


class InfiniteLineCharge(AnalyticSource):
    title = "Бесконечная нить"

    def profile(self, d: Array) -> tuple[Array, Array]:
        k = 2 * K_COULOMB * self.density
        safe = np.where(d == 0, np.nan, d)
        return k * np.log(self.reference / abs(safe)), k / safe


class InfinitePlaneCharge(AnalyticSource):
    title = "Бесконечная плоскость"

    def profile(self, d: Array) -> tuple[Array, Array]:
        k = self.density / (2 * EPS_0)
        return -k * abs(d), np.where(d == 0, np.nan, k * np.sign(d))


class IdealCapacitor(AnalyticSource):
    title = "Плоский конденсатор"

    def profile(self, d: Array) -> tuple[Array, Array]:
        half = self.separation / 2
        k = self.density / EPS_0
        e = np.where(abs(d) < half, k, 0.0)
        return -k * np.clip(d, -half, half), np.where(abs(abs(d) - half) < 1e-14, np.nan, e)


def _poles(obj: ChargeObject, g: _Geometry, expr: str) -> list[tuple[float, float]]:
    """Ищем нули знаменателей на ветвях, а у фигуры также на сечениях ячеек.
    Это численная диагностика, не доказательство сходимости произвольного интеграла.
    """
    if g.trace is None:
        return []
    x, y, t = g.trace
    body = isinstance(obj, BodyCharge)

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
