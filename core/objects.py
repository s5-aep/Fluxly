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

# Электрическая постоянная в вакууме (Ф/м) и коэффициент k = 1 / (4 * pi * eps_0)
EPS_0: float = 8.8541878128e-12
K_COULOMB: float = 1.0 / (4.0 * math.pi * EPS_0)

# Холст по умолчанию от -10 до 10 м -> 0.1 м даёт разумную точность 
DEFAULT_MAX_DL: float = 0.1
_MIN_MAX_DL: float = 1e-6
# Предохранитель количества дл
_MAX_PIECES: int = 20000
_MAX_JUMP_METERS: float = 40.0

_T_ROUGH_FORMULA: np.ndarray = np.linspace(0.0, 1.0, 512)
_T_ROUGH_BEZIER: np.ndarray = np.linspace(0.0, 1.0, 32)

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


def _resolve_max_dl(max_dl: Optional[float], fallback: float = DEFAULT_MAX_DL) -> float:
    """Возвращает корректную положительную величину максимального шага dl."""
    raw = fallback if max_dl is None else max_dl
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        return max(_MIN_MAX_DL, float(fallback))
    return max(_MIN_MAX_DL, val)


@lru_cache(maxsize=256)
def parse_math_expression(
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

    parsed: sp.Expr = parse_expr(
        cleaned,
        local_dict=local_dict,
        transformations=_FORMULA_TRANSFORMATIONS,
    )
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
        return np.asarray(res, dtype=float)

    return _wrapped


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


def _trim_and_resample_polyline(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    max_dl: float,
    keep_mask: Optional[np.ndarray] = None,
    p_raw: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, ...]:
    """
    1. Отбрасывает лишнее (NaN/Inf и точки, не прошедшие keep_mask) ДО нарезки.
    2. Разбивает оставшиеся валидные участки на элементы длиной не более `max_dl`.
    Возвращает (x_mid, y_mid, dl) или (x_mid, y_mid, dl, p_mid), если передан p_raw.
    """
    n = len(x_raw)
    has_param = p_raw is not None and len(p_raw) == n
    empty = np.array([], dtype=float)

    if n == 0:
        return (empty, empty, empty, empty) if has_param else (empty, empty, empty)

    valid = np.isfinite(x_raw) & np.isfinite(y_raw)
    if has_param:
        valid &= np.isfinite(p_raw)
    if keep_mask is not None:
        valid &= np.asarray(keep_mask, dtype=bool)

    if not np.any(valid):
        return (empty, empty, empty, empty) if has_param else (empty, empty, empty)

    padded = np.concatenate(([False], valid, [False]))
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])

    xs_out: list[np.ndarray] = []
    ys_out: list[np.ndarray] = []
    dls_out: list[np.ndarray] = []
    ps_out: list[np.ndarray] = []
    total_pieces = 0

    for s_idx, e_idx in zip(starts, ends):
        if total_pieces >= _MAX_PIECES:
            break

        seg_x = x_raw[s_idx:e_idx]
        seg_y = y_raw[s_idx:e_idx]
        if len(seg_x) < 2:
            continue

        seg_dl = np.hypot(np.diff(seg_x), np.diff(seg_y))
        keep = np.isfinite(seg_dl) & (seg_dl > 0.0)
        if not np.any(keep):
            continue

        pts_x = np.concatenate(([seg_x[0]], seg_x[1:][keep]))
        pts_y = np.concatenate(([seg_y[0]], seg_y[1:][keep]))
        cum_s = np.concatenate(([0.0], np.cumsum(seg_dl[keep])))
        seg_len = float(cum_s[-1])
        if not math.isfinite(seg_len) or seg_len <= 0.0:
            continue

        n_pieces = max(1, math.ceil(seg_len / max_dl))
        if total_pieces + n_pieces > _MAX_PIECES:
            n_pieces = max(1, _MAX_PIECES - total_pieces)
        total_pieces += n_pieces

        s_edges = np.linspace(0.0, seg_len, n_pieces + 1)
        s_mid = 0.5 * (s_edges[:-1] + s_edges[1:])

        x_edges = np.interp(s_edges, cum_s, pts_x)
        y_edges = np.interp(s_edges, cum_s, pts_y)
        dl = np.hypot(np.diff(x_edges), np.diff(y_edges))

        x_mid = np.interp(s_mid, cum_s, pts_x)
        y_mid = np.interp(s_mid, cum_s, pts_y)

        pos = np.isfinite(x_mid) & np.isfinite(y_mid) & np.isfinite(dl) & (dl > 0.0)
        if np.any(pos):
            xs_out.append(x_mid[pos])
            ys_out.append(y_mid[pos])
            dls_out.append(dl[pos])
            if has_param:
                seg_p = p_raw[s_idx:e_idx]
                pts_p = np.concatenate(([seg_p[0]], seg_p[1:][keep]))
                p_mid = np.interp(s_mid, cum_s, pts_p)
                ps_out.append(p_mid[pos])

    if not dls_out:
        return (empty, empty, empty, empty) if has_param else (empty, empty, empty)

    if has_param:
        return np.concatenate(xs_out), np.concatenate(ys_out), np.concatenate(dls_out), np.concatenate(ps_out)
    return np.concatenate(xs_out), np.concatenate(ys_out), np.concatenate(dls_out)



class ChargeObject(ABC):
    """
    Базовый абстрактный класс для любого заряженного объекта.
    Координаты (x0, y0) задают положение локального начала координат на холсте.
    Кэш хранит геометрию и разбиение в локальных координатах — перемещение (x0, y0)
    не сбрасывает кэш разбиения и пересчитывает только итоговые координаты.
    """

    def __init__(
        self,
        name: str,
        x0: float = 0.0,
        y0: float = 0.0,
        is_fixed: bool = True,
        default_max_dl: float = DEFAULT_MAX_DL,
        
    ) -> None:
        self.name: str = str(name)
        self.x0: float = float(x0)
        self.y0: float = float(y0)
        self.is_fixed: bool = bool(is_fixed)
        self.default_max_dl: float = _resolve_max_dl(default_max_dl)
        self._elements_cache: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._max_cache_size: int = 3
        self._last_geometry_sig: Optional[tuple[Any, ...]] = None
        self.recalc_count: int = 0 #----------------------------temp cache check
        self.on_recalculate: Optional[Callable[["ChargeObject"], None]] = None #----------------------------temp cache check

    def _geometry_signature(self) -> tuple[Any, ...]:
        """Сигнатура параметров, влияющих на локальную геометрию, плотность и разбиение."""
        return (_resolve_max_dl(self.default_max_dl),)

    def _sync_cache_with_state(self) -> None:
        """Проверяет, изменились ли параметры объекта с прошлого обращения."""
        sig = self._geometry_signature()
        if sig != self._last_geometry_sig:
            self._elements_cache.clear()
            self._last_geometry_sig = sig

    def _get_from_cache(
        self,
        key: tuple[Any, ...],
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        self._sync_cache_with_state()
        if key in self._elements_cache:
            self._elements_cache.move_to_end(key)
            return self._elements_cache[key]
        return None

    def _save_to_cache(
        self,
        key: tuple[Any, ...],
        data: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        self._elements_cache[key] = data
        self._elements_cache.move_to_end(key)
        while len(self._elements_cache) > self._max_cache_size:
            self._elements_cache.popitem(last=False)

    def invalidate_cache(self) -> None:
        """Сбрасывает кэш разбиения объекта и обновляет сигнатуру."""
        self._elements_cache.clear()
        self._last_geometry_sig = self._geometry_signature()

    def clear_cache(self) -> None:
        """Принудительно сбрасывает кэш разбиения объекта."""
        self.invalidate_cache()


    def _notify_recalculate(self) -> None: #-----------------------temp cache check
        self.recalc_count += 1
        if callable(self.on_recalculate):
            self.on_recalculate(self)


    def _globalize(
        self,
        x_loc: np.ndarray,
        y_loc: np.ndarray,
        dq: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(x_loc) == 0:
            empty = np.array([], dtype=float)
            return empty, empty, empty
        return x_loc + float(self.x0), y_loc + float(self.y0), dq

    @abstractmethod
    def get_elements(
        self,
        max_dl: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Возвращает (x_coords, y_coords, charges) — три одномерных массива NumPy."""
        pass

    @property
    def total_charge(self) -> float:
        """Суммарный заряд объекта по текущему разбиению."""
        _, _, charges = self.get_elements()
        return float(np.sum(charges))

    @abstractmethod
    def to_dict(self) -> dict:
        """Превращает объект в словарь для сохранения проекта в JSON."""
        pass


class PointCharge(ChargeObject):
    """Одиночный точечный заряд в точке (x0, y0)."""

    def __init__(
        self,
        name: str,
        x0: float,
        y0: float,
        q: float,
        is_fixed: bool = True,
        default_max_dl: float = DEFAULT_MAX_DL,
    ) -> None:
        super().__init__(name, x0, y0, is_fixed, default_max_dl=default_max_dl)
        q_val = float(q)
        self.q: float = q_val if math.isfinite(q_val) else 0.0
        self.invalidate_cache()

    def get_elements(
        self,
        max_dl: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _ = _resolve_max_dl(max_dl, self.default_max_dl)
        x_arr = np.array([float(self.x0)], dtype=float)
        y_arr = np.array([float(self.y0)], dtype=float)
        q_arr = np.array([float(self.q)], dtype=float)
        return x_arr, y_arr, q_arr

    def to_dict(self) -> dict:
        return {
            "type": "PointCharge",
            "name": self.name,
            "x0": float(self.x0),
            "y0": float(self.y0),
            "q": float(self.q),
            "is_fixed": bool(self.is_fixed),
        }


class FormulaCurveCharge(ChargeObject):
    """
    Заряженная кривая, заданная формулой ('parametric', 'explicit' или 'polar').
    Сначала отбрасывает лишнее (невалидные точки и выход за границы),
    затем нарезает оставшиеся участки на элементы длиной не более `max_dl`.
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
        r_bounds: Optional[tuple[Optional[float], Optional[float]]] = (0, 25.0),
        r_max: Optional[float] = 25.0,
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: float = DEFAULT_MAX_DL,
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
        self._last_length: float = 0.0
        self.invalidate_cache()


    def _geometry_signature(self) -> tuple[Any, ...]:
        return (
            _resolve_max_dl(self.default_max_dl),
            str(self.mode),
            str(self.expr1),
            str(self.expr2),
            str(self.rho_expr),
            float(self.param_min),
            float(self.param_max),
            _normalize_bounds(self.x_bounds),
            _normalize_bounds(self.y_bounds),
            _normalize_bounds(self.r_bounds),
            None if self.total_charge_val is None else float(self.total_charge_val),
        )

    @property
    def length(self) -> float:
        """Длина кривой по текущему/последнему разбиению (без аномальных скачков) - считается в компут_дку."""
        if self._last_length == 0.0 and not self._elements_cache:
            self.get_elements()
        return float(self._last_length)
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

        xb = _normalize_bounds(self.x_bounds)
        if xb is not None:
            if xb[0] is not None:
                mask &= x_loc >= xb[0]
            if xb[1] is not None:
                mask &= x_loc <= xb[1]

        yb = _normalize_bounds(self.y_bounds)
        if yb is not None:
            if yb[0] is not None:
                mask &= y_loc >= yb[0]
            if yb[1] is not None:
                mask &= y_loc <= yb[1]

        rb = _normalize_bounds(self.r_bounds)
        if rb is not None:
            r_loc = np.hypot(x_loc, y_loc)
            if rb[0] is not None:
                mask &= r_loc >= rb[0]
            if rb[1] is not None:
                mask &= r_loc <= rb[1]

        return mask

    def _compute_dq_local(
        self,
        x_loc: np.ndarray,
        y_loc: np.ndarray,
        dl: np.ndarray,
        max_dl: Optional[float] = None,
        p_mid: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if len(dl) == 0:
            self._last_length = 0.0
            return np.array([], dtype=float)

        step = _resolve_max_dl(max_dl, self.default_max_dl)
        dl_arr = np.asarray(dl, dtype=float)
        pos_dl = dl_arr[np.isfinite(dl_arr) & (dl_arr > 0.0)]
        # Если сработал лимит _MAX_PIECES, реальный шаг больше step — ориентируемся на медиану
        typical_dl = float(np.median(pos_dl)) if len(pos_dl) > 0 else step
        dl_limit = max(step * 2.0, typical_dl * 3.0)
        valid_dl = np.isfinite(dl_arr) & (dl_arr > 0.0) & (dl_arr <= dl_limit)

        safe_dl = np.where(valid_dl, dl_arr, 0.0)
        total_len = float(np.sum(safe_dl))
        self._last_length = total_len

        if total_len <= 0.0:
            return np.zeros_like(dl_arr, dtype=float)

        if self.total_charge_val is not None:
            dq = np.zeros_like(dl_arr, dtype=float)
            dq[valid_dl] = float(self.total_charge_val) * (safe_dl[valid_dl] / total_len)
            return dq

        n = len(dl_arr)
        s = np.cumsum(safe_dl) - 0.5 * safe_dl

        if p_mid is not None and len(p_mid) == n:
            param_vals = np.asarray(p_mid, dtype=float)
        elif self.mode == "explicit":
            param_vals = x_loc
        elif self.mode == "polar":
            param_vals = np.arctan2(y_loc, x_loc)
        else:
            param_vals = np.zeros(n, dtype=float)

        variables: dict[str, np.ndarray] = {
            "x": x_loc,
            "y": y_loc,
            "s": s,
        }
        if self.mode == "parametric":
            variables["t"] = param_vals
        elif self.mode == "explicit":
            variables["t"] = param_vals
        elif self.mode == "polar":
            variables["phi"] = param_vals
            variables["theta"] = param_vals
            variables["t"] = param_vals
            variables["r"] = np.hypot(x_loc, y_loc)

        rho = eval_formula(
            self.rho_expr,
            n,
            var_names=tuple(variables.keys()),
            **variables,
        )
        rho_safe: np.ndarray = np.where(np.isfinite(rho), rho, 0.0)
        return np.where(valid_dl, rho_safe * safe_dl, 0.0)


    def get_elements(
        self,
        max_dl: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._sync_cache_with_state()
        step = _resolve_max_dl(max_dl, self.default_max_dl)

        p_min = float(self.param_min)
        p_max = float(self.param_max)
        xb = _normalize_bounds(self.x_bounds)
        yb = _normalize_bounds(self.y_bounds)
        rb = _normalize_bounds(self.r_bounds)
        tot_q = None if self.total_charge_val is None else float(self.total_charge_val)

        # Ключ кэша зависит только от формы, границ, плотности/заряда и шага — без (x0, y0)
        cache_key = (
            str(self.mode),
            str(self.expr1),
            str(self.expr2),
            str(self.rho_expr),
            p_min,
            p_max,
            xb,
            yb,
            rb,
            tot_q,
            step,
        )
        cached = self._get_from_cache(cache_key)
        if cached is not None:
            x_loc, y_loc, dq = cached
            return self._globalize(x_loc, y_loc, dq)
        self._notify_recalculate()#-----------------------------temp cache check
        if p_min == p_max or not (math.isfinite(p_min) and math.isfinite(p_max)):
            empty = np.array([], dtype=float)
            self._save_to_cache(cache_key, (empty, empty, empty))
            return empty, empty, empty

       # 1. Строим грубую сетку параметра (256 точек от p_min до p_max)
        p_rough: np.ndarray = p_min + (p_max - p_min) * _T_ROUGH_FORMULA

        # 2. Вычисляем координаты кривой в грубых точках и проверяем границы (x, y, r, конечность)
        x_r: np.ndarray
        y_r: np.ndarray
        x_r, y_r = self._eval_xy_local(p_rough)
        mask_r: np.ndarray = self._local_filter_mask(x_r, y_r)

        # Заменяем точки за пределами границ / битые точки на NaN,
        # чтобы они не считались частью валидной кривой
        xr_clean: np.ndarray = np.where(mask_r, x_r, np.nan)
        yr_clean: np.ndarray = np.where(mask_r, y_r, np.nan)

        # Проверяем, есть ли вообще хоть одна валидная точка на кривой
        has_valid_points: bool = bool(np.any(np.isfinite(xr_clean) & np.isfinite(yr_clean)))

        approx_len: float
        max_step_r: float

        if len(xr_clean) >= 2:
            # 3. Считаем шаги между соседними точками грубой сетки:
            # np.diff(arr) даёт массив длины (N - 1): arr[i+1] - arr[i]
            dx_r: np.ndarray = np.abs(np.diff(xr_clean))
            dy_r: np.ndarray = np.abs(np.diff(yr_clean))
            dl_r: np.ndarray = np.hypot(np.diff(xr_clean), np.diff(yr_clean))

            # 4. Помечаем разрывы ("разорвать связь между точками"):
            # если шаг не конечный (например, из-за NaN/inf) ИЛИ скачок больше _MAX_JUMP_METERS
            # по модулю dx, по модулю dy или по длине отрезка dl_r — это разрыв, а не нормальный шаг
            is_jump: np.ndarray = (
                (~np.isfinite(dl_r))
                | (dx_r > _MAX_JUMP_METERS)
                | (dy_r > _MAX_JUMP_METERS)
                | (dl_r > _MAX_JUMP_METERS)
            )

            # Берём только нормальные шаги без разрывов
            normal_dl: np.ndarray = dl_r[~is_jump]

            if len(normal_dl) > 0:
                # Суммарная примерная длина валидных кусков кривой
                approx_len = float(np.sum(normal_dl))
                # Самый большой нормальный шаг между соседними точками на грубой сетке
                max_step_r = float(np.max(normal_dl))
            elif has_valid_points:
                # Валидные точки есть, но все переходы между ними оказались разрывами
                approx_len = step
                max_step_r = step
            else:
                approx_len = 0.0
                max_step_r = 0.0
        else:
            # Если точек меньше двух: либо одна валидная точка, либо вообще пусто
            approx_len = step if has_valid_points else 0.0
            max_step_r = step if has_valid_points else 0.0

        if approx_len == 0.0 and max_step_r == 0.0:
            empty = np.array([], dtype=float)
            self._save_to_cache(cache_key, (empty, empty, empty))
            return empty, empty, empty

        # Сколько нужно точек по примерной длине кривой при шаге step
        n_by_len: int = math.ceil(approx_len / step) if approx_len > 0.0 else 1

        # Сколько нужно точек по самому большому нормальному шагу на грубой сетке
        n_by_max: int = (
            math.ceil((len(_T_ROUGH_FORMULA) - 1) * max_step_r / step)
            if max_step_r > 0.0
            else 1
        )

        # Итоговое число точек плотной сетки (не меньше 16 и не больше _MAX_PIECES)
        n_samples: int = min(_MAX_PIECES, max(16, n_by_len, n_by_max))

        p_dense = np.linspace(p_min, p_max, n_samples + 1)
        x_dense, y_dense = self._eval_xy_local(p_dense)

        keep_mask = self._local_filter_mask(x_dense, y_dense)
        x_loc, y_loc, dl, p_mid = _trim_and_resample_polyline(
        x_dense,
        y_dense,
        max_dl=step,
        keep_mask=keep_mask,
        p_raw=p_dense,
    )
        dq = self._compute_dq_local(x_loc, y_loc, dl, max_dl=step, p_mid=p_mid)

        self._save_to_cache(cache_key, (x_loc, y_loc, dq))
        return self._globalize(x_loc, y_loc, dq)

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


class BezierCharge(ChargeObject):
    """
    Составная кубическая кривая Безье по узлам с ручками:
    каждый узел — {"pos": (x, y), "handle_in": (dx, dy), "handle_out": (dx, dy)}
    в локальных координатах относительно (x0, y0).
    Кэширует каждый сегмент отдельно, чтобы изменение одного узла пересчитывало
    только соседние с ним участки кривой.
    """

    def __init__(
        self,
        name: str,
        nodes: list[dict[str, Any]],
        rho_expr: str = "1e-9",
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: float = DEFAULT_MAX_DL,
        total_charge: Optional[float] = None,
        is_fixed: bool = True,
    ) -> None:
        super().__init__(name, x0, y0, is_fixed, default_max_dl=default_max_dl)
        self.nodes: list[dict[str, Any]] = nodes
        self.rho_expr: str = str(rho_expr)
        self.total_charge_val: Optional[float] = None if total_charge is None else float(total_charge)
        # seg_idx -> (seg_key, x_seg, y_seg)
        self._seg_cache: dict[int, tuple[tuple[Any, ...], np.ndarray, np.ndarray]] = {}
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

    def _geometry_signature(self) -> tuple[Any, ...]:
        return (
            _resolve_max_dl(self.default_max_dl),
            str(self.rho_expr),
            None if self.total_charge_val is None else float(self.total_charge_val),
        )

    def invalidate_cache(self) -> None:
        self._seg_cache.clear()
        super().invalidate_cache()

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

    def _get_segment_polyline_local(self, seg_idx: int, step: float) -> tuple[np.ndarray, np.ndarray]:
        n0 = self.nodes[seg_idx]
        n1 = self.nodes[seg_idx + 1]

        p0 = (float(n0["pos"][0]), float(n0["pos"][1]))
        h_out = (float(n0["handle_out"][0]), float(n0["handle_out"][1]))
        p3 = (float(n1["pos"][0]), float(n1["pos"][1]))
        h_in = (float(n1["handle_in"][0]), float(n1["handle_in"][1]))

        seg_key = (p0, h_out, p3, h_in, step)
        cached = self._seg_cache.get(seg_idx)
        if cached is not None and cached[0] == seg_key:
            return cached[1], cached[2]

        p1 = (p0[0] + h_out[0], p0[1] + h_out[1])
        p2 = (p3[0] + h_in[0], p3[1] + h_in[1])

        xr, yr = self._eval_cubic_local(_T_ROUGH_BEZIER, p0, p1, p2, p3)
        rough_dl = np.hypot(np.diff(xr), np.diff(yr))
        approx_len = float(np.sum(rough_dl))
        max_rough_step = float(np.max(rough_dl))

        if not math.isfinite(approx_len) or approx_len <= 0.0:
            empty = np.array([], dtype=float)
            self._seg_cache[seg_idx] = (seg_key, empty, empty)
            return empty, empty

        n_by_len = math.ceil(approx_len / step)
        n_by_max = math.ceil((len(_T_ROUGH_BEZIER) - 1) * max_rough_step / step) if max_rough_step > 0.0 else 1
        n_samples = min(_MAX_PIECES, max(8, n_by_len * 2, n_by_max * 2))

        t_grid = np.linspace(0.0, 1.0, n_samples + 1)
        x_seg, y_seg = self._eval_cubic_local(t_grid, p0, p1, p2, p3)

        self._seg_cache[seg_idx] = (seg_key, x_seg, y_seg)
        return x_seg, y_seg

    def _build_full_local_polyline(self, step: float) -> tuple[np.ndarray, np.ndarray]:
        num_segments = len(self.nodes) - 1
        if num_segments <= 0:
            self._seg_cache.clear()
            empty = np.array([], dtype=float)
            return empty, empty

        for key in list(self._seg_cache.keys()):
            if key >= num_segments:
                del self._seg_cache[key]

        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for idx in range(num_segments):
            sx, sy = self._get_segment_polyline_local(idx, step)
            if len(sx) > 0:
                if xs:
                    xs.append(sx[1:])
                    ys.append(sy[1:])
                else:
                    xs.append(sx)
                    ys.append(sy)

        if not xs:
            empty = np.array([], dtype=float)
            return empty, empty

        return np.concatenate(xs), np.concatenate(ys)

    def get_elements(
        self,
        max_dl: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._sync_cache_with_state()
        step = _resolve_max_dl(max_dl, self.default_max_dl)

        nodes_sig = self._nodes_signature()
        tot_q = None if self.total_charge_val is None else float(self.total_charge_val)
        cache_key = (nodes_sig, str(self.rho_expr), tot_q, step)
        cached = self._get_from_cache(cache_key)
        if cached is not None:
            x_loc, y_loc, dq = cached
            return self._globalize(x_loc, y_loc, dq)
        self._notify_recalculate()#-----------------------------temp cache check
        # Затратная часть: пересчитываются только изменённые сегменты Безье
        x_poly, y_poly = self._build_full_local_polyline(step)
        x_loc, y_loc, dl = _trim_and_resample_polyline(
            x_poly,
            y_poly,
            max_dl=step,
        )

        if len(dl) == 0:
            empty = np.array([], dtype=float)
            self._save_to_cache(cache_key, (empty, empty, empty))
            return empty, empty, empty

        if tot_q is not None:
            tot_len = float(np.sum(dl))
            dq = np.zeros_like(dl) if tot_len <= 0.0 else tot_q * (dl / tot_len)
        else:
            s = np.cumsum(dl) - 0.5 * dl
            rho = eval_formula(self.rho_expr, len(dl), var_names=("x", "y", "s"), x=x_loc, y=y_loc, s=s)
            rho_safe = np.where(np.isfinite(rho), rho, 0.0)
            dq = rho_safe * dl

        self._save_to_cache(cache_key, (x_loc, y_loc, dq))
        return self._globalize(x_loc, y_loc, dq)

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
            "name": self.name,
            "nodes": clean_nodes,
            "rho_expr": str(self.rho_expr),
            "total_charge": None if self.total_charge_val is None else float(self.total_charge_val),
            "x0": float(self.x0),
            "y0": float(self.y0),
            "default_max_dl": float(self.default_max_dl),
            "is_fixed": bool(self.is_fixed),
        }


class FreehandCharge(ChargeObject):
    """
    Линия, нарисованная от руки (в локальных координатах относительно x0, y0).
    Кэширует разбиение по содержимому точек, плотности/заряду и шагу `dl`.
    """

    def __init__(
        self,
        name: str,
        points: list[tuple[float, float]] | np.ndarray,
        total_charge: Optional[float] = None,
        rho_expr: str = "1e-9",
        x0: float = 0.0,
        y0: float = 0.0,
        default_max_dl: float = DEFAULT_MAX_DL,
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
            return (pts.ndim, pts.shape), b""
        contiguous = np.ascontiguousarray(pts)
        return contiguous.shape, contiguous.tobytes()

    def _geometry_signature(self) -> tuple[Any, ...]:
        return (
            _resolve_max_dl(self.default_max_dl),
            self._points_signature(),
            None if self.total_charge_val is None else float(self.total_charge_val),
            str(self.rho_expr),
        )

    def get_elements(
        self,
        max_dl: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._sync_cache_with_state()
        step = _resolve_max_dl(max_dl, self.default_max_dl)
        pts = np.asarray(self.points, dtype=float)

        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            empty = np.array([], dtype=float)
            return empty, empty, empty

        pts_shape, pts_bytes = self._points_signature()
        tot_q = None if self.total_charge_val is None else float(self.total_charge_val)
        cache_key = (pts_shape, pts_bytes, tot_q, str(self.rho_expr), step)
        cached = self._get_from_cache(cache_key)
        if cached is not None:
            x_loc, y_loc, dq = cached
            return self._globalize(x_loc, y_loc, dq)
        self._notify_recalculate()#-----------------------------temp cache check
        x_loc, y_loc, dl = _trim_and_resample_polyline(
            pts[:, 0],
            pts[:, 1],
            max_dl=step,
        )

        if len(dl) == 0:
            empty = np.array([], dtype=float)
            self._save_to_cache(cache_key, (empty, empty, empty))
            return empty, empty, empty

        if tot_q is not None:
            tot_len = float(np.sum(dl))
            dq = np.zeros_like(dl) if tot_len <= 0.0 else tot_q * (dl / tot_len)
        else:
            s = np.cumsum(dl) - 0.5 * dl
            rho = eval_formula(self.rho_expr, len(dl), var_names=("x", "y", "s"), x=x_loc, y=y_loc, s=s)
            rho_safe = np.where(np.isfinite(rho), rho, 0.0)
            dq = rho_safe * dl

        self._save_to_cache(cache_key, (x_loc, y_loc, dq))
        return self._globalize(x_loc, y_loc, dq)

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