from __future__ import annotations
from abc import ABC, abstractmethod
from collections import OrderedDict
import math
from typing import Any, Callable, Optional
import numpy as np
from core.settings import get_settings, AppSettings, DiscretizationSettings
from core.geometry.types import Array, Triple, _BrokenContour, _Entry, _Geometry, _empty
from core.expressions import eval_formula
from core.diagnostics import _poles

DEFAULT_MAX_DL: float = DiscretizationSettings().default_max_dl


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

    @property
    def is_clipped(self) -> bool:
        return self._entry().geometry.clipped

    @property
    def parameter_ranges(self) -> list[tuple[float, float]]:
        trace = self._entry().geometry.trace
        if trace is None or trace[2] is None:
            return []
        t = trace[2]
        bounds = np.flatnonzero(np.diff(np.r_[False, np.isfinite(t), False])).reshape(-1, 2)
        return [(float(t[i]), float(t[j - 1])) for i, j in bounds if j - i >= 2]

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
