from __future__ import annotations
from abc import ABC
import math
from typing import Any, Optional
import numpy as np
from core.geometry.types import Array, _Geometry, _empty
from core.expressions import eval_formula
from core.geometry.sampling import _formula, _settings_key
from core.geometry.mesh import _mesh
from core.geometry.bezier import _bezier
from core.objects.base import ChargeObject, _normalize_bounds
from core.objects.curves import BezierCharge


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
