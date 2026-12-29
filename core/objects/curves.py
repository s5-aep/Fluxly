from __future__ import annotations
from typing import Any, Optional
import numpy as np
from core.geometry.types import Array, _Geometry, _empty
from core.expressions import eval_formula
from core.geometry.sampling import _formula, _settings_key
from core.geometry.discretization import _line
from core.geometry.bezier import _bezier, _eval_cubic_local
from core.objects.base import ChargeObject, _normalize_bounds


class _Curve(ChargeObject):
    @property
    def length(self) -> float:
        return self._entry().geometry.measure

    @property
    def dl(self) -> Array:
        return self._entry().geometry.weights.copy()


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

    _eval_cubic_local = staticmethod(_eval_cubic_local)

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
