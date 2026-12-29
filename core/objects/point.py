from __future__ import annotations
import math
from typing import Any, Optional
import numpy as np
from core.geometry.types import _Geometry
from core.objects.base import ChargeObject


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
