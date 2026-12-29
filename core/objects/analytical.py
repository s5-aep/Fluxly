from __future__ import annotations
from abc import abstractmethod
import math
from typing import Any, Optional
import numpy as np
from core.constants import EPS_0, K_COULOMB
from core.geometry.types import Array, Triple, _Geometry
from core.objects.base import ChargeObject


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

    @property
    def is_clipped(self) -> bool:
        return False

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
