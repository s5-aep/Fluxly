from __future__ import annotations
from typing import Any, Optional
import numpy as np
from dataclasses import dataclass, field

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
    clipped: bool = False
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
