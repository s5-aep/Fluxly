"""Физические константы в СИ."""

import math
from typing import Final

EPS_0: Final[float] = 8.8541878128e-12  # Ф/м
K_COULOMB: Final[float] = 1.0 / (4.0 * math.pi * EPS_0)
