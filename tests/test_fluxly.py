"""Проверки суперпозиции, аналитических решений и диагностики."""

import unittest
import numpy as np
from core.physics_engine import PhysicsEngine
from core.constants import EPS_0, K_COULOMB
from utils.project_manager import preset, Project


class Fields(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = PhysicsEngine()

    def test_line(self) -> None:
        f = self.engine.calculate_field(preset(5), [-2.0, 0.0, 1.0], 0.0)
        np.testing.assert_allclose(f.ex[[0, 2]], K_COULOMB * 1e-9 * np.array([-1.0, 2.0]))
        self.assertFalse(f.valid_mask[1])
        self.assertAlmostEqual(f.potential[2], 0.0)

    def test_plane(self) -> None:
        f = self.engine.calculate_field(preset(6), [-1.0, 1.0], 0.0)
        np.testing.assert_allclose(f.ex, 1e-9 / (2 * EPS_0) * np.array([-1.0, 1.0]))

    def test_capacitor(self) -> None:
        f = self.engine.calculate_field(preset(8), [-3.0, 0.0, 3.0], 0.0)
        np.testing.assert_allclose(f.ex, [0.0, 1e-9 / EPS_0, 0.0])

    def test_superposition(self) -> None:
        a, b = preset(0), preset(5)
        f, g, h = [self.engine.calculate_field(s, 1.0, 2.0) for s in (a, b, a + b)]
        for k in ("potential", "ex", "ey"):
            self.assertAlmostEqual(float(getattr(f, k) + getattr(g, k)), float(getattr(h, k)))

    def test_poles(self) -> None:
        for i in [2, 4]:
            o = preset(i)[0]
            if i == 2:
                o.rho_expr = "1/(x+y)"
            if i == 4:
                o.sigma_expr = "1/(x+y)"
            for step in [0.3, 0.1]:
                self.assertEqual(len(o.get_elements(step)[0]), 0)
                self.assertTrue(o.diagnostic_points())
            if i == 2:
                o.rho_expr = "x-0.4"
            else:
                o.sigma_expr = "x-0.4"
            self.assertGreater(len(o.get_elements(0.1)[0]), 0)

    def test_size(self) -> None:
        with self.assertRaises(ValueError):
            Project(width=16.0).validate()
