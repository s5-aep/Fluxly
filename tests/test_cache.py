"""Проверки кэшируемых результатов относительно полного расчёта."""

import unittest
from threading import Event
import numpy as np
from core.objects import FormulaCurveCharge
from core.settings import get_settings, apply_settings, update_settings
from core.physics_engine import PhysicsEngine
from utils.project_manager import preset


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(apply_settings, get_settings())
        update_settings(performance=dict(field_cache=True, preview_cache=True, field_cache_mib=16))
        self.e = PhysicsEngine()
        self.objects = preset(0) + preset(3) + preset(8)
        self.x = np.linspace(-4.3, 4.7, 11)
        self.y = np.linspace(2.4, -3.3, 11)

    def frame(self, draft: bool = False):
        h = 0.35 if draft else 0.1
        return self.e.snapshot([(o, h) for o in self.objects], draft, self.objects[0] if draft else None)

    def compare(self, draft: bool = False) -> None:
        scene = self.frame(draft)
        h = 0.35 if draft else 0.1
        phi = self.e.calculate_potential(scene, self.x, self.y)
        field = self.e.calculate_vectors(scene, self.x, self.y)
        full = self.e.calculate_grid(self.objects, self.x, self.y, h)
        for actual, ref in [
            (phi, full.potential),
            (field[0], full.ex.diagonal()),
            (field[1], full.ey.diagonal()),
        ]:
            np.testing.assert_allclose(actual, ref, atol=1e-10, rtol=1e-10)

    def test_drag(self) -> None:
        self.compare()
        self.compare(True)
        self.objects[0].x0 += 0.6
        self.compare(True)
        self.assertEqual(self.e.cache.stats["static_hits"], 2)
        self.compare()
        self.assertGreaterEqual(self.e.cache.stats["hits"], 6)
        self.assertFalse(any(k[0] is None for k in self.e.cache.tables[1]))

    def test_edit(self) -> None:
        self.compare()
        self.objects[0].q *= -1
        self.objects[2].rho_expr = "1e-9*x"
        self.objects[-1].angle = 12.0
        self.compare()
        self.objects[2].expr1 = "2.5"
        self.compare()
        self.x[5] += 0.16
        self.compare()

    def test_remove(self) -> None:
        self.compare()
        self.objects.clear()
        self.compare()
        self.assertEqual(self.e.cache.bytes_used, 0)

    def test_limit(self) -> None:
        update_settings(performance={"field_cache_mib": 1})
        x = np.linspace(-4.0, 4.0, 240)
        self.e.calculate_potential(self.frame(), x, x)
        self.assertLessEqual(self.e.cache.bytes_used, 1024**2)
        self.assertLess(len(self.e.cache.tables[0]), 4)

    def test_disable(self) -> None:
        self.compare()
        update_settings(performance={"preview_cache": False})
        self.compare(True)
        self.assertFalse(self.e.cache.tables[1])
        update_settings(performance={"field_cache": False})
        self.compare()
        self.assertEqual(self.e.cache.bytes_used, 0)

    def test_cancel(self) -> None:
        event = Event()
        event.set()
        with self.assertRaises(InterruptedError):
            self.e.calculate_potential(self.frame(), self.x, self.y, event)
        self.assertEqual(self.e.cache.bytes_used, 0)

    def test_clipped_curve(self) -> None:
        o = FormulaCurveCharge(
            "A", mode="explicit", expr1="1/x", rho_expr="1/x", param_min=0, param_max=3
        )
        self.assertTrue(o.is_clipped and o.is_valid)
        self.assertAlmostEqual(o.parameter_ranges[0][0], 0.04, places=4)
        o.expr1 = "0"
        self.assertFalse(o.is_clipped)
        self.assertFalse(o.is_valid)

    def test_tangent(self) -> None:
        o = FormulaCurveCharge(
            "B", expr1="(t-0.12345)^2", expr2="t", rho_expr="1/x", param_min=-1, param_max=1
        )
        for h in [0.3, 0.1, 0.05]:
            self.assertFalse(o.get_elements(h)[2].size)
            self.assertTrue(o.has_invalid_density)
        o.expr1 = "(t-0.12345)^2+0.0001"
        self.assertTrue(o.is_valid)
