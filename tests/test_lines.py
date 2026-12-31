import unittest
from threading import Event
import numpy as np
from core.field_lines import trace
from core.physics_engine import PhysicsEngine
from utils.project_manager import preset


class Lines(unittest.TestCase):
    def setUp(self) -> None:
        self.x, self.y = np.meshgrid(*[np.linspace(-5, 5, 101)] * 2)
        self.stop = Event()

    def test_uniform(self) -> None:
        paths = trace(np.ones_like(self.x), self.y * 0, 10, 10, 12, self.stop)
        self.assertTrue(paths)
        for path in paths:
            self.assertTrue(np.all(np.diff(path).real > 0))
            self.assertTrue(np.all(np.diff(path).imag == 0))

    def test_sources(self) -> None:
        engine = PhysicsEngine()
        for count in (1, 2):
            scene = engine.snapshot([(o, 0.1) for o in preset(0)[:count]], False)
            ex, ey = engine.line_grid(scene, self.x.ravel(), self.y.ravel(), self.stop)
            paths = trace(ex.reshape(self.x.shape), ey.reshape(self.x.shape), 10, 10, 11, self.stop)
            self.assertTrue(paths)
            for path in paths:
                if count == 1:
                    self.assertTrue(np.all(np.diff(abs(np.array(path) + 3)) > 0))
            if count == 2:
                self.assertTrue(any(abs(p[0] + 3) < 0.25 and abs(p[-1] - 3) < 0.25 for p in paths))

    def test_zero_and_cancel(self) -> None:
        zeros = self.x * 0
        self.assertEqual(trace(zeros, zeros, 10, 10, 10, self.stop), [])
        self.stop.set()
        with self.assertRaises(InterruptedError):
            trace(self.x, self.y, 10, 10, 10, self.stop)
