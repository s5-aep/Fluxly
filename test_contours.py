import unittest
from threading import Event
import numpy as np
from core.contours import segments, probe_contour, contours
from gui.canvas import set_node
from PySide6.QtCore import Qt
from utils.project_manager import Project


class ContourTests(unittest.TestCase):
    def setUp(self) -> None:
        self.axis = np.linspace(-2, 2, 81)
        self.x, self.y = np.meshgrid(self.axis, self.axis)

    def test_linear(self) -> None:
        lines = segments(self.x + self.y, self.axis, self.axis, 0.31, 500)
        self.assertTrue(len(lines))
        np.testing.assert_allclose(lines.real + lines.imag, 0.31)

    def test_invalid(self) -> None:
        z = np.full_like(self.x, np.nan)
        self.assertEqual(len(segments(z, self.axis, self.axis, 0.0, 500)), 0)

    def test_connected(self) -> None:
        level, lines = probe_contour((abs(self.x) - 1) ** 2 + self.y**2, self.axis, self.axis, 1.3 + 0.24j)
        self.assertTrue(len(lines))
        self.assertTrue((lines.real > 0).all())
        self.assertLess(np.min(abs(lines - (1.3 + 0.24j))), 1e-10)

    def test_slopes(self) -> None:
        p = Project(iso=True, angles="0 90")
        arr = contours(
            p, self.axis, self.axis, self.x, (-1, 1), (self.axis, self.axis, self.x, self.y), Event()
        )
        self.assertEqual(len(arr.slopes), 2)
        for angle, edges in arr.slopes:
            self.assertLess(np.max(abs(edges.real if angle else edges.imag)), 1e-9)

    def test_null_field(self) -> None:
        a = self.x * 0
        data = contours(
            Project(iso=True), self.axis, self.axis, a, (-1, 1), (self.axis, self.axis, a, a), Event()
        )
        self.assertFalse(data.slopes)

    def test_handles(self) -> None:
        n = {"pos": (1.0, 1.0)}
        set_node(n, "handle_out", 3.0, 2.0, Qt.NoModifier)
        self.assertEqual(n["handle_in"], (-2.0, -1.0))
        set_node(n, "handle_in", 4.0, 3.0, Qt.AltModifier | Qt.ShiftModifier)
        self.assertAlmostEqual(*n["handle_in"])
        self.assertEqual(n["handle_out"], (2.0, 1.0))
