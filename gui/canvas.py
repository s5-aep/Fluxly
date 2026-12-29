"""Полотно в мировых координатах. Масштаб, сетка и привязка независимы от поля."""

from __future__ import annotations
import math
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QLineF
from PySide6.QtGui import (
    QLinearGradient,
    QPainterPath,
    QPainter,
    QPen,
    QColor,
    QPolygonF,
    QMouseEvent,
    QWheelEvent,
    QPaintEvent,
    QFont,
)
from PySide6.QtWidgets import QWidget
from core.physics_engine import Scene
from core.settings import get_settings
from core.objects import (
    AnalyticSource,
    IdealCapacitor,
    PointCharge,
    FormulaCurveCharge,
    FormulaBodyCharge,
    FreehandCharge,
    FreehandBodyCharge,
    BezierCharge,
    BezierBodyCharge,
)


def set_node(node: dict, key: str, x: float, y: float, mods: Qt.KeyboardModifiers) -> None:
    if key == "pos":
        node[key] = (x, y)
        return
    a, b = node["pos"]
    u, v = x - a, y - b
    if mods & Qt.ShiftModifier:
        step = math.pi / 4
        angle = step * round(math.atan2(v, u) / step)
        length = math.hypot(u, v)
        u, v = length * math.cos(angle), length * math.sin(angle)
    node[key] = (u, v)
    if not mods & Qt.AltModifier:
        node["handle_in" if key == "handle_out" else "handle_out"] = (-u, -v)


class Canvas(QWidget):
    def __init__(self, w) -> None:
        super().__init__()
        self.w = w
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 250)
        self.cursor_xy: tuple[float, float] = (0.0, 0.0)
        self._sources: Scene | None = None
        self._pitch: float = 0.0
        self._vectors: dict[tuple[int, int], tuple[float, float]] = {}
        self.reset()

    def clear_vectors(self) -> None:
        self._sources = None
        self._vectors.clear()

    def reset(self) -> None:
        self.clear_vectors()
        self.zoom: float = 1.0
        self.cx = self.cy = 0.0
        self.cancel()

    def cancel(self) -> None:
        self.drag = None
        self.drawing: list = []
        self.update()

    def scale(self) -> float:
        p = self.w.project
        return min((self.width() - 24) / p.width, (self.height() - 88) / p.height) * self.zoom

    def bound(self) -> None:
        p = self.w.project
        a = max(0, p.width / 2 - self.width() / 2 / self.scale())
        b = max(0, p.height / 2 - self.height() / 2 / self.scale())
        self.cx = max(-a, min(a, self.cx))
        self.cy = max(-b, min(b, self.cy))

    def screen(self, x: float, y: float) -> QPointF:
        k = self.scale()
        return QPointF(self.width() / 2 + (x - self.cx) * k, self.height() / 2 - (y - self.cy) * k)

    def world(self, v: QPointF, snap: bool = True) -> tuple[float, float]:
        p = self.w.project
        x = self.cx + (v.x() - self.width() / 2) / self.scale()
        y = self.cy - (v.y() - self.height() / 2) / self.scale()
        if snap and p.layers[4] and p.layers[5]:
            x, y = round(x / p.tick) * p.tick, round(y / p.tick) * p.tick
        return x, y

    def wheelEvent(self, e: QWheelEvent) -> None:
        x, y = self.world(e.position(), False)
        self.zoom = min(50.0, max(1, self.zoom * 1.2 ** (e.angleDelta().y() / 120)))
        a, b = self.world(e.position(), False)
        self.cx += x - a
        self.cy += y - b
        self.bound()
        self.cursor_xy = self.world(e.position(), False)
        self.update()

    def paintEvent(self, e: QPaintEvent) -> None:
        self.bound()
        w = self.w
        colors = w.colors
        p = w.project
        k = self.scale()
        g = QPainter(self)
        g.fillRect(self.rect(), QColor(colors["Фон окна"]))
        g.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.screen(-p.width / 2, p.height / 2), self.screen(p.width / 2, -p.height / 2))
        g.save()
        g.setClipRect(r)
        g.fillRect(r, QColor(colors["Ноль / полотно"]))
        if w.field and p.layers[0]:
            g.setRenderHint(QPainter.SmoothPixmapTransform)
            img = w.field[0]
            dx = r.width() / (img.width() - 1) / 2
            dy = r.height() / (img.height() - 1) / 2
            g.drawImage(r.adjusted(-dx, -dy, dx, dy), img)
        if p.layers[4]:
            h = p.tick
            h *= max(1, math.ceil(12 / (h * k)))
            for axis, center, extent in [(0, self.cx, self.width()), (1, self.cy, self.height())]:
                for j in range(
                    math.floor((center - extent / (2 * k)) / h),
                    math.ceil((center + extent / (2 * k)) / h) + 1,
                ):
                    pt = self.screen(j * h, j * h)
                    c = QColor(colors["Оси" if j == 0 else "Сетка"])
                    c.setAlpha(70 if j == 0 else 25)
                    g.setPen(QPen(c, 1))
                    if axis:
                        g.drawLine(QPointF(0, pt.y()), QPointF(self.width(), pt.y()))
                    else:
                        g.drawLine(QPointF(pt.x(), 0), QPointF(pt.x(), self.height()))
        if w.field and p.lines:
            self.draw_field_lines(g, w.field[4])
        if w.field:
            self.draw_contours(g, w.field[5])
        else:
            self._overlay = None
            self._paths = {}
        if w.field and p.layers[1]:
            self.vectors(g)
        g.setFont(QFont("Sans Serif", 9))
        if p.layers[2] or p.layers[3]:
            for o in w.objects:
                center = self.screen(o.x0, o.y0)
                g.save()
                if isinstance(o, AnalyticSource):
                    nx, ny = o.normal
                    along = QPointF(-ny, -nx)
                    reach = math.hypot(center.x(), center.y()) + self.width() + self.height()
                    for side in ((-1, 1) if isinstance(o, IdealCapacitor) else (0,)):
                        mid = center + QPointF(nx, -ny) * (k * side * o.separation / 2)
                        sign = o.density * (-side if side else 1)
                        col = colors[
                            (
                                "Положительный q"
                                if sign > 0
                                else "Отрицательный q" if sign < 0 else "Нулевой q"
                            )
                        ]
                        g.setPen(QPen(QColor(col if p.layers[3] else colors["Контур"]), 3))
                        g.drawLine(mid - along * reach, mid + along * reach)
                g.translate(center)
                g.scale(k, -k)
                paths, points, valid = w.visual[o]
                if p.layers[2]:
                    g.setPen(
                        QPen(
                            QColor(
                                colors["Нулевой q"]
                                if not valid
                                else colors["Выделение"] if o is w.selected else colors["Контур"]
                            ),
                            2 / k,
                        )
                    )
                    for path in paths:
                        g.drawPolyline(path)
                if p.layers[3] or (p.layers[2] and not paths):
                    transform = g.transform()
                    g.resetTransform()
                    for color, poly, level in points:
                        pen = QPen(QColor(color if p.layers[3] else colors["Контур"]), 4)
                        pen.setCapStyle(Qt.RoundCap)
                        g.setPen(pen)
                        g.drawPoints(transform.map(poly))
                g.restore()
                if not p.layers[2]:
                    continue
                g.setPen(
                    QPen(
                        QColor(colors["Узлы Безье"] if o is w.selected else "#f0f3ff"),
                        2 if o is w.selected else 1,
                    )
                )
                point = isinstance(o, PointCharge)
                color = (
                    (
                        colors["Положительный q"]
                        if o.q > 0
                        else colors["Отрицательный q"] if o.q < 0 else colors["Нулевой q"]
                    )
                    if point
                    else "#192130"
                )
                g.setBrush(QColor(color if valid else "#d94655"))
                radius = 11 if point else 6
                g.drawEllipse(center, radius, radius)
                if point or not valid:
                    g.setPen(QColor("#10151d"))
                    g.drawText(
                        QRectF(center.x() - 10, center.y() - 11, 20, 22),
                        Qt.AlignCenter,
                        ("+" if o.q > 0 else "−" if o.q < 0 else "0") if valid else "×",
                    )
                if o is w.selected or point:
                    g.setPen(QColor("#ffffff"))
                    g.drawText(center + QPointF(12, -14), o.name[:30])
        current = w.selected
        nodes = self.drawing if w.tool in (4, 7) else []
        offset = (0.0, 0.0)
        if current and hasattr(current, "nodes") and w.tool == 1:
            nodes = current.nodes
            offset = (current.x0, current.y0)
        if nodes:
            from PySide6.QtGui import QPainterPath

            path = QPainterPath()
            for i, node in enumerate(nodes):
                x, y = node["pos"]
                x += offset[0]
                y += offset[1]
                pos = self.screen(x, y)
                g.setPen(QPen(QColor(colors["Узлы Безье"]), 1))
                g.setBrush(QColor(colors["Узлы Безье"]))
                for key in ["handle_in", "handle_out"]:
                    a, b = node[key]
                    h = self.screen(x + a, y + b)
                    g.drawLine(pos, h)
                    g.drawEllipse(h, 3, 3)
                    if key == "handle_in":
                        if i:
                            path.cubicTo(prev, h, pos)
                        else:
                            path.moveTo(pos)
                            first_in = h
                            first_pos = pos
                    else:
                        prev = h
                g.drawEllipse(
                    pos,
                    8 if i == getattr(self, "highlight", -1) else 4,
                    8 if i == getattr(self, "highlight", -1) else 4,
                )
            g.setBrush(Qt.NoBrush)
            if w.tool == 1 and (isinstance(current, BezierBodyCharge) or getattr(current, "closed", False)):
                path.cubicTo(prev, first_in, first_pos)
            g.drawPath(path)
            if w.tool in (4, 7) and len(nodes) >= 2:
                radius = get_settings().display.closure_radius_px
                g.setPen(QPen(QColor("#7fdbbb"), 1.4))
                g.drawEllipse(first_pos, radius, radius)
        elif self.drawing:
            g.setPen(QPen(QColor(colors["Узлы Безье"]), 2))
            g.drawPolyline(QPolygonF([self.screen(*pt) for pt in self.drawing]))
            if w.tool == 8:
                g.setBrush(Qt.NoBrush)
                rad = get_settings().display.closure_radius_px
                g.drawEllipse(self.screen(*self.drawing[0]), rad, rad)
        g.restore()
        x, y = self.cursor_xy
        h = self.height()
        bar = QColor(colors["Фон окна"])
        g.setPen(QColor(colors["Текст"]))
        left = f"{self.zoom:.0%}    x {x:.3f}    y {y:.3f} м"
        right = w.probe(x, y) if r.contains(self.screen(x, y)) else ""
        split = g.fontMetrics().horizontalAdvance(left + right) + 40 > self.width()
        g.fillRect(QRectF(0, h - (42 if split else 25), self.width(), 42 if split else 25), bar)
        g.drawText(10, h - (25 if split else 8), left)
        g.drawText(QRectF(8, h - 23, self.width() - 18, 22), Qt.AlignRight | Qt.AlignVCenter, right)
        if w.field and p.layers[0] and p.legend:
            lo, hi = w.field[3]
            g.fillRect(QRectF(0, 0, self.width(), 29), bar)
            width = min(190, self.width() - 200)
            grad = QLinearGradient(94, 0, 94 + width, 0)
            for i in range(-10, 11):
                t = abs(i) / 10
                if p.nonlinear:
                    t = math.asinh(t * 5) / math.asinh(5)
                a = QColor(colors["Ноль / полотно"]).getRgb()
                b = QColor(colors["Отрицательный φ" if i < 0 else "Положительный φ"]).getRgb()
                grad.setColorAt(0.5 + i / 20, QColor(*(round(u + (v - u) * t) for u, v in zip(a, b))))
            g.fillRect(QRectF(94, 10, width, 9), grad)
            g.drawText(8, 19, f"{lo:.3g} В")
            g.drawText(102 + width, 19, f"{hi:+.3g} В")
            if self.width() > 525:
                g.drawText(
                    190 + width,
                    19,
                    f"φ   ·   {p.percentile:g}-й процентиль" if p.auto else "φ   ·   ручная шкала",
                )
        g.end()

    def draw_contours(self, g: QPainter, overlay) -> None:
        p = self.w.project
        colors = self.w.colors
        if getattr(self, "_overlay", None) is not overlay:
            self._overlay = overlay
            self._paths = {}
        origin = self.screen(0, 0)
        scale = self.scale()
        used: list[QRectF] = []

        def draw(edges: np.ndarray, color: str, thickness: float, text: str) -> None:
            if edges is None or not len(edges):
                return
            key = id(edges)
            if key not in self._paths:
                path = QPainterPath()
                for a, b in edges.tolist():
                    path.moveTo(a.real, a.imag)
                    path.lineTo(b.real, b.imag)
                self._paths[key] = path
            g.save()
            g.translate(origin)
            g.scale(scale, -scale)
            pen = QPen(QColor(color), thickness)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.RoundCap)
            g.setPen(pen)
            g.setBrush(Qt.NoBrush)
            g.drawPath(self._paths[key])
            g.restore()
            if text:
                for t in (0.32, 0.68, 0.15, 0.85, 0.5, 0.06, 0.94):
                    z = edges[int(len(edges) * t), 0]
                    rect = QRectF(0, 0, g.fontMetrics().horizontalAdvance(text) + 10, 19)
                    rect.moveCenter(self.screen(z.real, z.imag))
                    if not self.rect().adjusted(6, 35, -6, -35).contains(rect.toRect()):
                        continue
                    if any(rect.intersects(r) for r in used):
                        continue
                    used.append(rect.adjusted(-7, -4, 7, 4))
                    g.save()
                    g.setPen(Qt.NoPen)
                    g.setBrush(QColor(17, 21, 30, 220))
                    g.drawRoundedRect(rect, 4, 4)
                    g.setPen(QColor(color))
                    g.drawText(rect, Qt.AlignCenter, text)
                    g.restore()
                    break

        if p.equip:
            for level, edges in overlay.potentials:
                zero = level == 0 and p.highlight_zero
                draw(
                    edges,
                    colors["Нулевой потенциал" if zero else "Эквипотенциали"],
                    p.equip_width * (1.8 if zero else 1),
                    f"{level:.3g} В" if p.equip_labels else "",
                )
        if p.iso:
            for angle, edges in overlay.slopes:
                draw(edges, colors["Изоклины"], p.iso_width, f"{angle:g}°" if p.iso_labels else "")
        if p.probe and overlay.point == complex(*p.probe):
            color = colors["Линии через точку"]
            draw(overlay.probe_level, color, 2.2, "")
            self.draw_field_lines(g, overlay.probe_line, color)
            g.save()
            g.setPen(QPen(QColor(color), 2))
            g.setBrush(QColor("#161828"))
            g.drawEllipse(self.screen(*p.probe), 5, 5)
            g.restore()

    def draw_field_lines(self, g: QPainter, lines: list[np.ndarray], tint: str | None = None) -> None:
        g.save()
        color = QColor(tint or self.w.colors["Силовые линии"])
        pen = QPen(color, 2.2 if tint else self.w.project.line_width)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        g.setPen(pen)
        scale = self.scale()
        origin = self.screen(0, 0)
        for path in lines:
            path = path.tolist()
            poly = QPolygonF(
                [QPointF(origin.x() + z.real * scale, origin.y() - z.imag * scale) for z in path]
            )
            g.drawPolyline(poly)
            # Метки направления имеют постоянный экранный размер.
            distance = 20.0
            for i in range(1, len(path)):
                delta = path[i] - path[i - 1]
                length = abs(delta) * scale
                distance += length
                if distance < 110 or length == 0 or (len(path) - i) * length < 45:
                    continue
                distance = 0.0
                tip = poly[i]
                unit = delta / abs(delta)
                for side in (-1, 1):
                    wing = unit * complex(7, side * 3.5)
                    g.drawLine(tip, tip + QPointF(-wing.real, wing.imag))
        g.restore()

    def vectors(self, g: QPainter) -> None:
        """Узлы привязаны к началу мировых координат. При сдвиге считаем только новые."""
        p = self.w.project
        snapshot: Scene | None = self.w.snapshot
        if snapshot is None:
            return
        k: float = self.scale()
        step: float = p.spacing / k
        if snapshot is not self._sources or step != self._pitch:
            self._vectors.clear()
            self._sources = snapshot
            self._pitch = step

        def indices(center: float, pixels: int, extent: float) -> range:
            radius: float = (pixels + p.arrow) / (2 * k)
            lower: float = max(-extent / 2, center - radius)
            upper: float = min(extent / 2, center + radius)
            return range(math.ceil(lower / step), math.floor(upper / step) + 1)

        xs: range = indices(self.cx, self.width(), p.width)
        ys: range = indices(self.cy, self.height(), p.height)
        nodes: list[tuple[int, int]] = [(i, j) for j in ys for i in xs]
        cache = self._vectors
        missing: list[tuple[int, int]] = [key for key in nodes if key not in cache]
        if missing:
            x, y = np.asarray(missing, dtype=float).T.copy() * step
            ex, ey = self.w.engine.calculate_vectors(snapshot, x, y)
            cache.update(zip(missing, zip(ex, ey)))
            if len(cache) > 2 * len(nodes):
                self._vectors = cache = {key: cache[key] for key in nodes}

        lines: list[QLineF] = []
        origin: QPointF = self.screen(0.0, 0.0)
        for i, j in nodes:
            px, py = origin.x() + i * p.spacing, origin.y() - j * p.spacing
            a, ey_world = cache[i, j]
            b = -ey_world
            m = math.hypot(a, b)
            if not math.isfinite(m) or m < 1e-14:
                continue
            length = p.arrow * (min(1, m / p.field_ref) if p.proportional else 1)
            if length < 0.5:
                continue
            delta = QPointF(a / m, b / m) * length
            end = QPointF(px, py) + delta * 0.5
            lines.append(QLineF(end - delta, end))
            for sign in (-1, 1):
                lines.append(QLineF(end, end - delta * 0.31 + QPointF(delta.y(), -delta.x()) * (sign * 0.18)))
        c = QColor(self.w.colors["Стрелки E"])
        c.setAlpha(190)
        g.setPen(QPen(c, p.stroke))
        if lines:
            g.drawLines(lines)

    def mousePressEvent(self, e: QMouseEvent) -> None:
        self.setFocus()
        w = self.w
        p = w.project
        if e.button() == Qt.MiddleButton:
            self.drag = ("pan", e.position(), self.cx, self.cy)
            return
        if w.tool == 9 and e.button() in (Qt.LeftButton, Qt.RightButton):
            x, y = self.world(e.position())
            if e.button() == Qt.LeftButton and (abs(x) > p.width / 2 or abs(y) > p.height / 2):
                return
            p.probe = [x, y] if e.button() == Qt.LeftButton else None
            w.dirty = True
            w.render(False, reuse=True)
            self.update()
            return
        if e.button() == Qt.RightButton:
            if w.tool in (4, 7):
                self.finish()
            else:
                self.cancel()
            return
        raw = self.world(e.position(), False)
        if abs(raw[0]) > p.width / 2 or abs(raw[1]) > p.height / 2:
            return
        x, y = self.world(e.position())
        if w.tool == 1 and p.layers[2]:
            obj = w.selected
            if obj and hasattr(obj, "nodes"):
                for node in obj.nodes:
                    a, b = node["pos"]
                    for key in ("pos", "handle_in", "handle_out"):
                        u, v = (0, 0) if key == "pos" else node[key]
                        if math.dist(raw, (a + u + obj.x0, b + v + obj.y0)) * self.scale() < 6:
                            if key == "pos" and e.modifiers() & Qt.AltModifier:
                                node["handle_in"] = node["handle_out"] = (0.0, 0.0)
                                w.refresh()
                                return
                            self.drag = ("node", node, key)
                            return
            for obj in reversed(w.objects):
                if math.dist(raw, (obj.x0, obj.y0)) * self.scale() <= get_settings().display.pick_radius_px:
                    w.select(obj)
                    self.drag = ("move", obj, raw[0] - obj.x0, raw[1] - obj.y0)
                    return
        if w.tool == 1:
            self.drag = ("pan", e.position(), self.cx, self.cy)
        elif w.tool in (2, 3, 6):
            if w.tool == 2:
                obj = PointCharge("Заряд", x, y, 1e-9)
            elif w.tool == 3:
                obj = FormulaCurveCharge(
                    "Прямая", mode="explicit", expr1="x", param_min=-3, param_max=3, x0=x, y0=y
                )
            else:
                obj = FormulaBodyCharge("Круг", x0=x, y0=y)
            w.add([obj])
        elif w.tool in (4, 7):
            if (
                not e.modifiers() & Qt.AltModifier
                and len(self.drawing) >= 2
                and math.dist(raw, self.drawing[0]["pos"]) * self.scale()
                <= get_settings().display.closure_radius_px
            ):
                self.finish(True)
                return
            for node in reversed(self.drawing):
                a, b = node["pos"]
                for key in ("handle_in", "handle_out", "pos"):
                    dx, dy = (0, 0) if key == "pos" else node[key]
                    if key != "pos" and (dx, dy) == (0, 0):
                        continue
                    if math.dist(raw, (a + dx, b + dy)) * self.scale() <= 5:
                        if key == "pos" and e.modifiers() & Qt.AltModifier:
                            node["handle_in"] = node["handle_out"] = (0.0, 0.0)
                            self.update()
                            return
                        self.drag = ("edit", node, key)
                        return
            self.drawing.append(dict(pos=(x, y), handle_in=(0.0, 0.0), handle_out=(0.0, 0.0)))
            self.drag = ("handle",)
        else:
            self.drawing = [(x, y)]
            self.drag = ("draw",)
        self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        w = self.w
        p = w.project
        x, y = self.world(e.position())
        x = max(-p.width / 2, min(x, p.width / 2))
        y = max(-p.height / 2, min(y, p.height / 2))
        self.cursor_xy = self.world(e.position(), False)
        d = self.drag
        if d:
            if d[0] == "pan":
                shift = e.position() - d[1]
                self.cx = d[2] - shift.x() / self.scale()
                self.cy = d[3] + shift.y() / self.scale()
                self.bound()
                self.cursor_xy = self.world(e.position(), False)
            elif d[0] == "move":
                obj = d[1]
                a, b = (x, y) if p.layers[4] and p.layers[5] else (x - d[2], y - d[3])
                obj.x0 = max(-p.width / 2, min(a, p.width / 2))
                obj.y0 = max(-p.height / 2, min(b, p.height / 2))
                w.moving()
            elif d[0] == "node":
                obj = w.selected
                node, key = d[1:]
                set_node(node, key, x - obj.x0, y - obj.y0, e.modifiers())
                w.moving()
            elif d[0] == "draw" and math.dist(self.drawing[-1], (x, y)) * self.scale() > 2:
                self.drawing.append((x, y))
            elif d[0] == "edit":
                set_node(d[1], d[2], x, y, e.modifiers())
            elif d[0] == "handle":
                set_node(self.drawing[-1], "handle_out", x, y, e.modifiers())
        self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if not self.drag:
            return
        kind = self.drag[0]
        self.drag = None
        if kind in ("move", "node"):
            self.w.refresh(after_drag=True)
        if kind == "draw":
            if len(self.drawing) < 2:
                self.cancel()
                return
            if self.w.tool == 8:
                if (
                    math.dist(self.drawing[0], self.world(e.position())) * self.scale()
                    > get_settings().display.closure_radius_px
                ):
                    self.cancel()
                    self.w.info.setText("Контур открыт. Завершите штрих у начальной точки.")
                    return
                self.drawing.append(self.drawing[0])
            self.commit_shape()

    def undo_node(self) -> None:
        if self.w.tool in (4, 7) and self.drawing:
            self.drag = None
            self.drawing.pop()
            self.update()

    def escape(self) -> None:
        if self.w.tool in (4, 7):
            self.finish()
        else:
            self.w.choose(1)

    def finish(self, closed: bool = False) -> None:
        tool = self.w.tool
        if tool in (4, 7) and len(self.drawing) < 2:
            self.w.choose(1)
            return
        if tool not in (4, 7):
            return
        self.commit_shape(closed)

    def commit_shape(self, closed: bool = False) -> None:
        tool = self.w.tool
        if tool not in (4, 5, 7, 8) or len(self.drawing) < 2:
            return
        pts = np.array([v["pos"] for v in self.drawing] if tool in (4, 7) else self.drawing)
        center = (pts.min(0) + pts.max(0)) / 2
        if tool in (4, 7):
            for node in self.drawing:
                node["pos"] = tuple(np.asarray(node["pos"]) - center)
            obj = (BezierCharge if tool == 4 else BezierBodyCharge)(
                "Безье", self.drawing, x0=center[0], y0=center[1]
            )
        else:
            obj = (FreehandCharge if tool == 5 else FreehandBodyCharge)(
                "Эскиз", pts - center, x0=center[0], y0=center[1]
            )
        if tool == 4:
            obj.closed = closed
        self.w.add([obj])
