from __future__ import annotations
from dataclasses import replace
from .tools import ToolButton, KEYS
import math
from copy import copy
from .preferences import project_dialog, colors_dialog, theme_style, load_colors
from core.objects import AnalyticSource
from core.physics_engine import PhysicsEngine
import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF
from PySide6.QtGui import QPolygonF, QShortcut, QKeySequence, QCloseEvent
from PySide6.QtWidgets import (
    QMainWindow,
    QMenu,
    QWidgetAction,
    QPushButton,
    QVBoxLayout,
    QGridLayout,
    QFrame,
    QScrollArea,
    QButtonGroup,
    QListWidget,
    QCheckBox,
    QComboBox,
    QMessageBox,
    QFileDialog,
    QSplitter,
    QSizePolicy,
)
from core.settings import get_settings, apply_settings, save_settings
from core.render_worker import FieldWorker
from utils.project_manager import (
    Project,
    TOOLS,
    PRESETS,
    preset,
    load_project,
    save_project,
    ChargeObject,
    BodyCharge,
)
from .canvas import Canvas
from .widgets import STYLE, STEPS, panel, label, edit, button, form, dialog, number
from .properties import show_properties
from PySide6.QtWidgets import QApplication


class Window(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.engine = PhysicsEngine()
        self.colors = load_colors()
        self.snapshot = None
        self.setStyleSheet(theme_style(STYLE, self.colors))
        self.resize(1440, 890)
        self.defaults = get_settings()
        self.project = Project()
        self.objects: list[ChargeObject] = preset(0)
        self.selected = self.objects[0]
        self.visual: dict = {}
        self.field = None
        self.tool: int = 1
        self.version: int = 0
        self.worker: FieldWorker | None = None
        self.pending = None
        self.dirty = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.preview_frame)
        base, root = panel(False, 2, 2)
        base.setObjectName("base")
        self.setCentralWidget(base)
        bar, row = panel(True, 6)
        bar.setObjectName("bar")
        root.addWidget(bar)
        row.addWidget(label("  Fluxly  ", "brand"))
        for title, fn in [
            ("⚙  Настройки", self.settings),
            ("Палитра", lambda: colors_dialog(self)),
            ("Экспорт", self.export),
            ("Импорт", self.load),
            ("Параметры проекта", self.project_settings),
            ("Сохранить PNG", self.png),
        ]:
            row.addWidget(button(title, fn))
        row.addStretch()
        self.caption = label("", "hint")
        row.addWidget(self.caption)
        row.addWidget(button("Новый", self.blank))
        bar, row = panel(True, 5, 4)
        root.addWidget(bar)
        self.tools = QButtonGroup(self)
        self.toolbar = bar
        for i, name in enumerate(TOOLS, 1):
            if i in (3, 6):
                sep = QFrame()
                sep.setFixedSize(1, 21)
                sep.setStyleSheet("background:#505159")
                row.addSpacing(3)
                row.addWidget(sep)
                row.addSpacing(3)
            b = ToolButton(i - 1, name)
            b.clicked.connect(lambda _, j=i: self.choose(j))
            self.tools.addButton(b, i)
            row.addWidget(b)
        row.addSpacing(8)
        self.active_label = label("", "hint")
        row.addWidget(self.active_label)
        row.addStretch()
        self.elapsed = label("", "blue")
        row.addWidget(self.elapsed)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(3)
        root.addWidget(split, 1)
        left, col = panel()
        left.setMinimumWidth(174)
        split.addWidget(left)
        col.addWidget(label("Объекты проекта"))
        self.tree = QListWidget()
        self.tree.setMinimumHeight(64)
        self.tree.currentRowChanged.connect(self.pick)
        col.addWidget(self.tree, 1)
        col.addWidget(button("Удалить выбранный", self.remove))
        col.addSpacing(8)
        col.addWidget(label("Пресеты"))
        for i, name in enumerate(PRESETS):
            col.addWidget(button("+   " + name, lambda j=i: self.add(preset(j)), "preset"))
        center, mid = panel(False, 0, 2)
        split.addWidget(center)
        self.canvas = Canvas(self)
        mid.addWidget(self.canvas, 1)
        footer, bar = panel(True, 7, 10)
        mid.addWidget(footer)
        layers = QGridLayout()
        bar.addLayout(layers)
        dropdown = QPushButton("Слои визуализации")
        self.layer_menu = QMenu(dropdown)
        self.layer_menu.setStyleSheet("QCheckBox {padding: 5px 16px;}")
        dropdown.setMenu(self.layer_menu)
        layers.addWidget(dropdown, 0, 0, 1, 2)

        def add_layer(box: QCheckBox) -> None:
            action = QWidgetAction(self.layer_menu)
            action.setDefaultWidget(box)
            self.layer_menu.addAction(action)

        self.checks = []
        for i, title in enumerate(["φ  Потенциал", "E  Векторы", "Объекты", "Заряды", "Сетка", "Привязка"]):
            c = QCheckBox(title)
            c.clicked.connect(self.visibility)
            if i != 5:
                add_layer(c)
            else:
                layers.addWidget(c, 1, 0, 1, 2)
            self.checks.append(c)
        self.lines = QCheckBox("Силовые линии")
        self.lines.setToolTip("Направление поля E. Плотность и толщина меняются в параметрах проекта.")
        self.lines.clicked.connect(self.toggle_lines)
        add_layer(self.lines)
        self.equip = QCheckBox("Эквипотенциали")
        self.iso = QCheckBox("Изоклины")
        for box in (self.equip, self.iso):
            box.clicked.connect(self.toggle_lines)
            add_layer(box)
        self.tick = edit("1", 58)
        layers.addWidget(label("Сетка, м", "hint"), 3, 0)
        layers.addWidget(self.tick, 3, 1)
        self.tick.editingFinished.connect(self.steps_changed)
        bar.addStretch()
        pre = QVBoxLayout()
        bar.addLayout(pre)
        self.preview = QCheckBox("Параметры предпросмотра")
        self.preview.clicked.connect(self.visibility)
        pre.addWidget(self.preview)
        self.quality = QComboBox()
        self.quality.addItems(["Высокое", "Среднее", "Низкое", "Своё…"])
        self.quality.activated.connect(self.quality_change)
        pre.addWidget(self.quality)
        pre.addWidget(button("Настроить…", self.customize))
        bar.addStretch()
        self.steps = []
        f = form()
        bar.addLayout(f)
        for title in STEPS:
            e = edit("0.1", 69)
            e.editingFinished.connect(self.steps_changed)
            self.steps.append(e)
            f.addRow(title, e)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumWidth(278)
        split.addWidget(self.scroll)
        split.setSizes([228, 880, 324])
        split.setStretchFactor(1, 1)
        self.info = label("", "hint")
        self.info.setMinimumWidth(0)
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.info.setMinimumHeight(23)
        root.addWidget(self.info)
        for key, fn in [
            ("Esc", self.canvas.escape),
            ("Backspace", self.canvas.undo_node),
            *((key, lambda j=i: self.choose(j)) for i, key in enumerate(KEYS, 1)),
            ("Return", self.canvas.finish),
            ("Enter", self.canvas.finish),
            ("Delete", self.remove),
            ("Home", self.fit),
        ]:
            sc = QShortcut(QKeySequence(key), self.canvas)
            sc.setContext(Qt.WidgetShortcut)
            sc.activated.connect(fn)
        QShortcut(QKeySequence("Ctrl+S"), self).activated.connect(self.export)
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self.load)
        self.restyle()
        self.sync()
        self.choose(1)
        self.refresh(False)

    def sync(self) -> None:
        p = self.project
        for c, v in zip(self.checks, p.layers):
            c.setChecked(v)
        self.equip.setChecked(p.equip)
        self.iso.setChecked(p.iso)
        self.lines.setChecked(p.lines)
        self.preview.setChecked(p.preview)
        self.quality.setCurrentIndex(p.quality)
        for e, v in zip(self.steps + [self.tick], [p.curve, p.body, p.grid, p.tick]):
            e.setText(f"{v:g}")
        self.enabled()
        self.caption.setText(p.name + "   ·   " + f"{p.width:g} × {p.height:g} м   ")
        self.setWindowTitle("Fluxly — " + p.name)

    def enabled(self) -> None:
        self.quality.setEnabled(self.preview.isChecked())
        self.tick.setEnabled(self.checks[4].isChecked())
        self.checks[5].setEnabled(self.checks[4].isChecked())

    def fit(self) -> None:
        self.canvas.reset()

    def toggle_lines(self) -> None:
        self.project.equip = self.equip.isChecked()
        self.project.iso = self.iso.isChecked()
        self.project.lines = self.lines.isChecked()
        self.dirty = True
        self.canvas.update()
        self.render(False, reuse=True)

    def visibility(self) -> None:
        self.project.layers = [b.isChecked() for b in self.checks]
        self.project.preview = self.preview.isChecked()
        self.enabled()
        self.dirty = True
        self.canvas.update()
        if self.field is None and self.project.has_field():
            self.render(False)

    def steps_changed(self) -> None:
        try:
            a, b, c, t = [number(e.text()) for e in self.steps + [self.tick]]
            new = replace(self.project, curve=a, body=b, grid=c, tick=t)
            new.validate()
            if self.project != new:
                self.project = new
                self.refresh()
        except ValueError as exc:
            self.info.setText(str(exc))
        self.sync()

    def quality_change(self, n: int) -> None:
        if n == 3:
            self.customize()
        else:
            self.project.quality = n
            self.dirty = True
        self.sync()

    def customize(self) -> None:
        def apply(vals: list[str]) -> None:
            p = replace(self.project, quality=3, custom=list(map(number, vals)), preview=True)
            p.validate()
            self.project = p
            self.dirty = True
            self.sync()

        dialog(self, "Предпросмотр при перемещении", dict(zip(STEPS, self.project.custom)), apply)

    def settings(self) -> None:
        cfg = get_settings()
        pairs = [
            ("discretization", "max_curve_pieces", "Зарядов на кривую"),
            ("discretization", "max_body_cells", "Ячеек на фигуру"),
            ("discretization", "max_geometry_points", "Точек геометрии"),
            ("refinement", "max_refinement_depth", "Глубина уточнения кривой"),
            ("refinement", "max_body_refinement_depth", "Глубина разбиения фигуры"),
            ("refinement", "boundary_extra_depth", "Уточнение границ"),
            ("performance", "field_cache", "Кэш полей"),
            ("performance", "preview_cache", "Кэш предпросмотра"),
            ("performance", "field_cache_mib", "Лимит кэша полей, МиБ"),
            ("performance", "object_cache_size", "Разбиений в кэше"),
            ("display", "closure_radius_px", "Радиус замыкания, пикс."),
            ("display", "pick_radius_px", "Радиус захвата, пикс."),
        ]

        def apply(vals: list[str | bool]) -> None:
            edits: dict = {}
            for (section, key, title), v in zip(pairs, vals):
                edits.setdefault(section, {})[key] = v if isinstance(v, bool) else int(v)
            apply_settings(cfg.updated(**edits))
            try:
                save_settings()
                self.defaults = get_settings()
            except Exception:
                apply_settings(cfg)
                raise
            self.refresh()

        dialog(self, "Настройки Fluxly", {t: getattr(getattr(cfg, a), k) for a, k, t in pairs}, apply)

    def project_settings(self) -> None:
        project_dialog(self)

    def restyle(self) -> None:
        self.setStyleSheet(theme_style(STYLE, self.colors))
        for button in self.tools.buttons():
            button.set_accent(self.colors["Акцент"])

    def probe(self, x: float, y: float) -> str:
        if self.snapshot is None:
            return "—"
        phi, ex, ey = self.engine.calculate_point(self.snapshot, x, y)

        def fmt(v: float) -> str:
            return f"{v:.4g}" if math.isfinite(v) else "—"

        return f"φ {fmt(phi[0])} В    |E| {fmt(math.hypot(ex[0],ey[0]))}    Ex {fmt(ex[0])}    Ey {fmt(ey[0])} В/м"

    def choose(self, i: int) -> None:
        changed = self.canvas.drag and self.canvas.drag[0] in ("node", "move")
        self.canvas.cancel()
        if changed:
            self.refresh()
        self.tool = i
        self.active_label.setText(TOOLS[i - 1])
        self.tools.button(i).setChecked(True)
        self.canvas.setFocus()
        hint = "Тяните за центр объекта или пустое место. Колесо меняет масштаб, Home возвращает общий вид."
        if i in (4, 7):
            hint = "Щелчок ставит узел, протяжка задаёт ручки. ПКМ, Esc или Enter — завершить. Первый узел — замкнуть. Backspace — убрать узел."
        if i in (2, 3, 6):
            hint = "Щёлкните на полотне, чтобы задать центр. Параметры появятся справа."
        if i in (5, 8):
            hint = "Рисуйте с зажатой левой кнопкой." + (
                " Закончите в кружке у начала контура." if i == 8 else ""
            )
        if i == 9:
            hint = "ЛКМ — силовая линия и эквипотенциаль через точку. ПКМ — убрать точку."
        self.info.setText("   " + hint)

    def pick(self, row: int) -> None:
        if 0 <= row < len(self.objects):
            self.select(self.objects[row])

    def select(self, o: ChargeObject) -> None:
        self.selected = o
        self.tree.blockSignals(True)
        self.tree.setCurrentRow(self.objects.index(o))
        self.tree.blockSignals(False)
        self.properties()
        self.canvas.update()

    def add(self, items: list[ChargeObject]) -> None:
        for obj in items:
            names = {o.name for o in self.objects}
            name = obj.name
            n = 1
            while obj.name in names:
                n += 1
                obj.name = f"{name} {n}"
            self.objects.append(obj)
        self.selected = items[-1]
        self.choose(1)
        self.refresh()

    def remove(self) -> None:
        if self.selected in self.objects:
            self.objects.remove(self.selected)
            self.selected = self.objects[-1] if self.objects else None
            self.choose(1)
            self.refresh()

    def properties(self) -> None:
        show_properties(self)

    def mode(self, o: ChargeObject, key: str) -> None:
        if o.mode == key:
            return
        body = isinstance(o, BodyCharge)
        o.mode = key
        o.expr1, o.expr2, o.param_min, o.param_max = {
            "explicit": ("x", "0", -3.0, 3.0),
            "parametric": ("2*cos(t)", "2*sin(t)", 0.0, 2 * math.pi),
            "polar": ("2", "0", 0.0, 2 * math.pi),
        }[key]
        self.refresh()

    def step(self, obj: ChargeObject, draft: bool) -> float:
        if not draft and getattr(obj, "own_step", False):
            return obj.default_max_dl
        return self.project.steps(draft)[int(isinstance(obj, BodyCharge))]

    def picture(self, o: ChargeObject, draft: bool = False) -> None:
        if isinstance(o, AnalyticSource):
            self.visual[o] = ([], [], True)
            return
        x, y, q = o.get_elements(self.step(o, draft))
        valid = bool(len(x))
        if not valid and o.has_invalid_density:
            geom = o._entry().geometry
            x, y, q = geom.x + o.x0, geom.y + o.y0, np.zeros(len(geom.x))
        x = x - o.x0
        y = y - o.y0
        cfg = get_settings().display
        body = isinstance(o, BodyCharge)
        limit = cfg.max_visible_body_points if body else cfg.max_visible_curve_points
        paths = []
        points = []
        if len(x):
            stride = max(1, math.ceil(len(x) / limit))

            def poly(indices) -> QPolygonF:
                return QPolygonF([QPointF(x[i], y[i]) for i in indices])

            a = 0
            for b in o.segment_ends:
                ids = list(range(a, b, stride))
                if ids[-1] != b - 1:
                    ids.append(b - 1)
                if getattr(o, "closed", False):
                    ids.append(ids[0])
                paths.append(poly(ids))
                a = b
            ids = np.arange(0, len(q), stride)
            scale = float(np.max(abs(q))) or 1
            buckets = np.rint(q[ids] / scale * 3).astype(int) + 3
            for i, c in enumerate(
                ["#68bcff", "#629ce0", "#6893bc", "#a0abbc", "#c18d87", "#f28d73", "#ff775d"]
            ):
                use = ids[buckets == i]
                if len(use):
                    c = self.colors[
                        "Отрицательный q" if i < 3 else "Положительный q" if i > 3 else "Нулевой q"
                    ]
                    points.append((c, poly(use), i))
        self.visual[o] = (paths, points, valid)

    def refresh(self, dirty: bool = True, *, after_drag: bool = False) -> None:
        self.timer.stop()
        self.dirty |= dirty
        # Карта, векторы и показания курсора сменят снимок вместе в received().
        retain: bool = after_drag and self.project.preview and self.field is not None
        if not retain:
            self.canvas.clear_vectors()
        self.visual.clear()
        self.tree.blockSignals(True)
        self.tree.clear()
        for i, o in enumerate(self.objects):
            self.picture(o)
            self.tree.addItem(("  " if o.is_valid else "! ") + f"{i+1:02}   " + o.name)
        if self.selected:
            self.tree.setCurrentRow(self.objects.index(self.selected))
        self.tree.blockSignals(False)
        self.properties()
        if not retain:
            self.field = None
        self.render(False)
        self.canvas.update()

    def moving(self) -> None:
        self.dirty = True
        if not self.project.preview:
            self.field = None
            self.snapshot = None
            self.version += 1
            self.pending = None
            if self.worker:
                self.worker.stop.set()
        if not self.timer.isActive():
            self.timer.start(75)

    def preview_frame(self) -> None:
        if self.selected and hasattr(self.selected, "nodes"):
            self.picture(self.selected, True)
        if self.project.preview:
            self.render(True)
        self.canvas.update()

    def render(self, draft: bool, *, reuse: bool = False) -> None:
        self.version += 1
        self.pending = None
        if self.worker and not draft:
            self.worker.stop.set()
        active = (
            self.selected if draft and self.canvas.drag and self.canvas.drag[0] in ("move", "node") else None
        )
        scene = self.engine.snapshot(
            ((o, self.step(o, draft)) for o in self.objects if not draft or self.visual[o][2]),
            draft,
            active,
        )
        if self.field is None or not self.project.has_field():
            self.snapshot = scene
        if not self.project.has_field():
            self.field = None
            self.elapsed.setText("Поле скрыто")
            return
        if not scene.sources:
            self.snapshot = scene
            self.elapsed.setText("Нет активных источников")
            self.field = None
            return
        p = self.project
        self.pending = (
            self.version,
            p.width,
            p.height,
            p.steps(draft)[2],
            scene,
            draft,
            copy(p),
            self.colors.copy(),
            self.engine,
            self.field if reuse and self.field and not self.field[-1] else None,
        )
        if not draft:
            self.elapsed.setText("Расчёт…")
        self.launch()

    def launch(self) -> None:
        if self.worker or not self.pending:
            return
        job = FieldWorker(*self.pending)
        self.worker = job
        self.pending = None
        job.result.connect(self.received)
        job.failed.connect(self.failed)
        job.finished.connect(self.finished)
        job.start()

    def received(self, v: int, result: tuple) -> None:
        if v != self.version and not (result[-1] and self.pending and self.pending[5]):
            return
        self.snapshot = result[2]
        self.field = result
        self.elapsed.setText(("Черновик" if result[-1] else "Поле") + f"  {result[-2]*1000:.1f} мс  ")
        self.canvas.update()

    def failed(self, v: int, msg: str) -> None:
        if v == self.version:
            self.info.setText(msg)
            self.elapsed.setText(
                "Ошибка расчёта" if self.field is None else "Ошибка расчёта · предыдущий кадр"
            )

    def finished(self) -> None:
        job = self.worker
        self.worker = None
        job.deleteLater()
        self.launch()

    def confirm(self) -> bool:
        return (
            not self.dirty
            or QMessageBox.question(
                self,
                "Fluxly",
                "Закрыть проект без сохранения изменений?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        )

    def blank(self) -> None:
        if not self.confirm():
            return
        apply_settings(self.defaults)
        self.project = Project()
        self.engine = PhysicsEngine()
        self.objects = []
        self.selected = None
        self.dirty = False
        self.choose(1)
        self.canvas.reset()
        self.sync()
        self.refresh(False)

    def export(self) -> None:
        f, _ = QFileDialog.getSaveFileName(
            self, "Экспорт проекта", self.project.name + ".json", "Проект Fluxly (*.json)"
        )
        if not f:
            return
        try:
            save_project(f if f.lower().endswith(".json") else f + ".json", self.project, self.objects)
            self.dirty = False
            self.info.setText("Проект сохранён")
        except Exception as exc:
            QMessageBox.warning(self, "Экспорт", str(exc))

    def load(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Импорт проекта", "", "Проект Fluxly (*.json)")
        if not f or not self.confirm():
            return
        try:
            p, objects, cfg = load_project(f)
            apply_settings(cfg)
            self.project = p
            self.engine = PhysicsEngine()
            self.objects = objects
            self.selected = objects[0] if objects else None
            self.choose(1)
            self.canvas.reset()
            self.sync()
            self.dirty = False
            self.refresh(False)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка импорта", str(exc))

    def png(self) -> None:
        if self.worker or self.canvas.drag:
            self.info.setText("Дождитесь завершения расчёта перед экспортом PNG.")
            return
        f, _ = QFileDialog.getSaveFileName(self, "Снимок полотна", self.project.name + ".png", "PNG (*.png)")
        if f and not self.canvas.grab().save(f if f.lower().endswith(".png") else f + ".png", "PNG"):
            QMessageBox.warning(self, "Экспорт", "Не удалось записать изображение")

    def closeEvent(self, e: QCloseEvent) -> None:
        if not self.confirm():
            e.ignore()
            return
        self.timer.stop()
        self.pending = None
        if self.worker:
            self.worker.stop.set()
            self.worker.wait()
        e.accept()
