"""Окно Fluxly. Редактор передаёт в рабочий поток только снимки массивов."""

from __future__ import annotations
from typing import Callable, Any
from dataclasses import replace
from pathlib import Path
from .tools import ToolButton, KEYS
import math
from copy import copy
from .preferences import project_dialog, colors_dialog, nodes_dialog, theme_style, load_colors
from core.objects import AnalyticSource, InfiniteLineCharge, IdealCapacitor
from core.physics_engine import _serial
from core.constants import EPS_0
import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF
from PySide6.QtGui import QPolygonF, QShortcut, QKeySequence, QCloseEvent
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGridLayout,
    QFrame,
    QScrollArea,
    QPushButton,
    QButtonGroup,
    QListWidget,
    QCheckBox,
    QComboBox,
    QMessageBox,
    QFileDialog,
    QDialog,
    QDialogButtonBox,
    QApplication,
    QSplitter,
    QSizePolicy,
)
from core.settings import get_settings, apply_settings, save_settings
from core.render_worker import FieldWorker
from utils.project_manager import (
    Project,
    TOOLS,
    PRESETS,
    TYPES,
    preset,
    load_project,
    save_project,
    ChargeObject,
    BodyCharge,
    PointCharge,
)
from .canvas import Canvas

STYLE = """
QWidget{background:#242529;color:#d9dce3;font-family:'Segoe UI','DejaVu Sans';font-size:12px}
QMainWindow,QSplitter::handle,QWidget#base{background:#111216}
QWidget#bar{background:#292a2f}
QLabel{background:transparent}
QLabel#brand{color:#94baff;font-size:19px;font-weight:700}
QLabel#title{font-weight:600;color:#ecedf4;font-size:13px}
QLabel#hint{color:#9ba6b7;font-size:11px}
QLabel#blue{color:#82b5ff;font-size:12px}
QPushButton{background:#313339;border:1px solid #3c3e44;padding:5px 8px;border-radius:4px}
QPushButton:hover{background:#414652;color:white}
QPushButton:checked,QPushButton#primary{background:#264870;color:#b5d8ff;border-color:#487dc1}
QPushButton#primary:hover{background:#345e93}
QPushButton#tool{background:transparent;border:1px solid transparent;padding:0}
QPushButton#tool:hover{background:#41454c}
QPushButton#tool:checked{background:#253e5a;border-color:#41628a}
QPushButton#preset{text-align:left;padding:7px;background:#2c2e34;border:0}
QPushButton#preset:hover{background:#354966}
QListWidget,QScrollArea{border:0;background:#242529;outline:none}
QListWidget::item{padding:9px 5px;border-bottom:1px solid #303239}
QListWidget::item:selected{background:#354660;color:#e4edff}
QLineEdit,QComboBox{background:#191b20;border:1px solid #41434b;color:#a6cfff;padding:4px;border-radius:3px;min-height:16px}
QLineEdit:focus{border-color:#639fe9}
QComboBox QAbstractItemView{selection-background-color:#335d88}
QCheckBox{spacing:5px}
QCheckBox::indicator{width:12px;height:12px;border:1px solid #62666f;border-radius:3px;background:#181b20}
QCheckBox::indicator:checked{background:#79b4ff;border:2px solid #41699a;width:10px;height:10px}
QScrollBar:vertical{background:#222328;width:9px}
QScrollBar::handle:vertical{background:#50545e;border-radius:4px;min-height:20px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0}
QToolTip{color:white;background:#2a2d34;border:1px solid #515866}
"""
STEPS = ["Кривые, м", "Фигуры, м", "Поле, м"]


def panel(horizontal: bool = False, pad: int = 9, gap: int = 6) -> tuple[QWidget, Any]:
    widget = QWidget()
    layout = QHBoxLayout(widget) if horizontal else QVBoxLayout(widget)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(gap)
    return widget, layout


def label(title: str, style: str = "title") -> QLabel:
    l = QLabel(title)
    l.setObjectName(style)
    l.setTextFormat(Qt.PlainText)
    return l


def button(title: str, callback: Callable, style: str = "") -> QPushButton:
    b = QPushButton(title)
    b.setObjectName(style)
    b.clicked.connect(lambda _: callback())
    return b


def edit(v: Any, width: int = 0) -> QLineEdit:
    e = QLineEdit(str(v))
    e.setMinimumWidth(36)
    if width:
        e.setFixedWidth(width)
    return e


def number(s: str) -> float:
    val = float(s.replace(",", "."))
    if not math.isfinite(val):
        raise ValueError("Введите конечное число")
    return val


def form() -> QFormLayout:
    f = QFormLayout()
    f.setSpacing(7)
    f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    return f


def dialog(w: QWidget, title: str, items: dict[str, Any], apply: Callable) -> None:
    box = QDialog(w)
    box.setWindowTitle(title)
    box.setMinimumWidth(395)
    layout = QVBoxLayout(box)
    fields = form()
    layout.addLayout(fields)
    edits = {k: edit(v) for k, v in items.items()}
    for k, item in edits.items():
        fields.addRow(k, item)
    actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    layout.addWidget(actions)
    actions.rejected.connect(box.reject)

    def commit() -> None:
        try:
            apply([e.text().strip() for e in edits.values()])
            box.accept()
        except Exception as exc:
            QMessageBox.warning(box, "Проверьте значения", str(exc))

    actions.accepted.connect(commit)
    box.exec()


class Window(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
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
        self.checks = []
        for i, title in enumerate(
            ["φ  Потенциал", "E  Векторы", "Объекты", "Заряды", "Сетка", "Привязка"]
        ):
            c = QCheckBox(title)
            c.clicked.connect(self.visibility)
            layers.addWidget(c, i // 2, i % 2)
            self.checks.append(c)
        self.tick = edit("1", 58)
        layers.addWidget(label("Сетка, м", "hint"), 3, 0)
        layers.addWidget(self.tick, 3, 1)
        self.tick.editingFinished.connect(self.steps_changed)
        bar.addStretch()
        pre = QVBoxLayout()
        bar.addLayout(pre)
        self.preview = QCheckBox("При переносе")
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

    def visibility(self) -> None:
        self.project.layers = [b.isChecked() for b in self.checks]
        self.project.preview = self.preview.isChecked()
        self.enabled()
        self.dirty = True
        self.canvas.update()
        if self.field is None and any(self.project.layers[:2]):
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
            ("performance", "object_cache_size", "Разбиений в кэше"),
            ("display", "closure_radius_px", "Радиус замыкания, пикс."),
            ("display", "pick_radius_px", "Радиус захвата, пикс."),
        ]

        def apply(vals: list[str]) -> None:
            edits: dict = {}
            for (section, key, title), v in zip(pairs, vals):
                edits.setdefault(section, {})[key] = int(v)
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
        sx, sy, q, exact = self.snapshot
        a, b = np.array([x]), np.array([y])
        if q.size:
            phi, gx, gy = _serial(a, b, sx, sy, q)
            ex, ey = -gx, -gy
        else:
            phi, ex, ey = np.zeros((3, 1))
        for source in exact:
            v, u, z = source.contribution(a, b)
            phi += v
            ex += u
            ey += z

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
        hint = (
            "Тяните за центр объекта или пустое место. Колесо меняет масштаб, Home возвращает общий вид."
        )
        if i in (4, 7):
            hint = "Щелчок ставит узел, протяжка задаёт ручки. ПКМ, Esc или Enter — завершить. Первый узел — замкнуть. Backspace — убрать узел."
        if i in (2, 3, 6):
            hint = "Щёлкните на полотне, чтобы задать центр. Параметры появятся справа."
        if i in (5, 8):
            hint = "Рисуйте с зажатой левой кнопкой." + (
                " Закончите в кружке у начала контура." if i == 8 else ""
            )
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
        old = self.scroll.takeWidget()
        if old:
            old.deleteLater()
        box, col = panel(False, 11, 8)
        self.scroll.setWidget(box)
        o = self.selected
        if not o:
            col.addWidget(label("Свойства"))
            col.addWidget(label("Выберите объект на полотне", "hint"))
            col.addStretch()
            return
        idx = list(TYPES).index(type(o).__name__) + 1
        exact = isinstance(o, AnalyticSource)
        col.addWidget(label(o.title if exact else TOOLS[idx], "blue"))
        name = edit(o.name)
        col.addWidget(name)
        f = form()
        col.addLayout(f)
        fields: dict[str, QLineEdit] = {}

        def put(key: str, title: str, value: Any) -> None:
            e = edit(value)
            fields[key] = e
            f.addRow(title, e)

        put("x0", "X центра, м", f"{o.x0:.8g}")
        put("y0", "Y центра, м", f"{o.y0:.8g}")
        point = isinstance(o, PointCharge)
        body = isinstance(o, BodyCharge)
        formula = hasattr(o, "mode")
        if hasattr(o, "nodes"):
            f.addRow(button("Координаты узлов и ручек…", lambda: nodes_dialog(self, o)))
        if formula:
            group = QButtonGroup(box)
            modes = QHBoxLayout()
            modes.setSpacing(2)
            f.addRow(modes)
            for key, title in [
                ("explicit", "Явный"),
                ("parametric", "Параметрический"),
                ("polar", "Полярный"),
            ]:
                if body and key == "explicit":
                    continue
                b = button(title, lambda k=key: self.mode(o, k))
                b.setStyleSheet("padding:4px 3px;font-size:11px")
                group.addButton(b)
                b.setCheckable(True)
                b.setChecked(o.mode == key)
                modes.addWidget(b)
            box.group = group
            put("expr1", {"explicit": "y(x)", "polar": "r(φ)", "parametric": "x(t)"}[o.mode], o.expr1)
            if o.mode == "parametric":
                put("expr2", "y(t)", o.expr2)
            v = {"explicit": "x", "polar": "φ, рад", "parametric": "t"}[o.mode]
            put("param_min", "От · " + v, o.param_min)
            put("param_max", "До · " + v, o.param_max)

            coords = {"explicit": "y", "parametric": "xy", "polar": "r"}[o.mode]

            def change_bounds() -> None:
                ranges: dict = {}
                for coord in coords:
                    pair = getattr(o, coord + "_bounds") or (None, None)
                    for tag, value in zip([" мин.", " макс."], pair):
                        ranges[coord + tag + " (м)"] = "" if value is None else value

                def set_bounds(vals: list[str]) -> None:
                    limits = [number(t) if t else None for t in vals]
                    for lo, hi in zip(limits[::2], limits[1::2]):
                        if lo is not None and hi is not None and lo > hi:
                            raise ValueError("Минимум превышает максимум")
                    for i, coord in enumerate(coords):
                        setattr(o, coord + "_bounds", tuple(limits[i * 2 : i * 2 + 2]))

                dialog(self, "Локальные границы • пусто = без ограничения", ranges, set_bounds)
                self.refresh()

            f.addRow(button("Границы " + ", ".join(coords) + "…", change_bounds))
        if hasattr(o, "closed"):
            closure = QCheckBox("Замкнуть кривую")
            closure.setChecked(o.closed)
            f.addRow(closure)
        if exact:
            put(
                "density",
                "λ, нКл/м" if isinstance(o, InfiniteLineCharge) else "σ, нКл/м²",
                o.density * 1e9,
            )
            put("angle", "Наклон, °", o.angle)
            if isinstance(o, IdealCapacitor):
                put("separation", "Зазор, м", o.separation)
            if isinstance(o, InfiniteLineCharge):
                put("reference", "Радиус φ = 0, м", o.reference)
        elif point:
            put("q", "Заряд, нКл", f"{o.q*1e9:.10g}")
        else:
            total = QCheckBox("Задать общий заряд")
            total.setChecked(o.total_charge_val is not None)
            f.addRow(total)
            attr = "sigma_expr" if body else "rho_expr"
            put(attr, "σ, Кл/м²" if body else "λ, Кл/м", getattr(o, attr))
            put(
                "total_charge_val",
                "Q, нКл",
                f"{o.total_charge_val*1e9:.10g}" if total.isChecked() else "1",
            )
            variables = "x, y, r, phi, theta" if body else "x, y, s"
            if formula and not body:
                variables += ", t" + (", r, phi, theta" if o.mode == "polar" else "")
            hint = label("Переменные: " + variables, "hint")
            hint.setWordWrap(True)
            hint.setToolTip(
                "Координаты локальные. s — длина дуги, t — параметр, phi и theta — угол в радианах."
            )
            f.addRow(hint)
            own = QCheckBox("Свой шаг разбиения")
            own.setChecked(getattr(o, "own_step", False))
            f.addRow(own)
            put("default_max_dl", "Шаг, м", self.step(o, False))

            def enable() -> None:
                fields[attr].setEnabled(not total.isChecked())
                fields["total_charge_val"].setEnabled(total.isChecked())
                fields["default_max_dl"].setEnabled(own.isChecked())

            total.toggled.connect(enable)
            own.toggled.connect(enable)
            enable()

        def commit() -> None:
            try:
                changes: dict = {}
                for key, e in fields.items():
                    if not e.isEnabled():
                        continue
                    value = e.text().strip()
                    changes[key] = (
                        value
                        if key in ["expr1", "expr2", "rho_expr", "sigma_expr"]
                        else number(value) * (1e-9 if key in ["q", "total_charge_val", "density"] else 1)
                    )
                if changes.get("default_max_dl", 1) <= 0:
                    raise ValueError("Нужен положительный шаг")
                if min(changes.get("separation", 1), changes.get("reference", 1)) <= 0:
                    raise ValueError("Нужен положительный размер")
                if not point and not exact:
                    o.own_step = own.isChecked()
                    if not total.isChecked():
                        o.total_charge_val = None
                if hasattr(o, "closed"):
                    o.closed = closure.isChecked()
                o.name = name.text().strip() or o.name
                for k, v in changes.items():
                    setattr(o, k, v)
                self.refresh()
            except ValueError as exc:
                self.info.setText("Проверьте значения. " + str(exc))

        for e in [name, *fields.values()]:
            e.returnPressed.connect(commit)
        col.addWidget(button("Применить изменения", commit, "primary"))
        col.addSpacing(6)
        col.addWidget(label("Результаты"))
        if exact:
            info = label(
                "Аналитическая модель. Координаты центра задают точку на прямой. Угол отсчитывается от оси X.",
                "hint",
            )
            info.setWordWrap(True)
            col.addWidget(info)
            if isinstance(o, IdealCapacitor):
                col.addWidget(label(f"|Δφ| = {abs(o.density)*o.separation/EPS_0:.5g} В", "blue"))
            col.addStretch()
            return
        diagnostics = o.diagnostic_points()
        if diagnostics:
            details = label("\n".join(diagnostics), "hint")
            details.setWordWrap(True)
            details.hide()
            col.addWidget(
                button("Проблемные участки   ▾", lambda: details.setVisible(not details.isVisible()))
            )
            col.addWidget(details)
        if not o.is_valid:
            msg = label(o.error_message or "Ошибка", "hint")
            msg.setWordWrap(True)
            msg.setStyleSheet("color:#ff997a")
            col.addWidget(msg)
        else:
            rows = [("Общий заряд", f"{o.total_charge*1e9:.5g} нКл")]
            if not point:
                rows.extend(
                    [
                        (
                            "Площадь" if body else "Длина",
                            f"{o.area if body else o.length:.5g} " + ("м²" if body else "м"),
                        ),
                        ("Элементов", f"{o.element_count:,}".replace(",", " ")),
                        ("Шаг, макс.", f"{o.effective_max_dl:.5g} м"),
                        ("Лимит сетки", "Да" if o.is_resolution_limited else "Нет"),
                    ]
                )
            for title, val in rows:
                line, r = panel(True, 0)
                r.addWidget(label(title, "hint"))
                r.addStretch()
                r.addWidget(label(val, "blue"))
                col.addWidget(line)
            for flag, title in [
                (o.has_invalid_density, "Есть неопределённые значения плотности"),
                (o.has_discontinuities, "Обнаружены разрывы"),
                (o.is_sampling_limited, "Достигнут предел уточнения"),
            ]:
                if flag:
                    l = label(title, "hint")
                    l.setWordWrap(True)
                    l.setStyleSheet("color:#ffbc74")
                    col.addWidget(l)
            x, y, q = o.get_elements(self.step(o, False))
            data = [("x, м", x), ("y, м", y), ("Δq, Кл", q)]
            if not point:
                data.append(("ΔS, м²", o.dS) if body else ("Δl, м", o.dl))
            more = label(
                "Минимум … максимум\n"
                + "\n".join(f"{key}    {min(a):.4g} … {max(a):.4g}" for key, a in data),
                "hint",
            )
            more.setWordWrap(True)
            more.hide()
            col.addWidget(button("Подробности   ▾", lambda: more.setVisible(not more.isVisible())))
            col.addWidget(more)
        col.addStretch()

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

    def refresh(self, dirty: bool = True) -> None:
        self.timer.stop()
        self.dirty |= dirty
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

    def render(self, draft: bool) -> None:
        self.version += 1
        self.pending = None
        if self.worker and not draft:
            self.worker.stop.set()
        exact = [copy(o) for o in self.objects if isinstance(o, AnalyticSource) and o.is_valid]
        parts = []
        for o in self.objects:
            if isinstance(o, AnalyticSource):
                continue
            if draft and not self.visual[o][2]:
                continue
            part = o.get_elements(self.step(o, draft))
            if len(part[0]):
                parts.append(part)
        sx, sy, q = (np.concatenate(a) for a in zip(*parts)) if parts else (np.empty(0),) * 3
        keep = q != 0
        self.snapshot = (sx[keep], sy[keep], q[keep], exact)
        if not any(self.project.layers[:2]):
            self.elapsed.setText("Поле скрыто")
            return
        if not parts and not exact:
            self.elapsed.setText("Нет активных источников")
            self.field = None
            return
        p = self.project
        self.pending = (
            self.version,
            p.width,
            p.height,
            p.steps(draft)[2],
            parts,
            draft,
            copy(p),
            self.colors.copy(),
            exact,
        )
        self.elapsed.setText("Предпросмотр…" if draft else "Расчёт…")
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
        self.field = result
        self.elapsed.setText(("Черновик" if result[-1] else "Поле") + f"  {result[-2]*1000:.1f} мс  ")
        self.canvas.update()

    def failed(self, v: int, msg: str) -> None:
        if v == self.version:
            self.info.setText(msg)
            self.elapsed.setText("Ошибка расчёта")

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
        f, _ = QFileDialog.getSaveFileName(
            self, "Снимок полотна", self.project.name + ".png", "PNG (*.png)"
        )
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
