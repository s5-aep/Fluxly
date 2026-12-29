"""Настройки слоя поля и всей программы. Диалоги работают с копиями."""

from __future__ import annotations
from dataclasses import replace
from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QWidget,
    QTabWidget,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QVBoxLayout,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QPushButton,
    QComboBox,
    QCheckBox,
    QColorDialog,
    QLineEdit,
    QMessageBox,
    QLabel,
)
import math

DEFAULT = {
    "Панели": "#242529",
    "Верхняя панель": "#292a2f",
    "Акцент": "#82b5ff",
    "Текст": "#d9dce3",
    "Фон окна": "#111216",
    "Кнопки": "#313339",
    "Ноль / полотно": "#131822",
    "Отрицательный φ": "#1c64d0",
    "Положительный φ": "#c1493c",
    "Сетка": "#d2def2",
    "Оси": "#d2def2",
    "Стрелки E": "#e7effe",
    "Отрицательный q": "#68bcff",
    "Положительный q": "#ff775d",
    "Нулевой q": "#a0abbc",
    "Выделение": "#ffd786",
    "Узлы Безье": "#ffcd75",
    "Контур": "#d2e0f6",
    "Силовые линии": "#fff1bd",
    "Эквипотенциали": "#8cecff",
    "Нулевой потенциал": "#ffffff",
    "Изоклины": "#ff9fcd",
    "Линии через точку": "#ffe060",
}
THEMES = {
    "Graphite": DEFAULT,
    "Midnight": dict(
        DEFAULT,
        Панели="#161e31",
        Акцент="#66ddee",
        Кнопки="#24334d",
        **{"Верхняя панель": "#19253a", "Фон окна": "#090e1b", "Ноль / полотно": "#101828"},
    ),
    "Lavender": dict(
        DEFAULT,
        Панели="#2c263a",
        Акцент="#c9afff",
        Кнопки="#443859",
        **{
            "Верхняя панель": "#362e49",
            "Фон окна": "#161320",
            "Ноль / полотно": "#201b2d",
            "Отрицательный φ": "#7659d1",
        },
    ),
    "Rose": dict(
        DEFAULT,
        Панели="#32232d",
        Акцент="#ffafd1",
        Кнопки="#493340",
        **{
            "Верхняя панель": "#402d39",
            "Фон окна": "#1d1118",
            "Ноль / полотно": "#23151d",
            "Положительный φ": "#c83775",
        },
    ),
}


def load_colors() -> dict[str, str]:
    store = QSettings("Fluxly", "Palette")
    return {k: store.value(str(i), v) for i, (k, v) in enumerate(DEFAULT.items())}


def theme_style(style: str, colors: dict) -> str:
    for key in list(DEFAULT)[:6]:
        style = style.replace(DEFAULT[key], colors[key])
    for key in ("#94baff", "#79b4ff", "#639fe9", "#a6cfff", "#b5d8ff", "#487dc1", "#41628a", "#41699a"):
        style = style.replace(key, colors["Акцент"])
    for key in ("#253e5a", "#264870", "#345e93", "#354660", "#335d88"):
        style = style.replace(key, QColor(colors["Акцент"]).darker(340).name())
    return style


def colors_dialog(w) -> None:
    box = QDialog(w)
    box.setWindowTitle("Оформление Fluxly")
    root = QVBoxLayout(box)
    combo = QComboBox()
    combo.addItems([*THEMES, "Своя палитра"])
    combo.setCurrentIndex(4)
    root.addWidget(combo)
    colors = w.colors.copy()
    grid = QGridLayout()
    root.addLayout(grid)
    buttons = []

    def draw() -> None:
        for b, v in zip(buttons, colors.values()):
            b.setText(v)
            b.setStyleSheet(
                f"background:{v};color:{'#17171a' if QColor(v).lightness()>145 else 'white'};border:1px solid #676977"
            )

    def pick(key: str) -> None:
        color = QColorDialog.getColor(QColor(colors[key]), box, key)
        if color.isValid():
            colors[key] = color.name()
            combo.setCurrentIndex(4)
            draw()

    for i, k in enumerate(colors):
        b = QPushButton()
        buttons.append(b)
        b.clicked.connect(lambda _, key=k: pick(key))
        grid.addWidget(QLabel(k), i % 9, i // 9 * 2)
        grid.addWidget(b, i % 9, i // 9 * 2 + 1)

    def switch(name: str) -> None:
        if name in THEMES:
            colors.update(THEMES[name])
            draw()

    combo.currentTextChanged.connect(switch)
    draw()
    actions = QDialogButtonBox(
        QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
    )
    actions.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
        lambda: (combo.setCurrentIndex(0), switch("Graphite"))
    )
    actions.accepted.connect(box.accept)
    actions.rejected.connect(box.reject)
    root.addWidget(actions)
    if box.exec():
        prefs = QSettings("Fluxly", "Palette")
        for i, v in enumerate(colors.values()):
            prefs.setValue(str(i), v)
        recolor = any(
            w.colors[k] != colors[k] for k in ("Ноль / полотно", "Положительный φ", "Отрицательный φ")
        )
        w.colors = colors
        w.restyle()
        if recolor:
            w.refresh(False)
        else:
            w.canvas.update()


def project_dialog(w) -> None:
    p = w.project
    box = QDialog(w)
    box.setWindowTitle("Параметры проекта")
    box.setMinimumWidth(475)
    root = QVBoxLayout(box)
    tabs = QTabWidget()
    root.addWidget(tabs)
    edits = {}
    for name, rows in [
        ("Полотно", [("name", "Название"), ("width", "Ширина, до 15 м"), ("height", "Высота, до 15 м")]),
        (
            "Потенциал φ",
            [
                ("auto", "Автоматический диапазон"),
                ("percentile", "Процентиль |φ|, %"),
                ("phi_min", "Нижний предел, В"),
                ("phi_max", "Верхний предел, В"),
                ("nonlinear", "Нелинейная шкала"),
                ("legend", "Показывать легенду"),
            ],
        ),
        (
            "Силовые линии",
            [
                ("lines", "Показывать линии E"),
                ("line_density", "Плотность (4–40)"),
                ("line_width", "Толщина, пикс. (0,25–8)"),
            ],
        ),
        (
            "Эквипотенциали",
            [
                ("equip", "Показывать линии φ"),
                ("level_count", "Авто · уровней (1–48)"),
                ("volts", "Вручную, В · например -5 0 5"),
                ("equip_width", "Толщина, пикс. (0,25–8)"),
                ("highlight_zero", "Выделять нулевой уровень"),
                ("equip_labels", "Подписывать значения"),
            ],
        ),
        (
            "Изоклины",
            [
                ("iso", "Показывать изоклины"),
                ("angle_step", "Авто · шаг угла (4–180°)"),
                ("angles", "Вручную, ° · например 0 45 90"),
                ("iso_width", "Толщина, пикс. (0,25–8)"),
                ("iso_labels", "Подписывать углы"),
            ],
        ),
        (
            "Векторы E",
            [
                ("spacing", "Расстояние, пикс."),
                ("arrow", "Длина, пикс."),
                ("stroke", "Толщина, пикс."),
                ("proportional", "Длина пропорциональна |E|"),
                ("field_ref", "Поле при полной длине, В/м"),
            ],
        ),
    ]:
        view = QWidget()
        f = QFormLayout(view)
        tabs.addTab(view, name)
        for k, title in rows:
            value = getattr(p, k)
            if type(value) == bool:
                e = QCheckBox()
                e.setChecked(value)
            else:
                e = QLineEdit(str(value))
            if k in ("volts", "angles"):
                e.setPlaceholderText("Пусто — автоматически")
                e.setToolTip("Числа через пробел, дробная часть через точку. До 48 значений.")
            edits[k] = e
            f.addRow(title, e)
        if name == "Потенциал φ":
            b = QPushButton("Зафиксировать текущую шкалу")
            b.setEnabled(w.field is not None)

            def freeze() -> None:
                if not w.field:
                    return
                edits["auto"].setChecked(False)
                for k, v in zip(["phi_min", "phi_max"], w.field[3]):
                    edits[k].setText(str(v))

            b.clicked.connect(freeze)
            f.addRow(b)

    def enabled() -> None:
        auto = edits["auto"].isChecked()
        edits["percentile"].setEnabled(auto)
        for k in ("phi_min", "phi_max"):
            edits[k].setEnabled(not auto)
        edits["field_ref"].setEnabled(edits["proportional"].isChecked())

    for k in ("auto", "proportional"):
        edits[k].toggled.connect(enabled)
    enabled()

    def commit() -> None:
        try:
            values = {
                k: (
                    e.isChecked()
                    if isinstance(e, QCheckBox)
                    else (
                        e.text().strip()
                        if k in ("name", "volts", "angles")
                        else float(e.text().replace(",", "."))
                    )
                )
                for k, e in edits.items()
            }
            project = replace(p, **values)
            project.validate()
        except ValueError as exc:
            QMessageBox.warning(box, "Проверьте значения", str(exc))
            return
        w.project = project
        w.sync()
        if (p.width, p.height) != (project.width, project.height):
            w.canvas.reset()
        style = (
            "equip_width",
            "iso_width",
            "line_width",
            "highlight_zero",
            "iso_labels",
            "equip_labels",
            "spacing",
            "arrow",
            "stroke",
            "field_ref",
            "proportional",
            "legend",
        )
        if replace(p, **{k: getattr(project, k) for k in style}) == project:
            w.dirty = True
            w.canvas.update()
        elif (p.width, p.height, p.auto, p.percentile, p.phi_min, p.phi_max, p.nonlinear) == (
            project.width,
            project.height,
            project.auto,
            project.percentile,
            project.phi_min,
            project.phi_max,
            project.nonlinear,
        ):
            w.dirty = True
            w.render(False, reuse=True)
            w.canvas.update()
        else:
            w.refresh()
        box.accept()

    actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    root.addWidget(actions)
    actions.accepted.connect(commit)
    actions.rejected.connect(box.reject)
    box.exec()


def nodes_dialog(w, o) -> None:
    box = QDialog(w)
    box.setWindowTitle("Узлы Безье • метры")
    box.resize(730, 400)
    root = QVBoxLayout(box)
    root.addWidget(QLabel("Позиции относительно центра объекта. Ручки заданы смещениями от узла."))
    table = QTableWidget(len(o.nodes), 6)
    table.setHorizontalHeaderLabels(["X", "Y", "Вход X", "Вход Y", "Выход X", "Выход Y"])
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    root.addWidget(table)
    keys = ("pos", "handle_in", "handle_out")
    for i, node in enumerate(o.nodes):
        for j, k in enumerate(keys):
            for m in range(2):
                table.setItem(i, j * 2 + m, QTableWidgetItem(str(float(node[k][m]))))

    def select() -> None:
        w.canvas.highlight = table.currentRow()
        w.canvas.update()

    table.itemSelectionChanged.connect(select)

    def commit() -> None:
        try:
            nodes = []
            for i in range(len(o.nodes)):
                values = [float(table.item(i, j).text().replace(",", ".")) for j in range(6)]
                if not all(map(math.isfinite, values)):
                    raise ValueError
                nodes.append({k: tuple(values[j * 2 : j * 2 + 2]) for j, k in enumerate(keys)})
            o.nodes = nodes
            box.accept()
        except ValueError:
            QMessageBox.warning(box, "Узлы", "Введите конечные числа.")

    actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    root.addWidget(actions)
    actions.accepted.connect(commit)
    actions.rejected.connect(box.reject)
    saved = box.exec()
    w.canvas.highlight = -1
    w.canvas.update()
    if saved:
        w.refresh()
