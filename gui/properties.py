from __future__ import annotations
from typing import Any
from .preferences import nodes_dialog
from core.objects import AnalyticSource, InfiniteLineCharge, IdealCapacitor
from core.constants import EPS_0
from PySide6.QtWidgets import QLineEdit, QHBoxLayout, QButtonGroup, QCheckBox
from utils.project_manager import TOOLS, TYPES, BodyCharge, PointCharge
from typing import TYPE_CHECKING
from .widgets import panel, label, edit, button, form, dialog, number

if TYPE_CHECKING:
    from .main_window import Window


def show_properties(self: "Window") -> None:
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
    if formula and not body and o.is_clipped:
        param = {"explicit": "x", "polar": "φ", "parametric": "t"}[o.mode]
        intervals = o.parameter_ranges
        spans = ", ".join(f"[{a:.6g}, {b:.6g}]" for a, b in intervals[:5])
        if len(intervals) > 5:
            spans += " …"
        warning = label(
            "Часть кривой исключена из-за координатных ограничений. "
            + (f"Учтённые интервалы {param} ≈ {spans}" if spans else "В пределах границ нет участков."),
            "hint",
        )
        warning.setWordWrap(True)
        warning.setStyleSheet("color:#ffb489")
        col.addWidget(warning)
        diagnostics.extend(f"{param} ≈ [{a:.8g}, {b:.8g}]" for a, b in intervals[5:25])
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
