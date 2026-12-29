"""Переносимая сцена. Шаги в метрах, заряды в Кл."""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
from tempfile import NamedTemporaryFile
import math, json
import numpy as np
from core.objects import (
    InfiniteLineCharge,
    InfinitePlaneCharge,
    IdealCapacitor,
    PointCharge,
    FormulaCurveCharge,
    BezierCharge,
    FreehandCharge,
    FormulaBodyCharge,
    BezierBodyCharge,
    FreehandBodyCharge,
    ChargeObject,
    BodyCharge,
)
from core.settings import get_settings, AppSettings

TYPES: dict[str, type[ChargeObject]] = {
    c.__name__: c
    for c in (
        PointCharge,
        FormulaCurveCharge,
        BezierCharge,
        FreehandCharge,
        FormulaBodyCharge,
        BezierBodyCharge,
        FreehandBodyCharge,
        InfiniteLineCharge,
        InfinitePlaneCharge,
        IdealCapacitor,
    )
}
TOOLS: list[str] = [
    "Рука",
    "Точечный заряд",
    "Кривая по формуле",
    "Кривая Безье",
    "Кривая от руки",
    "Фигура по формуле",
    "Фигура Безье",
    "Фигура от руки",
    "Линии через точку",
]
PRESETS: list[str] = [
    "Диполь",
    "Два одноимённых заряда",
    "Заряженный отрезок",
    "Заряженное кольцо",
    "Заряженный диск",
    "Бесконечная нить",
    "Бесконечная плоскость",
    "Логарифмическая спираль",
    "Плоский конденсатор",
]


def preset(i: int) -> list[ChargeObject]:
    if i < 2:
        return [PointCharge("Заряд A", -3, 0, 1e-9), PointCharge("Заряд B", 3, 0, 1e-9 if i else -1e-9)]
    if i == 2:
        return [FormulaCurveCharge("Отрезок", param_min=-4, param_max=4)]
    if i == 3:
        return [FormulaCurveCharge("Кольцо", mode="polar", expr1="3", param_max=2 * math.pi)]
    if i == 4:
        return [FormulaBodyCharge("Диск", mode="polar", expr1="3")]
    if i == 5:
        return [InfiniteLineCharge("Нить")]
    if i == 6:
        return [InfinitePlaneCharge("Плоскость")]
    if i == 8:
        return [IdealCapacitor("Конденсатор")]
    return [FormulaCurveCharge("Спираль", mode="polar", expr1="0.32*exp(0.13*phi)", param_max=24)]


@dataclass
class Project:
    name: str = "Новый проект"
    width: float = 15.0
    height: float = 15.0
    spacing: float = 38.0
    equip: bool = False
    iso: bool = False
    level_count: float = 11
    volts: str = ""
    angles: str = ""
    angle_step: float = 30
    equip_labels: bool = True
    iso_labels: bool = True
    highlight_zero: bool = True
    equip_width: float = 1.15
    iso_width: float = 1.15
    probe: list[float] | None = None

    def has_field(self) -> bool:
        return bool(self.lines or self.iso or self.equip or self.probe or any(self.layers[:2]))

    lines: bool = False
    line_density: float = 18
    line_width: float = 1.4
    arrow: float = 16.0
    stroke: float = 1.25
    proportional: bool = False
    field_ref: float = 10.0
    auto: bool = True
    percentile: float = 98.0
    phi_min: float = -10.0
    phi_max: float = 10.0
    nonlinear: bool = True
    legend: bool = True
    curve: float = 0.1
    body: float = 0.15
    grid: float = 0.2
    tick: float = 1.0
    preview: bool = True
    quality: int = 1
    custom: list[float] = field(default_factory=lambda: [0.3, 0.45, 0.6])
    layers: list[bool] = field(default_factory=lambda: [True, True, True, True, True, False])

    def steps(self, draft: bool) -> list[float]:
        normal: list[float] = [self.curve, self.body, self.grid]
        if not draft:
            return normal
        if self.quality == 3:
            return self.custom
        return [v * (1.5, 3.0, 6.0)[self.quality] for v in normal]

    def validate(self) -> None:
        from core.contours import numbers

        if any(
            type(b) is not bool
            for b in (self.equip, self.iso, self.equip_labels, self.iso_labels, self.highlight_zero)
        ):
            raise ValueError("Некорректные флаги линий")
        for text in (self.volts, self.angles):
            if type(text) is not str:
                raise ValueError("Требуется строка уровней")
            if text.strip():
                numbers(text)
        for val, low, high in (
            (self.level_count, 1, 48),
            (self.angle_step, 4, 180),
            (self.equip_width, 0.25, 8),
            (self.iso_width, 0.25, 8),
        ):
            if type(val) not in (int, float) or not low <= val <= high:
                raise ValueError("Проверьте диапазоны параметров линий")
        if self.level_count % 1:
            raise ValueError("Количество уровней должно быть целым")
        if self.probe is not None and (
            not isinstance(self.probe, list)
            or len(self.probe) != 2
            or any(type(a) not in (int, float) or not math.isfinite(a) for a in self.probe)
        ):
            raise ValueError("Некорректная точка")
        if (
            type(self.lines) is not bool
            or type(self.line_density) not in (int, float)
            or type(self.line_width) not in (int, float)
            or not 4 <= self.line_density <= 40
            or self.line_density % 1
            or not 0.25 <= self.line_width <= 8
        ):
            raise ValueError("Плотность линий — целое число от 4 до 40, толщина — от 0,25 до 8 пикселей.")
        if max(self.width, self.height) > 15:
            raise ValueError("Максимальный размер полотна — 15 × 15 м")
        if not all(type(v) is bool for v in (self.proportional, self.auto, self.nonlinear, self.legend)):
            raise ValueError("Проверьте параметры отображения")
        if not all(
            type(v) in (float, int) and math.isfinite(v)
            for v in (
                self.spacing,
                self.arrow,
                self.stroke,
                self.field_ref,
                self.percentile,
                self.phi_min,
                self.phi_max,
            )
        ):
            raise ValueError("Нужны конечные числа")
        if not (
            10 <= self.spacing <= 250
            and 3 <= self.arrow <= 200
            and 0.25 <= self.stroke <= 10
            and self.field_ref > 0
        ):
            raise ValueError(
                "Шаг стрелок 10–250, длина 3–200, толщина 0,25–10 пикселей. Опорное поле положительно."
            )
        if not (0 < self.percentile <= 100 and self.phi_min < 0 < self.phi_max):
            raise ValueError("Процентиль от 0 до 100, кроме 0. Диапазон должен включать ноль внутри.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Укажите название проекта")
        if (
            type(self.quality) != int
            or self.quality not in range(4)
            or len(self.custom) != 3
            or len(self.layers) != 6
            or not all(type(v) == bool for v in [*self.layers, self.preview])
        ):
            raise ValueError("Проверьте параметры просмотра")
        for value in (self.width, self.height, self.tick, self.grid, self.curve, self.body, *self.custom):
            if type(value) not in (int, float) or not 1e-6 <= value <= 100000:
                raise ValueError("Размеры и шаги должны быть положительными")
        for h in (self.grid, self.custom[2]):
            if (math.ceil(self.width / h) + 1) * (math.ceil(self.height / h) + 1) > 1000000:
                raise ValueError("Слишком плотная сетка поля. Увеличьте шаг до 1 млн узлов или меньше.")


def save_project(path: str, p: Project, objects: list[ChargeObject]) -> None:
    p.validate()
    cfg: dict = get_settings().to_dict()
    data: dict = {
        "version": 1,
        "project": asdict(p),
        "calculation": {k: cfg[k] for k in ("discretization", "refinement")},
        "objects": [{"data": o.to_dict(), "own_step": getattr(o, "own_step", False)} for o in objects],
    }
    raw: str = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    with NamedTemporaryFile(dir=Path(path).parent, delete=False) as file:
        tmp: Path = Path(file.name)
    try:
        tmp.write_text(raw, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_project(path: str) -> tuple[Project, list[ChargeObject], AppSettings]:
    if Path(path).stat().st_size > 32_000_000:
        raise ValueError("Файл больше 32 МБ")
    data: dict = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data["version"] != 1:
        raise ValueError("Неизвестный формат")
    p: Project = Project(**data["project"])
    # Старые сцены открываем с уменьшенной областью без переноса объектов.
    if "spacing" not in data["project"]:
        p.width = min(p.width, 15.0)
        p.height = min(p.height, 15.0)
    p.validate()
    cfg: AppSettings = get_settings().updated(
        **{k: data["calculation"][k] for k in ("discretization", "refinement")}
    )
    objects: list[ChargeObject] = []
    for item in data["objects"]:
        params: dict = item["data"].copy()
        cls = TYPES[params.pop("type")]
        obj: ChargeObject = cls(**params)
        obj.own_step = bool(item["own_step"])
        if not np.isfinite([obj.x0, obj.y0]).all():
            raise ValueError("Некорректный центр")
        if hasattr(obj, "nodes"):
            obj._nodes_signature()
        if hasattr(obj, "points") and (obj.points.ndim != 2 or obj.points.shape[1] != 2):
            raise ValueError("Неверные точки")
        if hasattr(obj, "mode") and obj.mode not in (
            ["parametric", "polar"] if isinstance(obj, BodyCharge) else ["parametric", "explicit", "polar"]
        ):
            raise ValueError("Неверный режим")
        objects.append(obj)
    return p, objects, cfg
