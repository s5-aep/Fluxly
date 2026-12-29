"""Настройки Fluxly. Изменения применяются сразу, запись на диск явная.

Пример:
    from core import settings
    settings.update_settings(discretization={"max_body_cells": 15000})
    settings.save_settings()
"""

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
import json
import warnings

SETTINGS_PATH: Path = Path(__file__).resolve().parent.parent / "settings.json"


@dataclass(frozen=True)
class DiscretizationSettings:
    default_max_dl: float = 0.1
    min_max_dl: float = 1e-6
    max_curve_pieces: int = 20000
    max_body_cells: int = 10000
    max_geometry_points: int = 50000
    rough_formula_points: int = 512
    rough_bezier_points: int = 32


@dataclass(frozen=True)
class RefinementSettings:
    max_refinement_depth: int = 12
    max_body_refinement_depth: int = 12
    boundary_extra_depth: int = 1
    curvature_tolerance: float = 0.01
    max_jump_meters: float = 40.0
    closure_tolerance: float = 1e-8


@dataclass(frozen=True)
class PerformanceSettings:
    field_cache: bool = True
    preview_cache: bool = True
    field_cache_mib: int = 256
    object_cache_size: int = 3
    formula_cache_size: int = 256


@dataclass(frozen=True)
class DisplaySettings:
    max_visible_curve_points: int = 1000
    max_visible_body_points: int = 1500
    target_fps: int = 60
    handle_radius_px: int = 7
    pick_radius_px: int = 14
    closure_radius_px: int = 12
    show_grid: bool = True
    show_elements: bool = True


@dataclass(frozen=True)
class AppSettings:
    discretization: DiscretizationSettings = DiscretizationSettings()
    refinement: RefinementSettings = RefinementSettings()
    performance: PerformanceSettings = PerformanceSettings()
    display: DisplaySettings = DisplaySettings()

    def validate(self) -> None:
        """Проверяем все разделы до замены текущих настроек."""
        for section in fields(self):
            group: Any = getattr(self, section.name)
            if not isinstance(group, section.type):
                raise ValueError(f"Неверный раздел {section.name}")
            for item in fields(group):
                value: Any = getattr(group, item.name)
                ok: bool = type(value) is item.type
                if item.type is float:
                    ok = type(value) in (float, int) and 0 < value <= 1e12
                if item.type is int:
                    ok = ok and (0 if item.name == "boundary_extra_depth" else 1) <= value <= 2_000_000
                if not ok:
                    raise ValueError(f"Недопустимое значение {section.name}.{item.name}")
        d, r = self.discretization, self.refinement
        if d.min_max_dl > d.default_max_dl or d.min_max_dl < 1e-15:
            raise ValueError("Недопустимые границы шага")
        if (
            min(d.rough_formula_points, d.rough_bezier_points) < 3
            or max(d.rough_formula_points, d.rough_bezier_points) > d.max_geometry_points
        ):
            raise ValueError("Проверьте число начальных точек и лимит геометрии")
        if (
            r.curvature_tolerance >= 1
            or max(r.max_refinement_depth, r.max_body_refinement_depth, r.boundary_extra_depth) > 48
        ):
            raise ValueError("Проверьте глубину уточнения и допуск изгиба")
        if self.performance.object_cache_size > 128 or self.performance.formula_cache_size > 16384:
            raise ValueError("Слишком большой кэш")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def updated(self, **sections: dict[str, Any]) -> "AppSettings":
        changes: dict[str, Any] = {}
        for key, values in sections.items():
            if key not in self.__dataclass_fields__ or not isinstance(values, dict):
                raise ValueError(f"Некорректный раздел {key}")
            try:
                changes[key] = replace(getattr(self, key), **values)
            except TypeError as exc:
                raise ValueError(f"Неизвестный параметр в разделе {key}") from exc
        result: AppSettings = replace(self, **changes)
        result.validate()
        return result


_current: AppSettings = AppSettings()


def get_settings() -> AppSettings:
    return _current


def apply_settings(settings: AppSettings) -> AppSettings:
    global _current
    settings.validate()
    _current = settings
    return settings


def update_settings(**sections: dict[str, Any]) -> AppSettings:
    return apply_settings(get_settings().updated(**sections))


def reset_settings() -> AppSettings:
    return apply_settings(AppSettings())


def save_settings(path: Path | str = SETTINGS_PATH) -> None:
    """Атомарная замена файла. При ошибке исходный файл остаётся целым."""
    target: Path = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temp: Path = Path(tmp.name)
    try:
        temp.write_text(
            json.dumps(_current.to_dict(), ensure_ascii=False, indent=4, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def load_settings(path: Path | str = SETTINGS_PATH, create: bool = True) -> AppSettings:
    """Повреждённые настройки не перезаписываем. Сохраняем рабочую конфигурацию."""
    target: Path = Path(path)
    try:
        data: Any = json.loads(target.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Ожидался JSON-объект")
        return apply_settings(AppSettings().updated(**data))
    except FileNotFoundError:
        if create:
            save_settings(target)
    except (OSError, ValueError, RecursionError) as exc:
        warnings.warn(f"Не удалось загрузить {target}: {exc}", RuntimeWarning)
    return get_settings()


# При импорте не создаём файлы в каталоге проекта.
load_settings(create=False)
