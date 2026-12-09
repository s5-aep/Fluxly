import math
import random
import tkinter as tk
import numpy as np

from core.objects import (
    DEFAULT_MAX_DL,
    BezierCharge,
    ChargeObject,
    FormulaCurveCharge,
    FreehandCharge,
    PointCharge,
)

WORLD_MIN: float = -30.0
WORLD_MAX: float = 30.0
BASE_BOUNDS_MIN: float = -10.0
BASE_BOUNDS_MAX: float = 10.0
CANVAS_SIZE: int = 1000
SIDE_PANEL_WIDTH: int = 270
HANDLE_RADIUS_PX: int = 7
PICK_RADIUS_PX: int = 14
MAX_DOTS_ON_CANVAS: int = 1500

# (Название, режим, expr1, expr2, p_min, p_max, rho_expr)
STRESS_PRESETS: list[tuple[str, str, str, str, float, float, str]] = [
    (
        "Шизо-пик узкий",
        "parametric",
        "t - 2.0",
        "18.0 * exp(-((t - 1.234) / 0.015) ** 2)",
        -6.0,
        6.0,
        "x^2+y^2",
    ),
    (
        "Шизо-игла + разрыв",
        "parametric",
        "2.0 * cos(t)",
        "12.0 * exp(-((t + 0.777) / 0.012) ** 2) + 0.5 / sin(t)",
        -4.0,
        4.0,
        "1e-9 * x * y",
    ),
    (
        "Спираль (плотная)",
        "parametric",
        "(0.12 * t) * cos(t)",
        "(0.12 * t) * sin(t)",
        0.0,
        24.0 * math.pi,
        "1e-9 * cos(0.5 * t)",
    ),
    (
        "Змейка длинная",
        "parametric",
        "0.35 * t - 8.0",
        "3.5 * sin(2.5 * t)",
        0.0,
        45.0,
        "1e-9 * sin(0.4 * t)",
    ),
    (
        "Разрыв 1/sin(t)",
        "parametric",
        "t",
        "1.0 / sin(t)",
        -6.0,
        6.0,
        "1e-9 * t",
    ),
    (
        "Разрыв tan(t)",
        "parametric",
        "2.5 * cos(t)",
        "tan(t)",
        -1.4,
        1.4,
        "1e-9 * y",
    ),
    (
        "Роза лепестки",
        "polar",
        "4.0 * cos(7 * phi)",
        "0",
        0.0,
        2.0 * math.pi,
        "1e-9 * sin(7 * phi)",
    ),
]


class CanvasApp:
    def __init__(
        self,
        root: tk.Tk,
        objects: list[ChargeObject],
        max_dl: float = DEFAULT_MAX_DL,
    ) -> None:
        self.root: tk.Tk = root
        self.root.title("Холст заряженных объектов (-30..30 м) — нормальная сетка")
        self.objects: list[ChargeObject] = objects
        self.max_dl: float = float(max_dl)
        self._flash_job: str | None = None
        self._preset_idx: int = 0
        self._added_count: int = 0

        self.root.configure(bg="#14171f")

        top_bar: tk.Frame = tk.Frame(root, bg="#14171f")
        top_bar.pack(fill=tk.X, padx=12, pady=(12, 0))

        self.flag_canvas: tk.Canvas = tk.Canvas(
            top_bar, width=18, height=18, bg="#14171f", highlightthickness=0
        )
        self.flag_canvas.pack(side=tk.LEFT, padx=(0, 8))
        self.flag_oval: int = self.flag_canvas.create_oval(
            3, 3, 15, 15, fill="#3b4252", outline="#81a1c1", width=1.5
        )

        self.recalc_var: tk.StringVar = tk.StringVar(value="Пересчётов пока не было")
        tk.Label(
            top_bar,
            textvariable=self.recalc_var,
            fg="#d8dee9",
            bg="#14171f",
            font=("Consolas", 10),
        ).pack(side=tk.LEFT)

        tk.Button(
            top_bar,
            text="Очистить",
            command=self.clear_objects,
            bg="#2e3440",
            fg="#eceff4",
            activebackground="#434c5e",
            activeforeground="#eceff4",
            relief=tk.FLAT,
            padx=8,
            pady=3,
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT)

        tk.Button(
            top_bar,
            text="+ Добавить объект",
            command=self.add_object,
            bg="#3b4252",
            fg="#eceff4",
            activebackground="#4c566a",
            activeforeground="#eceff4",
            relief=tk.FLAT,
            padx=10,
            pady=3,
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT, padx=(0, 8))

        tk.Button(
            top_bar,
            text="Поменять формулу",
            command=self.cycle_formula,
            bg="#2e3440",
            fg="#eceff4",
            activebackground="#434c5e",
            activeforeground="#eceff4",
            relief=tk.FLAT,
            padx=10,
            pady=3,
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT, padx=(0, 8))

        tk.Button(
            top_bar,
            text="Применить dl",
            command=self.apply_max_dl,
            bg="#2e3440",
            fg="#eceff4",
            activebackground="#434c5e",
            activeforeground="#eceff4",
            relief=tk.FLAT,
            padx=8,
            pady=3,
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT, padx=(0, 8))

        self.dl_var: tk.StringVar = tk.StringVar(value=str(self.max_dl))
        dl_entry: tk.Entry = tk.Entry(
            top_bar,
            textvariable=self.dl_var,
            width=8,
            bg="#1e222b",
            fg="#eceff4",
            insertbackground="#eceff4",
            relief=tk.FLAT,
            font=("Consolas", 9),
        )
        dl_entry.pack(side=tk.RIGHT, padx=(0, 6))
        dl_entry.bind("<Return>", lambda _e: self.apply_max_dl())

        tk.Label(
            top_bar,
            text="Общая мелкость (dl):",
            fg="#d8dee9",
            bg="#14171f",
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT)

        main_area: tk.Frame = tk.Frame(root, bg="#14171f")
        main_area.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        self.canvas: tk.Canvas = tk.Canvas(
            main_area,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="#14171f",
            highlightthickness=0,
        )
        self.canvas.pack(side=tk.LEFT)

        side_panel: tk.Frame = tk.Frame(
            main_area,
            width=SIDE_PANEL_WIDTH,
            bg="#1b202b",
            highlightbackground="#2e3440",
            highlightthickness=1,
        )
        side_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 0))
        side_panel.pack_propagate(False)

        tk.Label(
            side_panel,
            text="Метрики нормальной сетки",
            fg="#88c0d0",
            bg="#1b202b",
            font=("Consolas", 11, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(12, 6))

        self.stats_var: tk.StringVar = tk.StringVar(
            value="Возьми или кликни объект,\nчтобы посмотреть min/max."
        )
        tk.Label(
            side_panel,
            textvariable=self.stats_var,
            fg="#d8dee9",
            bg="#1b202b",
            font=("Consolas", 9),
            justify=tk.LEFT,
            anchor="nw",
        ).pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        self.info_var: tk.StringVar = tk.StringVar(
            value="Тащи кружки центров (x0, y0) мышкой. Цвет точек: красный (+), синий (-)."
        )
        tk.Label(
            root,
            textvariable=self.info_var,
            fg="#d8dee9",
            bg="#14171f",
            font=("Consolas", 10),
        ).pack(fill=tk.X, padx=12, pady=(0, 12))

        obj: ChargeObject
        for obj in self.objects:
            obj.on_recalculate = self.on_object_recalculated

        self.selected_obj: ChargeObject | None = self.objects[0] if self.objects else None
        self.drag_obj: ChargeObject | None = None
        self.drag_offset_x: float = 0.0
        self.drag_offset_y: float = 0.0

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.draw_grid()
        self.redraw_objects()
        self.update_side_panel()

    def clear_objects(self) -> None:
        """Удаляет все объекты с холста и очищает список."""
        idx: int
        for idx in range(len(self.objects)):
            self.canvas.delete(self._obj_tag(idx))
        self.objects.clear()
        self.selected_obj = None
        self.drag_obj = None
        self.update_side_panel()
        self.info_var.set("Холст очищен. Нажми '+ Добавить объект', чтобы создать новый.")

    def apply_max_dl(self) -> None:
        """Применяет введённый шаг dl ко всем объектам и перерисовывает их."""
        raw: str = self.dl_var.get().replace(",", ".").strip()
        try:
            new_dl: float = float(raw)
        except ValueError:
            self.info_var.set(f"Некорректное значение dl: '{raw}'")
            return

        if not math.isfinite(new_dl) or new_dl <= 0.0:
            self.info_var.set("dl должен быть положительным числом (например, 0.05 или 0.2)")
            return

        self.max_dl = new_dl
        self.redraw_objects()
        self.update_side_panel()
        self.info_var.set(f"Общая мелкость разбиения установлена: max_dl = {self.max_dl}")

    def _create_new_object(self, idx_num: int) -> ChargeObject:
        """Создаёт тестовый объект одного из 5 типов."""
        x0: float = round(random.uniform(-12.0, 12.0), 2)
        y0: float = round(random.uniform(-12.0, 12.0), 2)
        kind: int = idx_num % 5

        if kind == 0:
            return FormulaCurveCharge(
                name=f"Спираль #{idx_num}",
                mode="parametric",
                expr1="(0.12 * t) * cos(t)",
                expr2="(0.12 * t) * sin(t)",
                param_min=0.0,
                param_max=24.0 * math.pi,
                rho_expr="1e-9 * sin(0.5 * t)",
                x0=x0,
                y0=y0,
            )
        if kind == 1:
            return FormulaCurveCharge(
                name=f"Разрыв #{idx_num}",
                mode="parametric",
                expr1="t - 2.0",
                expr2="1.0 / sin(t)",
                param_min=-5.5,
                param_max=5.5,
                rho_expr="1e-9 * x",
                x0=x0,
                y0=y0,
            )
        if kind == 2:
            return BezierCharge(
                name=f"Безье-жесть #{idx_num}",
                nodes=[
                    {"pos": (-2.5, -1.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                    {"pos": (-0.5, 2.5), "handle_in": (0.0, 0.0), "handle_out": (3.5, -4.0)},
                    {"pos": (1.5, -2.0), "handle_in": (-3.0, 3.5), "handle_out": (1.2, 1.2)},
                    {"pos": (3.0, 1.5), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                ],
                rho_expr="1e-9 * y",
                x0=x0,
                y0=y0,
            )
        if kind == 3:
            return FreehandCharge(
                name=f"Шум-линия #{idx_num}",
                points=np.array(
                    [
                        [-3.0, -1.0],
                        [-3.0, -1.0],
                        [-1.2, 2.8],
                        [-1.2, 2.8],
                        [0.4, -3.2],
                        [1.8, 2.2],
                        [3.5, -1.5],
                    ],
                    dtype=float,
                ),
                rho_expr="1e-9 * x",
                x0=x0,
                y0=y0,
            )
        q_val: float = 2e-9 if idx_num % 2 == 1 else -2e-9
        return PointCharge(name=f"Точка #{idx_num}", x0=x0, y0=y0, q=q_val)

    def add_object(self) -> None:
        """Добавляет новый объект на холст и сразу рисует его нормальную сетку."""
        self._added_count += 1
        new_obj: ChargeObject = self._create_new_object(self._added_count)
        new_obj.on_recalculate = self.on_object_recalculated
        self.objects.append(new_obj)
        self.selected_obj = new_obj

        idx: int = len(self.objects) - 1
        self.draw_object(idx, new_obj)
        self.update_side_panel()
        self.info_var.set(f"Добавлен объект: {new_obj.name} в ({new_obj.x0:.2f}, {new_obj.y0:.2f})")

    def on_object_recalculated(self, obj: ChargeObject) -> None:
        """Мигает красным индикатором, когда объект реально пересчитал кэш."""
        self.recalc_var.set(f"Пересчитался: {obj.name} (#{obj.recalc_count})")
        self.flag_canvas.itemconfig(self.flag_oval, fill="#e06c75", outline="#ff9ea6")
        if self._flash_job is not None:
            self.root.after_cancel(self._flash_job)
        self._flash_job = self.root.after(500, self._reset_flag)

    def _reset_flag(self) -> None:
        """Возвращает индикатор пересчёта в спокойное состояние."""
        self._flash_job = None
        self.flag_canvas.itemconfig(self.flag_oval, fill="#3b4252", outline="#81a1c1")

    def cycle_formula(self) -> None:
        """Переключает формулу и плотность заряда у первой найденной FormulaCurveCharge."""
        target: FormulaCurveCharge | None = next(
            (o for o in self.objects if isinstance(o, FormulaCurveCharge)), None
        )
        if target is None:
            return
        self._preset_idx = (self._preset_idx + 1) % len(STRESS_PRESETS)
        label, mode, expr1, expr2, p_min, p_max, rho_expr = STRESS_PRESETS[self._preset_idx]
        target.name = label
        target.mode = mode
        target.expr1 = expr1
        target.expr2 = expr2
        target.param_min = p_min
        target.param_max = p_max
        target.rho_expr = rho_expr
        self.selected_obj = target

        idx: int = self.objects.index(target)
        self.draw_object(idx, target)
        self.update_side_panel()
        self.info_var.set(f"Формула -> {label} | rho = {rho_expr}")

    def world_to_screen(self, x: float, y: float) -> tuple[float, float]:
        """Переводит мировые координаты (в метрах) в экранные (в пикселях)."""
        span: float = WORLD_MAX - WORLD_MIN
        sx: float = (x - WORLD_MIN) / span * CANVAS_SIZE
        sy: float = (WORLD_MAX - y) / span * CANVAS_SIZE
        return sx, sy

    def screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        """Переводит экранные координаты (в пикселях) в мировые (в метрах)."""
        span: float = WORLD_MAX - WORLD_MIN
        x: float = WORLD_MIN + (sx / CANVAS_SIZE) * span
        y: float = WORLD_MAX - (sy / CANVAS_SIZE) * span
        return x, y

    def draw_grid(self) -> None:
        """Рисует координатную сетку, оси и базовую рамку [-10, 10] м."""
        self.canvas.delete("grid")
        v: int
        for v in range(-30, 31, 5):
            if v == 0:
                continue
            sx: float
            sy: float
            sx, _ = self.world_to_screen(float(v), 0.0)
            _, sy = self.world_to_screen(0.0, float(v))
            is_major: bool = (v % 10 == 0)
            color: str = "#2a303c" if is_major else "#1d222b"
            self.canvas.create_line(sx, 0, sx, CANVAS_SIZE, fill=color, tags="grid")
            self.canvas.create_line(0, sy, CANVAS_SIZE, sy, fill=color, tags="grid")

            #if is_major:
                # self.canvas.create_text(
                #     sx + 3,
                #     CANVAS_SIZE - 12,
                #     text=str(v),
                #     fill="#6c7689",
                #     anchor="sw",
                #     font=("Consolas", 8),
                #     tags="grid",
                # )
                # self.canvas.create_text(
                #     14,
                #     sy - 3,
                #     text=str(v),
                #     fill="#6c7689",
                #     anchor="sw",
                #     font=("Consolas", 8),
                #     tags="grid",
                # )

        bx0, by0 = self.world_to_screen(BASE_BOUNDS_MIN, BASE_BOUNDS_MAX)
        bx1, by1 = self.world_to_screen(BASE_BOUNDS_MAX, BASE_BOUNDS_MIN)
        self.canvas.create_rectangle(
            bx0,
            by0,
            bx1,
            by1,
            outline="#3b4252",
            dash=(4, 4),
            tags="grid",
        )

        ox, oy = self.world_to_screen(0.0, 0.0)
        self.canvas.create_line(0, oy, CANVAS_SIZE, oy, fill="#4c566a", width=1.5, tags="grid")
        self.canvas.create_line(ox, 0, ox, CANVAS_SIZE, fill="#4c566a", width=1.5, tags="grid")
        # self.canvas.create_text(
        #     CANVAS_SIZE - 10,
        #     oy - 8,
        #     text="x (м)",
        #     fill="#88c0d0",
        #     anchor="se",
        #     font=("Consolas", 9),
        #     tags="grid",
        # )
        # self.canvas.create_text(
        #     ox + 8,
        #     12,
        #     text="y (м)",
        #     fill="#88c0d0",
        #     anchor="nw",
        #     font=("Consolas", 9),
        #     tags="grid",
        # )

    def _obj_tag(self, idx: int) -> str:
        """Возвращает тег холста для объекта с индексом idx."""
        return f"obj_{idx}"

    def _get_normal_points_world(self, obj: ChargeObject) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Возвращает точки нормальной (плотной) сетки и их заряды dq в мировых координатах."""
        empty: np.ndarray = np.array([], dtype=float)
        try:
            x_world: np.ndarray
            y_world: np.ndarray
            dq: np.ndarray
            x_world, y_world, dq = obj.get_elements(max_dl=self.max_dl)
        except Exception:
            return empty, empty, empty

        if len(x_world) == 0 or len(y_world) == 0:
            return empty, empty, empty

        return x_world, y_world, dq

    def _compute_normal_stats(self, obj: ChargeObject) -> dict[str, object]:
        """Считает min/max координат, шагов и зарядов по нормальной сетке."""
        px, py, dq = self._get_normal_points_world(obj)

        valid: np.ndarray = np.isfinite(px) & np.isfinite(py)
        vx: np.ndarray = px[valid]
        vy: np.ndarray = py[valid]
        vdq: np.ndarray = dq[valid] if len(dq) == len(px) else np.zeros_like(vx)

        if len(vx) == 0:
            return {
                "count": 0,
                "q_total": None,
                "dq_min": None,
                "dq_max": None,
                "x_min": None,
                "x_max": None,
                "y_min": None,
                "y_max": None,
                "dx_min": None,
                "dx_max": None,
                "dy_min": None,
                "dy_max": None,
                "dl_min": None,
                "dl_max": None,
            }

        finite_q: np.ndarray = vdq[np.isfinite(vdq)]
        stats: dict[str, object] = {
            "count": int(len(vx)),
            "q_total": float(np.sum(finite_q)) if len(finite_q) > 0 else 0.0,
            "dq_min": float(np.min(finite_q)) if len(finite_q) > 0 else None,
            "dq_max": float(np.max(finite_q)) if len(finite_q) > 0 else None,
            "x_min": float(np.min(vx)),
            "x_max": float(np.max(vx)),
            "y_min": float(np.min(vy)),
            "y_max": float(np.max(vy)),
            "dx_min": None,
            "dx_max": None,
            "dy_min": None,
            "dy_max": None,
            "dl_min": None,
            "dl_max": None,
        }

        if len(vx) >= 2:
            dx: np.ndarray = np.abs(np.diff(vx))
            dy: np.ndarray = np.abs(np.diff(vy))
            dl: np.ndarray = np.hypot(np.diff(vx), np.diff(vy))
            finite_steps: np.ndarray = np.isfinite(dx) & np.isfinite(dy) & np.isfinite(dl)
            if np.any(finite_steps):
                stats["dx_min"] = float(np.min(dx[finite_steps]))
                stats["dx_max"] = float(np.max(dx[finite_steps]))
                stats["dy_min"] = float(np.min(dy[finite_steps]))
                stats["dy_max"] = float(np.max(dy[finite_steps]))
                stats["dl_min"] = float(np.min(dl[finite_steps]))
                stats["dl_max"] = float(np.max(dl[finite_steps]))

        return stats

    def _fmt_val(self, val: object) -> str:
        """Красиво форматирует число для боковой панели."""
        if val is None:
            return "—"
        fval: float = float(val)
        if not math.isfinite(fval):
            return "inf/nan"
        return f"{fval:.4f}"

    def _fmt_charge(self, val: object) -> str:
        """Форматирует заряд в Кл (в научном формате)."""
        if val is None:
            return "—"
        fval: float = float(val)
        if not math.isfinite(fval):
            return "inf/nan"
        return f"{fval:+.3e}"

    def update_side_panel(self) -> None:
        """Обновляет правую панель метриками нормальной сетки выбранного объекта."""
        obj: ChargeObject | None = self.drag_obj or self.selected_obj
        if obj is None or obj not in self.objects:
            self.stats_var.set(
                "Нет выбранного объекта.\nКликни или потяни центр\nлюбого объекта на холсте."
            )
            return

        s: dict[str, object] = self._compute_normal_stats(obj)
        mode_label: str = "тащу" if obj is self.drag_obj else "выбран"
        rho_info: str = getattr(obj, "rho_expr", f"q = {getattr(obj, 'q', 0.0):.2e}")

        lines: list[str] = [
            f"Объект ({mode_label}):",
            f"  {obj.name}",
            f"  центр: ({obj.x0:.2f}, {obj.y0:.2f})",
            f"  rho: {rho_info}",
            f"  элементов (dl={self.max_dl}): {s['count']}",
            "",
            "Заряд (Кл):",
            f"  Q сумм: {self._fmt_charge(s['q_total'])}",
            f"  dq min: {self._fmt_charge(s['dq_min'])}",
            f"  dq max: {self._fmt_charge(s['dq_max'])}",
            "",
            "X (м):",
            f"  min: {self._fmt_val(s['x_min'])}",
            f"  max: {self._fmt_val(s['x_max'])}",
            "",
            "Y (м):",
            f"  min: {self._fmt_val(s['y_min'])}",
            f"  max: {self._fmt_val(s['y_max'])}",
            "",
            "|dX| шаг (м):",
            f"  min: {self._fmt_val(s['dx_min'])}",
            f"  max: {self._fmt_val(s['dx_max'])}",
            "",
            "|dY| шаг (м):",
            f"  min: {self._fmt_val(s['dy_min'])}",
            f"  max: {self._fmt_val(s['dy_max'])}",
            "",
            "dL длина шага (м):",
            f"  min: {self._fmt_val(s['dl_min'])}",
            f"  max: {self._fmt_val(s['dl_max'])}",
        ]
        self.stats_var.set("\n".join(lines))

    @staticmethod
    def _charge_to_color(q: float, max_abs_q: float) -> str:
        """Возвращает hex-цвет для заряда: синий (-), серый (0), красный (+)."""
        if not math.isfinite(q) or max_abs_q <= 0.0 or abs(q) < 1e-30:
            return "#88c0d0"
        t: float = min(1.0, abs(q) / max_abs_q)
        intensity: float = 0.35 + 0.65 * t
        if q > 0.0:
            r = int(235 * intensity + 60 * (1.0 - intensity))
            g = int(85 * intensity + 65 * (1.0 - intensity))
            b = int(95 * intensity + 75 * (1.0 - intensity))
        else:
            r = int(80 * intensity + 60 * (1.0 - intensity))
            g = int(155 * intensity + 65 * (1.0 - intensity))
            b = int(245 * intensity + 75 * (1.0 - intensity))
        return f"#{r:02x}{g:02x}{b:02x}"

    def _draw_polyline_segments(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        tag: str,
        color: str,
        width: float,
        dash: tuple[int, ...] | None = None,
        draw_dots: bool = False,
        dot_radius: float = 2.0,
    ) -> None:
        """Рисует непрерывные куски ломаной (разрывая линию на NaN/Inf)."""
        if len(xs) == 0:
            return
        valid: np.ndarray = np.isfinite(xs) & np.isfinite(ys)
        span: float = WORLD_MAX - WORLD_MIN
        start: int = 0
        n: int = len(valid)
        while start < n:
            if not valid[start]:
                start += 1
                continue
            end: int = start
            while end < n and valid[end]:
                end += 1
            fx: np.ndarray = xs[start:end]
            fy: np.ndarray = ys[start:end]
            sxs: np.ndarray = (fx - WORLD_MIN) / span * CANVAS_SIZE
            sys_: np.ndarray = (WORLD_MAX - fy) / span * CANVAS_SIZE

            if len(fx) >= 2:
                coords: list[float] = np.column_stack((sxs, sys_)).ravel().tolist()
                if len(coords) >= 4:
                    kwargs: dict[str, object] = {
                        "fill": color,
                        "width": width,
                        "smooth": False,
                        "tags": tag,
                    }
                    if dash is not None:
                        kwargs["dash"] = dash
                    self.canvas.create_line(*coords, **kwargs)

            if draw_dots:
                px_dot: float
                py_dot: float
                for px_dot, py_dot in zip(sxs, sys_):
                    self.canvas.create_oval(
                        px_dot - dot_radius,
                        py_dot - dot_radius,
                        px_dot + dot_radius,
                        py_dot + dot_radius,
                        fill=color,
                        outline="",
                        tags=tag,
                    )
            start = end

    def draw_object(self, idx: int, obj: ChargeObject) -> None:
        """Рисует нормальную сетку объекта с цветовой индикацией заряда, центр и подпись."""
        tag: str = self._obj_tag(idx)
        self.canvas.delete(tag)

        is_active: bool = (obj is self.drag_obj) or (obj is self.selected_obj)
        line_color: str = "#ebcb8b" if is_active else "#4c566a"
        line_width: float = 1.8 if is_active else 1.2

        px, py, dq = self._get_normal_points_world(obj)
        q_total: float = 0.0

        if len(px) > 0:
            valid_q = dq[np.isfinite(dq)]
            q_total = float(np.sum(valid_q)) if len(valid_q) > 0 else 0.0
            max_abs_q: float = float(np.max(np.abs(valid_q))) if len(valid_q) > 0 else 0.0

            self._draw_polyline_segments(
                px,
                py,
                tag=tag,
                color=line_color,
                width=line_width,
                dash=None,
                draw_dots=False,
            )

            step_draw: int = max(1, math.ceil(len(px) / MAX_DOTS_ON_CANVAS))
            dot_r: float = 4.5 if len(px) == 1 else 2.5
            for x_el, y_el, q_el in zip(px[::step_draw], py[::step_draw], dq[::step_draw]):
                if not (math.isfinite(x_el) and math.isfinite(y_el)):
                    continue
                sx_el, sy_el = self.world_to_screen(float(x_el), float(y_el))
                c_el: str = self._charge_to_color(float(q_el), max_abs_q)
                self.canvas.create_oval(
                    sx_el - dot_r,
                    sy_el - dot_r,
                    sx_el + dot_r,
                    sy_el + dot_r,
                    fill=c_el,
                    outline="",
                    tags=tag,
                )

        cx, cy = self.world_to_screen(obj.x0, obj.y0)
        r: float = float(HANDLE_RADIUS_PX + (2 if obj is self.drag_obj else 0))
        self.canvas.create_oval(
            cx - r,
            cy - r,
            cx + r,
            cy + r,
            fill="#d08770"
            if obj is self.drag_obj
            else ("#ebcb8b" if obj is self.selected_obj else "#5e81ac"),
            outline="#eceff4",
            width=1.5,
            tags=tag,
        )
        # self.canvas.create_text(
        #     cx + 10,
        #     cy - 8,
        #     text=f"{obj.name} ({obj.x0:.2f}, {obj.y0:.2f}) | Q={q_total:+.2e} Кл",
        #     fill="#eceff4",
        #     anchor="sw",
        #     font=("Consolas", 9),
        #     tags=tag,
        # )

    def redraw_objects(self) -> None:
        """Перерисовывает все объекты на холсте."""
        idx: int
        obj: ChargeObject
        for idx, obj in enumerate(self.objects):
            self.draw_object(idx, obj)

    def on_press(self, event: tk.Event) -> None:
        """Выбирает объект за центр (x0, y0) и начинает перетаскивание."""
        best_idx: int | None = None
        best_dist: float = float(PICK_RADIUS_PX)

        idx: int
        for idx in range(len(self.objects) - 1, -1, -1):
            obj: ChargeObject = self.objects[idx]
            cx, cy = self.world_to_screen(obj.x0, obj.y0)
            dist: float = math.hypot(event.x - cx, event.y - cy)
            if dist <= best_dist:
                best_dist = dist
                best_idx = idx

        if best_idx is not None:
            prev_selected: ChargeObject | None = self.selected_obj
            obj = self.objects[best_idx]
            self.selected_obj = obj
            self.drag_obj = obj
            wx, wy = self.screen_to_world(float(event.x), float(event.y))
            self.drag_offset_x = obj.x0 - wx
            self.drag_offset_y = obj.y0 - wy
            self.info_var.set(f"Перетаскиваем центр: {obj.name}")
            if prev_selected is not None and prev_selected in self.objects:
                self.draw_object(self.objects.index(prev_selected), prev_selected)
            self.draw_object(best_idx, obj)
            self.update_side_panel()

    def on_drag(self, event: tk.Event) -> None:
        """Двигает выбранный объект по холсту без пересчёта кэша геометрии."""
        if self.drag_obj is None:
            return
        idx: int = self.objects.index(self.drag_obj)
        wx, wy = self.screen_to_world(float(event.x), float(event.y))
        new_x0: float = max(WORLD_MIN, min(WORLD_MAX, wx + self.drag_offset_x))
        new_y0: float = max(WORLD_MIN, min(WORLD_MAX, wy + self.drag_offset_y))

        old_sx, old_sy = self.world_to_screen(self.drag_obj.x0, self.drag_obj.y0)
        self.drag_obj.x0 = new_x0
        self.drag_obj.y0 = new_y0
        new_sx, new_sy = self.world_to_screen(new_x0, new_y0)

        self.canvas.move(self._obj_tag(idx), new_sx - old_sx, new_sy - old_sy)
        self.update_side_panel()
        self.info_var.set(
            f"{self.drag_obj.name}: x0={new_x0:.2f} м, y0={new_y0:.2f} м"
        )

    def on_release(self, _event: tk.Event) -> None:
        """Завершает перетаскивание объекта."""
        if self.drag_obj is not None:
            idx: int = self.objects.index(self.drag_obj)
            obj: ChargeObject = self.drag_obj
            self.drag_obj = None
            self.draw_object(idx, obj)
            self.update_side_panel()
            self.info_var.set(
                "Тащи кружки центров (x0, y0) мышкой. Цвет точек: красный (+), синий (-)."
            )


def build_stress_objects() -> list[ChargeObject]:
    """Создаёт стартовый набор объектов, включая узкий шизо-пик для проверки сетки."""
    shizo_peak: FormulaCurveCharge = FormulaCurveCharge(
        name="Шизо-пик",
        mode="parametric",
        expr1="t - 1.0",
        expr2="18.0 * exp(-((t - 1.234) / 0.015) ** 2)",
        param_min=-6.0,
        param_max=6.0,
        rho_expr="1e-9 * sin(t)",
        x0=0.0,
        y0=0.0,
    )

    return [
        shizo_peak,
        FormulaCurveCharge(
            name="Спираль",
            mode="parametric",
            expr1="(0.12 * t) * cos(t)",
            expr2="(0.12 * t) * sin(t)",
            param_min=0.0,
            param_max=24.0 * math.pi,
            rho_expr="5/x+5/y",
            x0=-12.0,
            y0=12.0,
        ),
        FormulaCurveCharge(
            name="Разрыв 1/sin(t)",
            mode="parametric",
            expr1="t - 2.0",
            expr2="1.0 / sin(t)",
            param_min=-5.5,
            param_max=5.5,
            rho_expr="5/x+5/y",
            x0=12.0,
            y0=12.0,
        ),
        BezierCharge(
            name="Безье-жесть",
            nodes=[
                {"pos": (-2.5, -1.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (-0.5, 2.5), "handle_in": (0.0, 0.0), "handle_out": (3.5, -4.0)},
                {"pos": (1.5, -2.0), "handle_in": (-3.0, 3.5), "handle_out": (1.2, 1.2)},
                {"pos": (3.0, 1.5), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            ],
            rho_expr="5/x+5/y",
            x0=-12.0,
            y0=-12.0,
        ),
        FreehandCharge(
            name="Шум-линия",
            points=np.array(
                [
                    [-3.0, -1.0],
                    [-3.0, -1.0],
                    [-1.2, 2.8],
                    [-1.2, 2.8],
                    [0.4, -3.2],
                    [1.8, 2.2],
                    [3.5, -1.5],
                ],
                dtype=float,
            ),
            rho_expr="5/x+5/y",
            x0=12.0,
            y0=-12.0,
        ),
    ]
def build_dad_objects() -> list[ChargeObject]:
    """Собирает надпись 'Я ❤️ ПАПУ' из заряженных объектов для папы."""
    objs: list[ChargeObject] = []

    # 1. Буква 'Я' слева (x0 = -16, y0 = 0)
    objs.append(
        BezierCharge(
            name="Я",
            nodes=[
                {"pos": (-1.5, -3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (0.8, 0.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (-1.5, 0.0), "handle_in": (0.0, 0.0), "handle_out": (-1.8, 0.0)},
                {"pos": (-1.5, 3.0), "handle_in": (-1.8, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (1.0, 3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (1.0, -3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            ],
            rho_expr="2e-9",
            x0=-16.0,
            y0=0.0,
        )
    )

    # 2. Сердечко (параметрическая формула, x0 = -8.5, y0 = 0)
    objs.append(
        FormulaCurveCharge(
            name="❤️",
            mode="parametric",
            expr1="0.22 * 16 * (sin(t) ** 3)",
            expr2="0.22 * (13 * cos(t) - 5 * cos(2 * t) - 2 * cos(3 * t) - cos(4 * t))",
            param_min=0.0,
            param_max=2.0 * math.pi,
            rho_expr="5e-9",  # Ярко-красный положительный заряд
            x0=-8.5,
            y0=0.3,
        )
    )

    # 3. Буква 'П' (x0 = 0, y0 = 0)
    objs.append(
        BezierCharge(
        name="М",
        nodes=[
            {"pos": (-2.0, -3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            {"pos": (-2.0, 3.0),  "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            {"pos": (0.0, -0.5),  "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            {"pos": (2.0, 3.0),   "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            {"pos": (2.0, -3.0),  "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
        ],
        rho_expr="2e-9",
        x0=0.0,  # поменяй координаты куда нужно
        y0=0.0,
        )
    )

    # 4. Буква 'А' (две части: домик + перекладина, x0 = 5.5, y0 = 0)
    objs.append(
        BezierCharge(
            name="А",
            nodes=[
                {"pos": (-1.8, -3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (0.0, 3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (1.8, -3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            ],
            rho_expr="3e-9 * sin(0.7 * x + 0.7 * y)",
            x0=5.5,
            y0=0.0,
        )
    )
    objs.append(
        BezierCharge(
            name="А-",
            nodes=[
                {"pos": (-1.0, -0.5), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (1.0, -0.5), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            ],
            rho_expr="3e-9 * sin(0.7 * x + 0.7 * y)",
            x0=5.5,
            y0=0.0,
        )
    )

    # 5. Вторая буква 'П' (x0 = 11.0, y0 = 0)
    objs.append(
            BezierCharge(
            name="М",
            nodes=[
                {"pos": (-2.0, -3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (-2.0, 3.0),  "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (0.0, -0.5),  "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (2.0, 3.0),   "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (2.0, -3.0),  "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            ],
            rho_expr="2e-9",
            x0=5.0,  # поменяй координаты куда нужно
            y0=5.0,
            )
        )

    # 6. Буква 'У' (x0 = 16.5, y0 = 0)
    objs.append(
        BezierCharge(
            name="У",
            nodes=[
                {"pos": (-1.5, 3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (0.0, 0.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            ],
            rho_expr="3e-9 * sin(0.7 * x + 0.7 * y)",
            x0=16.5,
            y0=0.0,
        )
    )
    objs.append(
        BezierCharge(
            name="У-хвост",
            nodes=[
                {"pos": (1.5, 3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
                {"pos": (-1.2, -3.0), "handle_in": (0.0, 0.0), "handle_out": (0.0, 0.0)},
            ],
            rho_expr="2e-9",
            x0=16.5,
            y0=0.0,
        )
    )
    for i in range(25):
        rx = random.uniform(-25.0, 25.0)
        # Ставим только сверху (y > 6) или снизу (y < -6), чтобы не закрывать буквы по центру
        ry = random.uniform(7.0, 25.0) if i % 2 == 0 else random.uniform(-25.0, -7.0)
        rho = "5e-9" if i % 2 == 0 else "-5e-9"  # чередуем красный и синий

        if i % 3 == 0:
            s = random.uniform(0.08, 0.16)
            objs.append(
                FormulaCurveCharge(
                    name=f"Сердце_{i}",
                    mode="parametric",
                    expr1=f"{s} * 16 * (sin(t) ** 3)",
                    expr2=f"{s} * (13 * cos(t) - 5 * cos(2 * t) - 2 * cos(3 * t) - cos(4 * t))",
                    param_min=0.0,
                    param_max=2.0 * math.pi,
                    rho_expr="5e-9 * cos(t)",
                    x0=rx,
                    y0=ry,
                )
            )
        elif i % 3 == 1:
            a = random.uniform(1.2, 2.8)
            objs.append(
                FormulaCurveCharge(
                    name=f"Астроида_{i}",
                    mode="parametric",
                    expr1=f"{a} * (cos(t) ** 3)",
                    expr2=f"{a} * (sin(t) ** 3)",
                    param_min=0.0,
                    param_max=2.0 * math.pi,
                    rho_expr="5e-9 * cos(t)",
                    x0=rx,
                    y0=ry,
                )
            )
        else:
            r = random.uniform(0.6, 1.8)
            objs.append(
                FormulaCurveCharge(
                    name=f"Круг_{i}",
                    mode="polar",
                    expr1=f"4.0 * cos(7 * phi)",
                    param_min=0.0,
                    param_max=2.0 * math.pi,
                    rho_expr="5e-9 * cos(t)",
                    x0=rx,
                    y0=ry,
                )
            )


    return objs

if __name__ == "__main__":
    root: tk.Tk = tk.Tk()
    app: CanvasApp = CanvasApp(root, build_dad_objects(), max_dl=0.05)
    root.mainloop()
