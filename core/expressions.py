from __future__ import annotations
from functools import lru_cache
from typing import Any, Callable
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)
import re
from core.settings import get_settings
from core.geometry.types import Array

_FORMULA_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _compile_expression(
    expr_str: str,
    var_names: tuple[str, ...] = ("t",),
) -> Callable[..., np.ndarray]:
    """
    Превращает строковую формулу в векторизованную функцию NumPy от указанных переменных.
    Кэширует скомпилированные функции.
    """
    cleaned = str(expr_str).replace("π", "pi").replace("φ", "phi").strip()
    if not cleaned:
        return lambda *args, **kwargs: np.asarray(0.0, dtype=float)

    ordered_vars: list[str] = []
    for name in var_names:
        if name not in ordered_vars:
            ordered_vars.append(name)

    local_dict: dict[str, Any] = {}
    for name in ordered_vars:
        local_dict[name] = sp.Symbol(name)

    local_dict.setdefault("pi", sp.pi)
    local_dict.setdefault("e", sp.E)
    local_dict.setdefault("E", sp.E)

    # Ограничиваем синтаксис арифметикой и известными математическими функциями.
    if not re.fullmatch(r"[a-zA-Z0-9+*/^().,% \t-]+", cleaned) or re.search(
        r"[a-zA-Z]\s*\.|\.\s*[a-zA-Z]", cleaned
    ):
        raise ValueError("Недопустимый символ в формуле")
    functions: tuple[str, ...] = (
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "asin",
        "acos",
        "atan",
        "atan2",
        "acot",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "sqrt",
        "exp",
        "log",
        "ln",
        "Abs",
        "sign",
        "floor",
        "ceiling",
        "Min",
        "Max",
        "Heaviside",
        "erf",
        "sinc",
        "Mod",
    )
    local_dict.update({key: getattr(sp, key) for key in functions})
    local_dict["abs"] = sp.Abs
    local_dict["tg"] = sp.tan
    local_dict["ctg"] = sp.cot
    parsed: sp.Expr = parse_expr(
        cleaned,
        local_dict=local_dict,
        global_dict={
            "__builtins__": {},
            "Integer": sp.Integer,
            "Float": sp.Float,
            "Rational": sp.Rational,
            "Symbol": sp.Symbol,
            "factorial": sp.factorial,
        },
        transformations=_FORMULA_TRANSFORMATIONS,
    )
    if parsed in (sp.zoo, sp.oo, -sp.oo, sp.nan):
        return lambda *args, **kwargs: np.asarray(np.nan, dtype=float)
    if not isinstance(parsed, sp.Expr) or parsed.free_symbols - set(
        local_dict[name] for name in ordered_vars
    ):
        raise ValueError("Неизвестная переменная в формуле")
    symbols = [local_dict[name] for name in ordered_vars]
    raw_func = sp.lambdify(symbols, parsed, modules=["numpy"])

    def _wrapped(*args: Any, **kwargs: Any) -> np.ndarray:
        vals: list[Any] = []
        for idx, name in enumerate(ordered_vars):
            if name in kwargs:
                vals.append(kwargs[name])
            elif idx < len(args):
                vals.append(args[idx])
            else:
                vals.append(0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            res = raw_func(*vals)
        if np.iscomplexobj(res):
            res = np.where(np.imag(res) == 0, np.real(res), np.nan)
        return np.asarray(res, dtype=float)

    _wrapped.symbolic = parsed
    return _wrapped


_compiled = lru_cache(maxsize=get_settings().performance.formula_cache_size)(_compile_expression)


def parse_math_expression(expr_str: str, var_names: tuple[str, ...] = ("t",)) -> Callable[..., Array]:
    global _compiled
    size: int = get_settings().performance.formula_cache_size
    if _compiled.cache_parameters()["maxsize"] != size:
        _compiled = lru_cache(maxsize=size)(_compile_expression)
    return _compiled(expr_str, var_names)


def eval_formula(
    expr: str,
    size: int,
    var_names: tuple[str, ...] = ("t",),
    **variables: Any,
) -> np.ndarray:
    """Вычисляет формулу и возвращает одномерный массив float длины `size`."""
    if size <= 0:
        return np.array([], dtype=float)

    all_names = tuple(dict.fromkeys((*var_names, *variables.keys())))
    func = parse_math_expression(expr, all_names)
    res = func(**variables)

    if res.ndim == 0:
        return np.full(size, float(res), dtype=float)

    arr = np.ravel(res).astype(float, copy=False)
    if len(arr) == size:
        return arr
    if len(arr) == 1:
        return np.full(size, float(arr[0]), dtype=float)

    out = np.full(size, np.nan, dtype=float)
    n_copy = min(size, len(arr))
    out[:n_copy] = arr[:n_copy]
    return out
