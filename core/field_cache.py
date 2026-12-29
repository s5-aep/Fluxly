"""Ограниченный кэш численных вкладов. Общий для GUI и потока карты."""

from __future__ import annotations
from collections import OrderedDict, Counter
from dataclasses import dataclass
from threading import RLock
from .settings import PerformanceSettings
import numpy as np


@dataclass(frozen=True)
class Record:
    signature: tuple
    values: np.ndarray


class FieldCache:
    def __init__(self) -> None:
        self.lock = RLock()
        self.tables = (OrderedDict(), OrderedDict())
        self.bytes_used: int = 0
        self.limit: int = 0
        self.enabled = (False, False)
        self.epoch: int = 0
        self.context: tuple = ()
        self.stats: Counter = Counter()

    def begin(self, owners: set[int], cfg: PerformanceSettings, dragging: bool) -> int:
        """Старые фоновые задания больше не могут записать результат."""
        with self.lock:
            context = (frozenset(owners), cfg, dragging)
            if self.context != context:
                self.epoch += 1
                self.context = context
            self.limit = cfg.field_cache_mib * 1024**2
            self.enabled = (cfg.field_cache, cfg.field_cache and cfg.preview_cache)
            for mode, table in enumerate(self.tables):
                for key in list(table):
                    owner, kind = key
                    if (
                        not self.enabled[mode]
                        or (owner is None and not dragging)
                        or (owner is not None and owner not in owners)
                    ):
                        self.bytes_used -= table.pop(key).values.nbytes
            self._trim()
            return self.epoch

    def _trim(self) -> None:
        while self.bytes_used > self.limit:
            table = self.tables[1] or self.tables[0]
            self.bytes_used -= table.popitem(last=False)[1].values.nbytes

    def read(self, draft: bool, key: tuple, signature: tuple) -> np.ndarray | None:
        with self.lock:
            table = self.tables[draft]
            item = table.get(key)
            if item is not None and item.signature == signature:
                table.move_to_end(key)
                self.stats["static_hits" if key[0] is None else "hits"] += 1
                return item.values
            return None

    def write(self, epoch: int, draft: bool, key: tuple, signature: tuple, values: np.ndarray) -> None:
        with self.lock:
            if epoch != self.epoch or not self.enabled[draft] or values.nbytes > self.limit:
                return
            table = self.tables[draft]
            if key in table:
                self.bytes_used -= table.pop(key).values.nbytes
            values.setflags(write=False)
            table[key] = Record(signature, values)
            self.bytes_used += values.nbytes
            self._trim()
