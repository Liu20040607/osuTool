"""錄製檔的讀寫格式（.npz）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import DEFAULT_MM_PER_UNIT
from .keys import DEFAULT_KEYS

KEYS = DEFAULT_KEYS  # 舊版相容：錄製檔沒有記錄按鍵時的預設值


@dataclass
class Recording:
    t: np.ndarray  # 秒，從錄製開始算
    raw: np.ndarray  # (n, 2) SDK 原始值 0~1
    digital: np.ndarray | None  # (n, 2) 實際的按鍵狀態（韌體判定），可能沒有
    meta: dict = field(default_factory=dict)

    @property
    def bpm(self) -> float:
        return float(self.meta["bpm"])

    @property
    def key_names(self) -> list[str]:
        """這份錄製檔的兩顆鍵（舊檔案沒有記錄時為 V/B）。"""
        ks = self.meta.get("keys") or list(KEYS)
        return [str(k) for k in ks][:2] if len(ks) >= 2 else list(KEYS)

    def depth_mm(self, mm_per_unit: float | None = None) -> np.ndarray:
        scale = mm_per_unit or self.meta.get("mm_per_unit", DEFAULT_MM_PER_UNIT)
        return self.raw.astype(np.float64) * scale

    def save(self, path):
        arrays = dict(t=self.t, raw=self.raw, meta=json.dumps(self.meta))
        if self.digital is not None:
            arrays["digital"] = self.digital
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> "Recording":
        z = np.load(path, allow_pickle=False)
        digital = z["digital"] if "digital" in z.files else None
        return cls(z["t"], z["raw"], digital, json.loads(str(z["meta"])))
