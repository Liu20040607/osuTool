"""Rapid Trigger 模擬。

輸入一條按鍵深度曲線（mm），對多組設定同時模擬，回傳每組設定的觸發（按下）時間。

模型（對照 Wootility 的行為）：
- 第一次按下：深度到達觸發點 A。
- 之後由 RT 接手：
  - 按住時，從最深處回彈 R（release 靈敏度）就放開。
  - 放開時，從最淺處再往下壓 P（press 靈敏度）就再次觸發。
- 沒開 Continuous RT：只要鍵回到觸發點以上（深度 < A）就完全重置，
  下一下必須重新壓過 A。
- 開 Continuous RT：RT 一路有效，直到鍵回到頂端死區（深度 <= top_deadzone）才重置。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Setting:
    actuation: float  # mm
    rt_press: float  # mm
    rt_release: float  # mm
    continuous: bool

    def label(self) -> str:
        crt = "CRT開" if self.continuous else "CRT關"
        return (f"觸發 {self.actuation:.2f} / RT 按下 {self.rt_press:.2f} "
                f"放開 {self.rt_release:.2f} / {crt}")


@dataclass
class SettingGrid:
    actuations: np.ndarray
    presses: np.ndarray
    releases: np.ndarray
    continuous: tuple[bool, ...] = (False, True)

    @classmethod
    def default(cls, step: float = 0.1) -> "SettingGrid":
        def rng(lo, hi):
            return np.round(np.arange(lo, hi + step / 2, step), 3)
        return cls(rng(0.2, 2.0), rng(0.1, 0.8), rng(0.1, 0.8))

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (len(self.continuous), len(self.actuations),
                len(self.presses), len(self.releases))

    def settings(self) -> list[Setting]:
        # 順序與 shape 一致：(continuous, actuation, press, release)
        return [Setting(float(a), float(p), float(r), bool(c))
                for c, a, p, r in product(self.continuous, self.actuations,
                                          self.presses, self.releases)]


def simulate(t: np.ndarray, depth: np.ndarray, settings: list[Setting],
             top_deadzone: float = 0.1, releases: bool = False):
    """對每組設定模擬，回傳每組的按下時間陣列（秒）。

    releases=True 時回傳 (按下列表, 放開列表)。
    """
    n = len(settings)
    A = np.array([s.actuation for s in settings])
    P = np.array([s.rt_press for s in settings])
    R = np.array([s.rt_release for s in settings])
    C = np.array([s.continuous for s in settings])

    pressed = np.zeros(n, bool)
    armed = np.zeros(n, bool)  # 已經過第一次觸發、RT 生效中
    ext = np.zeros(n)  # 按住時記最深，放開時記最淺

    ev_samples: list[int] = []
    ev_cfgs: list[np.ndarray] = []
    rel_samples: list[int] = []
    rel_cfgs: list[np.ndarray] = []

    for i, d in enumerate(depth):
        d = float(d)
        reset = np.where(C, d <= top_deadzone, d < A)
        reset_rel = pressed & reset
        pressed &= ~reset
        armed &= ~reset

        active = ~reset
        first = active & ~armed & (d >= A)
        rt = active & armed

        hold = rt & pressed
        free = rt & ~pressed
        ext = np.where(hold, np.maximum(ext, d), ext)
        ext = np.where(free, np.minimum(ext, d), ext)
        rel = hold & (d <= ext - R + 1e-9)
        re_press = free & (d >= ext + P - 1e-9)

        press_ev = first | re_press
        pressed = (pressed | press_ev) & ~rel
        armed |= first
        changed = press_ev | rel
        if changed.any():
            ext = np.where(changed, d, ext)
        if press_ev.any():
            idx = np.flatnonzero(press_ev)
            ev_samples.extend([i] * len(idx))
            ev_cfgs.append(idx)
        if releases:
            rel_ev = rel | reset_rel
            if rel_ev.any():
                idx = np.flatnonzero(rel_ev)
                rel_samples.extend([i] * len(idx))
                rel_cfgs.append(idx)

    presses = _group(t, n, ev_samples, ev_cfgs)
    if releases:
        return presses, _group(t, n, rel_samples, rel_cfgs)
    return presses


def _group(t, n, samples, cfgs) -> list[np.ndarray]:
    out: list[np.ndarray] = [np.empty(0) for _ in range(n)]
    if cfgs:
        cfg = np.concatenate(cfgs)
        smp = np.asarray(samples)
        order = np.argsort(cfg, kind="stable")
        cfg, smp = cfg[order], smp[order]
        bounds = np.searchsorted(cfg, np.arange(n + 1))
        for k in range(n):
            out[k] = t[smp[bounds[k]:bounds[k + 1]]]
    return out


def simulate_one(t, depth, setting: Setting, top_deadzone: float = 0.1) -> np.ndarray:
    return simulate(t, depth, [setting], top_deadzone)[0]
