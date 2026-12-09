"""產生模擬的 stream 錄製檔，用來在沒有鍵盤的環境測試分析流程。

模擬的手指：兩顆鍵交替，每下按壓深度與抬起高度都有隨機變化，
後段會疲勞（抬起高度變小），會讓 RT 放開靈敏度太大的設定開始漏打。
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from . import DEFAULT_MM_PER_UNIT
from .keys import DEFAULT_KEYS, names, parse_keys
from .recording import Recording
from .rt_model import Setting, simulate
from .session import plan_session


def _key_curve(t, hits, rng, lift_mu, T, peak_mu=1.9):
    """單鍵的深度曲線：在每個 hit 附近壓到底，兩下之間抬起。"""
    n = len(hits)
    peaks = np.clip(rng.normal(peak_mu, 0.3, n), min(0.9, peak_mu), 3.9)
    lifts = np.maximum(0.05, rng.normal(lift_mu, 0.15))
    kt, kd = [hits[0] - 0.3], [0.0]
    for j, h in enumerate(hits):
        if j > 0:
            kt.append((hits[j - 1] + h) / 2 + 0.1 * T)
            kd.append(max(0.0, peaks[j - 1] - lifts[j]))
        kt.append(h + 0.35 * T)
        kd.append(peaks[j])
    kt.append(hits[-1] + 0.4)
    kd.append(0.0)
    kt, kd = np.array(kt), np.array(kd)
    # 關鍵點之間用餘弦平滑插值
    idx = np.clip(np.searchsorted(kt, t) - 1, 0, len(kt) - 2)
    u = np.clip((t - kt[idx]) / (kt[idx + 1] - kt[idx]), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * u)
    return kd[idx] + (kd[idx + 1] - kd[idx]) * w


def _hold_curve(t, holds, rng, peak_mu, wobble, rest, start, lat, jitter):
    """滑條段的深度曲線：按下 → 按住（會慢慢放鬆 wobble mm）→ 放開，休息時停在 rest mm。"""
    d = np.where(t >= start, rest, 0.0)
    for s, e, _ in holds:
        ps = s + lat + rng.normal(0, jitter)
        re = e + lat + rng.normal(0, jitter)
        peak = float(np.clip(rng.normal(peak_mu, 0.2), 0.9, 3.9))
        w = wobble * rng.uniform(0.6, 1.0)
        down = (t >= ps - 0.03) & (t < ps)
        u = (t[down] - (ps - 0.03)) / 0.03
        d[down] = rest + (peak - rest) * (0.5 - 0.5 * np.cos(np.pi * u))
        hold = (t >= ps) & (t < re)
        d[hold] = peak - w * (1 - np.exp(-(t[hold] - ps) / 0.08))
        end_d = peak - w * (1 - np.exp(-(re - ps) / 0.08))
        up = (t >= re) & (t < re + 0.03)
        u = (t[up] - re) / 0.03
        d[up] = end_d + (rest - end_d) * (0.5 - 0.5 * np.cos(np.pi * u))
    return d


def make_mock(bpm: float = 220, seconds: float = 20, seed: int = 1,
              true_setting: Setting = Setting(0.8, 0.2, 0.2, False),
              jitter_ms: float = 6.0, latency_ms: float = 30.0,
              fatigue: bool = True, fs: float = 1000.0, keys=DEFAULT_KEYS,
              dead_start: float = 0.0, holds: int = 0, hold_wobble: float = 0.15,
              rest_depth: float = 0.0, lift_mu: float = 0.9, peak_mu: float = 1.9) -> Recording:
    """產生模擬錄製檔。

    dead_start：前幾秒（從節拍器正式開始算）SDK 沒有回傳深度。
    holds：滑條測試的數量（0＝只有連打）。hold_wobble：按住時手指放鬆的量（mm）。
    rest_depth：滑條之間手指停在幾 mm。lift_mu / peak_mu：連打時每下抬起量 / 壓到的深度（mm）。
    """
    keys = parse_keys(keys)
    rng = np.random.default_rng(seed)
    plan = plan_session(bpm, 8, seconds, holds)
    T = 60 / bpm / 4
    beat0 = plan.beat0
    total = plan.total
    n_hits = int(seconds / T)
    slots = beat0 + latency_ms / 1000 + np.arange(n_hits) * T
    hits = slots + rng.normal(0, jitter_ms / 1000, n_hits)

    # 細時間軸（模擬韌體）與 SDK 取樣時間軸
    fine = np.arange(0, total, 1 / 8000)
    t = np.arange(0, total, 1 / fs)
    progress = np.arange(n_hits) / n_hits
    lift = np.where(fatigue & (progress > 0.6), lift_mu - (progress - 0.6) * 1.6, lift_mu)

    raw = np.zeros((len(t), 2), np.float32)
    dig = np.zeros((len(t), 2), bool)
    hold_start = plan.hold_lead[0] if plan.hold_lead else total
    for k in range(2):
        sel = slice(k, None, 2)
        curve = _key_curve(fine, hits[sel], rng, lift[sel], T, peak_mu)
        if holds:
            mine = [h for h in plan.holds if h[2] == k]
            curve = np.where(fine >= hold_start - 0.05,
                             _hold_curve(fine, mine, rng, peak_mu, hold_wobble, rest_depth,
                                         hold_start - 0.05, latency_ms / 1000, jitter_ms / 1000),
                             curve)
        # 感測器雜訊（韌體和 SDK 看到的是同一條訊號）
        noise = np.convolve(rng.normal(0, 0.02, len(fine)), np.ones(8) / 8, "same")
        curve = np.maximum(curve + noise, 0.0)
        # 韌體以細時間軸判定真正的按鍵狀態
        (pr,), (rl,) = simulate(fine, curve, [true_setting], releases=True)
        ev_t = np.concatenate([pr, rl])
        ev_v = np.concatenate([np.ones(len(pr)), np.zeros(len(rl))])
        order = np.argsort(ev_t, kind="stable")
        ev_t, ev_v = ev_t[order], ev_v[order]
        pos = np.searchsorted(ev_t, t - 0.001, side="right") - 1  # 約 1ms 延遲
        dig[:, k] = np.where(pos >= 0, ev_v[np.maximum(pos, 0)] > 0.5, False)
        # SDK 取樣：量化成 8-bit
        d = np.interp(t, fine, curve)
        raw[:, k] = np.clip(np.round(d / DEFAULT_MM_PER_UNIT * 255) / 255, 0, 1)
    if dead_start > 0:
        raw[t < beat0 + dead_start] = 0.0

    return Recording(t, raw, dig, dict(
        bpm=bpm, beat0=beat0, seconds=seconds, keys=names(keys), **plan.meta(),
        mm_per_unit=DEFAULT_MM_PER_UNIT, source="mock", seed=seed, dead_start=dead_start,
        created=datetime.now().isoformat(timespec="seconds")))
