import numpy as np

from osutool.rt_model import Setting, simulate, simulate_one

FS = 1000.0
T_KEY = 2 * 60 / 220 / 4  # 220 BPM 1/4 stream，單鍵週期約 136ms


def osc(lo, hi, seconds=2.0, period=T_KEY, lead=0.2):
    """先從 0 壓到 hi，之後在 lo..hi 之間來回。"""
    t = np.arange(0, seconds, 1 / FS)
    d = lo + (hi - lo) * (0.5 + 0.5 * np.cos(2 * np.pi * (t - lead) / period))
    ramp = t < lead
    d[ramp] = hi * t[ramp] / lead
    return t, d


def expected_cycles(seconds=2.0, lead=0.2, period=T_KEY):
    return int((seconds - lead) / period) + 1


def test_small_lift_never_releases():
    # 抬起只有 0.15mm，RT 放開 0.2 → 只觸發第一下
    t, d = osc(1.5, 1.65)
    presses = simulate_one(t, d, Setting(0.8, 0.2, 0.2, False))
    assert len(presses) == 1


def test_enough_lift_hits_every_stroke():
    t, d = osc(1.35, 1.65)
    presses = simulate_one(t, d, Setting(0.8, 0.2, 0.2, False))
    assert abs(len(presses) - expected_cycles()) <= 1


def test_shallow_strokes_need_crt():
    # 先壓到 1.5，之後只在 0.3~0.7（觸發點以上）來回
    t = np.arange(0, 2.0, 1 / FS)
    d = 0.5 + 0.2 * np.cos(2 * np.pi * t / T_KEY)
    d[:200] = np.linspace(0, 1.5, 200)
    d[200:260] = np.linspace(1.5, 0.7, 60)
    off = simulate_one(t, d, Setting(0.8, 0.2, 0.2, False))
    on = simulate_one(t, d, Setting(0.8, 0.2, 0.2, True))
    assert len(off) == 1
    assert len(on) > 10


def test_crossing_actuation_without_crt():
    # 每下都穿過觸發點：不開 CRT 也每下都觸發
    t, d = osc(0.3, 1.5)
    presses = simulate_one(t, d, Setting(0.8, 0.2, 0.2, False))
    assert abs(len(presses) - expected_cycles()) <= 1


def test_batch_matches_single():
    rng = np.random.default_rng(0)
    t, d = osc(0.4, 1.6)
    d = d + rng.normal(0, 0.02, d.size)
    settings = [Setting(a, p, r, c) for a in (0.5, 1.0) for p in (0.1, 0.3)
                for r in (0.1, 0.3) for c in (False, True)]
    batch = simulate(t, d, settings)
    for s, got in zip(settings, batch):
        np.testing.assert_array_equal(got, simulate_one(t, d, s))
