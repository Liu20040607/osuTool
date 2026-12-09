import numpy as np
import pytest

from osutool.live import LiveKey, summarize
from osutool.mock import make_mock
from osutool.rt_model import Setting, simulate


@pytest.mark.parametrize("s", [Setting(0.8, 0.2, 0.2, False), Setting(0.5, 0.1, 0.3, True),
                               Setting(1.2, 0.3, 0.1, False)])
def test_live_matches_offline_simulation(s):
    rec = make_mock(220, 6, seed=11, holds=6)
    t, d = rec.t, rec.depth_mm()[:, 0]
    (pr,), (rl,) = simulate(t, d, [s], releases=True)
    lk = LiveKey(s)
    lp, lr = [], []
    for ti, di in zip(t, d):
        p, r, _ = lk.feed(ti, float(di))
        if p:
            lp.append(ti)
        if r:
            lr.append(ti)
    np.testing.assert_array_equal(lp, pr)
    np.testing.assert_array_equal(lr, rl)


def test_short_lift_reports_amount_and_need():
    s = Setting(0.8, 0.2, 0.3, False)
    t = np.arange(0, 1, 0.001)
    # 壓到 2.0 → 抬到 1.8（只抬 0.2，RT 放開要 0.3）→ 再壓到 2.1 → 抬到 1.0（放開）
    d = np.interp(t, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0], [0, 2.0, 1.8, 2.1, 1.0, 1.0, 1.0])
    lk = LiveKey(s)
    events = [e for ti, di in zip(t, d) if (e := lk.feed(ti, float(di))[2])]
    assert len(events) == 1
    assert abs(events[0].lift - 0.2) < 0.01 and events[0].need == 0.3
    assert lk.presses == 1 and lk.releases == 1


def test_noise_is_not_a_short_lift():
    s = Setting(0.8, 0.2, 0.3, False)
    rng = np.random.default_rng(0)
    t = np.arange(0, 1, 0.001)
    d = np.where(t > 0.1, 2.0, 0.0) + rng.normal(0, 0.01, len(t))
    lk = LiveKey(s)
    for ti, di in zip(t, d):
        lk.feed(ti, float(di))
    assert lk.short_lifts == []


def test_summary_suggests_smaller_release_when_close():
    s = Setting(0.8, 0.2, 0.3, False)
    lk = LiveKey(s)
    from osutool.live import ShortLift
    lk.presses = 100
    lk.short_lifts = [ShortLift(0, x, 0.3) for x in (0.25, 0.26, 0.28, 0.24)]
    text = "\n".join(summarize(["Z", "X"], [lk, LiveKey(s)], 120))
    assert "RT 放開可以試著改小" in text
