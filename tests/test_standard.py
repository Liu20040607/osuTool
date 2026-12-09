import numpy as np
import pytest

from osutool.analysis import analyze
from osutool.mock import make_mock
from osutool.rt_model import Setting, SettingGrid, debounce
from osutool.session import plan_session
from osutool.standard import (EXTRA_WEIGHT, HoldResult, HoldStats, Outcome, crt_verdict,
                              evaluate_holds, find_holds, hold_stats, release_bounds)

GRID = SettingGrid(np.array([0.4, 0.8, 1.2]), np.array([0.1, 0.2]),
                   np.array([0.1, 0.2, 0.3, 0.5, 0.8]))


def test_plan_has_alternating_holds_after_stream():
    p = plan_session(220, 8, 10, holds=6)
    beat = 60 / 220
    assert len(p.holds) == 6 and [k for *_, k in p.holds] == [0, 1, 0, 1, 0, 1]
    assert p.hold_lead[0] > p.stream_end
    assert [round((e - s) / beat) for s, e, _ in p.holds] == [1, 1, 2, 1, 1, 2]
    assert p.total > p.holds[-1][1]
    assert plan_session(220, 8, 10, holds=0).holds == []


def test_hold_wobble_is_measured():
    rec = make_mock(220, 6, seed=1, holds=12, hold_wobble=0.3)
    hs = hold_stats(rec.t, rec.depth_mm(), [tuple(h) for h in rec.meta["holds"]], 60 / 220)
    assert len(hs.regions) == 12
    assert 0.15 < np.median(hs.wobble) < 0.4


def test_find_holds_ignores_final_release():
    t = np.arange(0, 1.0, 0.001)
    d = np.zeros_like(t)
    d[(t >= 0.2) & (t < 0.6)] = 2.0  # 穩穩按住
    d[(t >= 0.6) & (t < 0.63)] = np.linspace(2.0, 0.0, 30)  # 正常放開
    r = find_holds(t, d, 0, 1, 60 / 220)
    assert len(r) == 1 and r[0].wobble < 0.05


def test_evaluate_holds_counts_break_inside_hold():
    t = np.arange(0, 2.0, 0.001)
    d = np.zeros_like(t)
    d[(t >= 0.5) & (t < 1.0)] = 2.0
    stats = HoldStats(find_holds(t, d, 0, 2, 60 / 220), 1, np.array([]))
    ok = evaluate_holds(t, [np.array([0.5]), np.array([])], [np.array([1.0]), np.array([])],
                        stats, 0, 2)
    broken = evaluate_holds(t, [np.array([0.5, 0.8]), np.array([])],
                            [np.array([0.7, 1.0]), np.array([])], stats, 0, 2)
    assert ok == HoldResult(0, 0, 0)
    assert broken.breaks == 1 and broken.extras == 0


def test_debounce_merges_chatter_only():
    p, r = debounce(np.array([1.0, 1.002, 1.004, 1.2]), np.array([1.001, 1.003, 1.1, 1.3]))
    np.testing.assert_allclose(p, [1.0, 1.2])
    np.testing.assert_allclose(r, [1.1, 1.3])


def test_bounds_fit_and_conflict():
    hs = HoldStats([], 0, np.array([]))
    assert release_bounds(None, np.full(20, 0.5)).fits is None
    from osutool.standard import HoldRegion
    hs.regions = [HoldRegion(0, 0, 0, 0, w) for w in (0.2, 0.2, 0.25)]
    assert release_bounds(hs, np.full(20, 0.5)).fits is True
    hs.regions = [HoldRegion(0, 0, 0, 0, w) for w in (0.6, 0.6, 0.7)]
    assert release_bounds(hs, np.full(20, 0.5)).fits is False


def _o(breaks=0, extras=0, crt=False):
    return Outcome(Setting(0.8, 0.1, 0.3, crt), breaks, extras, HoldResult(0, 0, 0), 10.0, 0.0)


def test_crt_verdict_branches():
    assert crt_verdict(_o(0, 0, True), _o(1, 0), 200, 0.0)[0] == "都可以"
    v, why = crt_verdict(_o(0, 0, True), _o(10, 0), 200, 0.2)
    assert v == "開" and any("20%" in w for w in why)
    v, why = crt_verdict(_o(0, 20, True), _o(0, 0), 200, 0.0)
    assert v == "不用開" and any("多按" in w for w in why)
    assert EXTRA_WEIGHT < 1


def _report(**kw):
    rec = make_mock(220, 10, seed=3, holds=12, fatigue=False, **kw)
    return analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=GRID, top=3)


def test_report_leads_with_standard_verdict():
    r = _report()
    head = r.split("─── 以下是詳細資料")[0]
    assert "【結論：osu! standard】" in head and "RT 不中斷" in head
    assert "安全範圍" in head
    # 有滑條測試時，不會只為了連打推薦最小的 RT 放開
    rel = float(head.split("建議設定：")[1].split("RT 放開 ")[1].split(" ")[0])
    lo = float(head.split("下限 ")[1].split("mm")[0])
    assert rel > lo


def test_report_flags_unfixable_conflict():
    r = _report(hold_wobble=0.7, lift_mu=0.45)
    assert "沒有任何 RT 放開值能同時顧到兩邊" in r and "建議練習" in r


def test_shallow_presses_recommend_crt_at_current_actuation():
    r = _report(peak_mu=1.0, lift_mu=0.6)
    assert "RT 不中斷（Continuous Rapid Trigger）：開（以你目前的觸發點 0.80mm 比較）" in r


def test_stream_window_excludes_hold_section():
    rec = make_mock(220, 8, seed=4, holds=6)
    r = analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=GRID, top=2)
    w1 = float(r.split(" ~ ")[1].split("s")[0])
    assert w1 <= rec.meta["stream"][1] + 0.3


def test_old_recording_without_holds_says_so():
    r = analyze(make_mock(220, 8, seed=5), Setting(0.8, 0.2, 0.2, False), grid=GRID, top=2)
    assert "這次沒有滑條測試" in r


# ---------- 第二輪審查的回歸測試 ----------

BEAT = 60 / 220


def _hold_curve(release_s=0.03, slip=None, bounce=False, rest=0.0):
    """t=0.5 開始按住 2 拍（到 0.5+2*BEAT），1.8mm。"""
    t = np.arange(0, 2.0, 0.001)
    s, e = 0.5, 0.5 + 2 * BEAT
    d = np.full_like(t, rest)
    d[(t >= s) & (t < e)] = 1.8
    ramp = (t >= e) & (t < e + release_s)
    d[ramp] = 1.8 + (rest - 1.8) * (t[ramp] - e) / release_s
    if slip:
        m = (t >= s + 0.8 * BEAT) & (t < s + 0.8 * BEAT + slip)
        d[m] = 0.2
    if bounce:
        m = (t >= e + release_s + 0.04) & (t < e + release_s + 0.06)
        d[m] = 0.6
    return t, d, s, e


@pytest.mark.parametrize("release_s", [0.03, 0.1, 0.15])
def test_slow_release_is_not_wobble(release_s):
    from osutool.standard import find_hold
    t, d, s, e = _hold_curve(release_s)
    r = find_hold(t, d, s, e, 0.0, BEAT)
    assert r is not None and r.wobble < 0.1 and not r.slip


def test_post_release_bounce_is_ignored():
    from osutool.standard import find_hold
    t, d, s, e = _hold_curve(bounce=True)
    r = find_hold(t, d, s, e, 0.0, BEAT)
    assert r.wobble < 0.1


def test_slip_mid_hold_is_one_broken_hold():
    from osutool.standard import find_hold
    t, d, s, e = _hold_curve(slip=0.3 * BEAT)
    r = find_hold(t, d, s, e, 0.0, BEAT)
    assert r.slip
    stats = HoldStats([r], 1, np.array([]))
    assert len(stats.wobble) == 0  # 不算進晃動（下限）
    from osutool.rt_model import simulate_events
    for rel in (0.1, 0.4, 0.8):
        for crt in (False, True):
            (p,), (q,) = simulate_events(t, d, [Setting(0.8, 0.2, rel, crt)])
            h = evaluate_holds(t, [p, np.array([])], [q, np.array([])], stats, 0, 2)
            assert h.breaks == 1


def test_rest_depth_near_threshold_does_not_inflate_bound():
    def lo(rest):
        rec = make_mock(220, 6, seed=3, holds=12, hold_wobble=0.1, rest_depth=rest)
        hs = hold_stats(rec.t, rec.depth_mm(), [tuple(h) for h in rec.meta["holds"]], BEAT)
        assert len(hs.regions) == 12 and hs.slips == 0
        return release_bounds(hs, np.full(20, 1.0)).lo
    assert abs(lo(0.38) - lo(0.0)) < 0.05


def test_failed_hold_detection_is_reported_not_scored():
    rec = make_mock(220, 8, seed=6, holds=12)
    rec.raw[rec.t > rec.meta["stream"][1] + 0.2] = 0  # 滑條測試時完全沒按
    r = analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=GRID, top=2)
    assert "滑條測試只偵測到 0 / 12" in r and "這次沒有滑條測試" not in r
    assert "滑條斷" not in r.split("建議設定：")[1].split("\n")[1]


def test_recommendation_does_not_break_sliders_when_in_range_option_exists():
    rec = make_mock(220, 10, seed=3, holds=12, hold_wobble=0.1)
    r = analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=SettingGrid.default(0.1), top=3)
    head = r.split("─── 以下是詳細資料")[0]
    assert "安全範圍" in head
    sim = head.split("模擬：")[1].split("\n")[0]
    assert "滑條斷 0" in sim


def test_holds_found_when_user_starts_on_other_key():
    rec = make_mock(220, 8, seed=12, holds=12, hold_wobble=0.2)
    meta = [tuple(h) for h in rec.meta["holds"]]
    base = hold_stats(rec.t, rec.depth_mm(), meta, BEAT)
    swapped = rec.raw.copy()
    m = rec.t > rec.meta["stream"][1] + 0.1
    swapped[m] = swapped[m][:, ::-1]
    rec.raw = swapped
    hs = hold_stats(rec.t, rec.depth_mm(), meta, BEAT)
    assert len(hs.regions) == 12 and hs.slips == 0
    lo = lambda h: release_bounds(h, np.full(20, 1.0)).lo  # noqa: E731
    assert abs(lo(hs) - lo(base)) < 0.05
