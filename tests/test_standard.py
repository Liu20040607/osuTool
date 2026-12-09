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
