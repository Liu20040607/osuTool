import numpy as np

from osutool.analysis import analyze, evaluate
from osutool.mock import make_mock
from osutool.rt_model import Setting, SettingGrid

T = 60 / 220 / 4


def test_evaluate_perfect_stream():
    times = np.arange(200) * T
    m = evaluate(times[0::2], times[1::2], 1.0, 12.0, T, 0.0)
    assert m.misses == 0 and m.extras == 0
    assert m.jitter_ms < 0.01 and m.alt_breaks == 0


def test_evaluate_counts_miss_and_extra():
    times = np.arange(200) * T
    v, b = times[0::2], times[1::2]
    v = np.delete(v, 40)  # 漏一下
    b = np.sort(np.append(b, b[60] + 0.005))  # 多一下
    m = evaluate(v, b, 1.0, 12.0, T, 0.0)
    assert m.misses == 1 and m.extras == 1


def test_analyze_mock_end_to_end():
    rec = make_mock(220, 8, seed=2)
    grid = SettingGrid(np.array([0.4, 0.8, 1.2]), np.array([0.1, 0.2, 0.3]),
                       np.array([0.1, 0.2, 0.3]))
    report = analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=grid, top=3)
    assert "假設 CRT關" in report and "建議設定" in report
    # 模擬的韌體是 CRT 關，自動判斷應該選對
    off = float(report.split("假設 CRT關：吻合 ")[1].split("%")[0])
    on = float(report.split("假設 CRT開：吻合 ")[1].split("%")[0])
    assert off > on and off > 90
