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


def test_custom_keys_are_labelled_in_report():
    rec = make_mock(220, 8, seed=3, keys="Z,X")
    assert rec.key_names == ["Z", "X"]
    grid = SettingGrid(np.array([0.4, 0.8]), np.array([0.1, 0.2]), np.array([0.1, 0.2]))
    report = analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=grid, top=2)
    assert "Z 鍵" in report and "X 鍵" in report
    assert "每鍵連打漏 Z" in report
    assert "V 鍵" not in report


def test_old_recordings_default_to_v_b(tmp_path):
    rec = make_mock(220, 6, seed=4)
    del rec.meta["keys"]
    rec.save(tmp_path / "old.npz")
    from osutool.recording import Recording
    assert Recording.load(tmp_path / "old.npz").key_names == ["V", "B"]


def test_signal_check_clean_recording():
    from osutool.analysis import signal_check
    chk = signal_check(make_mock(220, 8, seed=5))
    assert chk.n_dead == 0 and chk.dead_until is None and not chk.all_dead
    assert chk.warnings() == []


def test_dead_start_is_detected_and_skipped():
    from osutool.analysis import signal_check
    rec = make_mock(220, 12, seed=6, dead_start=3.0)
    beat0 = rec.meta["beat0"]
    chk = signal_check(rec)
    assert chk.dead_until is not None
    assert beat0 + 2.8 < chk.dead_until < beat0 + 3.3
    assert chk.n_dead > 30
    grid = SettingGrid(np.array([0.4, 0.8]), np.array([0.1, 0.2]), np.array([0.1, 0.2]))
    report = analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=grid, top=2)
    assert "SDK 沒有回傳深度" in report
    w0 = float(report.split("分析區間 ")[1].split("s")[0])
    assert w0 >= chk.dead_until + 1.0 - 0.05
    off = float(report.split("假設 CRT關：吻合 ")[1].split("%")[0])
    assert off > 90  # 跳過沒資料的部分後，模型驗證仍然正常


def test_all_dead_recording_stops_with_message():
    import pytest
    rec = make_mock(220, 6, seed=7)
    rec.raw[:] = 0
    with pytest.raises(SystemExit, match="從頭到尾都是 0"):
        analyze(rec, Setting(0.8, 0.2, 0.2, False))


def test_mid_recording_dropout_warns():
    from osutool.analysis import signal_check
    rec = make_mock(220, 10, seed=8)
    m = (rec.t > 7.0) & (rec.t < 7.5)
    rec.raw[m] = 0
    chk = signal_check(rec)
    assert chk.dead_until is None and chk.n_dead > 0
    assert any("中途" in w for w in chk.warnings())


def test_mid_dropout_is_excluded_from_window():
    rec = make_mock(220, 14, seed=9)
    beat0 = rec.meta["beat0"]
    m = (rec.t > beat0 + 9.0) & (rec.t < beat0 + 9.6)
    rec.raw[m] = 0
    grid = SettingGrid(np.array([0.4, 0.8]), np.array([0.1, 0.2]), np.array([0.1, 0.2]))
    report = analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=grid, top=2)
    w0 = float(report.split("分析區間 ")[1].split("s")[0])
    w1 = float(report.split(" ~ ")[1].split("s")[0])
    assert w1 < beat0 + 9.0 or w0 > beat0 + 9.6
    off = float(report.split("假設 CRT關：吻合 ")[1].split("%")[0])
    assert off > 90


def test_one_key_without_digital_skips_validation():
    from osutool.analysis import signal_check
    rec = make_mock(220, 8, seed=10, keys="Z,X")
    rec.digital[:, 1] = False
    chk = signal_check(rec)
    assert chk.no_digital == ["X"]
    grid = SettingGrid(np.array([0.4, 0.8]), np.array([0.1, 0.2]), np.array([0.1, 0.2]))
    report = analyze(rec, Setting(0.8, 0.2, 0.2, False), grid=grid, top=2)
    assert "模型驗證" not in report.split("注意")[0] and "沒有記錄到 X" in report
