"""Windows 端：節拍器 + 高頻率讀取兩顆鍵的深度與實際按鍵狀態。"""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import tempfile
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from . import DEFAULT_MM_PER_UNIT
from .keys import DEFAULT_KEYS, SCAN_NAMES, Key, key, parse_keys
from .recording import Recording
from .session import Plan, plan_session
from .standard import fmt_setting
from .wooting import (Wooting, async_key_state, physical_vk, require_windows, result_name,
                      wait_for_presses)

SR = 44100


def _click(freq: float, ms: float, vol: float) -> np.ndarray:
    n = int(SR * ms / 1000)
    t = np.arange(n) / SR
    return vol * np.sin(2 * np.pi * freq * t) * np.exp(-t * 60)


def metronome_wav(plan: Plan, ticks: bool) -> Path:
    """依時間表產生節拍器 wav。

    預備拍：高音短嗶。連打：每拍大聲、1/4 位置小聲。
    滑條：開始是清脆的高音（按下並按住），結束是低音（放開）。
    """
    beat = plan.beat
    buf = np.zeros(int(SR * (plan.total + 0.5)))

    def put(at: float, wav: np.ndarray):
        i = int(at * SR)
        j = min(len(buf), i + len(wav))
        buf[i:j] += wav[: j - i]

    for k in range(plan.lead_beats):  # 預備拍
        put(k * beat, _click(1500, 40, 0.9))
    k = 0
    while plan.beat0 + k * beat / 4 < plan.stream_end:
        at = plan.beat0 + k * beat / 4
        if k % 4 == 0:
            put(at, _click(1000, 30, 0.7))
        elif ticks:
            put(at, _click(2500, 8, 0.15))
        k += 1
    for at in plan.hold_lead:
        put(at, _click(1500, 40, 0.9))
    for s, e, _ in plan.holds:
        put(s, _click(2000, 60, 0.9))
        put(e, _click(600, 40, 0.8))

    pcm = np.clip(buf, -1, 1)
    path = Path(tempfile.gettempdir()) / f"osutool_metronome_{int(plan.bpm)}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((pcm * 32000).astype("<i2").tobytes())
    return path


def _drain_console():
    """清掉等待／錄製時打進終端機的按鍵，避免結束後被當成指令執行。"""
    try:
        import msvcrt
    except ImportError:
        return
    while msvcrt.kbhit():
        msvcrt.getwch()


def _physical(keys) -> tuple[Key, Key]:
    """依目前輸入法配置換算每顆鍵的 Virtual-Key，讓實際按鍵狀態對應同一顆實體鍵。"""
    return tuple(dataclasses.replace(k, vk=physical_vk(k)) for k in parse_keys(keys))


def _bar(mm: float, width: int = 12) -> str:
    return "█" * int(min(max(mm, 0.0), 4.0) / 4.0 * width)


def connect(keys: tuple[Key, Key], verbose: bool = False) -> Wooting:
    """載入 SDK 並等它真的連上鍵盤（剛初始化的前幾秒常常讀不到）。"""
    sdk = Wooting(verbose=verbose)
    if verbose:
        print(f"已載入: {sdk.path}")
        print(f"初始化回報裝置數量: {sdk.device_count}")

    def status(el, what):
        print(f"\r  連接鍵盤中… {el:4.1f}s（{what}）" + " " * 10, end="", flush=True)

    try:
        waited = sdk.warmup([k.hid for k in keys], status=status)
    except BaseException:
        print()
        sdk.close()
        _drain_console()
        raise
    print(f"\r  SDK 已就緒（等了 {waited:.1f} 秒）" + " " * 30)
    return sdk


def _countdown(sdk: Wooting, keys, mm_per_unit: float, seconds: float = 3.0):
    """倒數時持續讀取（保持 SDK 在讀取狀態），並顯示即時深度。"""
    t0 = time.perf_counter()
    while (el := time.perf_counter() - t0) < seconds:
        depth = [sdk.read(k.hid) * mm_per_unit for k in keys]
        bars = "   ".join(f"{k.name}: {d:4.2f}mm |{_bar(d):<12}|" for k, d in zip(keys, depth))
        print(f"\r  {seconds - el:3.1f} 秒後開始   {bars}   ", end="", flush=True)
        time.sleep(0.02)
    print("\r" + " " * 78 + "\r", end="")


def record(bpm: float, seconds: float, out: Path, rate: float = 2000.0,
           lead_beats: int = 8, ticks: bool = True, keys=DEFAULT_KEYS,
           mm_per_unit: float | None = None, holds: int = 12) -> Recording:
    require_windows()
    import winsound

    keys = _physical(keys)
    mm = mm_per_unit or DEFAULT_MM_PER_UNIT
    k0, k1 = keys
    sdk = connect(keys)
    key_down = async_key_state()
    winmm = ctypes.windll.winmm
    winmm.timeBeginPeriod(1)
    try:
        print(f"\n確認 SDK 有讀到 {k0.name} / {k1.name} 的深度：")
        wait_for_presses(sdk.read, keys, key_down, mm)
        print(f"\nBPM {bpm:g}，先聽 {lead_beats} 個預備拍，接著用 {k0.name}/{k1.name} "
              f"交替打 1/4 stream {seconds:.0f} 秒。")
        if holds > 0:
            print(f"連打結束後是滑條測試（{holds} 個）：再聽 4 個預備拍，"
                  f"之後聽到「高音」就按下並按住、「低音」就放開。第一個滑條用 {k0.name}，之後和 {k1.name} 輪流，"
                  "像打滑條一樣自然地按住就好。")
        _countdown(sdk, keys, mm)
    except BaseException:
        winmm.timeEndPeriod(1)
        sdk.close()
        _drain_console()
        raise

    plan = plan_session(bpm, lead_beats, seconds, holds)
    wav = metronome_wav(plan, ticks)
    total = plan.total
    n_max = int(total * rate * 1.05) + 100
    t_arr = np.zeros(n_max)
    raw = np.zeros((n_max, 2), np.float32)
    dig = np.zeros((n_max, 2), bool)
    h0, h1 = k0.hid, k1.hid
    v0, v1 = k0.vk, k1.vk
    read = sdk.read
    dt = 1.0 / rate
    sdk.errors = 0
    sdk.last_error = None

    gc.disable()
    winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
    t0 = time.perf_counter()
    n = 0
    nxt = t0
    try:
        while True:
            now = time.perf_counter()
            if now < nxt:
                continue
            el = now - t0
            if el >= total or n >= n_max:
                break
            t_arr[n] = el
            raw[n, 0] = read(h0)
            raw[n, 1] = read(h1)
            dig[n, 0] = key_down(v0)
            dig[n, 1] = key_down(v1)
            n += 1
            nxt += dt
            if nxt < now:  # 落後太多就不追
                nxt = now + dt
    finally:
        gc.enable()
        winmm.timeEndPeriod(1)
        winsound.PlaySound(None, 0)
        errors, last_error = sdk.errors, sdk.last_error
        sdk.close()
        _drain_console()

    rec = Recording(
        t_arr[:n], raw[:n], dig[:n],
        dict(bpm=bpm, beat0=plan.beat0, seconds=seconds, keys=[k0.name, k1.name], **plan.meta(),
             mm_per_unit=mm, source="wooting", sample_rate_target=rate,
             sdk_errors=int(errors),
             sdk_last_error=result_name(last_error) if last_error is not None else None,
             created=datetime.now().isoformat(timespec="seconds")))
    rec.save(out)
    eff = n / max(t_arr[n - 1], 1e-9) if n > 1 else 0
    print(f"已存檔 {out}（{n} 筆，實際取樣 {eff:.0f} Hz）")
    from .analysis import signal_check
    for line in signal_check(rec).warnings():
        print(line)
    return rec


def probe(seconds: float = 10.0, keys=DEFAULT_KEYS, mm_per_unit: float | None = None):
    """檢查 SDK、顯示即時深度、量測 SDK 實際更新頻率，並顯示目前壓著哪些鍵。"""
    require_windows()
    keys = _physical(keys)
    try:
        _probe(seconds, keys, mm_per_unit or DEFAULT_MM_PER_UNIT)
    finally:
        _drain_console()


def _probe(seconds: float, keys: tuple[Key, Key], mm: float):
    k0, k1 = keys
    sdk = connect(keys, verbose=True)
    key_down = async_key_state()
    scan = [key(n) for n in SCAN_NAMES]
    print(f"接下來 {seconds:.0f} 秒，請隨意按 {k0.name} 和 {k1.name}"
          "（可試著慢慢壓到你覺得的觸發點）。")
    print("「壓著」那欄會列出 SDK 偵測到正在壓下的鍵（美式配置的實體位置名稱），"
          "可以用來確認 --keys 要填什麼。\n")
    sdk.errors = 0
    t0 = time.perf_counter()
    last = (None, None)
    changes = 0
    samples = 0
    last_print = 0.0
    peak = [0.0, 0.0]
    down_ticks = [0, 0]  # 實際按鍵按下的畫面更新次數
    dead_ticks = [0, 0]  # 其中類比深度是 0 的次數
    try:
        while (el := time.perf_counter() - t0) < seconds:
            a, b = sdk.read(k0.hid), sdk.read(k1.hid)
            samples += 1
            if (a, b) != last:
                changes += 1
                last = (a, b)
            peak = [max(peak[0], a), max(peak[1], b)]
            if el - last_print > 0.05:
                last_print = el
                da, db = key_down(k0.vk), key_down(k1.vk)
                for j, (d, v) in enumerate(((da, a), (db, b))):
                    down_ticks[j] += d
                    dead_ticks[j] += d and v == 0
                held = [k.name for k in scan if sdk.read(k.hid) > 0.05][:6]
                warn = "  ⚠ 有按鍵但深度是 0" if (da and a == 0) or (db and b == 0) else ""
                print(f"\r {k0.name}: {a * mm:4.2f}mm {'■' if da else '□'}   "
                      f"{k1.name}: {b * mm:4.2f}mm {'■' if db else '□'}   "
                      f"壓著: {' '.join(held) or '—':<20}{warn:<16}", end="", flush=True)
    finally:
        errors, last_error = sdk.errors, sdk.last_error
        sdk.close()
    print("\n")
    print(f"讀取次數 {samples / seconds:.0f} 次/秒，數值變化 {changes / seconds:.0f} 次/秒")
    print(f"最大值 {k0.name}={peak[0]:.3f}  {k1.name}={peak[1]:.3f}（壓到底應接近 1.0）")
    if errors:
        print(f"⚠ 讀取時收到 {errors} 次錯誤碼（{result_name(last_error)}），"
              "連線可能不穩，可以換 USB 孔或重新插拔。")
    for k, dn, dd, pk in zip(keys, down_ticks, dead_ticks, peak):
        dead_s = dd * 0.05
        if dead_s <= 0.3 or dd <= 0.2 * dn:
            continue
        if pk > 0:
            print(f"⚠ {k.name} 有約 {dead_s:.1f} 秒實際有按下、深度卻是 0（SDK 可能剛開始時還沒資料）。")
        else:
            print(f"⚠ 鍵盤有送出 {k.name}，但 SDK 讀到的深度一直是 0：可能是 SDK 沒拿到類比資料"
                  "（重新插拔或重開 Wootility），或 Wootility 改過按鍵配置（看「壓著」那欄，用 --keys 指定）。")
    if max(peak) == 0:
        print(f"⚠ 完全沒讀到 {k0.name}/{k1.name} 的深度。確認有按這兩顆鍵，"
              "或用 --keys 指定（看「壓著」那欄顯示的名稱）。")
    elif peak[0] < 0.9 and peak[1] < 0.9:
        print("提醒：壓到底沒有接近 1.0，換算成 mm 的比例可能需要用 --mm-per-unit 調整。")


def overlay(keys=DEFAULT_KEYS, setting=None, mm_per_unit: float | None = None,
            pos=None, scale: float = 1.0, minutes: float | None = None):
    """在 osu! 畫面上疊加即時深度與 RT 狀態，結束時印出統計。"""
    require_windows()
    from .overlay import run_overlay
    keys = _physical(keys)
    mm = mm_per_unit or DEFAULT_MM_PER_UNIT
    sdk = connect(keys)
    winmm = ctypes.windll.winmm
    winmm.timeBeginPeriod(1)  # 讓 time.sleep 精度到 1ms，才讀得到約 1000 Hz
    try:
        print(f"\n用 {fmt_setting(setting)} 即時模擬。")
        print("把 osu! 設成「無邊框」或「視窗」模式（獨佔全螢幕會蓋住疊加視窗），照平常一樣玩。")
        print("疊加視窗不會擋滑鼠。要結束時切回這個終端機視窗按 Ctrl+C"
              + (f"，或 {minutes:g} 分鐘後自動結束。" if minutes else "。"))
        print("  白線：觸發點　藍線：要抬到這裡才會放開（RT 不中斷關時，最高到觸發點）　綠虛線：要壓到這裡才會再觸發")
        print("  閃黃色「抬 x / 需 y」：抬了但沒放開，連打時這下會漏\n")
        sdk.errors = 0
        lines = run_overlay(sdk, keys, setting, mm, pos, scale, minutes)
        errors, last_error = sdk.errors, sdk.last_error
    finally:
        winmm.timeEndPeriod(1)
        sdk.close()
        _drain_console()
    print("\n".join(lines))
    if errors:
        print(f"⚠ 期間 SDK 回傳 {errors} 次錯誤碼（{result_name(last_error)}），統計可能不完整。")
