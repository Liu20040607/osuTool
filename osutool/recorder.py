"""Windows 端：節拍器 + 高頻率讀取 V/B 深度與實際按鍵狀態。"""

from __future__ import annotations

import ctypes
import gc
import tempfile
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from . import DEFAULT_MM_PER_UNIT
from .recording import KEYS, Recording
from .wooting import HID, VK, Wooting, async_key_state, require_windows

SR = 44100


def _click(freq: float, ms: float, vol: float) -> np.ndarray:
    n = int(SR * ms / 1000)
    t = np.arange(n) / SR
    return vol * np.sin(2 * np.pi * freq * t) * np.exp(-t * 60)


def metronome_wav(bpm: float, lead_beats: int, seconds: float, ticks: bool) -> tuple[Path, float]:
    """產生節拍器 wav。回傳 (檔案路徑, 第一個正式拍的時間)。"""
    beat = 60.0 / bpm
    start = lead_beats * beat
    total = start + seconds + 0.5
    buf = np.zeros(int(SR * total))

    def put(at: float, wav: np.ndarray):
        i = int(at * SR)
        j = min(len(buf), i + len(wav))
        buf[i:j] += wav[: j - i]

    for k in range(lead_beats):  # 預備拍
        put(k * beat, _click(1500, 40, 0.9))
    k = 0
    while start + k * beat / 4 < start + seconds:
        at = start + k * beat / 4
        if k % 4 == 0:
            put(at, _click(1000, 30, 0.7))
        elif ticks:
            put(at, _click(2500, 8, 0.15))
        k += 1

    pcm = np.clip(buf, -1, 1)
    path = Path(tempfile.gettempdir()) / f"osutool_metronome_{int(bpm)}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((pcm * 32000).astype("<i2").tobytes())
    return path, start


def record(bpm: float, seconds: float, out: Path, rate: float = 2000.0,
           lead_beats: int = 8, ticks: bool = True) -> Recording:
    require_windows()
    import msvcrt
    import winsound

    sdk = Wooting()
    if sdk.device_count == 0:
        print("警告：SDK 回報 0 個裝置，請確認鍵盤已連線且 Wootility 已開啟類比輸出。")
    key_down = async_key_state()
    winmm = ctypes.windll.winmm
    winmm.timeBeginPeriod(1)

    wav, beat0 = metronome_wav(bpm, lead_beats, seconds, ticks)
    total = beat0 + seconds
    n_max = int(total * rate * 1.05) + 100
    t_arr = np.zeros(n_max)
    raw = np.zeros((n_max, 2), np.float32)
    dig = np.zeros((n_max, 2), bool)
    hv, hb = HID["V"], HID["B"]
    vv, vb = VK["V"], VK["B"]
    read = sdk.read
    dt = 1.0 / rate

    print(f"BPM {bpm}，先聽 {lead_beats} 個預備拍，接著用 V/B 交替打 1/4 stream {seconds:.0f} 秒。")
    print("3 秒後開始…")
    time.sleep(3)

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
            raw[n, 0] = read(hv)
            raw[n, 1] = read(hb)
            dig[n, 0] = key_down(vv)
            dig[n, 1] = key_down(vb)
            n += 1
            nxt += dt
            if nxt < now:  # 落後太多就不追
                nxt = now + dt
    finally:
        gc.enable()
        winmm.timeEndPeriod(1)
        winsound.PlaySound(None, 0)
        sdk.close()
        while msvcrt.kbhit():  # 清掉錄製時打進終端機的 v/b
            msvcrt.getwch()

    rec = Recording(
        t_arr[:n], raw[:n], dig[:n],
        dict(bpm=bpm, beat0=beat0, seconds=seconds, keys=list(KEYS),
             mm_per_unit=DEFAULT_MM_PER_UNIT, source="wooting",
             sample_rate_target=rate, created=datetime.now().isoformat(timespec="seconds")))
    rec.save(out)
    eff = n / max(t_arr[n - 1], 1e-9) if n > 1 else 0
    print(f"已存檔 {out}（{n} 筆，實際取樣 {eff:.0f} Hz）")
    return rec


def probe(seconds: float = 10.0):
    """檢查 SDK、顯示即時深度、量測 SDK 實際更新頻率。"""
    require_windows()
    sdk = Wooting(verbose=True)
    print(f"已載入: {sdk.path}")
    print(f"裝置數量: {sdk.device_count}")
    key_down = async_key_state()
    print(f"接下來 {seconds:.0f} 秒，請隨意按 V 和 B（可試著慢慢壓到你覺得的觸發點）。\n")
    t0 = time.perf_counter()
    last = (None, None)
    changes = 0
    samples = 0
    last_print = 0.0
    peak = [0.0, 0.0]
    while (el := time.perf_counter() - t0) < seconds:
        v, b = sdk.read(HID["V"]), sdk.read(HID["B"])
        samples += 1
        if (v, b) != last:
            changes += 1
            last = (v, b)
        peak = [max(peak[0], v), max(peak[1], b)]
        if el - last_print > 0.05:
            last_print = el
            dv, db = key_down(VK["V"]), key_down(VK["B"])
            print(f"\r V: {v:.3f} ({v * DEFAULT_MM_PER_UNIT:4.2f}mm) {'■' if dv else '□'}   "
                  f"B: {b:.3f} ({b * DEFAULT_MM_PER_UNIT:4.2f}mm) {'■' if db else '□'}   ",
                  end="", flush=True)
    sdk.close()
    print("\n")
    print(f"讀取次數 {samples / seconds:.0f} 次/秒，數值變化 {changes / seconds:.0f} 次/秒")
    print(f"最大值 V={peak[0]:.3f}  B={peak[1]:.3f}（壓到底應接近 1.0）")
    if peak[0] > 0 and peak[0] < 0.9 and peak[1] < 0.9:
        print("提醒：壓到底沒有接近 1.0，換算成 mm 的比例可能需要用 --mm-per-unit 調整。")
