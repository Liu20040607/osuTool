"""Wooting Analog SDK 的 ctypes 包裝（只讀取類比深度，不改任何設定）。

剛初始化完的前幾秒，SDK 常常還沒接上鍵盤：讀取會回傳負數錯誤碼（NoDevices 等），
或回傳 0。這裡的 `warmup()` 會等到 SDK 真的開始回傳資料，`wait_for_presses()`
則請使用者實際按一下每顆鍵，確認類比深度有在變化，才開始錄製。
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

from .keys import Key

RESULT_NAMES = {
    1: "Ok", -2000: "UnInitialized", -2001: "NoDevices", -2002: "DeviceDisconnected",
    -2003: "Failure", -2004: "InvalidArgument", -2005: "NoPlugins",
    -2006: "FunctionNotFound", -2007: "NoMapping", -2008: "NotAvailable",
    -2009: "IncompatibleVersion",
}
# 重試也不會好的錯誤（SDK 安裝有問題）
FATAL_INIT = {-2005, -2006, -2009}

DLL_NAMES = ("wooting_analog_wrapper.dll", "wooting_analog_sdk.dll")

SDK_HINTS = (
    "  ・確認鍵盤用 USB 線接好（換一個 USB 孔或拔插一次）\n"
    "  ・開啟 Wootility 確認鍵盤有被偵測到，韌體是最新版\n"
    "  ・如果有其他讀類比的程式（例如類比搖桿模擬、其他工具）正在執行，先關掉再試\n"
    "  ・重新安裝 Wooting Analog SDK（https://github.com/WootingKb/wooting-analog-sdk/releases）")


class SDKError(RuntimeError):
    pass


def result_name(code) -> str:
    try:
        code = int(code)
    except (TypeError, ValueError):
        return str(code)
    return RESULT_NAMES.get(code, str(code))


def candidate_paths() -> list[Path]:
    paths: list[Path] = []
    env = os.environ.get("WOOTING_ANALOG_DLL")
    if env:
        paths.append(Path(env))
    here = Path(__file__).resolve().parent
    dirs = [here, here.parent, Path.cwd()]
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    dirs += [Path(pf) / "WootingAnalogSDK", Path(pf) / "wooting-analog-sdk"]
    for d in dirs:
        for name in DLL_NAMES:
            paths.append(d / name)
    return paths


def _load_dll(verbose: bool):
    tried = []
    for p in candidate_paths():
        if not p.exists():
            tried.append(f"  {p}  (不存在)")
            continue
        try:
            lib = ctypes.CDLL(str(p))
            lib.wooting_analog_initialise  # 確認有這個函式
        except (OSError, AttributeError) as e:
            tried.append(f"  {p}  (載入失敗: {e})")
            continue
        if verbose:
            for line in tried:
                print(line)
        return lib, p
    for line in tried:
        print(line)
    raise SDKError(
        "找不到 Wooting Analog SDK 的 DLL。\n"
        "請到 https://github.com/WootingKb/wooting-analog-sdk/releases 下載 Windows 版，\n"
        "把 wooting_analog_wrapper.dll 放到這個資料夾，或設定環境變數 WOOTING_ANALOG_DLL。")


def _sig(fn, restype, argtypes=None):
    try:
        fn.restype = restype
        if argtypes is not None:
            fn.argtypes = argtypes
    except AttributeError:  # 測試用的假 lib
        pass


class Wooting:
    def __init__(self, verbose: bool = False, lib=None):
        if lib is None:
            lib, self.path = _load_dll(verbose)
        else:
            self.path = "<injected>"
        self.lib = lib
        _sig(lib.wooting_analog_initialise, ctypes.c_int)
        _sig(lib.wooting_analog_uninitialise, ctypes.c_int)
        _sig(lib.wooting_analog_read_analog, ctypes.c_float, [ctypes.c_ushort])
        self._read = lib.wooting_analog_read_analog
        self.errors = 0  # 讀取時收到錯誤碼的次數
        self.last_error: int | None = None
        self.init_count = 0
        self.device_count = 0
        self._initialise()

    def _initialise(self):
        ret = int(self.lib.wooting_analog_initialise())
        self.init_count += 1
        # 成功時回傳裝置數量（>= 0），失敗是負數錯誤碼
        if ret in FATAL_INIT:
            raise SDKError(f"SDK 初始化失敗: {result_name(ret)}（SDK 或 Wooting 外掛沒有裝好）\n"
                           + SDK_HINTS)
        self.device_count = ret if ret >= 0 else 0
        if ret < 0:
            self.last_error = ret
        return ret

    def reinitialise(self):
        try:
            self.lib.wooting_analog_uninitialise()
        except Exception:  # noqa: BLE001  重新初始化前的清理失敗不影響
            pass
        return self._initialise()

    def read(self, hid_code: int) -> float:
        """讀取深度 0~1。SDK 回傳錯誤碼時記錄下來並回傳 0。"""
        v = self._read(hid_code)
        if v >= 0:
            return v
        self.errors += 1
        self.last_error = int(v)
        return 0.0

    def read_raw(self, hid_code: int) -> float:
        """原始回傳值（負數是錯誤碼）。"""
        return self._read(hid_code)

    def warmup(self, hids: Sequence[int], timeout: float = 20.0, reinit_every: float = 4.0,
               stable: float = 0.3, status: Callable[[float, str], None] | None = None,
               clock: Callable[[], float] = time.perf_counter,
               sleep: Callable[[float], None] = time.sleep) -> float:
        """等 SDK 連上鍵盤：每顆鍵連續 `stable` 秒都沒有錯誤碼才算就緒。

        一直收到錯誤碼時重新初始化 SDK：第一次在 `reinit_every` 秒後，之後間隔加倍
        （4、8、16 秒…），避免 SDK 本來就需要比較久才接上時被一直重啟。
        超過 `timeout` 秒仍然讀不到才放棄；已經讀到資料、正在確認穩定時不會中途放棄。
        回傳等了幾秒。
        """
        t0 = clock()
        last_init = t0
        gap = reinit_every
        ok_since = None
        last_status = -1.0
        err = self.last_error
        while True:
            now = clock()
            el = now - t0
            vals = [self._read(h) for h in hids]
            bad = [v for v in vals if v < 0]
            if bad:
                ok_since = None
                err = int(bad[0])
                if now - last_init >= gap:
                    self.reinitialise()
                    last_init = clock()
                    gap *= 2
            elif ok_since is None:
                ok_since = now
            elif now - ok_since >= stable:
                return el
            if status and el - last_status >= 0.1:
                last_status = el
                status(el, "等待鍵盤資料" if err is None else result_name(err))
            if el >= timeout and ok_since is None:
                raise SDKError(
                    f"等了 {timeout:.0f} 秒，SDK 仍然讀不到鍵盤（{result_name(err)}，"
                    f"重新初始化 {self.init_count - 1} 次）。\n" + SDK_HINTS)
            sleep(0.01)

    def close(self):
        if self.lib is not None:
            self.lib.wooting_analog_uninitialise()
            self.lib = None


def wait_for_presses(read: Callable[[int], float], keys: Sequence[Key],
                     key_down: Callable[[int], bool] | None = None,
                     mm_per_unit: float = 4.0, press_mm: float = 1.0, release_mm: float = 0.3,
                     hint_after: float = 8.0, timeout: float | None = None,
                     clock: Callable[[], float] = time.perf_counter,
                     sleep: Callable[[float], None] = time.sleep,
                     out: Callable[[str], None] | None = None) -> bool:
    """請使用者依序按一下每顆鍵（壓過 press_mm 再放開），確認 SDK 真的有讀到深度。

    如果實際按鍵狀態顯示有按下、但類比深度一直是 0，會印出診斷訊息。
    全部確認完回傳 True；超過 timeout（秒，None＝不限）回傳 False。
    """
    if out is None:
        def out(s):
            print(s, end="", flush=True)
    t0 = clock()
    for k in keys:
        out(f"\r  請按一下 {k.name}（壓到底再放開）…" + " " * 30)
        pressed = False
        dead_digital = 0.0  # 實際有按下但類比是 0 的累積時間
        hinted_dead = hinted_idle = False
        start = last = clock()
        last_draw = -1.0
        while True:
            now = clock()
            dt, last = now - last, now
            mm = read(k.hid) * mm_per_unit
            down = bool(key_down(k.vk)) if key_down else False
            if down and mm < 0.05:
                dead_digital += dt
            if mm >= press_mm:
                pressed = True
            if pressed and mm <= release_mm:
                out(f"\r  {k.name} ✓（最深讀到 {press_mm:.1f}mm 以上）" + " " * 30 + "\n")
                break
            if now - last_draw >= 0.05:
                last_draw = now
                bar = "█" * int(min(mm, 4.0) / 4.0 * 20)
                out(f"\r  請按一下 {k.name}（壓到底再放開）  {mm:4.2f}mm |{bar:<20}|")
            if not hinted_dead and (dead_digital > 0.3
                                    or (dead_digital > 0 and now - start > hint_after)):
                hinted_dead = True
                out(f"\n  ⚠ 鍵盤有送出 {k.name} 的按鍵，但 SDK 讀到的深度一直是 0。可能是：\n"
                    "    1. SDK 還沒拿到這把鍵盤的類比資料：多按幾次；一直這樣的話按 Ctrl+C，\n"
                    "       重新插拔鍵盤或重開 Wootility 再試\n"
                    "    2. 你壓的實體鍵和 SDK 讀的位置不同（Wootility 改過按鍵配置）：\n"
                    "       用 probe 看「壓著」那欄，再用 --keys 指定\n")
            elif not hinted_idle and not hinted_dead and now - start > hint_after:
                hinted_idle = True
                out(f"\n  （還沒偵測到 {k.name} 被壓下。確認按的是 {k.name}，"
                    "或用 --keys 指定你的按鍵；Ctrl+C 可結束）\n")
            if timeout is not None and now - t0 > timeout:
                out("\n")
                return False
            sleep(0.002)
    return True


def require_windows():
    if sys.platform != "win32":
        raise SystemExit("這個指令只能在 Windows 上執行（需要 Wooting SDK）。")


def physical_vk(k: Key) -> int:
    """把實體位置換成目前輸入法配置下的 Virtual-Key（Windows）。換不出來就用美式配置的值。"""
    if not k.sc or sys.platform != "win32":
        return k.vk
    try:
        vk = ctypes.windll.user32.MapVirtualKeyW(k.sc, 3)  # MAPVK_VSC_TO_VK_EX
    except (AttributeError, OSError):
        return k.vk
    return int(vk) or k.vk


def async_key_state():
    """回傳讀取實際按鍵狀態的函式（Windows GetAsyncKeyState）。"""
    gaks = ctypes.windll.user32.GetAsyncKeyState
    gaks.restype = ctypes.c_short
    return lambda vk: bool(gaks(vk) & 0x8000)
