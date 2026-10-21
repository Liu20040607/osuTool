"""Wooting Analog SDK 的 ctypes 包裝（只讀取類比深度，不改任何設定）。"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

# USB HID 鍵碼（SDK 預設就是 HID 模式）
HID = {"V": 0x19, "B": 0x05}
# Windows Virtual-Key 碼（給 GetAsyncKeyState 讀實際的數位按鍵狀態）
VK = {"V": 0x56, "B": 0x42}

RESULT_NAMES = {
    1: "Ok", -2000: "UnInitialized", -2001: "NoDevices", -2002: "DeviceDisconnected",
    -2003: "Failure", -2004: "InvalidArgument", -2005: "NoPlugins",
    -2006: "FunctionNotFound", -2007: "NoMapping", -2008: "NotAvailable",
    -2009: "IncompatibleVersion",
}

DLL_NAMES = ("wooting_analog_wrapper.dll", "wooting_analog_sdk.dll")


class SDKError(RuntimeError):
    pass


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


class Wooting:
    def __init__(self, verbose: bool = False):
        self.lib = None
        self.path = None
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
            self.lib, self.path = lib, p
            break
        if verbose or self.lib is None:
            for line in tried:
                print(line)
        if self.lib is None:
            raise SDKError(
                "找不到 Wooting Analog SDK 的 DLL。\n"
                "請到 https://github.com/WootingKb/wooting-analog-sdk/releases 下載 Windows 版，\n"
                "把 wooting_analog_wrapper.dll 放到這個資料夾，或設定環境變數 WOOTING_ANALOG_DLL。")

        lib = self.lib
        lib.wooting_analog_initialise.restype = ctypes.c_int
        lib.wooting_analog_uninitialise.restype = ctypes.c_int
        lib.wooting_analog_read_analog.argtypes = [ctypes.c_ushort]
        lib.wooting_analog_read_analog.restype = ctypes.c_float

        ret = lib.wooting_analog_initialise()
        # 成功時回傳裝置數量（>= 0），失敗是負數錯誤碼
        if ret < 0:
            raise SDKError(f"SDK 初始化失敗: {RESULT_NAMES.get(ret, ret)}")
        self.device_count = ret
        self._read = lib.wooting_analog_read_analog

    def read(self, hid_code: int) -> float:
        v = self._read(hid_code)
        return v if v >= 0 else 0.0  # 負數是錯誤碼

    def close(self):
        if self.lib is not None:
            self.lib.wooting_analog_uninitialise()
            self.lib = None


def require_windows():
    if sys.platform != "win32":
        raise SystemExit("這個指令只能在 Windows 上執行（需要 Wooting SDK）。")


def async_key_state():
    """回傳讀取實際按鍵狀態的函式（Windows GetAsyncKeyState）。"""
    gaks = ctypes.windll.user32.GetAsyncKeyState
    gaks.restype = ctypes.c_short
    return lambda vk: bool(gaks(vk) & 0x8000)
