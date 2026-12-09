"""按鍵名稱 → USB HID 鍵碼（給 Wooting SDK）與 Windows Virtual-Key 碼（給 GetAsyncKeyState）。

字母、數字、空白、Shift/Ctrl/Alt 與 Tab/CapsLock 和鍵盤配置無關。
標點符號的 Virtual-Key 碼以美式（US）配置為準，其他配置可能對不上實際按鍵狀態。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Key:
    name: str
    hid: int
    vk: int


_TABLE: dict[str, tuple[int, int]] = {}

for _i, _c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    _TABLE[_c] = (0x04 + _i, ord(_c))
for _i, _c in enumerate("123456789"):
    _TABLE[_c] = (0x1E + _i, ord(_c))
_TABLE["0"] = (0x27, ord("0"))

_TABLE.update({
    "SPACE": (0x2C, 0x20),
    "TAB": (0x2B, 0x09),
    "CAPSLOCK": (0x39, 0x14),
    "LCTRL": (0xE0, 0xA2),
    "LSHIFT": (0xE1, 0xA0),
    "LALT": (0xE2, 0xA4),
    "RCTRL": (0xE4, 0xA3),
    "RSHIFT": (0xE5, 0xA1),
    "RALT": (0xE6, 0xA5),
    # 標點（US 配置）
    "MINUS": (0x2D, 0xBD),
    "EQUAL": (0x2E, 0xBB),
    "LBRACKET": (0x2F, 0xDB),
    "RBRACKET": (0x30, 0xDD),
    "BACKSLASH": (0x31, 0xDC),
    "SEMICOLON": (0x33, 0xBA),
    "QUOTE": (0x34, 0xDE),
    "GRAVE": (0x35, 0xC0),
    "COMMA": (0x36, 0xBC),
    "PERIOD": (0x37, 0xBE),
    "SLASH": (0x38, 0xBF),
})

# 別名：單一符號或常見寫法
_ALIASES = {
    "-": "MINUS", "=": "EQUAL", "[": "LBRACKET", "]": "RBRACKET", "\\": "BACKSLASH",
    ";": "SEMICOLON", "'": "QUOTE", "`": "GRAVE", ".": "PERIOD", "/": "SLASH",
    "SHIFT": "LSHIFT", "CTRL": "LCTRL", "ALT": "LALT", "SPACEBAR": "SPACE", "CAPS": "CAPSLOCK",
}

DEFAULT_KEYS = ("V", "B")

# probe 掃描「目前壓著哪些鍵」時用的清單（字母、數字、常用標點）
SCAN_NAMES = tuple(n for n in _TABLE if len(n) == 1) + (
    "SPACE", "COMMA", "PERIOD", "SLASH", "SEMICOLON", "QUOTE", "LBRACKET", "RBRACKET",
    "LSHIFT", "LCTRL")


def key(name: str) -> Key:
    n = name.strip().upper()
    n = _ALIASES.get(n, n)
    if n not in _TABLE:
        raise ValueError(f"不認得的按鍵「{name.strip()}」。可用：A~Z、0~9、"
                         + "、".join(k for k in _TABLE if len(k) > 1))
    hid, vk = _TABLE[n]
    return Key(n, hid, vk)


def parse_keys(s: str | list[str] | tuple[str, ...]) -> tuple[Key, Key]:
    """解析兩顆鍵，例如 "Z,X"、"z x" 或 ["Z", "X"]。逗號鍵請寫 COMMA。"""
    if isinstance(s, str):
        parts = [p for p in s.replace(",", " ").split() if p]
    else:
        parts = [str(p) for p in s]
    if len(parts) != 2:
        raise ValueError(f"需要剛好兩顆鍵（例如 Z,X），收到 {len(parts)} 顆：{s!r}")
    a, b = key(parts[0]), key(parts[1])
    if a.name == b.name:
        raise ValueError(f"兩顆鍵不能相同：{a.name}")
    return a, b


def names(keys) -> list[str]:
    return [k.name for k in keys]
