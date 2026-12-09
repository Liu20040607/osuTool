"""錄製流程的時間表：預備拍 → 連打（stream）→ 預備拍 → 滑條按住測試。

osu! standard 除了連打，還有滑條（slider）要一直按住。RT 放開設太小，
按住時手指稍微放鬆就會被判定放開，滑條就斷了；只測連打看不出這件事。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# 滑條長度（拍）的循環，每個滑條後休息 1 拍，兩顆鍵輪流
HOLD_PATTERN = (1, 1, 2, 1, 1, 2)
HOLD_REST_BEATS = 1
HOLD_LEAD_BEATS = 4


@dataclass
class Plan:
    bpm: float
    lead_beats: int
    beat0: float  # 連打第一拍
    stream_end: float  # 連打結束
    hold_lead: list[float] = field(default_factory=list)  # 滑條前的預備拍時間
    holds: list[tuple[float, float, int]] = field(default_factory=list)  # (開始, 結束, 鍵)
    total: float = 0.0

    @property
    def beat(self) -> float:
        return 60.0 / self.bpm

    def meta(self) -> dict:
        return dict(stream=[self.beat0, self.stream_end],
                    holds=[[round(s, 6), round(e, 6), int(k)] for s, e, k in self.holds])


def plan_session(bpm: float, lead_beats: int = 8, seconds: float = 20.0,
                 holds: int = 12) -> Plan:
    beat = 60.0 / bpm
    beat0 = lead_beats * beat
    stream_end = beat0 + seconds
    plan = Plan(bpm, lead_beats, beat0, stream_end)
    end = stream_end
    if holds > 0:
        # 連打結束後空 1 拍，再 4 個預備拍
        lead0 = beat0 + (math.ceil(seconds / beat) + 1) * beat
        plan.hold_lead = [lead0 + i * beat for i in range(HOLD_LEAD_BEATS)]
        at = lead0 + HOLD_LEAD_BEATS * beat
        for i in range(holds):
            n = HOLD_PATTERN[i % len(HOLD_PATTERN)]
            plan.holds.append((at, at + n * beat, i % 2))
            at += (n + HOLD_REST_BEATS) * beat
        end = plan.holds[-1][1]
    plan.total = end + 0.6
    return plan


def stream_window(meta: dict) -> tuple[float, float] | None:
    s = meta.get("stream")
    return (float(s[0]), float(s[1])) if s else None


def hold_schedule(meta: dict) -> list[tuple[float, float, int]]:
    return [(float(s), float(e), int(k)) for s, e, k in meta.get("holds") or []]
