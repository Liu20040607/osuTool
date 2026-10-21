"""命令列入口：python -m osutool <指令>"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .rt_model import Setting, SettingGrid


def parse_setting(s: str) -> Setting:
    try:
        a, p, r = (float(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("格式：觸發點,RT按下,RT放開，例如 0.8,0.2,0.2")
    return Setting(a, p, r, False)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="osutool", description="osu! stream 參數分析（Wooting）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("probe", help="檢查 SDK 與鍵盤，顯示即時深度")
    sp.add_argument("--seconds", type=float, default=10)

    def add_analyze_args(x):
        x.add_argument("--current", type=parse_setting, default=Setting(0.8, 0.2, 0.2, False),
                       help="目前的設定：觸發點,RT按下,RT放開（預設 0.8,0.2,0.2）")
        x.add_argument("--crt", choices=["auto", "off", "on"], default="auto",
                       help="目前是否開 Continuous RT（auto＝用實際按鍵比對自動判斷）")
        x.add_argument("--mm-per-unit", type=float, default=None,
                       help="SDK 數值 1.0 對應幾 mm（預設 4.0）")
        x.add_argument("--step", type=float, default=0.1, help="搜尋的參數間距 mm")
        x.add_argument("--top", type=int, default=10)
        x.add_argument("--save-report", type=Path, default=None)

    sr = sub.add_parser("record", help="播節拍器並錄製（錄完自動分析）")
    sr.add_argument("--bpm", type=float, required=True)
    sr.add_argument("--seconds", type=float, default=20)
    sr.add_argument("--rate", type=float, default=2000, help="讀取頻率 Hz")
    sr.add_argument("--no-ticks", action="store_true", help="不要 1/4 拍的小聲提示音")
    sr.add_argument("--out", type=Path, default=None)
    sr.add_argument("--no-analyze", action="store_true")
    add_analyze_args(sr)

    sa = sub.add_parser("analyze", help="分析錄製檔")
    sa.add_argument("file", type=Path)
    add_analyze_args(sa)

    sm = sub.add_parser("mock", help="產生模擬錄製檔（測試用）")
    sm.add_argument("--bpm", type=float, default=220)
    sm.add_argument("--seconds", type=float, default=20)
    sm.add_argument("--seed", type=int, default=1)
    sm.add_argument("--out", type=Path, required=True)

    args = ap.parse_args(argv)
    try:  # Windows 主控台 / 重新導向時避免中文與符號編碼錯誤
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    if args.cmd == "probe":
        from .recorder import probe
        probe(args.seconds)
        return

    if args.cmd == "mock":
        from .mock import make_mock
        make_mock(args.bpm, args.seconds, args.seed).save(args.out)
        print(f"已產生 {args.out}")
        return

    from .analysis import analyze
    from .recording import Recording

    if args.cmd == "record":
        from .recorder import record
        out = args.out or Path("recordings") / f"{datetime.now():%Y%m%d_%H%M%S}_{int(args.bpm)}bpm.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        rec = record(args.bpm, args.seconds, out, args.rate, ticks=not args.no_ticks)
        if args.no_analyze:
            return
    else:
        rec = Recording.load(args.file)

    print("分析中（模擬約兩千組設定，約 10～20 秒）…\n")
    report = analyze(rec, args.current, args.crt, args.mm_per_unit,
                     SettingGrid.default(args.step), args.top)
    print(report)
    if args.save_report:
        args.save_report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
