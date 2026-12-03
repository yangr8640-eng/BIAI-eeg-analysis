#!/usr/bin/env python3
"""Analyze one temporary-firmware serial-assistant EEG log."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    try:
        from biai_eeg import analyze_log, export_samples_csv, format_summary, save_plot
    except ImportError as exc:
        print(
            "缺少依赖。请在本文件夹执行：pip install -r requirements.txt",
            file=sys.stderr,
        )
        print(exc, file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser(
        prog="analyze.py",
        description="分析临时固件的串口助手脑电日志，打印质量摘要并保存一张图。",
    )
    parser.add_argument("log", help=r"串口助手日志路径，例如 D:\eeg\log.txt")
    parser.add_argument(
        "-o",
        "--output",
        help="图片路径。省略时写到日志旁边，文件名为 <原名>_eeg.png",
    )
    parser.add_argument(
        "--csv",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "导出每个采样点。省略路径时写到日志旁边，文件名为 <原名>_samples.csv。"
            "含原始码值和放大后电压（伏特），时间来自日志。"
        ),
    )
    args = parser.parse_args(argv)
    path = Path(args.log)
    if not path.is_file():
        print(f"找不到日志文件：{path}", file=sys.stderr)
        return 1
    try:
        analysis = analyze_log(path)
    except OSError as exc:
        print(f"无法读取日志：{exc}", file=sys.stderr)
        return 1
    if analysis.n_serial_lines == 0:
        print(
            "文件里没有串口助手数据行（形如 [时:分:秒.毫秒]收←◆ 加十六进制）。",
            file=sys.stderr,
        )
        return 1
    if not analysis.qualities and not analysis.raw_packets:
        print("没有 CRC 通过的质量包或波形包，没有生成图。", file=sys.stderr)
        if analysis.n_crc_fail:
            print(f"完整但 CRC 未通过的帧：{analysis.n_crc_fail}。", file=sys.stderr)
        if analysis.n_bad_hex:
            print(f"无法解析的十六进制行：{analysis.n_bad_hex}。", file=sys.stderr)
        return 1

    csv_note: str | None = None
    if args.csv is not None:
        csv_out = Path(args.csv) if args.csv else path.with_name(path.stem + "_samples.csv")
        try:
            export_samples_csv(analysis, csv_out)
        except OSError as exc:
            print(f"CSV 保存失败：{exc}", file=sys.stderr)
            return 1
        csv_note = str(csv_out)

    out = Path(args.output) if args.output else path.with_name(path.stem + "_eeg.png")
    try:
        save_plot(analysis, out)
    except OSError as exc:
        print(format_summary(analysis, csv_path=csv_note))
        print(f"图保存失败：{exc}", file=sys.stderr)
        return 1
    print(format_summary(analysis, plot_path=str(out), csv_path=csv_note))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
