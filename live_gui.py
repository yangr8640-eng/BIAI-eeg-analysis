#!/usr/bin/env python3
"""Open the live temporary-firmware EEG window."""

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
    parser = argparse.ArgumentParser(
        prog="live_gui.py",
        description="实时查看串口脑电波形和信号质量，录制并保存 CSV 和波形图。",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="播放合成的演示数据，不打开串口。用来看窗口，不是眼镜的数据。",
    )
    args = parser.parse_args(argv)
    try:
        from biai_eeg.gui import run_gui
        import tkinter
    except ImportError as exc:
        print("缺少依赖。请在本文件夹执行：pip install -r requirements.txt", file=sys.stderr)
        name = str(exc).lower()
        if "tkinter" in name or "_tkinter" in name:
            print("还需要 Python 自带的 tkinter。Windows 官方安装包里已经包含。", file=sys.stderr)
            print("Linux 可安装 python3-tk。", file=sys.stderr)
        print(exc, file=sys.stderr)
        return 1
    try:
        return run_gui(demo=args.demo)
    except tkinter.TclError as exc:
        print("无法打开窗口。请确认本机可以显示图形界面。", file=sys.stderr)
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
