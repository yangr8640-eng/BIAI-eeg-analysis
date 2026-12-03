"""CSV export of decoded waveform samples.

Each row keeps the raw count and the post-amplification voltage in volts. The clock
is the serial-assistant timestamp on the log line that starts the frame.
Samples inside the packet are spaced at 1/512 s from that stamp. Nothing
here uses the clock of the program that reads the file.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .parser import FS, Analysis
from .scale import counts_to_amplified_volts

_HEADER = ("日志时间", "相对秒", "包序号", "点序号", "原始码值", "放大后电压（伏特）")


def export_samples_csv(analysis: Analysis, path: Path | str) -> Path:
    """Write one row per decoded sample. Creates parent folders if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    origin = 0.0 if analysis.t0 is None else float(analysis.t0)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_HEADER)
        for packet_index, packet in enumerate(analysis.raw_packets):
            count = int(packet.samples.size)
            offsets = np.arange(count, dtype=np.float64) / float(FS)
            stamps = float(packet.ts) + offsets
            volts = counts_to_amplified_volts(packet.samples)
            for index in range(count):
                writer.writerow(
                    [
                        format_log_time(float(stamps[index])),
                        f"{float(stamps[index] - origin):.9f}",
                        packet_index,
                        index,
                        int(round(float(packet.samples[index]))),
                        f"{float(volts[index]):.6f}",
                    ]
                )
    return path


def format_log_time(ts: float) -> str:
    """Format a log-clock second-of-day, rounded to the nearest microsecond.

    Values unwrapped past midnight gain a ``+Nd`` prefix. The input is the
    timestamp parsed from the log, not a processing stopwatch.
    """
    if not np.isfinite(ts) or ts <= 0:
        total_us = 0
    else:
        total_us = int(round(float(ts) * 1_000_000.0))
    day, rem = divmod(total_us, 86_400_000_000)
    hour, rem = divmod(rem, 3_600_000_000)
    minute, rem = divmod(rem, 60_000_000)
    second, micro = divmod(rem, 1_000_000)
    text = f"{hour:02d}:{minute:02d}:{second:02d}.{micro:06d}"
    if day:
        return f"+{day}d {text}"
    return text
