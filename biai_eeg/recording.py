"""Save every decoded waveform sample to CSV and render a matching PNG."""

from __future__ import annotations

import csv
from contextlib import suppress
from datetime import datetime
from itertools import groupby
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .parser import FS
from .plot import find_cjk_font
from .scale import counts_to_estimated_uv
from .stream import RawFrame
from .wave import RAIL_NEG, RAIL_POS, Y_LIMIT

_HEADER = (
    "样本序号", "相对秒", "设备时间戳(ms)", "帧序号", "点序号", "原始码值", "估算微伏", "最近质量", "来源",
)
_RAW_COUNT_COLUMN = _HEADER.index("原始码值")


class Recording:
    """One recording. The session owns writes until it detaches this object."""

    def __init__(self, parent: Path | str, *, demo: bool) -> None:
        self.demo = demo
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "eeg_demo" if demo else "eeg"
        self.directory = Path(mkdtemp(prefix=f"{prefix}_{stamp}_", dir=Path(parent)))
        self.csv_path = self.directory / "samples.csv"
        self.waveform_path = self.directory / "waveform.png"
        self.n_samples = 0
        self.error: str | None = None
        try:
            self._handle = self.csv_path.open("x", encoding="utf-8-sig", newline="")
            self._writer = csv.writer(self._handle)
            self._writer.writerow(_HEADER)
            self._handle.flush()
        except OSError:
            if hasattr(self, "_handle"):
                with suppress(OSError):
                    self._handle.close()
            with suppress(OSError):
                self.csv_path.unlink(missing_ok=True)
                self.directory.rmdir()
            raise

    def append(self, frame: RawFrame, quality: int | None) -> None:
        if self.error is not None:
            return
        microvolts = counts_to_estimated_uv(frame.samples)
        source = "演示" if self.demo else "串口"
        try:
            self._writer.writerows(
                (
                    self.n_samples + index,
                    f"{(self.n_samples + index) / FS:.9f}",
                    frame.tick_ms,
                    frame.seq,
                    index,
                    int(count),
                    f"{uv:.6f}",
                    quality,
                    source,
                )
                for index, (count, uv) in enumerate(zip(frame.samples, microvolts))
            )
            self._handle.flush()
        except OSError as exc:
            # Stop saving, but let the serial reader and live view continue.
            self.error = str(exc)
        else:
            self.n_samples += int(frame.samples.size)

    def finish(self) -> bool:
        """Close the CSV and render the PNG. Return False for an empty recording."""
        self._handle.close()
        if self.error is not None:
            raise OSError(self.error)
        if not self.n_samples:
            self.csv_path.unlink()
            with suppress(OSError):
                self.directory.rmdir()
            return False
        self._save_waveform()
        return True

    def _save_waveform(self) -> None:
        seconds, counts = _waveform_points(self.csv_path, self.n_samples)
        microvolts = counts_to_estimated_uv(counts)
        figure = Figure(figsize=(11, 4.6), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.plot(seconds, microvolts, color="#087e8b", linewidth=0.9)
        for rail in (RAIL_NEG, RAIL_POS):
            axis.axhline(rail, color="#c62828", linestyle="--", linewidth=0.8)
        axis.grid(color="#e6ebf1")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        limit = max(Y_LIMIT, float(np.max(np.abs(microvolts))) * 1.05)
        axis.set_ylim(-limit, limit)
        axis.set_xlim(0, (self.n_samples - 1) / FS)

        font = find_cjk_font()
        if font is not None:
            source = "演示波形" if self.demo else "串口脑电波形"
            title = f"{source}  ·  {FS} Hz  ·  {self.n_samples:,} 点"
            xlabel, ylabel = "相对时间（秒，按采样点）", "估算微伏（未标定）"
        else:
            source = "Demo waveform" if self.demo else "Serial EEG waveform"
            title = f"{source}  ·  {FS} Hz  ·  {self.n_samples:,} samples"
            xlabel, ylabel = "Recorded sample time (s)", "Estimated µV (not calibrated)"
        axis.set_title(title, fontproperties=font, loc="left", pad=12)
        axis.set_xlabel(xlabel, fontproperties=font)
        axis.set_ylabel(ylabel, fontproperties=font)

        temporary = self.waveform_path.with_suffix(".png.tmp")
        try:
            figure.savefig(temporary, format="png", dpi=140, facecolor="white")
            temporary.replace(self.waveform_path)
        finally:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _waveform_points(csv_path: Path, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep first/last samples and each time bucket's extrema in order."""
    target_buckets = 1400
    bucket_size = max(1, (n_samples + target_buckets - 1) // target_buckets)
    kept: dict[int, int] = {}
    last = None
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        next(rows, None)
        points = enumerate(int(row[_RAW_COUNT_COLUMN]) for row in rows)
        for _, group in groupby(points, key=lambda point: point[0] // bucket_size):
            low = high = last = next(group)
            if last[0] == 0:
                kept[0] = last[1]
            for last in group:
                if last[1] < low[1]:
                    low = last
                if last[1] > high[1]:
                    high = last
            kept.update((low, high))
    if last is None or last[0] + 1 != n_samples:
        raise ValueError("CSV 的样本数与录制计数不一致，无法生成波形图。")
    kept[last[0]] = last[1]
    indices = sorted(kept)
    seconds = np.asarray(indices, dtype=np.float64) / FS
    return seconds, np.asarray([kept[index] for index in indices])
