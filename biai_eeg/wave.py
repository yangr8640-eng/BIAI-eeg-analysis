"""Map a raw-code window onto a scrolling waveform in post-gain volts.

Callers pass raw counts. This module converts them with
``volts = count * 1.8 / 4096`` before placing the trace. The vertical range
stays fixed at the voltage of ±2500 counts, so the clip rails stay on screen
even when the trace is near zero. Both rails are the voltage of ±2047
counts (about ±0.90 V), which is the clipping threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parser import FS
from .scale import counts_to_amplified_volts

# View limits in raw counts. The drawn coordinates are the estimate of these.
COUNT_Y_LIMIT = 2500.0
COUNT_RAIL = 2047.0
Y_LIMIT = float(counts_to_amplified_volts(COUNT_Y_LIMIT))
RAIL_POS = float(counts_to_amplified_volts(COUNT_RAIL))
RAIL_NEG = float(counts_to_amplified_volts(-COUNT_RAIL))
MARGIN_LEFT = 58
MARGIN_RIGHT = 16
MARGIN_TOP = 12
MARGIN_BOTTOM = 28


@dataclass(frozen=True)
class WaveGeometry:
    plot_left: int
    plot_top: int
    plot_width: int
    plot_height: int
    rail_pos_y: float
    rail_neg_y: float
    zero_y: float
    xs: np.ndarray
    ys: np.ndarray
    ticks: tuple[tuple[float, str], ...]


def decimate_minmax(values: np.ndarray, max_points: int) -> np.ndarray:
    """Indices to draw, keeping the min and max of each bucket."""
    count = int(values.size)
    if count <= max_points or max_points < 4:
        return np.arange(count, dtype=int)
    bucket = int(np.ceil(count / (max_points // 2)))
    if bucket < 2:
        return np.arange(count, dtype=int)
    kept: list[int] = []
    for start in range(0, count, bucket):
        end = min(count, start + bucket)
        segment = values[start:end]
        i_min = start + int(np.argmin(segment))
        i_max = start + int(np.argmax(segment))
        if i_min > i_max:
            i_min, i_max = i_max, i_min
        kept.append(i_min)
        if i_max != i_min:
            kept.append(i_max)
    return np.asarray(kept, dtype=int)


def rail_tick_label(counts: float) -> str:
    """Two-decimal post-gain volts for one axis tick.

    ±2047 counts are about ±0.90 V. The label is that product.
    """
    volts = float(counts_to_amplified_volts(counts))
    text = f"{abs(volts):.2f}"
    if volts > 0:
        return f"+{text}"
    if volts < 0:
        return f"-{text}"
    return "0.00"


def build_wave(
    samples: np.ndarray,
    capacity: int,
    width: int,
    height: int,
    fs: int = FS,
) -> WaveGeometry:
    """Place raw-count samples in a window of ``capacity`` points, newest at the right.

    The returned coordinates are post-amplification volts (count * 1.8 / 4096).
    """
    plot_left = MARGIN_LEFT
    plot_top = MARGIN_TOP
    plot_width = max(1, int(width) - MARGIN_LEFT - MARGIN_RIGHT)
    plot_height = max(1, int(height) - MARGIN_TOP - MARGIN_BOTTOM)
    rail_pos_y = _y(RAIL_POS, plot_top, plot_height)
    rail_neg_y = _y(RAIL_NEG, plot_top, plot_height)
    zero_y = _y(0.0, plot_top, plot_height)
    ticks = _time_ticks(capacity, fs, plot_left, plot_width)
    values = counts_to_amplified_volts(np.asarray(samples, dtype=np.float64))
    if values.size == 0:
        empty = np.array([], dtype=np.float64)
        return WaveGeometry(
            plot_left, plot_top, plot_width, plot_height,
            rail_pos_y, rail_neg_y, zero_y, empty, empty, ticks,
        )
    indices = decimate_minmax(values, max(4, plot_width * 2))
    xs = np.array(
        [_x(int(index), int(values.size), capacity, fs, plot_left, plot_width) for index in indices],
        dtype=np.float64,
    )
    ys = np.array([_y(float(values[int(index)]), plot_top, plot_height) for index in indices], dtype=np.float64)
    return WaveGeometry(
        plot_left, plot_top, plot_width, plot_height,
        rail_pos_y, rail_neg_y, zero_y, xs, ys, ticks,
    )


def _y(value: float, top: float, height: float) -> float:
    clipped = min(Y_LIMIT, max(-Y_LIMIT, value))
    return top + (Y_LIMIT - clipped) / (2.0 * Y_LIMIT) * height


def _x(index: int, count: int, capacity: int, fs: int, left: float, width: float) -> float:
    window_s = capacity / float(fs) if fs else 1.0
    age = (count - 1 - index) / float(fs if fs else 1)
    if window_s <= 0:
        return left + width
    frac = 1.0 - age / window_s
    if frac < 0.0:
        frac = 0.0
    elif frac > 1.0:
        frac = 1.0
    return left + frac * width


def _time_ticks(capacity: int, fs: int, left: float, width: float) -> tuple[tuple[float, str], ...]:
    window_s = capacity / float(fs) if fs else 1.0
    if window_s <= 0:
        return ()
    seconds = int(round(window_s))
    ticks: list[tuple[float, str]] = []
    for sec in range(0, seconds + 1):
        frac = 1.0 - (sec / window_s)
        label = "0" if sec == 0 else f"-{sec}"
        ticks.append((left + frac * width, label))
    return tuple(ticks)
