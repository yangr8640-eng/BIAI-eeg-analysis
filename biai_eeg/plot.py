"""One PNG: quality bars, estimated-µV waveform, spectrum markers.

The waveform axis is an uncalibrated estimate. Clip rails are the raw-count
threshold (|count| >= 2047) drawn at that estimate. The spectrum is still
computed from raw counts.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch

from .parser import CLIP_ABS, FS, Analysis, concat_samples
from .scale import counts_to_estimated_uv
from .spectrum import BAND_HI, MARKER_HZ, compute_spectrum
from .summary import quality_spans

# Windows CJK families only. If none of these are installed, labels stay English.
# Do not point this at a Linux font directory.
_WINDOWS_CJK = (
    "Microsoft YaHei",
    "Microsoft YaHei UI",
    "SimHei",
    "SimSun",
    "NSimSun",
    "DengXian",
    "KaiTi",
    "FangSong",
    "Microsoft JhengHei",
)
_WINDOWS_FONT_FILES = ("msyh.ttc", "msyh.ttf", "simhei.ttf", "simsun.ttc")

_Q0 = "#2e7d32"
_Q200 = "#ef6c00"
_QOTHER = "#1565c0"
_WAVE = "#1565c0"
_FLAT = "#78909c"
_RAIL = "#c62828"
_MARKER = "#ef6c00"
_INK = "#263238"

_LABELS_ZH = {
    "quality": "信号质量",
    "waveform": "估算微伏（未标定）",
    "wave_note": "估算，未标定：码值 * (1.8/4096) / 2000 * 1e6",
    "spectrum": "频谱",
    "time": "时间（秒）",
    "freq": "频率（Hz）",
    "psd": "功率谱（dB，按码值）",
    "rail": "削顶（|码值|≥2047）",
    "q0": "0 无噪声",
    "q200": "200 未贴合或通路断开",
    "qother": "其他质量值",
    "flat": "近乎平坦",
    "subtitle": "日志 {dur:.1f} 秒，削顶 {clip} 点，平坦包 {flat}",
    "subtitle_peak": "日志 {dur:.1f} 秒，削顶 {clip} 点，平坦包 {flat}，峰值约 {peak} 微伏（估算）",
    "no_quality": "没有 CRC 通过的质量包",
    "no_wave": "没有 CRC 通过的波形",
    "no_spectrum": "样本不足，未画频谱",
    "no_energy": "1–120 Hz 内几乎没有能量",
}
_LABELS_EN = {
    "quality": "Signal quality",
    "waveform": "Estimated uV (not calibrated)",
    "wave_note": "Estimate, not calibrated: count * (1.8/4096) / 2000 * 1e6",
    "spectrum": "Spectrum",
    "time": "Time (s)",
    "freq": "Frequency (Hz)",
    "psd": "PSD (dB, raw counts)",
    "rail": "clip (|count| >= 2047)",
    "q0": "0 = no noise reported",
    "q200": "200 = off-skin or open path",
    "qother": "other quality",
    "flat": "nearly flat",
    "subtitle": "{dur:.1f} s, clipped samples {clip}, flat packets {flat}",
    "subtitle_peak": "{dur:.1f} s, clipped samples {clip}, flat packets {flat}, peak about {peak} uV (estimate)",
    "no_quality": "No CRC-ok quality",
    "no_wave": "No CRC-ok waveform",
    "no_spectrum": "Not enough samples for a spectrum",
    "no_energy": "Almost no energy in 1–120 Hz",
}

plt.rcParams["axes.unicode_minus"] = False


def find_cjk_font() -> FontProperties | None:
    """Return Microsoft YaHei / SimHei (or another Windows CJK face), or None."""
    available: dict[str, str] = {}
    for entry in font_manager.fontManager.ttflist:
        available.setdefault(entry.name.casefold(), entry.name)
    for family in _WINDOWS_CJK:
        found = available.get(family.casefold())
        if found:
            return FontProperties(family=found)
    if os.name != "nt":
        return None
    windir = os.environ.get("WINDIR", r"C:\Windows")
    for filename in _WINDOWS_FONT_FILES:
        path = Path(windir) / "Fonts" / filename
        if not path.is_file():
            continue
        try:
            font_manager.fontManager.addfont(str(path))
            return FontProperties(fname=str(path))
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def save_plot(analysis: Analysis, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = build_figure(analysis)
    figure.savefig(path, dpi=120, facecolor="white")
    plt.close(figure)
    return path


def build_figure(analysis: Analysis):
    font = find_cjk_font()
    labels = _LABELS_ZH if font is not None else _LABELS_EN
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(11, 8.2),
        gridspec_kw={"height_ratios": [1.15, 2.3, 2.15]},
        constrained_layout=True,
    )
    ax_quality, ax_wave, ax_spec = axes
    ax_wave.sharex(ax_quality)
    _draw_quality(ax_quality, analysis, labels, font)
    _draw_waveform(ax_wave, analysis, labels, font)
    _set_time_limits(ax_quality, analysis)
    _draw_spectrum(ax_spec, analysis, labels, font)
    _set_text(figure.suptitle, _figure_title(analysis, font), font, 13)
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(colors=_INK, labelsize=9)
        axis.set_axisbelow(True)
    return figure


def _draw_quality(axis, analysis: Analysis, labels: dict[str, str], font) -> None:
    n_clip = int(sum(pkt.n_clip for pkt in analysis.raw_packets))
    n_flat = int(sum(1 for pkt in analysis.raw_packets if pkt.flat))
    fields = {"dur": analysis.log_duration_s, "clip": n_clip, "flat": n_flat}
    if analysis.raw_packets:
        peak = max(float(np.max(np.abs(pkt.samples))) for pkt in analysis.raw_packets)
        fields["peak"] = f"{float(counts_to_estimated_uv(peak)):.0f}"
        subtitle = labels["subtitle_peak"].format(**fields)
    else:
        subtitle = labels["subtitle"].format(**fields)
    _set_text(axis.set_title, subtitle, font, 11)
    _set_text(axis.set_ylabel, labels["quality"], font, 10)
    spans = quality_spans(analysis)
    if not spans:
        _center_text(axis, labels["no_quality"], font)
    else:
        present: set[int] = set()
        for span in spans:
            present.add(span.quality)
            width = span.t_end - span.t_start
            color = _quality_color(span.quality)
            if width >= 0.15:
                axis.barh(
                    0,
                    width=width,
                    left=span.t_start,
                    height=0.5,
                    color=color,
                    align="center",
                    linewidth=0,
                )
                if width >= 0.8:
                    _text_at(
                        axis,
                        (span.t_start + span.t_end) / 2,
                        0,
                        str(span.quality),
                        font,
                        9,
                        ha="center",
                        va="center",
                        color="white",
                    )
            else:
                axis.plot([span.t_start, span.t_start], [-0.28, 0.28], color=color, lw=2)
                _text_at(
                    axis,
                    span.t_start,
                    0.38,
                    str(span.quality),
                    font,
                    8,
                    ha="center",
                    va="bottom",
                    color=color,
                )
        handles = []
        if 0 in present:
            handles.append(Patch(facecolor=_Q0, label=labels["q0"]))
        if 200 in present:
            handles.append(Patch(facecolor=_Q200, label=labels["q200"]))
        if any(value not in (0, 200) for value in present):
            handles.append(Patch(facecolor=_QOTHER, label=labels["qother"]))
        _legend(axis, font, handles=handles)
    axis.set_ylim(-0.85, 0.95)
    axis.set_yticks([])
    axis.tick_params(labelbottom=False)


def _draw_waveform(axis, analysis: Analysis, labels: dict[str, str], font) -> None:
    _set_text(axis.set_title, labels["wave_note"], font, 10)
    _set_text(axis.set_ylabel, labels["waveform"], font, 10)
    _set_text(axis.set_xlabel, labels["time"], font, 10)
    normal_t, normal_x = _decimate(*_packet_series(analysis, want_flat=False))
    flat_t, flat_x = _decimate(*_packet_series(analysis, want_flat=True))
    if normal_x.size:
        axis.plot(normal_t, normal_x, color=_WAVE, lw=0.6, zorder=2)
    if flat_x.size:
        axis.plot(flat_t, flat_x, color=_FLAT, lw=0.8, zorder=2, label=labels["flat"])
    rail = float(counts_to_estimated_uv(CLIP_ABS))
    axis.axhline(rail, color=_RAIL, ls="--", lw=0.9, zorder=3, label=labels["rail"])
    axis.axhline(-rail, color=_RAIL, ls="--", lw=0.9, zorder=3)
    if analysis.raw_packets:
        peak = max(float(np.max(np.abs(pkt.samples))) for pkt in analysis.raw_packets)
        limit_counts = max(2500.0, peak * 1.05)
    else:
        limit_counts = 2500.0
        _center_text(axis, labels["no_wave"], font)
    limit = float(counts_to_estimated_uv(limit_counts))
    axis.set_ylim(-limit, limit)
    axis.grid(True, color="#eceff1", lw=0.6)
    _legend(axis, font)


def _draw_spectrum(axis, analysis: Analysis, labels: dict[str, str], font) -> None:
    _set_text(axis.set_ylabel, labels["psd"], font, 10)
    _set_text(axis.set_xlabel, labels["freq"], font, 10)
    _set_text(axis.set_title, labels["spectrum"], font, 11)
    spectrum = compute_spectrum(concat_samples(analysis))
    if spectrum is None:
        _center_text(axis, labels["no_spectrum"], font)
        axis.set_xlim(0, BAND_HI)
        return
    if spectrum.total_1_120 <= 0:
        _center_text(axis, labels["no_energy"], font)
        axis.set_xlim(0, BAND_HI)
        return
    mask = spectrum.freqs <= BAND_HI
    freqs = spectrum.freqs[mask]
    db = 10.0 * np.log10(np.maximum(spectrum.psd[mask], 1e-30))
    axis.plot(freqs, db, color="#1a237e", lw=1.0, zorder=2)
    low, high = axis.get_ylim()
    span = max(high - low, 1.0)
    axis.set_ylim(low, high + span * 0.18)
    nudges = {25: -1.6, 32: 1.6}
    for hz in MARKER_HZ:
        axis.axvline(hz, color=_MARKER, ls="--", lw=0.8, zorder=1)
        _text_at(
            axis,
            hz + nudges.get(hz, 0.0),
            high,
            f"{hz:g}",
            font,
            8,
            ha="center",
            va="bottom",
            color=_MARKER,
        )
    axis.set_xlim(0, BAND_HI)
    axis.grid(True, axis="x", color="#eceff1", lw=0.6)


def _packet_series(analysis: Analysis, want_flat: bool) -> tuple[np.ndarray, np.ndarray]:
    if analysis.t0 is None:
        return np.array([]), np.array([])
    times: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for pkt in analysis.raw_packets:
        if pkt.flat != want_flat:
            continue
        if times:
            times.append(np.array([np.nan]))
            values.append(np.array([np.nan]))
        sample_t = (pkt.ts - analysis.t0) + (np.arange(pkt.samples.size, dtype=float) / FS)
        times.append(sample_t)
        values.append(counts_to_estimated_uv(pkt.samples))
    if not times:
        return np.array([]), np.array([])
    return np.concatenate(times), np.concatenate(values)


def _decimate(times: np.ndarray, values: np.ndarray, max_points: int = 120000):
    if values.size <= max_points:
        return times, values
    bucket = int(np.ceil(values.size / (max_points // 2)))
    if bucket < 2:
        return times, values
    out_t: list[float] = []
    out_x: list[float] = []
    for start in range(0, values.size, bucket):
        end = min(values.size, start + bucket)
        chunk_x = values[start:end]
        chunk_t = times[start:end]
        finite = np.isfinite(chunk_x)
        if not np.any(finite):
            out_t.append(float(chunk_t[0]))
            out_x.append(np.nan)
            continue
        if np.any(~finite):
            out_t.append(np.nan)
            out_x.append(np.nan)
        index = np.flatnonzero(finite)
        segment = chunk_x[index]
        i_min = int(index[int(np.argmin(segment))])
        i_max = int(index[int(np.argmax(segment))])
        if i_min > i_max:
            i_min, i_max = i_max, i_min
        out_t.append(float(chunk_t[i_min]))
        out_x.append(float(chunk_x[i_min]))
        if i_max != i_min:
            out_t.append(float(chunk_t[i_max]))
            out_x.append(float(chunk_x[i_max]))
    return np.asarray(out_t, dtype=float), np.asarray(out_x, dtype=float)


def _set_time_limits(axis, analysis: Analysis) -> None:
    t_right = analysis.log_duration_s
    if analysis.raw_packets and analysis.t0 is not None:
        last = analysis.raw_packets[-1]
        t_right = max(t_right, (last.ts - analysis.t0) + last.samples.size / FS)
    t_right = max(float(t_right), 0.5)
    pad = max(0.15, t_right * 0.02)
    axis.set_xlim(-pad, t_right + pad)


def _quality_color(quality: int) -> str:
    if quality == 0:
        return _Q0
    if quality == 200:
        return _Q200
    return _QOTHER


def _figure_title(analysis: Analysis, font) -> str:
    name = analysis.name or "EEG"
    if font is not None:
        return name
    try:
        name.encode("ascii")
    except UnicodeEncodeError:
        return "EEG serial log"
    return name


def _sized(font, size: int):
    if font is None:
        return None
    copied = font.copy()
    copied.set_size(size)
    return copied


def _set_text(setter, text: str, font, size: int) -> None:
    sized = _sized(font, size)
    if sized is None:
        setter(text, fontsize=size, color=_INK)
    else:
        setter(text, fontproperties=sized, color=_INK)


def _text_at(axis, x, y, text: str, font, size: int, **kwargs) -> None:
    sized = _sized(font, size)
    if sized is None:
        axis.text(x, y, text, fontsize=size, **kwargs)
    else:
        axis.text(x, y, text, fontproperties=sized, **kwargs)


def _center_text(axis, text: str, font) -> None:
    sized = _sized(font, 11)
    kwargs = {"ha": "center", "va": "center", "color": _INK, "transform": axis.transAxes}
    if sized is None:
        axis.text(0.5, 0.5, text, fontsize=11, **kwargs)
    else:
        axis.text(0.5, 0.5, text, fontproperties=sized, **kwargs)


def _legend(axis, font, handles=None) -> None:
    kwargs = {"loc": "upper right", "frameon": False}
    sized = _sized(font, 8)
    if sized is not None:
        kwargs["prop"] = sized
    if handles:
        axis.legend(handles=handles, **kwargs)
    elif axis.get_legend_handles_labels()[0]:
        axis.legend(**kwargs)
