"""Chinese text summary for one parsed log."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parser import CLIP_ABS, FLAT_STD, FS, QUALITY_MATCH_MS, Analysis, concat_samples
from .scale import counts_to_estimated_uv, estimated_uv_per_count
from .spectrum import MARKER_HZ, compute_spectrum


@dataclass
class QualitySpan:
    quality: int
    t_start: float
    t_end: float


def quality_spans(analysis: Analysis) -> list[QualitySpan]:
    """Forward-hold each quality report until the next one, or until the log ends."""
    if not analysis.qualities or analysis.t0 is None:
        return []
    ordered = sorted(analysis.qualities, key=lambda item: (item.ts, item.line))
    t_end = analysis.t0 + analysis.log_duration_s
    spans: list[QualitySpan] = []
    for index, packet in enumerate(ordered):
        start = packet.ts
        if index + 1 < len(ordered):
            end = ordered[index + 1].ts
        else:
            end = t_end
        if end < start:
            end = start
        spans.append(QualitySpan(packet.quality, start - analysis.t0, end - analysis.t0))
    return spans


def quality_durations(analysis: Analysis) -> dict[int, float]:
    durations: dict[int, float] = {}
    for span in quality_spans(analysis):
        widths = max(0.0, span.t_end - span.t_start)
        durations[span.quality] = durations.get(span.quality, 0.0) + widths
    return durations


def format_summary(
    analysis: Analysis,
    plot_path: str | None = None,
    csv_path: str | None = None,
) -> str:
    lines: list[str] = []
    lines.append(f"文件：{analysis.path}")
    if analysis.t0 is None or analysis.t1 is None:
        lines.append("日志时长：0.0 秒")
    else:
        lines.append(
            f"日志时长：{analysis.log_duration_s:.1f} 秒"
            f"（{_fmt_hms(analysis.t0)} 到 {_fmt_hms(analysis.t1)}）"
        )
    n_samples = int(sum(pkt.samples.size for pkt in analysis.raw_packets))
    n_raw = len(analysis.raw_packets)
    lines.append(f"波形：{n_raw} 包，{n_samples} 点，{n_samples / FS:.1f} 秒（{FS} Hz）")
    lines.append(
        f"CRC 通过的质量包：{len(analysis.qualities)}；"
        f"完整但 CRC 未通过：{analysis.n_crc_fail}"
    )
    n_clip = int(sum(pkt.n_clip for pkt in analysis.raw_packets))
    n_flat = int(sum(1 for pkt in analysis.raw_packets if pkt.flat))
    if n_samples:
        clip_pct = 100.0 * n_clip / n_samples
        lines.append(
            f"削顶：{n_clip} 点（{clip_pct:.2f}%），按 |码值| ≥ {CLIP_ABS} 计数；"
            f"近乎平坦：{n_flat} 包（标准差 < {FLAT_STD:g}）"
        )
        lines.extend(_estimate_lines(analysis))
    else:
        lines.append("削顶：没有波形样本")

    appeared = {pkt.quality for pkt in analysis.qualities}
    durations = quality_durations(analysis)
    if analysis.qualities:
        lines.append("质量时长按日志时间向前保持，直到下一包质量或日志结束。")
    if 0 not in appeared:
        lines.append("质量 0：未出现")
    else:
        lines.append(_quality_line(0, durations.get(0, 0.0)))
    if 200 in appeared:
        lines.append(_quality_line(200, durations.get(200, 0.0)))
    for quality, seconds in sorted(durations.items(), key=lambda item: (-item[1], item[0])):
        if quality in (0, 200):
            continue
        lines.append(_quality_line(quality, seconds))

    n_unmatched = sum(1 for pkt in analysis.raw_packets if pkt.quality is None)
    if n_unmatched:
        lines.append(
            f"未匹配质量的波形：{n_unmatched} 包"
            f"（与最近的质量包相差超过 {QUALITY_MATCH_MS} 毫秒）"
        )
    lines.extend(_spectrum_lines(analysis))
    if analysis.n_bad_hex:
        lines.append(f"无法解析的十六进制行：{analysis.n_bad_hex}（已跳过）")
    if plot_path:
        lines.append(f"图：{plot_path}")
    if csv_path:
        lines.append(
            f"样本 CSV：{csv_path}（原始码值和估算微伏；时间来自日志，不是程序运行时刻）"
        )
    return "\n".join(lines)


def _estimate_lines(analysis: Analysis) -> list[str]:
    """State the uncalibrated scale and the peak in both units.

    The per-count figure is shown to two decimals (about 0.22). A longer
    rounding is not an official coefficient and is not printed.
    """
    per_count = estimated_uv_per_count()
    peak = max(float(np.max(np.abs(pkt.samples))) for pkt in analysis.raw_packets)
    peak_uv = float(counts_to_estimated_uv(peak))
    return [
        (
            "估算微伏（未标定）：原始码值 * (1.8/4096) / 2000 * 1e6"
            f"，约 {per_count:.2f} 微伏/码。"
            "数据手册和协议没有正式的微伏系数；"
            "1.8 V 没有写成 ADC 参考，增益按约 2000 倍估算。"
            "这个数不能当作已经标定的电压。"
        ),
        (
            f"波形峰值：|码值| {peak:.0f}，约 {peak_uv:.1f} 微伏（估算）。"
            "质量、频谱和削顶仍按原始码值计算。"
        ),
    ]


def _quality_line(quality: int, seconds: float) -> str:
    if seconds < 0.05:
        body = "出现过，时长不到 0.1 秒"
    else:
        body = f"出现 {seconds:.1f} 秒"
    if quality == 0:
        return f"质量 0：{body}（固件报告无噪声；仍统计削顶和频谱）"
    if quality == 200:
        return (
            f"质量 200：{body}"
            "（未贴合皮肤或通路断开，不能只凭日志判断原因）"
        )
    return f"质量 {quality}：{body}"


def _spectrum_lines(analysis: Analysis) -> list[str]:
    samples = concat_samples(analysis)
    spectrum = compute_spectrum(samples)
    if spectrum is None:
        return ["频谱：有效样本不足，未计算"]
    if spectrum.total_1_120 <= 0:
        return ["频谱：1–120 Hz 内几乎没有能量"]
    if spectrum.peaks:
        peak_text = "、".join(f"{hz:.1f} Hz" for hz, _power in spectrum.peaks[:3])
    else:
        peak_text = "无明显主峰"
    shares = "，".join(
        f"{hz} Hz 附近 {100.0 * spectrum.marker_share[hz]:.1f}%" for hz in MARKER_HZ
    )
    return [
        f"频谱主峰：{peak_text}（能量以 1–120 Hz 为分母）",
        f"窄带能量：{shares}",
    ]


def _fmt_hms(ts: float) -> str:
    ts = float(ts) % 86400.0
    if ts < 0:
        ts += 86400.0
    hour = int(ts // 3600)
    minute = int((ts % 3600) // 60)
    second = ts - hour * 3600 - minute * 60
    return f"{hour:02d}:{minute:02d}:{second:06.3f}"
