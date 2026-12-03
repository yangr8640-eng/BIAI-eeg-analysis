"""Synthetic-log tests for the temporary-firmware serial parser. No real captures."""

from __future__ import annotations

import ast
import binascii
import csv
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biai_eeg.export import export_samples_csv
from biai_eeg.parser import analyze_log, analyze_text
from biai_eeg.plot import build_figure, find_cjk_font
from biai_eeg.scale import amplified_volts_per_count, counts_to_amplified_volts
from biai_eeg.spectrum import compute_spectrum
from biai_eeg.summary import format_summary

import biai_eeg.plot as plot_mod
import biai_eeg.spectrum as spectrum_mod
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


# Frozen CRC-ok short quality frame: LEN=10, total 16, payload tail 01 00 01 C8 -> quality 200.
KNOWN_SHORT_Q200 = bytes.fromhex("a55a000a1001000003e8010001c81371")


def build_frame(cmd: int, seq: int, payload: bytes) -> bytes:
    body = bytes((cmd & 0xFF, seq & 0xFF)) + payload
    core = b"\xa5\x5a" + len(body).to_bytes(2, "big") + body
    crc = binascii.crc_hqx(core[2:], 0xFFFF)
    return core + crc.to_bytes(2, "big")


def quality_frame(tick: int, quality: int, seq: int = 1, extra_tlvs: bytes = b"") -> bytes:
    payload = int(tick).to_bytes(4, "big") + bytes.fromhex("01 00 01") + bytes([quality & 0xFF])
    if extra_tlvs:
        # Rebuild as an explicit TLV list when the caller passes the whole tail.
        payload = int(tick).to_bytes(4, "big") + extra_tlvs
    return build_frame(0x10, seq, payload)


def raw_frame(tick: int, samples, seq: int = 1) -> bytes:
    sample_bytes = np.asarray(samples, dtype=">i2").tobytes()
    payload = int(tick).to_bytes(4, "big") + (256).to_bytes(2, "big") + sample_bytes
    return build_frame(0x11, seq, payload)


def log_line(stamp: str, data: bytes) -> str:
    return f"[{stamp}]收←◆{data.hex(' ')}"


def join_lines(lines: list[str]) -> str:
    return "\n".join(lines) + "\n"


def sine_samples(start: int, freq: float = 50.0, amp: float = 800.0) -> np.ndarray:
    index = np.arange(256)
    values = amp * np.sin(2 * np.pi * freq * (start + index) / 512.0)
    return np.clip(np.rint(values), -2046, 2046).astype(np.int16)


def _texts(figure) -> list[str]:
    found: list[str] = []
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is not None:
        found.append(suptitle.get_text())
    for axis in figure.axes:
        found.append(axis.get_title())
        found.append(axis.get_xlabel())
        found.append(axis.get_ylabel())
        for text in axis.texts:
            found.append(text.get_text())
        legend = axis.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                found.append(text.get_text())
    return found


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


class ParserTests(unittest.TestCase):
    def test_known_short_quality_frame_len10(self):
        frame = KNOWN_SHORT_Q200
        self.assertEqual(len(frame), 16)
        self.assertEqual(frame[2:4], bytes.fromhex("00 0A"))
        self.assertEqual(frame[6 + 4 :], bytes.fromhex("01 00 01 C8") + frame[-2:])
        result = analyze_text(log_line("00:00:00.000", frame))
        self.assertEqual(len(result.qualities), 1)
        self.assertEqual(result.qualities[0].quality, 200)
        self.assertEqual(result.qualities[0].tick_ms, 1000)

    def test_long_quality_frame_keeps_type0_only(self):
        # LEN=19, four TLVs. Type 0 is quality 0. 241 and 219 are other TLVs.
        tail = bytes.fromhex("04 00 01 00 01 01 F1 02 01 03 03 01 DB")
        frame = quality_frame(2000, 0, extra_tlvs=tail)
        self.assertEqual(len(frame), 25)
        self.assertEqual(frame[2:4], bytes.fromhex("00 13"))
        short = quality_frame(3000, 200)
        text = join_lines(
            [
                log_line("00:00:00.000", frame),
                log_line("00:00:01.000", short),
            ]
        )
        result = analyze_text(text)
        self.assertEqual([item.quality for item in result.qualities], [0, 200])
        self.assertEqual(result.qualities[0].tick_ms, 2000)
        summary = format_summary(result)
        self.assertNotIn("241", summary)
        self.assertNotIn("219", summary)
        self.assertNotIn("情绪", summary)
        self.assertNotIn("伪迹", summary)
        self.assertNotIn("断线", summary)
        self.assertIn("未贴合", summary)

    def test_quality_zero_is_kept(self):
        frame = quality_frame(0, 0)
        result = analyze_text(log_line("00:00:00.000", frame))
        self.assertEqual(result.qualities[0].quality, 0)

    def test_two_frames_on_one_line_keep_order(self):
        first = quality_frame(10, 1)
        second = quality_frame(20, 2, seq=2)
        result = analyze_text(log_line("00:00:00.000", first + second))
        self.assertEqual([item.quality for item in result.qualities], [1, 2])
        self.assertEqual([item.tick_ms for item in result.qualities], [10, 20])

    def test_stitch_headerless_continuation(self):
        frame = quality_frame(1000, 200)
        self.assertFalse(frame[5:].startswith(b"\xa5\x5a"))
        self.assertFalse(frame[9:].startswith(b"\xa5\x5a"))
        text = join_lines(
            [
                log_line("00:00:00.000", frame[:5]),
                log_line("00:00:00.010", frame[5:9]),
                log_line("00:00:00.020", frame[9:]),
            ]
        )
        result = analyze_text(text)
        self.assertEqual([item.quality for item in result.qualities], [200])

    def test_complete_frame_plus_split_raw_on_next_line(self):
        quality = quality_frame(0, 0)
        samples = np.full(256, 100, dtype=np.int16)
        raw = raw_frame(100, samples)
        split = 20
        self.assertFalse(raw[split:].startswith(b"\xa5\x5a"))
        text = join_lines(
            [
                log_line("00:00:00.000", quality + raw[:split]),
                log_line("00:00:00.020", raw[split:]),
            ]
        )
        result = analyze_text(text)
        self.assertEqual(len(result.qualities), 1)
        self.assertEqual(len(result.raw_packets), 1)
        self.assertEqual(int(result.raw_packets[0].samples[0]), 100)
        self.assertEqual(int(result.raw_packets[0].samples[-1]), 100)

    def test_does_not_search_for_header_mid_line(self):
        good = quality_frame(0, 42)
        junk = bytes.fromhex("11 22 33") + good
        result = analyze_text(log_line("00:00:00.000", junk))
        self.assertEqual(result.qualities, [])

    def test_new_header_does_not_continue_a_short_frame(self):
        partial = quality_frame(0, 1)[:8]
        full = quality_frame(50, 7)
        text = join_lines(
            [
                log_line("00:00:00.000", partial),
                log_line("00:00:00.100", full),
            ]
        )
        result = analyze_text(text)
        self.assertEqual([item.quality for item in result.qualities], [7])

    def test_bad_crc_is_ignored_and_neighbors_kept(self):
        good_1 = quality_frame(0, 1)
        good_2 = quality_frame(10, 2)
        bad = bytearray(quality_frame(20, 3))
        bad[8] ^= 0xFF
        text = join_lines(
            [
                log_line("00:00:00.000", good_1),
                log_line("00:00:01.000", bytes(bad)),
                log_line("00:00:02.000", good_2),
            ]
        )
        result = analyze_text(text)
        self.assertEqual([item.quality for item in result.qualities], [1, 2])
        self.assertEqual(result.n_crc_fail, 1)

    def test_bad_hex_does_not_raise(self):
        text = join_lines(
            [
                "[00:00:00.000]收←◆A5 5A ZZ",
                log_line("00:00:01.000", quality_frame(0, 5)),
                "this is a comment",
            ]
        )
        result = analyze_text(text)
        self.assertEqual(result.n_bad_hex, 1)
        self.assertEqual(result.qualities[0].quality, 5)
        self.assertEqual(result.n_serial_lines, 2)

    def test_lowercase_hex(self):
        frame = quality_frame(0, 4)
        text = f"[00:00:00.000]收←◆{frame.hex()}"
        result = analyze_text(text)
        self.assertEqual(result.qualities[0].quality, 4)

    def test_other_command_is_not_quality(self):
        payload = (0).to_bytes(4, "big") + bytes.fromhex("01 00 01 00")
        frame = build_frame(0x12, 1, payload)
        result = analyze_text(log_line("00:00:00.000", frame))
        self.assertEqual(result.qualities, [])
        self.assertEqual(result.n_crc_fail, 0)

    def test_short_raw_is_not_a_waveform(self):
        payload = (0).to_bytes(4, "big") + (256).to_bytes(2, "big") + b"\x00\x01" * 10
        frame = build_frame(0x11, 1, payload)
        result = analyze_text(log_line("00:00:00.000", frame))
        self.assertEqual(result.raw_packets, [])

    def test_samples_stay_in_raw_codes(self):
        samples = np.full(256, 1000, dtype=np.int16)
        frame = raw_frame(0, samples)
        self.assertEqual(len(frame), 526)
        self.assertEqual(int.from_bytes(frame[2:4], "big"), 520)
        self.assertEqual(frame[4], 0x11)
        result = analyze_text(log_line("00:00:00.000", frame))
        self.assertEqual(int(result.raw_packets[0].samples[0]), 1000)
        self.assertNotAlmostEqual(float(result.raw_packets[0].samples[0]), 1000 * 0.2197, places=3)
        self.assertNotAlmostEqual(
            float(result.raw_packets[0].samples[0]),
            counts_to_amplified_volts(1000),
            places=3,
        )

    def test_quality_seq_84_is_not_a_66_sample_header(self):
        first = quality_frame(0, 26, seq=0x84)
        second = quality_frame(1000, 0, seq=2)
        line = log_line("00:00:00.000", first + second)
        self.assertIn("10 84", line)
        result = analyze_text(line)
        self.assertEqual([item.quality for item in result.qualities], [26, 0])
        self.assertEqual(result.raw_packets, [])
        self.assertEqual(result.n_crc_fail, 0)

    def test_bare_10_84_block_is_not_a_waveform(self):
        body = bytes((0x10, 0x84)) + b"\x00\x64" * 66
        self.assertEqual(len(body), 134)
        text = "[00:00:00.000]收←◆" + body.hex(" ")
        result = analyze_text(text)
        self.assertEqual(result.n_serial_lines, 1)
        self.assertEqual(result.raw_packets, [])
        self.assertEqual(result.qualities, [])

    def test_clip_counts_abs_at_least_2047(self):
        samples = np.zeros(256, dtype=np.int16)
        samples[0] = 2047
        samples[1] = -2047
        samples[2] = 2046
        samples[3] = -2046
        samples[4] = 2048
        samples[5] = -2048
        result = analyze_text(log_line("00:00:00.000", raw_frame(0, samples)))
        self.assertEqual(result.raw_packets[0].n_clip, 4)
        self.assertFalse(result.raw_packets[0].flat)

    def test_flat_threshold_is_std_below_8(self):
        quiet = np.zeros(256, dtype=np.int16)
        quiet[:128] = 15
        loud = np.zeros(256, dtype=np.int16)
        loud[:128] = 17
        self.assertLess(float(quiet.astype(float).std()), 8.0)
        self.assertGreaterEqual(float(loud.astype(float).std()), 8.0)
        text = join_lines(
            [
                log_line("00:00:00.000", raw_frame(0, quiet)),
                log_line("00:00:00.500", raw_frame(500, loud, seq=2)),
            ]
        )
        result = analyze_text(text)
        self.assertTrue(result.raw_packets[0].flat)
        self.assertFalse(result.raw_packets[1].flat)

    def test_assign_nearest_tick_within_800ms(self):
        samples = sine_samples(0, freq=10.0)
        lines = [
            log_line("12:00:00.000", quality_frame(0, 1)),
            log_line("12:00:00.100", quality_frame(1000, 2, seq=2)),
            log_line("12:00:00.200", raw_frame(500, samples)),  # tie, earlier tick -> 1
            log_line("12:00:00.300", raw_frame(100, samples, seq=2)),  # dt 100 -> 1
            log_line("12:00:00.400", raw_frame(800, samples, seq=3)),  # dt 800 to tick 0, 200 to tick 1000 -> 2
            log_line("12:00:00.500", raw_frame(801, samples, seq=4)),  # dt 801 and 199 -> 2
            log_line("12:00:01.000", quality_frame(5000, 200, seq=3)),
            log_line("12:00:01.100", raw_frame(2500, samples, seq=5)),  # 2500 from both ends > 800
            log_line("12:00:01.200", raw_frame(4700, samples, seq=6)),  # dt 300 -> 200
        ]
        # Recalculate 800: qualities at 0 (q=1) and 1000 (q=2).
        # tick 800 is 800 from 0 and 200 from 1000, so quality 2. The boundary case
        # needs a packet whose nearest tick is exactly 800 and the other side is farther.
        result = analyze_text(join_lines(lines))
        by_tick = {pkt.tick_ms: pkt for pkt in result.raw_packets}
        self.assertEqual(by_tick[500].quality, 1)
        self.assertEqual(by_tick[500].quality_dt_ms, 500)
        self.assertEqual(by_tick[100].quality, 1)
        self.assertEqual(by_tick[800].quality, 2)
        self.assertEqual(by_tick[801].quality, 2)
        self.assertIsNone(by_tick[2500].quality)
        self.assertEqual(by_tick[4700].quality, 200)
        self.assertLess(result.log_duration_s, 30.0)

    def test_exact_800ms_is_kept_and_801_dropped_when_alone(self):
        samples = np.zeros(256, dtype=np.int16)
        text = join_lines(
            [
                log_line("12:00:00.000", quality_frame(0, 0)),
                log_line("12:00:00.100", raw_frame(800, samples)),
                log_line("12:00:00.200", raw_frame(801, samples, seq=2)),
            ]
        )
        result = analyze_text(text)
        by_tick = {pkt.tick_ms: pkt.quality for pkt in result.raw_packets}
        self.assertEqual(by_tick[800], 0)
        self.assertIsNone(by_tick[801])
        # Clock is around 12:00, the plotted origin must still be the log start.
        self.assertAlmostEqual(result.log_duration_s, 0.2, places=3)

    def test_quality_duration_forward_hold(self):
        samples = sine_samples(0)
        text = join_lines(
            [
                log_line("12:00:00.000", quality_frame(0, 0)),
                log_line("12:00:08.000", quality_frame(8000, 200, seq=2)),
                log_line("12:00:10.000", raw_frame(10000, samples)),
            ]
        )
        result = analyze_text(text)
        summary = format_summary(result)
        self.assertIn("质量 0：出现 8.0 秒", summary)
        self.assertIn("无噪声", summary)
        self.assertIn("质量 200：出现 2.0 秒", summary)
        self.assertIn("未贴合", summary)
        self.assertIn("未匹配", summary)
        self.assertAlmostEqual(result.log_duration_s, 10.0, places=3)

    def test_midnight_wrap_duration(self):
        text = join_lines(
            [
                log_line("23:59:59.000", quality_frame(0, 0)),
                log_line("00:00:01.000", quality_frame(2000, 0, seq=2)),
            ]
        )
        result = analyze_text(text)
        self.assertAlmostEqual(result.log_duration_s, 2.0, places=3)
        self.assertGreater(result.t1, result.t0)

    def test_gbk_and_utf8_bom(self):
        text = log_line("00:00:00.000", quality_frame(0, 9)) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            gbk = folder / "gbk.txt"
            gbk.write_bytes(text.encode("gb18030"))
            bom = folder / "bom.txt"
            bom.write_bytes(text.encode("utf-8-sig"))
            self.assertEqual(analyze_log(gbk).qualities[0].quality, 9)
            self.assertEqual(analyze_log(bom).qualities[0].quality, 9)

    def test_summary_reports_clip_spectrum_and_quality_zero(self):
        tail = bytes.fromhex("04 00 01 00 01 01 F1 02 01 03 03 01 DB")
        lines = [log_line("00:00:00.000", quality_frame(0, 0, extra_tlvs=tail))]
        for index in range(8):
            samples = sine_samples(index * 256, freq=50.0)
            if index == 0:
                samples = samples.copy()
                samples[:17] = 2047
            stamp_s = 0.5 + index * 0.5
            minute = int(stamp_s // 60)
            second = stamp_s - minute * 60
            stamp = f"00:{minute:02d}:{second:06.3f}"
            lines.append(log_line(stamp, raw_frame(int(stamp_s * 1000), samples, seq=index + 1)))
        lines.append(log_line("00:00:05.000", quality_frame(5000, 200, seq=9)))
        lines.append("[00:00:06.000]收←◆")
        result = analyze_text(join_lines(lines), name="demo.txt")
        summary = format_summary(result)
        self.assertIn("质量 0：出现 5.0 秒", summary)
        self.assertIn("质量 200：出现 1.0 秒", summary)
        self.assertIn("削顶：17 点", summary)
        self.assertIn("频谱主峰：", summary)
        self.assertIn("1–120 Hz", summary)
        self.assertIn("25 Hz 附近", summary)
        self.assertIn("32 Hz 附近", summary)
        self.assertIn("50 Hz 附近", summary)
        self.assertIn("100 Hz 附近", summary)
        self.assertIn("放大后电压（伏特）", summary)
        self.assertIn("原始码值 * 1.8 / 4096", summary)
        self.assertIn("波形峰值：|码值| 2047，约 0.90 伏", summary)
        self.assertNotIn("估算微伏", summary)
        self.assertNotIn("0.22", summary)
        self.assertIn("仍按原始码值计算", summary)
        self.assertNotIn("241", summary)
        self.assertNotIn("219", summary)
        self.assertNotIn("0.2197", summary)
        self.assertNotIn("断线", summary)
        spectrum = compute_spectrum(np.concatenate([pkt.samples for pkt in result.raw_packets]))
        self.assertIsNotNone(spectrum)
        self.assertLess(abs(spectrum.peaks[0][0] - 50.0), 1.0)

    def test_pure_tone_peak_and_trapezoid(self):
        times = np.arange(2048) / 512.0
        tone = 1000.0 * np.sin(2 * np.pi * 50.0 * times)
        called = {"n": 0}
        real = np.trapezoid

        def wrapped(y, x=None, *args, **kwargs):
            called["n"] += 1
            if x is None:
                return real(y)
            return real(y, x)

        spectrum_mod.np.trapezoid = wrapped
        try:
            spectrum = compute_spectrum(tone)
        finally:
            spectrum_mod.np.trapezoid = real
        self.assertGreater(called["n"], 0)
        self.assertLess(abs(spectrum.peaks[0][0] - 50.0), 0.3)
        self.assertGreater(spectrum.marker_share[50], spectrum.marker_share[25])
        self.assertGreater(spectrum.marker_share[50], 0.2)
        offset = 5000.0 + tone
        shifted = compute_spectrum(offset)
        self.assertLess(abs(shifted.peaks[0][0] - 50.0), 0.3)
        low = 800.0 * np.sin(2 * np.pi * 10.0 * times) + 100.0 * np.sin(2 * np.pi * 50.0 * times)
        ten = compute_spectrum(low)
        self.assertLess(abs(ten.peaks[0][0] - 10.0), 0.3)
        source = (ROOT / "biai_eeg" / "spectrum.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\btrapz\b", source))
        self.assertIn("trapezoid", source)


class PlotAndCliTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_font_is_windows_or_missing(self):
        font = find_cjk_font()
        if font is None:
            return
        name = font.get_name().casefold()
        allowed = ("yahei", "simhei", "simsun", "nsimsun", "dengxian", "kaiti", "fangsong", "jhenghei")
        self.assertTrue(any(token in name for token in allowed), name)

    def test_plot_source_has_no_linux_font_path(self):
        text = (ROOT / "biai_eeg" / "plot.py").read_text(encoding="utf-8")
        self.assertNotIn("/usr/share/fonts", text)
        self.assertNotIn("WenQuanYi", text)
        self.assertNotIn("Noto", text)
        self.assertIn("Microsoft YaHei", text)
        self.assertIn("SimHei", text)

    def test_english_labels_markers_and_rails(self):
        samples = sine_samples(0, freq=10.0)
        text = join_lines(
            [
                log_line("12:00:00.000", quality_frame(0, 0)),
                log_line("12:00:00.500", raw_frame(500, samples)),
                log_line("12:00:02.000", quality_frame(2000, 200, seq=2)),
            ]
        )
        analysis = analyze_text(text, name="session.txt")
        original = plot_mod.find_cjk_font
        plot_mod.find_cjk_font = lambda: None
        try:
            figure = build_figure(analysis)
            texts = _texts(figure)
        finally:
            plot_mod.find_cjk_font = original
        self.assertTrue(any("Signal quality" in item for item in texts))
        self.assertFalse(any(_has_cjk(item) for item in texts))
        spec_axis = figure.axes[2]
        marks = []
        for line in spec_axis.lines:
            xdata = np.asarray(line.get_xdata(), dtype=float)
            if xdata.size == 2 and np.isclose(xdata[0], xdata[1]):
                marks.append(float(xdata[0]))
        for hz in (25, 32, 50, 100):
            self.assertTrue(any(np.isclose(mark, hz) for mark in marks), marks)
        wave_axis = figure.axes[1]
        rails = []
        for line in wave_axis.lines:
            ydata = np.asarray(line.get_ydata(), dtype=float)
            if ydata.size >= 2 and np.allclose(ydata, ydata[0]):
                rails.append(float(ydata[0]))
        rail = float(counts_to_amplified_volts(2047))
        self.assertTrue(any(np.isclose(level, rail) for level in rails))
        self.assertTrue(any(np.isclose(level, -rail) for level in rails))
        self.assertFalse(any(np.isclose(level, 2047) or np.isclose(level, -2047) for level in rails))
        self.assertTrue(any("Post-gain voltage" in item for item in texts))
        self.assertTrue(any("1.8 / 4096" in item for item in texts))
        self.assertFalse(any("uV" in item or "微伏" in item for item in texts))
        self.assertNotIn("0.2197", "\n".join(texts))
        series = []
        for line in wave_axis.lines:
            ydata = np.asarray(line.get_ydata(), dtype=float)
            if ydata.size > 10:
                series.append(ydata)
        raw_peak = max(float(np.max(np.abs(pkt.samples))) for pkt in analysis.raw_packets)
        drawn_peak = max(float(np.nanmax(np.abs(values))) for values in series)
        self.assertAlmostEqual(drawn_peak, float(counts_to_amplified_volts(raw_peak)), places=5)
        self.assertGreater(raw_peak, 100)
        self.assertLess(drawn_peak, raw_peak / 2)
        spectrum = compute_spectrum(np.concatenate([pkt.samples for pkt in analysis.raw_packets]))
        self.assertIsNotNone(spectrum)
        mask = spectrum.freqs <= 120
        expected = 10.0 * np.log10(np.maximum(spectrum.psd[mask], 1e-30))
        plotted = None
        for line in spec_axis.lines:
            ydata = np.asarray(line.get_ydata(), dtype=float)
            if ydata.size > 10:
                plotted = ydata
                break
        self.assertIsNotNone(plotted)
        self.assertTrue(np.allclose(plotted, expected))
        scaled = counts_to_amplified_volts(
            np.concatenate([pkt.samples for pkt in analysis.raw_packets])
        )
        scaled_spectrum = compute_spectrum(scaled)
        scaled_db = 10.0 * np.log10(np.maximum(scaled_spectrum.psd[mask], 1e-30))
        self.assertFalse(np.allclose(plotted, scaled_db, atol=1e-3))
        left, right = wave_axis.get_xlim()
        self.assertLess(left, 1.0)
        self.assertLess(right, 30.0)

    def test_chinese_labels_when_font_present(self):
        analysis = analyze_text(log_line("00:00:00.000", quality_frame(0, 0)), name="日志.txt")
        original = plot_mod.find_cjk_font
        plot_mod.find_cjk_font = lambda: FontProperties(family="DejaVu Sans")
        try:
            figure = build_figure(analysis)
            texts = _texts(figure)
        finally:
            plot_mod.find_cjk_font = original
        self.assertTrue(any("信号质量" in item for item in texts))
        self.assertTrue(any("放大后电压（伏特）" in item for item in texts))
        self.assertTrue(any("1.8 / 4096" in item for item in texts))
        self.assertTrue(any("没有 CRC 通过的波形" in item for item in texts))

    def test_cli_writes_summary_and_plot(self):
        samples = sine_samples(0, freq=10.0, amp=400.0)
        text = join_lines(
            [
                log_line("00:00:00.000", quality_frame(0, 0)),
                log_line("00:00:00.500", raw_frame(200, samples)),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log_path = folder / "demo.txt"
            log_path.write_text(text, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "analyze.py"), str(log_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("质量 0：出现", proc.stdout)
            self.assertIn("削顶", proc.stdout)
            self.assertIn("放大后电压", proc.stdout)
            self.assertIn("伏特", proc.stdout)
            self.assertNotIn("微伏", proc.stdout)
            self.assertNotIn("0.22", proc.stdout)
            self.assertNotIn("0.2197", proc.stdout)
            png = folder / "demo_eeg.png"
            self.assertTrue(png.is_file())
            self.assertGreater(png.stat().st_size, 1000)
            self.assertFalse((folder / "demo_samples.csv").is_file())
            missing = subprocess.run(
                [sys.executable, str(ROOT / "analyze.py"), str(folder / "missing.txt")],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(missing.returncode, 1)
            self.assertIn("找不到", missing.stderr)
            empty = folder / "notes.txt"
            empty.write_text("hello\n", encoding="utf-8")
            no_serial = subprocess.run(
                [sys.executable, str(ROOT / "analyze.py"), str(empty)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(no_serial.returncode, 1)
            self.assertIn("收←◆", no_serial.stderr)

    def test_readme_and_windows_helper(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for phrase in (
            "pip install -r requirements.txt",
            "python analyze.py",
            "analyze.bat",
            "收←◆",
            "https://www.python.org/downloads/windows/",
            "临时",
            "Dbay",
            "Windows",
            "Add python.exe to PATH",
        ):
            self.assertIn(phrase, readme)
        self.assertGreater(len(readme), 800)
        self.assertIn("拖", readme)
        bat = (ROOT / "analyze.bat").read_bytes()
        self.assertIn(b"\r\n", bat)
        bat_text = bat.decode("utf-8")
        self.assertIn("analyze.py", bat_text)
        self.assertIn("%~1", bat_text)
        self.assertIn("%~f1", bat_text)
        self.assertIn("requirements.txt", bat_text)
        self.assertNotIn("/workspace", bat_text)
        self.assertNotIn("docs-incoming", bat_text)

    def test_package_has_no_private_paths_or_microvolt_scale(self):
        files = list((ROOT / "biai_eeg").rglob("*.py"))
        files.extend(
            [
                ROOT / "analyze.py",
                ROOT / "README.md",
                ROOT / "analyze.bat",
                ROOT / "requirements.txt",
            ]
        )
        blob = "\n".join(path.read_text(encoding="utf-8") for path in files)
        for needle in ("0.2197", "docs-incoming", "20261128", "脑电3"):
            self.assertNotIn(needle, blob)
        for path in (ROOT / "biai_eeg").rglob("*.py"):
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                self.assertFalse(
                    line.strip().startswith("assert "),
                    f"{path.name}:{line_no}",
                )
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for phrase in ("__pycache__", ".venv", "venv/", "*.png", "*.txt", "*.csv", "docs-incoming"):
            self.assertIn(phrase, gitignore)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("放大后电压（伏特） = 原始码值 * 1.8 / 4096", readme)
        self.assertIn("10 84", readme)
        self.assertIn("526", readme)
        self.assertIn("--csv", readme)
        self.assertIn("大约 ±0.90 伏", readme)
        self.assertNotIn("0.22 微伏", readme)
        self.assertNotIn("1e6", readme)
        self.assertNotIn("/ 2000", readme)
        self.assertNotIn("纵轴是原始码值，没有换成微伏", readme)
        gui = (ROOT / "biai_eeg" / "gui.py").read_text(encoding="utf-8")
        self.assertIn("放大后电压（伏特）", gui)
        self.assertIn("码值 * 1.8 / 4096，经电路放大，单位伏特", gui)
        self.assertNotIn("估算微伏", gui)
        self.assertNotIn("0.22", gui)
        self.assertNotIn("+2047", gui)
        self.assertNotIn("-2048", gui)
        self.assertNotIn("0.2197", gui)
        gui_doc = ast.get_docstring(ast.parse(gui))
        self.assertIn("115200 8N1", gui_doc)
        self.assertIn("Strings are Simplified Chinese", gui_doc)


class ScaleAndExportTests(unittest.TestCase):
    def test_formula_is_post_gain_volts(self):
        factor = 1.8 / 4096
        self.assertAlmostEqual(amplified_volts_per_count(), factor)
        self.assertEqual(counts_to_amplified_volts(0), 0.0)
        self.assertAlmostEqual(counts_to_amplified_volts(4096), 1.8)
        volts = counts_to_amplified_volts(1000)
        self.assertAlmostEqual(volts, 1000 * 1.8 / 4096)
        self.assertEqual(f"{counts_to_amplified_volts(2047):.2f}", "0.90")
        self.assertEqual(f"{counts_to_amplified_volts(-2047):.2f}", "-0.90")
        old_microvolts = 1000 * (1.8 / 4096) / 2000 * 1e6
        self.assertNotAlmostEqual(volts, old_microvolts, places=0)
        self.assertAlmostEqual(counts_to_amplified_volts(-2048), -counts_to_amplified_volts(2048))
        values = counts_to_amplified_volts(np.array([0.0, 1000.0, np.nan]))
        self.assertTrue(np.isnan(values[2]))
        self.assertAlmostEqual(float(values[1]), volts)
        source = (ROOT / "biai_eeg" / "scale.py").read_text(encoding="utf-8")
        self.assertNotIn("0.2197", source)
        self.assertNotIn("1e6", source)
        self.assertNotIn("2000", source)
        self.assertIn("1.8 / 4096", source)
        export_source = (ROOT / "biai_eeg" / "export.py").read_text(encoding="utf-8")
        self.assertNotIn("time.time", export_source)

    def test_csv_uses_log_time_and_keeps_raw_counts(self):
        samples = np.full(256, 1000, dtype=np.int16)
        text = join_lines(
            [
                log_line("09:15:01.230", quality_frame(0, 0)),
                log_line("09:15:01.730", raw_frame(500, samples)),
                log_line("09:15:02.230", raw_frame(1000, np.full(256, -8, dtype=np.int16), seq=2)),
            ]
        )
        analysis = analyze_text(text)
        self.assertEqual(int(analysis.raw_packets[0].samples[0]), 1000)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "samples.csv"
            export_samples_csv(analysis, csv_path)
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(
            rows[0],
            ["日志时间", "相对秒", "包序号", "点序号", "原始码值", "放大后电压（伏特）"],
        )
        self.assertEqual(len(rows), 1 + 512)
        self.assertEqual(rows[1][0], "09:15:01.730000")
        self.assertEqual(rows[2][0], "09:15:01.731953")
        self.assertEqual(rows[1][2], "0")
        self.assertEqual(rows[1][3], "0")
        self.assertEqual(rows[1][4], "1000")
        self.assertAlmostEqual(float(rows[1][5]), counts_to_amplified_volts(1000), places=5)
        self.assertAlmostEqual(float(rows[2][1]) - float(rows[1][1]), 1 / 512, places=6)
        self.assertAlmostEqual(float(rows[1][1]), 0.5, places=6)
        self.assertEqual(rows[257][2], "1")
        self.assertEqual(rows[257][3], "0")
        self.assertEqual(rows[257][4], "-8")
        self.assertEqual(rows[257][0], "09:15:02.230000")
        self.assertNotIn("0.2197", rows[0])

    def test_csv_timestamp_crosses_midnight_from_the_log(self):
        samples = np.full(256, 1, dtype=np.int16)
        analysis = analyze_text(log_line("23:59:59.800", raw_frame(0, samples)))
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "midnight.csv"
            export_samples_csv(analysis, csv_path)
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows[1][0], "23:59:59.800000")
        self.assertTrue(rows[-1][0].startswith("+1d 00:00:00."))
        self.assertAlmostEqual(float(rows[1][1]), 0.0, places=6)

    def test_cli_writes_csv_beside_the_log(self):
        samples = np.full(256, 1000, dtype=np.int16)
        text = join_lines(
            [
                log_line("09:15:01.230", quality_frame(0, 0)),
                log_line("09:15:01.730", raw_frame(500, samples)),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log_path = folder / "demo.txt"
            log_path.write_text(text, encoding="utf-8")
            csv_path = folder / "chosen.csv"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "analyze.py"), str(log_path), "--csv", str(csv_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("放大后电压", proc.stdout)
            self.assertIn("1.8 / 4096", proc.stdout)
            self.assertNotIn("微伏", proc.stdout)
            self.assertNotIn("0.22", proc.stdout)
            self.assertNotIn("0.2197", proc.stdout)
            self.assertIn(str(csv_path), proc.stdout)
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[1][0], "09:15:01.730000")
            self.assertEqual(rows[1][4], "1000")
            default = subprocess.run(
                [sys.executable, str(ROOT / "analyze.py"), str(log_path), "--csv"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(default.returncode, 0, default.stderr)
            self.assertTrue((folder / "demo_samples.csv").is_file())


if __name__ == "__main__":
    unittest.main()
