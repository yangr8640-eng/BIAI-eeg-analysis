"""Parse temporary-firmware serial-assistant EEG logs.

Lines look like ``[HH:MM:SS.mmm]收←◆`` plus hex. A frame is
``A5 5A | LEN uint16be | CMD | SEQ | payload | CRC16``.
CRC-16 is ``binascii.crc_hqx`` over the bytes from LEN through the payload,
init ``0xFFFF``, stored big-endian.

CMD 0x10 carries quality TLVs (type 0 is the quality byte). A short frame
(LEN=10, 16 bytes total, one TLV) and a longer multi-TLV frame are both kept.
CMD 0x11 is 256 big-endian int16 samples, about 2 packets/s, 512 Hz.

Frames are taken only from the front of a receive block. A short block that
starts with A5 5A is stitched with following lines that do not themselves
start with A5 5A. A header is never searched for at a non-zero offset.
Only CRC-ok frames supply quality or waveform samples. Samples stay in raw
code units. Post-amplification volts (count * 1.8 / 4096) are a display
scale applied by the offline summary, plot, CSV export, and live window.
They are not applied in this parser. Clipping, flatness, quality, and the
spectrum stay on the raw counts.
"""

from __future__ import annotations

import binascii
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FS = 512
RAW_SAMPLES = 256
CLIP_ABS = 2047
FLAT_STD = 8.0
QUALITY_MATCH_MS = 800
# A 256-sample waveform frame is 526 bytes. Reject absurd LEN values above this.
MAX_TOTAL = 600
_HEADER = b"\xa5\x5a"
_LINE_RE = re.compile(r"\[(\d{2}):(\d{2}):(\d{2})\.(\d{3})\]收←◆(.*)\Z")


@dataclass
class QualityPacket:
    ts: float
    tick_ms: int
    quality: int
    line: int


@dataclass
class RawPacket:
    ts: float
    tick_ms: int
    samples: np.ndarray
    quality: int | None = None
    quality_dt_ms: int | None = None
    flat: bool = False
    n_clip: int = 0
    line: int = 0


@dataclass
class Analysis:
    name: str
    path: str
    t0: float | None
    t1: float | None
    log_duration_s: float
    qualities: list[QualityPacket] = field(default_factory=list)
    raw_packets: list[RawPacket] = field(default_factory=list)
    n_serial_lines: int = 0
    n_bad_hex: int = 0
    n_crc_fail: int = 0


@dataclass
class _Record:
    line: int
    ts: float
    data: bytes


@dataclass
class _Frame:
    data: bytes
    ts: float
    line: int


def read_text(path: Path) -> str:
    """Read a log saved as UTF-8 (with or without BOM) or Chinese Windows ANSI."""
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def analyze_log(path: Path | str) -> Analysis:
    path = Path(path)
    analysis = analyze_text(read_text(path), name=path.name)
    analysis.path = str(path)
    return analysis


def analyze_text(text: str, name: str = "log.txt") -> Analysis:
    records, n_serial, n_bad_hex = _load_records(text)
    frames = _extract_frames(records)
    qualities: list[QualityPacket] = []
    raw_packets: list[RawPacket] = []
    n_crc_fail = 0
    for frame in frames:
        if not _crc_ok(frame.data):
            n_crc_fail += 1
            continue
        cmd = frame.data[4]
        if cmd == 0x10:
            parsed = _parse_quality(frame.data)
            if parsed is None:
                continue
            tick, quality = parsed
            qualities.append(
                QualityPacket(ts=frame.ts, tick_ms=tick, quality=quality, line=frame.line)
            )
        elif cmd == 0x11:
            parsed = _parse_raw(frame.data)
            if parsed is None:
                continue
            tick, samples = parsed
            raw_packets.append(
                RawPacket(
                    ts=frame.ts,
                    tick_ms=tick,
                    samples=samples,
                    flat=bool(float(samples.std()) < FLAT_STD),
                    n_clip=int(np.count_nonzero(np.abs(samples) >= CLIP_ABS)),
                    line=frame.line,
                )
            )
    _assign_quality(raw_packets, qualities)
    if records:
        t0 = min(rec.ts for rec in records)
        t1 = max(rec.ts for rec in records)
        duration = t1 - t0
    else:
        t0 = None
        t1 = None
        duration = 0.0
    return Analysis(
        name=name,
        path=name,
        t0=t0,
        t1=t1,
        log_duration_s=duration,
        qualities=qualities,
        raw_packets=raw_packets,
        n_serial_lines=n_serial,
        n_bad_hex=n_bad_hex,
        n_crc_fail=n_crc_fail,
    )


def concat_samples(analysis: Analysis) -> np.ndarray:
    if not analysis.raw_packets:
        return np.array([], dtype=np.float64)
    return np.concatenate([pkt.samples for pkt in analysis.raw_packets])


def _load_records(text: str) -> tuple[list[_Record], int, int]:
    records: list[_Record] = []
    matched = 0
    bad_hex = 0
    for line_no, line in enumerate(text.splitlines(), 1):
        match = _LINE_RE.match(line.strip())
        if match is None:
            continue
        matched += 1
        hour, minute, second, millis = (int(match.group(i)) for i in range(1, 5))
        ts = hour * 3600 + minute * 60 + second + millis / 1000.0
        hex_text = match.group(5).strip()
        if not hex_text:
            data = b""
        else:
            try:
                data = bytes.fromhex(hex_text)
            except ValueError:
                bad_hex += 1
                continue
        records.append(_Record(line=line_no, ts=ts, data=data))
    _unwrap_midnight(records)
    return records, matched, bad_hex


def _unwrap_midnight(records: list[_Record]) -> None:
    """Add a day when the log clock jumps back across midnight."""
    shift = 0
    previous: float | None = None
    for rec in records:
        ts = rec.ts + shift
        if previous is not None and ts < previous - 12 * 3600:
            shift += 24 * 3600
            ts = rec.ts + shift
        rec.ts = ts
        previous = ts


def _extract_frames(records: list[_Record]) -> list[_Frame]:
    buf = bytearray()
    buf_ts = 0.0
    buf_line = 0
    frames: list[_Frame] = []
    for rec in records:
        if buf and rec.data.startswith(_HEADER):
            # The open frame is still short, and this line is a new header.
            # Drop the short bytes instead of gluing two headers together.
            buf.clear()
        if not buf:
            if not rec.data:
                continue
            buf_ts = rec.ts
            buf_line = rec.line
        buf.extend(rec.data)
        frames.extend(_pull_frames(buf, buf_ts, buf_line))
    return frames


def _pull_frames(buf: bytearray, ts: float, line: int) -> list[_Frame]:
    """Take back-to-back frames that begin at offset 0. Never scan mid-buffer."""
    frames: list[_Frame] = []
    while True:
        if len(buf) < 2:
            break
        if not buf.startswith(_HEADER):
            buf.clear()
            break
        if len(buf) < 4:
            break
        length = int.from_bytes(buf[2:4], "big")
        total = 4 + length + 2
        if length < 2 or total > MAX_TOTAL:
            buf.clear()
            break
        if len(buf) < total:
            break
        frames.append(_Frame(bytes(buf[:total]), ts, line))
        del buf[:total]
    return frames


def _crc_ok(data: bytes) -> bool:
    if len(data) < 8:
        return False
    digest = binascii.crc_hqx(data[2:-2], 0xFFFF)
    return digest == int.from_bytes(data[-2:], "big")


def _parse_quality(frame: bytes) -> tuple[int, int] | None:
    payload = frame[6:-2]
    if len(payload) < 5:
        return None
    tick = int.from_bytes(payload[:4], "big")
    count = payload[4]
    offset = 5
    quality: int | None = None
    for _ in range(count):
        if offset + 2 > len(payload):
            return None
        typ = payload[offset]
        length = payload[offset + 1]
        offset += 2
        if offset + length > len(payload):
            return None
        value = payload[offset : offset + length]
        offset += length
        # Type 0 is the quality byte. Other TLV types are not quality evidence.
        if typ == 0 and quality is None and len(value) >= 1:
            quality = int(value[0])
    if quality is None:
        return None
    return tick, quality


def _parse_raw(frame: bytes) -> tuple[int, np.ndarray] | None:
    payload = frame[6:-2]
    if len(payload) < 6:
        return None
    tick = int.from_bytes(payload[:4], "big")
    count = int.from_bytes(payload[4:6], "big")
    sample_bytes = payload[6:]
    if len(sample_bytes) % 2:
        sample_bytes = sample_bytes[:-1]
    if count != RAW_SAMPLES or len(sample_bytes) != RAW_SAMPLES * 2:
        return None
    samples = np.frombuffer(sample_bytes, dtype=">i2").astype(np.float64)
    return tick, samples


def _assign_quality(raw_packets: list[RawPacket], qualities: list[QualityPacket]) -> None:
    """Attach the CRC-ok quality whose tick_ms is nearest, within 800 ms."""
    if not qualities:
        return
    ordered = sorted(qualities, key=lambda item: (item.tick_ms, item.ts, item.line))
    ticks = np.fromiter((item.tick_ms for item in ordered), dtype=np.int64, count=len(ordered))
    values = [item.quality for item in ordered]
    for pkt in raw_packets:
        delta = np.abs(ticks - np.int64(pkt.tick_ms))
        index = int(np.argmin(delta))
        dt = int(delta[index])
        if dt > QUALITY_MATCH_MS:
            pkt.quality = None
            pkt.quality_dt_ms = None
        else:
            pkt.quality = int(values[index])
            pkt.quality_dt_ms = dt
