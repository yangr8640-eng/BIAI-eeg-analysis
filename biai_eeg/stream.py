"""Streaming parser for the temporary-firmware host UART.

The offline log parser walks text lines. Live serial input is a raw byte
stream: a read can split a frame anywhere, and one read can hold several
frames. This decoder keeps an incomplete tail in a buffer. That tail is not
a CRC failure. Bytes are appended, including chunks that do not themselves
start with ``A5 5A``.

A frame is ``A5 5A | LEN uint16be | CMD | SEQ | payload | CRC16``. LEN counts
from CMD up to but not including the CRC. CRC-16/CCITT-FALSE
(``binascii.crc_hqx``, init ``0xFFFF``) covers the bytes from LEN through the
payload and is stored big-endian. Only CRC-ok frames are returned. Samples
stay in raw code units. The live window converts a copy of those counts to
post-amplification volts when it draws. Quality and clipping stay on the counts.
"""

from __future__ import annotations

import binascii
from dataclasses import dataclass

import numpy as np

from .parser import MAX_TOTAL, _HEADER, _crc_ok, _parse_quality, _parse_raw

__all__ = [
    "QualityFrame",
    "RawFrame",
    "StreamDecoder",
    "encode_frame",
]


@dataclass(frozen=True)
class QualityFrame:
    tick_ms: int
    quality: int
    seq: int


@dataclass(frozen=True)
class RawFrame:
    tick_ms: int
    samples: np.ndarray
    seq: int


def encode_frame(cmd: int, seq: int, payload: bytes) -> bytes:
    """Build one frame. LEN is the byte count from CMD through the payload."""
    body = bytes((cmd & 0xFF, seq & 0xFF)) + payload
    core = b"\xa5\x5a" + len(body).to_bytes(2, "big") + body
    crc = binascii.crc_hqx(core[2:], 0xFFFF)
    return core + crc.to_bytes(2, "big")


class StreamDecoder:
    """Pull CRC-ok quality and waveform frames out of a byte stream."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.n_crc_fail = 0
        self.n_skipped = 0
        self.n_ignored = 0

    def reset(self) -> None:
        self._buf.clear()
        self.n_crc_fail = 0
        self.n_skipped = 0
        self.n_ignored = 0

    @property
    def pending(self) -> bytes:
        """Bytes of a frame that is not complete yet."""
        return bytes(self._buf)

    def feed(self, data: bytes) -> list[QualityFrame | RawFrame]:
        if not data:
            return []
        self._buf.extend(data)
        found: list[QualityFrame | RawFrame] = []
        while True:
            if len(self._buf) < 2:
                break
            if not self._buf.startswith(_HEADER):
                if not self._discard_until_header():
                    break
                continue
            if len(self._buf) < 4:
                break
            length = int.from_bytes(self._buf[2:4], "big")
            total = 4 + length + 2
            if length < 2 or total > MAX_TOTAL:
                # The length field is not a frame we can trust. Drop one byte
                # and look for the next header. Do not count this as a CRC fail.
                del self._buf[0]
                self.n_skipped += 1
                continue
            if len(self._buf) < total:
                break
            frame = bytes(self._buf[:total])
            del self._buf[:total]
            if not _crc_ok(frame):
                self.n_crc_fail += 1
                continue
            parsed = _dispatch(frame)
            if parsed is None:
                self.n_ignored += 1
                continue
            found.append(parsed)
        return found

    def _discard_until_header(self) -> bool:
        """Drop bytes in front of a frame. True when a header is at offset 0.

        This runs only when the buffer does not already start with ``A5 5A``.
        An open frame always starts with that header, so a payload byte that
        happens to be ``A5 5A`` is never treated as a new frame.
        """
        index = self._buf.find(_HEADER)
        if index >= 0:
            self.n_skipped += index
            del self._buf[:index]
            return True
        if self._buf[-1] == 0xA5:
            self.n_skipped += len(self._buf) - 1
            del self._buf[:-1]
        else:
            self.n_skipped += len(self._buf)
            self._buf.clear()
        return False


def _dispatch(frame: bytes) -> QualityFrame | RawFrame | None:
    cmd = frame[4]
    seq = int(frame[5])
    if cmd == 0x10:
        parsed = _parse_quality(frame)
        if parsed is None:
            return None
        tick, quality = parsed
        return QualityFrame(tick_ms=tick, quality=int(quality), seq=seq)
    if cmd == 0x11:
        parsed = _parse_raw(frame)
        if parsed is None:
            return None
        tick, samples = parsed
        return RawFrame(tick_ms=tick, samples=samples, seq=seq)
    return None
