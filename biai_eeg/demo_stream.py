"""Synthetic temporary-firmware frames for the demo window and tests.

The bytes are generated here. They are not a recording.
"""

from __future__ import annotations

import numpy as np

from .stream import encode_frame

# Mid-range values first, so the window does not open on green.
DEMO_QUALITIES = (25, 26, 51, 54, 55, 80, 200, 0)


def demo_samples(step: int) -> np.ndarray:
    """A visible 10 Hz tone inside the rails, still in raw codes."""
    start = step * 256
    index = np.arange(256)
    t = (start + index) / 512.0
    values = 900.0 * np.sin(2 * np.pi * 10.0 * t) + 160.0 * np.sin(2 * np.pi * 50.0 * t)
    return np.clip(np.rint(values), -2046, 2046).astype(np.int16)


def demo_quality(step: int) -> int:
    return DEMO_QUALITIES[(step // 2) % len(DEMO_QUALITIES)]


def demo_bytes(step: int) -> bytes:
    """One waveform packet, plus a quality packet on even steps (~1 Hz)."""
    tick = step * 500
    samples = np.asarray(demo_samples(step), dtype=">i2")
    raw_payload = int(tick).to_bytes(4, "big") + (256).to_bytes(2, "big") + samples.tobytes()
    raw = encode_frame(0x11, step & 0xFF, raw_payload)
    if step % 2:
        return raw
    quality = demo_quality(step)
    payload = int(tick).to_bytes(4, "big") + bytes((1, 0, 1, quality & 0xFF))
    return encode_frame(0x10, (step // 2) & 0xFF, payload) + raw
