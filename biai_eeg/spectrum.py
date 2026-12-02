"""Welch spectrum for raw code samples. Energy shares use 1–120 Hz."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .parser import FS

MARKER_HZ = (25, 32, 50, 100)
BAND_LO = 1.0
BAND_HI = 120.0


@dataclass
class Spectrum:
    freqs: np.ndarray
    psd: np.ndarray
    peaks: list[tuple[float, float]]
    marker_share: dict[int, float]
    total_1_120: float


def compute_spectrum(samples: np.ndarray) -> Spectrum | None:
    values = np.asarray(samples, dtype=float)
    values = values[np.isfinite(values)]
    welch = _welch_psd(values)
    if welch is None:
        return None
    freqs, psd = welch
    total = band_power(freqs, psd, BAND_LO, BAND_HI)
    if freqs.size > 1:
        bin_hz = float(np.median(np.diff(freqs)))
    else:
        bin_hz = 1.0
    half = max(1.5, bin_hz)
    shares: dict[int, float] = {}
    for hz in MARKER_HZ:
        if total <= 0:
            shares[hz] = 0.0
        else:
            shares[hz] = band_power(freqs, psd, hz - half, hz + half) / total
    return Spectrum(
        freqs=freqs,
        psd=psd,
        peaks=main_peaks(freqs, psd),
        marker_share=shares,
        total_1_120=total,
    )


def band_power(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    if freqs.size == 0:
        return 0.0
    mask = (freqs >= lo) & (freqs <= hi)
    if int(np.count_nonzero(mask)) < 2:
        return 0.0
    return _integrate(psd[mask], freqs[mask])


def main_peaks(
    freqs: np.ndarray,
    psd: np.ndarray,
    n: int = 3,
    min_sep: float = 2.0,
) -> list[tuple[float, float]]:
    mask = (freqs >= BAND_LO) & (freqs <= BAND_HI)
    band_f = np.asarray(freqs[mask], dtype=float)
    band_p = np.asarray(psd[mask], dtype=float)
    if band_f.size == 0:
        return []
    found: list[tuple[float, float]] = []
    peak_at = int(np.argmax(band_p))
    found.append((float(band_f[peak_at]), float(band_p[peak_at])))
    for index in range(1, band_f.size - 1):
        if band_p[index] > band_p[index - 1] and band_p[index] >= band_p[index + 1]:
            found.append((float(band_f[index]), float(band_p[index])))
    found.sort(key=lambda item: -item[1])
    strongest = found[0][1]
    chosen: list[tuple[float, float]] = []
    for hz, power in found:
        # Keep the strongest peak, then other peaks that are still a real fraction of it.
        if chosen and power < strongest * 0.10:
            continue
        if all(abs(hz - previous) >= min_sep for previous, _power in chosen):
            chosen.append((hz, power))
        if len(chosen) == n:
            break
    return chosen


def _integrate(power: np.ndarray, freqs: np.ndarray) -> float:
    """Integrate on numpy 2 with ``np.trapezoid``."""
    if freqs.size < 2:
        return 0.0
    order = np.argsort(freqs)
    return float(np.trapezoid(power[order], freqs[order]))


def _welch_psd(samples: np.ndarray, fs: int = FS, nperseg: int = 2048):
    if samples.size < 64:
        return None
    if samples.size < nperseg:
        nperseg = 1 << int(math.floor(math.log2(samples.size)))
        if nperseg < 32 or nperseg > samples.size:
            return None
    noverlap = nperseg // 2
    step = max(1, nperseg - noverlap)
    window = np.hanning(nperseg)
    scale = 1.0 / (fs * float(np.sum(window**2)))
    acc = None
    nseg = 0
    for start in range(0, samples.size - nperseg + 1, step):
        segment = samples[start : start + nperseg]
        segment = (segment - segment.mean()) * window
        spectrum = np.fft.rfft(segment)
        psd = (np.abs(spectrum) ** 2) * scale
        if nperseg % 2 == 0:
            psd[1:-1] *= 2
        else:
            psd[1:] *= 2
        acc = psd if acc is None else acc + psd
        nseg += 1
    if nseg == 0 or acc is None:
        return None
    acc = acc / nseg
    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)
    return freqs, acc
