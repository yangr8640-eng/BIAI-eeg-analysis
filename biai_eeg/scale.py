"""Assumed electrode-side scale from raw codes to microvolts.

Not a calibration. The temporary-firmware protocol and the chip datasheet
do not publish a microvolt-per-count formula. The 1.8 V rail is present on
the chip and is not documented as the ADC reference.

Assumptions, all approximate:

- codes are treated as 12-bit, so the full-scale count is 4096
- chip gain is about 2000x (datasheet overall amplification 65.1-66.8 dB)
- 1.8 V is taken as the ADC full-scale voltage

    estimated_uV = raw_count * (1.8 / 4096) / 2000 * 1e6

The product is about 0.22 µV per count. Do not store a longer rounding of
that product as an official coefficient.

Another converter multiplies by ``1.8 / 4096`` only and describes the result
as volts after the circuit gain. That product is still the amplified
voltage: it does not divide by the gain, and it is not in microvolts.
"""

from __future__ import annotations

import numpy as np

# Pieces of the assumption. The scale is this formula, not a stored coefficient.
ADC_FULL_SCALE_V = 1.8
ADC_FULL_SCALE_COUNTS = 4096
ASSUMED_GAIN = 2000


def estimated_uv_per_count() -> float:
    """Microvolts per raw count under the assumptions above."""
    return (ADC_FULL_SCALE_V / ADC_FULL_SCALE_COUNTS) / ASSUMED_GAIN * 1e6


def counts_to_estimated_uv(counts):
    """Map raw codes to estimated electrode-side microvolts.

    ``counts`` may be a scalar or an array. NaNs stay NaNs. The result is
    not a calibrated voltage.
    """
    scaled = np.asarray(counts, dtype=np.float64) * estimated_uv_per_count()
    if np.isscalar(counts) or isinstance(counts, (int, float)):
        return float(scaled)
    return scaled
