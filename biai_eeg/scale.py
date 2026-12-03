"""Post-amplification voltage from raw codes.

The conversion is exactly the one used for circuit-amplified samples:

    volts = raw_count * 1.8 / 4096

The result is in volts, after the circuit gain. It is not electrode-side
microvolts, and it does not divide by a chip gain.
"""

from __future__ import annotations

import numpy as np

# Full-scale pieces of ``raw_count * 1.8 / 4096``. Not a microvolt coefficient.
ADC_FULL_SCALE_V = 1.8
ADC_FULL_SCALE_COUNTS = 4096


def amplified_volts_per_count() -> float:
    """Volts per raw count after circuit amplification."""
    return ADC_FULL_SCALE_V / ADC_FULL_SCALE_COUNTS


def counts_to_amplified_volts(counts):
    """Map raw codes to post-amplification voltage in volts.

    ``counts`` may be a scalar or an array. NaNs stay NaNs.
    ``volts = raw_count * 1.8 / 4096``.
    """
    scaled = np.asarray(counts, dtype=np.float64) * amplified_volts_per_count()
    if np.isscalar(counts) or isinstance(counts, (int, float)):
        return float(scaled)
    return scaled
