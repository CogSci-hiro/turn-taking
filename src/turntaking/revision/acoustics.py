"""Clinical-compatible acoustic features for the revision TRF pilot.

This module is an intentionally narrow adaptation of:

* ``clinical/src/clin/stimulus/speech_envelope.py`` at
  ``782960b92db28f6dc9ed9e95bf1af50ead84e2a1``; and
* ``clinical/src/clin/stimulus/cochleogram.py`` at the same commit.

The first source delegates the Oganian contour's Hilbert/frame/smoothing
helpers to VoxAtlas.  The small helper implementations below are copied from
``voxatlas/src/voxatlas/acoustic/envelope_utils.py`` at
``1696a003774c324182cdaf122a187e6e033d3421`` so that this repository does
not depend on a mutable sibling checkout.  Parameters and numerical operations
are retained; only unused Hilbert/RMS/Praat variants and dataframe I/O were
removed.  This is not a substitute acoustic implementation.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, lfilter, resample_poly, sosfiltfilt


def read_mono_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV/other soundfile and make its channels an arithmetic mean."""
    import soundfile as sf

    values, sample_rate = sf.read(path, always_2d=True)
    return np.asarray(values, dtype=np.float32).mean(axis=1, dtype=np.float32), int(sample_rate)


def _to_samples(value: float | int, sample_rate: int) -> int:
    return max(1, int(round(value * sample_rate))) if isinstance(value, float) else max(1, int(value))


def _frame_signal(signal: np.ndarray, sample_rate: int, frame_length: float, frame_step: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact VoxAtlas frame grid helper used by clinical's Oganian wrapper."""
    frame_n = _to_samples(frame_length, sample_rate)
    step_n = _to_samples(frame_step, sample_rate)
    values = np.asarray(signal, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("frame_signal expects a 1D signal")
    if values.size == 0:
        return np.zeros((0, frame_n), dtype=np.float32), np.array([], dtype=np.float32)
    if values.size < frame_n:
        return np.pad(values, (0, frame_n - values.size))[np.newaxis, :], np.array([0.0], dtype=np.float32)
    starts = np.arange(0, values.size - frame_n + 1, step_n)
    frames = np.stack([values[start : start + frame_n] for start in starts], axis=0)
    return frames, starts.astype(np.float32) / float(sample_rate)


def _smooth_signal(signal: np.ndarray, smoothing: int) -> np.ndarray:
    """Exact VoxAtlas ``mode='same'`` moving-average smoother."""
    values = np.asarray(signal, dtype=np.float32)
    window = max(1, int(smoothing))
    if window <= 1 or values.size == 0:
        return values
    return np.convolve(values, np.ones(window, dtype=np.float32) / float(window), mode="same").astype(np.float32)


def extract_oganian_envelope(waveform: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Return clinical's full Oganian contour (25 ms / 10 ms / smoothing 7)."""
    values = np.asarray(waveform, dtype=np.float32).reshape(-1)
    sample_envelope = np.abs(hilbert(values)).astype(np.float32)
    frames, times = _frame_signal(sample_envelope, sample_rate, 0.025, 0.010)
    contour = _smooth_signal(np.mean(frames, axis=1).astype(np.float32), 7)
    return times.astype(np.float32), contour.astype(np.float32)


def compute_envelope_derivative(envelope: np.ndarray) -> np.ndarray:
    """Clinical ``phone_block.compute_envelope_derivative(..., positive_hwr)``."""
    values = np.asarray(envelope, dtype=float)
    derivative = np.empty_like(values, dtype=float)
    derivative[0] = 0.0
    derivative[1:] = np.diff(values)
    return np.maximum(derivative, 0.0).astype(np.float32)


def _resample(values: np.ndarray, input_sfreq: float, output_sfreq: float, *, axis: int = 0) -> np.ndarray:
    if np.isclose(input_sfreq, output_sfreq):
        return values
    fraction = Fraction(float(output_sfreq) / float(input_sfreq)).limit_denominator(10_000)
    return resample_poly(values, fraction.numerator, fraction.denominator, axis=axis)


def _erb_bandwidth_hz(frequency_hz: np.ndarray) -> np.ndarray:
    return 24.7 * (4.37e-3 * frequency_hz + 1.0)


def _centres_hz(n_bands: int, f_min_hz: float = 100.0, f_max_hz: float = 10_000.0) -> np.ndarray:
    return 2.0 ** np.linspace(np.log2(f_min_hz), np.log2(f_max_hz), int(n_bands), dtype=float)


def extract_cochleogram(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    target_sfreq: float,
    n_bands: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Clinical efficient cochleogram (32 bands for this fixed pilot).

    Parameters retain clinical defaults: 100--10000 Hz, ERB edges, fourth-order
    Butterworth bands, Hilbert magnitude, then a second-order zero-phase 30-Hz
    synapse low-pass.  ``resample_poly`` provides the anti-alias conversion to
    the requested analysis grid.
    """
    x = np.asarray(waveform, dtype=float).reshape(-1)
    fs = float(sample_rate)
    centres = _centres_hz(n_bands)
    bandwidth = _erb_bandwidth_hz(centres)
    low = np.maximum(1.0, centres - 0.5 * bandwidth)
    high = np.minimum(centres + 0.5 * bandwidth, 0.999 * fs / 2.0)
    synapse = butter(2, 30.0, btype="low", fs=fs, output="sos")
    output = np.empty((x.size, centres.size), dtype=float)
    for index, (lo, hi) in enumerate(zip(low, high, strict=True)):
        if not 0.0 < lo < hi < fs / 2.0:
            output[:, index] = 0.0
            continue
        band = sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos"), x)
        output[:, index] = np.maximum(sosfiltfilt(synapse, np.abs(hilbert(band))), 0.0)
    resampled = _resample(output, fs, target_sfreq, axis=0)
    required_n = int(round((x.size / fs) * float(target_sfreq)))
    if resampled.shape[0] < required_n:
        resampled = np.pad(resampled, ((0, required_n - resampled.shape[0]), (0, 0)))
    return resampled[:required_n].astype(np.float32), centres.astype(np.float64)

