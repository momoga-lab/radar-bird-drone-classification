"""Extract relative spectral shape and adjacent-frame variation from a dB matrix."""

import hashlib

import numpy as np


def median_center(spectrogram):
    matrix = np.asarray(spectrogram, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != 512 or matrix.shape[1] < 2:
        raise ValueError("Expected 512 Doppler bins and at least two time columns.")
    if not np.isfinite(matrix).all():
        raise ValueError("Spectrogram values must be finite.")
    return matrix - np.median(matrix)


def extract_features(spectrogram):
    relative = median_center(spectrogram)
    bands = relative.reshape(16, 32, relative.shape[1])
    shape = np.concatenate((bands.mean(axis=(1, 2)), bands.std(axis=(1, 2))))
    band_traces = bands.mean(axis=1)
    variation = np.abs(np.diff(band_traces, axis=1)).mean(axis=1)
    return shape, variation


def extract_temporal_spread(spectrogram):
    """Return per-band temporal standard deviation and interquartile range in dB."""
    relative = median_center(spectrogram)
    bands = relative.reshape(16, 32, relative.shape[1])
    band_traces = bands.mean(axis=1)
    lower, upper = np.percentile(band_traces, (25, 75), axis=1, method="linear")
    return np.concatenate((band_traces.std(axis=1), upper - lower))


def time_permutation(column_count, sample_id, seed=2026):
    # A stable sample-specific seed keeps the control reproducible across processes.
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    generator = np.random.default_rng(int.from_bytes(digest[:16], "big"))
    return generator.permutation(column_count)
