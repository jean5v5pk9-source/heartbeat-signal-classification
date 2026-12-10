"""Heartbeat normalization and feature representations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pywt

from data import CACHE, effective_lengths


def normalize(signals: np.ndarray, method: str) -> np.ndarray:
    x = np.asarray(signals, dtype=np.float32)
    if method in {"none", "global_z"}:
        return x.copy()
    if method == "center":
        return x - x.mean(axis=1, keepdims=True)
    if method == "zscore":
        return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
    if method == "minmax":
        minimum = x.min(axis=1, keepdims=True)
        return (x - minimum) / (x.max(axis=1, keepdims=True) - minimum + 1e-6)
    if method == "maxabs":
        return x / (np.max(np.abs(x), axis=1, keepdims=True) + 1e-6)
    raise ValueError(method)


def shape_features(signals: np.ndarray) -> tuple[np.ndarray, list[str]]:
    x = np.asarray(signals, dtype=np.float32)
    n, length = x.shape
    t = np.arange(length, dtype=np.float32)
    lengths = effective_lengths(x).astype(np.float32)
    active = t[None, :] < lengths[:, None]
    active_count = np.maximum(lengths, 1)[:, None]
    masked = np.where(active, x, np.nan)

    maximum = np.nanmax(masked, axis=1)
    minimum = np.nanmin(masked, axis=1)
    mean = np.nansum(masked, axis=1) / active_count[:, 0]
    centered = np.where(active, x - mean[:, None], 0)
    variance = np.sum(centered * centered, axis=1) / active_count[:, 0]
    std = np.sqrt(variance + 1e-12)
    rms = np.sqrt(np.sum(np.where(active, x * x, 0), axis=1) / active_count[:, 0])
    energy = np.sum(np.where(active, x * x, 0), axis=1)
    abs_area = np.sum(np.where(active, np.abs(x), 0), axis=1)
    area = np.sum(np.where(active, x, 0), axis=1)
    peak_index = np.argmax(x, axis=1)
    weights = np.where(active, np.abs(x), 0)
    weight_sum = weights.sum(axis=1) + 1e-12
    centroid = (weights * t).sum(axis=1) / weight_sum
    spread = np.sqrt((weights * (t[None, :] - centroid[:, None]) ** 2).sum(axis=1) / weight_sum)

    q = np.nanquantile(masked, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1).T
    skew = np.sum(centered ** 3, axis=1) / active_count[:, 0] / (std ** 3 + 1e-12)
    kurt = np.sum(centered ** 4, axis=1) / active_count[:, 0] / (variance ** 2 + 1e-12) - 3

    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    local_max = (x[:, 1:-1] > x[:, :-2]) & (x[:, 1:-1] >= x[:, 2:])
    prominent = local_max & (x[:, 1:-1] >= (mean + .25 * (maximum - mean))[:, None])
    half_width = np.sum(x >= (.5 * maximum)[:, None], axis=1)
    centered_sign = np.sign(centered)
    zero_cross = np.sum(centered_sign[:, 1:] * centered_sign[:, :-1] < 0, axis=1)

    spectrum = np.abs(np.fft.rfft(x, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(length)
    spectrum[:, 0] = 0
    spectral_sum = spectrum.sum(axis=1) + 1e-12
    dominant_frequency = frequencies[np.argmax(spectrum, axis=1)]
    spectral_centroid = (spectrum * frequencies).sum(axis=1) / spectral_sum
    spectral_spread = np.sqrt((spectrum * (frequencies[None, :] - spectral_centroid[:, None]) ** 2).sum(axis=1) / spectral_sum)
    spectral_entropy = -np.sum((spectrum / spectral_sum[:, None]) * np.log(spectrum / spectral_sum[:, None] + 1e-12), axis=1)

    columns = [
        lengths / length, mean, std, minimum, maximum, maximum - minimum, rms, energy,
        area, abs_area, peak_index / length, centroid / length, spread / length,
        q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4], q[:, 3] - q[:, 1], skew, kurt,
        np.mean(np.abs(d1), axis=1), np.std(d1, axis=1), np.max(np.abs(d1), axis=1),
        np.mean(np.abs(d2), axis=1), np.std(d2, axis=1), np.max(np.abs(d2), axis=1),
        prominent.sum(axis=1), half_width / length, zero_cross,
        dominant_frequency, spectral_centroid, spectral_spread, spectral_entropy,
    ]
    names = [
        "effective_length", "mean", "std", "min", "max", "range", "rms", "energy",
        "area", "absolute_area", "peak_position", "amplitude_centroid", "amplitude_spread",
        "q10", "q25", "median", "q75", "q90", "iqr", "skewness", "kurtosis",
        "diff_abs_mean", "diff_std", "diff_abs_max", "diff2_abs_mean", "diff2_std", "diff2_abs_max",
        "prominent_peak_count", "half_max_width", "zero_crossings",
        "dominant_frequency", "spectral_centroid", "spectral_spread", "spectral_entropy",
    ]
    return np.column_stack(columns).astype(np.float32), names


def dwt_features(signals: np.ndarray, wavelet: str = "db4", level: int = 4) -> tuple[np.ndarray, list[str]]:
    coefficients = pywt.wavedec(np.asarray(signals, dtype=np.float32), wavelet, level=level, axis=1, mode="symmetric")
    rows, names = [], []
    labels = [f"A{level}"] + [f"D{i}" for i in range(level, 0, -1)]
    for label, component in zip(labels, coefficients):
        mean = component.mean(axis=1); variance = component.var(axis=1)
        std = np.sqrt(variance + 1e-12); centered = component - mean[:, None]
        rms = np.sqrt(np.mean(component * component, axis=1))
        skew = np.mean(centered ** 3, axis=1) / (std ** 3 + 1e-12)
        kurt = np.mean(centered ** 4, axis=1) / (variance ** 2 + 1e-12) - 3
        energy = np.sum(component * component, axis=1)
        rows.extend([mean, variance, np.median(component, axis=1), rms, skew, kurt, energy])
        names.extend([f"{label}_{stat}" for stat in ("mean", "variance", "median", "rms", "skewness", "kurtosis", "energy")])
    return np.column_stack(rows).astype(np.float32), names


def cached_features(split: str, signals: np.ndarray, representation: str) -> np.ndarray:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{split}_{representation}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    if representation == "shape":
        features, _ = shape_features(signals)
    elif representation.startswith("shape_dwt_"):
        wavelet, level = representation.rsplit("_", 2)[-2:]
        shape, _ = shape_features(signals); dwt, _ = dwt_features(signals, wavelet, int(level))
        features = np.column_stack([shape, dwt]).astype(np.float32)
    elif representation.startswith("dwt_"):
        _, wavelet, level = representation.split("_")
        features, _ = dwt_features(signals, wavelet, int(level))
    else:
        raise ValueError(representation)
    np.save(path, features)
    return features
